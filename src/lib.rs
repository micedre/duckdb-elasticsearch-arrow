use arrow::{
    array::{
        Array, BooleanArray, Date32Array, Date64Array, Float32Array, Float64Array, Int16Array,
        Int32Array, Int64Array, Int8Array, LargeStringArray, StringArray,
        TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
        TimestampSecondArray, UInt16Array, UInt32Array, UInt64Array, UInt8Array,
    },
    datatypes::{DataType, TimeUnit},
    ipc::reader::StreamReader,
    record_batch::RecordBatch,
};
use duckdb::{
    core::{DataChunkHandle, Inserter, LogicalTypeHandle, LogicalTypeId},
    duckdb_entrypoint_c_api,
    vtab::{BindInfo, InitInfo, TableFunctionInfo, VTab},
    Connection, Result,
};
use serde_json::json;
use std::{
    error::Error,
    ffi::CString,
    io::Cursor,
    sync::atomic::{AtomicUsize, Ordering},
};

/// Maximum rows to emit per DuckDB function call (matches DuckDB's STANDARD_VECTOR_SIZE).
const STANDARD_VECTOR_SIZE: usize = 2048;

/// Map an Arrow DataType to the corresponding DuckDB LogicalType.
/// Unknown types fall back to Varchar.
fn arrow_to_duckdb_type(data_type: &DataType) -> LogicalTypeHandle {
    match data_type {
        DataType::Utf8 | DataType::LargeUtf8 => LogicalTypeHandle::from(LogicalTypeId::Varchar),
        DataType::Int8 => LogicalTypeHandle::from(LogicalTypeId::Tinyint),
        DataType::Int16 => LogicalTypeHandle::from(LogicalTypeId::Smallint),
        DataType::Int32 => LogicalTypeHandle::from(LogicalTypeId::Integer),
        DataType::Int64 => LogicalTypeHandle::from(LogicalTypeId::Bigint),
        DataType::UInt8 => LogicalTypeHandle::from(LogicalTypeId::UTinyint),
        DataType::UInt16 => LogicalTypeHandle::from(LogicalTypeId::USmallint),
        DataType::UInt32 => LogicalTypeHandle::from(LogicalTypeId::UInteger),
        DataType::UInt64 => LogicalTypeHandle::from(LogicalTypeId::UBigint),
        DataType::Float32 => LogicalTypeHandle::from(LogicalTypeId::Float),
        DataType::Float64 => LogicalTypeHandle::from(LogicalTypeId::Double),
        DataType::Boolean => LogicalTypeHandle::from(LogicalTypeId::Boolean),
        DataType::Timestamp(TimeUnit::Second, _) => {
            LogicalTypeHandle::from(LogicalTypeId::TimestampS)
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            LogicalTypeHandle::from(LogicalTypeId::TimestampMs)
        }
        // Arrow nanosecond timestamps are down-cast to microseconds (DuckDB maximum precision)
        DataType::Timestamp(TimeUnit::Microsecond, _)
        | DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            LogicalTypeHandle::from(LogicalTypeId::Timestamp)
        }
        DataType::Date32 | DataType::Date64 => LogicalTypeHandle::from(LogicalTypeId::Date),
        _ => LogicalTypeHandle::from(LogicalTypeId::Varchar),
    }
}

/// Execute an ES|QL query against Elasticsearch and return the raw Arrow IPC stream bytes.
///
/// The URL may include basic-auth credentials: `https://user:pass@host:9200`.
fn query_elasticsearch(
    url: &str,
    esql_query: &str,
) -> std::result::Result<Vec<u8>, Box<dyn Error>> {
    let parsed = url::Url::parse(url)?;

    let username = if !parsed.username().is_empty() {
        Some(parsed.username().to_string())
    } else {
        None
    };
    let password = parsed.password().map(|s| s.to_string());

    // Reconstruct the URL without embedded credentials.
    let host = parsed.host_str().unwrap_or("localhost");
    let port = parsed.port().unwrap_or(9200);
    let path = parsed.path().trim_end_matches('/');
    let scheme = parsed.scheme();
    let base_url = format!("{}://{}:{}{}", scheme, host, port, path);
    let endpoint = format!("{}/_query?format=arrow", base_url);

    let body = json!({ "query": esql_query });

    let client = reqwest::blocking::Client::builder()
        // Allow self-signed certificates common in dev/test Elasticsearch setups.
        .danger_accept_invalid_certs(true)
        .build()?;

    let mut req = client
        .post(&endpoint)
        .header("Content-Type", "application/json")
        .json(&body);

    if let Some(user) = username {
        req = req.basic_auth(user, password);
    }

    let response = req.send()?;

    if !response.status().is_success() {
        let status = response.status();
        let text = response.text().unwrap_or_default();
        return Err(format!("Elasticsearch returned {}: {}", status, text).into());
    }

    Ok(response.bytes()?.to_vec())
}

/// Copy `count` rows starting at `local_start` from an Arrow array into a DuckDB flat vector
/// at output positions `out_start..out_start+count`.
///
/// Uses a two-pass strategy for numeric types (write values, then mark nulls) because
/// `FlatVector::as_mut_slice` and `FlatVector::set_null` both require `&mut self`.
fn fill_column(
    output: &mut DataChunkHandle,
    col_idx: usize,
    array: &dyn Array,
    local_start: usize,
    count: usize,
    out_start: usize,
) -> std::result::Result<(), Box<dyn Error>> {
    /// Two-pass fill for primitive (non-string) Arrow arrays:
    /// pass 1 writes non-null values via as_mut_slice, pass 2 marks nulls via set_null.
    /// Both passes create a fresh FlatVector wrapper (same underlying pointer, no aliasing).
    macro_rules! fill_primitive {
        ($arr_type:ty, $rust_type:ty, $convert:expr) => {{
            let arr = array
                .as_any()
                .downcast_ref::<$arr_type>()
                .ok_or_else(|| format!("failed to downcast to {}", stringify!($arr_type)))?;
            // Pass 1: write non-null values into the data buffer.
            {
                let mut vec = output.flat_vector(col_idx);
                let slice = vec.as_mut_slice::<$rust_type>();
                for i in 0..count {
                    if !arr.is_null(local_start + i) {
                        #[allow(clippy::redundant_closure_call)]
                        let v: $rust_type = $convert(arr.value(local_start + i));
                        slice[out_start + i] = v;
                    }
                }
            }
            // Pass 2: mark null rows in the validity bitmap.
            {
                let mut vec = output.flat_vector(col_idx);
                for i in 0..count {
                    if arr.is_null(local_start + i) {
                        vec.set_null(out_start + i);
                    }
                }
            }
        }};
    }

    match array.data_type() {
        // ── String types ──────────────────────────────────────────────────────
        DataType::Utf8 => {
            let arr = array
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or("failed to downcast Utf8")?;
            let mut vec = output.flat_vector(col_idx);
            for i in 0..count {
                let src = local_start + i;
                let dst = out_start + i;
                if arr.is_null(src) {
                    vec.set_null(dst);
                } else {
                    vec.insert(dst, CString::new(arr.value(src))?);
                }
            }
        }
        DataType::LargeUtf8 => {
            let arr = array
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .ok_or("failed to downcast LargeUtf8")?;
            let mut vec = output.flat_vector(col_idx);
            for i in 0..count {
                let src = local_start + i;
                let dst = out_start + i;
                if arr.is_null(src) {
                    vec.set_null(dst);
                } else {
                    vec.insert(dst, CString::new(arr.value(src))?);
                }
            }
        }
        // ── Boolean ───────────────────────────────────────────────────────────
        DataType::Boolean => {
            let arr = array
                .as_any()
                .downcast_ref::<BooleanArray>()
                .ok_or("failed to downcast Boolean")?;
            {
                let mut vec = output.flat_vector(col_idx);
                let slice = vec.as_mut_slice::<bool>();
                for i in 0..count {
                    if !arr.is_null(local_start + i) {
                        slice[out_start + i] = arr.value(local_start + i);
                    }
                }
            }
            {
                let mut vec = output.flat_vector(col_idx);
                for i in 0..count {
                    if arr.is_null(local_start + i) {
                        vec.set_null(out_start + i);
                    }
                }
            }
        }
        // ── Signed integers ───────────────────────────────────────────────────
        DataType::Int8 => fill_primitive!(Int8Array, i8, |v: i8| v),
        DataType::Int16 => fill_primitive!(Int16Array, i16, |v: i16| v),
        DataType::Int32 => fill_primitive!(Int32Array, i32, |v: i32| v),
        DataType::Int64 => fill_primitive!(Int64Array, i64, |v: i64| v),
        // ── Unsigned integers ─────────────────────────────────────────────────
        DataType::UInt8 => fill_primitive!(UInt8Array, u8, |v: u8| v),
        DataType::UInt16 => fill_primitive!(UInt16Array, u16, |v: u16| v),
        DataType::UInt32 => fill_primitive!(UInt32Array, u32, |v: u32| v),
        DataType::UInt64 => fill_primitive!(UInt64Array, u64, |v: u64| v),
        // ── Floats ────────────────────────────────────────────────────────────
        DataType::Float32 => fill_primitive!(Float32Array, f32, |v: f32| v),
        DataType::Float64 => fill_primitive!(Float64Array, f64, |v: f64| v),
        // ── Dates ─────────────────────────────────────────────────────────────
        // Date32: days since epoch (i32) — same internal layout as DuckDB Date.
        DataType::Date32 => fill_primitive!(Date32Array, i32, |v: i32| v),
        // Date64: milliseconds since epoch — convert to days for DuckDB Date (i32).
        DataType::Date64 => {
            fill_primitive!(Date64Array, i32, |v: i64| (v / 86_400_000i64) as i32)
        }
        // ── Timestamps ────────────────────────────────────────────────────────
        DataType::Timestamp(TimeUnit::Second, _) => {
            fill_primitive!(TimestampSecondArray, i64, |v: i64| v)
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            fill_primitive!(TimestampMillisecondArray, i64, |v: i64| v)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            fill_primitive!(TimestampMicrosecondArray, i64, |v: i64| v)
        }
        // Nanosecond → microsecond (DuckDB max precision is microseconds).
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            fill_primitive!(TimestampNanosecondArray, i64, |v: i64| v / 1_000i64)
        }
        // ── Fallback: format as debug string ──────────────────────────────────
        _ => {
            let mut vec = output.flat_vector(col_idx);
            for i in 0..count {
                let src = local_start + i;
                let dst = out_start + i;
                if array.is_null(src) {
                    vec.set_null(dst);
                } else {
                    let s = format!("{:?}", array.slice(src, 1));
                    let cs = CString::new(s).unwrap_or_default();
                    vec.insert(dst, cs);
                }
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// DuckDB VTab implementation
// ---------------------------------------------------------------------------

/// Bind-time data: Arrow record batches parsed from the ES|QL response, plus
/// precomputed batch offsets for efficient row lookup.
struct ElasticsearchBindData {
    /// All Arrow record batches returned by Elasticsearch.
    batches: Vec<RecordBatch>,
    /// `batch_offsets[i]` is the first global row index of `batches[i]`.
    /// `batch_offsets.len() == batches.len() + 1`; the last entry equals `total_rows`.
    batch_offsets: Vec<usize>,
    /// Total number of rows across all batches.
    total_rows: usize,
}

/// Init-time data: a global row counter for streaming output across repeated func() calls.
struct ElasticsearchInitData {
    global_row: AtomicUsize,
}

struct ElasticsearchVTab;

impl VTab for ElasticsearchVTab {
    type InitData = ElasticsearchInitData;
    type BindData = ElasticsearchBindData;

    /// Called once to determine the output schema and fetch all data from Elasticsearch.
    fn bind(bind: &BindInfo) -> Result<Self::BindData, Box<dyn std::error::Error>> {
        let url = bind.get_parameter(0).to_string();
        let esql_query = bind.get_parameter(1).to_string();

        let arrow_bytes = query_elasticsearch(&url, &esql_query)?;

        // First pass: read the schema and register DuckDB output columns.
        let schema = {
            let reader = StreamReader::try_new(Cursor::new(&arrow_bytes), None)?;
            reader.schema()
        };

        for field in schema.fields() {
            bind.add_result_column(field.name(), arrow_to_duckdb_type(field.data_type()));
        }

        // Second pass: collect all record batches.
        let batches: Vec<RecordBatch> = StreamReader::try_new(Cursor::new(&arrow_bytes), None)?
            .filter_map(|b| b.ok())
            .collect();

        // Build cumulative row offsets for O(log n) batch lookup in func().
        let mut batch_offsets = Vec::with_capacity(batches.len() + 1);
        batch_offsets.push(0usize);
        let mut cumulative = 0usize;
        for batch in &batches {
            cumulative += batch.num_rows();
            batch_offsets.push(cumulative);
        }
        let total_rows = cumulative;

        Ok(ElasticsearchBindData {
            batches,
            batch_offsets,
            total_rows,
        })
    }

    /// Called once per scan to set up per-execution state.
    fn init(_: &InitInfo) -> Result<Self::InitData, Box<dyn std::error::Error>> {
        Ok(ElasticsearchInitData {
            global_row: AtomicUsize::new(0),
        })
    }

    /// Called repeatedly until it sets the output length to 0.
    /// Streams up to STANDARD_VECTOR_SIZE rows per call, spanning batch boundaries.
    fn func(
        func: &TableFunctionInfo<Self>,
        output: &mut DataChunkHandle,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let init_data = func.get_init_data();
        let bind_data = func.get_bind_data();

        let global_row = init_data.global_row.load(Ordering::Relaxed);

        if global_row >= bind_data.total_rows {
            output.set_len(0);
            return Ok(());
        }

        let remaining = bind_data.total_rows - global_row;
        let to_emit = remaining.min(STANDARD_VECTOR_SIZE);

        let mut out_row = 0usize;
        let mut cur_global = global_row;

        while out_row < to_emit {
            // Binary search: find the batch that owns `cur_global`.
            // partition_point returns the first index where offset > cur_global, so batch_idx
            // is one less than that.
            let batch_idx =
                bind_data.batch_offsets.partition_point(|&off| off <= cur_global) - 1;
            let batch = &bind_data.batches[batch_idx];
            let local_start = cur_global - bind_data.batch_offsets[batch_idx];
            let rows_available = batch.num_rows() - local_start;
            let rows_from_batch = rows_available.min(to_emit - out_row);

            for col_idx in 0..batch.num_columns() {
                fill_column(
                    output,
                    col_idx,
                    batch.column(col_idx).as_ref(),
                    local_start,
                    rows_from_batch,
                    out_row,
                )?;
            }

            out_row += rows_from_batch;
            cur_global += rows_from_batch;
        }

        output.set_len(to_emit);
        init_data.global_row.fetch_add(to_emit, Ordering::Relaxed);
        Ok(())
    }

    /// Two required parameters: Elasticsearch URL and ES|QL query string.
    fn parameters() -> Option<Vec<LogicalTypeHandle>> {
        Some(vec![
            LogicalTypeHandle::from(LogicalTypeId::Varchar), // url
            LogicalTypeHandle::from(LogicalTypeId::Varchar), // esql_query
        ])
    }
}

#[duckdb_entrypoint_c_api()]
pub unsafe fn extension_entrypoint(con: Connection) -> Result<(), Box<dyn Error>> {
    con.register_table_function::<ElasticsearchVTab>("elasticsearch_query")
        .expect("Failed to register elasticsearch_query table function");
    Ok(())
}
