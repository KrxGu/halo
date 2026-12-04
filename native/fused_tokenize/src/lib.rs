//! Parallel parquet text-column decode and the id assembly that feeds Halo's text tokenization.
//!
//! `decode_text` reads the BYTE_ARRAY column chunks (one per row group) of a v1-data-page parquet file (snappy, zstd or
//! uncompressed; PLAIN, PLAIN_DICTIONARY or RLE_DICTIONARY values; at most one definition level) on rayon, and returns the
//! documents twice: concatenated (the Arrow string buffer) and each followed by a NUL (a gigatoken BytesSource).
//! Anything else raises, and the Python side falls back to pyarrow. `start_build` runs the decode and the encode of the
//! whole column on Rust threads beside the encoder build, so they finish while Python still loads the tokenizer. `assemble` turns gigatoken's flat ids and
//! per-document counts into Halo's truncated, EOS-terminated int64 `input_ids` and `attention_mask` columns.
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use std::sync::{mpsc::{self, Receiver}, Arc, Mutex};
use std::thread::JoinHandle;

use gigatoken_rs::load_tokenizer::hf::{load_hf_slice, HfTokenizer};
use gigatoken_rs::batch::{encode_files_docs, sp_encode_files_docs};
use gigatoken_rs::input::file_source::DocFormat;
use gigatoken_rs::WorkerPool;

mod pack;
mod parquet;

type Decoded<'py> = (Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyArray1<u32>>, Option<Bound<'py, PyArray1<u8>>>);

/// Split `buf` into consecutive mutable pieces of the given sizes.
fn carve<'a, T>(mut buf: &'a mut [T], sizes: impl Iterator<Item = usize>) -> Vec<&'a mut [T]> {
    let mut out = Vec::new();
    for n in sizes {
        let (head, tail) = buf.split_at_mut(n);
        out.push(head);
        buf = tail;
    }
    out
}

/// A raw pointer that may cross threads: it addresses a Python bytes object only this call holds.
struct BufPtr(*mut u8);
unsafe impl Send for BufPtr {}

/// A bytes object of `len` uninitialised bytes and the address of its buffer.
fn alloc_bytes<'py>(py: Python<'py>, len: usize) -> PyResult<(Bound<'py, PyBytes>, BufPtr)> {
    // SAFETY: a null buffer makes CPython allocate `len` bytes without initialising them; the result is checked for
    // null and owned by the returned Bound.
    unsafe {
        let raw = pyo3::ffi::PyBytes_FromStringAndSize(std::ptr::null(), len as pyo3::ffi::Py_ssize_t);
        if raw.is_null() {
            return Err(PyErr::fetch(py));
        }
        let ptr = pyo3::ffi::PyBytes_AsString(raw) as *mut u8;
        Ok((Bound::from_owned_ptr(py, raw).cast_into_unchecked::<PyBytes>(), BufPtr(ptr)))
    }
}

/// The byte sizes of the documents concatenated, and of the documents each followed by a NUL.
fn page_sizes(pages: &[parquet::PageOut]) -> (usize, usize) {
    (pages.iter().map(|p| p.data.len()).sum(), pages.iter().map(|p| p.data.len() + p.n_valid).sum())
}

/// Write the documents into `text` and, each followed by a NUL, into `text_nul`, page by page on rayon.
fn fill_text(pages: &[parquet::PageOut], text: &mut [u8], text_nul: &mut [u8]) {
    let text_parts = carve(text, pages.iter().map(|p| p.data.len()));
    let nul_parts = carve(text_nul, pages.iter().map(|p| p.data.len() + p.n_valid));
    pages.par_iter().zip(text_parts).zip(nul_parts).for_each(|((p, text_dst), nul_dst)| {
        text_dst.copy_from_slice(&p.data);
        p.write_nul_separated(nul_dst);
    });
}

/// The byte length of every row (0 for a null) and a 1-per-valid-row mask, None when no row is null.
fn row_info(pages: &[parquet::PageOut], rows: usize) -> (Vec<u32>, Option<Vec<u8>>) {
    let mut lengths = Vec::with_capacity(rows);
    let mut valid: Option<Vec<u8>> = None;
    for p in pages {
        if p.n_valid != p.lens.len() && valid.is_none() {
            valid = Some(vec![1u8; lengths.len()]);
        }
        if let Some(v) = valid.as_mut() {
            match &p.valid {
                Some(pv) => v.extend_from_slice(pv),
                None => v.resize(v.len() + p.lens.len(), 1),
            }
        }
        lengths.extend_from_slice(&p.lens);
    }
    (lengths, valid)
}

/// True when `bytes` holds a NUL byte, checked on rayon.
fn contains_nul(bytes: &[u8]) -> bool {
    bytes.par_chunks(1 << 22).any(|c| memchr::memchr(0, c).is_some())
}

/// `(text, text_nul, lengths, valid)`: documents concatenated, documents each followed by NUL (nulls omitted), the
/// byte length of every row (0 for a null), and a 1-per-valid-row mask or None when no row is null.
#[pyfunction]
fn decode_text<'py>(
    py: Python<'py>,
    path: &str,
    chunks: Vec<parquet::Chunk>,
    max_def: u8,
) -> PyResult<Decoded<'py>> {
    let pages = py
        .detach(|| parquet::decode_column(path, &chunks, max_def))
        .map_err(PyValueError::new_err)?;
    let (total, total_nul) = page_sizes(&pages);
    // Both buffers are allocated uninitialised (`PyBytes::new_with` would zero them, a gigabyte of first-touch page
    // faults on one thread under the GIL) and filled on every core with the GIL released, so the encoder build that
    // runs beside the decode is not stalled by it.
    let (text, text_ptr) = alloc_bytes(py, total)?;
    let (text_nul, nul_ptr) = alloc_bytes(py, total_nul)?;
    // SAFETY: each object was just created, is referenced only here, and is not resized; the slices are the whole
    // buffers and are dropped before either object is handed on.
    let (text_buf, nul_buf) = unsafe {
        (
            std::slice::from_raw_parts_mut(text_ptr.0, total),
            std::slice::from_raw_parts_mut(nul_ptr.0, total_nul),
        )
    };
    py.detach(|| fill_text(&pages, text_buf, nul_buf));
    let (lengths, valid) = row_info(&pages, pages.iter().map(|p| p.lens.len()).sum());
    Ok((text, text_nul, lengths.into_pyarray(py), valid.map(|v| v.into_pyarray(py))))
}

/// True when `data` holds a NUL byte (it could not be split on NUL).
#[pyfunction]
fn has_nul(py: Python<'_>, data: &Bound<'_, PyBytes>) -> bool {
    let bytes = data.as_bytes();
    py.detach(|| contains_nul(bytes))
}

/// Cut each kept document's ids into its slot of `values` (`take` ids, then `eos` when `add_eos`), on rayon.
fn fill_ids<T: Copy + Send + Sync>(
    values: &mut [T],
    kept: &[(usize, usize, usize)],
    flat: &[u32],
    eos: T,
    add_eos: bool,
    conv: impl Fn(u32) -> T + Sync,
) {
    let parts = carve(values, kept.iter().map(|k| k.2));
    parts.into_par_iter().zip(kept.par_iter()).for_each(|(dst, &(start, take, _))| {
        for (d, &s) in dst.iter_mut().zip(&flat[start..start + take]) {
            *d = conv(s);
        }
        if add_eos {
            dst[take] = eos;
        }
    });
}

/// Halo's id columns from gigatoken's output: each document's ids cut to `cap` (when >= 0), `eos` appended (when
/// >= 0), documents left empty dropped. Returns `(input_ids, attention_mask, offsets int32)`: the ids are int32 when
/// every id of `flat` and `eos` fit, int64 otherwise, and the mask is int64 ones, or None unless `with_mask`.
#[pyfunction]
#[pyo3(signature = (flat, counts, cap, eos, with_mask=true))]
fn assemble<'py>(
    py: Python<'py>,
    flat: PyReadonlyArray1<'py, u32>,
    counts: PyReadonlyArray1<'py, i64>,
    cap: i64,
    eos: i64,
    with_mask: bool,
) -> PyResult<(Bound<'py, PyAny>, Option<Bound<'py, PyArray1<i64>>>, Bound<'py, PyArray1<i32>>)> {
    let flat = flat.as_slice()?;
    let counts = counts.as_slice()?;
    let add_eos = eos >= 0;
    let mut starts = Vec::with_capacity(counts.len());
    let mut kept = Vec::with_capacity(counts.len()); // (start in flat, ids kept, doc length)
    let (mut pos, mut total) = (0usize, 0usize);
    for &c in counts {
        let c = c as usize;
        let take = if cap >= 0 { c.min(cap as usize) } else { c };
        let len = take + add_eos as usize;
        if len > 0 {
            starts.push(total);
            kept.push((pos, take, len));
            total += len;
        }
        pos += c;
    }
    if pos != flat.len() || total >= i32::MAX as usize {
        return Err(PyValueError::new_err("counts do not match the flat ids, or the ids overflow int32 offsets"));
    }
    let wide = py.detach(|| flat.par_iter().copied().max().unwrap_or(0)) as i64 >= 1 << 31 || eos >= 1 << 31;
    let mut offsets: Vec<i32> = starts.iter().map(|&s| s as i32).collect();
    offsets.push(total as i32);
    let mut ones = if with_mask { vec![0i64; total] } else { Vec::new() };
    let ids: Bound<'py, PyAny> = if wide {
        let mut values = vec![0i64; total];
        py.detach(|| {
            fill_ids(&mut values, &kept, flat, eos, add_eos, |s| s as i64);
            ones.par_chunks_mut(1 << 16).for_each(|c| c.fill(1));
        });
        values.into_pyarray(py).into_any()
    } else {
        let mut values = vec![0i32; total];
        py.detach(|| {
            fill_ids(&mut values, &kept, flat, eos as i32, add_eos, |s| s as i32);
            ones.par_chunks_mut(1 << 16).for_each(|c| c.fill(1));
        });
        values.into_pyarray(py).into_any()
    };
    let mask = if with_mask { Some(ones.into_pyarray(py)) } else { None };
    Ok((ids, mask, offsets.into_pyarray(py)))
}

/// The ids and id counts of the documents in `regions` (split on `separator`), on every core, by the code path of
/// gigatoken's own batch encode (`encode_batch` of a `BytesSource`, or of a list of texts).
fn encode_regions(
    workers: &WorkerPool,
    tokenizer: &HfTokenizer,
    regions: &[&[u8]],
    separator: Option<Vec<u8>>,
) -> (Vec<u32>, Vec<i64>) {
    let format = DocFormat::Text { separator };
    match tokenizer {
        HfTokenizer::Bpe(tokenizer) => encode_files_docs(workers, tokenizer, regions, &format),
        HfTokenizer::SentencePiece(tokenizer) => sp_encode_files_docs(tokenizer, regions, &format),
    }
}

/// What the early start leaves: the decoded text column (see `decode_text`) and the ids and counts of its documents.
struct Early {
    text: Vec<u8>,
    lengths: Vec<u32>,
    valid: Option<Vec<u8>>,
    ids: Vec<u32>,
    counts: Vec<i64>,
}

type EarlyOut<'py> = (
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<u32>>,
    Option<Bound<'py, PyArray1<u8>>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<i64>>,
);

/// A gigatoken encoder, and the thread still producing its `Early` result when it came from `start_build`.
#[pyclass]
struct Encoder {
    tokenizer: Arc<HfTokenizer>,
    workers: WorkerPool,
    early: Mutex<Option<JoinHandle<Option<Early>>>>,
}

#[pymethods]
impl Encoder {
    /// Ids and id count of every text, in order.
    fn encode_texts<'py>(&self, py: Python<'py>, texts: Vec<String>) -> (Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<i64>>) {
        let regions: Vec<&[u8]> = texts.iter().map(|t| t.as_bytes()).collect();
        let (ids, counts) = py.detach(|| encode_regions(&self.workers, &self.tokenizer, &regions, None));
        (ids.into_pyarray(py), counts.into_pyarray(py))
    }

    /// Ids and id count of every non-empty piece of `documents` between NULs (documents that are valid UTF-8).
    fn encode_documents<'py>(&self, py: Python<'py>, documents: &[u8]) -> (Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<i64>>) {
        let (ids, counts) = py.detach(|| encode_regions(&self.workers, &self.tokenizer, &[documents], Some(vec![0])));
        (ids.into_pyarray(py), counts.into_pyarray(py))
    }

    /// `(text, lengths, valid, ids, counts)` of the column `start_build` decoded and encoded (waits for it to end), or
    /// None when there was none, it could not be read, held a NUL byte, or its thread panicked. Taken once.
    fn take_early<'py>(&self, py: Python<'py>) -> Option<EarlyOut<'py>> {
        let thread = self.early.lock().ok()?.take()?;
        let e = py.detach(|| thread.join()).ok()??;
        Some((
            e.text.into_pyarray(py),
            e.lengths.into_pyarray(py),
            e.valid.map(|v| v.into_pyarray(py)),
            e.ids.into_pyarray(py),
            e.counts.into_pyarray(py),
        ))
    }
}

type Built = Result<(Arc<HfTokenizer>, Vec<u8>), String>;

/// `json` without the whitespace between its tokens (the compact form `tokenizers` serializes), strings untouched.
fn compact_json(json: &[u8]) -> Vec<u8> {
    let (mut out, mut in_string, mut escaped) = (Vec::with_capacity(json.len()), false, false);
    for &b in json {
        if in_string {
            (escaped, in_string) = (!escaped && b == b'\\', escaped || b != b'"');
        } else if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
            continue;
        } else {
            in_string = b == b'"';
        }
        out.push(b);
    }
    out
}

/// The end of the JSON value that starts at `i` of compact `b` (at a `,`, `}` or `]` for a scalar).
fn skip_value(b: &[u8], mut i: usize) -> usize {
    let (mut depth, mut in_string, mut escaped) = (0usize, false, false);
    while i < b.len() {
        let c = b[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if c == b'\\' {
                escaped = true;
            } else if c == b'"' {
                in_string = false;
                if depth == 0 {
                    return i + 1;
                }
            }
        } else {
            match c {
                b'"' => in_string = true,
                b'{' | b'[' => depth += 1,
                b'}' | b']' if depth == 0 => return i,
                b'}' | b']' => {
                    depth -= 1;
                    if depth == 0 {
                        return i + 1;
                    }
                }
                b',' if depth == 0 => return i,
                _ => {}
            }
        }
        i += 1;
    }
    i
}

/// Compact tokenizer JSON without what cannot change an id: the decoder, truncation and padding (top level) and the
/// offset-only `trim_offsets` flags below the other sections (a tokenizer class that edits its backend on loading sets
/// them, Qwen's does). The model and the added tokens are copied as they are: their keys are vocabulary.
fn ids_view(b: &[u8], mut i: usize, top: bool, out: &mut Vec<u8>) -> usize {
    let (open, close) = match b[i] {
        b'{' => (b'{', b'}'),
        b'[' => (b'[', b']'),
        _ => {
            let end = skip_value(b, i);
            out.extend_from_slice(&b[i..end]);
            return end;
        }
    };
    out.push(open);
    i += 1;
    let mut first = true;
    while b[i] != close {
        if b[i] == b',' {
            i += 1;
        }
        let (member, mut value, mut keep) = (i, i, true);
        if open == b'{' {
            let key_end = skip_value(b, i);
            let key = &b[i + 1..key_end - 1];
            value = key_end + 1;
            keep = !(if top { matches!(key, b"decoder" | b"truncation" | b"padding") } else { key == b"trim_offsets" });
            if top && matches!(key, b"model" | b"added_tokens") {
                let end = skip_value(b, value);
                if !first {
                    out.push(b',');
                }
                first = false;
                out.extend_from_slice(&b[member..end]);
                i = end;
                continue;
            }
        }
        if keep {
            if !first {
                out.push(b',');
            }
            first = false;
            out.extend_from_slice(&b[member..value]);
            i = ids_view(b, value, false, out);
        } else {
            i = skip_value(b, value);
        }
    }
    out.push(close);
    i + 1
}

/// An encoder being built from a tokenizer.json on a Rust thread, so the build (and the decode and encode of the text
/// column, when `start_build` was given one) runs beside Python code that holds the GIL.
#[pyclass]
struct EncoderBuild {
    built: Mutex<Receiver<Built>>,
    early: Option<JoinHandle<Option<Early>>>,
}

#[pymethods]
impl EncoderBuild {
    /// The built encoder, provided `expected` (the loaded tokenizer's own compact JSON) is byte for byte the file the
    /// encoder was built from, less its formatting whitespace; raises otherwise, and when the build failed. It does not
    /// wait for the text column.
    fn finish(&mut self, py: Python<'_>, expected: &str) -> PyResult<Encoder> {
        let built = py.detach(|| self.built.lock().map_err(|_| ())?.recv().map_err(|_| ()));
        let (tokenizer, json) = built
            .map_err(|_| PyValueError::new_err("the build thread failed"))?
            .map_err(PyValueError::new_err)?;
        let same_ids = |a: &[u8], b: &[u8]| {
            let (mut x, mut y) = (Vec::new(), Vec::new());
            ids_view(a, 0, true, &mut x);
            ids_view(b, 0, true, &mut y);
            x == y
        };
        if json != expected.as_bytes() && !same_ids(&json, expected.as_bytes()) {
            return Err(PyValueError::new_err("the loaded tokenizer is not its tokenizer.json"));
        }
        Ok(Encoder { tokenizer, workers: WorkerPool::new(), early: Mutex::new(self.early.take()) })
    }
}

/// A decoded text column in Rust buffers: `decode_text`'s four results.
struct DecodedVecs {
    text: Vec<u8>,
    text_nul: Vec<u8>,
    lengths: Vec<u32>,
    valid: Option<Vec<u8>>,
}

/// `decode_text` without Python: the buffers are Rust vectors, and a NUL byte in the text is an error.
fn decode_vecs(file: &str, chunks: &[parquet::Chunk], max_def: u8) -> Result<DecodedVecs, String> {
    let pages = parquet::decode_column(file, chunks, max_def)?;
    let (total, total_nul) = page_sizes(&pages);
    let (mut text, mut text_nul) = (vec![0u8; total], vec![0u8; total_nul]);
    fill_text(&pages, &mut text, &mut text_nul);
    if contains_nul(&text) {
        return Err("the text holds a NUL byte".into());
    }
    let (lengths, valid) = row_info(&pages, pages.iter().map(|p| p.lens.len()).sum());
    Ok(DecodedVecs { text, text_nul, lengths, valid })
}

/// Start building the encoder of the tokenizer.json at `path`; given `text` (the arguments of `decode_text`), also
/// decode that column beside the build and encode it as soon as both are done.
#[pyfunction]
#[pyo3(signature = (path, text=None))]
fn start_build(path: String, text: Option<(String, Vec<parquet::Chunk>, u8)>) -> EncoderBuild {
    let (send, built) = mpsc::channel();
    let decoding = text.map(|(file, chunks, max_def)| {
        std::thread::spawn(move || decode_vecs(&file, &chunks, max_def))
    });
    let early = std::thread::spawn(move || {
        let outcome: Built = std::fs::read(path).map_err(|e| e.to_string()).and_then(|json| {
            let tokenizer = load_hf_slice(&json).map_err(|e| e.to_string())?;
            Ok((Arc::new(tokenizer), compact_json(&json)))
        });
        let tokenizer = outcome.as_ref().ok().map(|(tokenizer, _)| tokenizer.clone());
        let _ = send.send(outcome);
        let (tokenizer, decoded) = (tokenizer?, decoding?.join().ok()?.ok()?);
        let (ids, counts) = encode_regions(&WorkerPool::new(), &tokenizer, &[&decoded.text_nul], Some(vec![0]));
        Some(Early { text: decoded.text, lengths: decoded.lengths, valid: decoded.valid, ids, counts })
    });
    EncoderBuild { built: Mutex::new(built), early: Some(early) }
}

#[pymodule]
fn fused_tokenize(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decode_text, m)?)?;
    m.add_function(wrap_pyfunction!(has_nul, m)?)?;
    m.add_function(wrap_pyfunction!(assemble, m)?)?;
    m.add_function(wrap_pyfunction!(start_build, m)?)?;
    pack::register(m)?;
    Ok(())
}
