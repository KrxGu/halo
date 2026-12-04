//! Parallel parquet text-column decode and the id assembly that feeds Halo's text tokenization.
//!
//! `decode_text` reads one BYTE_ARRAY column chunk of a v1-data-page parquet file (snappy or uncompressed; PLAIN,
//! PLAIN_DICTIONARY or RLE_DICTIONARY values; at most one definition level) page by page on rayon, and returns the
//! documents twice: concatenated (the Arrow string buffer) and each followed by a NUL (a gigatoken BytesSource).
//! Anything else raises, and the Python side falls back to pyarrow. `assemble` turns gigatoken's flat ids and
//! per-document counts into Halo's truncated, EOS-terminated int64 `input_ids` and `attention_mask` columns.
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use std::thread::JoinHandle;

use gigatoken_rs::load_tokenizer::hf::{load_hf_slice, HfTokenizer};
use gigatoken_rs::{encode_docs_ragged, sp_encode_docs_ragged, WorkerPool};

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

/// `(text, text_nul, lengths, valid)`: documents concatenated, documents each followed by NUL (nulls omitted), the
/// byte length of every row (0 for a null), and a 1-per-valid-row mask or None when no row is null.
#[pyfunction]
fn decode_text<'py>(
    py: Python<'py>,
    path: &str,
    offset: u64,
    size: u64,
    num_values: u64,
    snappy: bool,
    max_def: u8,
) -> PyResult<Decoded<'py>> {
    let pages = py
        .detach(|| parquet::decode_column(path, offset, size, num_values, snappy, max_def))
        .map_err(PyValueError::new_err)?;
    let total: usize = pages.iter().map(|p| p.data.len()).sum();
    let total_nul: usize = pages.iter().map(|p| p.data.len() + p.n_valid).sum();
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
    py.detach(|| {
        let text_parts = carve(text_buf, pages.iter().map(|p| p.data.len()));
        let nul_parts = carve(nul_buf, pages.iter().map(|p| p.data.len() + p.n_valid));
        pages
            .par_iter()
            .zip(text_parts)
            .zip(nul_parts)
            .for_each(|((p, text_dst), nul_dst)| {
                text_dst.copy_from_slice(&p.data);
                p.write_nul_separated(nul_dst);
            });
    });
    let mut lengths = Vec::with_capacity(num_values as usize);
    let mut valid: Option<Vec<u8>> = None;
    for p in &pages {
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
    Ok((text, text_nul, lengths.into_pyarray(py), valid.map(|v| v.into_pyarray(py))))
}

/// True when `data` holds a NUL byte (it could not be split on NUL).
#[pyfunction]
fn has_nul(py: Python<'_>, data: &Bound<'_, PyBytes>) -> bool {
    let bytes = data.as_bytes();
    py.detach(|| bytes.par_chunks(1 << 22).any(|c| memchr::memchr(0, c).is_some()))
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
/// >= 0), documents left empty dropped. Returns `(input_ids, attention_mask, offsets int32)`: the ids are int64 when
/// `wide` and int32 otherwise (the caller guarantees every id and `eos` fit), and the mask is int64 ones, or None
/// unless `with_mask`.
#[pyfunction]
#[pyo3(signature = (flat, counts, cap, eos, wide=true, with_mask=true))]
fn assemble<'py>(
    py: Python<'py>,
    flat: PyReadonlyArray1<'py, u32>,
    counts: PyReadonlyArray1<'py, i64>,
    cap: i64,
    eos: i64,
    wide: bool,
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
    if !wide && eos > i32::MAX as i64 {
        return Err(PyValueError::new_err("eos does not fit int32 ids"));
    }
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

/// A gigatoken encoder: the ids and id counts of documents, on every core.
#[pyclass]
struct Encoder {
    tokenizer: HfTokenizer,
    workers: WorkerPool,
}

impl Encoder {
    fn encode<'py>(&self, py: Python<'py>, docs: Vec<&[u8]>) -> PyResult<(Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<i64>>)> {
        let (ids, counts) = py
            .detach(|| match &self.tokenizer {
                HfTokenizer::Bpe(tokenizer) => Ok(encode_docs_ragged(&self.workers, tokenizer, &docs)),
                HfTokenizer::SentencePiece(tokenizer) => docs
                    .iter()
                    .map(|d| std::str::from_utf8(d))
                    .collect::<Result<Vec<_>, _>>()
                    .map(|texts| sp_encode_docs_ragged(tokenizer, &texts)),
            })
            .map_err(|e: std::str::Utf8Error| PyValueError::new_err(e.to_string()))?;
        Ok((ids.into_pyarray(py), counts.into_pyarray(py)))
    }
}

#[pymethods]
impl Encoder {
    /// Ids and id count of every text, in order.
    fn encode_texts<'py>(&self, py: Python<'py>, texts: Vec<String>) -> PyResult<(Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<i64>>)> {
        self.encode(py, texts.iter().map(|t| t.as_bytes()).collect())
    }

    /// Ids and id count of every non-empty piece of `documents` between NULs.
    fn encode_documents<'py>(&self, py: Python<'py>, documents: &[u8]) -> PyResult<(Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<i64>>)> {
        let mut pieces = Vec::new();
        let mut start = 0;
        for end in memchr::memchr_iter(0, documents).chain([documents.len()]) {
            if end > start {
                pieces.push(&documents[start..end]);
            }
            start = end + 1;
        }
        self.encode(py, pieces)
    }
}

/// An encoder being built from a tokenizer.json on a Rust thread, so the build runs beside Python code that holds the
/// GIL.
#[pyclass]
struct EncoderBuild(Option<JoinHandle<Result<(HfTokenizer, Vec<u8>), String>>>);

#[pymethods]
impl EncoderBuild {
    /// The built encoder, provided `expected` (the loaded tokenizer's own JSON) is byte for byte the file the encoder
    /// was built from; raises otherwise, and when the build failed.
    fn finish(&mut self, py: Python<'_>, expected: &str) -> PyResult<Encoder> {
        let thread = self.0.take().ok_or_else(|| PyValueError::new_err("the build was already taken"))?;
        let (tokenizer, json) = py
            .detach(|| thread.join())
            .map_err(|_| PyValueError::new_err("the build thread panicked"))?
            .map_err(PyValueError::new_err)?;
        if json != expected.as_bytes() {
            return Err(PyValueError::new_err("the loaded tokenizer is not its tokenizer.json"));
        }
        Ok(Encoder { tokenizer, workers: WorkerPool::new() })
    }
}

/// Start building the encoder of the tokenizer.json at `path`.
#[pyfunction]
fn start_build(path: String) -> EncoderBuild {
    EncoderBuild(Some(std::thread::spawn(move || {
        let json = std::fs::read(path).map_err(|e| e.to_string())?;
        Ok((load_hf_slice(&json).map_err(|e| e.to_string())?, json))
    })))
}

#[pymodule]
fn fused_tokenize(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decode_text, m)?)?;
    m.add_function(wrap_pyfunction!(has_nul, m)?)?;
    m.add_function(wrap_pyfunction!(assemble, m)?)?;
    m.add_function(wrap_pyfunction!(start_build, m)?)?;
    Ok(())
}
