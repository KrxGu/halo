//! Parallel parquet text-column decode and the id assembly that feeds Halo's text tokenization.
//!
//! `decode_text` reads one BYTE_ARRAY column chunk of a v1-data-page parquet file (snappy or uncompressed; PLAIN,
//! PLAIN_DICTIONARY or RLE_DICTIONARY values; at most one definition level) page by page on rayon, and returns the
//! documents twice: concatenated (the Arrow string buffer) and each followed by a NUL (a gigatoken BytesSource).
//! Anything else raises, and the Python side falls back to pyarrow. `assemble` turns gigatoken's flat ids and
//! per-document counts into Halo's truncated, EOS-terminated int64 `input_ids` and `attention_mask` columns.
use numpy::{IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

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
    let text = PyBytes::new_with(py, total, |buf| {
        let parts = carve(buf, pages.iter().map(|p| p.data.len()));
        pages.par_iter().zip(parts).for_each(|(p, dst)| dst.copy_from_slice(&p.data));
        Ok(())
    })?;
    let text_nul = PyBytes::new_with(py, total_nul, |buf| {
        let parts = carve(buf, pages.iter().map(|p| p.data.len() + p.n_valid));
        pages.par_iter().zip(parts).for_each(|(p, dst)| p.write_nul_separated(dst));
        Ok(())
    })?;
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

/// Halo's id columns from gigatoken's output: each document's ids cut to `cap` (when >= 0), `eos` appended (when
/// >= 0), documents left empty dropped. Returns `(input_ids int64, attention_mask int64 ones, offsets int32)`.
#[pyfunction]
fn assemble<'py>(
    py: Python<'py>,
    flat: PyReadonlyArray1<'py, u32>,
    counts: PyReadonlyArray1<'py, i64>,
    cap: i64,
    eos: i64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i32>>)> {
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
    let mut offsets: Vec<i32> = starts.iter().map(|&s| s as i32).collect();
    offsets.push(total as i32);
    let mut values = vec![0i64; total];
    let mask = {
        let mut ones = vec![0i64; total];
        py.detach(|| {
            let parts = carve(&mut values, kept.iter().map(|k| k.2));
            parts.into_par_iter().zip(kept.par_iter()).for_each(|(dst, &(start, take, _))| {
                for (d, &s) in dst.iter_mut().zip(&flat[start..start + take]) {
                    *d = s as i64;
                }
                if add_eos {
                    dst[take] = eos;
                }
            });
            ones.par_chunks_mut(1 << 16).for_each(|c| c.fill(1));
        });
        ones
    };
    Ok((values.into_pyarray(py), mask.into_pyarray(py), offsets.into_pyarray(py)))
}

#[pymodule]
fn fused_tokenize(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decode_text, m)?)?;
    m.add_function(wrap_pyfunction!(has_nul, m)?)?;
    m.add_function(wrap_pyfunction!(assemble, m)?)?;
    Ok(())
}
