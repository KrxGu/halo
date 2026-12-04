//! Best-fit-decreasing packing of one int32 id column, on every core: the native twin of `_pack_bfd_truncating`
//! (coordinated_map.py), whose bins it reproduces batch for batch. Documents longer than the row are cut, empty ones
//! dropped, and each `batch_rows` documents are packed alone, as TRL packs each batch of its map.
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::{BTreeMap, VecDeque};

/// One batch's bins: each is its documents (indices into the table) and its token total.
fn pack_batch(lengths: &[u32], first: usize, seq: u32) -> Vec<(Vec<u32>, u32)> {
    let mut order: Vec<u32> = (0..lengths.len() as u32).filter(|&i| lengths[i as usize] > 0).collect();
    order.sort_by_key(|&i| Reverse(lengths[i as usize])); // stable: ties stay in input order
    let mut bins: Vec<(Vec<u32>, u32)> = Vec::new();
    let mut open: BTreeMap<u32, VecDeque<usize>> = BTreeMap::new(); // room left -> bins with it, oldest first
    for i in order {
        let len = lengths[i as usize];
        let fullest = open.range(len..seq).next().map(|(&room, _)| room);
        let bin = match fullest {
            Some(room) => {
                let queue = open.get_mut(&room).unwrap();
                let bin = queue.pop_front().unwrap();
                if queue.is_empty() {
                    open.remove(&room);
                }
                bin
            }
            None => {
                bins.push((Vec::new(), 0));
                bins.len() - 1
            }
        };
        bins[bin].0.push((first + i as usize) as u32);
        bins[bin].1 += len;
        if bins[bin].1 < seq {
            open.entry(seq - bins[bin].1).or_default().push_back(bin);
        }
    }
    bins
}

/// `(ids, id_offsets, document_offsets, lengths)` of the packed rows: their ids, the offsets of each row in them, the
/// offsets of each row's documents in `lengths`, and the (cut) length of every document in row order.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn pack_bfd<'py>(
    py: Python<'py>,
    ids: PyReadonlyArray1<'py, i32>,
    offsets: PyReadonlyArray1<'py, i32>,
    seq_length: u32,
    batch_rows: usize,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<i32>>)> {
    let (ids, offsets) = (ids.as_slice()?, offsets.as_slice()?);
    let rows = offsets.len().saturating_sub(1);
    if batch_rows == 0 || offsets.first().is_none_or(|&o| o < 0) || offsets.windows(2).any(|w| w[1] < w[0]) || *offsets.last().unwrap() as usize > ids.len() {
        return Err(PyValueError::new_err("offsets do not describe the ids"));
    }
    let length = |d: usize| ((offsets[d + 1] - offsets[d]) as u32).min(seq_length);
    let (ids_out, id_offsets, document_offsets, lengths) = py.detach(|| {
        let lengths: Vec<u32> = (0..rows).into_par_iter().map(length).collect();
        let starts: Vec<usize> = (0..rows).step_by(batch_rows).collect();
        let bins: Vec<(Vec<u32>, u32)> = starts
            .par_iter()
            .map(|&first| pack_batch(&lengths[first..(first + batch_rows).min(rows)], first, seq_length))
            .collect::<Vec<_>>()
            .into_iter()
            .flatten()
            .collect();
        let mut id_offsets = Vec::with_capacity(bins.len() + 1);
        let mut document_offsets = Vec::with_capacity(bins.len() + 1);
        let (mut tokens, mut documents) = (0usize, 0usize);
        for (docs, total) in &bins {
            id_offsets.push(tokens);
            document_offsets.push(documents);
            tokens += *total as usize;
            documents += docs.len();
        }
        id_offsets.push(tokens);
        document_offsets.push(documents);
        let mut ids_out = vec![0i32; tokens];
        let mut rest = ids_out.as_mut_slice();
        let mut parts = Vec::with_capacity(bins.len());
        for (docs, total) in &bins {
            let (head, tail) = rest.split_at_mut(*total as usize);
            parts.push((docs, head));
            rest = tail;
        }
        parts.into_par_iter().with_min_len(16).for_each(|(docs, mut dst)| {
            for &d in docs {
                let d = d as usize;
                let (head, tail) = dst.split_at_mut(lengths[d] as usize);
                head.copy_from_slice(&ids[offsets[d] as usize..offsets[d] as usize + head.len()]);
                dst = tail;
            }
        });
        let packed_lengths: Vec<u32> = bins.iter().flat_map(|(docs, _)| docs.iter().map(|&d| lengths[d as usize])).collect();
        (ids_out, id_offsets, document_offsets, packed_lengths)
    });
    if ids_out.len() >= i32::MAX as usize {
        return Err(PyValueError::new_err("the packed ids overflow int32 offsets"));
    }
    let narrow = |v: Vec<usize>| v.into_iter().map(|x| x as i32).collect::<Vec<_>>().into_pyarray(py);
    let lengths: Vec<i32> = lengths.into_iter().map(|x| x as i32).collect();
    Ok((ids_out.into_pyarray(py), narrow(id_offsets), narrow(document_offsets), lengths.into_pyarray(py)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pack_bfd, m)?)
}
