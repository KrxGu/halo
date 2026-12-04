//! Minimal parquet column-chunk reader: thrift page headers, snappy and zstd, PLAIN and dictionary BYTE_ARRAY values.
use memmap2::Mmap;
use std::io::Read;
use rayon::prelude::*;

pub struct PageOut {
    pub data: Vec<u8>,          // the valid values, concatenated
    pub lens: Vec<u32>,         // per row, 0 for a null
    pub valid: Option<Vec<u8>>, // per row 1/0, only when the page has a null
    pub n_valid: usize,
}

impl PageOut {
    /// Each valid value followed by NUL, into `dst` (exactly `data.len() + n_valid` bytes).
    pub fn write_nul_separated(&self, dst: &mut [u8]) {
        let (mut src, mut at) = (0usize, 0usize);
        for (i, &l) in self.lens.iter().enumerate() {
            if self.valid.as_ref().is_some_and(|v| v[i] == 0) {
                continue;
            }
            let l = l as usize;
            dst[at..at + l].copy_from_slice(&self.data[src..src + l]);
            dst[at + l] = 0;
            src += l;
            at += l + 1;
        }
    }
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn byte(&mut self) -> Result<u8, String> {
        let v = *self.b.get(self.p).ok_or("truncated thrift")?;
        self.p += 1;
        Ok(v)
    }
    fn varint(&mut self) -> Result<u64, String> {
        let (mut v, mut shift) = (0u64, 0);
        loop {
            let b = self.byte()?;
            v |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
            shift += 7;
            if shift > 63 {
                return Err("bad varint".into());
            }
        }
    }
    fn zigzag(&mut self) -> Result<i64, String> {
        let v = self.varint()?;
        Ok(((v >> 1) as i64) ^ -((v & 1) as i64))
    }
    fn skip(&mut self, ty: u8) -> Result<(), String> {
        match ty {
            1 | 2 => {}
            3 => self.p += 1,
            4 | 5 | 6 => {
                self.varint()?;
            }
            7 => self.p += 8,
            8 => {
                let n = self.varint()? as usize;
                self.p += n;
            }
            9 | 10 => {
                let h = self.byte()?;
                let n = if h >> 4 == 15 { self.varint()? } else { (h >> 4) as u64 };
                for _ in 0..n {
                    self.skip(h & 15)?;
                }
            }
            11 => {
                let n = self.varint()?;
                if n > 0 {
                    let kv = self.byte()?;
                    for _ in 0..n {
                        self.skip(kv >> 4)?;
                        self.skip(kv & 15)?;
                    }
                }
            }
            12 => {
                while let Some((_, t)) = self.field()? {
                    self.skip(t)?;
                }
            }
            _ => return Err("bad thrift type".into()),
        }
        if self.p > self.b.len() {
            return Err("truncated thrift".into());
        }
        Ok(())
    }
    /// Next field `(id, type)` of the struct being read, None at its stop byte. `last` is tracked by the caller.
    fn field(&mut self) -> Result<Option<(i16, u8)>, String> {
        let h = self.byte()?;
        if h == 0 {
            return Ok(None);
        }
        let id = if h >> 4 == 0 { self.zigzag()? as i16 } else { (h >> 4) as i16 };
        Ok(Some((id, h & 15)))
    }
}

#[derive(Default)]
struct Header {
    kind: i64,
    uncompressed: usize,
    compressed: usize,
    num_values: usize,
    encoding: i64,
}

fn parse_header(r: &mut Reader) -> Result<Header, String> {
    let mut h = Header::default();
    let mut last = 0i16;
    loop {
        let h0 = r.byte()?;
        if h0 == 0 {
            return Ok(h);
        }
        let ty = h0 & 15;
        last = if h0 >> 4 == 0 { r.zigzag()? as i16 } else { last + (h0 >> 4) as i16 };
        match (last, ty) {
            (1, 5) => h.kind = r.zigzag()?,
            (2, 5) => h.uncompressed = r.zigzag()? as usize,
            (3, 5) => h.compressed = r.zigzag()? as usize,
            (5, 12) | (7, 12) => {
                // data_page_header / dictionary_page_header: field 1 num_values, field 2 encoding
                let mut inner = 0i16;
                loop {
                    let i0 = r.byte()?;
                    if i0 == 0 {
                        break;
                    }
                    let it = i0 & 15;
                    inner = if i0 >> 4 == 0 { r.zigzag()? as i16 } else { inner + (i0 >> 4) as i16 };
                    match (inner, it) {
                        (1, 5) => h.num_values = r.zigzag()? as usize,
                        (2, 5) => h.encoding = r.zigzag()?,
                        _ => r.skip(it)?,
                    }
                }
            }
            (8, 12) => return Err("data page v2 is not supported".into()),
            _ => r.skip(ty)?,
        }
    }
}

/// RLE / bit-packed hybrid, `count` values of `width` bits.
fn read_hybrid(buf: &[u8], width: u32, count: usize, out: &mut Vec<u32>) -> Result<(), String> {
    let mut r = Reader { b: buf, p: 0 };
    let vbytes = width.div_ceil(8) as usize;
    let start = out.len();
    while out.len() - start < count {
        let h = r.varint()?;
        let want = count - (out.len() - start);
        if h & 1 == 0 {
            let run = ((h >> 1) as usize).min(want);
            let mut v = 0u32;
            for i in 0..vbytes {
                v |= (r.byte()? as u32) << (8 * i);
            }
            out.resize(out.len() + run, v);
        } else {
            let groups = (h >> 1) as usize;
            let n = groups * 8;
            let nbytes = groups * width as usize;
            let src = buf.get(r.p..r.p + nbytes).ok_or("truncated bit-packed run")?;
            r.p += nbytes;
            let (mut acc, mut bits, mut si) = (0u64, 0u32, 0usize);
            let mask = if width == 32 { u32::MAX } else { (1u32 << width) - 1 };
            for _ in 0..n.min(want) {
                while bits < width {
                    acc |= (*src.get(si).ok_or("truncated bit-packed run")? as u64) << bits;
                    si += 1;
                    bits += 8;
                }
                out.push((acc as u32) & mask);
                acc >>= width;
                bits -= width;
            }
        }
    }
    Ok(())
}

struct Dict {
    buf: Vec<u8>,
    entries: Vec<(u32, u32)>,
}

fn read_plain(body: &[u8], n: usize) -> Result<Vec<(u32, u32)>, String> {
    let mut entries = Vec::with_capacity(n);
    let mut p = 0usize;
    for _ in 0..n {
        let l = u32::from_le_bytes(body.get(p..p + 4).ok_or("truncated plain value")?.try_into().unwrap()) as usize;
        p += 4;
        if p + l > body.len() {
            return Err("truncated plain value".into());
        }
        entries.push((p as u32, l as u32));
        p += l;
    }
    Ok(entries)
}

fn decompress(raw: &[u8], codec: u8, expected: usize) -> Result<Vec<u8>, String> {
    if codec == 0 {
        return Ok(raw.to_vec());
    }
    let out = if codec == 2 {
        // bounded by the page header's size, so a damaged frame cannot grow without limit
        let mut out = Vec::with_capacity(expected.min(1 << 28));
        let frame = zstd::stream::read::Decoder::new(raw).map_err(|e| e.to_string())?;
        frame.take(expected as u64 + 1).read_to_end(&mut out).map_err(|e| e.to_string())?;
        out
    } else {
        snap::raw::Decoder::new().decompress_vec(raw).map_err(|e| e.to_string())?
    };
    if out.len() != expected {
        return Err("page size mismatch".into());
    }
    Ok(out)
}

fn decode_page(h: &Header, raw: &[u8], codec: u8, max_def: u8, dict: Option<&Dict>) -> Result<PageOut, String> {
    let body = decompress(raw, codec, h.uncompressed)?;
    let n = h.num_values;
    let mut p = 0usize;
    let mut valid: Option<Vec<u8>> = None;
    let mut n_valid = n;
    if max_def == 1 {
        let l = u32::from_le_bytes(body.get(0..4).ok_or("truncated levels")?.try_into().unwrap()) as usize;
        let mut lv = Vec::with_capacity(n);
        read_hybrid(body.get(4..4 + l).ok_or("truncated levels")?, 1, n, &mut lv)?;
        p = 4 + l;
        n_valid = lv.iter().filter(|&&v| v == 1).count();
        if n_valid != n {
            valid = Some(lv.iter().map(|&v| v as u8).collect());
        }
    } else if max_def > 1 {
        return Err("nested column".into());
    }
    let values = &body[p..];
    let mut data = Vec::with_capacity(body.len());
    let lens;
    let mut value_lens: Vec<u32> = Vec::with_capacity(n_valid);
    match h.encoding {
        0 => {
            let mut q = 0usize;
            for _ in 0..n_valid {
                let l = u32::from_le_bytes(values.get(q..q + 4).ok_or("truncated plain value")?.try_into().unwrap());
                q += 4;
                data.extend_from_slice(values.get(q..q + l as usize).ok_or("truncated plain value")?);
                q += l as usize;
                value_lens.push(l);
            }
        }
        2 | 8 => {
            let d = dict.ok_or("dictionary page missing")?;
            let width = *values.first().ok_or("truncated indices")? as u32;
            let mut idx = Vec::with_capacity(n_valid);
            read_hybrid(&values[1..], width, n_valid, &mut idx)?;
            for i in idx {
                let (s, l) = *d.entries.get(i as usize).ok_or("dictionary index out of range")?;
                data.extend_from_slice(&d.buf[s as usize..(s + l) as usize]);
                value_lens.push(l);
            }
        }
        e => return Err(format!("unsupported encoding {e}")),
    }
    match &valid {
        None => lens = value_lens,
        Some(v) => {
            let mut it = value_lens.into_iter();
            lens = v.iter().map(|&ok| if ok == 1 { it.next().unwrap_or(0) } else { 0 }).collect();
        }
    }
    if std::str::from_utf8(&data).is_err() {
        return Err("invalid UTF-8".into());
    }
    Ok(PageOut { data, lens, valid, n_valid })
}

/// One column chunk: `(offset, size, num_values, codec)`, codec 0 uncompressed, 1 snappy, 2 zstd.
pub type Chunk = (u64, u64, u64, u8);

fn decode_chunk(map: &[u8], (offset, size, num_values, codec): Chunk, max_def: u8) -> Result<Vec<PageOut>, String> {
    let end = offset.checked_add(size).filter(|&e| e <= map.len() as u64).ok_or("column chunk outside the file")? as usize;
    let mut pos = offset as usize;
    let mut dict: Option<Dict> = None;
    let mut pages: Vec<(Header, &[u8])> = Vec::new();
    while pos < end {
        let mut r = Reader { b: &map[pos..end], p: 0 };
        let h = parse_header(&mut r)?;
        let body_start = pos + r.p;
        let body = map.get(body_start..body_start + h.compressed).ok_or("page outside the chunk")?;
        pos = body_start + h.compressed;
        match h.kind {
            2 => {
                let buf = decompress(body, codec, h.uncompressed)?;
                let entries = read_plain(&buf, h.num_values)?;
                dict = Some(Dict { buf, entries });
            }
            0 => pages.push((h, body)),
            k => return Err(format!("unsupported page type {k}")),
        }
    }
    let out: Result<Vec<PageOut>, String> =
        pages.par_iter().map(|(h, body)| decode_page(h, body, codec, max_def, dict.as_ref())).collect();
    let out = out?;
    let rows: usize = out.iter().map(|p| p.lens.len()).sum();
    if rows as u64 != num_values {
        return Err("decoded row count differs from the column's value count".into());
    }
    Ok(out)
}

/// Decode the column chunks of `path` (one per row group, each with its own dictionary page) into one `PageOut` per
/// data page, in order: chunks and pages are decoded in parallel.
pub fn decode_column(path: &str, chunks: &[Chunk], max_def: u8) -> Result<Vec<PageOut>, String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let map = unsafe { Mmap::map(&file) }.map_err(|e| e.to_string())?;
    let per_chunk: Result<Vec<Vec<PageOut>>, String> =
        chunks.par_iter().map(|&chunk| decode_chunk(&map, chunk, max_def)).collect();
    Ok(per_chunk?.into_iter().flatten().collect())
}
