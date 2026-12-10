//! Panic-safe C-ABI interface exposing `MeridianIndex` to Python (`oracle1/rust_bridge.py`).

use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::index::{CrawlDoc, MeridianIndex};

pub struct MeridianIndexHandle {
    inner: MeridianIndex,
}

unsafe fn slice_from_offsets<'a>(
    data: *const u8,
    offsets: *const u64,
    n: usize,
) -> Result<Vec<&'a str>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if offsets.is_null() {
        return Err("null offsets pointer".to_string());
    }
    let offs = std::slice::from_raw_parts(offsets, n + 1);
    let total_bytes = offs[n] as usize;
    let buf = if total_bytes == 0 {
        &[][..]
    } else {
        if data.is_null() {
            return Err("null data pointer for non-empty offsets".to_string());
        }
        std::slice::from_raw_parts(data, total_bytes)
    };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let s = offs[i] as usize;
        let e = offs[i + 1] as usize;
        if e < s || e > buf.len() {
            return Err("invalid offset bounds".to_string());
        }
        let text = std::str::from_utf8(&buf[s..e]).map_err(|err| err.to_string())?;
        out.push(text);
    }
    Ok(out)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_index_build(
    n: usize,
    dim: usize,
    doc_ids_ptr: *const u32,
    authorities_ptr: *const f32,
    embeddings_ptr: *const f32,
    urls_data: *const u8,
    urls_offsets: *const u64,
    domains_data: *const u8,
    domains_offsets: *const u64,
    texts_data: *const u8,
    texts_offsets: *const u64,
) -> *mut MeridianIndexHandle {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if n == 0 || dim == 0 || doc_ids_ptr.is_null() || authorities_ptr.is_null() || embeddings_ptr.is_null() {
            return std::ptr::null_mut();
        }
        let doc_ids = std::slice::from_raw_parts(doc_ids_ptr, n);
        let authorities = std::slice::from_raw_parts(authorities_ptr, n);
        let embeddings = std::slice::from_raw_parts(embeddings_ptr, n * dim);

        let Ok(urls) = slice_from_offsets(urls_data, urls_offsets, n) else {
            return std::ptr::null_mut();
        };
        let Ok(domains) = slice_from_offsets(domains_data, domains_offsets, n) else {
            return std::ptr::null_mut();
        };
        let Ok(texts) = slice_from_offsets(texts_data, texts_offsets, n) else {
            return std::ptr::null_mut();
        };

        let mut docs = Vec::with_capacity(n);
        for i in 0..n {
            docs.push(CrawlDoc {
                doc_id: doc_ids[i],
                url: urls[i],
                domain: domains[i],
                authority: authorities[i],
                text: texts[i],
                embedding: &embeddings[i * dim..(i + 1) * dim],
            });
        }
        match MeridianIndex::build(&docs, dim, None) {
            Ok(idx) => Box::into_raw(Box::new(MeridianIndexHandle { inner: idx })),
            Err(err) => {
                eprintln!("meridian-compress error: {err}");
                std::ptr::null_mut()
            }
        }
    }));
    res.unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn meridian_index_serialize(
    handle: *const MeridianIndexHandle,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out_ptr.is_null() || out_len.is_null() {
            return -1;
        }
        match (&*handle).inner.serialize() {
            Ok(bytes) => {
                let boxed = bytes.into_boxed_slice();
                let len = boxed.len();
                let raw = Box::into_raw(boxed) as *mut u8;
                *out_ptr = raw;
                *out_len = len;
                0
            }
            Err(_) => -2,
        }
    }));
    res.unwrap_or(-3)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_bytes_free(ptr: *mut u8, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() {
            let slice_ptr = std::ptr::slice_from_raw_parts_mut(ptr, len);
            drop(Box::from_raw(slice_ptr));
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn meridian_index_deserialize(
    blob_ptr: *const u8,
    blob_len: usize,
) -> *mut MeridianIndexHandle {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if blob_ptr.is_null() || blob_len == 0 {
            return std::ptr::null_mut();
        }
        let blob = std::slice::from_raw_parts(blob_ptr, blob_len);
        match MeridianIndex::deserialize(blob) {
            Ok(idx) => Box::into_raw(Box::new(MeridianIndexHandle { inner: idx })),
            Err(err) => {
                eprintln!("meridian-compress error: {err}");
                std::ptr::null_mut()
            }
        }
    }));
    res.unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn meridian_index_search(
    handle: *const MeridianIndexHandle,
    query_vec_ptr: *const f32,
    dim: usize,
    tokens_data: *const u8,
    tokens_offsets: *const u64,
    num_tokens: usize,
    top_k: usize,
    out_doc_ids: *mut u32,
    out_count: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || query_vec_ptr.is_null() || out_doc_ids.is_null() || out_count.is_null() {
            return -1;
        }
        let qv = std::slice::from_raw_parts(query_vec_ptr, dim);
        let toks = match slice_from_offsets(tokens_data, tokens_offsets, num_tokens) {
            Ok(v) => v,
            Err(_) => return -2,
        };
        let ranked = (&*handle).inner.search(qv, &toks, top_k);
        let cnt = ranked.len().min(top_k);
        let out_slice = std::slice::from_raw_parts_mut(out_doc_ids, cnt);
        out_slice.copy_from_slice(&ranked[..cnt]);
        *out_count = cnt;
        0
    }));
    res.unwrap_or(-3)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_index_doc_count(handle: *const MeridianIndexHandle) -> usize {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return 0;
        }
        (&*handle).inner.doc_ids.len()
    }));
    res.unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_index_copy_doc_ids_and_mdl(
    handle: *const MeridianIndexHandle,
    out_doc_ids: *mut u32,
    out_mdl: *mut f32,
    max_len: usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out_doc_ids.is_null() || out_mdl.is_null() {
            return -1;
        }
        let idx = &(&*handle).inner;
        let n = idx.doc_ids.len();
        if max_len < n {
            return -2;
        }
        std::slice::from_raw_parts_mut(out_doc_ids, n).copy_from_slice(&idx.doc_ids);
        std::slice::from_raw_parts_mut(out_mdl, n).copy_from_slice(&idx.mdl_surprisals);
        0
    }));
    res.unwrap_or(-3)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_index_free(handle: *mut MeridianIndexHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            drop(Box::from_raw(handle));
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_strings(items: &[&str]) -> (Vec<u8>, Vec<u64>) {
        let mut data = Vec::new();
        let mut offsets = Vec::with_capacity(items.len() + 1);
        offsets.push(0);
        for s in items {
            data.extend_from_slice(s.as_bytes());
            offsets.push(data.len() as u64);
        }
        (data, offsets)
    }

    #[test]
    fn ffi_build_serialize_deserialize_and_search_roundtrip() {
        let n = 80usize;
        let dim = 16usize;
        let mut doc_ids = Vec::with_capacity(n);
        let mut auths = Vec::with_capacity(n);
        let mut embs = vec![0.0f32; n * dim];
        let mut urls_s = Vec::with_capacity(n);
        let mut doms_s = Vec::with_capacity(n);
        let mut texts_s = Vec::with_capacity(n);

        for i in 0..n {
            doc_ids.push(i as u32);
            let is_slop = i % 3 == 2;
            auths.push(if is_slop { 0.8 } else { 0.0 });
            let dom = format!("dom{}.org", if is_slop { 0 } else { i });
            urls_s.push(format!("https://{dom}/p/{i}"));
            doms_s.push(dom);
            texts_s.push(if is_slop {
                "scalable digital landscape best practices overview guide".to_string()
            } else {
                format!("kernel_{i} trace_{i} unique_sym_{i} perf_{i} benchmark_{i}")
            });
            embs[i * dim + (i % dim)] = 1.0;
        }
        let u_refs: Vec<&str> = urls_s.iter().map(|s| s.as_str()).collect();
        let d_refs: Vec<&str> = doms_s.iter().map(|s| s.as_str()).collect();
        let t_refs: Vec<&str> = texts_s.iter().map(|s| s.as_str()).collect();
        let (ud, uo) = pack_strings(&u_refs);
        let (dd, doff) = pack_strings(&d_refs);
        let (td, to) = pack_strings(&t_refs);

        unsafe {
            let h = meridian_index_build(
                n,
                dim,
                doc_ids.as_ptr(),
                auths.as_ptr(),
                embs.as_ptr(),
                ud.as_ptr(),
                uo.as_ptr(),
                dd.as_ptr(),
                doff.as_ptr(),
                td.as_ptr(),
                to.as_ptr(),
            );
            assert!(!h.is_null());

            let mut blob_ptr: *mut u8 = std::ptr::null_mut();
            let mut blob_len: usize = 0;
            assert_eq!(meridian_index_serialize(h, &mut blob_ptr, &mut blob_len), 0);
            assert!(!blob_ptr.is_null());
            assert!(blob_len > 0);
            let blob = std::slice::from_raw_parts(blob_ptr, blob_len).to_vec();
            meridian_bytes_free(blob_ptr, blob_len);
            meridian_index_free(h);

            let h2 = meridian_index_deserialize(blob.as_ptr(), blob.len());
            assert!(!h2.is_null());
            assert_eq!(meridian_index_doc_count(h2), n);

            let mut out_ids = vec![0u32; n];
            let mut out_mdl = vec![0.0f32; n];
            assert_eq!(
                meridian_index_copy_doc_ids_and_mdl(h2, out_ids.as_mut_ptr(), out_mdl.as_mut_ptr(), n),
                0
            );

            let q_toks = ["trace_0", "unique_sym_0"];
            let (qd, qo) = pack_strings(&q_toks);
            let mut ranked = vec![0u32; 10];
            let mut cnt = 0usize;
            assert_eq!(
                meridian_index_search(
                    h2,
                    embs[..dim].as_ptr(),
                    dim,
                    qd.as_ptr(),
                    qo.as_ptr(),
                    q_toks.len(),
                    10,
                    ranked.as_mut_ptr(),
                    &mut cnt,
                ),
                0
            );
            assert!(cnt > 0);
            assert!(ranked[..cnt].contains(&0));
            meridian_index_free(h2);
        }
    }
}
