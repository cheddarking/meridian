//! Thin safe wrapper around system `libz` (`compress2` / `uncompress`).

use std::ffi::{c_int, c_ulong};

const Z_OK: c_int = 0;
const Z_BUF_ERROR: c_int = -5;

extern "C" {
    fn compress2(
        dest: *mut u8,
        dest_len: *mut c_ulong,
        source: *const u8,
        source_len: c_ulong,
        level: c_int,
    ) -> c_int;

    fn compressBound(source_len: c_ulong) -> c_ulong;

    fn uncompress(
        dest: *mut u8,
        dest_len: *mut c_ulong,
        source: *const u8,
        source_len: c_ulong,
    ) -> c_int;
}

pub fn compress_zlib(data: &[u8], level: i32) -> Result<Vec<u8>, String> {
    let bound = unsafe { compressBound(data.len() as c_ulong) } as usize;
    let mut out = vec![0u8; bound.max(16)];
    let mut out_len = out.len() as c_ulong;
    let src_ptr = if data.is_empty() {
        [].as_ptr()
    } else {
        data.as_ptr()
    };
    let rc = unsafe {
        compress2(
            out.as_mut_ptr(),
            &mut out_len,
            src_ptr,
            data.len() as c_ulong,
            level as c_int,
        )
    };
    if rc != Z_OK {
        return Err(format!("zlib compress2 failed with code {rc}"));
    }
    out.truncate(out_len as usize);
    Ok(out)
}

pub fn decompress_zlib(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let mut cap = (data.len() * 4).max(1024);
    for _ in 0..16 {
        let mut out = vec![0u8; cap];
        let mut out_len = out.len() as c_ulong;
        let rc = unsafe {
            uncompress(
                out.as_mut_ptr(),
                &mut out_len,
                data.as_ptr(),
                data.len() as c_ulong,
            )
        };
        if rc == Z_OK {
            out.truncate(out_len as usize);
            return Ok(out);
        }
        if rc != Z_BUF_ERROR {
            return Err(format!("zlib uncompress failed with code {rc}"));
        }
        cap = cap.saturating_mul(2);
    }
    Err("zlib uncompress exceeded buffer growth limit".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zlib_roundtrip_large_table() {
        let raw = (0..5000)
            .map(|i| format!("indie-site-{i}.net"))
            .collect::<Vec<_>>()
            .join("\n");
        let compressed = compress_zlib(raw.as_bytes(), 9).unwrap();
        assert!(compressed.len() < raw.len());
        let restored = decompress_zlib(&compressed).unwrap();
        assert_eq!(restored, raw.as_bytes());
    }
}
