# RFC-001: `meridian-compress` `MRD1` Wire Format & C-ABI Contract

- **Status:** Frozen for Phase B (`crates/meridian-compress`)
- **Reference Prototype:** `oracle1/candidate.py`
- **Oracle Gates:** Stage-0 `Oracle #1` (`< 100 B/page`, `Recall@20 > 0.90`, `SlopRej > 0.95`, `IndieDisc > 0.50`)

## 1. Binary Container Layout (`MRD1` v1)

All multi-byte integers and IEEE-754 floats are **little-endian**. `dim` must be divisible by `8`.
No trailing bytes may remain after `mdl_u8`.

| Offset / Size | Field | Encoding | Notes |
| :--- | :--- | :--- | :--- |
| `0..4` (`4 B`) | `magic` | `b"MRD1"` | File magic |
| `4..5` (`1 B`) | `version` | `u8` (`1`) | Format version |
| `5..39` (`34 B`) | Core Header | `n (u32), dim (u32), rot_seed (u32), num_cells (u16), num_domains (u16), n_probe (u16), k_hashes (u32), dom_len (u32), path_len (u32), common_cnt (u32)` | `39 B` total with magic+version |
| `39..43` (`4 B`) | Extra Params | `max_per_domain_final (u8), max_per_domain_track_b (u8), track_b_slots (u8), top_rare_per_doc (u8)` | Default `(14, 2, 12, 10)` |
| `num_cells * 4 B` | `c_scales` | `f32[num_cells]` | Centroid dequantization scales |
| `num_cells * dim B` | `c_i8` | `i8[num_cells, dim]` | Row-major quantized cell centroids (`c_i8 * c_scales`) |
| `dom_len B` | `domain_blob` | zlib level-9 UTF-8 | `"\n"`-joined unique domain table |
| `path_len B` | `path_blob` | zlib level-9 UTF-8 | `"\n"`-joined domain-relative URL suffixes |
| `common_cnt * 4 B` | `common_token_hashes` | `u32[common_cnt]` | Sorted 32-bit BLAKE2b token hashes (`df >= rare_cutoff`) |
| `n * 4 B` | `doc_ids` | `u32[n]` | Document identifiers |
| `n * 2 B` | `cell_ids` | `u16[n]` | Assigned Semantic Cell index per doc |
| `n * (dim / 8) B` | `rabitq_codes` | `u8[n, dim/8]` | Rotated residual sign bits, big-endian bit order within each byte |
| `n B` | `ob_u8` | `u8[n]` | Quantized inner-product estimator `(o_bar . r_rot) / sqrt(dim)` (`byte / 255.0`) |
| `n B` | `norm_u8` | `u8[n]` | Quantized residual L2 norm (`(byte / 255.0) * 2.0`) |
| `n * 8 B` | `rare_lo` | `u64[n]` | Lower 64 bits of 128-bit rare-token Bloom filter |
| `n * 8 B` | `rare_hi` | `u64[n]` | Upper 64 bits of 128-bit rare-token Bloom filter |
| `n * 2 B` | `domain_ids` | `u16[n]` | Index into `domains` table |
| `n B` | `auth_u8` | `u8[n]` | Quantized origin authority (`byte / 255.0`) |
| `n B` | `mdl_u8` | `u8[n]` | Quantized corpus/domain MDL surprisal (`byte / 255.0`) |

## 2. Deterministic Token Hashing, Rare Filter & Rotation

- **Tokenization:** lowercase ASCII regex `[a-z0-9_]+`.
- **32-bit Common Hash (`token_hash32`):** first 4 bytes of unkeyed `BLAKE2b(token_utf8, digest_size=4)` interpreted as `u32` little-endian.
- **128-bit Rare Filter (`rare_bit_positions`):** `BLAKE2b(token_utf8, digest_size=8)` unpacked as two `u32` LE integers `(h1, h2)`. Bit `i` for `0 <= i < k_hashes` is `(h1.wrapping_add(i.wrapping_mul(h2)).wrapping_add(i * i * 31)) & 127`.
- **Orthogonal Rotation (`orthogonal_rotation(dim, seed)`):** deterministic `dim x dim` orthonormal matrix `Q` generated from `seed`. Every `serialize()` / `deserialize()` consumer regenerates `Q` from `rot_seed` locally at zero wire cost.
  - **Canonical Phase-B generator (`crates/meridian-compress`):** `SplitMix64` PRNG seeded by `rot_seed ^ 0xA5A5_5A5A_1234_5678`, Box-Muller standard normals, and 2-pass Modified Gram-Schmidt orthonormalization.
  - **Stage-0 Python prototype note:** [`oracle1/candidate.py`](../../oracle1/candidate.py) uses NumPy `PCG64` (`np.random.default_rng`) + LAPACK QR, so cross-language `MRD1` containers parse identically (headers, centroids, domain/path tables, rare-token filters, and MDL scores) while exact RaBitQ search parity requires matching rotation generators.

## 3. C-ABI Foreign Function Interface (`libmeridian_compress.so`)

All exported symbols catch panics across FFI boundaries and return null pointers / non-zero error codes on failure:

- `meridian_index_build(...) -> *mut MeridianIndexHandle`
- `meridian_index_serialize(handle, out_ptr, out_len) -> i32`
- `meridian_bytes_free(ptr, len)`
- `meridian_index_deserialize(blob_ptr, blob_len) -> *mut MeridianIndexHandle`
- `meridian_index_search(handle, query_vec_ptr, dim, tokens_ptr, tokens_offsets, num_tokens, top_k, out_doc_ids, out_count) -> i32`
- `meridian_index_doc_count(handle) -> usize`
- `meridian_index_copy_doc_ids_and_mdl(handle, out_doc_ids, out_mdl, max_len) -> i32`
- `meridian_index_free(handle)`
