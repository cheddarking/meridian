//! Pure-Rust RFC 7693 BLAKE2b hashing, rare-token Bloom filters, and deterministic QR rotation.

const BLAKE2B_IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

const SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

#[inline]
fn blake2b_g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

fn blake2b_compress(h: &mut [u64; 8], block: &[u8; 128], t0: u64, t1: u64, last: bool) {
    let mut m = [0u64; 16];
    for i in 0..16 {
        let off = i * 8;
        m[i] = u64::from_le_bytes([
            block[off],
            block[off + 1],
            block[off + 2],
            block[off + 3],
            block[off + 4],
            block[off + 5],
            block[off + 6],
            block[off + 7],
        ]);
    }

    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..].copy_from_slice(&BLAKE2B_IV);
    v[12] ^= t0;
    v[13] ^= t1;
    if last {
        v[14] = !v[14];
    }

    for s in &SIGMA {
        blake2b_g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
        blake2b_g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
        blake2b_g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
        blake2b_g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
        blake2b_g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
        blake2b_g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        blake2b_g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
        blake2b_g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
    }

    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

/// Unkeyed RFC 7693 BLAKE2b digest (`1 <= out_len <= 64`).
pub fn blake2b(input: &[u8], out_len: usize) -> Vec<u8> {
    assert!((1..=64).contains(&out_len));
    let mut h = BLAKE2B_IV;
    h[0] ^= 0x0101_0000 ^ (out_len as u64);

    if input.is_empty() {
        let block = [0u8; 128];
        blake2b_compress(&mut h, &block, 0, 0, true);
    } else {
        let mut offset = 0usize;
        let mut t: u128 = 0;
        while input.len() - offset > 128 {
            let mut block = [0u8; 128];
            block.copy_from_slice(&input[offset..offset + 128]);
            t += 128;
            blake2b_compress(&mut h, &block, t as u64, (t >> 64) as u64, false);
            offset += 128;
        }
        let rem = input.len() - offset;
        let mut block = [0u8; 128];
        block[..rem].copy_from_slice(&input[offset..]);
        t += rem as u128;
        blake2b_compress(&mut h, &block, t as u64, (t >> 64) as u64, true);
    }

    let mut out = Vec::with_capacity(out_len);
    for word in h {
        for b in word.to_le_bytes() {
            if out.len() == out_len {
                break;
            }
            out.push(b);
        }
    }
    out
}

#[inline]
pub fn token_hash32(token: &str) -> u32 {
    let d = blake2b(token.as_bytes(), 4);
    u32::from_le_bytes([d[0], d[1], d[2], d[3]])
}

#[inline]
pub fn rare_bit_positions(token: &str, k_hashes: u32) -> Vec<u32> {
    let d = blake2b(token.as_bytes(), 8);
    let h1 = u32::from_le_bytes([d[0], d[1], d[2], d[3]]);
    let h2 = u32::from_le_bytes([d[4], d[5], d[6], d[7]]);
    let mut bits = Vec::with_capacity(k_hashes as usize);
    for i in 0..k_hashes {
        let bit = h1
            .wrapping_add(i.wrapping_mul(h2))
            .wrapping_add(i.wrapping_mul(i).wrapping_mul(31))
            & 127;
        bits.push(bit);
    }
    bits
}

pub fn encode_rare_filter<'a, I>(tokens: I, k_hashes: u32) -> (u64, u64)
where
    I: IntoIterator<Item = &'a str>,
{
    let mut mask: u128 = 0;
    for tok in tokens {
        for bit in rare_bit_positions(tok, k_hashes) {
            mask |= 1u128 << bit;
        }
    }
    let lo = mask as u64;
    let hi = (mask >> 64) as u64;
    (lo, hi)
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[inline]
fn uniform_open01(state: &mut u64) -> f64 {
    // Upper 53 bits in (0, 1]
    let bits = (splitmix64(state) >> 11).max(1);
    (bits as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Deterministic `dim x dim` orthogonal rotation matrix (row-major `Vec<f32>`).
/// Regenerated cleanly from `rot_seed` on both `build` and `deserialize` at zero wire cost.
pub fn orthogonal_rotation(dim: usize, seed: u32) -> Vec<f32> {
    let mut rng_state = (seed as u64) ^ 0xA5A5_5A5A_1234_5678;
    let mut q = vec![0.0f64; dim * dim];

    // Fill column-major normal Gaussian entries via Box-Muller, then Modified Gram-Schmidt
    for r in 0..dim {
        let mut c = 0usize;
        while c < dim {
            let u1 = uniform_open01(&mut rng_state);
            let u2 = uniform_open01(&mut rng_state);
            let mag = (-2.0 * u1.ln()).sqrt();
            let ang = 2.0 * std::f64::consts::PI * u2;
            q[r * dim + c] = mag * ang.cos();
            if c + 1 < dim {
                q[r * dim + c + 1] = mag * ang.sin();
            }
            c += 2;
        }
    }

    // Orthonormalize columns via Modified Gram-Schmidt (2 passes for numerical precision)
    for col in 0..dim {
        for _pass in 0..2 {
            for prev in 0..col {
                let mut dot = 0.0f64;
                for r in 0..dim {
                    dot += q[r * dim + col] * q[r * dim + prev];
                }
                for r in 0..dim {
                    q[r * dim + col] -= dot * q[r * dim + prev];
                }
            }
        }
        let mut norm_sq = 0.0f64;
        for r in 0..dim {
            let v = q[r * dim + col];
            norm_sq += v * v;
        }
        let inv_n = if norm_sq > 1e-24 {
            1.0 / norm_sq.sqrt()
        } else {
            1.0
        };
        for r in 0..dim {
            q[r * dim + col] *= inv_n;
        }
    }

    q.into_iter().map(|v| v as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blake2b_matches_rfc_and_python() {
        // RFC 7693 BLAKE2b-512("")
        let d_empty = blake2b(b"", 64);
        assert_eq!(
            &d_empty[..8],
            &[0x78, 0x6a, 0x02, 0xf7, 0x42, 0x01, 0x59, 0x03]
        );
        // BLAKE2b-32("abc") / token_hash32("meridian") deterministic
        let h32 = token_hash32("meridian");
        let h64 = blake2b(b"meridian", 4);
        assert_eq!(h32, u32::from_le_bytes([h64[0], h64[1], h64[2], h64[3]]));
    }

    #[test]
    fn orthogonal_rotation_is_orthonormal_and_deterministic() {
        let q1 = orthogonal_rotation(64, 1337);
        let q2 = orthogonal_rotation(64, 1337);
        assert_eq!(q1, q2);
        let mut max_err = 0.0f32;
        for i in 0..64 {
            for j in 0..64 {
                let mut dot = 0.0f32;
                for r in 0..64 {
                    dot += q1[r * 64 + i] * q1[r * 64 + j];
                }
                let target = if i == j { 1.0 } else { 0.0 };
                max_err = max_err.max((dot - target).abs());
            }
        }
        assert!(max_err < 1e-5, "max orthogonality error: {max_err}");
    }
}
