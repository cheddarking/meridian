//! Core Meridian Stage-0 compressed index: Adaptive Cell-Residual RaBitQ +
//! 128-bit Rare-Token Filter + Length-Invariant & Domain-EB MDL Surprisal.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::crypto::{encode_rare_filter, orthogonal_rotation, token_hash32};
use crate::tokenize::{is_stopword, strip_url_prefix, tokenize_into};
use crate::zlib_ffi::{compress_zlib, decompress_zlib};

const MAGIC: &[u8; 4] = b"MRD1";
const FORMAT_VERSION_V1: u8 = 1;
const FORMAT_VERSION_V2: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexParams {
    pub num_cells: usize,
    pub kmeans_iters: usize,
    pub n_probe: usize,
    pub top_rare_per_doc: usize,
    pub k_hashes: u32,
    pub rot_seed: u32,
    pub max_per_domain_final: usize,
    pub max_per_domain_track_b: usize,
    pub track_b_slots: usize,
}

impl Default for IndexParams {
    fn default() -> Self {
        Self {
            num_cells: 64,
            kmeans_iters: 12,
            n_probe: 24,
            top_rare_per_doc: 10,
            k_hashes: 4,
            rot_seed: 1337,
            max_per_domain_final: 14,
            max_per_domain_track_b: 2,
            track_b_slots: 12,
        }
    }
}

/// Strictly crawl-observable input document (never carries labels or slop flags).
#[derive(Debug, Clone)]
pub struct CrawlDoc<'a> {
    pub doc_id: u32,
    pub url: &'a str,
    pub domain: &'a str,
    pub authority: f32,
    pub text: &'a str,
    pub embedding: &'a [f32],
}

pub struct MeridianIndex {
    pub dim: usize,
    pub rot_seed: u32,
    pub centroids: Vec<f32>, // num_cells * dim
    pub num_cells: usize,
    pub doc_ids: Vec<u32>,
    pub cell_ids: Vec<u16>,
    pub rabitq_codes: Vec<u8>, // n * (dim / 8)
    pub rabitq_ob_dots: Vec<f32>,
    pub rabitq_res_norms: Vec<f32>,
    pub rare_lo: Vec<u64>,
    pub rare_hi: Vec<u64>,
    pub domain_ids: Vec<u32>,
    pub authorities: Vec<f32>,
    pub mdl_surprisals: Vec<f32>,
    pub domains: Vec<String>,
    pub url_paths: Vec<String>,
    pub common_token_hashes: Vec<u32>,
    pub params: IndexParams,

    rot: Vec<f32>, // dim * dim row-major
    common_hash_set: HashSet<u32>,
    cell_buckets: Vec<Vec<usize>>,
    is_bimodal: bool,
    mdl_cut: f32,
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[inline]
fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let chunks = a.len() / 4;
    let rem = chunks * 4;
    for k in 0..chunks {
        let i = k * 4;
        acc0 += a[i] * b[i];
        acc1 += a[i + 1] * b[i + 1];
        acc2 += a[i + 2] * b[i + 2];
        acc3 += a[i + 3] * b[i + 3];
    }
    let mut s = (acc0 + acc1) + (acc2 + acc3);
    for i in rem..a.len() {
        s += a[i] * b[i];
    }
    s
}

#[inline]
fn percentile_linear(sorted_vals: &[f64], p: f64) -> f64 {
    if sorted_vals.is_empty() {
        return 0.0;
    }
    if sorted_vals.len() == 1 {
        return sorted_vals[0];
    }
    let pos = (p / 100.0) * ((sorted_vals.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac
}

#[inline]
fn percentile_f32(vals: &[f32], p: f64) -> f32 {
    let mut tmp: Vec<f64> = vals.iter().map(|&v| v as f64).collect();
    tmp.sort_by(|a, b| a.total_cmp(b));
    percentile_linear(&tmp, p) as f32
}

fn rank_norm(vals: &[f32]) -> Vec<f32> {
    let n = vals.len();
    if n <= 1 {
        return vec![1.0f32; n];
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
    let mut out = vec![0.0f32; n];
    let denom = (n - 1) as f64;
    for (rank, &idx) in order.iter().enumerate() {
        out[idx] = ((rank as f64) / denom) as f32;
    }
    out
}

#[inline]
fn quantize_u8_unit(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0)
        .round_ties_even()
        .clamp(0.0, 255.0) as u8
}

fn build_cell_buckets(cell_ids: &[u16], num_cells: usize) -> Vec<Vec<usize>> {
    let mut counts = vec![0usize; num_cells];
    for &cid in cell_ids {
        if (cid as usize) < num_cells {
            counts[cid as usize] += 1;
        }
    }
    let mut buckets: Vec<Vec<usize>> = counts.into_iter().map(Vec::with_capacity).collect();
    for (idx, &cid) in cell_ids.iter().enumerate() {
        if (cid as usize) < num_cells {
            buckets[cid as usize].push(idx);
        }
    }
    buckets
}

fn detect_mdl_regime(mdl_surprisals: &[f32]) -> (bool, f32) {
    if mdl_surprisals.is_empty() {
        return (false, 0.35);
    }
    let mut tmp: Vec<f64> = mdl_surprisals.iter().map(|&v| v as f64).collect();
    tmp.sort_by(|a, b| a.total_cmp(b));
    let p10 = percentile_linear(&tmp, 10.0) as f32;
    let p55 = percentile_linear(&tmp, 55.0) as f32;
    let p85 = percentile_linear(&tmp, 85.0) as f32;
    let is_bimodal = (p55 < 0.42) && ((p85 - p55) > 0.36);
    let mdl_cut = if is_bimodal {
        0.50
    } else if p10 < 0.15 {
        0.35
    } else {
        0.15
    };
    (is_bimodal, mdl_cut)
}

impl MeridianIndex {
    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        dim: usize,
        rot_seed: u32,
        centroids: Vec<f32>,
        num_cells: usize,
        doc_ids: Vec<u32>,
        cell_ids: Vec<u16>,
        rabitq_codes: Vec<u8>,
        rabitq_ob_dots: Vec<f32>,
        rabitq_res_norms: Vec<f32>,
        rare_lo: Vec<u64>,
        rare_hi: Vec<u64>,
        domain_ids: Vec<u32>,
        authorities: Vec<f32>,
        mdl_surprisals: Vec<f32>,
        domains: Vec<String>,
        url_paths: Vec<String>,
        common_token_hashes: Vec<u32>,
        params: IndexParams,
    ) -> Self {
        let rot = orthogonal_rotation(dim, rot_seed);
        let common_hash_set: HashSet<u32> = common_token_hashes.iter().copied().collect();
        let cell_buckets = build_cell_buckets(&cell_ids, num_cells);
        let (is_bimodal, mdl_cut) = detect_mdl_regime(&mdl_surprisals);
        Self {
            dim,
            rot_seed,
            centroids,
            num_cells,
            doc_ids,
            cell_ids,
            rabitq_codes,
            rabitq_ob_dots,
            rabitq_res_norms,
            rare_lo,
            rare_hi,
            domain_ids,
            authorities,
            mdl_surprisals,
            domains,
            url_paths,
            common_token_hashes,
            params,
            rot,
            common_hash_set,
            cell_buckets,
            is_bimodal,
            mdl_cut,
        }
    }

    pub fn build(
        docs: &[CrawlDoc<'_>],
        dim: usize,
        params: Option<IndexParams>,
    ) -> Result<Self, String> {
        let params = params.unwrap_or_default();
        let n = docs.len();
        if n == 0 {
            return Err("Cannot build MeridianIndex on empty corpus".to_string());
        }
        if dim == 0 || dim % 8 != 0 {
            return Err("dim must be positive and divisible by 8".to_string());
        }
        for d in docs {
            if d.embedding.len() != dim {
                return Err(format!(
                    "Embedding dim mismatch for doc {}: expected {dim}, got {}",
                    d.doc_id,
                    d.embedding.len()
                ));
            }
        }

        let sqrt_n = (n as f64).sqrt().round() as usize;
        let max_cells = if n > 65_535 {
            params.num_cells.max(1024).min(u16::MAX as usize)
        } else {
            params.num_cells.max(256).min(u16::MAX as usize)
        };
        let target_cells = params.num_cells.max(sqrt_n).min(max_cells);
        let num_cells = target_cells.min((n / 12).max(4));
        let eff_n_probe = if n > 65_535 {
            num_cells.min(
                params
                    .n_probe
                    .max((0.06 * (num_cells as f64)).round() as usize)
                    .max(48),
            )
        } else {
            num_cells.min(
                params
                    .n_probe
                    .max((0.32 * (num_cells as f64)).round() as usize),
            )
        };
        let eff_params = IndexParams {
            num_cells,
            n_probe: eff_n_probe,
            ..params
        };

        // 1. Domain dictionary + normalized metadata
        let mut domain_map: HashMap<&str, u32> = HashMap::new();
        let mut domains: Vec<String> = Vec::new();
        let mut domain_ids = vec![0u32; n];
        let mut url_paths = Vec::with_capacity(n);
        let mut doc_ids = vec![0u32; n];
        let mut authorities = vec![0.0f32; n];

        for (i, d) in docs.iter().enumerate() {
            let dom_idx = match domain_map.get(d.domain) {
                Some(&idx) => idx,
                None => {
                    let next = domains.len();
                    if next >= (u32::MAX as usize) {
                        return Err("Exceeded u32 distinct domain capacity".to_string());
                    }
                    let idx = next as u32;
                    domain_map.insert(d.domain, idx);
                    domains.push(d.domain.to_string());
                    idx
                }
            };
            domain_ids[i] = dom_idx;
            doc_ids[i] = d.doc_id;
            let auth_q = quantize_u8_unit(d.authority);
            authorities[i] = (auth_q as f32) / 255.0;
            url_paths.push(strip_url_prefix(d.url, d.domain).to_string());
        }
        drop(domain_map);

        // 2. Normalize embeddings
        let mut embs = vec![0.0f32; n * dim];
        for (i, d) in docs.iter().enumerate() {
            let src = d.embedding;
            let norm_sq: f32 = src.iter().map(|&x| x * x).sum();
            let inv = 1.0f32 / norm_sq.sqrt().max(1e-12);
            let dst = &mut embs[i * dim..(i + 1) * dim];
            for (j, &val) in src.iter().enumerate() {
                dst[j] = val * inv;
            }
        }

        // 3. Multi-core deterministic Spherical K-means
        let n_threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(16)
            .max(1);
        let mut rng_state = (eff_params.rot_seed as u64) ^ 0x91E1_0DA5_C79E_7B1D;

        // Distinct random indices without replacement via partial Fisher-Yates.
        // For >100k docs, train k-means centroids on a deterministic 100k subsample.
        let mut pool: Vec<usize> = (0..n).collect();
        let mut centroids = vec![0.0f32; num_cells * dim];
        let train_n = if n > 100_000 { 100_000 } else { n };
        let sample_picks = if n > 100_000 { train_n } else { num_cells };
        for c in 0..sample_picks {
            let pick = c + ((splitmix64_next(&mut rng_state) as usize) % (n - c));
            pool.swap(c, pick);
            if c < num_cells {
                let doc_idx = pool[c];
                centroids[c * dim..(c + 1) * dim]
                    .copy_from_slice(&embs[doc_idx * dim..(doc_idx + 1) * dim]);
            }
        }
        let train_chunk_sz = train_n.div_ceil(n_threads);
        for _ in 0..eff_params.kmeans_iters {
            let thread_sums: Vec<Vec<f32>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for t in 0..n_threads {
                    let start = t * train_chunk_sz;
                    if start >= train_n {
                        break;
                    }
                    let end = (start + train_chunk_sz).min(train_n);
                    let embs_ref = &embs;
                    let cent_ref = &centroids;
                    let pool_ref = &pool;
                    let use_pool = n > 100_000;
                    handles.push(s.spawn(move || {
                        let mut local_c = vec![0.0f32; num_cells * dim];
                        for pos in start..end {
                            let i = if use_pool { pool_ref[pos] } else { pos };
                            let e = &embs_ref[i * dim..(i + 1) * dim];
                            let mut best_c = 0usize;
                            let mut best_sim = f32::NEG_INFINITY;
                            for c in 0..num_cells {
                                let sim = dot_slice(e, &cent_ref[c * dim..(c + 1) * dim]);
                                if sim > best_sim {
                                    best_sim = sim;
                                    best_c = c;
                                }
                            }
                            let dst = &mut local_c[best_c * dim..(best_c + 1) * dim];
                            for j in 0..dim {
                                dst[j] += e[j];
                            }
                        }
                        local_c
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("kmeans worker panicked"))
                    .collect()
            });

            let mut new_c = vec![0.0f32; num_cells * dim];
            for local_c in &thread_sums {
                for idx in 0..new_c.len() {
                    new_c[idx] += local_c[idx];
                }
            }
            for c in 0..num_cells {
                let row = &mut new_c[c * dim..(c + 1) * dim];
                let norm_sq: f32 = row.iter().map(|&x| x * x).sum();
                let norm = norm_sq.sqrt();
                if norm < 1e-8 {
                    let refill = (splitmix64_next(&mut rng_state) as usize) % n;
                    row.copy_from_slice(&embs[refill * dim..(refill + 1) * dim]);
                } else {
                    let inv = 1.0f32 / norm;
                    for val in row.iter_mut() {
                        *val *= inv;
                    }
                }
            }
            centroids = new_c;
        }
        drop(pool);
        let chunk_sz = n.div_ceil(n_threads);

        // Quantize centroids int8 + scale before assignment to match serialized geometry bit-for-bit
        let mut centroids_q = vec![0.0f32; num_cells * dim];
        for c in 0..num_cells {
            let src = &centroids[c * dim..(c + 1) * dim];
            let max_abs = src.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let scale = (max_abs / 127.0).max(1e-8);
            let dst = &mut centroids_q[c * dim..(c + 1) * dim];
            for j in 0..dim {
                let q_val = (src[j] / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
                dst[j] = (q_val as f32) * scale;
            }
        }

        // Assign cell IDs + compute Cell-Residual RaBitQ in parallel across threads
        let rot = orthogonal_rotation(dim, eff_params.rot_seed);
        let code_bytes = dim / 8;
        let inv_sqrt_dim = 1.0f32 / (dim as f32).sqrt();

        let mut cell_ids = vec![0u16; n];
        let mut rabitq_codes = vec![0u8; n * code_bytes];
        let mut ob_dots = vec![0.0f32; n];
        let mut res_norms_c = vec![0.0f32; n];

        std::thread::scope(|s| {
            for (t, (((c_slice, r_slice), o_slice), n_slice)) in cell_ids
                .chunks_mut(chunk_sz)
                .zip(rabitq_codes.chunks_mut(chunk_sz * code_bytes))
                .zip(ob_dots.chunks_mut(chunk_sz))
                .zip(res_norms_c.chunks_mut(chunk_sz))
                .enumerate()
            {
                let start = t * chunk_sz;
                let embs_ref = &embs;
                let cent_ref = &centroids_q;
                let rot_ref = &rot;
                s.spawn(move || {
                    let mut residual = vec![0.0f32; dim];
                    for local_i in 0..c_slice.len() {
                        let i = start + local_i;
                        let e = &embs_ref[i * dim..(i + 1) * dim];
                        let mut best_c = 0usize;
                        let mut best_sim = f32::NEG_INFINITY;
                        for c in 0..num_cells {
                            let sim = dot_slice(e, &cent_ref[c * dim..(c + 1) * dim]);
                            if sim > best_sim {
                                best_sim = sim;
                                best_c = c;
                            }
                        }
                        c_slice[local_i] = best_c as u16;
                        let cent = &cent_ref[best_c * dim..(best_c + 1) * dim];
                        let mut res_norm_sq = 0.0f32;
                        for j in 0..dim {
                            let v = e[j] - cent[j];
                            residual[j] = v;
                            res_norm_sq += v * v;
                        }
                        let res_norm = res_norm_sq.sqrt();
                        let inv_r = 1.0f32 / res_norm.max(1e-12);
                        for v in residual.iter_mut() {
                            *v *= inv_r;
                        }

                        let mut ob_sum = 0.0f32;
                        let code_dst = &mut r_slice[local_i * code_bytes..(local_i + 1) * code_bytes];
                        for b in 0..code_bytes {
                            let mut byte_val = 0u8;
                            for bit in 0..8 {
                                let j = b * 8 + bit;
                                let rot_val = dot_slice(&residual, &rot_ref[j * dim..(j + 1) * dim]);
                                if rot_val >= 0.0 {
                                    byte_val |= 1u8 << (7 - bit);
                                    ob_sum += rot_val;
                                } else {
                                    ob_sum -= rot_val;
                                }
                            }
                            code_dst[b] = byte_val;
                        }

                        let ob_raw = (ob_sum * inv_sqrt_dim).clamp(0.05, 1.0);
                        o_slice[local_i] = (quantize_u8_unit(ob_raw) as f32) / 255.0;
                        let rn_raw = res_norm.clamp(0.0, 2.0) / 2.0;
                        n_slice[local_i] = ((quantize_u8_unit(rn_raw) as f32) / 255.0) * 2.0;
                    }
                });
            }
        });

        // 4. Regime detection (long real prose vs synthetic short) + token & bigram corpus stats
        let sample_n = n.min(500);
        let mut sample_words: Vec<f32> = (0..sample_n)
            .map(|i| docs[i].text.split_whitespace().count() as f32)
            .collect();
        let is_long_prose = !sample_words.is_empty() && percentile_f32(&mut sample_words, 50.0) >= 70.0;

        let mut vocab_map: HashMap<String, u32> = HashMap::with_capacity(n.min(50_000) * 2);
        let mut vocab_strs: Vec<String> = Vec::with_capacity(n.min(50_000) * 2);
        let mut vocab_stop: Vec<bool> = Vec::with_capacity(n.min(50_000) * 2);
        let mut doc_tok_ids: Vec<Vec<u32>> = Vec::with_capacity(n);
        let mut win_tok_ids: Vec<Vec<u32>> = Vec::with_capacity(n);
        let mut df: Vec<u32> = Vec::new();
        let mut seen_tok_epoch: Vec<u32> = Vec::new();

        let mut bigram_df: HashMap<u64, u32> = if is_long_prose {
            HashMap::new()
        } else {
            HashMap::with_capacity(n * 8)
        };
        let mut win_bg_stats: HashMap<u64, (u32, [u64; 4])> =
            HashMap::with_capacity(n.min(200_000) * 8);

        let mut tmp_toks: Vec<String> = Vec::with_capacity(256);
        let mut scratch_bgs: Vec<u64> = Vec::with_capacity(256);

        for (i, d) in docs.iter().enumerate() {
            tokenize_into(d.text, &mut tmp_toks);
            let mut tids = Vec::with_capacity(tmp_toks.len());
            let mut wtids = Vec::with_capacity(90);
            let epoch = (i + 1) as u32;

            for (pos, tok) in tmp_toks.iter().enumerate() {
                let tid = match vocab_map.get(tok.as_str()) {
                    Some(&id) => id,
                    None => {
                        let id = vocab_strs.len() as u32;
                        let stop = is_stopword(tok);
                        vocab_map.insert(tok.clone(), id);
                        vocab_strs.push(tok.clone());
                        vocab_stop.push(stop);
                        df.push(0);
                        seen_tok_epoch.push(0);
                        id
                    }
                };
                tids.push(tid);
                let tid_u = tid as usize;
                if seen_tok_epoch[tid_u] != epoch {
                    seen_tok_epoch[tid_u] = epoch;
                    df[tid_u] += 1;
                }
                if pos < 90 && !vocab_stop[tid_u] && vocab_strs[tid_u].len() >= 3 {
                    wtids.push(tid);
                }
            }

            if !is_long_prose && tids.len() > 1 {
                scratch_bgs.clear();
                for pair in tids.windows(2) {
                    scratch_bgs.push(((pair[0] as u64) << 32) | (pair[1] as u64));
                }
                scratch_bgs.sort_unstable();
                scratch_bgs.dedup();
                for &bg in &scratch_bgs {
                    *bigram_df.entry(bg).or_insert(0) += 1;
                }
            }

            if wtids.len() > 1 {
                scratch_bgs.clear();
                for pair in wtids.windows(2) {
                    scratch_bgs.push(((pair[0] as u64) << 32) | (pair[1] as u64));
                }
                scratch_bgs.sort_unstable();
                scratch_bgs.dedup();
                let cid = cell_ids[i] as usize;
                let disp_bin = if num_cells <= 256 { cid } else { cid & 255 };
                let word_idx = disp_bin >> 6;
                let bit_mask = 1u64 << (disp_bin & 63);
                for &bg in &scratch_bgs {
                    let entry = win_bg_stats.entry(bg).or_insert((0, [0u64; 4]));
                    entry.0 += 1;
                    entry.1[word_idx] |= bit_mask;
                }
            }

            doc_tok_ids.push(tids);
            win_tok_ids.push(wtids);
        }
        drop(vocab_map);

        let eff_disp_bins = num_cells.min(256);
        let df_disp_cut = ((0.0008 * (n as f64)) as u32).max(6);
        let cell_disp_cut = ((0.10 * (eff_disp_bins as f64)) as u32).max(4);
        let rare_cutoff = (((0.004 * (n as f64)) as usize).max(6).min(40)) as u32;

        let mut common_hashes_set: HashSet<u32> = HashSet::new();
        for (tid_u, &cnt) in df.iter().enumerate() {
            if cnt >= rare_cutoff && !vocab_stop[tid_u] {
                common_hashes_set.insert(token_hash32(&vocab_strs[tid_u]));
            }
        }
        let mut common_hashes: Vec<u32> = common_hashes_set.into_iter().collect();
        common_hashes.sort_unstable();

        // 5. Intra-cell NN-10 cosine redundancy (parallel across cells, symmetric dot once)
        let cell_buckets = build_cell_buckets(&cell_ids, num_cells);
        let mut nn10_sim = vec![0.0f32; n];

        let next_cell = AtomicUsize::new(0);
        let cell_results: Vec<(Vec<usize>, Vec<f32>)> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for _ in 0..n_threads {
                let nc_ref = &next_cell;
                let cb_ref = &cell_buckets;
                let embs_ref = &embs;
                handles.push(s.spawn(move || {
                    let mut out_pairs: Vec<(Vec<usize>, Vec<f32>)> = Vec::new();
                    loop {
                        let cid = nc_ref.fetch_add(1, Ordering::Relaxed);
                        if cid >= num_cells {
                            break;
                        }
                        let members = &cb_ref[cid];
                        let m_len = members.len();
                        if m_len <= 1 {
                            continue;
                        }
                        let k_nn = 10usize.min(m_len - 1);
                        let mut means = Vec::with_capacity(m_len);
                        if m_len <= 1024 {
                            let mut sim_mat = vec![-1.0f32; m_len * m_len];
                            for a in 0..m_len {
                                let ea = &embs_ref[members[a] * dim..(members[a] + 1) * dim];
                                for b in (a + 1)..m_len {
                                    let sim = dot_slice(
                                        ea,
                                        &embs_ref[members[b] * dim..(members[b] + 1) * dim],
                                    );
                                    sim_mat[a * m_len + b] = sim;
                                    sim_mat[b * m_len + a] = sim;
                                }
                            }
                            let mut row_buf = vec![0.0f32; m_len];
                            for a in 0..m_len {
                                row_buf.copy_from_slice(&sim_mat[a * m_len..(a + 1) * m_len]);
                                let nth = m_len - k_nn;
                                row_buf.select_nth_unstable_by(nth, |x, y| x.total_cmp(y));
                                let sum_top: f32 = row_buf[nth..].iter().sum();
                                means.push(sum_top / (k_nn as f32));
                            }
                        } else {
                            let sample_cap = 512usize;
                            let stride = (m_len / sample_cap).max(1);
                            let mut sims = Vec::with_capacity(sample_cap);
                            for a in 0..m_len {
                                let ea = &embs_ref[members[a] * dim..(members[a] + 1) * dim];
                                sims.clear();
                                for s_idx in 0..sample_cap {
                                    let b = (a + 1 + s_idx * stride) % m_len;
                                    if b != a {
                                        let sim = dot_slice(
                                            ea,
                                            &embs_ref[members[b] * dim..(members[b] + 1) * dim],
                                        );
                                        sims.push(sim);
                                    }
                                }
                                let s_len = sims.len();
                                let eff_k = k_nn.min(s_len);
                                if eff_k > 0 {
                                    let nth = s_len - eff_k;
                                    sims.select_nth_unstable_by(nth, |x, y| x.total_cmp(y));
                                    let sum_top: f32 = sims[nth..].iter().sum();
                                    means.push(sum_top / (eff_k as f32));
                                } else {
                                    means.push(0.0);
                                }
                            }
                        }
                        out_pairs.push((members.clone(), means));
                    }
                    out_pairs
                }));
            }
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("nn10 worker panicked"))
                .collect()
        });
        for (members, means) in cell_results {
            for (doc_i, val) in members.into_iter().zip(means.into_iter()) {
                nn10_sim[doc_i] = val;
            }
        }
        drop(embs);

        // 6. Rare-token filter + per-doc MDL features
        let mut rare_lo = vec![0u64; n];
        let mut rare_hi = vec![0u64; n];
        let mut filler_bg_arr = vec![0.0f32; n];
        let mut mean_bg_disp_arr = vec![0.0f32; n];
        let mut rep_penalty_arr = vec![1.0f32; n];
        let mut synth_mdl_arr = vec![0.0f32; n];

        let log_n = (n as f64).ln_1p();
        let mut uniq_tids: Vec<u32> = Vec::with_capacity(256);
        let mut seen_win_tok: Vec<u32> = Vec::with_capacity(90);
        let mut raw_w_bgs: Vec<u64> = Vec::with_capacity(90);
        let mut full_bgs: Vec<u64> = Vec::with_capacity(256);
        let mut occ_idfs: Vec<f64> = Vec::with_capacity(256);
        let mut bg_novelties: Vec<f64> = Vec::with_capacity(256);

        for i in 0..n {
            let tids = &doc_tok_ids[i];
            if tids.is_empty() {
                continue;
            }

            uniq_tids.clear();
            uniq_tids.extend_from_slice(tids);
            uniq_tids.sort_unstable();
            uniq_tids.dedup();

            let ttr = (uniq_tids.len() as f64) / (tids.len() as f64);
            let bg_ttr = if tids.len() > 1 {
                full_bgs.clear();
                for pair in tids.windows(2) {
                    full_bgs.push(((pair[0] as u64) << 32) | (pair[1] as u64));
                }
                let total_bg = full_bgs.len();
                full_bgs.sort_unstable();
                full_bgs.dedup();
                (full_bgs.len() as f64) / (total_bg as f64)
            } else {
                1.0
            };

            // Select rare tokens sorted by (df[t], -len(t), t)
            let mut rare_cands: Vec<u32> = uniq_tids
                .iter()
                .copied()
                .filter(|&tid| !vocab_stop[tid as usize] && df[tid as usize] < rare_cutoff)
                .collect();
            rare_cands.sort_by(|&a, &b| {
                let fa = df[a as usize];
                let fb = df[b as usize];
                fa.cmp(&fb)
                    .then_with(|| Reverse(vocab_strs[a as usize].len()).cmp(&Reverse(vocab_strs[b as usize].len())))
                    .then_with(|| vocab_strs[a as usize].cmp(&vocab_strs[b as usize]))
            });
            rare_cands.truncate(eff_params.top_rare_per_doc);
            let (lo, hi) = encode_rare_filter(
                rare_cands.iter().map(|&tid| vocab_strs[tid as usize].as_str()),
                eff_params.k_hashes,
            );
            rare_lo[i] = lo;
            rare_hi[i] = hi;

            let wtids = &win_tok_ids[i];
            let w_ttr = if !wtids.is_empty() {
                seen_win_tok.clear();
                seen_win_tok.extend_from_slice(wtids);
                seen_win_tok.sort_unstable();
                seen_win_tok.dedup();
                (seen_win_tok.len() as f64) / (wtids.len() as f64)
            } else {
                ttr
            };

            raw_w_bgs.clear();
            let w_bg_ttr = if wtids.len() > 1 {
                for pair in wtids.windows(2) {
                    raw_w_bgs.push(((pair[0] as u64) << 32) | (pair[1] as u64));
                }
                let mut uniq_w_bgs = raw_w_bgs.clone();
                uniq_w_bgs.sort_unstable();
                uniq_w_bgs.dedup();
                (uniq_w_bgs.len() as f64) / (raw_w_bgs.len() as f64)
            } else {
                bg_ttr
            };

            let rep_pen = if is_long_prose {
                w_ttr.min(w_bg_ttr)
            } else {
                ttr.min(bg_ttr)
            };
            rep_penalty_arr[i] = rep_pen as f32;

            if !raw_w_bgs.is_empty() {
                let mut filler_cnt = 0usize;
                let mut disp_sum = 0u64;
                for &bg in &raw_w_bgs {
                    let (b_df, b_cells) = win_bg_stats
                        .get(&bg)
                        .map(|&(cnt, mask)| {
                            let disp = mask[0].count_ones()
                                + mask[1].count_ones()
                                + mask[2].count_ones()
                                + mask[3].count_ones();
                            (cnt, disp)
                        })
                        .unwrap_or((0, 1));
                    if b_df >= df_disp_cut && b_cells >= cell_disp_cut {
                        filler_cnt += 1;
                    }
                    disp_sum += b_cells as u64;
                }
                filler_bg_arr[i] = (filler_cnt as f32) / (raw_w_bgs.len() as f32);
                mean_bg_disp_arr[i] = (disp_sum as f32) / (raw_w_bgs.len() as f32);
            } else {
                filler_bg_arr[i] = 1.0;
                mean_bg_disp_arr[i] = eff_disp_bins as f32;
            }

            if !is_long_prose {
                occ_idfs.clear();
                for &tid in tids {
                    if !vocab_stop[tid as usize] {
                        let idf = (((n as f64) + 1.0) / ((df[tid as usize] as f64) + 1.0)).ln()
                            / log_n;
                        occ_idfs.push(idf);
                    }
                }
                let (p45_idf, p60_idf) = if occ_idfs.is_empty() {
                    (0.0, 0.0)
                } else {
                    occ_idfs.sort_by(|a, b| a.total_cmp(b));
                    (
                        percentile_linear(&occ_idfs, 45.0),
                        percentile_linear(&occ_idfs, 60.0),
                    )
                };

                let p20_bg = if !full_bgs.is_empty() {
                    bg_novelties.clear();
                    for &bg in &full_bgs {
                        let bdf = bigram_df.get(&bg).copied().unwrap_or(1) as f64;
                        bg_novelties.push((((n as f64) + 1.0) / (bdf + 1.0)).ln() / log_n);
                    }
                    bg_novelties.sort_by(|a, b| a.total_cmp(b));
                    percentile_linear(&bg_novelties, 20.0)
                } else {
                    0.0
                };

                let base_s = 0.40 * p20_bg + 0.35 * p45_idf + 0.25 * p60_idf;
                synth_mdl_arr[i] = (base_s * rep_pen.powf(1.5)) as f32;
            }
        }

        let raw_mdl_arr = if is_long_prose {
            let neg_filler: Vec<f32> = filler_bg_arr.iter().map(|&v| -v).collect();
            let neg_disp: Vec<f32> = mean_bg_disp_arr.iter().map(|&v| -v).collect();
            let neg_nn10: Vec<f32> = nn10_sim.iter().map(|&v| -v).collect();
            let r_neg_filler = rank_norm(&neg_filler);
            let r_neg_disp = rank_norm(&neg_disp);
            let r_neg_nn10 = rank_norm(&neg_nn10);

            let mut page_mdl = vec![0.0f32; n];
            let mut dom_sum = vec![0.0f64; domains.len()];
            let mut dom_cnt = vec![0.0f64; domains.len()];

            for i in 0..n {
                let raw = 0.33 * r_neg_filler[i] + 0.30 * r_neg_disp[i] + 0.37 * r_neg_nn10[i];
                let guard = if rep_penalty_arr[i] >= 0.56 { 1.0 } else { 0.05 };
                let p_val = raw * guard;
                page_mdl[i] = p_val;
                let dom_u = domain_ids[i] as usize;
                dom_sum[dom_u] += p_val as f64;
                dom_cnt[dom_u] += 1.0;
            }

            let prior_strength = 3.0f64;
            let mut final_mdl = vec![0.0f32; n];
            for i in 0..n {
                let dom_u = domain_ids[i] as usize;
                let p_val = page_mdl[i] as f64;
                let other_sum = dom_sum[dom_u] - p_val;
                let other_cnt = (dom_cnt[dom_u] - 1.0).max(0.0);
                let dom_prior = (other_sum + prior_strength * p_val) / (other_cnt + prior_strength);
                let guard = if rep_penalty_arr[i] >= 0.56 { 1.0 } else { 0.05 };
                final_mdl[i] = ((0.20 * p_val + 0.80 * dom_prior) as f32) * guard;
            }
            final_mdl
        } else {
            synth_mdl_arr
        };

        let mdl_scores: Vec<f32> = raw_mdl_arr
            .iter()
            .map(|&v| (quantize_u8_unit(v) as f32) / 255.0)
            .collect();

        Ok(Self::from_parts(
            dim,
            eff_params.rot_seed,
            centroids_q,
            num_cells,
            doc_ids,
            cell_ids,
            rabitq_codes,
            ob_dots,
            res_norms_c,
            rare_lo,
            rare_hi,
            domain_ids,
            authorities,
            mdl_scores,
            domains,
            url_paths,
            common_hashes,
            eff_params,
        ))
    }

    /// Serialize index to RFC-001 `MRD1` wire format (v1 for `<= 65,535` domains, v2 for `> 65,535`).
    pub fn serialize(&self) -> Result<Vec<u8>, String> {
        let n = self.doc_ids.len();
        let num_cells = self.num_cells;
        let num_domains = self.domains.len();
        let version = if num_domains <= (u16::MAX as usize) {
            FORMAT_VERSION_V1
        } else {
            FORMAT_VERSION_V2
        };

        let mut c_scales = Vec::with_capacity(num_cells);
        let mut c_i8 = Vec::with_capacity(num_cells * self.dim);
        for c in 0..num_cells {
            let row = &self.centroids[c * self.dim..(c + 1) * self.dim];
            let max_abs = row.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let scale = (max_abs / 127.0).max(1e-8);
            c_scales.push(scale);
            for &val in row {
                let q_val = (val / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
                c_i8.push(q_val);
            }
        }

        let dom_joined = self.domains.join("\n");
        let path_joined = self.url_paths.join("\n");
        let domain_blob = compress_zlib(dom_joined.as_bytes(), 9)?;
        let path_blob = compress_zlib(path_joined.as_bytes(), 9)?;

        let code_bytes = self.dim / 8;
        let header_bytes = if version == FORMAT_VERSION_V1 { 43 } else { 45 };
        let dom_id_bytes = if version == FORMAT_VERSION_V1 { 2 } else { 4 };
        let est_cap = header_bytes
            + num_cells * (4 + self.dim)
            + domain_blob.len()
            + path_blob.len()
            + self.common_token_hashes.len() * 4
            + n * (4 + 2 + code_bytes + 1 + 1 + 8 + 8 + dom_id_bytes + 1 + 1);
        let mut out = Vec::with_capacity(est_cap);

        // Header (43B total w/ extra params in v1; 45B in v2 with u32 num_domains)
        out.extend_from_slice(MAGIC);
        out.push(version);
        out.extend_from_slice(&(n as u32).to_le_bytes());
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        out.extend_from_slice(&self.rot_seed.to_le_bytes());
        out.extend_from_slice(&(num_cells as u16).to_le_bytes());
        if version == FORMAT_VERSION_V1 {
            out.extend_from_slice(&(num_domains as u16).to_le_bytes());
        } else {
            out.extend_from_slice(&(num_domains as u32).to_le_bytes());
        }
        out.extend_from_slice(&(self.params.n_probe as u16).to_le_bytes());
        out.extend_from_slice(&self.params.k_hashes.to_le_bytes());
        out.extend_from_slice(&(domain_blob.len() as u32).to_le_bytes());
        out.extend_from_slice(&(path_blob.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.common_token_hashes.len() as u32).to_le_bytes());

        // Extra params (<BBBB, 4 bytes)
        out.push(self.params.max_per_domain_final as u8);
        out.push(self.params.max_per_domain_track_b as u8);
        out.push(self.params.track_b_slots as u8);
        out.push(self.params.top_rare_per_doc as u8);

        for scale in c_scales {
            out.extend_from_slice(&scale.to_le_bytes());
        }
        for q_val in c_i8 {
            out.push(q_val as u8);
        }
        out.extend_from_slice(&domain_blob);
        out.extend_from_slice(&path_blob);

        for &ch in &self.common_token_hashes {
            out.extend_from_slice(&ch.to_le_bytes());
        }
        for &did in &self.doc_ids {
            out.extend_from_slice(&did.to_le_bytes());
        }
        for &cid in &self.cell_ids {
            out.extend_from_slice(&cid.to_le_bytes());
        }
        out.extend_from_slice(&self.rabitq_codes);
        for &ob in &self.rabitq_ob_dots {
            out.push(quantize_u8_unit(ob));
        }
        for &rn in &self.rabitq_res_norms {
            out.push(quantize_u8_unit(rn / 2.0));
        }
        for &lo in &self.rare_lo {
            out.extend_from_slice(&lo.to_le_bytes());
        }
        for &hi in &self.rare_hi {
            out.extend_from_slice(&hi.to_le_bytes());
        }
        if version == FORMAT_VERSION_V1 {
            for &dom_id in &self.domain_ids {
                out.extend_from_slice(&(dom_id as u16).to_le_bytes());
            }
        } else {
            for &dom_id in &self.domain_ids {
                out.extend_from_slice(&dom_id.to_le_bytes());
            }
        }
        for &auth in &self.authorities {
            out.push(quantize_u8_unit(auth));
        }
        for &mdl in &self.mdl_surprisals {
            out.push(quantize_u8_unit(mdl));
        }

        Ok(out)
    }

    /// Reconstruct a ready-to-query `MeridianIndex` strictly from `MRD1` (v1 or v2) bytes.
    pub fn deserialize(blob: &[u8]) -> Result<Self, String> {
        if blob.len() < 43 {
            return Err("Serialized MeridianIndex too short".to_string());
        }
        if &blob[0..4] != MAGIC {
            return Err("Invalid MeridianIndex serialized header magic".to_string());
        }
        let version = blob[4];
        if version != FORMAT_VERSION_V1 && version != FORMAT_VERSION_V2 {
            return Err(format!("Unsupported MeridianIndex version: {version}"));
        }
        if version == FORMAT_VERSION_V2 && blob.len() < 45 {
            return Err("Serialized MeridianIndex v2 too short".to_string());
        }

        let mut off = 5usize;
        let read_u32 = |pos: &mut usize| -> u32 {
            let v = u32::from_le_bytes([blob[*pos], blob[*pos + 1], blob[*pos + 2], blob[*pos + 3]]);
            *pos += 4;
            v
        };
        let read_u16 = |pos: &mut usize| -> u16 {
            let v = u16::from_le_bytes([blob[*pos], blob[*pos + 1]]);
            *pos += 2;
            v
        };

        let n = read_u32(&mut off) as usize;
        let dim = read_u32(&mut off) as usize;
        let rot_seed = read_u32(&mut off);
        let num_cells = read_u16(&mut off) as usize;
        let num_domains = if version == FORMAT_VERSION_V1 {
            read_u16(&mut off) as usize
        } else {
            read_u32(&mut off) as usize
        };
        let n_probe = read_u16(&mut off) as usize;
        let k_hashes = read_u32(&mut off);
        let dom_len = read_u32(&mut off) as usize;
        let path_len = read_u32(&mut off) as usize;
        let common_cnt = read_u32(&mut off) as usize;

        if dim == 0 || dim % 8 != 0 {
            return Err("Invalid dim in MeridianIndex header".to_string());
        }

        let max_dom_final = blob[off] as usize;
        let max_dom_b = blob[off + 1] as usize;
        let track_b_slots = blob[off + 2] as usize;
        let top_rare = blob[off + 3] as usize;
        off += 4;

        let params = IndexParams {
            num_cells,
            n_probe,
            k_hashes,
            rot_seed,
            max_per_domain_final: max_dom_final,
            max_per_domain_track_b: max_dom_b,
            track_b_slots,
            top_rare_per_doc: top_rare,
            ..IndexParams::default()
        };

        let code_bytes = dim / 8;
        let dom_id_bytes = if version == FORMAT_VERSION_V1 { 2 } else { 4 };
        let expected_rem = num_cells * 4
            + num_cells * dim
            + dom_len
            + path_len
            + common_cnt * 4
            + n * (4 + 2 + code_bytes + 1 + 1 + 8 + 8 + dom_id_bytes + 1 + 1);
        if blob.len() - off != expected_rem {
            return Err(format!(
                "MeridianIndex length mismatch: remaining {}, expected {expected_rem}",
                blob.len() - off
            ));
        }

        let mut c_scales = Vec::with_capacity(num_cells);
        for _ in 0..num_cells {
            let f = f32::from_le_bytes([blob[off], blob[off + 1], blob[off + 2], blob[off + 3]]);
            c_scales.push(f);
            off += 4;
        }
        let mut centroids = vec![0.0f32; num_cells * dim];
        for c in 0..num_cells {
            let scale = c_scales[c];
            for j in 0..dim {
                let q_i8 = blob[off] as i8;
                centroids[c * dim + j] = (q_i8 as f32) * scale;
                off += 1;
            }
        }

        let dom_raw_bytes = decompress_zlib(&blob[off..off + dom_len])?;
        off += dom_len;
        let dom_raw = std::str::from_utf8(&dom_raw_bytes).map_err(|e| e.to_string())?;
        let domains: Vec<String> = if dom_raw.is_empty() {
            Vec::new()
        } else {
            dom_raw.split('\n').map(|s| s.to_string()).collect()
        };
        if domains.len() != num_domains {
            return Err("Corrupt domain table in serialized MeridianIndex".to_string());
        }

        let path_raw_bytes = decompress_zlib(&blob[off..off + path_len])?;
        off += path_len;
        let path_raw = std::str::from_utf8(&path_raw_bytes).map_err(|e| e.to_string())?;
        let url_paths: Vec<String> = if n == 0 {
            Vec::new()
        } else {
            path_raw.split('\n').map(|s| s.to_string()).collect()
        };

        let mut common_token_hashes = Vec::with_capacity(common_cnt);
        for _ in 0..common_cnt {
            common_token_hashes.push(read_u32(&mut off));
        }
        let mut doc_ids = Vec::with_capacity(n);
        for _ in 0..n {
            doc_ids.push(read_u32(&mut off));
        }
        let mut cell_ids = Vec::with_capacity(n);
        for _ in 0..n {
            cell_ids.push(read_u16(&mut off));
        }
        let rabitq_codes = blob[off..off + n * code_bytes].to_vec();
        off += n * code_bytes;
        let rabitq_ob_dots: Vec<f32> = blob[off..off + n].iter().map(|&b| (b as f32) / 255.0).collect();
        off += n;
        let rabitq_res_norms: Vec<f32> = blob[off..off + n]
            .iter()
            .map(|&b| ((b as f32) / 255.0) * 2.0)
            .collect();
        off += n;

        let mut rare_lo = Vec::with_capacity(n);
        for _ in 0..n {
            let v = u64::from_le_bytes(blob[off..off + 8].try_into().unwrap());
            rare_lo.push(v);
            off += 8;
        }
        let mut rare_hi = Vec::with_capacity(n);
        for _ in 0..n {
            let v = u64::from_le_bytes(blob[off..off + 8].try_into().unwrap());
            rare_hi.push(v);
            off += 8;
        }
        let mut domain_ids = Vec::with_capacity(n);
        if version == FORMAT_VERSION_V1 {
            for _ in 0..n {
                domain_ids.push(read_u16(&mut off) as u32);
            }
        } else {
            for _ in 0..n {
                domain_ids.push(read_u32(&mut off));
            }
        }
        let authorities: Vec<f32> = blob[off..off + n].iter().map(|&b| (b as f32) / 255.0).collect();
        off += n;
        let mdl_surprisals: Vec<f32> = blob[off..off + n].iter().map(|&b| (b as f32) / 255.0).collect();
        off += n;
        debug_assert_eq!(off, blob.len());

        Ok(Self::from_parts(
            dim,
            rot_seed,
            centroids,
            num_cells,
            doc_ids,
            cell_ids,
            rabitq_codes,
            rabitq_ob_dots,
            rabitq_res_norms,
            rare_lo,
            rare_hi,
            domain_ids,
            authorities,
            mdl_surprisals,
            domains,
            url_paths,
            common_token_hashes,
            params,
        ))
    }

    /// Execute Dual-Coordinate search + L1 LUT RaBitQ + Track A/B fusion.
    pub fn search(&self, query_vec: &[f32], query_tokens: &[&str], top_k: usize) -> Vec<u32> {
        let n = self.doc_ids.len();
        if n == 0 || top_k == 0 || query_vec.len() != self.dim {
            return Vec::new();
        }

        // Normalize query vector & compute rotated query vector q_rot = rot @ q
        let q_norm = query_vec.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-12);
        let q: Vec<f32> = query_vec.iter().map(|&x| x / q_norm).collect();
        let mut q_rot = vec![0.0f32; self.dim];
        for j in 0..self.dim {
            q_rot[j] = dot_slice(&self.rot[j * self.dim..(j + 1) * self.dim], &q);
        }

        // Precompute 8-bit L1 LUT: byte_idx -> 256 possible partial sums * inv_sqrt_dim
        let code_bytes = self.dim / 8;
        let inv_sqrt_dim = 1.0f32 / (self.dim as f32).sqrt();
        let mut lut = vec![0.0f32; code_bytes * 256];
        for b in 0..code_bytes {
            let base_q = &q_rot[b * 8..(b + 1) * 8];
            let lut_row = &mut lut[b * 256..(b + 1) * 256];
            for (byte_val, slot) in lut_row.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for bit in 0..8 {
                    let sign = if ((byte_val >> (7 - bit)) & 1) == 1 {
                        1.0f32
                    } else {
                        -1.0f32
                    };
                    acc += sign * base_q[bit];
                }
                *slot = acc * inv_sqrt_dim;
            }
        }

        // 1. Local Semantic Cell routing
        let mut c_dots = Vec::with_capacity(self.num_cells);
        for c in 0..self.num_cells {
            c_dots.push(dot_slice(&self.centroids[c * self.dim..(c + 1) * self.dim], &q));
        }
        let n_probe = self.params.n_probe.min(self.num_cells);
        let mut cell_order: Vec<usize> = (0..self.num_cells).collect();
        if n_probe < self.num_cells {
            let nth = self.num_cells - n_probe;
            cell_order.select_nth_unstable_by(nth, |&a, &b| c_dots[a].total_cmp(&c_dots[b]));
        }
        let probed_cells = &cell_order[self.num_cells - n_probe..];

        // 2. Rare-token auxiliary Bloom lookup
        let mut rare_masks: Vec<(u64, u64)> = Vec::new();
        for &raw_tok in query_tokens {
            let low = raw_tok.to_ascii_lowercase();
            if low.len() >= 3
                && !is_stopword(&low)
                && !self.common_hash_set.contains(&token_hash32(&low))
            {
                rare_masks.push(encode_rare_filter(
                    std::iter::once(low.as_str()),
                    self.params.k_hashes,
                ));
            }
        }

        // Union candidate indices cleanly with deduplicating vector
        let mut in_cand = vec![false; n];
        let mut cand_idx: Vec<usize> = Vec::with_capacity(n / 4);
        for &cid in probed_cells {
            for &g_idx in &self.cell_buckets[cid] {
                if !in_cand[g_idx] {
                    in_cand[g_idx] = true;
                    cand_idx.push(g_idx);
                }
            }
        }
        if !rare_masks.is_empty() {
            for i in 0..n {
                if in_cand[i] {
                    continue;
                }
                let lo = self.rare_lo[i];
                let hi = self.rare_hi[i];
                if rare_masks
                    .iter()
                    .any(|&(mlo, mhi)| (lo & mlo) == mlo && (hi & mhi) == mhi)
                {
                    in_cand[i] = true;
                    cand_idx.push(i);
                }
            }
        }
        if cand_idx.is_empty() {
            return Vec::new();
        }
        cand_idx.sort_unstable();

        // 3. L1 LUT RaBitQ inner-product estimation + Track A / Track B scoring
        let m = cand_idx.len();
        let mut sim_est = Vec::with_capacity(m);
        let mut sim_max = f32::NEG_INFINITY;

        for &g_idx in &cand_idx {
            let code_row = &self.rabitq_codes[g_idx * code_bytes..(g_idx + 1) * code_bytes];
            let mut bar_o_dot_q = 0.0f32;
            for b in 0..code_bytes {
                bar_o_dot_q += lut[b * 256 + (code_row[b] as usize)];
            }
            let ob = self.rabitq_ob_dots[g_idx].max(0.05);
            let res_est = self.rabitq_res_norms[g_idx] * (bar_o_dot_q / ob);
            let est = (c_dots[self.cell_ids[g_idx] as usize] + res_est).clamp(-1.0, 1.0);
            if est > sim_max {
                sim_max = est;
            }
            sim_est.push(est);
        }

        let sim_floor = (sim_max - 0.35).max(0.0);
        let sim_denom = (sim_max - sim_floor).max(1e-4);

        let mut score_a = Vec::with_capacity(m);
        let mut score_b = Vec::with_capacity(m);
        let mut rare_hits_arr = Vec::with_capacity(m);
        let mut mdl_arr = Vec::with_capacity(m);

        for (pos, &g_idx) in cand_idx.iter().enumerate() {
            let est = sim_est[pos];
            let sim_sharp_base = ((est - sim_floor) / sim_denom).clamp(0.0, 1.0);
            let sim_sharp = sim_sharp_base * sim_sharp_base;

            let mut rare_hits = 0.0f32;
            if !rare_masks.is_empty() {
                let lo = self.rare_lo[g_idx];
                let hi = self.rare_hi[g_idx];
                for &(mlo, mhi) in &rare_masks {
                    if (lo & mlo) == mlo && (hi & mhi) == mhi {
                        rare_hits += 1.0;
                    }
                }
            }

            let mdl = self.mdl_surprisals[g_idx];
            let (mdl_gate, sim_guard) = if self.is_bimodal {
                let mg = if mdl >= self.mdl_cut {
                    ((mdl - 0.25) / 0.55).clamp(0.0, 1.0).powf(2.5)
                } else {
                    0.0
                };
                let sg = ((est - (sim_max - 0.38).max(0.28)) / 0.22).clamp(0.0, 1.0);
                (mg, sg)
            } else {
                let mg = if mdl >= self.mdl_cut {
                    ((mdl - 0.15) / 0.70).clamp(0.15, 1.0).powf(0.80)
                } else {
                    0.0
                };
                let sg = ((est - (sim_max - 0.42).max(0.24)) / 0.20).clamp(0.0, 1.0);
                (mg, sg)
            };

            let rare_mdl_mult = if mdl >= self.mdl_cut {
                0.60 + 0.40 * mdl
            } else {
                0.0
            };
            let rare_term = rare_hits.min(2.0) * 0.90 * sim_guard * rare_mdl_mult;
            let auth = self.authorities[g_idx];

            score_a.push((sim_sharp * (0.94 + 0.06 * auth) * mdl_gate) + rare_term);
            score_b.push(
                (sim_sharp * (1.0 + 0.65 * (1.0 - auth)) * (0.35 + 0.65 * mdl) * mdl_gate)
                    + rare_term,
            );
            rare_hits_arr.push(rare_hits);
            mdl_arr.push(mdl);
        }

        // 4. Two-Channel Track A / Track B interleaved fusion + domain diversity
        let shortlist = (top_k.saturating_mul(64)).max(4096).min(m);
        let mut order_a: Vec<usize> = (0..m).collect();
        if shortlist < m {
            order_a.select_nth_unstable_by(shortlist, |&a, &b| score_a[b].total_cmp(&score_a[a]));
            order_a[..shortlist].sort_by(|&a, &b| score_a[b].total_cmp(&score_a[a]));
        } else {
            order_a.sort_by(|&a, &b| score_a[b].total_cmp(&score_a[a]));
        }
        let mut order_b: Vec<usize> = (0..m).collect();
        if shortlist < m {
            order_b.select_nth_unstable_by(shortlist, |&a, &b| score_b[b].total_cmp(&score_b[a]));
            order_b[..shortlist].sort_by(|&a, &b| score_b[b].total_cmp(&score_b[a]));
        } else {
            order_b.sort_by(|&a, &b| score_b[b].total_cmp(&score_b[a]));
        }

        let mut selected = Vec::with_capacity(top_k);
        let mut seen_docs: HashSet<u32> = HashSet::with_capacity(top_k * 2);
        let mut dom_counts_total: HashMap<u32, usize> = HashMap::new();
        let mut dom_counts_b: HashMap<u32, usize> = HashMap::new();

        let mut track_b_picked: Vec<usize> = Vec::with_capacity(self.params.track_b_slots);
        let rel_sim_thresh = sim_max - 0.25;
        for &pos in &order_b[..shortlist] {
            if track_b_picked.len() >= self.params.track_b_slots {
                break;
            }
            if mdl_arr[pos] < self.mdl_cut
                || (sim_est[pos] < rel_sim_thresh && rare_hits_arr[pos] < 1.0)
            {
                continue;
            }
            let g_idx = cand_idx[pos];
            let dom = self.domain_ids[g_idx];
            let cnt_b = dom_counts_b.get(&dom).copied().unwrap_or(0);
            if cnt_b >= self.params.max_per_domain_track_b {
                continue;
            }
            track_b_picked.push(g_idx);
            seen_docs.insert(self.doc_ids[g_idx]);
            dom_counts_b.insert(dom, cnt_b + 1);
        }

        let mut a_scored: Vec<(f32, usize)> = Vec::new();
        for &pos in &order_a[..shortlist] {
            if mdl_arr[pos] < self.mdl_cut {
                continue;
            }
            let g_idx = cand_idx[pos];
            let did = self.doc_ids[g_idx];
            if seen_docs.contains(&did) {
                continue;
            }
            let dom = self.domain_ids[g_idx];
            let cnt = dom_counts_total.get(&dom).copied().unwrap_or(0);
            if cnt >= self.params.max_per_domain_final {
                continue;
            }
            let adj = score_a[pos] * 0.985f32.powi(cnt.min(6) as i32);
            a_scored.push((adj, g_idx));
            seen_docs.insert(did);
            dom_counts_total.insert(dom, cnt + 1);
        }
        a_scored.sort_by(|x, y| y.0.total_cmp(&x.0));
        let a_list: Vec<usize> = a_scored.into_iter().take(top_k).map(|x| x.1).collect();

        let mut ia = 0usize;
        let mut ib = 0usize;
        while selected.len() < top_k && (ia < a_list.len() || ib < track_b_picked.len()) {
            if ia < a_list.len() && selected.len() < top_k {
                selected.push(self.doc_ids[a_list[ia]]);
                ia += 1;
            }
            if ib < track_b_picked.len() && selected.len() < top_k {
                selected.push(self.doc_ids[track_b_picked[ib]]);
                ib += 1;
            }
        }

        if selected.len() < top_k {
            let mut picked_set: HashSet<u32> = selected.iter().copied().collect();
            for &pos in &order_a {
                if selected.len() >= top_k {
                    break;
                }
                if mdl_arr[pos] < self.mdl_cut {
                    continue;
                }
                let did = self.doc_ids[cand_idx[pos]];
                if picked_set.insert(did) {
                    selected.push(did);
                }
            }
        }

        selected
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_sample(n: usize, dim: usize) -> (Vec<(u32, String, String, f32, String, Vec<f32>)>, Vec<f32>) {
        let mut rng = 42u64;
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let mut emb = vec![0.0f32; dim];
            let topic = i % 8;
            for j in 0..dim {
                let r = ((splitmix64_next(&mut rng) >> 40) as f32) / 16777216.0 - 0.5;
                emb[j] = r + if (j % 8) == topic { 1.4 } else { 0.0 };
            }
            let is_slop = i % 3 == 2;
            let text = if is_slop {
                "in todays rapidly evolving digital landscape understanding scalable best practices"
                    .to_string()
            } else {
                format!(
                    "t{topic}_kernel_a{i} t{topic}_trace_b{i} t{topic}_bench_c{i} t{topic}_proto_d{i} t{topic}_xid_{i} t{topic}_spec_{i}"
                )
            };
            let dom = format!("site{}.org", if is_slop { 0 } else { i });
            let url = format!("https://{dom}/doc/{i}");
            let auth = if is_slop { 0.7 } else if i % 4 == 0 { 0.0 } else { 0.85 };
            rows.push((i as u32, url, dom, auth, text, emb));
        }
        let query_vec = rows[0].5.clone();
        (rows, query_vec)
    }

    #[test]
    fn roundtrip_mrd1_serialize_deserialize_preserves_search_exactness() {
        let dim = 64;
        let (rows, qv) = synthetic_sample(160, dim);
        let docs: Vec<CrawlDoc<'_>> = rows
            .iter()
            .map(|r| CrawlDoc {
                doc_id: r.0,
                url: &r.1,
                domain: &r.2,
                authority: r.3,
                text: &r.4,
                embedding: &r.5,
            })
            .collect();

        let idx = MeridianIndex::build(&docs, dim, None).unwrap();
        let blob = idx.serialize().unwrap();
        assert_eq!(&blob[0..4], b"MRD1");
        let bytes_per_page = (blob.len() as f64) / (docs.len() as f64);
        assert!(bytes_per_page < 100.0, "bytes/page too high: {bytes_per_page}");

        let mem_res = idx.search(&qv, &[&format!("t{topic}_trace_b0", topic = 0), "t0_xid_0"], 10);
        drop(idx);

        let reloaded = MeridianIndex::deserialize(&blob).unwrap();
        let disk_res = reloaded.search(&qv, &["t0_trace_b0", "t0_xid_0"], 10);
        assert_eq!(mem_res, disk_res);
        assert!(disk_res.contains(&0));
    }

    #[test]
    fn rabitq_l1_lut_matches_direct_sign_dot_product() {
        let dim = 256usize;
        let rot = orthogonal_rotation(dim, 1337);
        let mut rng = 99u64;
        let q: Vec<f32> = (0..dim)
            .map(|_| ((splitmix64_next(&mut rng) >> 40) as f32) / 16777216.0 - 0.5)
            .collect();
        let res_u: Vec<f32> = (0..dim)
            .map(|_| ((splitmix64_next(&mut rng) >> 40) as f32) / 16777216.0 - 0.5)
            .collect();
        let code_bytes = dim / 8;
        let mut code = vec![0u8; code_bytes];
        let mut direct_sign_dot = 0.0f32;
        let inv_sqrt_dim = 1.0f32 / (dim as f32).sqrt();

        let mut q_rot = vec![0.0f32; dim];
        for j in 0..dim {
            q_rot[j] = dot_slice(&rot[j * dim..(j + 1) * dim], &q);
        }
        for b in 0..code_bytes {
            let mut byte_val = 0u8;
            for bit in 0..8 {
                let j = b * 8 + bit;
                let rot_v = dot_slice(&res_u, &rot[j * dim..(j + 1) * dim]);
                let sign = if rot_v >= 0.0 {
                    byte_val |= 1u8 << (7 - bit);
                    1.0f32
                } else {
                    -1.0f32
                };
                direct_sign_dot += sign * q_rot[j];
            }
            code[b] = byte_val;
        }
        direct_sign_dot *= inv_sqrt_dim;

        let mut lut_dot = 0.0f32;
        for b in 0..code_bytes {
            let base_q = &q_rot[b * 8..(b + 1) * 8];
            let byte_val = code[b] as usize;
            let mut acc = 0.0f32;
            for bit in 0..8 {
                let sign = if ((byte_val >> (7 - bit)) & 1) == 1 {
                    1.0f32
                } else {
                    -1.0f32
                };
                acc += sign * base_q[bit];
            }
            lut_dot += acc * inv_sqrt_dim;
        }
        assert!((direct_sign_dot - lut_dot).abs() < 1e-5);
    }

    #[test]
    fn mrd1_v2_roundtrip_over_65535_domains_and_clean_regime() {
        let dim = 16usize;
        // Verify <=65,535 domains stay version 1
        let (rows_v1, _) = synthetic_sample(40, dim);
        let docs_v1: Vec<CrawlDoc<'_>> = rows_v1
            .iter()
            .map(|r| CrawlDoc {
                doc_id: r.0,
                url: &r.1,
                domain: &r.2,
                authority: r.3,
                text: &r.4,
                embedding: &r.5,
            })
            .collect();
        let blob_v1 = MeridianIndex::build(&docs_v1, dim, None)
            .unwrap()
            .serialize()
            .unwrap();
        assert_eq!(blob_v1[4], FORMAT_VERSION_V1);

        // Verify >65,535 distinct domains cleanly promote to version 2 & round-trip
        let n = 70_000usize;
        let mut rng = 777u64;
        let mut owned = Vec::with_capacity(n);
        for i in 0..n {
            let mut emb = vec![0.0f32; dim];
            let topic = i % 16;
            for j in 0..dim {
                let r = ((splitmix64_next(&mut rng) >> 40) as f32) / 16777216.0 - 0.5;
                emb[j] = r + if j == topic { 2.0 } else { 0.0 };
            }
            let dom = format!("indie-d{i}.org");
            let url = format!("https://{dom}/p/{i}");
            let text = format!("unique_{i} topic_{topic} meridian_clean_article_{i} research_{i} study_{i}");
            owned.push((i as u32, url, dom, 0.0f32, text, emb));
        }
        let docs: Vec<CrawlDoc<'_>> = owned
            .iter()
            .map(|r| CrawlDoc {
                doc_id: r.0,
                url: &r.1,
                domain: &r.2,
                authority: r.3,
                text: &r.4,
                embedding: &r.5,
            })
            .collect();
        let idx = MeridianIndex::build(&docs, dim, None).unwrap();
        assert_eq!(idx.domains.len(), n);
        assert!(idx.num_cells >= 264);
        assert!(!idx.is_bimodal);
        assert!(idx.mdl_cut <= 0.35);

        let blob = idx.serialize().unwrap();
        assert_eq!(&blob[0..4], b"MRD1");
        assert_eq!(blob[4], FORMAT_VERSION_V2);
        let bpp = (blob.len() as f64) / (n as f64);
        assert!(bpp < 100.0, "bytes/page too high at 70k domains: {bpp}");

        let mem_res = idx.search(&owned[0].5, &["unique_0", "meridian_clean_article_0"], 10);
        drop(idx);

        let reloaded = MeridianIndex::deserialize(&blob).unwrap();
        assert_eq!(reloaded.domains.len(), n);
        assert_eq!(reloaded.domain_ids[n - 1], (n - 1) as u32);
        let disk_res = reloaded.search(&owned[0].5, &["unique_0", "meridian_clean_article_0"], 10);
        assert_eq!(mem_res, disk_res);
        assert!(disk_res.contains(&0));
    }

    #[test]
    fn large_cell_count_dispersion_folding_does_not_panic() {
        let dim = 16usize;
        let (rows, qv) = synthetic_sample(4000, dim);
        let docs: Vec<CrawlDoc<'_>> = rows
            .iter()
            .map(|r| CrawlDoc {
                doc_id: r.0,
                url: &r.1,
                domain: &r.2,
                authority: r.3,
                text: &r.4,
                embedding: &r.5,
            })
            .collect();
        let params = IndexParams {
            num_cells: 300,
            ..IndexParams::default()
        };
        let idx = MeridianIndex::build(&docs, dim, Some(params)).unwrap();
        assert_eq!(idx.num_cells, 300);
        let blob = idx.serialize().unwrap();
        let reloaded = MeridianIndex::deserialize(&blob).unwrap();
        let res = reloaded.search(&qv, &["t0_trace_b0"], 10);
        assert!(!res.is_empty());
    }
}
