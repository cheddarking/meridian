//! Rolling 1-Epoch `Vec2Vec` Migration Controller & Pure-Rust Multi-Core
//! Newton-Schulz Orthogonal Procrustes Alignment Solver (`Vec2VecBridge.tla`).

use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BridgeState {
    None = 0,
    Uncalibrated = 1,
    Verified = 2,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Vec2VecMigrationController {
    pub min_epoch: usize,
    pub max_epoch: usize,
    pub target_epoch: usize,
    pub max_epoch_window: usize,
    pub require_verified_bridge: bool,
    pub require_full_cell_migration: bool,
    pub bridge_state: BridgeState,
    pub migrated_cells: Vec<bool>,
    pub flag_day_blind: bool,
    pub premature_drop: bool,
    pub unverified_serve: bool,
}

impl Vec2VecMigrationController {
    pub fn new(num_cells: usize, target_epoch: usize) -> Self {
        Self {
            min_epoch: 0,
            max_epoch: 0,
            target_epoch,
            max_epoch_window: 1,
            require_verified_bridge: true,
            require_full_cell_migration: true,
            bridge_state: BridgeState::None,
            migrated_cells: vec![true; num_cells],
            flag_day_blind: false,
            premature_drop: false,
            unverified_serve: false,
        }
    }

    pub fn propose_epoch(&mut self) -> Result<(), &'static str> {
        if self.max_epoch >= self.target_epoch {
            return Err("Already at target epoch");
        }
        if (self.max_epoch - self.min_epoch) >= self.max_epoch_window {
            return Err("BoundedEpochWindow exceeded");
        }
        self.max_epoch += 1;
        self.bridge_state = BridgeState::Uncalibrated;
        self.migrated_cells.fill(false);
        Ok(())
    }

    pub fn verify_bridge(&mut self, eval: &Vec2VecEvalResult) -> Result<(), &'static str> {
        if self.min_epoch >= self.max_epoch || self.bridge_state != BridgeState::Uncalibrated {
            return Err("No uncalibrated bridge pending");
        }
        if !eval.passed {
            self.unverified_serve = true;
            return Err("Bridge cosine alignment below 0.96 gate");
        }
        self.bridge_state = BridgeState::Verified;
        Ok(())
    }

    pub fn migrate_cell(&mut self, cell: usize) -> Result<(), &'static str> {
        if self.min_epoch >= self.max_epoch || cell >= self.migrated_cells.len() {
            return Err("Invalid cell migration state");
        }
        if self.require_verified_bridge && self.bridge_state != BridgeState::Verified {
            return Err("Bridge not verified");
        }
        if self.bridge_state != BridgeState::Verified {
            self.unverified_serve = true;
        }
        self.migrated_cells[cell] = true;
        Ok(())
    }

    pub fn retire_old_epoch(&mut self) -> Result<(), &'static str> {
        if self.min_epoch >= self.max_epoch || self.bridge_state == BridgeState::None {
            return Err("No active rollout to retire");
        }
        let all_migrated = self.migrated_cells.iter().all(|&m| m);
        if self.require_full_cell_migration && !all_migrated {
            return Err("All cells must migrate before retiring prior epoch");
        }
        if !all_migrated {
            self.flag_day_blind = true;
            self.premature_drop = true;
        }
        self.min_epoch = self.max_epoch;
        self.bridge_state = BridgeState::None;
        self.migrated_cells.fill(true);
        Ok(())
    }

    pub fn check_invariants(&self) -> Result<(), &'static str> {
        if (self.max_epoch - self.min_epoch) > 1 {
            return Err("BoundedEpochWindow");
        }
        if self.flag_day_blind {
            return Err("ZeroFlagDayBlindness");
        }
        if self.premature_drop {
            return Err("NoPrematureBridgeDrop");
        }
        if self.unverified_serve {
            return Err("VerifiedBridgeRequired");
        }
        Ok(())
    }
}

/// Parallel `C = A^T * B` for `(rows x d)` row-major matrices -> `(d x d)` row-major.
fn matmul_at_b(a: &[f64], b: &[f64], rows: usize, d: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; d * d];
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);

    if workers > 1 && rows >= 128 && d >= 64 {
        let rows_per = rows.div_ceil(workers);
        let mut partials = vec![vec![0.0f64; d * d]; workers];
        std::thread::scope(|scope| {
            for (w_i, part) in partials.iter_mut().enumerate() {
                let r_start = w_i * rows_per;
                let r_end = (r_start + rows_per).min(rows);
                scope.spawn(move || {
                    for r in r_start..r_end {
                        let a_row = &a[r * d..(r + 1) * d];
                        let b_row = &b[r * d..(r + 1) * d];
                        for i in 0..d {
                            let av = a_row[i];
                            let p_row = &mut part[i * d..(i + 1) * d];
                            for j in 0..d {
                                p_row[j] += av * b_row[j];
                            }
                        }
                    }
                });
            }
        });
        for part in partials {
            for i in 0..d * d {
                out[i] += part[i];
            }
        }
    } else {
        for r in 0..rows {
            let a_row = &a[r * d..(r + 1) * d];
            let b_row = &b[r * d..(r + 1) * d];
            for i in 0..d {
                let av = a_row[i];
                let o_row = &mut out[i * d..(i + 1) * d];
                for j in 0..d {
                    o_row[j] += av * b_row[j];
                }
            }
        }
    }
    out
}

/// Parallel `(d x d) * (d x d)` row-major multiply.
fn matmul_sq(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; d * d];
    // Transpose `b` once for linear cache-friendly inner loop
    let mut bt = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..d {
            bt[j * d + i] = b[i * d + j];
        }
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);

    if workers > 1 && d >= 64 {
        let rows_per = d.div_ceil(workers);
        let bt_ref = &bt;
        std::thread::scope(|scope| {
            for (c_i, out_chunk) in out.chunks_mut(rows_per * d).enumerate() {
                let i_start = c_i * rows_per;
                let n_rows = out_chunk.len() / d;
                scope.spawn(move || {
                    for loc_i in 0..n_rows {
                        let a_row = &a[(i_start + loc_i) * d..(i_start + loc_i + 1) * d];
                        for j in 0..d {
                            let bt_row = &bt_ref[j * d..(j + 1) * d];
                            let mut s0 = 0.0f64;
                            let mut s1 = 0.0f64;
                            let mut s2 = 0.0f64;
                            let mut s3 = 0.0f64;
                            let blocks = d / 4;
                            for blk in 0..blocks {
                                let k = blk * 4;
                                s0 += a_row[k] * bt_row[k];
                                s1 += a_row[k + 1] * bt_row[k + 1];
                                s2 += a_row[k + 2] * bt_row[k + 2];
                                s3 += a_row[k + 3] * bt_row[k + 3];
                            }
                            let mut acc = (s0 + s1) + (s2 + s3);
                            for k in blocks * 4..d {
                                acc += a_row[k] * bt_row[k];
                            }
                            out_chunk[loc_i * d + j] = acc;
                        }
                    }
                });
            }
        });
    } else {
        for i in 0..d {
            let a_row = &a[i * d..(i + 1) * d];
            for j in 0..d {
                let bt_row = &bt[j * d..(j + 1) * d];
                let mut acc = 0.0f64;
                for k in 0..d {
                    acc += a_row[k] * bt_row[k];
                }
                out[i * d + j] = acc;
            }
        }
    }
    out
}

pub fn max_orthogonality_error(w: &[f64], d: usize) -> f64 {
    let wtw = matmul_at_b(w, w, d, d);
    let mut max_err = 0.0f64;
    for i in 0..d {
        for j in 0..d {
            let target = if i == j { 1.0 } else { 0.0 };
            max_err = max_err.max((wtw[i * d + j] - target).abs());
        }
    }
    max_err
}

/// Pure-Rust Newton-Schulz Orthogonal Procrustes solver finding the closest
/// orthogonal projection `W = argmin_{W^T W = I} || A_src W - A_tgt ||_F`.
pub fn fit_orthogonal_procrustes(
    anchors_src: &[f64],
    anchors_tgt: &[f64],
    num_anchors: usize,
    dim: usize,
) -> Vec<f64> {
    assert_eq!(anchors_src.len(), num_anchors * dim);
    assert_eq!(anchors_tgt.len(), num_anchors * dim);
    if dim == 0 {
        return Vec::new();
    }

    let m = matmul_at_b(anchors_src, anchors_tgt, num_anchors, dim);
    // Estimate sigma_max(M) via 12 power iterations on M^T M so all singular values < 1
    let g = matmul_at_b(&m, &m, dim, dim);
    let mut v = vec![1.0 / (dim as f64).sqrt(); dim];
    let mut gv = vec![0.0f64; dim];
    let mut lambda_max = 1.0f64;
    for _ in 0..14 {
        for i in 0..dim {
            let mut acc = 0.0f64;
            let row = &g[i * dim..(i + 1) * dim];
            for k in 0..dim {
                acc += row[k] * v[k];
            }
            gv[i] = acc;
        }
        let norm_sq: f64 = gv.iter().map(|x| x * x).sum();
        if norm_sq <= 1e-24 {
            lambda_max = 1.0;
            break;
        }
        let norm = norm_sq.sqrt();
        lambda_max = norm;
        let inv = 1.0 / norm;
        for i in 0..dim {
            v[i] = gv[i] * inv;
        }
    }

    let sigma_scale = lambda_max.sqrt().max(1e-12) * 1.05;
    let inv_scale = 1.0 / sigma_scale;
    let mut x: Vec<f64> = m.into_iter().map(|val| val * inv_scale).collect();

    for _iter in 0..32 {
        let mut xtx = matmul_at_b(&x, &x, dim, dim);
        let mut max_err = 0.0f64;
        for i in 0..dim {
            for j in 0..dim {
                let target = if i == j { 1.0 } else { 0.0 };
                max_err = max_err.max((xtx[i * dim + j] - target).abs());
            }
        }
        if max_err < 1e-9 {
            break;
        }
        // Build 0.5 * (3I - X^T X)
        for i in 0..dim {
            for j in 0..dim {
                let diag = if i == j { 3.0 } else { 0.0 };
                xtx[i * dim + j] = 0.5 * (diag - xtx[i * dim + j]);
            }
        }
        x = matmul_sq(&x, &xtx, dim);
    }

    x
}

/// Row-wise normalized projection `Q_proj = norm(Q * W)`.
pub fn project_vectors(queries: &[f64], bridge_w: &[f64], num_queries: usize, dim: usize) -> Vec<f64> {
    assert_eq!(queries.len(), num_queries * dim);
    assert_eq!(bridge_w.len(), dim * dim);
    let mut out = vec![0.0f64; num_queries * dim];
    for q in 0..num_queries {
        let q_row = &queries[q * dim..(q + 1) * dim];
        let o_row = &mut out[q * dim..(q + 1) * dim];
        for (j, &qv) in q_row.iter().enumerate() {
            let w_row = &bridge_w[j * dim..(j + 1) * dim];
            for k in 0..dim {
                o_row[k] += qv * w_row[k];
            }
        }
        let norm = o_row.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
        let inv = 1.0 / norm;
        for v in o_row.iter_mut() {
            *v *= inv;
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct Vec2VecEvalResult {
    pub dim: usize,
    pub one_hop_mean_cosine: f64,
    pub three_hop_uncalibrated_cosine: f64,
    pub max_ortho_error: f64,
    pub passed: bool,
    pub solve_ms: f64,
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn uniform_open01(state: &mut u64) -> f64 {
    let bits = (splitmix64_next(state) >> 11).max(1);
    (bits as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn fill_normal_matrix(rng: &mut u64, len: usize, std_dev: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; len];
    let mut i = 0usize;
    while i < len {
        let u1 = uniform_open01(rng);
        let u2 = uniform_open01(rng);
        let mag = (-2.0 * u1.ln()).sqrt() * std_dev;
        let ang = 2.0 * std::f64::consts::PI * u2;
        out[i] = mag * ang.cos();
        if i + 1 < len {
            out[i + 1] = mag * ang.sin();
        }
        i += 2;
    }
    out
}

fn normalize_rows(mat: &mut [f64], rows: usize, d: usize) {
    for r in 0..rows {
        let row = &mut mat[r * d..(r + 1) * d];
        let norm = row.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
        let inv = 1.0 / norm;
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
}

fn random_orthogonal(rng: &mut u64, d: usize) -> Vec<f64> {
    let mut q = fill_normal_matrix(rng, d * d, 1.0);
    // Modified Gram-Schmidt 2-pass orthonormalization
    for col in 0..d {
        for _ in 0..2 {
            for prev in 0..col {
                let mut dot = 0.0f64;
                for r in 0..d {
                    dot += q[r * d + col] * q[r * d + prev];
                }
                for r in 0..d {
                    q[r * d + col] -= dot * q[r * d + prev];
                }
            }
        }
        let mut nsq = 0.0f64;
        for r in 0..d {
            nsq += q[r * d + col] * q[r * d + col];
        }
        let inv = 1.0 / nsq.sqrt().max(1e-24);
        for r in 0..d {
            q[r * d + col] *= inv;
        }
    }
    q
}

/// Exact Rust analog of `oracle3/machines.py::verify_vec2vec_numerical_bridge`.
pub fn verify_vec2vec_numerical_bridge(
    dim: usize,
    num_anchors: usize,
    num_queries: usize,
    seed: u64,
) -> Vec2VecEvalResult {
    let mut rng = seed ^ 0x2E62_2E62_0000_0001;
    let mut anchors_src = fill_normal_matrix(&mut rng, num_anchors * dim, 1.0);
    normalize_rows(&mut anchors_src, num_anchors, dim);

    let mut queries_src = fill_normal_matrix(&mut rng, num_queries * dim, 1.0);
    normalize_rows(&mut queries_src, num_queries, dim);

    let rot = random_orthogonal(&mut rng, dim);
    let noise_a = fill_normal_matrix(&mut rng, num_anchors * dim, 0.01);
    let mut anchors_tgt = project_vectors(&anchors_src, &rot, num_anchors, dim);
    for i in 0..anchors_tgt.len() {
        anchors_tgt[i] += noise_a[i];
    }
    normalize_rows(&mut anchors_tgt, num_anchors, dim);

    let noise_q = fill_normal_matrix(&mut rng, num_queries * dim, 0.01);
    let mut queries_tgt_true = project_vectors(&queries_src, &rot, num_queries, dim);
    for i in 0..queries_tgt_true.len() {
        queries_tgt_true[i] += noise_q[i];
    }
    normalize_rows(&mut queries_tgt_true, num_queries, dim);

    let t0 = Instant::now();
    let bridge_w = fit_orthogonal_procrustes(&anchors_src, &anchors_tgt, num_anchors, dim);
    let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let max_ortho_error = max_orthogonality_error(&bridge_w, dim);

    let proj_1hop = project_vectors(&queries_src, &bridge_w, num_queries, dim);
    let mut sum_1hop = 0.0f64;
    for q in 0..num_queries {
        let mut dot = 0.0f64;
        for j in 0..dim {
            dot += proj_1hop[q * dim + j] * queries_tgt_true[q * dim + j];
        }
        sum_1hop += dot;
    }
    let one_hop_mean_cosine = sum_1hop / (num_queries.max(1) as f64);

    // 3-hop uncalibrated drift comparison
    let mut cur = queries_src.clone();
    let mut cum_rot = vec![0.0f64; dim * dim];
    for i in 0..dim {
        cum_rot[i * dim + i] = 1.0;
    }
    for _ in 0..3 {
        let step_rot = random_orthogonal(&mut rng, dim);
        cum_rot = matmul_sq(&cum_rot, &step_rot, dim);
        let step_noise = fill_normal_matrix(&mut rng, num_queries * dim, 0.035);
        cur = project_vectors(&cur, &step_rot, num_queries, dim);
        for i in 0..cur.len() {
            cur[i] += step_noise[i];
        }
        normalize_rows(&mut cur, num_queries, dim);
    }
    let true_3hop = project_vectors(&queries_src, &cum_rot, num_queries, dim);
    let mut sum_3hop = 0.0f64;
    for q in 0..num_queries {
        let mut dot = 0.0f64;
        for j in 0..dim {
            dot += cur[q * dim + j] * true_3hop[q * dim + j];
        }
        sum_3hop += dot;
    }
    let three_hop_uncalibrated_cosine = sum_3hop / (num_queries.max(1) as f64);

    let passed = one_hop_mean_cosine >= 0.96
        && three_hop_uncalibrated_cosine < 0.96
        && max_ortho_error < 1e-5;

    Vec2VecEvalResult {
        dim,
        one_hop_mean_cosine,
        three_hop_uncalibrated_cosine,
        max_ortho_error,
        passed,
        solve_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vec2vec_256d_newton_schulz_procrustes_beats_drift_gate() {
        let res = verify_vec2vec_numerical_bridge(256, 1_500, 500, 42);
        assert!(res.passed, "Vec2Vec bridge eval failed: {res:?}");
        assert!(res.one_hop_mean_cosine >= 0.98);
        assert!(res.three_hop_uncalibrated_cosine < 0.85);
        assert!(res.max_ortho_error < 1e-6);
    }
}
