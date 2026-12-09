//! Panic-safe C-ABI exports (`libmeridian_crawl.so`) for Oracle #3 verification.

use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::attestation::fuzz_attestation;
use crate::capsule::WebIndexCapsule;
use crate::lease::{fuzz_scaled_crawl_leases, CrawlLeaseConfig};
use crate::lsm::fuzz_scaled_lsm;
use crate::model_check::verify_all_four_bfs;
use crate::vec2vec::{
    fit_orthogonal_procrustes, max_orthogonality_error, verify_vec2vec_numerical_bridge,
};

#[no_mangle]
pub unsafe extern "C" fn meridian_crawl_bfs_verify_all(
    out_states: *mut u64,
    out_transitions: *mut u64,
    out_passed: *mut u8,
    out_elapsed_ms: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_states.is_null()
            || out_transitions.is_null()
            || out_passed.is_null()
            || out_elapsed_ms.is_null()
        {
            return -1;
        }
        let summaries = verify_all_four_bfs();
        let st_s = std::slice::from_raw_parts_mut(out_states, 4);
        let tr_s = std::slice::from_raw_parts_mut(out_transitions, 4);
        let ok_s = std::slice::from_raw_parts_mut(out_passed, 4);
        let ms_s = std::slice::from_raw_parts_mut(out_elapsed_ms, 4);
        for (i, s) in summaries.iter().enumerate().take(4) {
            st_s[i] = s.states_explored as u64;
            tr_s[i] = s.transitions_explored as u64;
            ok_s[i] = if s.all_passed { 1 } else { 0 };
            ms_s[i] = s.elapsed_ms;
        }
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_crawl_fuzz_lsm(
    trials: usize,
    ops_per_trial: usize,
    num_keys: usize,
    seed: u64,
    out_steps: *mut u64,
    out_failures: *mut u64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_steps.is_null() || out_failures.is_null() {
            return -1;
        }
        let (steps, failures) = fuzz_scaled_lsm(trials, ops_per_trial, num_keys, seed);
        *out_steps = steps as u64;
        *out_failures = failures as u64;
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_crawl_fuzz_leases(
    trials: usize,
    ticks_per_trial: usize,
    num_peers: usize,
    k_leases: usize,
    lease_ttl: i32,
    crawl_delay: i32,
    max_skew: i32,
    seed: u64,
    out_steps: *mut u64,
    out_failures: *mut u64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_steps.is_null() || out_failures.is_null() {
            return -1;
        }
        let cfg = CrawlLeaseConfig {
            k_leases,
            lease_ttl,
            crawl_delay,
            max_skew,
            skew_grace_multiplier: 2,
        };
        let (steps, failures) =
            fuzz_scaled_crawl_leases(trials, ticks_per_trial, num_peers, cfg, seed);
        *out_steps = steps as u64;
        *out_failures = failures as u64;
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_crawl_fuzz_attestation(
    trials: usize,
    steps_per_trial: usize,
    seed: u64,
    out_steps: *mut u64,
    out_failures: *mut u64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_steps.is_null() || out_failures.is_null() {
            return -1;
        }
        let (steps, failures) = fuzz_attestation(trials, steps_per_trial, seed);
        *out_steps = steps as u64;
        *out_failures = failures as u64;
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_crawl_fit_procrustes(
    anchors_src_ptr: *const f64,
    anchors_tgt_ptr: *const f64,
    num_anchors: usize,
    dim: usize,
    out_w_ptr: *mut f64,
    out_ortho_err: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if num_anchors == 0 || dim == 0 {
            return 0;
        }
        if anchors_src_ptr.is_null()
            || anchors_tgt_ptr.is_null()
            || out_w_ptr.is_null()
            || out_ortho_err.is_null()
        {
            return -1;
        }
        let n_elem = num_anchors * dim;
        let src = std::slice::from_raw_parts(anchors_src_ptr, n_elem);
        let tgt = std::slice::from_raw_parts(anchors_tgt_ptr, n_elem);
        let w = fit_orthogonal_procrustes(src, tgt, num_anchors, dim);
        let err = max_orthogonality_error(&w, dim);
        let out_w = std::slice::from_raw_parts_mut(out_w_ptr, dim * dim);
        out_w.copy_from_slice(&w);
        *out_ortho_err = err;
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_crawl_verify_vec2vec(
    dim: usize,
    num_anchors: usize,
    num_queries: usize,
    seed: u64,
    out_one_hop_cos: *mut f64,
    out_three_hop_cos: *mut f64,
    out_ortho_err: *mut f64,
    out_passed: *mut u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_one_hop_cos.is_null()
            || out_three_hop_cos.is_null()
            || out_ortho_err.is_null()
            || out_passed.is_null()
        {
            return -1;
        }
        let res = verify_vec2vec_numerical_bridge(dim, num_anchors, num_queries, seed);
        *out_one_hop_cos = res.one_hop_mean_cosine;
        *out_three_hop_cos = res.three_hop_uncalibrated_cosine;
        *out_ortho_err = res.max_ortho_error;
        *out_passed = if res.passed { 1 } else { 0 };
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_crawl_capsule_roundtrip_check(
    pow_bits: u8,
    out_wire_bytes: *mut usize,
    out_hashes_tried: *mut u64,
    out_valid: *mut u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_wire_bytes.is_null() || out_hashes_tried.is_null() || out_valid.is_null() {
            return -1;
        }
        let secret = [0x42u8; 32];
        let Ok((cap, tries)) = WebIndexCapsule::build_and_sign(
            "indie.example.org".into(),
            "https://indie.example.org/posts/kernel-notes".into(),
            1,
            1_765_000_000,
            vec![
                "Measuring page cache miss latency on NVMe drives.".into(),
                "Raw trace buffers show 14 us p99 tail behavior.".into(),
            ],
            pow_bits,
            &secret,
        ) else {
            *out_valid = 0;
            return -1;
        };
        let Ok(wire) = cap.serialize() else {
            *out_valid = 0;
            return -1;
        };
        let Ok(back) = WebIndexCapsule::deserialize(&wire) else {
            *out_valid = 0;
            return -1;
        };
        let mut tampered = back.clone();
        tampered.passage_chunks[0].push_str(" injected");
        let valid =
            back.verify_integrity(pow_bits, &secret).is_ok()
                && tampered.verify_integrity(pow_bits, &secret).is_err();

        *out_wire_bytes = wire.len();
        *out_hashes_tried = tries;
        *out_valid = if valid { 1 } else { 0 };
        0
    }))
    .unwrap_or(-1)
}
