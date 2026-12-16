//! Panic-safe C-ABI exports (`libmeridian_crawl.so`) for Oracle #3 verification.

use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::attestation::fuzz_attestation;
use crate::capsule::WebIndexCapsule;
use crate::lease::{fuzz_scaled_crawl_leases, CrawlLeaseConfig};
use crate::lsm::fuzz_scaled_lsm;
use crate::model_check::verify_all_four_bfs;
use crate::robots::{has_html_noindex, header_has_noindex, RobotsPolicy};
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

unsafe fn read_lossy_arg(ptr: *const u8, len: usize) -> Result<String, i32> {
    if len == 0 {
        return Ok(String::new());
    }
    if ptr.is_null() {
        return Err(-1);
    }
    let slice = std::slice::from_raw_parts(ptr, len);
    Ok(String::from_utf8_lossy(slice).into_owned())
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn meridian_crawl_check_robots(
    robots_ptr: *const u8,
    robots_len: usize,
    ua_ptr: *const u8,
    ua_len: usize,
    path_ptr: *const u8,
    path_len: usize,
    out_allowed: *mut u8,
    out_delay_s: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_allowed.is_null() || out_delay_s.is_null() {
            return -1;
        }
        let Ok(robots_txt) = read_lossy_arg(robots_ptr, robots_len) else {
            return -1;
        };
        let Ok(ua) = read_lossy_arg(ua_ptr, ua_len) else {
            return -1;
        };
        let Ok(path) = read_lossy_arg(path_ptr, path_len) else {
            return -1;
        };
        let eff_ua = if ua.is_empty() { "MeridianBot" } else { ua.as_str() };
        let eff_path = if path.is_empty() { "/" } else { path.as_str() };
        let policy = RobotsPolicy::parse(&robots_txt, eff_ua);
        *out_allowed = if policy.is_allowed(eff_path) { 1 } else { 0 };
        *out_delay_s = policy.crawl_delay_secs.unwrap_or(0.0);
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_crawl_check_noindex(
    html_ptr: *const u8,
    html_len: usize,
    xrobots_ptr: *const u8,
    xrobots_len: usize,
    out_noindex: *mut u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_noindex.is_null() {
            return -1;
        }
        let Ok(html) = read_lossy_arg(html_ptr, html_len) else {
            return -1;
        };
        let Ok(xrobots) = read_lossy_arg(xrobots_ptr, xrobots_len) else {
            return -1;
        };
        let blocked = has_html_noindex(&html) || header_has_noindex(&xrobots);
        *out_noindex = if blocked { 1 } else { 0 };
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn meridian_crawl_mint_capsule(
    domain_ptr: *const u8,
    domain_len: usize,
    url_ptr: *const u8,
    url_len: usize,
    text_ptr: *const u8,
    text_len: usize,
    epoch: u64,
    timestamp_unix: u64,
    pow_bits: u8,
    secret_ptr: *const u8,
    out_wire_ptr: *mut u8,
    out_wire_cap: usize,
    out_wire_len: *mut usize,
    out_hashes: *mut u64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_wire_len.is_null()
            || out_hashes.is_null()
            || secret_ptr.is_null()
            || domain_len == 0
            || url_len == 0
            || text_len == 0
        {
            return -1;
        }
        *out_wire_len = 0;
        *out_hashes = 0;

        let Ok(domain) = read_lossy_arg(domain_ptr, domain_len) else {
            return -1;
        };
        let Ok(url) = read_lossy_arg(url_ptr, url_len) else {
            return -1;
        };
        let Ok(text) = read_lossy_arg(text_ptr, text_len) else {
            return -1;
        };

        let mut chunks: Vec<String> = text
            .split("\n\n")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .take(16)
            .map(ToString::to_string)
            .collect();
        if chunks.is_empty() {
            chunks.push(text);
        }

        let sec_slice = std::slice::from_raw_parts(secret_ptr, 32);
        let mut secret = [0u8; 32];
        secret.copy_from_slice(sec_slice);

        let Ok((cap, tries)) = WebIndexCapsule::build_and_sign(
            domain,
            url,
            epoch,
            timestamp_unix,
            chunks,
            pow_bits,
            &secret,
        ) else {
            return -1;
        };
        if cap.verify_integrity(pow_bits, &secret).is_err() {
            return -1;
        }
        let Ok(wire) = cap.serialize() else {
            return -1;
        };

        *out_wire_len = wire.len();
        *out_hashes = tries;
        if wire.len() > out_wire_cap || out_wire_ptr.is_null() {
            return -2;
        }
        let out_slice = std::slice::from_raw_parts_mut(out_wire_ptr, wire.len());
        out_slice.copy_from_slice(&wire);
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_crawl_verify_capsule(
    wire_ptr: *const u8,
    wire_len: usize,
    min_pow_bits: u8,
    secret_ptr: *const u8,
    out_valid: *mut u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_valid.is_null() || secret_ptr.is_null() || wire_ptr.is_null() || wire_len == 0 {
            return -1;
        }
        *out_valid = 0;
        let wire = std::slice::from_raw_parts(wire_ptr, wire_len);
        let sec_slice = std::slice::from_raw_parts(secret_ptr, 32);
        let mut secret = [0u8; 32];
        secret.copy_from_slice(sec_slice);

        let valid = match WebIndexCapsule::deserialize(wire) {
            Ok(cap) => cap.verify_integrity(min_pow_bits, &secret).is_ok(),
            Err(_) => false,
        };
        *out_valid = if valid { 1 } else { 0 };
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_crawl_verify_public_capsule(
    wire_ptr: *const u8,
    wire_len: usize,
    expected_domain_ptr: *const u8,
    expected_domain_len: usize,
    min_pow_bits: u8,
    out_valid: *mut u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_valid.is_null()
            || wire_ptr.is_null()
            || wire_len == 0
            || expected_domain_ptr.is_null()
            || expected_domain_len == 0
        {
            return -1;
        }
        *out_valid = 0;
        let Ok(expected_domain) = read_lossy_arg(expected_domain_ptr, expected_domain_len) else {
            return -1;
        };
        let wire = std::slice::from_raw_parts(wire_ptr, wire_len);
        let valid = match WebIndexCapsule::deserialize(wire) {
            Ok(cap) => cap.verify_public_origin(&expected_domain, min_pow_bits).is_ok(),
            Err(_) => false,
        };
        *out_valid = if valid { 1 } else { 0 };
        0
    }))
    .unwrap_or(-1)
}
