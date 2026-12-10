//! Panic-safe C-ABI exports (`libmeridian_rank.so`) for Oracle #1 & Engine 3 integration.

use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::fusion::{
    fuse_two_channel, score_and_rank_engine3, Engine3ScoreInput, EpistemicFusionConfig,
    Tier1Candidate, TrackFusionConfig,
};
use crate::guardrails::{detect_prompt_injection, extract_equal_length_spans, extract_query_centered_clip};
use crate::lens::{ComposableTrustEngine, TrustLensSpec};

unsafe fn string_to_heap(s: String, out_ptr: *mut *mut u8, out_len: *mut usize) {
    let mut boxed = s.into_bytes().into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    let len = boxed.len();
    std::mem::forget(boxed);
    *out_ptr = ptr;
    *out_len = len;
}

#[no_mangle]
pub unsafe extern "C" fn meridian_rank_bytes_free(ptr: *mut u8, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() && len > 0 {
            drop(Vec::from_raw_parts(ptr, len, len));
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn meridian_rank_detect_prompt_injection(
    text_ptr: *const u8,
    text_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if text_len == 0 {
            return 0;
        }
        if text_ptr.is_null() {
            return -1;
        }
        let bytes = std::slice::from_raw_parts(text_ptr, text_len);
        let text = String::from_utf8_lossy(bytes);
        if detect_prompt_injection(&text) {
            1
        } else {
            0
        }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_rank_extract_spans_and_kwic(
    text_ptr: *const u8,
    text_len: usize,
    query_ptr: *const u8,
    query_len: usize,
    max_words: usize,
    head_words: usize,
    tail_start: usize,
    min_span_words: usize,
    out_full_ptr: *mut *mut u8,
    out_full_len: *mut usize,
    out_head_ptr: *mut *mut u8,
    out_head_len: *mut usize,
    out_tail_ptr: *mut *mut u8,
    out_tail_len: *mut usize,
    out_kwic_ptr: *mut *mut u8,
    out_kwic_len: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_full_ptr.is_null()
            || out_full_len.is_null()
            || out_head_ptr.is_null()
            || out_head_len.is_null()
            || out_tail_ptr.is_null()
            || out_tail_len.is_null()
            || out_kwic_ptr.is_null()
            || out_kwic_len.is_null()
        {
            return -1;
        }
        let text = if text_len == 0 {
            String::new()
        } else {
            if text_ptr.is_null() {
                return -1;
            }
            String::from_utf8_lossy(std::slice::from_raw_parts(text_ptr, text_len)).into_owned()
        };
        let query = if query_len == 0 {
            String::new()
        } else {
            if query_ptr.is_null() {
                return -1;
            }
            String::from_utf8_lossy(std::slice::from_raw_parts(query_ptr, query_len)).into_owned()
        };

        let (full, head, tail) = extract_equal_length_spans(
            &text,
            max_words,
            head_words,
            tail_start,
            min_span_words,
        );
        let kwic = extract_query_centered_clip(&text, &query, max_words);

        string_to_heap(full, out_full_ptr, out_full_len);
        string_to_heap(head, out_head_ptr, out_head_len);
        string_to_heap(tail, out_tail_ptr, out_tail_len);
        string_to_heap(kwic, out_kwic_ptr, out_kwic_len);
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_rank_compose_trust_lenses(
    num_domains: usize,
    edge_src_ptr: *const i32,
    edge_dst_ptr: *const i32,
    num_edges: usize,
    num_lenses: usize,
    seeds_flat_ptr: *const i32,
    seed_offsets_ptr: *const usize,
    weights_ptr: *const f64,
    alpha: f64,
    iters: usize,
    out_scores_ptr: *mut f64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if num_domains == 0 {
            return 0;
        }
        if out_scores_ptr.is_null() || seed_offsets_ptr.is_null() || weights_ptr.is_null() {
            return -1;
        }
        let src = if num_edges == 0 {
            Vec::new()
        } else {
            if edge_src_ptr.is_null() {
                return -1;
            }
            std::slice::from_raw_parts(edge_src_ptr, num_edges).to_vec()
        };
        let dst = if num_edges == 0 {
            Vec::new()
        } else {
            if edge_dst_ptr.is_null() {
                return -1;
            }
            std::slice::from_raw_parts(edge_dst_ptr, num_edges).to_vec()
        };

        let offsets = std::slice::from_raw_parts(seed_offsets_ptr, num_lenses + 1);
        let total_seeds = offsets[num_lenses];
        let seeds_flat = if total_seeds == 0 {
            &[]
        } else {
            if seeds_flat_ptr.is_null() {
                return -1;
            }
            std::slice::from_raw_parts(seeds_flat_ptr, total_seeds)
        };
        let weights = std::slice::from_raw_parts(weights_ptr, num_lenses);

        let mut engine = ComposableTrustEngine::new(num_domains, src, dst);
        for l_i in 0..num_lenses {
            let st = offsets[l_i];
            let en = offsets[l_i + 1];
            engine.add_lens(TrustLensSpec {
                name: format!("lens_{l_i}"),
                seed_domains: seeds_flat[st..en].to_vec(),
                weight: weights[l_i],
                alpha,
                iters,
            });
        }
        let composed = engine.compose();
        let out_s = std::slice::from_raw_parts_mut(out_scores_ptr, num_domains);
        out_s.copy_from_slice(&composed);
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_rank_fuse_two_channel(
    doc_ids_ptr: *const u32,
    domain_ids_ptr: *const u32,
    sem_sims_ptr: *const f32,
    auths_ptr: *const f32,
    mdls_ptr: *const f32,
    rare_boosts_ptr: *const f32,
    num_cands: usize,
    track_b_slots: usize,
    max_per_dom_final: usize,
    max_per_dom_b: usize,
    mdl_floor: f32,
    top_k: usize,
    out_doc_ids_ptr: *mut u32,
    out_count: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_count.is_null() {
            return -1;
        }
        *out_count = 0;
        if num_cands == 0 || top_k == 0 {
            return 0;
        }
        if doc_ids_ptr.is_null()
            || domain_ids_ptr.is_null()
            || sem_sims_ptr.is_null()
            || auths_ptr.is_null()
            || mdls_ptr.is_null()
            || rare_boosts_ptr.is_null()
            || out_doc_ids_ptr.is_null()
        {
            return -1;
        }
        let dids = std::slice::from_raw_parts(doc_ids_ptr, num_cands);
        let doms = std::slice::from_raw_parts(domain_ids_ptr, num_cands);
        let sims = std::slice::from_raw_parts(sem_sims_ptr, num_cands);
        let auths = std::slice::from_raw_parts(auths_ptr, num_cands);
        let mdls = std::slice::from_raw_parts(mdls_ptr, num_cands);
        let rares = std::slice::from_raw_parts(rare_boosts_ptr, num_cands);

        let mut list = Vec::with_capacity(num_cands);
        for i in 0..num_cands {
            list.push(Tier1Candidate {
                doc_id: dids[i],
                domain_id: doms[i],
                semantic_sim: sims[i],
                trust_authority: auths[i],
                mdl_surprisal: mdls[i],
                rare_boost: rares[i],
            });
        }
        let cfg = TrackFusionConfig {
            track_b_slots,
            max_per_domain_final: max_per_dom_final,
            max_per_domain_track_b: max_per_dom_b,
            mdl_floor,
        };
        let ranked = fuse_two_channel(&list, &cfg, top_k);
        let write_n = ranked.len().min(top_k);
        let out_s = std::slice::from_raw_parts_mut(out_doc_ids_ptr, write_n);
        out_s.copy_from_slice(&ranked[..write_n]);
        *out_count = write_n;
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn meridian_rank_score_engine3(
    doc_ids_ptr: *const u32,
    tier1_ranks_ptr: *const u32,
    auths_ptr: *const f32,
    mdls_ptr: *const f32,
    word_counts_ptr: *const u32,
    has_inj_ptr: *const u8,
    ce_scores_ptr: *const f32,
    fs_full_ptr: *const f32,
    fs_head_ptr: *const f32,
    fs_tail_ptr: *const f32,
    radar_scores_ptr: *const f32,
    num_cands: usize,
    epistemic_cut: f64,
    injection_penalty: f64,
    min_prose_median_words: f64,
    top_k: usize,
    out_doc_ids_ptr: *mut u32,
    out_count: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_count.is_null() {
            return -1;
        }
        *out_count = 0;
        if num_cands == 0 || top_k == 0 {
            return 0;
        }
        if doc_ids_ptr.is_null()
            || tier1_ranks_ptr.is_null()
            || auths_ptr.is_null()
            || mdls_ptr.is_null()
            || word_counts_ptr.is_null()
            || has_inj_ptr.is_null()
            || ce_scores_ptr.is_null()
            || fs_full_ptr.is_null()
            || fs_head_ptr.is_null()
            || fs_tail_ptr.is_null()
            || radar_scores_ptr.is_null()
            || out_doc_ids_ptr.is_null()
        {
            return -1;
        }
        let dids = std::slice::from_raw_parts(doc_ids_ptr, num_cands);
        let ranks = std::slice::from_raw_parts(tier1_ranks_ptr, num_cands);
        let auths = std::slice::from_raw_parts(auths_ptr, num_cands);
        let mdls = std::slice::from_raw_parts(mdls_ptr, num_cands);
        let wcs = std::slice::from_raw_parts(word_counts_ptr, num_cands);
        let injs = std::slice::from_raw_parts(has_inj_ptr, num_cands);
        let ces = std::slice::from_raw_parts(ce_scores_ptr, num_cands);
        let fsf = std::slice::from_raw_parts(fs_full_ptr, num_cands);
        let fsh = std::slice::from_raw_parts(fs_head_ptr, num_cands);
        let fst = std::slice::from_raw_parts(fs_tail_ptr, num_cands);
        let rads = std::slice::from_raw_parts(radar_scores_ptr, num_cands);

        let mut list = Vec::with_capacity(num_cands);
        for i in 0..num_cands {
            list.push(Engine3ScoreInput {
                doc_id: dids[i],
                tier1_rank: ranks[i],
                authority: auths[i],
                tier1_mdl: mdls[i],
                word_count: wcs[i],
                has_injection: injs[i] != 0,
                ce_score: ces[i],
                fs_full: fsf[i],
                fs_head: fsh[i],
                fs_tail: fst[i],
                radar_score: rads[i],
            });
        }
        let cfg = EpistemicFusionConfig {
            epistemic_cut,
            injection_penalty,
            min_prose_median_words,
        };
        let ranked = score_and_rank_engine3(&list, &cfg, top_k);
        let write_n = ranked.len().min(top_k);
        let out_s = std::slice::from_raw_parts_mut(out_doc_ids_ptr, write_n);
        out_s.copy_from_slice(&ranked[..write_n]);
        *out_count = write_n;
        0
    }))
    .unwrap_or(-1)
}
