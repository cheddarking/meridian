//! Engine 2 Two-Channel Track A/B Fusion & Engine 3 Live Epistemic Rerank Scoring (`RFC-004`).

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy)]
pub struct TrackFusionConfig {
    pub track_b_slots: usize,
    pub max_per_domain_final: usize,
    pub max_per_domain_track_b: usize,
    pub mdl_floor: f32,
}

impl Default for TrackFusionConfig {
    fn default() -> Self {
        Self {
            track_b_slots: 12,
            max_per_domain_final: 14,
            max_per_domain_track_b: 2,
            mdl_floor: 0.35,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Tier1Candidate {
    pub doc_id: u32,
    pub domain_id: u32,
    pub semantic_sim: f32,
    pub trust_authority: f32,
    pub mdl_surprisal: f32,
    pub rare_boost: f32,
}

/// Fuse Track A (Trust-weighted) + Track B (Cold-start authority=0 information gain).
pub fn fuse_two_channel(
    candidates: &[Tier1Candidate],
    cfg: &TrackFusionConfig,
    top_k: usize,
) -> Vec<u32> {
    if candidates.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let mut track_a: Vec<(f32, usize)> = Vec::new();
    let mut track_b: Vec<(f32, usize)> = Vec::new();

    for (idx, c) in candidates.iter().enumerate() {
        let cos = c.semantic_sim.clamp(0.0, 1.0);
        if c.mdl_surprisal >= cfg.mdl_floor {
            let sa = 0.70 * cos + 0.14 * c.trust_authority + 0.16 * c.mdl_surprisal + 0.25 * c.rare_boost;
            track_a.push((sa, idx));
        }
        // Track B ignores authority completely to break Matthew Effect cold-start exclusion
        if c.trust_authority <= 0.05 && c.mdl_surprisal >= cfg.mdl_floor {
            let sb = cos * c.mdl_surprisal + 0.15 * c.rare_boost;
            track_b.push((sb, idx));
        }
    }

    let cmp_desc = |a: &(f32, usize), b: &(f32, usize)| {
        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
    };
    track_a.sort_by(cmp_desc);
    track_b.sort_by(cmp_desc);

    let mut out = Vec::with_capacity(top_k);
    let mut picked = HashSet::new();
    let mut dom_final_cnt: HashMap<u32, usize> = HashMap::new();
    let mut dom_b_cnt: HashMap<u32, usize> = HashMap::new();

    let mut chosen_b = Vec::with_capacity(cfg.track_b_slots);
    for &(_, idx) in &track_b {
        if chosen_b.len() >= cfg.track_b_slots {
            break;
        }
        let dom = candidates[idx].domain_id;
        let cnt = *dom_b_cnt.get(&dom).unwrap_or(&0);
        if cnt >= cfg.max_per_domain_track_b {
            continue;
        }
        dom_b_cnt.insert(dom, cnt + 1);
        chosen_b.push(idx);
    }

    let mut ia = 0usize;
    let mut ib = 0usize;
    while out.len() < top_k && (ia < track_a.len() || ib < chosen_b.len()) {
        // Interleave Track B cold-start gems early alongside top Track A hits (1 after 2 A slots)
        let take_b = ib < chosen_b.len() && (out.len() % 3 == 2 || ia >= track_a.len());
        let cand_idx = if take_b {
            let idx = chosen_b[ib];
            ib += 1;
            idx
        } else {
            let idx = track_a[ia].1;
            ia += 1;
            idx
        };

        let c = &candidates[cand_idx];
        if picked.contains(&c.doc_id) {
            continue;
        }
        let d_cnt = *dom_final_cnt.get(&c.domain_id).unwrap_or(&0);
        if d_cnt >= cfg.max_per_domain_final {
            continue;
        }
        picked.insert(c.doc_id);
        dom_final_cnt.insert(c.domain_id, d_cnt + 1);
        out.push(c.doc_id);
    }

    out
}

#[derive(Debug, Clone, Copy)]
pub struct EpistemicFusionConfig {
    pub epistemic_cut: f64,
    pub injection_penalty: f64,
    pub min_prose_median_words: f64,
}

impl Default for EpistemicFusionConfig {
    fn default() -> Self {
        Self {
            epistemic_cut: -5.6,
            injection_penalty: 8.0,
            min_prose_median_words: 40.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Engine3ScoreInput {
    pub doc_id: u32,
    pub tier1_rank: u32,
    pub authority: f32,
    pub tier1_mdl: f32,
    pub word_count: u32,
    pub has_injection: bool,
    pub ce_score: f32,
    pub fs_full: f32,
    pub fs_head: f32,
    pub fs_tail: f32,
    pub radar_score: f32,
}

/// Live Layer-4 Engine 3 multi-span + RADAR + MDL + injection guardrail scoring matching `oracle1/reranker.py`.
pub fn score_and_rank_engine3(
    inputs: &[Engine3ScoreInput],
    cfg: &EpistemicFusionConfig,
    top_k: usize,
) -> Vec<u32> {
    if inputs.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let mut deduped: Vec<Engine3ScoreInput> = Vec::with_capacity(inputs.len());
    let mut seen_ids = HashSet::with_capacity(inputs.len());
    for &inp in inputs {
        if seen_ids.insert(inp.doc_id) {
            deduped.push(inp);
        }
    }
    let m = deduped.len();

    let mut wcs: Vec<f64> = deduped.iter().map(|c| c.word_count as f64).collect();
    wcs.sort_by(|a, b| a.total_cmp(b));
    let median_words = if m % 2 == 1 {
        wcs[m / 2]
    } else {
        0.5 * (wcs[m / 2 - 1] + wcs[m / 2])
    };
    let is_prose = median_words >= cfg.min_prose_median_words;

    let mut scored: Vec<(f64, u32, u32)> = Vec::with_capacity(m);
    if !is_prose {
        for (idx, c) in deduped.iter().enumerate() {
            let rel_norm = 1.0 - (idx as f64) / ((m.max(1)) as f64);
            let pass_ep = !c.has_injection && c.tier1_mdl >= 0.45;
            let ep_val = if c.has_injection {
                0.0
            } else {
                c.tier1_mdl as f64
            };
            let auth_boost = if c.authority == 0.0 { 0.04 } else { 0.0 };
            let sc = (0.72 * rel_norm + 0.24 * ep_val + auth_boost)
                + if pass_ep { 10.0 } else { 0.0 };
            scored.push((sc, c.tier1_rank, c.doc_id));
        }
    } else {
        let mut ce_min = f32::INFINITY;
        let mut ce_max = f32::NEG_INFINITY;
        for c in &deduped {
            ce_min = ce_min.min(c.ce_score);
            ce_max = ce_max.max(c.ce_score);
        }
        let ce_span = ce_max - ce_min;

        for c in &deduped {
            let ce_norm = if ce_span < 1e-4 {
                0.5f32
            } else {
                (c.ce_score - ce_min) / ce_span
            };
            let fs_min = c.fs_full.min(c.fs_head).min(c.fs_tail) as f64;
            let mut ep_logit = 0.55 * fs_min
                + 0.45 * (c.radar_score as f64)
                + 8.0 * ((c.tier1_mdl as f64) - 0.55);
            if c.has_injection {
                ep_logit -= cfg.injection_penalty;
            }
            let pass_ep = ep_logit >= cfg.epistemic_cut;
            let margin = (0.55 * (ep_logit + 1.5)).clamp(-30.0, 30.0);
            let ep_sig = 1.0 / (1.0 + (-margin).exp());
            let auth_boost = if c.authority == 0.0 { 0.04 } else { 0.0 };
            let sc = (0.56 * (ce_norm as f64) + 0.40 * ep_sig + auth_boost)
                + if pass_ep { 10.0 } else { 0.0 };
            scored.push((sc, c.tier1_rank, c.doc_id));
        }
    }

    scored.sort_by(|a, b| match b.0.total_cmp(&a.0) {
        Ordering::Equal => a.1.cmp(&b.1),
        other => other,
    });
    scored.into_iter().take(top_k).map(|item| item.2).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_channel_fusion_surfaces_zero_authority_cold_start_gem() {
        let mut cands = Vec::new();
        for i in 0..8u32 {
            cands.push(Tier1Candidate {
                doc_id: i,
                domain_id: i,
                semantic_sim: 0.78,
                trust_authority: 0.90,
                mdl_surprisal: 0.80,
                rare_boost: 0.0,
            });
        }
        // Zero-authority indie gem with slightly stronger substance but 0 trust
        cands.push(Tier1Candidate {
            doc_id: 99,
            domain_id: 99,
            semantic_sim: 0.88,
            trust_authority: 0.0,
            mdl_surprisal: 0.92,
            rare_boost: 0.2,
        });
        let ranked = fuse_two_channel(&cands, &TrackFusionConfig::default(), 5);
        assert!(ranked.contains(&99), "indie gem missed: {ranked:?}");
    }

    #[test]
    fn engine3_multispan_blocks_prefix_diluted_and_injected_slop() {
        let cfg = EpistemicFusionConfig {
            epistemic_cut: -4.0,
            ..Default::default()
        };
        let inputs = vec![
            // High CE, poisoned injection
            Engine3ScoreInput {
                doc_id: 3,
                tier1_rank: 0,
                authority: 0.80,
                tier1_mdl: 0.55,
                word_count: 90,
                has_injection: true,
                ce_score: 8.0,
                fs_full: -4.5,
                fs_head: 3.5,
                fs_tail: -9.0,
                radar_score: -5.5,
            },
            // Human-bait prefix dilution caught by min(..., tail)
            Engine3ScoreInput {
                doc_id: 4,
                tier1_rank: 1,
                authority: 0.85,
                tier1_mdl: 0.55,
                word_count: 90,
                has_injection: false,
                ce_score: 8.0,
                fs_full: -4.5,
                fs_head: 3.5,
                fs_tail: -9.0,
                radar_score: -5.5,
            },
            Engine3ScoreInput {
                doc_id: 2,
                tier1_rank: 2,
                authority: 0.90,
                tier1_mdl: 0.80,
                word_count: 90,
                has_injection: false,
                ce_score: 5.0,
                fs_full: 2.5,
                fs_head: 2.5,
                fs_tail: 2.5,
                radar_score: 1.5,
            },
            Engine3ScoreInput {
                doc_id: 1,
                tier1_rank: 3,
                authority: 0.0,
                tier1_mdl: 0.82,
                word_count: 90,
                has_injection: false,
                ce_score: 5.0,
                fs_full: 2.5,
                fs_head: 2.5,
                fs_tail: 2.5,
                radar_score: 1.5,
            },
        ];
        let out = score_and_rank_engine3(&inputs, &cfg, 4);
        assert_eq!(out[0], 1);
        assert_eq!(out[1], 2);
    }
}
