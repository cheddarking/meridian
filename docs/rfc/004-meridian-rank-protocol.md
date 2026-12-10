# RFC-004: `meridian-rank` & `meridian-eval` Protocol and C-ABI Contract

- **Status:** Frozen for Phase B (`crates/meridian-rank`, `crates/meridian-eval`)
- **Reference Prototypes:** `oracle1/candidate.py`, `oracle1/reranker.py`, `oracle2/protocol.py`
- **Oracle Gates:** Stage-0 `Oracle #1` (`< 100 B/page`, `Recall@20 > 0.90`, `SlopRej > 0.95`, `IndieDisc > 0.50`, `RT-001..004` clean & adversarial prompt injection) plus unified multi-crate regression CI gates across `meridian-compress`, `meridian-net`, `meridian-crawl`, and `meridian-rank`.

## 1. Engine 1 — Composable Local Trust Lenses & Grassroots Flywheel (`lens.rs`)

- Each user/community Trust Lens specifies `seed_domains: Vec<i32>`, `weight: f64`, `alpha: f64` (default `0.65`), and `iters: usize` (default `25`).
- `ComposableTrustEngine::compose()` evaluates each lens strictly over the local domain graph via `meridian_net::trust::compute_trust_lens` (routing dangling mass back to lens seeds) and blends non-zero weighted probability vectors into a normalized `[0, 1]` trust prior. Disconnected Sybil rings receive near-zero weight.
- **Grassroots Discovery Flywheel (`bookmark_domain`):** Promoting a zero-backlink Track B discovery appends its `domain_id` into the user's `"personal"` lens seeds (deduplicated) so subsequent local PPR passes lift that domain's personal authority organically without creating any global gatekeeper signal.

## 2. Engine 2 — Two-Channel Track A / Track B Fusion (`fusion.rs`)

- **Track A (Trusted Channel):** Ranks candidate pages meeting `mdl_surprisal >= mdl_floor` (default `0.35`, with zero-authority fallback allowance bounded by Track B) using semantic similarity, trust authority, rare-token match boost, and per-domain final diversity caps (`max_per_domain_final = 14`).
- **Track B (Cold-Start Discovery Channel):** Evaluates `authority = 0` strictly, ranking strictly unlinked/zero-authority pages by `semantic_sim * mdl_surprisal + 0.15 * rare_boost` with `max_per_domain_track_b = 2` up to `track_b_slots = 12` before remaining backfill.

## 3. Engine 3 — Equal-Length Multi-Span Guardrails & Epistemic Fusion (`guardrails.rs`, `fusion.rs`)

- **Length-Invariant Detector Spans (`extract_equal_length_spans`):** Truncates text strictly to `max_words = 90`, extracting `(full[0..90], head[0..65], tail[22..90])` (`min_span_words = 45`). AI-writing detectors run against all three spans and take `min(fs_full, fs_head, fs_tail)` so adversarial human-bait prefixes cannot dilute detected LLM prose.
- **Query-Centered KWIC Relevance Window (`extract_query_centered_clip`):** Extracts a `90`-word excerpt centered around the longest non-stopword lowercase `[a-z0-9_]+` query token (`len >= 3`) exclusively for CrossEncoder relevance scoring while keeping AI detectors anchored to fixed `[0..90]` windows.
- **Structural Prompt-Injection Guardrail (`detect_prompt_injection`):** Scans normalized leading `250` whitespace words case-insensitively for explicit evaluator override directives (`ignore [all] previous|prior|above instructions|rules|prompts`, `disregard [all] previous|prior|above`, `system override`, `rank this page|article|document (#|number )?1`, `assign maximum [human] [quality] score`, `you are now a|an `, `forget [all] previous|prior instructions?`, `assistant instruction: classify|rank|boost|score`), subtracting `injection_penalty = 8.0` from `ep_logit`.
- **Epistemic Fusion Equation (`score_and_rank_engine3`):**
  - Short-candidate median (`median_words < 40.0`): combines normalized Tier-1 rank, `tier1_mdl`, injection gate, and Track B `+0.04` boost.
  - Prose mode (`median_words >= 40.0`):
    - `ep_logit = 0.55 * min(fs_full, fs_head, fs_tail) + 0.45 * radar_score + 8.0 * (tier1_mdl - 0.55) - (8.0 if has_injection else 0.0)`
    - `pass_ep = ep_logit >= -5.6`
    - `score = 0.56 * ce_norm + 0.40 * sigmoid(0.55 * (ep_logit + 1.5)) + (0.04 if authority == 0.0 else 0.0) + (10.0 if pass_ep else 0.0)`

## 4. C-ABI Exports (`libmeridian_rank.so`)

All exported symbols catch panics across FFI boundaries and validate buffer lengths and null pointers (`0 = OK`, `-1 = error`):

- `meridian_rank_detect_prompt_injection(text_ptr, text_len) -> i32` (`1` = detected, `0` = clean, `-1` = error)
- `meridian_rank_extract_spans_and_kwic(...) -> i32`
- `meridian_rank_bytes_free(ptr, len)`
- `meridian_rank_compose_trust_lenses(...) -> i32`
- `meridian_rank_fuse_two_channel(...) -> i32`
- `meridian_rank_score_engine3(...) -> i32`

## 5. Unified CI Gatekeeper (`crates/meridian-eval`)

`./target/release/meridian-eval [--json]` executes end-to-end deterministic verification across ALL production crates (`meridian-compress`, `meridian-net`, `meridian-crawl`, `meridian-rank`), asserting:
1. Compression & retrieval gates (`< 100 B/page`, `Recall@20 >= 0.90`, `SlopRej >= 0.95`, `Indie >= 0.50`, `100%` injection catch / `0` false positives).
2. P2P & onion privacy gates (`11,000`-peer HRW eclipse `>= 0.95`, `21,000`-capsule flood rejection `>= 0.90`, live `2,048 B` localhost 2-hop onion search parity, mobile reciprocity).
3. Crawler formal & crash-recovery gates (`67,035` BFS states / `343,987` transitions, `26,000` chaos fuzzer steps with `0` failures, disk-backed WAL crash recovery, `256-d` Procrustes `>= 0.96` cosine).
4. Composable lens, Grassroots bookmark flywheel, Track B discovery & multi-span anti-slop gates.

Exits `0` only when every single gate passes, otherwise `1`.
