# Meridian Persistent Verified Ledger

Borrowed from the **Verified Ledger** pattern in Google Research’s *Cogentic* (`arXiv:2609.40324`), `verified_ledger.jsonl` is an append-only record of confirmed theoretical bounds, measured empirical baselines, insights salvaged from rejected evolutionary runs, refuted dead ends, and frozen Red-Team regressions.

## Rules

1. **Append-Only:** Never rewrite or delete historical entries; supersede them by appending a newer verified entry referencing the prior `id`.
2. **Evidence-Backed Only:** Every `empirical_win`, `salvaged_insight`, `dead_end`, or `redteam_regression` must attach reproducible metrics, command/oracle context, or a regression test path—never speculative claims.
3. **Strict Anti-Cheating Separation:** Oracle evaluators (`oracle1/evaluate.py`) must verify actual serialized byte sizes and round-trip reconstruction; speculative back-of-the-envelope calculations belong in `docs/research/`, not here as `empirical_win` records.

## JSONL Schema

Each line in [`verified_ledger.jsonl`](verified_ledger.jsonl) is a JSON object with:

- `id` (`string`): Unique monotonic identifier (e.g., `AX-001`, `EMP-001`, `SAL-001`, `DEAD-001`, `RT-001`)
- `timestamp` (`string`, ISO-8601 UTC): When the entry was recorded
- `kind` (`string`): One of:
  - `axiom` — Architectural or information-theoretic invariant / hard falsification target
  - `empirical_win` — Measured result produced by running a deterministic Oracle (`oracle1`, `oracle2`, `oracle3`)
  - `salvaged_insight` — Reusable discovery extracted from a failing or sub-threshold run
  - `dead_end` — Refuted hypothesis or architecture recorded so future epochs do not repeat it
  - `redteam_regression` — Exploited vulnerability frozen permanently into the Oracle test suite
- `title` (`string`): Concise summary of the claim or result
- `statement` (`string`): Exact claim, bound, or lesson learned
- `evidence` (`object`): Reproducible parameters, metrics, oracle version, or file references
- `status` (`string`): `active` | `superseded` | `frozen_regression`
