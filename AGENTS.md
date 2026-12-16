# Meridian — Agent Operating Contract

> **Installing or configuring Meridian for a user?** Follow [`AGENT_INSTALL.md`](AGENT_INSTALL.md) (or [`skills/meridian/SKILL.md`](skills/meridian/SKILL.md)) instead — those provide the non-interactive setup, demo index build, and MCP configuration steps. The sections below govern **contributors modifying Meridian's core research or Rust/Python codebase**.

Meridian is a zero-gatekeeper, Minimum-Description-Length (MDL) compressed peer-to-peer semantic web search research and engineering project. Follow this contract in every development session (Antigravity, Pi, Claude Code, Codex, OpenCode, or evolutionary/Harness² runs).

## 1. Mandatory Reading Order

1. **Check the Verified Ledger first:** Read `docs/ledger/verified_ledger.jsonl` (schema in `docs/ledger/README.md`) before proposing algorithms, mutating `oracle1/`, or running experiments so you never repeat refuted dead ends (`dead_end`) or regress frozen exploits (`redteam_regression`).
2. **Core specs & harness architecture:**
   - `docs/research/01-architecture-meridian.md` — MDL-Web compression, dual-coordinate Semantic Cell + rare-token DHT, `/.well-known/webindex` capsules & zkTLS crawling, Three-Engine Epistemic Stack, adversarial defenses.
   - `docs/research/02-agent-harness-and-roadmap.md` — ShinkaEvolve/OpenEvolve + Cogentic-pattern Verified Ledger + selective `Harness²` stack and Stage-0 roadmap.
   - `harness/README.md` — Runbooks for Oracle #1, OpenEvolve, ShinkaEvolve, and `Harness²`.

## 2. Non-Negotiable Invariants

1. **Strict Label Isolation:** `MeridianIndex.build()` in `oracle1/candidate.py` may consume **only** `CrawlDocument` fields (`doc_id`, `url`, `domain`, `authority`, `text`, `embedding`). Never access `GroundTruthDocument.archetype`, `is_slop`, `topic_id`, `rare_tokens`, or `Query.relevance`.
2. **Mandatory Round-Trip Serialization:** `oracle1/evaluate.py` must measure `bytes_per_page` strictly from `len(index.serialize()) / len(docs)`, discard the in-memory index, and run all queries exclusively against `MeridianIndex.deserialize(blob)`. Never bypass or mock `serialize()`/`deserialize()`.
3. **Never Soften Oracles or Gates:** Do not relax Stage-0 falsification thresholds (`bytes_per_page < 100.0`, `recall_at_20 > 0.90`, `slop_rejection_rate > 0.95`, `small_site_discovery_rate > 0.50`) or weaken `oracle1/corpus.py` adversaries (`ai_slop_clone`, `vector_stuffing_spam`, 0-authority `indie_gem`) to manufacture passing scores.
4. **Preserve Evolution Markers:** Keep `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END` delimiters intact in `oracle1/candidate.py` so `OpenEvolve` and `ShinkaEvolve` can mutate target blocks cleanly.

## 3. Canonical Commands

Run all Python commands via `uv` (Python 3.12 toolchain):

```bash
uv sync --python 3.12 --extra dev
uv run pytest -v
uv run ruff check oracle1
uv run python -m oracle1.evaluate --docs 4000 --queries 100 --json
```

All tests (`pytest`) and lint checks (`ruff`) must pass after any code edit, and every numeric claim must come from an actual run of `oracle1.evaluate`.

## 4. Verified Ledger Promotion Protocol

`docs/ledger/verified_ledger.jsonl` is **append-only** (never rewrite or delete prior entries; supersede by ID if needed). After an evolutionary run, ablation, or Red-Team probe:
- Append an `empirical_win` entry with exact CLI command and full JSON metrics.
- Append a `salvaged_insight` entry for reusable findings extracted from sub-threshold or failed runs.
- Append a `dead_end` entry for refuted hypotheses so later sessions skip them.
- Append a `redteam_regression` entry (and freeze a regression test) whenever an exploit breaks a candidate.

## 5. Environment & Repo Hygiene

- Use `npx --yes repomix@latest` on WSL/Linux (making sure it resolves to Linux Node/npm rather than a Windows npm shim) when packing the repo.
- Keep `repomix-output.*`, `.venv/`, caches, and large data/model files ignored via `.gitignore`.
- Leave unrelated local files in the workspace (such as `meridian.code-workspace` or user scratch notes) untracked and untouched unless explicitly asked.

## 6. Response Style

In chat, when talking to me, always explain things like I am a non-expert without being overly verbose
