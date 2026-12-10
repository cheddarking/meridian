# Meridian Evolutionary & Recursive Harness Runbook

This directory wires Meridian’s custom deterministic oracles into external optimization harnesses instead of rebuilding orchestration machinery from scratch.

## 1. Run Stage-0 Oracle #1 Standalone

```bash
uv sync --python 3.12 --extra dev
uv run pytest -v
uv run python -m oracle1.evaluate --docs 4000 --queries 100 --json

# Evaluate against 10,000 real FineWeb-Edu pages + Qwen2.5 LLM slop + 256-d embeddings
uv sync --python 3.12 --extra dev --extra scale
uv run python scripts/build_real_corpus.py --output data/real_10k --docs 10000 --queries 100
uv run python -m oracle1.evaluate --external data/real_10k --json
uv run python -m oracle1.evaluate --external data/real_10k --rerank --json
uv run python -m oracle1.redteam --json
uv run python -m oracle1.redteam --real-prompt-injection data/real_10k --real-throwaway-domains data/real_10k --json

# Scale to 50,000 real FineWeb-Edu pages + multi-family LLM slop (Qwen2.5-0.5B + SmolLM2-360M)
uv run python scripts/build_real_corpus.py --output data/real_50k --docs 50000 --queries 200 --batch-size 256 --slop-models "Qwen/Qwen2.5-0.5B-Instruct,HuggingFaceTB/SmolLM2-360M-Instruct"
uv run python -m oracle1.evaluate --external data/real_50k --rerank --json
uv run python -m oracle1.redteam --real-prompt-injection data/real_50k --json
```

`oracle1/evaluate.py` enforces strict label isolation (`CrawlDocument` only) and full binary round-trip verification (`index.serialize()` -> measure exact `len(blob)` -> `MeridianIndex.deserialize(blob)` -> query).

## 1B. Run Stage-0 Oracle #2 Standalone (P2P & Sybil Simulator)

```bash
uv run python -m oracle2.evaluate --baseline --json
uv run python -m oracle2.evaluate --json
uv run python -m oracle2.redteam --json
```

`oracle2/evaluate.py` enforces strict label isolation (`Observable*` structs only) and 16 hard gates (10 defense gates + 6 anti-cheat resource caps) across 10,000 honest and 1,000 malicious peers.

## 1C. Run Stage-0 Oracle #3 Standalone (Formal Protocol Checker)

```bash
uv run python -m oracle3.evaluate --broken-baselines --json
uv run python -m oracle3.evaluate --json
```

`oracle3/evaluate.py` verifies exhaustive safety, deadlock-freedom, and liveness across all 4 protocol state machines, runs property-based crash/skew chaos fuzzing with minimal counterexample shrinking, checks 256-d SVD Procrustes alignment fidelity, and asserts 1-to-1 invariant parity against `oracle3/specs/*.tla`.

## 1D. Verify Complete 5-Crate Phase-B Rust Factory (`meridian-compress`, `net`, `crawl`, `rank`, `eval`)

```bash
cargo test --workspace && cargo build --release --workspace
./target/release/meridian-compress-bench
./target/release/meridian-net-demo
./target/release/meridian-crawl-demo
./target/release/meridian-rank-demo
./target/release/meridian-eval --json
uv run python -m oracle1.evaluate --candidate oracle1/rust_bridge.py --docs 4000 --queries 100 --json
uv run python -m oracle1.redteam --candidate oracle1/rust_bridge.py --json
uv run python -m oracle1.evaluate --candidate oracle1/rust_bridge.py --external data/real_50k --rerank --json
uv run python -m oracle2.evaluate --candidate oracle2/rust_bridge.py --json
uv run python -m oracle2.redteam --candidate oracle2/rust_bridge.py --json
uv run python -m oracle3.rust_bridge --json
uv run python scripts/search_demo.py "how does photosynthesis work" --corpus data/real_50k --rerank
```

## 2. Evolve Compression & Ranking Algorithms (`OpenEvolve` / `ShinkaEvolve`)

[`oracle1/candidate.py`](../oracle1/candidate.py) uses `# EVOLVE-BLOCK-START` / `# EVOLVE-BLOCK-END` markers so evolutionary code harnesses can mutate:
- `IndexParams` (cell counts, probe budget, rare-token hash density, Track B slot allocation)
- `MeridianIndex.build` (Cell-Residual RaBitQ quantization, corpus-intrinsic MDL surprisal estimation, rare-token selection)
- `MeridianIndex.search` (Dual-Coordinate retrieval, MDL quality gating, Track A/B fusion)

### OpenEvolve

```bash
# Install OpenEvolve in an isolated tool/env, then run from the meridian repo root:
python -m openevolve.cli \
  oracle1/candidate.py \
  oracle1/evaluate.py \
  --config harness/openevolve_config.yaml \
  --iterations 50
```

### ShinkaEvolve

```bash
# Using Sakana AI's ShinkaEvolve with sample-efficient island evolution + novelty rejection:
shinka_launch --config harness/shinkaevolve_config.yaml
```

## 3. Selective Reuse of Google Research `Harness²`

[`google-research/harness2`](https://github.com/google-research/harness2) (`arXiv:2610.14224`) optimizes **8 editable components** around a **frozen LLM** (`system prompt`, `guardrails`, `memory`, `skills`, `tool guidance`, `scripts`, `subagents`, `plugins`) via label-free contrastive **Propose–Probe–Compose** ($R = 4k$ rollouts, $P = 3k$ improvement stages).

- **Do NOT use `Harness²` for Stage-0 numeric kernel search** (`oracle1/`): `ShinkaEvolve` and `OpenEvolve` mutate Python/Rust compression kernels directly against a millisecond numeric oracle.
- **DO use `Harness²` for two Meridian targets:**
  1. **Layer-4 Local AI Epistemic Reranker:** Optimize and harden the 8-component harness wrapped around a frozen 3B–8B on-device model facing unseen open-world queries, noisy origin DOMs, and prompt-injection attacks.
  2. **Phase-B Software Factory & Red-Team Skills:** Recursively improve coding/red-team skills and guardrails across crates, preserving strict $R = 4k / P = 3k$ budget-ledger accounting.

```bash
# Setup Harness² in a sibling directory (requires Python 3.12–3.13 + Node 20+):
git clone https://github.com/google-research/harness2.git ../harness2
cd ../harness2
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e '.[render]'
harness2-demo --output runs/demo --k 2   # offline verification demo
```

## 4. Cogentic-Lite Ledger Promotion Cadence

Between evolutionary epochs or `Harness²` sweeps:
1. Run an Auditor pass over both winning champions and rejected rollouts.
2. Extract reusable insights (`salvaged_insight`), refuted hypotheses (`dead_end`), measured runs (`empirical_win`), and new exploits (`redteam_regression`).
3. Append verified JSONL entries to [`docs/ledger/verified_ledger.jsonl`](../docs/ledger/verified_ledger.jsonl).
