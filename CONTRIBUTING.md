# Contributing to Meridian

Thanks for helping build zero-gatekeeper, MDL-compressed peer-to-peer semantic web search.

## Development Setup

Meridian uses a **Rust workspace** (`crates/`) paired with a **Python 3.12 toolchain** (`uv`):

```bash
# 1. Build & test all 5 zero-dependency Rust crates + unified eval binary
cargo test --workspace
cargo build --release --workspace
./target/release/meridian-eval --json

# 2. Install Python environment & editable `meridian` CLI
uv sync --python 3.12 --extra dev
uv pip install --no-deps --no-build-isolation -e .

# 3. Run Python lint + test suite
uv run ruff check oracle1 oracle2 oracle3 meridian_app scripts
uv run pytest -v
```

> **Note for GPU machines:** If `.venv` already has a CUDA-enabled PyTorch install, run `uv pip install --no-deps --no-build-isolation -e .` instead of `uv sync` so custom CUDA wheels are preserved.

## Core Engineering Rules (Oracle #1–#3 & Verified Ledger)

Before changing compression, routing, crawling, or ranking algorithms, read:
- [AGENTS.md](AGENTS.md) — non-negotiable isolation and serialization invariants.
- [docs/ledger/README.md](docs/ledger/README.md) & [docs/ledger/verified_ledger.jsonl](docs/ledger/verified_ledger.jsonl) — append-only empirical results and known dead ends.
- [docs/rfc/](docs/rfc/) — frozen binary wire protocols (`MRD1`/`MRD2`, `MNET` v1, `MWI1`, `meridian-lens/v1`).

Key invariants enforced in CI and Oracle evaluators:
1. **Strict label isolation:** Indexing code (`MeridianIndex.build`) may only inspect crawl-time observable fields (`doc_id`, `url`, `domain`, `authority`, `text`, `embedding`), never ground-truth test labels.
2. **Real binary round-trip serialization:** Compression sizes are always measured from serialized bytes (`len(blob) / len(docs)`), and queries always execute after deserialization.
3. **Safe web UI updates:** [meridian_app/static/index.html](meridian_app/static/index.html) never uses `innerHTML` with untrusted web content; construct DOM nodes with `document.createElement` and `textContent`.

## Highest-Impact Ways to Contribute

- **Home-Router NAT Traversal:** STUN / ICE / QUIC hole-punching or optional relay helpers for `meridian-node` peers behind residential NATs.
- **Public Bootstrap Seed Federation:** Resilient peer directory exchange, automatic dead-peer pruning, and signature checks for open seed swarms.
- **Publisher Ecosystem Plugins:** Generate `/.well-known/webindex` (`MWI1` / `meridian-webindex/v1`) automatically for Hugo, Astro, Next.js, Jekyll, Sphinx, and WordPress.
- **Cross-Platform Packaging:** Prebuilt release binaries, Homebrew formula, and native desktop installers.

## Submitting Pull Requests

1. Add focused offline tests covering new behavior or bug fixes.
2. Confirm `cargo test --workspace`, `./target/release/meridian-eval --json`, `uv run ruff check oracle1 oracle2 oracle3 meridian_app scripts`, and `uv run pytest -v` all pass locally.
3. Do not commit generated artifacts (`data/`, `target/`, `.venv/`, `repomix-output.*`).
