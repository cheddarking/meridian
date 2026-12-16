# Meridian

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/cheddarking/meridian/actions/workflows/ci.yml/badge.svg)](https://github.com/cheddarking/meridian/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/Docs-GitHub%20Pages-0f62fe.svg)](https://cheddarking.github.io/meridian/)

**Private, open-source peer-to-peer semantic web search in Rust + Python (~80 bytes per page).**

Meridian compresses millions of web pages into tiny ~80-byte semantic records so your computer or a peer swarm can search the open web directly—without central gatekeepers, paid search APIs, or surveillance—while filtering AI SEO slop and wiring straight into coding agents like **Claude Code**, **Codex**, and **Cursor** over MCP.

> **Install in 1 prompt with your AI agent (Claude Code, Codex, Cursor):**
>
> ```text
> Clone https://github.com/cheddarking/meridian, follow AGENT_INSTALL.md to build the Rust engines and a starter search index, verify it with `meridian doctor --json`, and connect Meridian as my local MCP search tool.
> ```
>
> Docs website: **[cheddarking.github.io/meridian](https://cheddarking.github.io/meridian/)** · Agent playbooks: [`AGENT_INSTALL.md`](AGENT_INSTALL.md) · [`skills/meridian/SKILL.md`](skills/meridian/SKILL.md) · [`llms.txt`](llms.txt)

## 2-Minute Quickstart (Fresh Clone)

Requires [Rust (`cargo`)](https://rustup.rs) and [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/cheddarking/meridian.git
cd meridian
./scripts/install_meridian.sh --with-demo   # pass --offline-demo for offline sandboxes
uv run meridian start --port 8787           # Open http://127.0.0.1:8787
```

Connect directly to your AI coding agent via MCP (`--apply` merges cleanly into existing configs):

```bash
uv run meridian setup-agent --client claude-code --apply
uv run meridian setup-agent --client codex --apply
uv run meridian setup-agent --client cursor --apply
```

## Alpha Status & What's Next (`v0.1.0-alpha`)

- **Working today:** All 5 zero-dependency Rust crates (`80.523 B/page` verified across `10,000,000` real web + Wikipedia pages), 2-hop encrypted P2P onion search (`meridian-node`), `/.well-known/webindex` verified site publishing, composable Trust Lenses, private Local AI cited answers, Docker Compose 3-node swarms, and stdio MCP tools.
- **Next milestones (`help wanted`):** Home-router NAT traversal (STUN/QUIC hole-punching — peers today connect locally, via Docker, LAN, Tailscale/WireGuard, or public IP/port forwarding) and a federated directory of public bootstrap seed peers. See [`docs/LAUNCH_PLAN.md`](docs/LAUNCH_PLAN.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Multi-Tier Compression Budget

| Layer | Contents | Compressed Size | Residency |
| :--- | :--- | :--- | :--- |
| **Tier 0A: Global Domain Link Graph** | ~100M active non-parked domains + ~2B inter-domain edges (`WebGraph` / BVGraph @ ~2–3 bits/edge) | **~1–2 GB** | Every node (fits in RAM) |
| **Tier 0B: Universal Semantic Atlas** | ~2M Semantic Cell centroids + ~64-byte topic sketches of ~50–100M substantive websites | **~4–7 GB** | Every node (local NVMe/SSD) |
| **Tier 1: Full-Resolution Sharded Index** | 1B–10B MDL-pruned pages (~82 B/page index-only; ~200 B/page with dictionary-compressed title + gist) | **~82–200 GB** (1B pages) to **~820 GB–2 TB** (10B pages; ~2–5 TB passage-level) | Sharded across P2P swarm (10–50 GB/peer) or mirrored on a single 4 TB NVMe |
| **Tier 2: Live Origin Content** | Full HTML / page bodies | **0 bytes in index** | Origin websites (parallel live fetch for top ~10–15 candidates at query time) |

## Quickstart: Stage-0 Oracle #1

```bash
uv sync --python 3.12 --extra dev
uv run pytest -v
uv run python -m oracle1.evaluate --docs 4000 --queries 100 --json

# Optional: build and evaluate on 10,000 real web pages + real AI slop (GPU recommended)
uv sync --python 3.12 --extra dev --extra scale
uv run python scripts/build_real_corpus.py --output data/real_10k --docs 10000 --queries 100
uv run python -m oracle1.evaluate --external data/real_10k --json
uv run python -m oracle1.evaluate --external data/real_10k --rerank --json
uv run python -m oracle1.redteam --real-prompt-injection data/real_10k --real-throwaway-domains data/real_10k --json

# Scale benchmark: 50,000 real web pages + multi-family LLM slop (Qwen2.5-0.5B + SmolLM2-360M)
uv run python scripts/build_real_corpus.py --output data/real_50k --docs 50000 --queries 200 --batch-size 256 --slop-models "Qwen/Qwen2.5-0.5B-Instruct,HuggingFaceTB/SmolLM2-360M-Instruct"
uv run python -m oracle1.evaluate --external data/real_50k --rerank --json
uv run python -m oracle1.redteam --real-prompt-injection data/real_50k --json
```

## Quickstart: Stage-0 Oracle #2 (P2P & Sybil Game-Theory Simulator)

```bash
# Verify naive P2P baseline is falsified vs. defended Meridian protocol (10k honest + 1k malicious peers)
uv run python -m oracle2.evaluate --baseline --json
uv run python -m oracle2.evaluate --json
uv run python -m oracle2.redteam --json
```

## Quickstart: Stage-0 Oracle #3 (Formal Protocol Checker & TLA+ Specs)

```bash
# Verify 4 flawed protocol baselines are caught vs. exhaustive BFS & chaos verification
uv run python -m oracle3.evaluate --broken-baselines --json
uv run python -m oracle3.evaluate --json
```

## Quickstart: Complete 5-Crate Phase-B Rust Factory & Search CLI

```bash
# Build and test all 5 Phase-B Rust crates + unified 0.47s CI gatekeeper + Oracles #1–#3
cargo test --workspace && cargo build --release --workspace
./target/release/meridian-compress-bench
./target/release/meridian-net-demo
./target/release/meridian-crawl-demo
./target/release/meridian-rank-demo
./target/release/meridian-eval --json
uv run python -m oracle1.evaluate --candidate oracle1/rust_bridge.py --external data/real_50k --rerank --json
uv run python -m oracle2.evaluate --candidate oracle2/rust_bridge.py --json
uv run python -m oracle2.redteam --candidate oracle2/rust_bridge.py --json
uv run python -m oracle3.rust_bridge --json

# Try searching 50,000 real web pages locally (caches .meridian_rust_cache.mrd1 after first run)
uv run python scripts/search_demo.py "how does photosynthesis work" --corpus data/real_50k --rerank
```

## Quickstart: 1,000,000-Page Clean Epoch-0 Seed Index & Browser App

```bash
# Build 1,000,000 clean Wikipedia + mid-2025 https:// FineWeb-Edu pages into SQLite + 80.2 MB MRD1 v2 index
uv run python scripts/build_seed_corpus.py --output data/seed_1m --docs 1000000 --wiki-ratio 0.5 --chunk-size 20000 --batch-size 384

# Refresh only the 500,000 web pages to mid-2025 CC-MAIN-2025-26 while keeping existing Wikipedia articles
uv run python scripts/build_seed_corpus.py --output data/seed_1m --docs 1000000 --wiki-ratio 0.5 --chunk-size 20000 --batch-size 384 --refresh-web-only

# Split an existing SQLite corpus into K independent MRD2 slices + Tier-0B Semantic Atlas (~2 min on 1M)
uv run python scripts/build_sharded_seed.py --output data/seed_1m --shard-only --num-shards 4 --shard-probe 2

# Scale cleanly to 10,000,000 pages (bootstrapped from data/seed_1m, auto-cleaning temp shard downloads)
uv run python scripts/build_sharded_seed.py --output data/seed_10m --seed-from data/seed_1m --docs 10000000 --num-shards 16 --shard-probe 3

# Search 1,000,000–10,000,000 pages from the CLI (verifies live URLs by default; pass --no-verify-links to skip HTTP check)
uv run python scripts/search_demo.py "how do black holes form" --top-k 5 --rerank

# Launch the private local browser search UI (auto-prefers data/seed_10m when built, then data/seed_1m)
uv run python -m meridian_app.server --port 8787
# Open http://127.0.0.1:8787 in your browser

# Or attach Meridian to any MCP-compatible local coding/research assistant over stdio
uv run python -m meridian_app.mcp_server

# Or run a 6-node peer-to-peer swarm across data/seed_10m (3x slice replication + 2-hop encrypted routing)
uv run python scripts/run_local_swarm.py --corpus data/seed_10m --nodes 6 --replicas 3 --web-port 8787

# Or pull fresh live pages on a topic into hot_deltas.sqlite (with Rust PoW & robots/noindex checks)
uv run python scripts/crawl_fresh.py --corpus data/seed_10m --topic "ovarian cancer research" --max-docs 12

# Or activate a shareable Trust Lens and generate a cited Local AI Answer on your own machine
uv run python scripts/search_demo.py "ovarian cancer research" --corpus data/seed_10m --prefer-recent --lens medical-evidence --top-k 5 --rerank --summarize
```

## One-Command Install & Unified `meridian` CLI

```bash
# Compile Rust release libraries, install the `meridian` entrypoint, build starter demo index, and verify setup
./scripts/install_meridian.sh --with-demo
uv run meridian doctor

# Launch browser UI, local 6-node encrypted swarm, search, or MCP from one command
uv run meridian start --port 8787
uv run meridian swarm --nodes 6 --replicas 3 --web-port 8787
uv run meridian search "ovarian cancer research" --lens medical-evidence --prefer-recent --rerank --summarize
uv run meridian setup-agent --client claude-code --apply
```

## Connecting Multiple Computers

```bash
# Machine A (hosts topic slices 0–7 and prints a copy-pasteable meridian://peer/... invite link)
uv run meridian node --shards 0,1,2,3,4,5,6,7 --bind 0.0.0.0:9101 --advertise MACHINE_A_IP:9101 --allow-public-relays

# Machine B (bootstraps all reachable peers from Machine A or joins a single invite link)
uv run meridian start --bootstrap http://MACHINE_A_IP:8787
uv run meridian join --target http://127.0.0.1:8787 --invite "meridian://peer/..."
```

## Publishing `/.well-known/webindex` & Docker Compose Swarm

```bash
# Sign a folder of .md/.html pages into a Rust MWI1 /.well-known/webindex bundle
uv run meridian publish --domain mysite.org --input ./site_docs --output ./site_docs/.well-known/webindex

# Directly verify & ingest any site's /.well-known/webindex capsule into your local index
uv run meridian crawl --webindex https://mysite.org/.well-known/webindex

# Or run a 3-node multi-container P2P swarm + web UI with Docker Compose
docker compose up --build
```

## Repository Structure

```text
meridian/
├── .github/workflows/
│   ├── ci.yml                                # Automated Ubuntu + macOS CI (Rust, Eval, Ruff, Pytest, CLI smoke)
│   └── pages.yml                             # Automated deployment of site/ to GitHub Pages
├── .gitignore
├── AGENT_INSTALL.md                          # Non-interactive playbook for AI coding agents (Claude Code, Codex, Cursor)
├── AGENTS.md                                 # Cross-agent contributor contract (Antigravity, Pi, OpenCode, Codex)
├── CLAUDE.md                                 # @AGENTS.md shim for Claude Code
├── CONTRIBUTING.md                           # Contributor workflow, Oracle #1–#3 rules & priority milestones
├── Cargo.toml                                # Phase-B Rust workspace root (MIT)
├── Dockerfile                                # Multi-stage Rust + slim Python container image
├── LICENSE                                   # MIT License
├── README.md
├── SECURITY.md                               # Loopback defaults, admin endpoint safety & SSRF boundaries
├── docker-compose.yml                        # 3-node meridian-node + meridian-web P2P container stack
├── llms.txt                                  # Machine-readable project map for LLM agents
├── pyproject.toml
├── skills/meridian/SKILL.md                  # Portable Agent Skill for Meridian installation, MCP & P2P tools
├── crates/
│   ├── meridian-compress/                    # Zero-dep Rust MRD1 v1/v2 encoder, L1-LUT RaBitQ search & C-ABI
│   ├── meridian-net/                         # Zero-dep Rust HRW DHT, Hot-Delta MND1, 2-hop MNET onion, PPR & reciprocity
│   ├── meridian-crawl/                       # Zero-dep Rust MWI1 capsules, robots.txt, leases, zkTLS, LSM WAL & Vec2Vec
│   ├── meridian-rank/                        # Zero-dep Rust Composable Trust Lenses, Track A/B, guardrails & Engine 3 fusion
│   └── meridian-eval/                        # Unified Rust CI gatekeeper & chaos regression runner across all crates
├── docs/
│   ├── LAUNCH_DRAFTS.md                      # Humanized HN, Reddit, IndieWeb & newsletter launch copy
│   ├── LAUNCH_PLAN.md                        # Open-source release, AI-agent onboarding & launch playbook
│   ├── ledger/
│   │   ├── README.md                         # Verified Ledger rules & schema (Cogentic pattern)
│   │   └── verified_ledger.jsonl             # Append-only axioms, empirical baselines, dead ends
│   ├── research/
│   │   ├── 01-architecture-meridian.md       # MDL-Web, semantic DHT, crawling, epistemic ranking, defenses
│   │   └── 02-agent-harness-and-roadmap.md   # Cogentic/ShinkaEvolve/Harness² stack & Stage-0 roadmap
│   └── rfc/
│       ├── 001-meridian-compress-wire-format.md # Frozen MRD1 wire format & C-ABI contract
│       ├── 002-meridian-net-protocol.md      # Frozen HRW, MND1/MNET wire framing, PPR & reciprocity contract
│       ├── 003-meridian-crawl-protocol.md    # Frozen MWI1 capsules, crawl leases, WAL LSM & Vec2Vec contract
│       └── 004-meridian-rank-protocol.md     # Frozen Trust Lenses, Engine 3 guardrails & meridian-eval contract
├── harness/
│   ├── README.md                             # Runbooks for Oracle #1, OpenEvolve, ShinkaEvolve, Harness²
│   ├── openevolve_config.yaml                # OpenEvolve MAP-Elites config targeting oracle1/
│   └── shinkaevolve_config.yaml              # ShinkaEvolve config targeting oracle1/
├── meridian_app/
│   ├── __init__.py
│   ├── agent_setup.py                        # Deterministic MCP config generator & safe merger for AI agents
│   ├── cli.py                                # Unified `meridian` CLI (doctor, init, setup-agent, start, swarm, node, publish)
│   ├── demo_corpus.py                        # Instant offline/neural starter demo atlas builder (`meridian init --demo`)
│   ├── engine.py                             # Thread-safe warm search engine + Grassroots bookmark store
│   ├── freshness.py                          # Publication-year extraction & Prefer Recent ranking helper
│   ├── link_health.py                        # SSRF-safe parallel HTTP live link verifier + disk cache
│   ├── live_crawl.py                         # Polite web/research crawler + Rust MWI1 PoW + hot_deltas.sqlite
│   ├── mcp_server.py                         # Zero-dependency JSON-RPC 2.0 stdio MCP tool server
│   ├── native.py                             # Cross-platform .so / .dylib / .dll / .exe Rust resolver
│   ├── peers.py                              # Shareable `meridian://peer/...` invites & bootstrap peer discovery
│   ├── server.py                             # Local ThreadingHTTPServer serving UI & /api/* JSON endpoints
│   ├── sharded_index.py                      # Tier-0B Semantic Atlas router + lazy multi-shard MRD2 builder/loader
│   ├── swarm_index.py                        # HRW slice-replication router, dynamic peer join & 2-hop onion transport
│   ├── synthesizer.py                        # Private on-device Local AI cited answer synthesizer & injection guard
│   ├── trust_lenses.py                       # Shareable meridian-lens/v1 Trust Lenses backed by Rust PPR
│   ├── webindex_publisher.py                 # Native `/.well-known/webindex` MWI1 emitter & Rust origin verifier
│   ├── static/
│   │   └── index.html                        # Private browser UI (Trust Lenses, AI Answer, Network & Publishers, Shield)
│   └── tests/
│       ├── test_app.py                       # Offline tests for engine, link health, XSS-safe UI, HTTP & MCP
│       ├── test_freshness_and_crawl.py       # Offline tests for publication freshness, Rust crawl FFI & delta RPC
│       ├── test_lenses_and_synthesis.py      # Offline tests for Rust Trust Lenses & cited AI synthesis
│       ├── test_packaging_and_webindex.py    # Offline & multi-node tests for CLI, peer joining & webindex MWI1
│       ├── test_release_readiness.py         # Offline tests for cross-platform paths, demo atlas, setup-agent & docs
│       ├── test_sharded.py                   # Offline tests for multi-slice atlas, lazy LRU cache & bootstrap
│       └── test_swarm.py                     # Multi-process meridian-node P2P swarm & failover integration test
├── oracle1/
│   ├── __init__.py
│   ├── corpus.py                             # Deterministic 4-archetype corpus + external JSONL/NPY loader
│   ├── candidate.py                          # Evolvable Cell-Residual RaBitQ + Rare Filter + MDL Track A/B
│   ├── rust_bridge.py                        # ctypes FFI bridge wiring crates/meridian-compress into Oracle #1
│   ├── rust_rank_bridge.py                   # ctypes FFI bridge wiring crates/meridian-rank into Engine 3 / Oracle #1
│   ├── lm_prior.py                           # Optional build-time frozen small-LM surprisal prior
│   ├── reranker.py                           # Layer-4 Engine 3 live on-device epistemic reranker
│   ├── evaluate.py                           # Anti-reward-hacking round-trip evaluator (+ optional --rerank)
│   ├── redteam.py                            # Adversarial slop & injection suite (RT-001..004)
│   └── tests/
│       ├── test_lm_prior.py                  # Offline tests for LM prior environment gating
│       ├── test_oracle1.py                   # Isolation, serialization round-trip & evaluator tests
│       ├── test_real_corpus_builder.py       # Offline tests for real-web dataset builder helpers
│       ├── test_redteam.py                   # Frozen Red-Team regression tests (RT-001..004)
│       ├── test_reranker.py                  # Offline tests for Engine 3 isolation & injection defense
│       ├── test_rust_bridge.py               # MRD1 FFI round-trip, determinism & gate tests
│       ├── test_rust_rank.py                 # Rust meridian-rank guardrail, lens & flywheel parity tests
│       └── test_seed_builder.py              # Clean 1M seed title extraction, tiering & SQLite/MRD2 tests
├── oracle2/
│   ├── __init__.py
│   ├── network.py                            # Deterministic 10k+1k P2P world & strictly isolated observables
│   ├── protocol.py                           # Evolvable Subnet-First HRW, Local PPR, PoW quotas, 2-hop privacy
│   ├── rust_bridge.py                        # ctypes FFI bridge wiring crates/meridian-net into Oracle #2
│   ├── baselines.py                          # Unhardened NaiveP2PBaseline intentionally falsified by Oracle #2
│   ├── evaluate.py                           # Strict-isolation evaluator & 6 anti-cheat resource budget gates
│   ├── redteam.py                            # Adversarial P2P stress suite (RT2-001..004)
│   └── tests/
│       ├── test_oracle2.py                   # Label isolation, baseline falsification & anti-cheat tests
│       ├── test_redteam2.py                  # Frozen Oracle #2 Red-Team regressions (RT2-001..004)
│       └── test_rust_bridge2.py              # Rust meridian-net parity, determinism & Red-Team gate tests
├── oracle3/
│   ├── __init__.py
│   ├── checker.py                            # Exhaustive BFS safety, deadlock & no-trap liveness checker
│   ├── machines.py                           # Defended k=3 lease, 2/3-zkTLS, LSM & 256-d Vec2Vec machines
│   ├── rust_bridge.py                        # ctypes FFI bridge wiring crates/meridian-crawl into Oracle #3
│   ├── broken_baselines.py                   # 4 intentionally flawed protocol variants caught by BFS
│   ├── fault_injection.py                    # Chaos fuzzer, scaled 20-key/10-peer fuzzers & trace shrinker
│   ├── evaluate.py                           # Unified Oracle #3 runner & TLA+ spec parity checker
│   ├── specs/                                # Matching TLA+ specs (CrawlLease, Attestation, LsmCompaction, Vec2VecBridge)
│   └── tests/
│       ├── test_oracle3.py                   # BFS verification, broken counterexamples & Procrustes tests
│       └── test_rust_bridge3.py              # Rust meridian-crawl BFS parity, Procrustes & gate tests
├── scripts/
│   ├── build_real_corpus.py                  # Stream FineWeb-Edu + multi-family LLM slop + 256-d embeddings
│   ├── build_seed_corpus.py                  # Resumable 1M clean Wikipedia + FineWeb-Edu SQLite + MRD2 builder
│   ├── build_sharded_seed.py                 # Disk-safe 10M multi-slice Wikipedia + 2025 HTTPS Atlas builder
│   ├── crawl_fresh.py                        # Live polite web & scholarly crawler pushing MWI1 hot deltas
│   ├── install_meridian.sh                   # One-command Rust + Python installer & `meridian` CLI verification
│   ├── run_local_swarm.py                    # Launch N meridian-node P2P daemons + 2-hop encrypted browser UI
│   └── search_demo.py                        # Local CLI search powered by Rust engines (+ --lens, --summarize)
└── site/                                     # Static GitHub Pages documentation website (`cheddarking.github.io/meridian`)
    ├── .nojekyll
    ├── app.js
    ├── index.html
    └── styles.css
```

- [Architecture & Protocol Research](docs/research/01-architecture-meridian.md)
- [Agent Harness & Falsification Roadmap](docs/research/02-agent-harness-and-roadmap.md)
- [Persistent Verified Ledger](docs/ledger/README.md)
- [Evolutionary & Harness² Runbook](harness/README.md)

## Stage-0 Falsification Milestones

Before building distributed networking or client UIs, Meridian starts with a 4-week **Stage-0 Falsification Sprint** scaling from our deterministic microcosm benchmark (`oracle1/`) to a fixed 10M-page corpus (5M real web/indie pages + 5M injected synthetic AI-slop/SEO clones) evaluated against deterministic oracles:

- **Index Footprint:** `< 100 bytes/page` (index-only target ~82 B/page)
- **Retrieval Quality:** `> 90% Recall@20`
- **AI-Slop Rejection:** `> 95%` suppression of synthetic SEO paraphrases and boilerplate clones
- **Small-Site Cold-Start Discovery:** Verified surfacing of zero-backlink, high-information-gain primary sources via Track B (MDL Conditional Surprisal) + on-device local AI reranking
