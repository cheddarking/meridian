<div align="center">

# Meridian

**Web search small enough to live on your own computer.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/cheddarking/meridian/actions/workflows/ci.yml/badge.svg)](https://github.com/cheddarking/meridian/actions/workflows/ci.yml)
[![Read the Docs](https://img.shields.io/badge/Publication_%26_Docs-cheddarking.github.io-c2492d.svg)](https://cheddarking.github.io/meridian/)

<br />

<img src="site/assets/hero-meridian.jpg" alt="Illustrated meridian globe connecting coastal lighthouses, neighborhood bookshops, and reading desks" width="820" />

</div>

Searching the internet usually depends on a few large companies running warehouses full of servers, paid search APIs, and tracking cookies. **Meridian** shrinks web pages down to roughly **80 bytes apiece**, so an ordinary laptop or a group of connected computers can store, share, and rank results directly with no gatekeeper in between.

In testing across **10,000,000 real web and Wikipedia pages** split into 16 topic slices, the compressed index fits in **805 MB total (80.523 B/page)**, runs warm searches in under **10 milliseconds** in pure Rust, filters AI SEO slop locally, and plugs straight into coding assistants like **Claude Code**, **Codex**, and **Cursor** over MCP.

> **Read the full illustrated publication & guide:** **[cheddarking.github.io/meridian](https://cheddarking.github.io/meridian/)**

---

## Install in One Prompt with Your AI Agent

If you already use **Claude Code**, **Codex CLI**, **Cursor**, **OpenCode**, or **Antigravity**, paste this sentence to your assistant. It installs the Rust engines, builds a starter search index, checks health, and wires Meridian into your MCP configuration automatically:

```text
Clone https://github.com/cheddarking/meridian, follow AGENT_INSTALL.md to build the Rust engines and a starter search index, verify it with `meridian doctor --json`, and connect Meridian as my local MCP search tool.
```

Already inside a cloned folder? Connect an assistant with one command (`--apply` merges cleanly without erasing your existing tools):

```bash
uv run meridian setup-agent --client claude-code --apply
uv run meridian setup-agent --client codex --apply
uv run meridian setup-agent --client cursor --apply
uv run meridian setup-agent --client claude-desktop --apply
```

Agent playbooks: [`AGENT_INSTALL.md`](AGENT_INSTALL.md) · [`skills/meridian/SKILL.md`](skills/meridian/SKILL.md) · [`llms.txt`](llms.txt)

---

## Try It Yourself in Two Minutes

Requires [Rust (`cargo`)](https://rustup.rs), Python 3.12, and [`uv`](https://docs.astral.sh/uv/) (works on Linux, macOS, and Windows):

```bash
git clone https://github.com/cheddarking/meridian.git
cd meridian
./scripts/install_meridian.sh --with-demo   # pass --offline-demo for offline sandboxes
uv run meridian doctor --json
uv run meridian start --port 8787           # Open http://127.0.0.1:8787
```

Or run a quick search from the terminal:

```bash
uv run meridian search "how do black holes form" --no-verify-links --summarize
```

---

## How Meridian Works

### 1. Shrinking a ten-million-page library to fit on a laptop

<img src="site/assets/compression-diagram.jpg" alt="Stacks of books and papers passing through a prism lens into small colorful geometric tiles" width="760" />

Old search engines save copies of almost every webpage they find. Meridian leaves full articles at their origin websites and stores compact binary records (**~80.5 bytes/page**) containing quantized topic coordinates and rare-word filters written in zero-dependency Rust (`crates/meridian-compress`).

| Tier | What It Holds | Compressed Size | Where It Lives |
| :--- | :--- | :--- | :--- |
| **Tier 0A** | Active domain link graph | ~1–2 GB | Every node (RAM) |
| **Tier 0B** | Topic slice centroids | ~4–7 GB | Every node (SSD) |
| **Tier 1** | Sharded MRD2 binary semantic slices | **80.523 B/page** (805 MB for 10M) | Split across P2P peers or local SSD |
| **Tier 2** | Full HTML pages | 0 bytes in index | Origin websites (checked on click) |

### 2. Searching together without being tracked

<img src="site/assets/onion-swarm.jpg" alt="Sunlit ring of small library buildings and home desks passing folded terracotta and blue envelopes along dotted arcs" width="760" />

Computers in a Meridian swarm host subsets of topic slices (`meridian-node`). When you search, your laptop wraps the question in **two encrypted 2,048-byte onion layers** and bounces it through an intermediate relay friend plus a decoy circuit (`crates/meridian-net`). The relay knows who asked without reading the query, and the slice host answers without learning who asked.

```bash
# On Computer A: share topic slices 0-7 and get a meridian://peer/... invite link
uv run meridian node --shards 0,1,2,3,4,5,6,7 --bind 0.0.0.0:9101 --advertise COMPUTER_A_IP:9101 --allow-public-relays

# On Computer B: bootstrap peers from Computer A automatically
uv run meridian start --bootstrap http://COMPUTER_A_IP:8787

# Or run a 3-node peer swarm + UI locally with Docker Compose (when ./data has a built index)
docker compose up -d
```

*(See [`SECURITY.md`](SECURITY.md) before exposing any ports to the open internet or replacing the local `docker-compose.yml` test keys.)*

### 3. Rankings you choose, plus direct site publishing

<img src="site/assets/trust-lenses.jpg" alt="Three tinted magnifying glasses focusing on crisp botanical and medical notebooks over faint gray static scraps" width="760" />

- **AI Spam Shield:** Local detectors inspect 90-word multi-span windows from unfamiliar domains (`crates/meridian-rank`) to push down mass-generated SEO clones while letting independent sites shine.
- **Shareable Trust Lenses:** Switch between built-in lenses (medical research, reference encyclopedias, indie engineering logs) or export and trade JSON lenses powered by Personalized PageRank in Rust.
- **Private Local AI Answers:** Summarizes verified results locally with inline citations (`[1]`, `[2]`), stripping prompt-injection text first and falling back cleanly to extractive quotes when no GPU is available.
- **Direct Website Publishing (`/.well-known/webindex`):** Site owners can generate a signed `MWI1` capsule directly from HTML or Markdown instead of waiting for scrapers:

```bash
# Package a folder of site pages into /.well-known/webindex
uv run meridian publish --domain mysite.org --input ./site_docs --output ./site_docs/.well-known/webindex

# Fetch, verify, and index any site's capsule directly
uv run meridian crawl --webindex https://mysite.org/.well-known/webindex
```

---

## Alpha Status & Ways to Help (`v0.1.0-alpha`)

Meridian works today locally, inside Docker Compose, on a home LAN, over WireGuard/Tailscale, and between servers with reachable IPs. Two big pieces are open for outside contributors before residential home connections everywhere can talk directly to strangers:

- [**#1 — Home-router NAT traversal**](https://github.com/cheddarking/meridian/issues/1) (`help wanted`): STUN/QUIC hole-punching or relays for `meridian-node`.
- [**#2 — Federated public bootstrap directory**](https://github.com/cheddarking/meridian/issues/2) (`help wanted`): Open peer discovery and stale-node cleanup.
- [**#3 — Static-site & CMS `/.well-known/webindex` plugins**](https://github.com/cheddarking/meridian/issues/3) (`good first issue`): Exporters for Hugo, Astro, Next.js, Jekyll, and WordPress.
- [**#4 — Prebuilt binaries & Homebrew formula**](https://github.com/cheddarking/meridian/issues/4) (`good first issue`): Pre-compiled `brew install` releases across macOS, Linux, and Windows.

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) for local developer setup and core invariants.

---

<details>
<summary><strong>Research &amp; Power-User Reference: Building 1M–10M Real-Web Indexes, Stage-0 Oracles, &amp; Repo Layout</strong></summary>

### 1. Build 1M–10M Real-Web Sharded Indexes (GPU recommended)

```bash
uv sync --python 3.12 --extra dev --extra scale

# 1,000,000 clean Wikipedia + mid-2025 https:// FineWeb-Edu pages into SQLite + 80.2 MB MRD2 index
uv run python scripts/build_seed_corpus.py --output data/seed_1m --docs 1000000 --wiki-ratio 0.5 --chunk-size 20000 --batch-size 384

# Scale cleanly to 10,000,000 pages across 16 slices (bootstrapped from data/seed_1m)
uv run python scripts/build_sharded_seed.py --output data/seed_10m --seed-from data/seed_1m --docs 10000000 --num-shards 16 --shard-probe 3

# Launch a 6-node local P2P swarm across data/seed_10m
uv run meridian swarm --nodes 6 --replicas 3 --web-port 8787

# Search, pull fresh pages, or synthesize cited local answers
uv run meridian search "ovarian cancer research" --corpus data/seed_10m --prefer-recent --lens medical-evidence --top-k 5 --rerank --summarize
uv run meridian crawl --corpus data/seed_10m --topic "ovarian cancer research" --max-docs 12
```

### 2. Rust Workspace &amp; Stage-0 Falsification Oracles (#1–#3)

```bash
# 5 zero-dependency Rust crates + 0.47s unified CI gatekeeper
cargo test --workspace && cargo build --release --workspace
./target/release/meridian-eval --json

# Stage-0 Oracles & adversarial Red-Team suites
uv run python -m oracle1.evaluate --docs 4000 --queries 100 --json
uv run python -m oracle1.evaluate --candidate oracle1/rust_bridge.py --external data/real_50k --rerank --json
uv run python -m oracle2.evaluate --candidate oracle2/rust_bridge.py --json
uv run python -m oracle2.redteam --candidate oracle2/rust_bridge.py --json
uv run python -m oracle3.rust_bridge --json
uv run ruff check oracle1 oracle2 oracle3 meridian_app scripts
uv run pytest -v
```

Stage-0 Oracle #1 thresholds: `< 100 B/page` index footprint, `> 90% Recall@20`, `> 95%` AI-slop rejection, `> 50%` zero-backlink small-site discovery.

### 3. Repository Structure

```text
meridian/
├── .github/workflows/
│   ├── ci.yml                                # Automated Ubuntu + macOS CI (Rust, Eval, Ruff, Pytest, CLI smoke)
│   └── pages.yml                             # Automated deployment of site/ to GitHub Pages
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
│   ├── ledger/                               # Append-only empirical runs, salvaged insights & dead ends
│   ├── research/                             # Architecture paper & Stage-0 falsification roadmap
│   └── rfc/                                  # Frozen wire protocols (MRD1/MRD2, MNET, MWI1, meridian-lens/v1)
├── harness/                                  # Evolutionary harness configs (OpenEvolve / ShinkaEvolve)
├── meridian_app/                             # CLI, P2P swarm router, browser UI, MCP server & demo builder
├── oracle1/                                  # Compression & AI-slop reranking evaluator + red-team
├── oracle2/                                  # P2P routing, Sybil defense & onion privacy evaluator + red-team
├── oracle3/                                  # Formal BFS state checker, TLA+ parity & chaos fuzzer
├── scripts/                                  # Install script, 1M/10M corpus builders, fresh crawler & swarm runner
└── site/                                     # Illustrated GitHub Pages publication (`cheddarking.github.io/meridian`)
    ├── .nojekyll
    ├── app.js
    ├── assets/                               # Editorial magazine illustrations
    ├── index.html
    └── styles.css
```

</details>
