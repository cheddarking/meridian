# Meridian Launch, Open-Source Release & Traction Plan

## Honest Readiness Assessment (`v0.1.0-alpha`)

Meridian's core Rust search engine, peer-to-peer protocol, and local AI safety stack are already working end-to-end:
- **Compression & Scale:** Five zero-dependency Rust crates (`meridian-compress`, `meridian-net`, `meridian-crawl`, `meridian-rank`, `meridian-eval`) compress **10,000,000 real web & Wikipedia pages into 80.523 bytes/page** across 16 semantic slices (`data/seed_10m`) with sub-10 ms warm search latency.
- **P2P Networking & Privacy:** Multi-process and Docker Compose `meridian-node` swarms execute 2-hop encrypted MNET v1 onion routing with Rendezvous (HRW) failover and `meridian://peer/...` shareable invite links.
- **Web Publishing & Epistemic Quality:** Signed `/.well-known/webindex` (`MWI1`) capsules, composable Local PPR Trust Lenses, prompt-injection defense, multi-family AI-slop filtering, and cited local AI answers (`SmolLM2-1.7B-Instruct` or extractive mode).

**Honest Alpha Boundaries (explicitly disclosed on launch):**
1. **Home-router NAT traversal is not shipped yet:** Cross-computer peering currently requires reachable hosts (LAN, Tailscale/WireGuard overlay, port forwarding, or cloud VPS). STUN/TURN/QUIC hole-punching is a top `help wanted` milestone.
2. **Global always-on bootstrap seed directory:** New nodes work out of the box locally or inside a Docker Compose swarm, and can join any peer URL via `--bootstrap` or `meridian://peer/...`, while a federation of community-operated public seed peers scales post-launch.
3. **Consumer one-click installers (macOS `.pkg` / Windows `.msi`):** `v0.1.0-alpha` targets developers, self-hosters, and AI coding agents via Cargo + `uv` or Docker Compose.

---

## Phase 1: Pre-Launch Polish & AI-Agent Auto-Install (Before Publishing)

Goal: Make sure *any* visitor or AI coding agent (`Claude Code`, `Codex`, `Cursor`, `OpenCode`, `Antigravity`) on Linux, macOS, or Windows can clone Meridian, get a working search index in under 2 minutes, and wire Meridian as a local MCP search tool in one prompt.

1. **AI-Agent Self-Install & MCP Auto-Configuration**
   - `AGENT_INSTALL.md` — Deterministic, non-interactive playbook for coding agents (`cargo` + `uv` checks, `./scripts/install_meridian.sh`, `meridian init --demo --json`, `meridian doctor --json`, smoke query, and MCP setup).
   - `skills/meridian/SKILL.md` — Portable Agent Skill enabling any skills-compatible agent to install, configure, search, manage Trust Lenses, join peers, and publish `/.well-known/webindex` capsules.
   - `llms.txt` — Machine-readable index of architecture docs, RFCs, CLI commands, and MCP interfaces.
   - `meridian setup-agent` (`meridian_app/agent_setup.py` + `cli.py`) — Prints exact JSON/TOML configs or applies them safely (`--apply`, merging non-destructively) for `claude-code`, `codex`, `cursor`, `claude-desktop`, and `generic` MCP clients.
   - Copy-paste prompt block at the top of `README.md` so non-experts can hand the GitHub URL to their AI agent and let it install and test everything automatically.
   - Short routing banner at the top of `AGENTS.md` separating user setup (`AGENT_INSTALL.md`) from contributor/researcher engineering rules.

2. **Instant Working Starter Corpus (`meridian init --demo`)**
   - Solve the "empty `data/` folder" problem for fresh clones: `uv run meridian init --demo` builds a ready-to-search starter SQLite + multi-shard MRD2 atlas (`data/demo`) in seconds.
   - Works **both** with cached/downloaded neural embeddings (`Snowflake/snowflake-arctic-embed-m-v1.5`) **and** completely offline (`--offline` or automatic fallback to `hash-demo-v1` deterministic 256-d hashing) so fresh clones and CI runners succeed without waiting on GB-scale downloads.
   - Friendly actionable guidance when starting Meridian before an index is initialized.

3. **Cross-Platform Native Rust Loaders (Linux, macOS, Windows)**
   - Add `meridian_app/native.py` and update all 8 Rust FFI/binary lookup sites (`oracle1`, `oracle2`, `oracle3`, `meridian_app`, `scripts`, tests) to resolve `.so` (Linux), `.dylib` (macOS), and `.dll`/`.exe` (Windows) transparently.

4. **MIT License, Governance & Automated CI**
   - Add root `LICENSE` (MIT) and MIT license fields to `pyproject.toml` and all 5 `crates/*/Cargo.toml` manifests.
   - Add `CONTRIBUTING.md` (contributor workflow, Oracle invariants, Verified Ledger rules, priority help-wanted issues) and `SECURITY.md` (loopback defaults, exposure warnings for `/api/peers` and `/api/crawl`, Docker demo key warning, SSRF/prompt-injection boundaries).
   - Remove workstation-specific paths (`/home/...`) from tracked files (`AGENTS.md`).
   - Add `.github/workflows/ci.yml` testing Linux (`ubuntu-latest`) and macOS (`macos-latest`): `cargo test --workspace`, `meridian-eval --json`, `ruff`, `pytest`, `meridian init --demo --offline`, `meridian search`, and `meridian setup-agent`.
   - Build a free static GitHub Pages documentation site under `site/` (`index.html`, `styles.css`, `app.js`, `.nojekyll`) deployed automatically via `.github/workflows/pages.yml` to `https://cheddarking.github.io/meridian/`.
   - Polish `README.md` with plain-English elevator pitch, AI-agent 1-prompt install box, 2-minute Quickstart, verified 10M benchmarks, and honest Alpha Status section.

---

## Phase 2: Publish on GitHub (`v0.1.0-alpha`)

1. **Git Author Privacy Check (Before `git push`):**
   - Decide whether existing local commits stay as `Elvis Bicharri <bicharri@gmail.com>` or are rewritten to a GitHub noreply email (`<id>+cheddarking@users.noreply.github.com`) via `git filter-repo` before the initial public push (once pushed, commit metadata is public and cached).
2. **Create Public Repository, GitHub Pages Docs, & Initial Tag:**
   - Create `https://github.com/cheddarking/meridian` under `cheddarking` using `gh repo create` (MIT license, topics: `rust`, `p2p`, `search-engine`, `decentralized`, `mcp`, `local-ai`, `vector-search`, `privacy`).
   - Enable GitHub Pages in repo settings (**Source: GitHub Actions**) so `.github/workflows/pages.yml` publishes `site/` to `https://cheddarking.github.io/meridian/`.
   - Push `main` and watch `.github/workflows/ci.yml` turn green on both `ubuntu-latest` and `macos-latest`.
   - Publish release tag `v0.1.0-alpha` with plain-English release notes and benchmark highlights.
3. **Host Downloadable Starter Seed Packs:**
   - Upload a compact starter corpus archive (or host `seed_1m` / `demo` index pack on Hugging Face Datasets + checksums) so users wanting rich real-web search can download pre-built slices in minutes instead of embedding millions of pages from scratch.
4. **Seed High-Leverage "Good First Issue" / "Help Wanted" Tickets:**
   - Issue #1: NAT traversal (STUN/QUIC/ICE hole-punching or optional relay nodes for home routers).
   - Issue #2: Public bootstrap seed directory & automated peer health pruning.
   - Issue #3: One-click plugins for `/.well-known/webindex` (Hugo, Jekyll, Astro, Next.js, WordPress).
   - Issue #4: Homebrew tap (`brew install meridian`) & prebuilt release binaries for macOS/Linux/Windows.
5. **Optional Day-One Live Demo + Official Bootstrap Seeds ($15–$30/mo):**
   - Spin up 1–3 small VPS nodes running `meridian-node` + a read-only web demo behind a rate-limited reverse proxy (with `/api/peers` write actions and `/api/crawl` disabled or auth-gated on the public demo, per `SECURITY.md`).
   - A live clickable demo URL + live `meridian://peer/...` bootstrap endpoint dramatically increases Hacker News engagement and gives new downloaders an immediate real network to join.

---

## Phase 3: Staggered High-Signal Launch Playbook (2 Weeks)

Launch in waves so you can fix onboarding issues from Wave 1 before posting to Wave 2.

### Humanizer Writing Gate (`https://github.com/blader/humanizer`)

Every public post, maker comment, and newsletter pitch in [`docs/LAUNCH_DRAFTS.md`](LAUNCH_DRAFTS.md) is edited against the [`blader/humanizer`](https://github.com/blader/humanizer) v5.0.0 rules before posting:
- Use plain verbs (`is`, `has`, `runs`, `compresses`, `writes`) instead of filler (`serves as`, `boasts`, `showcases`, `underscores`).
- Cut `not X, but Y` contrasts, staged openers (`Here's the thing`, `Let's dive in`), forced triads, shallow `-ing` commentary, and em-dash chains joining clauses.
- Remove overused AI words (`delve`, `tapestry`, `landscape`, `robust`, `seamless`, `groundbreaking`, `game-changer`, `pivotal`, `testament`) and sales praise.
- Keep concrete numbers (`80.523 B/page`, `10,000,000 pages`, `16 slices`, `40 Rust tests`, `69 Python tests`) and honest alpha limits (no residential NAT traversal or public seed directory yet).
- Avoid decorative emojis in headings and excessive bold label bullets.

Ready-to-paste drafts live in [`docs/LAUNCH_DRAFTS.md`](LAUNCH_DRAFTS.md).

### Wave 1 — Days 1–2: Technical Validation
- **Hacker News (`Show HN`):**
  - **Best window:** Tuesday, Wednesday, or Thursday, **8:30–10:30 AM US Eastern** (13:30–15:30 UTC).
  - **Title options (keep factual, zero hype):**
    - *"Show HN: Meridian – Open-source P2P semantic web search in Rust (80 bytes/page)"*
    - *"Show HN: Meridian – Decentralized 10M-page search engine + local MCP for coding agents"*
  - **Maker First Comment (post within 2 minutes of submitting):**
    - State *why* you built it (reclaiming open-web discovery without giant index data centers or surveillance intermediaries).
    - Give 3 verifiable numbers from the repo (`80.5 B/page` on 10M pages across 16 semantic slices, `<10 ms` Rust search, 2-hop encrypted `MNET` onion queries, 65 Python + 40 Rust tests + formal TLA+/BFS protocol checks).
    - Point to the **2-minute local demo** and **1-prompt AI-agent MCP setup** (`AGENT_INSTALL.md`).
    - Be candid about alpha limits (no home-router NAT punch yet; local demo or LAN/Tailscale/Docker swarm today; looking for contributors on NAT traversal & public seed federation).
  - **Stay online for 4 hours** answering every technical question politely and opening GitHub issues/fixes in real time.

### Wave 2 — Days 3–5: AI Coding Agent, Self-Hosted, & Systems Communities
Tailor each post to what that specific community cares about:
- **Claude Code / Codex / MCP Communities (`r/ClaudeAI`, `r/vibecoding`, Discord/GitHub Discussions):**
  - Angle: *"Give Claude Code / Codex free, private, local semantic web search in one prompt (zero search API keys)"* — highlight `AGENT_INSTALL.md`, `skills/meridian/SKILL.md`, `meridian setup-agent --apply`, and Trust Lenses.
- **`r/LocalLLaMA`:**
  - Angle: Local cited AI synthesis (`SmolLM2-1.7B-Instruct` or extractive), multi-model AI-slop detection, and prompt-injection immune reranking on consumer hardware.
- **`r/rust`:**
  - Angle: Architecture deep-dive on the 5 zero-dependency Rust crates (`meridian-compress` RaBitQ + binary L1-LUT, `meridian-net` HRW + 2-hop MNET onion + Local PPR, `meridian-crawl` MWI1 capsules + WAL LSM, `meridian-rank`).
- **`r/selfhosted`:**
  - Angle: Owning your own search index via 4-container `docker compose up`, customizable Trust Lenses, and bookmark-boosted indie discovery.
- **Lobste.rs** (if invite access available): Focus on systems architecture, MDL compression math, and formal BFS/TLA+ verification (`docs/rfc/`).

### Wave 3 — Week 2: Indie Publishers & Curated Developer Newsletters
- **IndieWeb / Mastodon / Bluesky / X:**
  - Pitch `meridian publish --domain ...` (`/.well-known/webindex`): independent blogs, documentation sites, and static sites can publish a tiny cryptographic search capsule instead of fighting SEO farms or getting blocked by scrapers. Goal: recruit the first 20–50 indie publisher capsules as showcase examples.
- **Curated Newsletters (high signal, long tail):**
  - Submit PR / tip to **This Week in Rust** (crates & blog post / showcase).
  - Submit to **Console.dev** (curated open-source developer tools) and **TLDR** / **Hacker Newsletter** (if Show HN gains traction).

### Success Metrics to Track After Launch
1. Time-to-first-query on a clean machine (target: `< 3 minutes` via AI agent or `./scripts/install_meridian.sh --with-demo --offline-demo`).
2. Multi-computer active nodes (`meridian node`) connecting outside localhost (Tailscale, Docker, VPS).
3. First external contributors opening PRs on NAT traversal, seed federation, and static-site `/.well-known/webindex` generators.
4. External websites publishing live `/.well-known/webindex` manifests.
