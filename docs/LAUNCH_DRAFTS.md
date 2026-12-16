# Humanized High-Signal Launch Drafts

Every draft below follows the rules from [`blader/humanizer`](https://github.com/blader/humanizer) v5.0.0: plain developer prose, specific measured numbers, honest alpha limits, zero AI filler words, zero decorative emojis, zero not-X-but-Y contrasts, and zero em-dash chains.

Docs URL: `https://cheddarking.github.io/meridian/`
Repository: `https://github.com/cheddarking/meridian`

---

## 1. Hacker News (`Show HN`)

**Best posting window:** Tuesday, Wednesday, or Thursday between 8:30 AM and 10:30 AM US Eastern (13:30 to 15:30 UTC).

**Title:**
`Show HN: Meridian - Open-source P2P semantic web search in Rust (80 bytes/page)`

**First comment (post within 2 minutes of submitting):**

Hi HN, I built Meridian over the last couple of weeks to test a simple question: how small can a web search index get if we stop storing copies of HTML pages and only keep compressed semantic coordinates in a peer swarm?

Links:
- Code (MIT): https://github.com/cheddarking/meridian
- Docs: https://cheddarking.github.io/meridian/
- AI-agent install guide: https://github.com/cheddarking/meridian/blob/main/AGENT_INSTALL.md

What actually works today:

1. Compression at ~80.5 bytes/page: Across 10,000,000 Wikipedia and Common Crawl web pages split into 16 semantic slices, the binary index totals 805 MB (80.523 B/page). Retrieval uses binary RaBitQ projections with lookup-table POPCNT scoring, rare-token filters, and Minimum Description Length (MDL) priors written across five Rust crates with zero external Cargo dependencies. Warm Rust queries across those 10M pages run under 10 ms locally.

2. Encrypted 2-hop P2P shard search: `meridian-node` daemons host subsets of slices chosen with Highest Random Weight hashing and answer layered ChaCha20-Poly1305 onion frames so relay nodes and destination hosts stay separated. You can spin up a 3-node swarm in Docker Compose or share `meridian://peer/...` invites across servers.

3. Filtering AI SEO spam locally: An on-device reranker checks 90-word multi-span windows from unfamiliar domains with neural detectors, drops hidden prompt-injection text before summarizing results locally, and lets you switch or share portable Trust Lenses computed with Personalized PageRank in Rust.

4. Direct site publishing and MCP setup: Site owners can turn a folder of HTML or Markdown into a signed `/.well-known/webindex` file using `meridian publish`. Coding assistants like Claude Code, Codex, and Cursor can also install Meridian and configure it as a local MCP search server from `AGENT_INSTALL.md` and `meridian setup-agent`.

What is still missing in v0.1.0-alpha:

- No residential NAT traversal yet. Peer nodes talk cleanly on one computer, in Docker Compose, over a LAN, over Tailscale/WireGuard, or across public VPS IPs, though home routers still block unsolicited inbound connections until STUN/QUIC hole-punching lands.
- No global always-on seed network yet. Fresh clones run `meridian init --demo` to build a small ready-to-search starter index in seconds, while public community seed nodes still need to be federated.

If you test it on Linux, macOS, or Windows, hit `./scripts/install_meridian.sh --with-demo` (or point Claude Code/Codex at `AGENT_INSTALL.md`). Happy to answer questions about the binary wire formats, MDL scoring, or where P2P search breaks next.

---

## 2. Claude Code, Codex, & MCP Communities (`r/ClaudeAI`, Discussions)

**Title:**
`I built an MIT-licensed local web search MCP server in Rust that Claude Code and Codex can install themselves`

**Body:**

Most setups either paste search snippets manually or pay for hosted web search APIs every time an agent looks something up.

I open-sourced Meridian under the MIT license (`https://github.com/cheddarking/meridian`), a compressed peer-to-peer semantic search engine in Rust + Python. You can give your coding agent a single prompt to build the binaries, create a starter index, check health with `meridian doctor --json`, and configure MCP automatically:

```text
Clone https://github.com/cheddarking/meridian, follow AGENT_INSTALL.md to build the Rust engines and a starter search index, verify it with `meridian doctor --json`, and connect Meridian as my local MCP search tool.
```

Once connected, your agent gets 7 stdio MCP tools (`meridian_search`, `meridian_status`, `meridian_bookmarks`, `meridian_trust_lenses`, `meridian_crawl_fresh`, `meridian_synthesize`, and `meridian_network_peers`). When you only want fast deterministic setup without huggingface downloads, pass `--offline-demo`.

Docs live at `https://cheddarking.github.io/meridian/`. Feedback on the agent workflow or Windows/macOS edge cases is welcome.

---

## 3. `r/LocalLLaMA`

**Title:**
`Meridian (MIT): 10M-page semantic web search in 805 MB + on-device AI-slop shield & cited local answers`

**Body:**

Standard search engines get noisy fast when LLM-generated affiliate farms flood results. I wanted a local-first search tool where the index fits comfortably on an ordinary SSD and the anti-spam filter runs on my own GPU.

I released Meridian v0.1.0-alpha (`https://github.com/cheddarking/meridian`, docs at `https://cheddarking.github.io/meridian/`):

- Tested on 10,000,000 real web and Wikipedia pages compressed to 80.523 bytes per page (805 MB total across 16 slices) using binary RaBitQ quantization in Rust.
- Multi-span AI Shield scores unfamiliar domains with RoBERTa and RADAR-Vicuna-7B across 90-word clips so prefix/suffix padding cannot hide generated spam, while stripping prompt-injection directives before local synthesis.
- Cited local answers run on `SmolLM2-1.7B-Instruct` in bfloat16 (leaving ~6.2 GB VRAM free on a 12 GB RTX A2000 alongside the reranker) with an automatic extractive fallback on CPU.

Fresh clones start small (`./scripts/install_meridian.sh --with-demo` builds a 40-page starter atlas in seconds), and the seed scripts let you build your own 1M or 10M Wikipedia + FineWeb-Edu corpus if you want full scale.

---

## 4. `r/rust`

**Title:**
`Meridian: Five zero-dependency Rust crates for 80 B/page semantic web search and 2-hop ChaCha20 onion routing`

**Body:**

I wrote five zero-dependency Rust libraries (plus C-ABI FFI bindings for Python) for a peer-to-peer web search engine called Meridian, just released under MIT:

Repo: `https://github.com/cheddarking/meridian`
Docs: `https://cheddarking.github.io/meridian/`

The workspace splits cleanly into five crates in `crates/`:

1. `meridian-compress`: Orthogonal rotation, binary RaBitQ L1-LUT POPCNT search, rare-token Bloom filtering, and MDL surprisal encoding into custom `MRD1`/`MRD2` blobs. Compressed 10M pages to 805 MB total (80.523 B/page).
2. `meridian-net`: `meridian-node` TCP daemon speaking 2,048-byte fixed ChaCha20-Poly1305 2-hop onion frames (`MNET` v1), Rendezvous (HRW) slice placement, bounded gossip hot-delta ring buffers (`MND1`), and Personalized PageRank Trust Lenses.
3. `meridian-crawl`: `MWI1` site capsules with Hashcash micro-PoW, `robots.txt` + `noindex` enforcement, crash-safe double-buffered WAL LSM storage, and 256-d Procrustes alignment.
4. `meridian-rank`: Two-channel Track A/B fusion, prompt-injection pattern checks, and 90-word multi-span extraction.
5. `meridian-eval`: Single CI runner covering parity checks, chaos fuzzers, and exhaustive BFS protocol state checks across 67,035 states and 343,987 transitions (Oracle #3).

All 40 workspace tests and `meridian-eval` run in under a second after building. Two obvious next pieces are STUN/QUIC NAT hole-punching in `meridian-net` and packaging static binaries cleanly. Reviews from systems folks are appreciated.

---

## 5. `r/selfhosted`

**Title:**
`Self-host a 3-node encrypted P2P search engine + custom Trust Lenses with Docker Compose (Meridian v0.1-alpha)`

**Body:**

If you want to run your own semantic web search stack with Docker or connect machines over Tailscale/LAN, I published Meridian under MIT (`https://github.com/cheddarking/meridian`).

What you can do with `docker compose up -d`:

- Run 3 `meridian-node` Rust containers plus a web UI container serving local search, clickable result verification, Trust Lenses (preset or shareable JSON profiles for medical evidence, engineering notes, or personal bookmarks), and a Network panel for adding remote peers with `meridian://peer/...` links.
- Add `/.well-known/webindex` capsules from independent sites straight into your local delta index without scraping whole websites.

Honest catch before you spin it up: the repository ships with a small starter dataset command (`uv run meridian init --demo`) rather than a pre-packed 10M-page download because the 10M SQLite + shard index is ~19 GB. NAT traversal for public home peers is also still on the roadmap.

Docs: `https://cheddarking.github.io/meridian/`

---

## 6. IndieWeb / Mastodon / Bluesky / X

Small websites shouldn't have to fight SEO spam farms or block crawlers to stay findable.

I released Meridian under MIT (`https://cheddarking.github.io/meridian/`), an open-source P2P semantic search engine where site owners can generate a tiny verified `/.well-known/webindex` file straight from Markdown or HTML (`meridian publish`) instead of waiting on central search monopolies.

Looking for a handful of indie blogs and static sites willing to test publishing a `/.well-known/webindex` capsule.

---

## 7. Developer Newsletters

### This Week in Rust
`Meridian (MIT)`: Five zero-dependency Rust crates (`meridian-compress`, `meridian-net`, `meridian-crawl`, `meridian-rank`, `meridian-eval`) implementing ~80 B/page RaBitQ semantic search, 2-hop ChaCha20-Poly1305 onion shard routing, and verified `/.well-known/webindex` capsules. Repo: https://github.com/cheddarking/meridian · Docs: https://cheddarking.github.io/meridian/

### Console.dev
- **Tool:** Meridian
- **Category:** Decentralized Search / Local AI Tools / MCP
- **License:** MIT
- **Link:** https://github.com/cheddarking/meridian (Docs: https://cheddarking.github.io/meridian/)
- **One-line description:** Open-source P2P semantic web search in Rust and Python that compresses pages to ~80 bytes, filters AI SEO spam on-device, and configures itself as an MCP server for Claude Code and Codex.
