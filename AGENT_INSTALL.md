# AI Agent Install & Configuration Guide (`AGENT_INSTALL.md`)

This playbook lets any coding or desktop AI agent (**Claude Code**, **Codex**, **Cursor**, **OpenCode**, **Antigravity**) install, verify, and wire Meridian as a local private search tool using **non-interactive** commands and structured JSON output.

> Looking to *develop or modify* Meridian's Rust crates or research oracles instead? Read [`AGENTS.md`](AGENTS.md).

---

## 1. Prerequisites Check

Confirm Rust (`cargo`), `uv`, and `git` exist before installing:

```bash
command -v cargo && command -v uv && command -v git
```

- If `cargo` is missing, stop and ask the user to install Rust (`https://rustup.rs`).
- If `uv` is missing, stop and ask the user to install `uv` (`https://docs.astral.sh/uv/`).

---

## 2. Clone & Non-Interactive Install

If not already inside a clone of the repository:

```bash
git clone https://github.com/cheddarking/meridian.git
cd meridian
```

Run the non-interactive installer (compiles all 5 Rust release crates, preserves existing CUDA `.venv` if present, installs the `meridian` CLI entrypoint, and builds a starter search index if none exists):

```bash
./scripts/install_meridian.sh --with-demo
```

- Pass `--offline-demo` instead of `--with-demo` in restricted/airgapped sandboxes with no HuggingFace access (`hash-demo-v1` offline 256-d index).

---

## 3. Verify Installation & Run Smoke Search

Always verify structured health and end-to-end Rust + Python retrieval before reporting success:

```bash
uv run meridian doctor --json
uv run meridian search "how do black holes form" --no-verify-links
```

Expected checks in `meridian doctor --json`:
- `"ok": true`
- All 4 platform cdylibs + `"meridian-node"` + `"meridian-eval"` are non-null paths
- `"corpus_exists": true`

---

## 4. Connect Meridian as an MCP Search Tool

Use `meridian setup-agent` so paths are resolved **absolutely** for your client (Claude Code, Codex, Cursor, Claude Desktop):

### Claude Code
```bash
uv run meridian setup-agent --client claude-code --apply --json
# Or via Claude CLI:
# eval "$(uv run python -c 'import json,subprocess; d=json.loads(subprocess.check_output(["uv","run","meridian","setup-agent","--client","claude-code","--json"])); print(d["cli_install_command"])')"
```

### OpenAI Codex CLI
```bash
uv run meridian setup-agent --client codex --apply --json
```

### Cursor
```bash
uv run meridian setup-agent --client cursor --apply --json
```

### Claude Desktop
```bash
uv run meridian setup-agent --client claude-desktop --apply --json
```

### Inspect Only (No File Writes)
```bash
uv run meridian setup-agent --client generic --json
```

Available MCP tools exposed by `meridian mcp`:
- `meridian_search` — Semantic + rare-token + Trust Lens search across local or P2P swarm indexes
- `meridian_status` — Corpus stats, Rust engine readiness, and P2P health
- `meridian_bookmarks` / `meridian_trust_lenses` — Manage private user trust boosts and shared `meridian-lens/v1` profiles
- `meridian_crawl_fresh` — Live polite crawl or `/.well-known/webindex` capsule ingest into `hot_deltas.sqlite`
- `meridian_synthesize` — Private local cited answer synthesis
- `meridian_network_peers` — List, ping-verify, join (`meridian://peer/...`), bootstrap, or remove peers

---

## 5. Optional: Scale Up Corpus or Join a P2P Swarm

- **Launch local web UI:** `uv run meridian start --port 8787` (http://127.0.0.1:8787)
- **Join another Meridian node/network:** `uv run meridian start --bootstrap http://<PEER_HOST>:8787`
- **Build 1,000,000-page clean Wikipedia + web seed (`--extra scale`):** see `README.md`.

## 6. Report Back to the User

Confirm concisely:
1. Where Meridian was installed and which index is active (`data/demo`, `data/seed_1m`, or `data/seed_10m`).
2. Which MCP config file was updated (e.g., `.mcp.json` or `~/.codex/config.toml`).
3. How to open the browser UI (`uv run meridian start --port 8787`) or restart their AI client to start using `meridian_search`.
