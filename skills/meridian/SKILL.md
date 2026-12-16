---
name: meridian
description: Install, configure, verify, search, and manage Meridian decentralized peer-to-peer semantic web search (CLI, MCP server, Trust Lenses, P2P nodes, and /.well-known/webindex publishing). Use whenever the user asks to set up Meridian, connect Meridian as an MCP search tool for Claude Code/Codex/Cursor, search local or P2P Meridian indexes, join peer nodes, or publish a website capsule.
---

# Meridian Agent Skill

Meridian provides local and peer-to-peer semantic web search powered by Rust (`meridian-compress`, `meridian-net`, `meridian-crawl`, `meridian-rank`), subjective Local PPR Trust Lenses, prompt-injection-immune reranking, and stdio MCP integration.

## Non-Interactive Install & Setup

1. Ensure `cargo` and `uv` are installed on the machine.
2. In the Meridian repository root, run:
   ```bash
   ./scripts/install_meridian.sh --with-demo
   ```
   (Use `--offline-demo` if the environment has no internet access for HuggingFace model downloads.)
3. Verify health and retrieval:
   ```bash
   uv run meridian doctor --json
   uv run meridian search "how do black holes form" --no-verify-links
   ```
4. Configure the active coding assistant's MCP server cleanly using absolute paths:
   - Claude Code: `uv run meridian setup-agent --client claude-code --apply --json`
   - Codex CLI: `uv run meridian setup-agent --client codex --apply --json`
   - Cursor: `uv run meridian setup-agent --client cursor --apply --json`
   - Claude Desktop: `uv run meridian setup-agent --client claude-desktop --apply --json`
   - Inspect-only: `uv run meridian setup-agent --client generic --json`

## Everyday Operations

- **Start browser UI:** `uv run meridian start --port 8787`
- **CLI search + cited answer:** `uv run meridian search "<query>" --lens medical-evidence --prefer-recent --summarize`
- **Run standalone P2P shard node:** `uv run meridian node --shards 0,1,2 --bind 0.0.0.0:9101 --advertise <HOST_OR_IP>:9101 --allow-public-relays`
- **Join peer invite / bootstrap:** `uv run meridian join --invite "meridian://peer/..."` or `uv run meridian start --bootstrap http://<PEER>:8787`
- **Publish site capsule:** `uv run meridian publish --domain mysite.org --input ./site_docs --output ./site_docs/.well-known/webindex`
- **Ingest verified capsule:** `uv run meridian crawl --webindex https://mysite.org/.well-known/webindex`

## Rules

- Never guess MCP config paths manually — always inspect or apply via `meridian setup-agent`.
- Never relax security boundaries (`127.0.0.1` loopback binding, SSRF checks, or prompt-injection exclusions).
- If working on Meridian source code itself (`crates/`, `oracle1/`–`oracle3/`), read and follow [`AGENTS.md`](../../AGENTS.md) and [`docs/ledger/verified_ledger.jsonl`](../../docs/ledger/verified_ledger.jsonl).
