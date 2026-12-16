"""Zero-dependency JSON-RPC 2.0 stdio MCP server for local AI agents."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from meridian_app.engine import MeridianSearchEngine, default_corpus_dir

_TOOL_DEFS: list[dict[str, Any]] = [
    {
        "name": "meridian_search",
        "description": (
            "Search the local Meridian decentralized web index using Rust compression "
            "and optional local AI Spam Shield + prompt-injection protection."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Plain-English or exact keyword query."},
                "top_k": {
                    "type": "integer",
                    "description": "Number of results per page (1-50, default 10).",
                    "default": 10,
                },
                "page": {
                    "type": "integer",
                    "description": "1-based result page number (1-200, default 1).",
                    "default": 1,
                },
                "use_ai_shield": {
                    "type": "boolean",
                    "description": "Enable Layer-4 Engine 3 AI spam & prompt-injection filtering.",
                    "default": True,
                },
                "indie_only": {
                    "type": "boolean",
                    "description": "Restrict results to zero-authority independent sites.",
                    "default": False,
                },
                "prefer_recent": {
                    "type": "boolean",
                    "description": "Boost recently published web pages and live hot-delta studies (2025-2026).",
                    "default": False,
                },
                "verify_links": {
                    "type": "boolean",
                    "description": "Check whether result URLs are live online and hide broken/dead pages.",
                },
                "lenses": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of Trust Lens IDs to activate for this query.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "meridian_manage_lenses",
        "description": (
            "List, enable, disable, adjust weight, import, export, or delete shareable Trust Lenses."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "enable", "disable", "set_weight", "import", "export", "delete"],
                    "description": "Trust lens action to execute.",
                },
                "lens_id": {"type": "string", "description": "Target lens ID (or 'personal' for export)."},
                "weight": {"type": "number", "description": "Optional ranking weight between 0.1 and 3.0."},
                "lens_json": {"type": "object", "description": "Shareable meridian-lens/v1 payload to import."},
            },
            "required": ["action"],
        },
    },
    {
        "name": "meridian_synthesize",
        "description": (
            "Generate a private cited summary from Meridian search results on-device (with prompt-injection filtering)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Question to synthesize from verified pages."},
                "followup": {"type": "string", "description": "Optional follow-up question."},
                "max_sources": {"type": "integer", "description": "Max verified sources (1-8, default 5).", "default": 5},
                "use_ai_shield": {"type": "boolean", "default": True},
                "indie_only": {"type": "boolean", "default": False},
                "prefer_recent": {"type": "boolean", "default": False},
                "lenses": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["query"],
        },
    },
    {
        "name": "meridian_bookmark_domain",
        "description": (
            "Add or remove a trusted domain in your local Meridian Grassroots Trust Lens "
            "so trusted sites get boosted organically in future searches."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "domain": {"type": "string", "description": "Domain name to trust or remove."},
                "remove": {
                    "type": "boolean",
                    "description": "Set true to remove the domain instead of adding it.",
                    "default": False,
                },
            },
            "required": ["domain"],
        },
    },
    {
        "name": "meridian_status",
        "description": "Inspect loaded Meridian corpus stats, index footprint, warmup state, and bookmarks.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "meridian_crawl_fresh",
        "description": (
            "Politely crawl live pages, 2025-2026 research papers, or /.well-known/webindex capsules, "
            "verify MWI1 proofs, and add them to the live hot-delta index."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Fresh topic query to discover recent studies."},
                "url": {"type": "string", "description": "Specific public http(s) URL to crawl politely."},
                "webindex_url": {"type": "string", "description": "Domain or URL to verified /.well-known/webindex capsule."},
                "max_docs": {"type": "integer", "description": "Maximum documents (1-20, default 10).", "default": 10},
            },
        },
    },
    {
        "name": "meridian_network_peers",
        "description": (
            "Inspect online P2P swarm peers, join a remote computer via meridian://peer/ invite, "
            "bootstrap peers from another Meridian node URL, or remove a peer."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "join_invite", "bootstrap", "remove"],
                    "description": "Peer network action to run.",
                },
                "invite": {"type": "string", "description": "meridian://peer/... invite link to join."},
                "bootstrap_url": {"type": "string", "description": "Remote Meridian HTTP URL to bootstrap from."},
                "peer_id": {"type": "integer", "description": "Peer ID to remove."},
            },
            "required": ["action"],
        },
    },
]


class McpProtocolHandler:
    """Pure JSON-RPC 2.0 Model Context Protocol dispatcher over a `MeridianSearchEngine`."""

    def __init__(self, engine: MeridianSearchEngine) -> None:
        self.engine = engine

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}

        if not isinstance(method, str):
            return self._error(req_id, -32600, "Invalid Request: missing method")

        if method == "notifications/initialized" or method.startswith("notifications/"):
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "meridian-search", "version": "0.1.0"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": _TOOL_DEFS}}

        if method == "tools/call":
            if not isinstance(params, dict):
                return self._error(req_id, -32602, "Invalid params")
            name = params.get("name")
            args = params.get("arguments") or {}
            if not isinstance(name, str) or not isinstance(args, dict):
                return self._error(req_id, -32602, "Invalid tool call arguments")
            return self._dispatch_tool(req_id, name, args)

        return self._error(req_id, -32601, f"Method not found: {method}")

    def _dispatch_tool(self, req_id: Any, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "meridian_search":
                query = args.get("query", "")
                if not isinstance(query, str) or not query.strip():
                    return self._error(req_id, -32602, "`query` must be a non-empty string")
                raw_vl = args.get("verify_links")
                raw_page = args.get("page", 1)
                raw_lenses = args.get("lenses")
                if raw_lenses is not None and not isinstance(raw_lenses, list):
                    return self._error(req_id, -32602, "`lenses` must be a list of lens IDs")
                payload = self.engine.search(
                    query,
                    top_k=int(args.get("top_k", 10)),
                    page=1 if raw_page is None else int(raw_page),
                    use_ai_shield=bool(args.get("use_ai_shield", True)),
                    indie_only=bool(args.get("indie_only", False)),
                    prefer_recent=bool(args.get("prefer_recent", False)),
                    verify_links=None if raw_vl is None else bool(raw_vl),
                    lenses=[str(x) for x in raw_lenses] if isinstance(raw_lenses, list) else None,
                )
            elif name == "meridian_manage_lenses":
                action = str(args.get("action") or "").strip().lower()
                lens_id = str(args.get("lens_id") or "").strip()
                if action == "list":
                    payload = {"lenses": self.engine.list_lenses()}
                elif action in ("enable", "disable"):
                    if not lens_id:
                        return self._error(req_id, -32602, "`lens_id` is required")
                    payload = {
                        "lenses": self.engine.update_lens(lens_id, enabled=(action == "enable"))
                    }
                elif action == "set_weight":
                    if not lens_id or args.get("weight") is None:
                        return self._error(req_id, -32602, "`lens_id` and `weight` are required")
                    payload = {
                        "lenses": self.engine.update_lens(lens_id, weight=float(args["weight"]))
                    }
                elif action == "export":
                    payload = self.engine.export_lens(lens_id or None)
                elif action == "import":
                    raw_obj = args.get("lens_json")
                    if isinstance(raw_obj, str):
                        raw_obj = json.loads(raw_obj)
                    if not isinstance(raw_obj, dict):
                        return self._error(req_id, -32602, "`lens_json` must be an object")
                    imported = self.engine.import_lens(raw_obj)
                    payload = {"lens": imported, "lenses": self.engine.list_lenses()}
                elif action == "delete":
                    if not lens_id:
                        return self._error(req_id, -32602, "`lens_id` is required")
                    payload = {"lenses": self.engine.delete_lens(lens_id)}
                else:
                    return self._error(req_id, -32602, f"Unsupported lens action: {action!r}")
            elif name == "meridian_synthesize":
                query = args.get("query", "")
                if not isinstance(query, str) or not query.strip():
                    return self._error(req_id, -32602, "`query` must be a non-empty string")
                raw_lenses = args.get("lenses")
                if raw_lenses is not None and not isinstance(raw_lenses, list):
                    return self._error(req_id, -32602, "`lenses` must be a list of lens IDs")
                raw_fu = args.get("followup")
                payload = self.engine.synthesize(
                    query,
                    followup=raw_fu if isinstance(raw_fu, str) else None,
                    max_sources=int(args.get("max_sources", 5)),
                    use_ai_shield=bool(args.get("use_ai_shield", True)),
                    indie_only=bool(args.get("indie_only", False)),
                    prefer_recent=bool(args.get("prefer_recent", False)),
                    lenses=[str(x) for x in raw_lenses] if isinstance(raw_lenses, list) else None,
                )
            elif name == "meridian_crawl_fresh":
                topic = args.get("topic")
                url = args.get("url")
                webindex_url = args.get("webindex_url")
                has_t = isinstance(topic, str) and bool(topic.strip())
                has_u = isinstance(url, str) and bool(url.strip())
                has_w = isinstance(webindex_url, str) and bool(webindex_url.strip())
                if not (has_t or has_u or has_w):
                    return self._error(
                        req_id, -32602, "Provide a non-empty `topic`, `url`, or `webindex_url`"
                    )
                payload = self.engine.crawl_fresh(
                    topic=topic.strip() if has_t else None,
                    url=url.strip() if has_u else None,
                    webindex_url=webindex_url.strip() if has_w else None,
                    max_docs=int(args.get("max_docs", 10)),
                )
            elif name == "meridian_network_peers":
                action = str(args.get("action") or "").strip().lower()
                if action == "list":
                    payload = self.engine.export_peers_directory()
                elif action == "join_invite":
                    invite = str(args.get("invite") or "").strip()
                    if not invite:
                        return self._error(req_id, -32602, "`invite` is required")
                    joined = self.engine.join_peer(invite, verify_ping=True)
                    payload = self.engine.export_peers_directory()
                    payload["joined"] = joined
                elif action == "bootstrap":
                    burl = str(args.get("bootstrap_url") or "").strip()
                    if not burl:
                        return self._error(req_id, -32602, "`bootstrap_url` is required")
                    boot = self.engine.bootstrap_peers(burl, verify_ping=True)
                    payload = self.engine.export_peers_directory()
                    payload["bootstrap"] = boot
                elif action == "remove":
                    raw_pid = args.get("peer_id")
                    if raw_pid is None:
                        return self._error(req_id, -32602, "`peer_id` is required")
                    self.engine.remove_peer(int(raw_pid))
                    payload = self.engine.export_peers_directory()
                else:
                    return self._error(req_id, -32602, f"Unsupported peer action: {action!r}")
            elif name == "meridian_bookmark_domain":
                domain = args.get("domain", "")
                if not isinstance(domain, str) or not domain.strip():
                    return self._error(req_id, -32602, "`domain` must be a non-empty string")
                if bool(args.get("remove", False)):
                    bms = self.engine.remove_bookmark(domain)
                else:
                    bms = self.engine.add_bookmark(domain)
                payload = {"bookmarks": bms}
            elif name == "meridian_status":
                payload = self.engine.status()
            else:
                return self._error(req_id, -32601, f"Unknown tool: {name}")
        except (ValueError, TypeError) as exc:
            return self._error(req_id, -32602, str(exc))

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
            },
        }

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": code, "message": message},
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Meridian local stdio MCP server.")
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--swarm", type=Path, default=None, help="Optional swarm_peers.json for P2P routing.")
    args = parser.parse_args(argv)

    corpus_dir = args.corpus if args.corpus is not None else default_corpus_dir()
    engine = MeridianSearchEngine.from_corpus_dir(corpus_dir, swarm_config=args.swarm)
    handler = McpProtocolHandler(engine)
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
                if not isinstance(msg, dict):
                    resp = McpProtocolHandler._error(None, -32600, "Invalid Request")
                else:
                    resp = handler.handle_request(msg)
            except json.JSONDecodeError as exc:
                resp = McpProtocolHandler._error(None, -32700, f"Parse error: {exc}")

            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
