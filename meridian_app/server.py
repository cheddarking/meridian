"""Local ThreadingHTTPServer serving the browser search UI and JSON API."""

from __future__ import annotations

import argparse
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from meridian_app.engine import MeridianSearchEngine, default_corpus_dir

_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
_MAX_BODY_BYTES = 1_048_576


class MeridianHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying a shared warm `MeridianSearchEngine`."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], engine: MeridianSearchEngine) -> None:
        self.engine = engine
        self.index_html = _STATIC_INDEX.read_bytes()
        super().__init__(server_address, _MeridianHandler)


class _MeridianHandler(BaseHTTPRequestHandler):
    server: MeridianHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        del format, args

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0 or length > _MAX_BODY_BYTES:
            raise ValueError("Invalid request body length")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            body = self.server.index_html
            self.send_response(int(HTTPStatus.OK))
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/status":
            self._send_json(HTTPStatus.OK, self.server.engine.status())
            return
        if path == "/api/bookmarks":
            self._send_json(HTTPStatus.OK, {"bookmarks": self.server.engine.list_bookmarks()})
            return
        if path == "/api/lenses":
            self._send_json(HTTPStatus.OK, {"lenses": self.server.engine.list_lenses()})
            return
        if path == "/api/lenses/export":
            try:
                qs = parse_qs(parsed.query)
                lens_id = qs.get("id", [""])[0] or None
                exported = self.server.engine.export_lens(lens_id)
                self._send_json(HTTPStatus.OK, exported)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        if path == "/api/peers":
            self._send_json(HTTPStatus.OK, self.server.engine.export_peers_directory())
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._read_json_body()
            if path == "/api/search":
                query = body.get("query")
                if not isinstance(query, str) or not query.strip():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Query cannot be empty"})
                    return
                top_k = int(body.get("top_k", 10))
                raw_page = body.get("page")
                page = 1 if raw_page is None else int(raw_page)
                raw_per = body.get("per_page")
                per_page = None if raw_per is None else int(raw_per)
                use_ai_shield = bool(body.get("use_ai_shield", True))
                indie_only = bool(body.get("indie_only", False))
                prefer_recent = bool(body.get("prefer_recent", False))
                raw_vl = body.get("verify_links")
                verify_links = None if raw_vl is None else bool(raw_vl)
                raw_lenses = body.get("lenses")
                if raw_lenses is not None and not isinstance(raw_lenses, list):
                    raise ValueError("`lenses` must be a list of lens IDs")
                lenses = (
                    [str(x) for x in raw_lenses] if isinstance(raw_lenses, list) else None
                )
                res = self.server.engine.search(
                    query,
                    top_k=top_k,
                    page=page,
                    per_page=per_page,
                    use_ai_shield=use_ai_shield,
                    indie_only=indie_only,
                    prefer_recent=prefer_recent,
                    verify_links=verify_links,
                    lenses=lenses,
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/synthesize":
                query = body.get("query")
                if not isinstance(query, str) or not query.strip():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Query cannot be empty"})
                    return
                raw_results = body.get("results")
                if raw_results is not None and not isinstance(raw_results, list):
                    raise ValueError("`results` must be a list")
                raw_followup = body.get("followup")
                followup = raw_followup if isinstance(raw_followup, str) else None
                raw_max = body.get("max_sources")
                max_sources = 5 if raw_max is None else int(raw_max)
                raw_vl = body.get("verify_links")
                verify_links = None if raw_vl is None else bool(raw_vl)
                raw_lenses = body.get("lenses")
                if raw_lenses is not None and not isinstance(raw_lenses, list):
                    raise ValueError("`lenses` must be a list of lens IDs")
                lenses = (
                    [str(x) for x in raw_lenses] if isinstance(raw_lenses, list) else None
                )
                synth = self.server.engine.synthesize(
                    query,
                    results=raw_results,
                    followup=followup,
                    max_sources=max_sources,
                    use_ai_shield=bool(body.get("use_ai_shield", True)),
                    indie_only=bool(body.get("indie_only", False)),
                    prefer_recent=bool(body.get("prefer_recent", False)),
                    verify_links=verify_links,
                    lenses=lenses,
                )
                self._send_json(HTTPStatus.OK, synth)
                return

            if path == "/api/crawl":
                topic = body.get("topic")
                url = body.get("url")
                feed_url = body.get("feed_url")
                webindex_url = body.get("webindex_url")
                has_topic = isinstance(topic, str) and bool(topic.strip())
                has_url = isinstance(url, str) and bool(url.strip())
                has_feed = isinstance(feed_url, str) and bool(feed_url.strip())
                has_webindex = isinstance(webindex_url, str) and bool(webindex_url.strip())
                if not (has_topic or has_url or has_feed or has_webindex):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Provide a non-empty topic, url, feed_url, or webindex_url"},
                    )
                    return
                raw_max = body.get("max_docs")
                max_docs = 10 if raw_max is None else max(1, min(20, int(raw_max)))
                summary = self.server.engine.crawl_fresh(
                    topic=topic.strip() if has_topic else None,
                    url=url.strip() if has_url else None,
                    feed_url=feed_url.strip() if has_feed else None,
                    webindex_url=webindex_url.strip() if has_webindex else None,
                    max_docs=max_docs,
                )
                self._send_json(HTTPStatus.OK, summary)
                return

            if path == "/api/peers":
                verify_ping = bool(body.get("verify_ping", True))
                invite = body.get("invite")
                bootstrap_url = body.get("bootstrap_url")
                peer_obj = body.get("peer")
                if isinstance(invite, str) and invite.strip():
                    joined = self.server.engine.join_peer(invite.strip(), verify_ping=verify_ping)
                    directory = self.server.engine.export_peers_directory()
                    directory["joined"] = joined
                    self._send_json(HTTPStatus.OK, directory)
                    return
                if isinstance(bootstrap_url, str) and bootstrap_url.strip():
                    boot = self.server.engine.bootstrap_peers(
                        bootstrap_url.strip(), verify_ping=verify_ping
                    )
                    directory = self.server.engine.export_peers_directory()
                    directory["bootstrap"] = boot
                    self._send_json(HTTPStatus.OK, directory)
                    return
                if isinstance(peer_obj, dict):
                    joined = self.server.engine.join_peer(peer_obj, verify_ping=verify_ping)
                    directory = self.server.engine.export_peers_directory()
                    directory["joined"] = joined
                    self._send_json(HTTPStatus.OK, directory)
                    return
                raise ValueError("Provide a non-empty `invite`, `bootstrap_url`, or `peer` object")

            if path == "/api/bookmarks":
                domain = body.get("domain")
                if not isinstance(domain, str) or not domain.strip():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Domain cannot be empty"})
                    return
                updated = self.server.engine.add_bookmark(domain)
                self._send_json(HTTPStatus.OK, {"bookmarks": updated})
                return

            if path == "/api/lenses":
                if "id" in body and not bool(body.get("create", False)):
                    lens_id = str(body.get("id") or "").strip()
                    if not lens_id:
                        raise ValueError("Lens `id` cannot be empty")
                    enabled = body.get("enabled")
                    weight = body.get("weight")
                    updated = self.server.engine.update_lens(
                        lens_id,
                        enabled=None if enabled is None else bool(enabled),
                        weight=None if weight is None else float(weight),
                    )
                    self._send_json(HTTPStatus.OK, {"lenses": updated})
                    return
                raw_domains = body.get("domains") or []
                domains = (
                    [s.strip() for s in raw_domains.split(",") if s.strip()]
                    if isinstance(raw_domains, str)
                    else list(raw_domains)
                )
                raw_suffixes = body.get("suffixes") or []
                suffixes = (
                    [s.strip() for s in raw_suffixes.split(",") if s.strip()]
                    if isinstance(raw_suffixes, str)
                    else list(raw_suffixes)
                )
                created = self.server.engine.create_lens(
                    str(body.get("name") or ""),
                    domains=domains,
                    description=str(body.get("description") or ""),
                    suffixes=suffixes,
                    prefer_indie=bool(body.get("prefer_indie", False)),
                    weight=float(body.get("weight", 1.0)),
                    author=str(body.get("author") or "You"),
                    enabled=bool(body.get("enabled", True)),
                )
                self._send_json(
                    HTTPStatus.OK,
                    {"lens": created, "lenses": self.server.engine.list_lenses()},
                )
                return

            if path == "/api/lenses/import":
                imported = self.server.engine.import_lens(body)
                self._send_json(
                    HTTPStatus.OK,
                    {"lens": imported, "lenses": self.server.engine.list_lenses()},
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/lenses":
            try:
                qs = parse_qs(parsed.query)
                lens_id = qs.get("id", [""])[0]
                if not lens_id:
                    body = self._read_json_body()
                    raw_id = body.get("id", "")
                    lens_id = raw_id if isinstance(raw_id, str) else ""
                if not lens_id.strip():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Lens `id` cannot be empty"})
                    return
                updated = self.server.engine.delete_lens(lens_id)
                self._send_json(HTTPStatus.OK, {"lenses": updated})
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        if parsed.path == "/api/peers":
            try:
                qs = parse_qs(parsed.query)
                raw_pid = qs.get("peer_id", [""])[0]
                if not raw_pid:
                    body = self._read_json_body()
                    raw_pid = str(body.get("peer_id", "")).strip()
                if not raw_pid or not raw_pid.lstrip("-").isdigit():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Valid `peer_id` required"})
                    return
                self.server.engine.remove_peer(int(raw_pid))
                self._send_json(HTTPStatus.OK, self.server.engine.export_peers_directory())
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        if parsed.path != "/api/bookmarks":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return
        try:
            qs = parse_qs(parsed.query)
            domain = qs.get("domain", [""])[0]
            if not domain:
                body = self._read_json_body()
                raw_dom = body.get("domain", "")
                domain = raw_dom if isinstance(raw_dom, str) else ""
            if not domain.strip():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Domain cannot be empty"})
                return
            updated = self.server.engine.remove_bookmark(domain)
            self._send_json(HTTPStatus.OK, {"bookmarks": updated})
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def create_server(
    engine: MeridianSearchEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
) -> MeridianHTTPServer:
    """Create a configured local HTTP server bound to `(host, port)`."""
    return MeridianHTTPServer((host, port), engine)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start the local Meridian web search server.")
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--swarm", type=Path, default=None, help="Optional swarm_peers.json for P2P routing.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Wait until the first search before loading neural models into memory.",
    )
    args = parser.parse_args(argv)

    corpus_dir = args.corpus if args.corpus is not None else default_corpus_dir()
    engine = MeridianSearchEngine.from_corpus_dir(corpus_dir, swarm_config=args.swarm)
    server = create_server(engine, host=args.host, port=args.port)
    bound_host, bound_port = server.server_address
    print(
        f"Meridian Search ready at http://{bound_host}:{bound_port} "
        f"({engine.num_docs} pages, {engine.bytes_per_page} B/page)",
        flush=True,
    )

    if not args.no_warmup:
        threading.Thread(
            target=engine.warmup,
            kwargs={"load_ai_shield": True},
            daemon=True,
        ).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
