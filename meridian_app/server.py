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
        path = urlparse(self.path).path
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
                res = self.server.engine.search(
                    query,
                    top_k=top_k,
                    page=page,
                    per_page=per_page,
                    use_ai_shield=use_ai_shield,
                    indie_only=indie_only,
                    prefer_recent=prefer_recent,
                    verify_links=verify_links,
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/crawl":
                topic = body.get("topic")
                url = body.get("url")
                feed_url = body.get("feed_url")
                has_topic = isinstance(topic, str) and bool(topic.strip())
                has_url = isinstance(url, str) and bool(url.strip())
                has_feed = isinstance(feed_url, str) and bool(feed_url.strip())
                if not (has_topic or has_url or has_feed):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Provide a non-empty topic, url, or feed_url"},
                    )
                    return
                raw_max = body.get("max_docs")
                max_docs = 10 if raw_max is None else max(1, min(20, int(raw_max)))
                summary = self.server.engine.crawl_fresh(
                    topic=topic.strip() if has_topic else None,
                    url=url.strip() if has_url else None,
                    feed_url=feed_url.strip() if has_feed else None,
                    max_docs=max_docs,
                )
                self._send_json(HTTPStatus.OK, summary)
                return

            if path == "/api/bookmarks":
                domain = body.get("domain")
                if not isinstance(domain, str) or not domain.strip():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Domain cannot be empty"})
                    return
                updated = self.server.engine.add_bookmark(domain)
                self._send_json(HTTPStatus.OK, {"bookmarks": updated})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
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
