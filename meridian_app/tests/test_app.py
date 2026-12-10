"""Offline tests for `meridian_app` search engine, local HTTP server, and MCP server."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from meridian_app.engine import MeridianSearchEngine
from meridian_app.link_health import LinkHealthCache, is_public_http_url
from meridian_app.mcp_server import McpProtocolHandler
from meridian_app.server import create_server
from oracle1.corpus import generate_benchmark
from oracle1.rust_rank_bridge import RustEpistemicReranker
from scripts.build_seed_corpus import apply_authority_tiers, build_sqlite_index, init_sqlite_db


def _build_offline_engine(tmp_path: Path) -> MeridianSearchEngine:
    ds = generate_benchmark(num_docs=240, num_queries=10, dim=64, seed=17)
    indie_doc = next(d for d in ds.documents if d.archetype == "indie_gem")

    def stub_embed(query: str) -> np.ndarray:
        if "indie" in query.lower():
            return indie_doc.embedding
        return ds.queries[0].embedding

    def stub_rel(pairs: list[tuple[str, str]]) -> np.ndarray:
        return np.array(
            [1.0 if "rapidly evolving" in txt else 6.0 for _, txt in pairs],
            dtype=np.float32,
        )

    def stub_prim(texts: list[str]) -> np.ndarray:
        return np.array(
            [-7.0 if "rapidly evolving" in txt else 3.0 for txt in texts],
            dtype=np.float32,
        )

    def stub_rob(texts: list[str]) -> np.ndarray:
        return np.array(
            [-6.0 if "rapidly evolving" in txt else 2.0 for txt in texts],
            dtype=np.float32,
        )

    reranker = RustEpistemicReranker(
        relevance_scorer=stub_rel,
        primary_detector=stub_prim,
        robust_detector=stub_rob,
    )
    bm_path = tmp_path / "bookmarks.json"
    return MeridianSearchEngine.from_dataset(
        ds,
        corpus_label="offline-test",
        bookmarks_path=bm_path,
        query_embedder=stub_embed,
        reranker=reranker,
    )


def test_engine_search_indie_filter_and_bookmark_flywheel(tmp_path: Path) -> None:
    eng = _build_offline_engine(tmp_path)
    try:
        st = eng.status()
        assert st["num_docs"] == 240
        assert st["bytes_per_page"] < 100.0
        assert st["warmup_state"] == "ready"

        indie_res = eng.search("find small indie research", top_k=5, indie_only=True)
        assert indie_res["results"], indie_res
        assert all(r["is_indie"] is True for r in indie_res["results"])

        # Bookmark an indie domain & confirm persistence + #1 boost
        target_dom = indie_res["results"][0]["normalized_domain"]
        assert eng.add_bookmark(target_dom) == [target_dom]
        boosted = eng.search("find small indie research", top_k=5, indie_only=False)
        assert boosted["results"][0]["normalized_domain"] == target_dom
        assert boosted["results"][0]["is_bookmarked"] is True

        # Persistence check from saved JSON file
        saved_bms = json.loads((tmp_path / "bookmarks.json").read_text(encoding="utf-8"))
        assert saved_bms == [target_dom]

        assert eng.remove_bookmark(target_dom) == []
    finally:
        eng.close()


def test_http_server_endpoints_and_xss_safe_html(tmp_path: Path) -> None:
    eng = _build_offline_engine(tmp_path)
    server = create_server(eng, host="127.0.0.1", port=0)
    _, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "Meridian Search" in html
            assert "result-title" in html
            # Ensure DOM rendering never injects result text via unsafe innerHTML
            assert "innerHTML" not in html

        with urllib.request.urlopen(f"{base}/api/status") as resp:
            assert resp.status == 200
            st = json.loads(resp.read().decode("utf-8"))
            assert st["num_docs"] == 240

        search_req = urllib.request.Request(
            f"{base}/api/search",
            data=json.dumps({"query": "find small indie research", "top_k": 5}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(search_req) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert len(payload["results"]) > 0
            first_dom = payload["results"][0]["normalized_domain"]

        bm_req = urllib.request.Request(
            f"{base}/api/bookmarks",
            data=json.dumps({"domain": first_dom}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(bm_req) as resp:
            assert resp.status == 200
            assert first_dom in json.loads(resp.read().decode("utf-8"))["bookmarks"]

        del_req = urllib.request.Request(
            f"{base}/api/bookmarks?domain={first_dom}",
            method="DELETE",
        )
        with urllib.request.urlopen(del_req) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8"))["bookmarks"] == []

        # Empty query triggers clean 400 validation response
        bad_req = urllib.request.Request(
            f"{base}/api/search",
            data=json.dumps({"query": "   "}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_req)
            raise AssertionError("Expected HTTP 400 for empty query")
        except urllib.error.HTTPError as err:
            assert err.code == 400
    finally:
        server.shutdown()
        server.server_close()
        eng.close()
        thread.join(timeout=2.0)


def test_mcp_jsonrpc_stdio_protocol(tmp_path: Path) -> None:
    eng = _build_offline_engine(tmp_path)
    handler = McpProtocolHandler(eng)
    try:
        init_resp = handler.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        assert init_resp is not None
        assert init_resp["result"]["serverInfo"]["name"] == "meridian-search"

        assert (
            handler.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
        )

        list_resp = handler.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert list_resp is not None
        tool_names = {t["name"] for t in list_resp["result"]["tools"]}
        assert tool_names == {"meridian_search", "meridian_bookmark_domain", "meridian_status"}

        call_resp = handler.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "meridian_search",
                    "arguments": {"query": "find small indie research", "top_k": 3},
                },
            }
        )
        assert call_resp is not None
        parsed = json.loads(call_resp["result"]["content"][0]["text"])
        assert len(parsed["results"]) == 3

        bm_resp = handler.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "meridian_bookmark_domain",
                    "arguments": {"domain": "example.indie"},
                },
            }
        )
        assert bm_resp is not None
        assert "example.indie" in json.loads(bm_resp["result"]["content"][0]["text"])["bookmarks"]

        unknown_resp = handler.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "no_such_tool", "arguments": {}},
            }
        )
        assert unknown_resp is not None
        assert unknown_resp["error"]["code"] == -32601
    finally:
        eng.close()


def test_sqlite_corpus_engine_startup_and_titled_search(tmp_path: Path) -> None:
    ds = generate_benchmark(num_docs=120, num_queries=10, dim=64, seed=23)
    corpus_dir = tmp_path / "seed_sqlite"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    emb_path = corpus_dir / "embeddings.fp16.npy"
    emb_mm = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float16, shape=(120, 64))
    conn = init_sqlite_db(corpus_dir / "docs.sqlite", wal_mode=True)
    indie_pos = 0
    try:
        rows = []
        for i, doc in enumerate(ds.documents):
            emb_mm[i] = np.asarray(doc.embedding, dtype=np.float16)
            if doc.archetype == "indie_gem":
                indie_pos = i
                dom = f"honest-garden-{i}.net"
                src = "web"
                title = f"Backyard Notebook Study {i}"
            elif i % 3 == 0:
                dom = "en.wikipedia.org"
                src = "wikipedia"
                title = f"Encyclopedia Entry {i}"
            else:
                dom = "university-press.edu"
                src = "web"
                title = f"Research Monograph {i}"
            rows.append(
                (i, title, f"https://{dom}/p/{i}", dom, float(doc.authority), src, f"{title}. {doc.text}")
            )
        emb_mm.flush()
        del emb_mm
        with conn:
            conn.executemany(
                "INSERT INTO docs (doc_id, title, url, domain, authority, source, text) "
                "VALUES (?, ?, ?, ?, ?, ?, ?);",
                rows,
            )
        apply_authority_tiers(conn)
    finally:
        conn.close()

    manifest = build_sqlite_index(corpus_dir, index_filename="index.mrd2")
    assert manifest["num_docs"] == 120

    # Delete raw embeddings after index build to prove runtime startup does not touch them
    emb_path.unlink()

    def stub_embed(query: str) -> np.ndarray:
        if "indie" in query.lower():
            return ds.documents[indie_pos].embedding
        return ds.queries[0].embedding

    eng = MeridianSearchEngine.from_corpus_dir(corpus_dir)
    eng._custom_embedder = stub_embed
    eng._custom_link_checker = lambda urls: {u: True for u in urls}
    eng._reranker = RustEpistemicReranker(
        relevance_scorer=lambda pairs: np.full(len(pairs), 5.0, dtype=np.float32),
        primary_detector=lambda texts: np.full(len(texts), 3.0, dtype=np.float32),
        robust_detector=lambda texts: np.full(len(texts), 2.0, dtype=np.float32),
    )
    eng._warmup_state = "ready"
    try:
        res = eng.search("find honest indie research", top_k=5, indie_only=True)
        assert res["total_docs"] == 120
        assert res["results"]
        first = res["results"][0]
        assert first["is_indie"] is True
        assert first["title"].startswith("Backyard Notebook Study")

        assert eng.add_bookmark(first["normalized_domain"]) == [first["normalized_domain"]]
        boosted = eng.search("find honest indie research", top_k=5, indie_only=False)
        assert boosted["results"][0]["normalized_domain"] == first["normalized_domain"]
        assert boosted["results"][0]["is_bookmarked"] is True
    finally:
        eng.close()


def test_live_link_health_ssrf_and_wikipedia_protection(tmp_path: Path) -> None:
    assert is_public_http_url("http://127.0.0.1/admin") is False
    assert is_public_http_url("http://169.254.169.254/latest/meta-data/") is False
    assert is_public_http_url("http://localhost:8787/") is False
    assert is_public_http_url("ftp://example.org/file") is False

    # LinkHealthCache caches results across calls without re-probing fresh entries
    probes: list[str] = []

    def stub_probe(url: str, _timeout_s: float) -> tuple[bool, int]:
        probes.append(url)
        return ("dead" not in url, 404 if "dead" in url else 200)

    cache_file = tmp_path / "link_cache.json"
    cache = LinkHealthCache(cache_file, probe_fn=stub_probe)
    first_map = cache.check_batch(["https://live.example/a", "https://dead.example/b"])
    assert first_map == {"https://live.example/a": True, "https://dead.example/b": False}
    assert len(probes) == 2

    reloaded = LinkHealthCache(cache_file, probe_fn=stub_probe)
    second_map = reloaded.check_batch(["https://live.example/a", "https://dead.example/b"])
    assert second_map == first_map
    assert len(probes) == 2

    # SQLite search hides dead URLs and shields Wikipedia from negative detector logits
    ds = generate_benchmark(num_docs=80, num_queries=10, dim=64, seed=31)
    good_doc = next(d for d in ds.documents if d.archetype == "authority_good")
    corpus_dir = tmp_path / "seed_protect"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    emb_path = corpus_dir / "embeddings.fp16.npy"
    emb_mm = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float16, shape=(80, 64))
    conn = init_sqlite_db(corpus_dir / "docs.sqlite", wal_mode=True)
    try:
        rows = []
        dead_url = "https://dead-blog.example/post/0"
        wiki_url = "https://en.wikipedia.org/wiki/Black_hole"
        q_tok = " ".join(ds.queries[0].query_tokens)
        for i, doc in enumerate(ds.documents):
            emb_mm[i] = np.asarray(
                good_doc.embedding if i in (0, 1) else doc.embedding, dtype=np.float16
            )
            if i == 0:
                rows.append(
                    (
                        i,
                        "Dead Blog",
                        dead_url,
                        "dead-blog.example",
                        0.0,
                        "indie",
                        f"Dead Blog {q_tok} {good_doc.text}",
                    )
                )
            elif i == 1:
                rows.append(
                    (
                        i,
                        "Black hole",
                        wiki_url,
                        "en.wikipedia.org",
                        0.85,
                        "wikipedia",
                        f"Black hole {q_tok} {good_doc.text}",
                    )
                )
            else:
                dom = f"honest-{i}.example.org"
                rows.append((i, f"Live Note {i}", f"https://{dom}/a/{i}", dom, 0.0, "indie", doc.text))
        emb_mm.flush()
        del emb_mm
        with conn:
            conn.executemany(
                "INSERT INTO docs (doc_id, title, url, domain, authority, source, text) "
                "VALUES (?, ?, ?, ?, ?, ?, ?);",
                rows,
            )
    finally:
        conn.close()

    build_sqlite_index(corpus_dir, index_filename="index.mrd2")
    eng = MeridianSearchEngine.from_corpus_dir(corpus_dir)
    eng._custom_embedder = lambda _q: good_doc.embedding
    eng._custom_link_checker = lambda urls: {u: (u != dead_url) for u in urls}
    eng._reranker = RustEpistemicReranker(
        relevance_scorer=lambda pairs: np.array(
            [10.0 if ("Dead Blog" in txt or "Black hole" in txt) else 4.0 for _, txt in pairs],
            dtype=np.float32,
        ),
        primary_detector=lambda texts: np.array(
            [-8.0 if "Dead Blog" not in txt else 3.0 for txt in texts],
            dtype=np.float32,
        ),
        robust_detector=lambda texts: np.full(len(texts), -8.0, dtype=np.float32),
    )
    eng._warmup_state = "ready"
    try:
        res = eng.search(q_tok, top_k=5, use_ai_shield=True, verify_links=True)
        urls_out = [r["url"] for r in res["results"]]
        assert dead_url not in urls_out
        assert wiki_url in urls_out
        assert res["dead_links_hidden"] >= 1
    finally:
        eng.close()
