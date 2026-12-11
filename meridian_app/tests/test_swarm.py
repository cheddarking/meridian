"""Offline multi-process P2P swarm, 2-hop onion routing, and chaos failover tests."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import numpy as np

from meridian_app.engine import MeridianSearchEngine
from meridian_app.server import create_server
from meridian_app.sharded_index import build_sharded_atlas_from_sqlite
from meridian_app.swarm_index import SwarmMeridianIndex
from oracle1.corpus import generate_benchmark
from oracle1.rust_rank_bridge import RustEpistemicReranker
from scripts.build_seed_corpus import apply_authority_tiers, init_sqlite_db
from scripts.run_local_swarm import shutdown_swarm_procs, spawn_local_swarm


def test_multi_process_p2p_swarm_search_http_and_chaos_failover(tmp_path: Path) -> None:
    ds = generate_benchmark(num_docs=160, num_queries=10, dim=64, seed=53)
    good_doc = next(d for d in ds.documents if d.archetype == "authority_good")

    corpus_dir = tmp_path / "swarm_corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    emb_path = corpus_dir / "embeddings.fp16.npy"
    emb_mm = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float16, shape=(160, 64))
    conn = init_sqlite_db(corpus_dir / "docs.sqlite", wal_mode=True)
    try:
        rows = []
        for i, doc in enumerate(ds.documents):
            emb_mm[i] = np.asarray(good_doc.embedding if i < 20 else doc.embedding, dtype=np.float16)
            dom = "en.wikipedia.org" if i % 4 == 0 else f"p2p-site-{i}.net"
            src = "wikipedia" if i % 4 == 0 else "web"
            auth = 0.85 if src == "wikipedia" else 0.0
            rows.append(
                (i, f"Swarm Article {i}", f"https://{dom}/a/{i}", dom, auth, src, doc.text)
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

    atlas = build_sharded_atlas_from_sqlite(corpus_dir, num_shards=4, default_shard_probe=2)
    assert atlas["num_shards"] == 4
    emb_path.unlink()

    # Delete local shard blobs AFTER launching nodes? No — prove SwarmMeridianIndex only needs
    # atlas.json + centroids + mdl + swarm_peers.json by keeping shards strictly for meridian-node!
    procs, live_peers, cfg_path = spawn_local_swarm(
        corpus_dir=corpus_dir,
        nodes=4,
        replicas=2,
        base_port=0,
        mix_jitter_ms=0,
        config_out=corpus_dir / "swarm_peers.json",
    )
    assert len(procs) == 4
    assert len(live_peers) == 4

    eng = MeridianSearchEngine.from_corpus_dir(corpus_dir, swarm_config=cfg_path)
    eng._custom_embedder = lambda _q: good_doc.embedding
    eng._custom_link_checker = lambda urls: {u: True for u in urls}
    eng._reranker = RustEpistemicReranker(
        relevance_scorer=lambda pairs: np.full(len(pairs), 5.0, dtype=np.float32),
        primary_detector=lambda texts: np.full(len(texts), 3.0, dtype=np.float32),
        robust_detector=lambda texts: np.full(len(texts), 2.0, dtype=np.float32),
    )
    eng._warmup_state = "ready"

    try:
        assert isinstance(eng.index, SwarmMeridianIndex)
        probed = eng.index.probe_peers()
        assert len(probed) == 4
        assert all(info["online"] and info["shards_loaded"] >= 1 for info in probed.values())

        st = eng.status()
        assert st["swarm_mode"] is True
        assert st["swarm_peers_total"] == 4
        assert st["swarm_peers_online"] == 4
        assert st["swarm_replicas"] == 2

        q_text = " ".join(ds.queries[0].query_tokens)
        p1 = eng.search(q_text, page=1, per_page=5, use_ai_shield=True, verify_links=True)
        p2 = eng.search(q_text, page=2, per_page=5, use_ai_shield=True, verify_links=True)
        assert [r["rank"] for r in p1["results"]] == [1, 2, 3, 4, 5]
        assert [r["rank"] for r in p2["results"]] == [6, 7, 8, 9, 10]
        assert len({r["doc_id"] for r in p1["results"] + p2["results"]}) == 10
        assert p1["swarm"]["enabled"] is True
        assert p1["swarm"]["onion_hops"] == 2
        assert p1["swarm"]["decoy_circuits"] == 1

        # HTTP /api/status, /api/search, and XSS-safe HTML render cleanly in swarm mode
        server = create_server(eng, host="127.0.0.1", port=0)
        _, port = server.server_address
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"{base}/") as resp:
                html = resp.read().decode("utf-8")
                assert "P2P Swarm" in html
                assert "innerHTML" not in html
            with urllib.request.urlopen(f"{base}/api/status") as resp:
                http_st = json.loads(resp.read().decode("utf-8"))
                assert http_st["swarm_mode"] is True
            req = urllib.request.Request(
                f"{base}/api/search",
                data=json.dumps({"query": q_text, "page": 1, "per_page": 5}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                http_res = json.loads(resp.read().decode("utf-8"))
                assert http_res["swarm"]["enabled"] is True
                assert len(http_res["results"]) == 5
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

        # Chaos failover: find primary replica for top matching shard and kill that OS process!
        sims = eng.index.centroids @ good_doc.embedding
        top_shard = int(np.argmax(sims))
        victim_pid = eng.index._shard_replicas[top_shard][0]
        victim_idx = next(i for i, p in enumerate(live_peers) if p.peer_id == victim_pid)
        victim_proc = procs[victim_idx]
        if victim_proc.stdin is not None:
            victim_proc.stdin.close()
        victim_proc.terminate()
        victim_proc.wait(timeout=3.0)

        failover_res = eng.search(
            "chaos failover verification query",
            page=1,
            per_page=5,
            use_ai_shield=True,
            verify_links=True,
        )
        assert len(failover_res["results"]) == 5
        assert failover_res["swarm"]["failovers"] >= 1
        assert eng.index.failovers_recovered >= 1

        after_probe = eng.index.probe_peers()
        assert after_probe[victim_pid]["online"] is False
        assert sum(1 for info in after_probe.values() if info["online"]) == 3
    finally:
        eng.close()
        shutdown_swarm_procs(procs)
