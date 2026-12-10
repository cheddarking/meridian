"""Offline tests for the Sharded Semantic Atlas, lazy slice loading, and seed bootstrap."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from meridian_app.engine import MeridianSearchEngine
from meridian_app.sharded_index import build_sharded_atlas_from_sqlite
from oracle1.corpus import generate_benchmark
from oracle1.rust_rank_bridge import RustEpistemicReranker
from scripts.build_seed_corpus import apply_authority_tiers, init_sqlite_db
from scripts.build_sharded_seed import bootstrap_from_seed, url_hash64


def test_sharded_atlas_build_lazy_load_search_and_bootstrap(tmp_path: Path) -> None:
    ds = generate_benchmark(num_docs=240, num_queries=15, dim=64, seed=41)
    good_doc = next(d for d in ds.documents if d.archetype == "authority_good")
    indie_doc = next(d for d in ds.documents if d.archetype == "indie_gem")
    dead_url = "https://dead-indie.example/post/dead"
    wiki_url = "https://en.wikipedia.org/wiki/Astrophysics"

    corpus_dir = tmp_path / "sharded_seed"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    emb_path = corpus_dir / "embeddings.fp16.npy"
    emb_mm = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float16, shape=(240, 64))
    conn = init_sqlite_db(corpus_dir / "docs.sqlite", wal_mode=True)
    try:
        rows = []
        q_toks = " ".join(ds.queries[0].query_tokens)
        for i, doc in enumerate(ds.documents):
            if i == 0:
                emb = good_doc.embedding
                rows.append(
                    (i, "Broken Article", dead_url, "dead-indie.example", 0.0, "indie", f"Broken {q_toks} {good_doc.text}")
                )
            elif i == 1:
                emb = good_doc.embedding
                rows.append(
                    (i, "Astrophysics", wiki_url, "en.wikipedia.org", 0.85, "wikipedia", f"Astrophysics {q_toks} {good_doc.text}")
                )
            elif i == 2:
                emb = indie_doc.embedding
                dom = "tiny-observatory.net"
                rows.append(
                    (
                        i,
                        "Backyard Telescope Notes",
                        f"https://{dom}/notes/2",
                        dom,
                        0.0,
                        "web",
                        f"Telescope {indie_doc.text}",
                    )
                )
            elif i % 3 == 0:
                emb = doc.embedding
                rows.append(
                    (i, f"Wiki Topic {i}", f"https://en.wikipedia.org/wiki/Topic_{i}", "en.wikipedia.org", 0.85, "wikipedia", f"Wiki Topic {i}. {doc.text}")
                )
            else:
                emb = doc.embedding
                dom = f"honest-site-{i}.net"
                rows.append(
                    (i, f"Web Guide {i}", f"https://{dom}/guide/{i}", dom, float(doc.authority), "web", f"Web Guide {i}. {doc.text}")
                )
            emb_mm[i] = np.asarray(emb, dtype=np.float16)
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

    # Verify bootstrap from this 240-doc corpus into a larger 320-slot target BEFORE deleting embeddings
    boot_dir = tmp_path / "boot_target"
    boot_dir.mkdir(parents=True, exist_ok=True)
    boot_mm = np.lib.format.open_memmap(
        boot_dir / "embeddings.fp16.npy", mode="w+", dtype=np.float16, shape=(320, 64)
    )
    boot_conn = init_sqlite_db(boot_dir / "docs.sqlite", wal_mode=True)
    try:
        boot_info = bootstrap_from_seed(
            seed_dir=corpus_dir,
            conn=boot_conn,
            emb_mmap=boot_mm,
            target_docs=320,
            dim=64,
        )
        assert boot_info["copied_docs"] == 240
        assert int(boot_conn.execute("SELECT COUNT(*) FROM docs;").fetchone()[0]) == 240
    finally:
        boot_conn.close()
        del boot_mm
    assert url_hash64(wiki_url) == url_hash64(wiki_url)
    assert url_hash64(wiki_url) != url_hash64(dead_url)

    # Shard corpus_dir into 4 independent MRD2 slices
    atlas = build_sharded_atlas_from_sqlite(corpus_dir, num_shards=4, default_shard_probe=2)
    assert atlas["num_docs"] == 240
    assert atlas["num_shards"] == 4
    assert atlas["bytes_per_page"] < 100.0
    assert sum(int(s["doc_count"]) for s in atlas["shards"]) == 240
    assert (corpus_dir / "atlas.json").is_file()
    assert (corpus_dir / "atlas_centroids.f32.npy").is_file()
    assert (corpus_dir / "mdl_surprisals.u8.npy").is_file()
    for s_id in range(4):
        assert (corpus_dir / "shards" / f"shard_{s_id:02d}.mrd2").is_file()

    # Remove raw embeddings to prove runtime search never reads them
    emb_path.unlink()

    def stub_embed(query: str) -> np.ndarray:
        if "telescope" in query.lower():
            return indie_doc.embedding
        return good_doc.embedding

    eng = MeridianSearchEngine.from_corpus_dir(corpus_dir)
    eng._custom_embedder = stub_embed
    eng._custom_link_checker = lambda urls: {u: (u != dead_url) for u in urls}
    eng._reranker = RustEpistemicReranker(
        relevance_scorer=lambda pairs: np.array(
            [
                10.0 if any(k in txt for k in ("Broken Article", "Astrophysics", "Telescope")) else 3.5
                for _, txt in pairs
            ],
            dtype=np.float32,
        ),
        primary_detector=lambda texts: np.array(
            [-8.0 if "Broken Article" not in txt else 3.0 for txt in texts],
            dtype=np.float32,
        ),
        robust_detector=lambda texts: np.full(len(texts), -8.0, dtype=np.float32),
    )
    eng._warmup_state = "ready"
    try:
        st0 = eng.status()
        assert st0["sharded"] is True
        assert st0["num_shards"] == 4
        assert st0["shards_loaded"] == 0

        res = eng.search(q_toks, top_k=5, use_ai_shield=True, verify_links=True)
        urls_out = [r["url"] for r in res["results"]]
        assert dead_url not in urls_out
        assert wiki_url in urls_out
        assert res["dead_links_hidden"] >= 1
        assert eng.status()["shards_loaded"] == 2

        indie_res = eng.search("backyard telescope observations", top_k=5, indie_only=True, verify_links=True)
        assert indie_res["results"]
        assert all(r["is_indie"] is True for r in indie_res["results"])

        eng.index.warmup_shards()  # type: ignore[union-attr]
        assert eng.status()["shards_loaded"] == 4

        # Verify SQLite read-only mode remains accessible directly
        ro_conn = sqlite3.connect(f"{(corpus_dir / 'docs.sqlite').as_uri()}?mode=ro", uri=True)
        assert int(ro_conn.execute("SELECT COUNT(*) FROM docs;").fetchone()[0]) == 240
        ro_conn.close()
    finally:
        eng.close()
