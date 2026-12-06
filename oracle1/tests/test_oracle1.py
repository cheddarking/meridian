"""Tests for Stage-0 Oracle #1: isolation, round-trip serialization, and gate integrity."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

from oracle1.candidate import MeridianIndex
from oracle1.corpus import CrawlDocument, generate_benchmark
from oracle1.evaluate import evaluate, evaluate_dataset


def test_deterministic_generation_and_label_isolation() -> None:
    ds1 = generate_benchmark(num_docs=200, num_queries=20, dim=128, seed=7)
    ds2 = generate_benchmark(num_docs=200, num_queries=20, dim=128, seed=7)

    assert len(ds1.documents) == 200
    assert len(ds1.queries) == 20
    assert [d.text for d in ds1.documents] == [d.text for d in ds2.documents]
    assert [d.archetype for d in ds1.documents] == [d.archetype for d in ds2.documents]

    crawl_field_names = {f.name for f in fields(CrawlDocument)}
    assert crawl_field_names == {"doc_id", "url", "domain", "authority", "text", "embedding"}
    for crawl_doc in ds1.crawl_documents():
        assert not hasattr(crawl_doc, "archetype")
        assert not hasattr(crawl_doc, "is_slop")
        assert not hasattr(crawl_doc, "rare_tokens")


def test_serialize_deserialize_round_trip_identity() -> None:
    ds = generate_benchmark(num_docs=300, num_queries=24, dim=128, seed=11)
    crawl_docs = ds.crawl_documents()

    idx = MeridianIndex.build(crawl_docs, dim=128)
    blob = idx.serialize()
    bytes_per_page = len(blob) / len(crawl_docs)
    assert bytes_per_page < 100.0

    reloaded = MeridianIndex.deserialize(blob)
    assert reloaded.dim == idx.dim
    assert len(reloaded.doc_ids) == len(crawl_docs)
    assert reloaded.domains == idx.domains
    assert reloaded.url_paths == idx.url_paths

    for q in ds.queries[:8]:
        r1 = idx.search(q.embedding, q.query_tokens, top_k=20)
        r2 = reloaded.search(q.embedding, q.query_tokens, top_k=20)
        assert r1 == r2
        assert len(r2) == len(set(r2))


def test_evaluate_oracle_runs_cleanly_on_candidate_path() -> None:
    candidate_file = Path(__file__).resolve().parents[1] / "candidate.py"
    metrics = evaluate(
        program_path=str(candidate_file),
        num_docs=600,
        num_queries=40,
        dim=256,
        seed=42,
    )

    assert metrics["num_docs"] == 600
    assert metrics["num_queries"] == 40
    assert 0.0 < metrics["bytes_per_page"] < 100.0
    assert 0.0 <= metrics["recall_at_20"] <= 1.0
    assert 0.0 <= metrics["ndcg_at_10"] <= 1.0
    assert 0.0 <= metrics["slop_rejection_rate"] <= 1.0
    assert 0.0 <= metrics["small_site_discovery_rate"] <= 1.0
    assert metrics["p95_query_ms"] >= 0.0
    assert set(metrics["recall_at_20_by_type"].keys()) == {
        "cold_start_indie",
        "conceptual",
        "rare_exact",
    }
    assert set(metrics["ndcg_at_10_by_type"].keys()) == {
        "cold_start_indie",
        "conceptual",
        "rare_exact",
    }
    assert isinstance(metrics["slop_leaks_by_archetype"], dict)


def test_external_benchmark_loader_compatibility(tmp_path: Path) -> None:
    import json

    import numpy as np

    from oracle1.corpus import load_external_benchmark

    ds = generate_benchmark(num_docs=80, num_queries=12, dim=64, seed=5)
    with (tmp_path / "docs.jsonl").open("w", encoding="utf-8") as fh:
        for d in ds.documents:
            fh.write(
                json.dumps(
                    {
                        "doc_id": d.doc_id,
                        "url": d.url,
                        "domain": d.domain,
                        "authority": d.authority,
                        "text": d.text,
                        "archetype": d.archetype,
                        "is_slop": d.is_slop,
                        "topic_id": d.topic_id,
                        "rare_tokens": list(d.rare_tokens),
                    }
                )
                + "\n"
            )
    np.save(tmp_path / "embeddings.npy", np.vstack([d.embedding for d in ds.documents]))

    with (tmp_path / "queries.jsonl").open("w", encoding="utf-8") as fh:
        for q in ds.queries:
            fh.write(
                json.dumps(
                    {
                        "query_id": q.query_id,
                        "query_type": q.query_type,
                        "text": q.text,
                        "query_tokens": list(q.query_tokens),
                        "relevance": {str(k): v for k, v in q.relevance.items()},
                    }
                )
                + "\n"
            )
    np.save(tmp_path / "query_embeddings.npy", np.vstack([q.embedding for q in ds.queries]))

    loaded = load_external_benchmark(tmp_path)
    metrics = evaluate_dataset(None, loaded)
    assert metrics["num_docs"] == 80
    assert metrics["num_queries"] == 12
