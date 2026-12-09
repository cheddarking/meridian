"""Offline verification tests for the Rust `meridian-compress` FFI bridge."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from oracle1 import candidate as py_candidate
from oracle1 import rust_bridge
from oracle1.corpus import generate_benchmark
from oracle1.evaluate import evaluate_dataset


def test_cross_language_mrd1_wire_compatibility() -> None:
    ds = generate_benchmark(num_docs=300, num_queries=15, dim=64, seed=11)
    crawl_docs = ds.crawl_documents()

    # 1. Python build/serialize -> Rust deserialize verifies container, rare filters & MDL parity
    py_idx = py_candidate.MeridianIndex.build(crawl_docs, dim=ds.dim)
    py_blob = py_idx.serialize()
    rs_from_py = rust_bridge.MeridianIndex.deserialize(py_blob)
    assert np.array_equal(py_idx.doc_ids, rs_from_py.doc_ids)
    assert np.allclose(py_idx.mdl_surprisals, rs_from_py.mdl_surprisals, atol=1e-5)

    # 2. Rust build/serialize -> Python container deserialize & Rust round-trip search parity
    rs_idx = rust_bridge.MeridianIndex.build(crawl_docs, dim=ds.dim)
    rs_blob = rs_idx.serialize()
    assert rs_blob[:4] == b"MRD1"
    py_from_rs = py_candidate.MeridianIndex.deserialize(rs_blob)
    assert np.array_equal(rs_idx.doc_ids, py_from_rs.doc_ids)
    assert np.allclose(rs_idx.mdl_surprisals, py_from_rs.mdl_surprisals, atol=1e-5)

    rs_expected = [rs_idx.search(q.embedding, q.query_tokens, top_k=10) for q in ds.queries[:5]]
    del rs_idx
    rs_reloaded = rust_bridge.MeridianIndex.deserialize(rs_blob)
    for q, exp in zip(ds.queries[:5], rs_expected):
        assert rs_reloaded.search(q.embedding, q.query_tokens, top_k=10) == exp


def test_rust_bridge_clears_oracle1_gates_and_deterministic() -> None:
    ds = generate_benchmark(num_docs=1500, num_queries=45, dim=256, seed=42)
    bridge_path = str(Path(rust_bridge.__file__).resolve())

    r1 = evaluate_dataset(bridge_path, ds)
    r2 = evaluate_dataset(bridge_path, ds)

    assert r1["bytes_per_page"] < 100.0
    assert r1["gates_passed"]["all_passed"] is True, r1
    assert r1["bytes_per_page"] == r2["bytes_per_page"]
    assert r1["recall_at_20"] == r2["recall_at_20"]
    assert r1["slop_rejection_rate"] == r2["slop_rejection_rate"]
    assert r1["small_site_discovery_rate"] == r2["small_site_discovery_rate"]
