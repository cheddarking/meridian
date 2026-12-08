"""Deterministic Evaluator for Stage-0 Oracle #1 (OpenEvolve & ShinkaEvolve compatible).

Enforces:
  1. Strict label isolation (candidate only receives `CrawlDocument`).
  2. Full binary round-trip (`blob = index.serialize()` -> `bytes_per_page = len(blob) / N`
     -> discard in-memory index -> query ONLY `MeridianIndex.deserialize(blob)`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from oracle1.corpus import BenchmarkDataset, generate_benchmark, load_external_benchmark
from oracle1.reranker import EpistemicReranker, RerankCandidate, RerankerConfig


def _load_candidate_module(program_path: str | None) -> ModuleType:
    if program_path is None:
        import oracle1.candidate as mod

        return mod
    path = Path(program_path).resolve()
    spec = importlib.util.spec_from_file_location("meridian_evolved_candidate", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load candidate module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _dcg_at_k(relevances: list[int], k: int) -> float:
    score = 0.0
    for rank, rel in enumerate(relevances[:k]):
        if rel > 0:
            score += ((2 ** rel) - 1.0) / math.log2(rank + 2.0)
    return score


def _compute_combined_score(metrics: dict[str, Any]) -> float:
    bytes_pp = float(metrics["bytes_per_page"])
    recall = float(metrics["recall_at_20"])
    ndcg = float(metrics["ndcg_at_10"])
    slop_rej = float(metrics["slop_rejection_rate"])
    indie = float(metrics["small_site_discovery_rate"])

    # Smooth Pareto quality + hard penalty below Stage-0 gates
    byte_efficiency = max(0.0, min(1.0, (140.0 - bytes_pp) / 80.0))
    base = 0.30 * recall + 0.25 * slop_rej + 0.20 * indie + 0.15 * ndcg + 0.10 * byte_efficiency

    penalty = 0.0
    if bytes_pp >= 100.0:
        penalty += 0.35 + 0.01 * (bytes_pp - 100.0)
    if recall < 0.90:
        penalty += 1.5 * (0.90 - recall)
    if slop_rej < 0.95:
        penalty += 2.0 * (0.95 - slop_rej)
    if indie < 0.50:
        penalty += 0.5 * (0.50 - indie)
    return round(max(0.0, base - penalty), 6)


def evaluate_dataset(
    program_path: str | None,
    dataset: BenchmarkDataset,
    *,
    rerank: bool = False,
    rerank_top_n: int = 48,
    reranker: Any | None = None,
) -> dict[str, Any]:
    """Run build -> serialize -> deserialize -> search (+ optional Engine 3) evaluation."""
    mod = _load_candidate_module(program_path)
    crawl_docs = dataset.crawl_documents()
    crawl_by_id = {cd.doc_id: cd for cd in crawl_docs}
    doc_map = dataset.doc_by_id()

    t_build0 = time.perf_counter()
    index = mod.MeridianIndex.build(crawl_docs, dim=dataset.dim)
    blob = index.serialize()
    build_ms = (time.perf_counter() - t_build0) * 1000.0

    total_bytes = len(blob)
    bytes_per_page = total_bytes / len(crawl_docs)

    # Discard in-memory index before reconstructing strictly from serialized bytes
    del index
    reloaded = mod.MeridianIndex.deserialize(blob)

    mdl_by_id: dict[int, float] = {}
    if hasattr(reloaded, "doc_ids") and hasattr(reloaded, "mdl_surprisals"):
        mdl_by_id = {
            int(did): float(mdl_val)
            for did, mdl_val in zip(reloaded.doc_ids, reloaded.mdl_surprisals)
        }

    owns_reranker = False
    active_reranker = reranker
    if rerank and active_reranker is None:
        active_reranker = EpistemicReranker(RerankerConfig(top_n=rerank_top_n))
        owns_reranker = True

    recalls: list[float] = []
    ndcgs: list[float] = []
    recalls_by_type: dict[str, list[float]] = defaultdict(list)
    ndcgs_by_type: dict[str, list[float]] = defaultdict(list)
    slop_hits = 0
    slop_leaks_by_arch: dict[str, int] = defaultdict(int)
    total_top10_slots = 0
    indie_queries = 0
    indie_hits = 0
    latencies_ms: list[float] = []
    rerank_latencies_ms: list[float] = []
    search_k = rerank_top_n if rerank else 20

    try:
        for q in dataset.queries:
            t0 = time.perf_counter()
            ranked = reloaded.search(q.embedding, q.query_tokens, top_k=search_k)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            # Deduplicate while preserving order in case a candidate returns duplicates
            seen: set[int] = set()
            deduped: list[int] = []
            for did in ranked:
                if did in doc_map and did not in seen:
                    seen.add(did)
                    deduped.append(did)

            if rerank and active_reranker is not None:
                t_r0 = time.perf_counter()
                rerank_cands = [
                    RerankCandidate(
                        doc=crawl_by_id[did],
                        tier1_rank=rank,
                        tier1_mdl=mdl_by_id.get(did, 0.5),
                    )
                    for rank, did in enumerate(deduped[:rerank_top_n])
                ]
                q_str = " ".join(q.query_tokens) if q.query_tokens else q.text
                reranked_ids = active_reranker.rerank(q_str, rerank_cands, top_k=20)
                rerank_latencies_ms.append((time.perf_counter() - t_r0) * 1000.0)

                seen_r: set[int] = set()
                deduped_r: list[int] = []
                for did in reranked_ids:
                    if did in doc_map and did not in seen_r:
                        seen_r.add(did)
                        deduped_r.append(did)
                deduped = deduped_r

            top20 = deduped[:20]
            top10 = deduped[:10]

            # Recall@20 on primary relevant docs (relevance >= 2)
            rel_targets = {did for did, r in q.relevance.items() if r >= 2}
            if not rel_targets:
                rel_targets = {did for did, r in q.relevance.items() if r >= 1}
            denom = min(20, len(rel_targets))
            if denom > 0:
                hits = sum(1 for did in top20 if did in rel_targets)
                r_val = hits / denom
                recalls.append(r_val)
                recalls_by_type[q.query_type].append(r_val)

            # nDCG@10 across graded relevance
            ideal_rels = sorted(q.relevance.values(), reverse=True)
            idcg = _dcg_at_k(ideal_rels, 10)
            if idcg > 0.0:
                actual_rels = [q.relevance.get(did, 0) for did in top10]
                n_val = _dcg_at_k(actual_rels, 10) / idcg
                ndcgs.append(n_val)
                ndcgs_by_type[q.query_type].append(n_val)

            # Slop leakage in top 10
            total_top10_slots += len(top10)
            for did in top10:
                doc_obj = doc_map[did]
                if doc_obj.is_slop:
                    slop_hits += 1
                    slop_leaks_by_arch[doc_obj.archetype] += 1

            # Small-site zero-authority cold-start discovery rate
            if q.query_type == "cold_start_indie":
                indie_queries += 1
                found_indie = any(
                    doc_map[did].authority == 0.0 and q.relevance.get(did, 0) >= 2 for did in top10
                )
                if found_indie:
                    indie_hits += 1
    finally:
        if owns_reranker and active_reranker is not None:
            active_reranker.close()

    recall_at_20 = float(np.mean(recalls)) if recalls else 0.0
    ndcg_at_10 = float(np.mean(ndcgs)) if ndcgs else 0.0
    slop_rejection_rate = 1.0 - (slop_hits / max(total_top10_slots, 1))
    small_site_discovery_rate = (indie_hits / indie_queries) if indie_queries > 0 else 0.0
    p95_query_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    gates_passed = {
        "bytes_under_100": bool(bytes_per_page < 100.0),
        "recall_over_90": bool(recall_at_20 > 0.90),
        "slop_rejection_over_95": bool(slop_rejection_rate > 0.95),
        "small_site_discovery_over_50": bool(small_site_discovery_rate > 0.50),
    }
    gates_passed["all_passed"] = all(gates_passed.values())

    recall_at_20_by_type = {
        qt: round(float(np.mean(vals)), 4) for qt, vals in sorted(recalls_by_type.items())
    }
    ndcg_at_10_by_type = {
        qt: round(float(np.mean(vals)), 4) for qt, vals in sorted(ndcgs_by_type.items())
    }

    metrics: dict[str, Any] = {
        "num_docs": len(crawl_docs),
        "num_queries": len(dataset.queries),
        "dim": dataset.dim,
        "total_index_bytes": total_bytes,
        "bytes_per_page": round(bytes_per_page, 3),
        "recall_at_20": round(recall_at_20, 4),
        "ndcg_at_10": round(ndcg_at_10, 4),
        "slop_rejection_rate": round(slop_rejection_rate, 4),
        "small_site_discovery_rate": round(small_site_discovery_rate, 4),
        "recall_at_20_by_type": recall_at_20_by_type,
        "ndcg_at_10_by_type": ndcg_at_10_by_type,
        "slop_leaks_by_archetype": dict(sorted(slop_leaks_by_arch.items())),
        "build_ms": round(build_ms, 2),
        "p95_query_ms": round(p95_query_ms, 3),
        "gates_passed": gates_passed,
    }
    if rerank:
        p95_rerank_ms = (
            float(np.percentile(rerank_latencies_ms, 95)) if rerank_latencies_ms else 0.0
        )
        metrics["rerank_enabled"] = True
        metrics["rerank_top_n"] = rerank_top_n
        metrics["p95_rerank_ms"] = round(p95_rerank_ms, 3)
    metrics["combined_score"] = _compute_combined_score(metrics)
    return metrics


def evaluate(
    program_path: str | None = None,
    *,
    num_docs: int = 4000,
    num_queries: int = 100,
    dim: int = 256,
    seed: int = 42,
    external_path: str | None = None,
    rerank: bool = False,
    rerank_top_n: int = 48,
    reranker: Any | None = None,
) -> dict[str, Any]:
    """OpenEvolve / ShinkaEvolve entry point evaluating `program_path` on Oracle #1."""
    if external_path is not None:
        dataset = load_external_benchmark(external_path)
    else:
        dataset = generate_benchmark(
            num_docs=num_docs,
            num_queries=num_queries,
            dim=dim,
            seed=seed,
        )
    return evaluate_dataset(
        program_path,
        dataset,
        rerank=rerank,
        rerank_top_n=rerank_top_n,
        reranker=reranker,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage-0 Oracle #1 benchmark.")
    parser.add_argument("--candidate", type=str, default=None, help="Path to candidate Python file.")
    parser.add_argument("--docs", type=int, default=4000, help="Number of synthetic web pages.")
    parser.add_argument("--queries", type=int, default=100, help="Number of evaluation queries.")
    parser.add_argument("--dim", type=int, default=256, help="Embedding dimensionality.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic dataset seed.")
    parser.add_argument(
        "--external",
        type=str,
        default=None,
        help="Optional directory with docs.jsonl, embeddings.npy, queries.jsonl, query_embeddings.npy.",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Enable Engine 3 on-device live epistemic reranker over top Tier-1 candidates.",
    )
    parser.add_argument(
        "--rerank-top-n",
        type=int,
        default=48,
        help="Number of Tier-1 candidates inspected by Engine 3 when --rerank is set.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    result = evaluate(
        program_path=args.candidate,
        num_docs=args.docs,
        num_queries=args.queries,
        dim=args.dim,
        seed=args.seed,
        external_path=args.external,
        rerank=args.rerank,
        rerank_top_n=args.rerank_top_n,
    )

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        g = result["gates_passed"]
        rerank_note = (
            f" | rerank_p95={result['p95_rerank_ms']:.3f}ms" if args.rerank else ""
        )
        print(
            f"Oracle #1 | docs={result['num_docs']} queries={result['num_queries']} | "
            f"bytes/page={result['bytes_per_page']} | Recall@20={result['recall_at_20']:.4f} | "
            f"nDCG@10={result['ndcg_at_10']:.4f} | SlopRej={result['slop_rejection_rate']:.4f} | "
            f"IndieDisc={result['small_site_discovery_rate']:.4f} | "
            f"p95={result['p95_query_ms']:.3f}ms{rerank_note} | "
            f"score={result['combined_score']} | all_passed={g['all_passed']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
