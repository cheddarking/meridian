"""Local search CLI demo powered by the Rust `meridian-compress` index (+ optional Engine 3).

Usage:
    uv run python scripts/search_demo.py "how does photosynthesis work" --corpus data/real_50k
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from oracle1.corpus import CrawlDocument, load_external_benchmark
from oracle1.reranker import EpistemicReranker, RerankCandidate, RerankerConfig
from oracle1.rust_bridge import MeridianIndex

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _load_or_build_index(
    corpus_dir: Path,
) -> tuple[MeridianIndex, dict[int, CrawlDocument], str, float]:
    ds = load_external_benchmark(corpus_dir)
    crawl_docs = ds.crawl_documents()
    by_id = {d.doc_id: d for d in crawl_docs}

    cache_path = corpus_dir / ".meridian_rust_cache.mrd1"
    t0 = time.perf_counter()
    if cache_path.is_file():
        blob = cache_path.read_bytes()
        index = MeridianIndex.deserialize(blob)
    else:
        index = MeridianIndex.build(crawl_docs, dim=ds.dim)
        blob = index.serialize()
        cache_path.write_bytes(blob)
        del index
        index = MeridianIndex.deserialize(blob)
    load_ms = (time.perf_counter() - t0) * 1000.0

    manifest_path = corpus_dir / "manifest.json"
    embed_model = "Snowflake/snowflake-arctic-embed-m-v1.5"
    if manifest_path.is_file():
        manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        embed_model = str(manifest.get("embed_model", embed_model))

    return index, by_id, embed_model, load_ms


def _embed_query(query: str, model_id: str, dim: int) -> np.ndarray:
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = SentenceTransformer(
            model_id, truncate_dim=dim, device=device, local_files_only=True
        )
    except OSError:
        model = SentenceTransformer(model_id, truncate_dim=dim, device=device)

    prompt_name = "query" if "query" in getattr(model, "prompts", {}) else None
    vec = model.encode(
        [query],
        prompt_name=prompt_name,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )[0]
    return np.asarray(vec, dtype=np.float32)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search a local Meridian corpus in plain English.")
    parser.add_argument("query", type=str, help="Search query text.")
    parser.add_argument("--corpus", type=Path, default=Path("data/real_50k"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Also run Layer-4 Engine 3 live AI anti-slop reranking (uses GPU if available).",
    )
    args = parser.parse_args(argv)

    index, by_id, embed_model, load_ms = _load_or_build_index(args.corpus)
    mdl_map = {int(did): float(m) for did, m in zip(index.doc_ids, index.mdl_surprisals)}

    q_vec = _embed_query(args.query, embed_model, index.dim)
    q_tokens = _TOKEN_RE.findall(args.query.lower())

    search_k = 48 if args.rerank else max(1, args.top_k)
    t_s0 = time.perf_counter()
    ranked = index.search(q_vec, q_tokens, top_k=search_k)
    search_ms = (time.perf_counter() - t_s0) * 1000.0

    rerank_ms = 0.0
    if args.rerank and ranked:
        t_r0 = time.perf_counter()
        cands = [
            RerankCandidate(
                doc=by_id[did],
                tier1_rank=rank,
                tier1_mdl=mdl_map.get(did, 0.5),
            )
            for rank, did in enumerate(ranked[:48])
            if did in by_id
        ]
        with EpistemicReranker(RerankerConfig(top_n=48)) as reranker:
            ranked = reranker.rerank(args.query, cands, top_k=args.top_k)
        rerank_ms = (time.perf_counter() - t_r0) * 1000.0

    timing = f"index_ready={load_ms:.1f}ms | rust_search={search_ms:.2f}ms"
    if args.rerank:
        timing += f" | engine3_rerank={rerank_ms:.1f}ms"
    print(f"Query: {args.query!r} | corpus={args.corpus} ({len(by_id)} pages) | {timing}\n")

    for rank, did in enumerate(ranked[: args.top_k], start=1):
        doc = by_id[did]
        badge = " [SMALL INDIE SITE]" if doc.authority == 0.0 else ""
        snippet = " ".join(doc.text.split())[:180]
        print(f"{rank}. {doc.domain}{badge} — {doc.url}")
        print(f"   {snippet}...\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
