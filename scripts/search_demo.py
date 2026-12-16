"""Local search CLI demo powered by Rust `meridian-compress` + `meridian-rank`.

Usage:
    uv run python scripts/search_demo.py "how does photosynthesis work" --corpus data/seed_1m --rerank
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from meridian_app.engine import MeridianSearchEngine, default_corpus_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search a local Meridian corpus in plain English.")
    parser.add_argument("query", type=str, help="Search query text.")
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--swarm", type=Path, default=None, help="Optional swarm_peers.json for P2P routing.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--page", type=int, default=1, help="1-based results page number.")
    parser.add_argument(
        "--prefer-recent",
        action="store_true",
        help="Boost recently published pages and freshly crawled live hot-delta articles.",
    )
    parser.add_argument(
        "--lens",
        action="append",
        default=None,
        help="Activate one or more Trust Lens IDs (repeatable, e.g. --lens medical-evidence).",
    )
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="Generate a private cited Local AI Answer from the top verified results.",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Also run Layer-4 Engine 3 live AI anti-slop reranking (uses GPU if available).",
    )
    parser.add_argument(
        "--no-verify-links",
        action="store_true",
        help="Skip live HTTP verification of top result URLs.",
    )
    args = parser.parse_args(argv)

    corpus_dir = args.corpus if args.corpus is not None else default_corpus_dir()
    t0 = time.perf_counter()
    engine = MeridianSearchEngine.from_corpus_dir(corpus_dir, swarm_config=args.swarm)
    load_ms = (time.perf_counter() - t0) * 1000.0
    synth = None
    try:
        st = engine.status()
        res = engine.search(
            args.query,
            top_k=max(1, args.top_k),
            page=max(1, args.page),
            use_ai_shield=args.rerank,
            prefer_recent=args.prefer_recent,
            verify_links=False if args.no_verify_links else None,
            lenses=args.lens,
        )
        if args.summarize and res.get("results"):
            synth = engine.synthesize(args.query, results=res["results"])
    finally:
        engine.close()

    t = res["timings"]
    timing = (
        f"index_ready={load_ms:.1f}ms | embed={t['embed_ms']:.1f}ms "
        f"| rust_search={t['rust_search_ms']:.2f}ms"
    )
    if args.rerank:
        timing += f" | engine3_rerank={t['ai_shield_ms']:.1f}ms"
    if res.get("verify_links"):
        timing += (
            f" | link_check={t['link_check_ms']:.0f}ms "
            f"(hid {res.get('dead_links_hidden', 0)} dead)"
        )
    slice_info = f", {st['num_shards']} slices" if st.get("sharded") else ""
    if st.get("swarm_mode"):
        slice_info += (
            f", P2P swarm {st.get('swarm_peers_online', 0)}/{st.get('swarm_peers_total', 0)} peers "
            f"({st.get('onion_hops', 2)}-hop onion)"
        )
    page_num = int(res.get("page", 1))
    total_res = int(res.get("total_results", len(res["results"])))
    total_pages = int(res.get("total_pages", 1))
    approx = "" if res.get("total_results_exact") else "~"
    page_info = (
        f" | page={page_num}/{total_pages} ({approx}{total_res:,} matches)"
        if (page_num > 1 or total_res > len(res["results"]))
        else ""
    )
    print(
        f"Query: {args.query!r} | corpus={corpus_dir} ({res['total_docs']:,} pages{slice_info})"
        f"{page_info} | {timing}\n"
    )

    for item in res["results"]:
        badges: list[str] = []
        if item.get("is_fresh_delta"):
            yr = item.get("published_year")
            badges.append(f"LIVE {yr}" if yr else "LIVE")
        elif item.get("published_year"):
            badges.append(str(item["published_year"]))
        for ln in item.get("matched_lenses") or []:
            badges.append(str(ln))
        if item.get("source") == "wikipedia":
            badges.append("WIKIPEDIA")
        if item.get("is_indie"):
            badges.append("SMALL INDIE SITE")
        badge_str = f" [{', '.join(badges)}]" if badges else ""
        print(f"{item['rank']}. {item['title']} — {item['domain']}{badge_str}")
        print(f"   {item['url']}")
        print(f"   {item['snippet'][:190]}...\n")

    if synth is not None:
        print(
            f"=== Local AI Cited Answer ({synth.get('model')} | {synth.get('backend')} | "
            f"{synth.get('elapsed_ms')}ms) ==="
        )
        print(synth.get("answer", ""))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
