"""Fetch fresh web/research articles politely, mint Rust MWI1 capsules, and ingest into Meridian.

Supports live topic discovery (PubMed + arXiv + Crossref), individual HTTPS pages
respecting `robots.txt` / `noindex` via `crates/meridian-crawl`, RSS/Atom feeds, and
live encrypted replication into running `meridian-node` peer swarms.

Usage:
    uv run python scripts/crawl_fresh.py --corpus data/seed_10m --topic "ovarian cancer research" --max-docs 12
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from meridian_app.engine import MeridianSearchEngine, default_corpus_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Crawl fresh live pages or research studies into Meridian's hot-delta layer."
    )
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument(
        "--swarm",
        type=Path,
        default=None,
        help="Optional swarm_peers.json to replicate live deltas directly to online peers.",
    )
    parser.add_argument("--topic", type=str, default=None, help="Fresh topic query to fetch.")
    parser.add_argument("--url", type=str, default=None, help="Specific public URL to crawl.")
    parser.add_argument("--feed", type=str, default=None, help="RSS/Atom feed URL to ingest.")
    parser.add_argument("--max-docs", type=int, default=12)
    parser.add_argument("--pow-bits", type=int, default=12)
    args = parser.parse_args(argv)

    if not args.topic and not args.url and not args.feed:
        parser.error("Provide at least one of --topic, --url, or --feed")

    corpus_dir = args.corpus if args.corpus is not None else default_corpus_dir()
    engine = MeridianSearchEngine.from_corpus_dir(corpus_dir, swarm_config=args.swarm)
    try:
        summary = engine.crawl_fresh(
            topic=args.topic,
            url=args.url,
            feed_url=args.feed,
            max_docs=max(1, min(30, args.max_docs)),
            pow_bits=max(4, min(20, args.pow_bits)),
        )
    finally:
        engine.close()

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
