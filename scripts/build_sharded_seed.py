"""Build a disk-safe, sharded 10,000,000-page Epoch-0 Seed Atlas (`data/seed_10m`).

Supports full 41-shard English Wikipedia + 150-shard mid-2025 HTTPS FineWeb-Edu,
reuses an existing 1M corpus via `--seed-from`, automatically cleans temporary Parquet
downloads after reading each shard (`--cleanup-downloads`), and builds K independent
MRD2 slices coordinated by a Tier-0B Semantic Atlas (`atlas.json`).

Usage:
    uv run python scripts/build_sharded_seed.py --output data/seed_10m --seed-from data/seed_1m
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from meridian_app.sharded_index import build_sharded_atlas_from_sqlite

try:
    from scripts.build_seed_corpus import (
        _WEB_DUMP_ID,
        _flush_chunk,
        _format_eta,
        _load_embedder,
        _save_progress,
        apply_authority_tiers,
        extract_domain,
        extract_web_title,
        init_sqlite_db,
        is_clean_modern_web_url,
        sanitize_single_line,
        should_keep_wikipedia_article,
        truncate_passage,
    )
except ModuleNotFoundError:
    from build_seed_corpus import (
        _WEB_DUMP_ID,
        _flush_chunk,
        _format_eta,
        _load_embedder,
        _save_progress,
        apply_authority_tiers,
        extract_domain,
        extract_web_title,
        init_sqlite_db,
        is_clean_modern_web_url,
        sanitize_single_line,
        should_keep_wikipedia_article,
        truncate_passage,
    )

_ALL_WIKI_SHARDS: tuple[str, ...] = tuple(
    f"20231101.en/train-{i:05d}-of-00041.parquet" for i in range(41)
)

_ALL_2025_FINEWEB_SHARDS: tuple[str, ...] = tuple(
    [f"data/CC-MAIN-2025-26/000_{i:05d}.parquet" for i in range(50)]
    + [f"data/CC-MAIN-2025-21/000_{i:05d}.parquet" for i in range(50)]
    + [f"data/CC-MAIN-2025-18/000_{i:05d}.parquet" for i in range(50)]
)


def url_hash64(url: str) -> int:
    """Compact 64-bit URL fingerprint for low-memory 10M deduplication."""
    return int.from_bytes(hashlib.blake2b(url.encode("utf-8"), digest_size=8).digest(), "little")


def _iter_parquet_batches_managed(
    repo_id: str,
    filename: str,
    columns: list[str],
    *,
    dl_tmp_dir: Path,
    cleanup_downloads: bool,
    batch_rows: int = 2048,
):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    cached = try_to_load_from_cache(repo_id=repo_id, filename=filename, repo_type="dataset")
    if isinstance(cached, str) and Path(cached).is_file():
        pf = pq.ParquetFile(cached)
        try:
            yield from pf.iter_batches(batch_size=batch_rows, columns=columns)
        finally:
            del pf
        return

    shutil.rmtree(dl_tmp_dir, ignore_errors=True)
    dl_tmp_dir.mkdir(parents=True, exist_ok=True)
    pf: pq.ParquetFile | None = None
    try:
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            cache_dir=str(dl_tmp_dir),
        )
        pf = pq.ParquetFile(local_path)
        yield from pf.iter_batches(batch_size=batch_rows, columns=columns)
    finally:
        if pf is not None:
            del pf
        if cleanup_downloads:
            shutil.rmtree(dl_tmp_dir, ignore_errors=True)


def bootstrap_from_seed(
    *,
    seed_dir: Path,
    conn: sqlite3.Connection,
    emb_mmap: np.memmap,
    target_docs: int,
    dim: int,
) -> dict[str, Any]:
    """Copy verified rows and fp16 embeddings from `seed_dir` without re-embedding."""
    s_dir = Path(seed_dir)
    seed_db = s_dir / "docs.sqlite"
    seed_emb = s_dir / "embeddings.fp16.npy"
    if not seed_db.is_file() or not seed_emb.is_file():
        raise FileNotFoundError(f"Expected docs.sqlite and embeddings.fp16.npy in {s_dir}")

    seed_mm = np.load(seed_emb, mmap_mode="r")
    if int(seed_mm.shape[1]) != dim:
        raise ValueError(f"Seed dim {seed_mm.shape[1]} != target dim {dim}")

    conn.execute("ATTACH DATABASE ? AS seed_db;", (str(seed_db.resolve()),))
    try:
        row_cnt, min_id, max_id = conn.execute(
            "SELECT COUNT(*), COALESCE(MIN(doc_id), 0), COALESCE(MAX(doc_id), -1) "
            "FROM seed_db.docs;"
        ).fetchone()
        copy_n = min(int(row_cnt), int(target_docs))
        if copy_n > 0 and (int(min_id) != 0 or int(max_id) != int(row_cnt) - 1):
            raise ValueError("Seed docs.sqlite doc_id values must be contiguous 0..n-1")
        if int(seed_mm.shape[0]) < copy_n:
            raise ValueError("Seed embeddings.fp16.npy shorter than seed docs.sqlite")

        with conn:
            conn.execute(
                """
                INSERT INTO main.docs (doc_id, title, url, domain, authority, source, text)
                SELECT doc_id, title, url, domain, authority, source, text
                  FROM seed_db.docs
                 WHERE doc_id < ?
                 ORDER BY doc_id;
                """,
                (copy_n,),
            )
    finally:
        conn.execute("DETACH DATABASE seed_db;")

    for st in range(0, copy_n, 50_000):
        en = min(copy_n, st + 50_000)
        emb_mmap[st:en] = seed_mm[st:en]
    emb_mmap.flush()
    del seed_mm

    inherited_web_shards: list[str] = []
    seed_prog_path = s_dir / "progress.json"
    if seed_prog_path.is_file():
        sp = json.loads(seed_prog_path.read_text(encoding="utf-8"))
        if isinstance(sp, dict) and str(sp.get("web_dump", "")) == _WEB_DUMP_ID:
            inherited_web_shards = [str(x) for x in (sp.get("completed_web_shards") or [])]

    return {
        "copied_docs": copy_n,
        "completed_web_shards": inherited_web_shards,
    }


def build_sharded_seed(
    *,
    output_dir: Path,
    seed_from: Path | None = None,
    target_docs: int = 10_000_000,
    num_shards: int = 16,
    shard_probe: int = 3,
    wiki_ratio: float = 0.25,
    chunk_size: int = 25_000,
    batch_size: int = 512,
    dim: int = 256,
    embed_model: str = "Snowflake/snowflake-arctic-embed-m-v1.5",
    min_fineweb_score: float = 3.3,
    max_per_domain: int = 400,
    cleanup_downloads: bool = True,
    shard_only: bool = False,
) -> dict[str, Any]:
    """Build or bootstrap and compress a K-slice Epoch-0 Semantic Atlas."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if shard_only:
        manifest_path = out_dir / "manifest.json"
        web_dump = _WEB_DUMP_ID
        if manifest_path.is_file():
            old_m = json.loads(manifest_path.read_text(encoding="utf-8"))
            web_dump = str(old_m.get("web_dump", web_dump))
            embed_model = str(old_m.get("embed_model", embed_model))
        atlas = build_sharded_atlas_from_sqlite(
            out_dir,
            num_shards=num_shards,
            default_shard_probe=shard_probe,
            embed_model=embed_model,
            web_dump=web_dump,
        )
        print(json.dumps(atlas, indent=2), flush=True)
        return atlas

    if target_docs <= 0:
        raise ValueError("--docs must be positive")
    wiki_target = min(target_docs, max(0, int(round(target_docs * wiki_ratio))))

    db_path = out_dir / "docs.sqlite"
    emb_path = out_dir / "embeddings.fp16.npy"
    progress_path = out_dir / "progress.json"
    dl_tmp_dir = out_dir / ".dl_tmp"

    conn = init_sqlite_db(db_path, wal_mode=True)
    try:
        existing_docs = int(conn.execute("SELECT COUNT(*) FROM docs;").fetchone()[0])
        if existing_docs > 0 and emb_path.is_file():
            emb_mmap = np.lib.format.open_memmap(emb_path, mode="r+")
            if emb_mmap.shape != (target_docs, dim):
                raise ValueError(
                    f"Existing {emb_path} has shape {emb_mmap.shape}, expected {(target_docs, dim)}"
                )
        else:
            emb_mmap = np.lib.format.open_memmap(
                emb_path, mode="w+", dtype=np.float16, shape=(target_docs, dim)
            )

        progress: dict[str, Any] = {
            "target_docs": target_docs,
            "wiki_target": wiki_target,
            "completed_wiki_shards": [],
            "completed_web_shards": [],
            "web_dump": _WEB_DUMP_ID,
            "phase": "download",
        }
        if progress_path.is_file():
            loaded_p = json.loads(progress_path.read_text(encoding="utf-8"))
            if isinstance(loaded_p, dict):
                progress.update(loaded_p)

        if existing_docs == 0 and seed_from is not None:
            print(f"[bootstrap] copying docs + embeddings from {seed_from}...", flush=True)
            boot = bootstrap_from_seed(
                seed_dir=seed_from,
                conn=conn,
                emb_mmap=emb_mmap,
                target_docs=target_docs,
                dim=dim,
            )
            progress["completed_web_shards"] = boot["completed_web_shards"]
            existing_docs = boot["copied_docs"]
            progress["written_total"] = existing_docs
            _save_progress(progress_path, progress)
            print(
                f"[bootstrap] reused {existing_docs:,} docs cleanly "
                f"(skipping {len(boot['completed_web_shards'])} finished web shards).",
                flush=True,
            )

        wiki_written = int(
            conn.execute("SELECT COUNT(*) FROM docs WHERE source = 'wikipedia';").fetchone()[0]
        )
        web_written = existing_docs - wiki_written
        progress["wiki_written"] = wiki_written
        progress["web_written"] = web_written
        progress["written_total"] = existing_docs

        seen_hashes: set[int] = set()
        domain_counts: Counter[str] = Counter()
        if existing_docs > 0:
            for u, dom, src in conn.execute("SELECT url, domain, source FROM docs;"):
                seen_hashes.add(url_hash64(str(u)))
                if str(src) != "wikipedia":
                    domain_counts[str(dom)] += 1

        if existing_docs >= target_docs:
            print(
                f"Resuming with {existing_docs:,}/{target_docs:,} docs already embedded.",
                flush=True,
            )
            model = None
        else:
            print(
                f"Starting sharded build into {out_dir}: target={target_docs:,} "
                f"(wiki_target={wiki_target:,}), already_done={existing_docs:,}, shards={num_shards}",
                flush=True,
            )
            model = _load_embedder(embed_model, dim)

        next_doc_id = existing_docs
        pending: list[tuple[str, str, str, float, str, str]] = []
        run_start = time.perf_counter()
        docs_this_run = 0

        def commit_pending(source_kind: str) -> None:
            nonlocal next_doc_id, wiki_written, web_written, docs_this_run
            if not pending or model is None:
                return
            cnt = len(pending)
            next_doc_id = _flush_chunk(
                conn=conn,
                emb_mmap=emb_mmap,
                model=model,
                pending=pending,
                next_doc_id=next_doc_id,
                batch_size=batch_size,
            )
            docs_this_run += cnt
            if source_kind == "wikipedia":
                wiki_written += cnt
            else:
                web_written += cnt
            progress["wiki_written"] = wiki_written
            progress["web_written"] = web_written
            progress["written_total"] = next_doc_id
            _save_progress(progress_path, progress)

            elapsed = max(0.01, time.perf_counter() - run_start)
            rate = docs_this_run / elapsed
            pct = (100.0 * next_doc_id) / max(1, target_docs)
            eta = _format_eta(docs_this_run, max(1, target_docs - existing_docs), elapsed)
            print(
                f"[chunk] {next_doc_id:,} / {target_docs:,} ({pct:.1f}%) "
                f"| wiki={wiki_written:,} | web={web_written:,} "
                f"| rate={rate:.1f} docs/s | ETA {eta}",
                flush=True,
            )

        # Phase 1: Full 41-shard English Wikipedia up to wiki_target
        if wiki_written < wiki_target and next_doc_id < target_docs:
            completed_wiki = set(progress.get("completed_wiki_shards") or [])
            for shard_name in _ALL_WIKI_SHARDS:
                if wiki_written + len(pending) >= wiki_target or next_doc_id + len(pending) >= target_docs:
                    break
                if shard_name in completed_wiki:
                    continue
                print(f"[wiki] streaming {shard_name}...", flush=True)
                exhausted = True
                for batch in _iter_parquet_batches_managed(
                    "wikimedia/wikipedia",
                    shard_name,
                    ["title", "url", "text"],
                    dl_tmp_dir=dl_tmp_dir,
                    cleanup_downloads=cleanup_downloads,
                ):
                    if wiki_written + len(pending) >= wiki_target or next_doc_id + len(pending) >= target_docs:
                        exhausted = False
                        break
                    data = batch.to_pydict()
                    for title_raw, url_raw, text_raw in zip(
                        data["title"], data["url"], data["text"]
                    ):
                        if wiki_written + len(pending) >= wiki_target or next_doc_id + len(pending) >= target_docs:
                            exhausted = False
                            break
                        title = sanitize_single_line(str(title_raw or ""))
                        url = sanitize_single_line(str(url_raw or ""))
                        if not url:
                            continue
                        uh = url_hash64(url)
                        if uh in seen_hashes:
                            continue
                        raw_text = str(text_raw or "")
                        if not should_keep_wikipedia_article(title, raw_text):
                            continue
                        passage = truncate_passage(raw_text, 1200)
                        if len(passage) < 400:
                            continue
                        seen_hashes.add(uh)
                        pending.append((title, url, "en.wikipedia.org", 0.85, "wikipedia", passage))
                        if len(pending) >= chunk_size:
                            commit_pending("wikipedia")

                if exhausted:
                    completed_wiki.add(shard_name)
                    progress["completed_wiki_shards"] = sorted(completed_wiki)
                    _save_progress(progress_path, progress)

            commit_pending("wikipedia")

        # Phase 2: Fresh mid-2025 HTTPS FineWeb-Edu fills ALL remaining slots up to target_docs
        if next_doc_id < target_docs:
            completed_web = set(progress.get("completed_web_shards") or [])
            for shard_name in _ALL_2025_FINEWEB_SHARDS:
                if next_doc_id + len(pending) >= target_docs:
                    break
                if shard_name in completed_web:
                    continue
                print(f"[web] streaming {shard_name}...", flush=True)
                exhausted = True
                for batch in _iter_parquet_batches_managed(
                    "HuggingFaceFW/fineweb-edu",
                    shard_name,
                    ["url", "text", "score"],
                    dl_tmp_dir=dl_tmp_dir,
                    cleanup_downloads=cleanup_downloads,
                ):
                    if next_doc_id + len(pending) >= target_docs:
                        exhausted = False
                        break
                    data = batch.to_pydict()
                    for url_raw, text_raw, score_raw in zip(
                        data["url"], data["text"], data["score"]
                    ):
                        if next_doc_id + len(pending) >= target_docs:
                            exhausted = False
                            break
                        if float(score_raw or 0.0) < min_fineweb_score:
                            continue
                        url = sanitize_single_line(str(url_raw or ""))
                        if not url:
                            continue
                        uh = url_hash64(url)
                        if uh in seen_hashes:
                            continue
                        dom = extract_domain(url)
                        if dom is None or not is_clean_modern_web_url(url, dom):
                            continue
                        if domain_counts[dom] >= max_per_domain:
                            continue
                        raw_text = str(text_raw or "")
                        if len(raw_text.strip()) < 600:
                            continue
                        passage = truncate_passage(raw_text, 1200)
                        if len(passage) < 400:
                            continue
                        title = extract_web_title(raw_text, url, dom)
                        seen_hashes.add(uh)
                        domain_counts[dom] += 1
                        pending.append((title, url, dom, 0.45, "web", passage))
                        if len(pending) >= chunk_size:
                            commit_pending("web")

                if exhausted:
                    completed_web.add(shard_name)
                    progress["completed_web_shards"] = sorted(completed_web)
                    _save_progress(progress_path, progress)

            commit_pending("web")

        shutil.rmtree(dl_tmp_dir, ignore_errors=True)
        if model is not None:
            del model
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

        # Phase 3: Global authority classification across web domains
        progress["phase"] = "authority"
        _save_progress(progress_path, progress)
        print("[authority] classifying domain authority & small indie sites...", flush=True)
        src_counts = apply_authority_tiers(conn)
        print(f"[authority] source breakdown: {src_counts}", flush=True)
    finally:
        emb_mmap.flush()
        conn.close()

    # Phase 4: Build K independent MRD2 slices + Tier-0B Semantic Atlas
    progress["phase"] = "shard_atlas"
    _save_progress(progress_path, progress)
    print(f"[atlas] building {num_shards}-slice Tier-0B Semantic Atlas...", flush=True)
    atlas = build_sharded_atlas_from_sqlite(
        out_dir,
        num_shards=num_shards,
        default_shard_probe=shard_probe,
        embed_model=embed_model,
        web_dump=_WEB_DUMP_ID,
    )
    progress["phase"] = "done"
    _save_progress(progress_path, progress)
    print(f"[done] {json.dumps(atlas, indent=2)}", flush=True)
    return atlas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a sharded 10M-page Wikipedia + mid-2025 HTTPS Epoch-0 Seed Atlas."
    )
    parser.add_argument("--output", type=Path, default=Path("data/seed_10m"))
    parser.add_argument("--seed-from", type=Path, default=None)
    parser.add_argument("--docs", type=int, default=10_000_000)
    parser.add_argument("--num-shards", type=int, default=16)
    parser.add_argument("--shard-probe", type=int, default=3)
    parser.add_argument("--wiki-ratio", type=float, default=0.25)
    parser.add_argument("--chunk-size", type=int, default=25_000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--embed-model", type=str, default="Snowflake/snowflake-arctic-embed-m-v1.5")
    parser.add_argument("--min-fineweb-score", type=float, default=3.3)
    parser.add_argument("--max-per-domain", type=int, default=400)
    parser.add_argument(
        "--cleanup-downloads",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Delete temporary Parquet shard downloads right after processing each file.",
    )
    parser.add_argument(
        "--shard-only",
        action="store_true",
        help="Build Tier-0B Atlas + shards/*.mrd2 from existing docs.sqlite + embeddings.fp16.npy.",
    )
    args = parser.parse_args(argv)

    build_sharded_seed(
        output_dir=args.output,
        seed_from=args.seed_from,
        target_docs=args.docs,
        num_shards=args.num_shards,
        shard_probe=args.shard_probe,
        wiki_ratio=args.wiki_ratio,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        dim=args.dim,
        embed_model=args.embed_model,
        min_fineweb_score=args.min_fineweb_score,
        max_per_domain=args.max_per_domain,
        cleanup_downloads=args.cleanup_downloads,
        shard_only=args.shard_only,
    )
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
