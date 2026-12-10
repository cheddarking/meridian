"""Build a clean 1,000,000-page Epoch-0 Seed Index (Wikipedia + real FineWeb-Edu).

Downloads Parquet shards via `huggingface_hub` and reads via `pyarrow.parquet`,
extracts clean article titles and passages with zero injected synthetic spam,
encodes 256-d fp16 GPU embeddings in resumable checkpoints into `docs.sqlite`
and `embeddings.fp16.npy`, and compresses everything into `index.mrd2`.

Usage:
    uv run python scripts/build_seed_corpus.py --output data/seed_1m --docs 1000000
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import numpy as np

from oracle1.rust_bridge import MeridianIndex

_WIKI_CLASSIC_SHARDS: tuple[str, ...] = (
    "20231101.en/train-00000-of-00041.parquet",
    "20231101.en/train-00001-of-00041.parquet",
    "20231101.en/train-00002-of-00041.parquet",
    "20231101.en/train-00003-of-00041.parquet",
    "20231101.en/train-00004-of-00041.parquet",
    "20231101.en/train-00005-of-00041.parquet",
    "20231101.en/train-00006-of-00041.parquet",
    "20231101.en/train-00007-of-00041.parquet",
)

_WIKI_MODERN_SHARDS: tuple[str, ...] = (
    "20231101.en/train-00010-of-00041.parquet",
    "20231101.en/train-00020-of-00041.parquet",
    "20231101.en/train-00030-of-00041.parquet",
    "20231101.en/train-00039-of-00041.parquet",
)

_WEB_DUMP_ID = "CC-MAIN-2025-26"

_FINEWEB_SHARDS: tuple[str, ...] = tuple(
    [f"data/CC-MAIN-2025-26/000_{i:05d}.parquet" for i in range(15)]
    + [f"data/CC-MAIN-2025-21/000_{i:05d}.parquet" for i in range(5)]
)

_LOW_TRUST_TLDS: tuple[str, ...] = (
    ".info",
    ".biz",
    ".xyz",
    ".top",
    ".click",
    ".loan",
    ".ru",
    ".tk",
    ".ml",
    ".ga",
    ".cf",
    ".gq",
    ".pw",
)

_LEGACY_HOST_DOMAINS: frozenset[str] = frozenset(
    {
        "blogspot.com",
        "tumblr.com",
        "wordpress.com",
        "wikia.com",
        "fandom.com",
        "weebly.com",
        "wixsite.com",
    }
)

_BAD_PATH_SEGMENTS: tuple[str, ...] = (
    "/tag/",
    "/tags/",
    "/category/",
    "/categories/",
    "/author/",
    "/page/",
    "/search/",
    "/archive/",
    "/forum/",
    "/thread/",
    "/wp-content/",
)

_BAD_PATH_SUFFIXES: tuple[str, ...] = (".aspx", ".asp", ".cfm", ".cgi", ".jsp")

_BAD_QUERY_MARKERS: tuple[str, ...] = (
    "page_id=",
    "quicktabs",
    "utm_",
    "replytocom=",
    "sessionid=",
)

_WIKI_SKIP_PREFIXES: tuple[str, ...] = (
    "list of ",
    "index of ",
    "timeline of ",
    "outline of ",
    "category:",
    "template:",
    "portal:",
    "wikipedia:",
)

_WIKI_BLOCKED_DOMAINS: frozenset[str] = frozenset(
    {
        "wikipedia.org",
        "wikimedia.org",
        "wiktionary.org",
        "wikiquote.org",
        "wikibooks.org",
        "wikiversity.org",
        "wikivoyage.org",
        "wikidata.org",
    }
)

_INSTITUTIONAL_SUFFIXES: tuple[str, ...] = (
    ".edu",
    ".gov",
    ".ac.uk",
    ".edu.au",
    ".gov.uk",
    ".org",
)

_INSTITUTIONAL_DOMAINS: frozenset[str] = frozenset(
    {
        "wikipedia.org",
        "wikimedia.org",
        "britannica.com",
        "nature.com",
        "sciencedirect.com",
        "springer.com",
        "wiley.com",
        "bbc.co.uk",
        "bbc.com",
        "nytimes.com",
        "theguardian.com",
        "scientificamerican.com",
        "nationalgeographic.com",
        "stanford.edu",
        "mit.edu",
        "harvard.edu",
        "nih.gov",
        "nasa.gov",
        "arxiv.org",
    }
)

_MEGA_PLATFORMS: frozenset[str] = frozenset(
    {
        "youtube.com",
        "youtu.be",
        "reddit.com",
        "facebook.com",
        "twitter.com",
        "x.com",
        "quora.com",
        "pinterest.com",
        "linkedin.com",
        "instagram.com",
        "tiktok.com",
        "amazon.com",
        "ebay.com",
        "fandom.com",
        "wikia.com",
        "slideshare.net",
        "scribd.com",
        "medium.com",
        "blogspot.com",
        "wordpress.com",
        "substack.com",
    }
)

_BOILERPLATE_HINTS: tuple[str, ...] = (
    "cookie",
    "privacy policy",
    "terms of service",
    "terms of use",
    "skip to content",
    "skip to main",
    "all rights reserved",
    "sign in",
    "log in",
    "subscribe",
    "javascript",
    "http://",
    "https://",
    "menu",
    "breadcrumb",
    "follow @",
    "share this",
    "tweet",
)

_SLUG_NOISE_SEGMENTS: frozenset[str] = frozenset(
    {
        "index",
        "index.html",
        "index.htm",
        "index.php",
        "default.aspx",
        "home",
        "article",
        "articles",
        "post",
        "posts",
        "blog",
        "page",
        "read",
    }
)

_HEX_OR_NUM_RE = re.compile(r"^[0-9a-f\-]{4,}$", re.IGNORECASE)
_UUID_LIKE_RE = re.compile(r"[0-9a-f]{8,}", re.IGNORECASE)
_MONTH_NAME_RE = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december"
    r"|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)"
)
_DAY_NAME_RE = (
    r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday"
    r"|mon|tue|tues|wed|thu|thur|fri|sat|sun)"
)
_DATE_LINE_RE = re.compile(
    rf"^(?:(?:{_DAY_NAME_RE}[\s,]+)?{_MONTH_NAME_RE}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:[\s,]+\d{{2,4}})?"
    rf"|{_MONTH_NAME_RE}[\s,]+\d{{4}}"
    rf"|\d{{1,2}}\s+{_MONTH_NAME_RE}[\s,]+\d{{2,4}}"
    rf"|\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}})[\s\.\-]*$",
    re.IGNORECASE,
)
_BYLINE_DATE_RE = re.compile(
    r"^by\s+[a-z\.\-\s]{2,40}\s+\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$",
    re.IGNORECASE,
)


def sanitize_single_line(text: str) -> str:
    """Remove newlines and control whitespace cleanly."""
    return " ".join(text.replace("\r", " ").replace("\n", " ").replace("\x00", " ").split())


def extract_domain(url: str) -> str | None:
    """Return normalized lowercase host from an http(s) URL, or None if invalid."""
    if not url:
        return None
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https"):
        return None
    host = sanitize_single_line(parsed.hostname or "").lower().strip(".")
    if not host or "." not in host or " " in host or "\n" in host:
        return None
    return host


def _strip_www(domain: str) -> str:
    return domain[4:] if domain.startswith("www.") else domain


def _matches_domain_set(domain: str, domain_set: frozenset[str]) -> bool:
    norm = _strip_www(domain)
    return any(norm == d or norm.endswith(f".{d}") for d in domain_set)


def truncate_passage(text: str, max_chars: int = 1200) -> str:
    """Collapse whitespace and trim cleanly near a sentence or word boundary."""
    clean = sanitize_single_line(text)
    if len(clean) <= max_chars:
        return clean
    clipped = clean[:max_chars]
    last_period = clipped.rfind(". ")
    if last_period >= int(max_chars * 0.55):
        return clipped[: last_period + 1].strip()
    last_space = clipped.rfind(" ")
    if last_space > 0:
        return clipped[:last_space].strip()
    return clipped.strip()


def is_clean_modern_web_url(url: str, domain: str) -> bool:
    """Filter out legacy http://, low-trust TLDs, hosted blog rot, and archive/tag pagination."""
    if not url.startswith("https://"):
        return False
    norm_dom = _strip_www(domain.lower())
    if any(norm_dom.endswith(tld) for tld in _LOW_TRUST_TLDS):
        return False
    if _matches_domain_set(norm_dom, _WIKI_BLOCKED_DOMAINS):
        return False
    if _matches_domain_set(norm_dom, _LEGACY_HOST_DOMAINS):
        return False
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    path_low = (parsed.path or "").lower()
    if any(seg in path_low for seg in _BAD_PATH_SEGMENTS):
        return False
    if path_low.endswith(_BAD_PATH_SUFFIXES):
        return False
    query = (parsed.query or "").lower()
    if len(query) > 20:
        return False
    if any(marker in query for marker in _BAD_QUERY_MARKERS):
        return False
    return not (query.startswith("s=") or "&s=" in query)


def _is_boilerplate_line(line: str) -> bool:
    low = line.lower()
    if any(hint in low for hint in _BOILERPLATE_HINTS):
        return True
    if line.count("|") >= 2:
        return True
    if _DATE_LINE_RE.match(line.strip()) or _BYLINE_DATE_RE.match(line.strip()):
        return True
    return False


def _is_good_headline(line: str) -> bool:
    if not (8 <= len(line) <= 120) or _is_boilerplate_line(line):
        return False
    # Reject full prose sentences / multi-sentence paragraphs on the first line
    if ". " in line[:-1] or line.endswith((".", ",", ";", ":")):
        return False
    alpha_words = [w for w in line.split() if any(ch.isalpha() for ch in w)]
    return len(alpha_words) >= 2


def _humanize_url_slug(url: str) -> str | None:
    try:
        path = unquote(urlparse(url).path)
    except ValueError:
        return None
    parts = [p for p in path.split("/") if p]
    while parts and parts[-1].lower() in _SLUG_NOISE_SEGMENTS:
        parts.pop()
    if not parts:
        return None
    seg = re.sub(r"\.(html?|php|aspx?|jsp|md|txt|pdf)$", "", parts[-1], flags=re.IGNORECASE)
    if _HEX_OR_NUM_RE.match(seg) or _UUID_LIKE_RE.search(seg):
        return None
    words = [w for w in re.split(r"[-_+]+", seg) if w and not w.isdigit()]
    if not words:
        return None
    alpha_words = [w for w in words if any(ch.isalpha() for ch in w)]
    if len(alpha_words) < 2 and (len(alpha_words) != 1 or len(alpha_words[0]) < 4):
        return None
    candidate = " ".join(w.capitalize() if w.islower() else w for w in words)
    candidate = sanitize_single_line(candidate)
    if 6 <= len(candidate) <= 100:
        return candidate
    return None


def extract_web_title(raw_text: str, url: str, domain: str) -> str:
    """Derive a clean readable article headline from a web page's text or URL."""
    lines = [sanitize_single_line(r) for r in raw_text.splitlines()]
    lines = [ln for ln in lines if ln]
    while lines and _is_boilerplate_line(lines[0]):
        lines.pop(0)

    if lines and len(lines[0]) <= 120 and _is_good_headline(lines[0]):
        return lines[0]

    slug_title = _humanize_url_slug(url)
    if slug_title is not None:
        return slug_title

    cleaned = " ".join(lines) if lines else sanitize_single_line(raw_text)
    if cleaned:
        first_sent = cleaned.split(". ", 1)[0].strip()
        if len(first_sent) > 90:
            clipped = first_sent[:90]
            sp = clipped.rfind(" ")
            first_sent = clipped[:sp].strip() if sp > 25 else clipped.strip()
        if len(first_sent) >= 8:
            return first_sent
    return domain


def should_keep_wikipedia_article(title: str, raw_text: str) -> bool:
    """Filter out list stubs, disambiguation pages, and ultra-short stubs."""
    low = title.lower().strip()
    if not low or len(raw_text) < 1200:
        return False
    if any(low.startswith(pfx) for pfx in _WIKI_SKIP_PREFIXES):
        return False
    return not low.endswith("(disambiguation)")


def init_sqlite_db(db_path: Path, *, wal_mode: bool = True) -> sqlite3.Connection:
    """Open `docs.sqlite`, creating the schema if absent."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    if wal_mode:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS docs (
            doc_id INTEGER PRIMARY KEY,
            title TEXT NOT NULL,
            url TEXT NOT NULL,
            domain TEXT NOT NULL,
            authority REAL NOT NULL,
            source TEXT NOT NULL,
            text TEXT NOT NULL
        );
        """
    )
    conn.commit()
    return conn


def apply_authority_tiers(conn: sqlite3.Connection) -> dict[str, int]:
    """Assign realistic authority tiers across non-Wikipedia pages using corpus domain counts."""
    cur = conn.execute(
        "SELECT domain, COUNT(*) FROM docs WHERE source != 'wikipedia' GROUP BY domain;"
    )
    tier_rows: list[tuple[str, float, str]] = []
    for dom, cnt in cur.fetchall():
        norm = _strip_www(dom)
        is_inst = _matches_domain_set(norm, _INSTITUTIONAL_DOMAINS) or any(
            norm.endswith(sfx) for sfx in _INSTITUTIONAL_SUFFIXES
        )
        is_mega = _matches_domain_set(norm, _MEGA_PLATFORMS)
        if is_inst and not norm.endswith(".org"):
            tier_rows.append((dom, 0.80, "web"))
        elif _matches_domain_set(norm, _INSTITUTIONAL_DOMAINS):
            tier_rows.append((dom, 0.80, "web"))
        elif is_mega or cnt >= 5 or norm.endswith(".org"):
            tier_rows.append((dom, 0.45, "web"))
        else:
            tier_rows.append((dom, 0.0, "indie"))

    if tier_rows:
        conn.execute(
            "CREATE TEMP TABLE IF NOT EXISTS _dom_tiers ("
            "domain TEXT PRIMARY KEY, authority REAL NOT NULL, source TEXT NOT NULL);"
        )
        conn.execute("DELETE FROM _dom_tiers;")
        conn.executemany(
            "INSERT INTO _dom_tiers (domain, authority, source) VALUES (?, ?, ?);",
            tier_rows,
        )
        conn.execute(
            """
            UPDATE docs
               SET authority = (SELECT t.authority FROM _dom_tiers t WHERE t.domain = docs.domain),
                   source    = (SELECT t.source    FROM _dom_tiers t WHERE t.domain = docs.domain)
             WHERE docs.source != 'wikipedia'
               AND EXISTS (SELECT 1 FROM _dom_tiers t WHERE t.domain = docs.domain);
            """
        )
        conn.execute("DROP TABLE _dom_tiers;")
        conn.commit()

    counts: dict[str, int] = {}
    for src, c in conn.execute("SELECT source, COUNT(*) FROM docs GROUP BY source;").fetchall():
        counts[str(src)] = int(c)
    return counts


def _pack_bytearray_strings(chunks: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.empty(len(chunks) + 1, dtype=np.uint64)
    offsets[0] = 0
    total = 0
    for idx, item in enumerate(chunks, start=1):
        total += len(item)
        offsets[idx] = total
    joined = b"".join(chunks)
    buf = np.frombuffer(joined, dtype=np.uint8) if joined else np.empty(0, dtype=np.uint8)
    return buf, offsets


def build_sqlite_index(
    corpus_dir: Path,
    *,
    index_filename: str = "index.mrd2",
    embed_model: str = "Snowflake/snowflake-arctic-embed-m-v1.5",
    web_dump: str = _WEB_DUMP_ID,
) -> dict[str, Any]:
    """Compress all rows in `docs.sqlite` + `embeddings.fp16.npy` into `index.mrd2` via Rust."""
    cdir = Path(corpus_dir)
    db_path = cdir / "docs.sqlite"
    emb_path = cdir / "embeddings.fp16.npy"
    if not db_path.is_file() or not emb_path.is_file():
        raise FileNotFoundError(f"Expected docs.sqlite and embeddings.fp16.npy in {cdir}")

    t0 = time.perf_counter()
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    try:
        n_rows = int(conn.execute("SELECT COUNT(*) FROM docs;").fetchone()[0])
        if n_rows == 0:
            raise ValueError("Cannot build index on empty docs.sqlite")

        mm = np.load(emb_path, mmap_mode="r")
        if mm.shape[0] < n_rows:
            raise ValueError(
                f"embeddings.fp16.npy rows ({mm.shape[0]}) < docs.sqlite rows ({n_rows})"
            )
        dim = int(mm.shape[1])

        doc_ids = np.empty(n_rows, dtype=np.uint32)
        authorities = np.empty(n_rows, dtype=np.float32)
        url_bytes: list[bytes] = []
        dom_bytes: list[bytes] = []
        text_bytes: list[bytes] = []
        source_counts: Counter[str] = Counter()
        unique_domains: set[str] = set()

        cur = conn.execute(
            "SELECT doc_id, title, url, domain, authority, source, text FROM docs ORDER BY doc_id;"
        )
        for pos, (did, title, url, dom, auth, src, txt) in enumerate(cur):
            doc_ids[pos] = int(did)
            authorities[pos] = float(auth)
            url_bytes.append(str(url).encode("utf-8"))
            dom_bytes.append(str(dom).encode("utf-8"))
            unique_domains.add(str(dom))
            source_counts[str(src)] += 1
            if title and not str(txt).startswith(str(title)):
                full_text = f"{title}. {txt}"
            else:
                full_text = str(txt)
            text_bytes.append(full_text.encode("utf-8"))

        u_buf, u_off = _pack_bytearray_strings(url_bytes)
        d_buf, d_off = _pack_bytearray_strings(dom_bytes)
        t_buf, t_off = _pack_bytearray_strings(text_bytes)
        del url_bytes, dom_bytes, text_bytes

        embs_f32 = np.asarray(mm[:n_rows], dtype=np.float32, order="C")
        del mm

        t_rust0 = time.perf_counter()
        idx = MeridianIndex.build_from_arrays(
            doc_ids=doc_ids,
            authorities=authorities,
            embeddings=embs_f32,
            urls_data=u_buf,
            urls_offsets=u_off,
            domains_data=d_buf,
            domains_offsets=d_off,
            texts_data=t_buf,
            texts_offsets=t_off,
        )
        del embs_f32, u_buf, u_off, d_buf, d_off, t_buf, t_off
        blob = idx.serialize()
        del idx
        rust_build_ms = (time.perf_counter() - t_rust0) * 1000.0

        reloaded = MeridianIndex.deserialize(blob)
        if len(reloaded.doc_ids) != n_rows:
            raise RuntimeError("Deserialized doc count mismatch after build")
        del reloaded

        idx_path = cdir / index_filename
        tmp_idx = idx_path.with_suffix(".tmp")
        tmp_idx.write_bytes(blob)
        tmp_idx.replace(idx_path)

        # Compact WAL cleanly so read-only queries work anywhere
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.commit()
    finally:
        conn.close()

    total_index_bytes = len(blob)
    bytes_per_page = round(total_index_bytes / max(1, n_rows), 3)
    manifest: dict[str, Any] = {
        "format": "sqlite_mrd2",
        "web_dump": web_dump,
        "num_docs": n_rows,
        "dim": dim,
        "embed_model": embed_model,
        "index_file": index_filename,
        "mrd_version": int(blob[4]),
        "total_index_bytes": total_index_bytes,
        "bytes_per_page": bytes_per_page,
        "unique_domains": len(unique_domains),
        "sources": dict(source_counts),
        "rust_build_ms": round(rust_build_ms, 2),
        "total_index_pipeline_s": round(time.perf_counter() - t0, 2),
    }
    manifest_path = cdir / "manifest.json"
    tmp_m = manifest_path.with_suffix(".tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_m.replace(manifest_path)
    return manifest


def _load_embedder(model_id: str, dim: int) -> Any:
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
    try:
        model = SentenceTransformer(
            model_id,
            truncate_dim=dim,
            device=device,
            local_files_only=True,
            model_kwargs=model_kwargs,
        )
    except OSError:
        model = SentenceTransformer(
            model_id,
            truncate_dim=dim,
            device=device,
            model_kwargs=model_kwargs,
        )
    model.max_seq_length = 256
    return model


def _flush_chunk(
    *,
    conn: sqlite3.Connection,
    emb_mmap: np.memmap,
    model: Any,
    pending: list[tuple[str, str, str, float, str, str]],
    next_doc_id: int,
    batch_size: int,
) -> int:
    if not pending:
        return next_doc_id

    texts_for_emb = [
        f"{title}. {text}" if title and not text.startswith(title) else text
        for title, _url, _dom, _auth, _src, text in pending
    ]
    vecs = model.encode(
        texts_for_emb,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    k = len(pending)
    emb_mmap[next_doc_id : next_doc_id + k] = np.asarray(vecs, dtype=np.float16)
    emb_mmap.flush()

    rows = [
        (next_doc_id + i, title, url, dom, auth, src, text)
        for i, (title, url, dom, auth, src, text) in enumerate(pending)
    ]
    with conn:
        conn.executemany(
            "INSERT INTO docs (doc_id, title, url, domain, authority, source, text) "
            "VALUES (?, ?, ?, ?, ?, ?, ?);",
            rows,
        )
    pending.clear()
    return next_doc_id + k


def _save_progress(progress_path: Path, state: dict[str, Any]) -> None:
    tmp = progress_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(progress_path)


def _format_eta(done: int, total: int, elapsed_s: float) -> str:
    if done <= 0 or elapsed_s <= 0.0:
        return "?"
    rate = done / elapsed_s
    rem_s = max(0.0, (total - done) / rate)
    return f"{rem_s / 60.0:.1f} min"


def _iter_parquet_batches(repo_id: str, filename: str, columns: list[str], batch_rows: int = 2048):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    pf = pq.ParquetFile(local_path)
    yield from pf.iter_batches(batch_size=batch_rows, columns=columns)


def build_seed_corpus(
    *,
    output_dir: Path,
    target_docs: int = 1_000_000,
    wiki_ratio: float = 0.5,
    chunk_size: int = 20_000,
    batch_size: int = 384,
    dim: int = 256,
    embed_model: str = "Snowflake/snowflake-arctic-embed-m-v1.5",
    min_fineweb_score: float = 3.3,
    max_per_domain: int = 150,
    index_only: bool = False,
    refresh_web_only: bool = False,
) -> dict[str, Any]:
    """Download, filter, embed, and compress the Epoch-0 clean seed corpus."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if index_only:
        manifest = build_sqlite_index(out_dir, embed_model=embed_model)
        print(json.dumps(manifest, indent=2), flush=True)
        return manifest

    if target_docs <= 0:
        raise ValueError("--docs must be positive")
    wiki_target = min(target_docs, max(0, int(round(target_docs * wiki_ratio))))
    web_target = target_docs - wiki_target

    db_path = out_dir / "docs.sqlite"
    emb_path = out_dir / "embeddings.fp16.npy"
    progress_path = out_dir / "progress.json"

    conn = init_sqlite_db(db_path, wal_mode=True)
    try:
        progress: dict[str, Any] = {
            "target_docs": target_docs,
            "wiki_target": wiki_target,
            "web_target": web_target,
            "wiki_written": 0,
            "web_written": 0,
            "written_total": 0,
            "wiki_shard_counts": {},
            "completed_web_shards": [],
            "web_dump": _WEB_DUMP_ID,
            "phase": "download",
        }
        prior_dump = ""
        if progress_path.is_file():
            loaded_p = json.loads(progress_path.read_text(encoding="utf-8"))
            if isinstance(loaded_p, dict):
                prior_dump = str(loaded_p.get("web_dump", ""))
                progress.update(loaded_p)

        if refresh_web_only:
            w_cnt, w_min, w_max = conn.execute(
                "SELECT COUNT(*), COALESCE(MIN(doc_id), 0), COALESCE(MAX(doc_id), -1) "
                "FROM docs WHERE source = 'wikipedia';"
            ).fetchone()
            w_cnt = int(w_cnt)
            if w_cnt <= 0 or int(w_min) != 0 or int(w_max) != (w_cnt - 1):
                raise ValueError(
                    "--refresh-web-only requires contiguous Wikipedia rows at doc_id 0..wiki_count-1"
                )
            if prior_dump != _WEB_DUMP_ID:
                with conn:
                    deleted = conn.execute("DELETE FROM docs WHERE source != 'wikipedia';").rowcount
                (out_dir / ".meridian_link_cache.json").unlink(missing_ok=True)
                progress["completed_web_shards"] = []
                progress["web_dump"] = _WEB_DUMP_ID
                _save_progress(progress_path, progress)
                print(
                    f"[refresh] cleared {deleted:,} legacy web pages; "
                    f"keeping {w_cnt:,} Wikipedia pages at 0..{w_cnt - 1:,}.",
                    flush=True,
                )

        existing_docs = int(conn.execute("SELECT COUNT(*) FROM docs;").fetchone()[0])
        wiki_written = int(
            conn.execute("SELECT COUNT(*) FROM docs WHERE source = 'wikipedia';").fetchone()[0]
        )
        web_written = existing_docs - wiki_written
        progress["wiki_written"] = wiki_written
        progress["web_written"] = web_written
        progress["written_total"] = existing_docs

        if emb_path.is_file() and existing_docs > 0:
            emb_mmap = np.lib.format.open_memmap(emb_path, mode="r+")
            if emb_mmap.shape != (target_docs, dim):
                raise ValueError(
                    f"Existing {emb_path} has shape {emb_mmap.shape}, expected {(target_docs, dim)}"
                )
        else:
            emb_mmap = np.lib.format.open_memmap(
                emb_path, mode="w+", dtype=np.float16, shape=(target_docs, dim)
            )

        seen_urls: set[str] = set()
        domain_counts: Counter[str] = Counter()
        for u, dom, src in conn.execute("SELECT url, domain, source FROM docs;"):
            seen_urls.add(str(u))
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
                f"Starting build into {out_dir}: target={target_docs:,} "
                f"(wiki={wiki_target:,}, web={web_target:,}), already_done={existing_docs:,}",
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

        # Phase 1: English Wikipedia (70% classic shards + 30% modern shards)
        if wiki_written < wiki_target:
            shard_counts: dict[str, int] = dict(progress.get("wiki_shard_counts") or {})
            modern_target = int(round(wiki_target * 0.30))
            classic_target = wiki_target - modern_target

            modern_shards = (
                _WIKI_MODERN_SHARDS
                if modern_target >= 4000
                else (_WIKI_MODERN_SHARDS[0],)
            )
            modern_per_shard = max(1, math.ceil(modern_target / len(modern_shards)))

            classic_taken = sum(shard_counts.get(s, 0) for s in _WIKI_CLASSIC_SHARDS)
            classic_per_shard = (
                max(1, math.ceil(classic_target / 5)) if classic_target >= 5000 else classic_target
            )

            shard_plan: list[tuple[str, int]] = []
            for s in _WIKI_CLASSIC_SHARDS:
                shard_plan.append((s, classic_per_shard))
            for s in modern_shards:
                shard_plan.append((s, modern_per_shard))

            for shard_name, shard_cap in shard_plan:
                if wiki_written + len(pending) >= wiki_target:
                    break
                already_from_shard = shard_counts.get(shard_name, 0)
                if already_from_shard >= shard_cap:
                    continue
                is_classic = shard_name in _WIKI_CLASSIC_SHARDS
                if is_classic and classic_taken + len(pending) >= classic_target:
                    continue

                print(f"[wiki] streaming {shard_name} (cap={shard_cap:,})...", flush=True)
                for batch in _iter_parquet_batches(
                    "wikimedia/wikipedia", shard_name, ["title", "url", "text"]
                ):
                    if wiki_written + len(pending) >= wiki_target:
                        break
                    if already_from_shard >= shard_cap:
                        break
                    if is_classic and classic_taken >= classic_target:
                        break
                    data = batch.to_pydict()
                    for title_raw, url_raw, text_raw in zip(
                        data["title"], data["url"], data["text"]
                    ):
                        if wiki_written + len(pending) >= wiki_target:
                            break
                        if already_from_shard >= shard_cap:
                            break
                        if is_classic and classic_taken >= classic_target:
                            break

                        title = sanitize_single_line(str(title_raw or ""))
                        url = sanitize_single_line(str(url_raw or ""))
                        raw_text = str(text_raw or "")
                        if not url or url in seen_urls:
                            continue
                        if not should_keep_wikipedia_article(title, raw_text):
                            continue

                        passage = truncate_passage(raw_text, 1200)
                        if len(passage) < 400:
                            continue
                        seen_urls.add(url)
                        pending.append(
                            (title, url, "en.wikipedia.org", 0.85, "wikipedia", passage)
                        )
                        already_from_shard += 1
                        if is_classic:
                            classic_taken += 1
                        shard_counts[shard_name] = already_from_shard
                        progress["wiki_shard_counts"] = shard_counts
                        if len(pending) >= chunk_size:
                            commit_pending("wikipedia")

            # Top up any remaining Wikipedia shortfall from later shards if needed
            for shard_name in _WIKI_CLASSIC_SHARDS[4:] + _WIKI_MODERN_SHARDS:
                if wiki_written + len(pending) >= wiki_target:
                    break
                for batch in _iter_parquet_batches(
                    "wikimedia/wikipedia", shard_name, ["title", "url", "text"]
                ):
                    if wiki_written + len(pending) >= wiki_target:
                        break
                    data = batch.to_pydict()
                    for title_raw, url_raw, text_raw in zip(
                        data["title"], data["url"], data["text"]
                    ):
                        if wiki_written + len(pending) >= wiki_target:
                            break
                        title = sanitize_single_line(str(title_raw or ""))
                        url = sanitize_single_line(str(url_raw or ""))
                        raw_text = str(text_raw or "")
                        if not url or url in seen_urls:
                            continue
                        if not should_keep_wikipedia_article(title, raw_text):
                            continue
                        passage = truncate_passage(raw_text, 1200)
                        if len(passage) < 400:
                            continue
                        seen_urls.add(url)
                        pending.append(
                            (title, url, "en.wikipedia.org", 0.85, "wikipedia", passage)
                        )
                        if len(pending) >= chunk_size:
                            commit_pending("wikipedia")

            commit_pending("wikipedia")

        # Phase 2: High-scoring real web articles from FineWeb-Edu
        if web_written < web_target:
            completed_web = set(progress.get("completed_web_shards") or [])
            for shard_name in _FINEWEB_SHARDS:
                if web_written + len(pending) >= web_target:
                    break
                if shard_name in completed_web:
                    continue
                print(f"[web] streaming {shard_name}...", flush=True)
                for batch in _iter_parquet_batches(
                    "HuggingFaceFW/fineweb-edu", shard_name, ["url", "text", "score"]
                ):
                    if web_written + len(pending) >= web_target:
                        break
                    data = batch.to_pydict()
                    for url_raw, text_raw, score_raw in zip(
                        data["url"], data["text"], data["score"]
                    ):
                        if web_written + len(pending) >= web_target:
                            break
                        score_val = float(score_raw or 0.0)
                        if score_val < min_fineweb_score:
                            continue
                        url = sanitize_single_line(str(url_raw or ""))
                        if not url or url in seen_urls:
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
                        seen_urls.add(url)
                        domain_counts[dom] += 1
                        pending.append((title, url, dom, 0.45, "web", passage))
                        if len(pending) >= chunk_size:
                            commit_pending("web")

                if web_written + len(pending) < web_target:
                    completed_web.add(shard_name)
                    progress["completed_web_shards"] = sorted(completed_web)
                    _save_progress(progress_path, progress)

            commit_pending("web")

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
        conn.close()

    # Phase 4: Build compressed Rust MRD1 v2 index
    progress["phase"] = "index"
    _save_progress(progress_path, progress)
    print("[rust] compressing into MRD1 v2 index.mrd2...", flush=True)
    manifest = build_sqlite_index(out_dir, embed_model=embed_model)
    progress["phase"] = "done"
    _save_progress(progress_path, progress)
    print(f"[done] {json.dumps(manifest, indent=2)}", flush=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a clean 1,000,000-page Wikipedia + real-web Epoch-0 Seed Index."
    )
    parser.add_argument("--output", type=Path, default=Path("data/seed_1m"))
    parser.add_argument("--docs", type=int, default=1_000_000)
    parser.add_argument("--wiki-ratio", type=float, default=0.5)
    parser.add_argument("--chunk-size", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=384)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--embed-model", type=str, default="Snowflake/snowflake-arctic-embed-m-v1.5")
    parser.add_argument("--min-fineweb-score", type=float, default=3.3)
    parser.add_argument("--max-per-domain", type=int, default=150)
    parser.add_argument(
        "--index-only",
        action="store_true",
        help="Rebuild index.mrd2 and manifest.json from an existing docs.sqlite + embeddings.fp16.npy.",
    )
    parser.add_argument(
        "--refresh-web-only",
        action="store_true",
        help="Keep existing Wikipedia rows and replace only web pages with fresh mid-2025 https:// sites.",
    )
    args = parser.parse_args(argv)

    build_seed_corpus(
        output_dir=args.output,
        target_docs=args.docs,
        wiki_ratio=args.wiki_ratio,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        dim=args.dim,
        embed_model=args.embed_model,
        min_fineweb_score=args.min_fineweb_score,
        max_per_domain=args.max_per_domain,
        index_only=args.index_only,
        refresh_web_only=args.refresh_web_only,
    )
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
