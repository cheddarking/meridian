"""Shared local search, warm neural caching, and Grassroots bookmark trust engine."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import numpy as np

from meridian_app.demo_corpus import (
    OFFLINE_DEMO_EMBED_MODEL,
    hash_embed_text,
    lexical_relevance_scores,
)
from meridian_app.freshness import extract_published_year, freshness_adjustment
from meridian_app.link_health import LinkHealthCache
from meridian_app.live_crawl import (
    HOT_DELTA_DOC_ID_BASE,
    HotDeltaStore,
    crawl_url_polite,
    fetch_fresh_research_for_topic,
    fetch_rss_feed_items,
    ingest_articles_into_corpus,
)
from meridian_app.peers import decode_peer_invite, validate_peer_addr
from meridian_app.sharded_index import ShardedMeridianIndex
from meridian_app.swarm_index import SwarmMeridianIndex, SwarmPeer
from meridian_app.synthesizer import LocalSynthesizer
from meridian_app.trust_lenses import (
    TrustLens,
    TrustLensStore,
    domain_matches_lens,
    score_domains_with_lenses_rust,
)
from meridian_app.trust_lenses import normalize_domain as _normalize_domain
from meridian_app.webindex_publisher import fetch_well_known_webindex
from oracle1.corpus import BenchmarkDataset, CrawlDocument, load_external_benchmark
from oracle1.reranker import RerankCandidate, RerankerConfig
from oracle1.rust_bridge import MeridianIndex
from oracle1.rust_rank_bridge import (
    RustEpistemicReranker,
    detect_prompt_injection_rust,
    extract_spans_and_kwic_rust,
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_DEFAULT_EMBED_MODEL = "Snowflake/snowflake-arctic-embed-m-v1.5"
_MAX_DEEP_POOL = 1500
_RERANK_BLOCK_SIZE = 48
_MAX_QUERY_CACHE = 24
_MAX_PAGE = 200

_REFERENCE_SUFFIXES: tuple[str, ...] = (".edu", ".gov", ".ac.uk", ".gov.uk", ".edu.au")
_REFERENCE_DOMAINS: frozenset[str] = frozenset(
    {
        "wikipedia.org",
        "wikimedia.org",
        "nature.com",
        "science.org",
        "sciencemag.org",
        "britannica.com",
        "nasa.gov",
        "nih.gov",
        "arxiv.org",
        "bbc.com",
        "bbc.co.uk",
        "snexplores.org",
        "almanac.com",
        "scientificamerican.com",
        "nationalgeographic.com",
        "npr.org",
        "pbs.org",
        "smithsonianmag.com",
        "mayoclinic.org",
        "who.int",
        "cdc.gov",
    }
)


def default_corpus_dir() -> Path:
    """Prefer the 10M sharded seed, then 1M seed, then 50k bench, then starter demo index."""
    for rel in ("data/seed_10m", "data/seed_1m", "data/real_50k", "data/demo"):
        cand = Path(rel)
        if rel == "data/seed_10m":
            if (cand / "atlas.json").is_file() and (cand / "docs.sqlite").is_file():
                return cand
        elif (cand / "docs.sqlite").is_file() or (cand / "corpus.jsonl").is_file():
            return cand
    return Path("data/demo")


def _sanitize_http_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return parsed.geturl()
    return ""


def _is_reference_trusted(source: str, domain: str, authority: float, bm_set: set[str]) -> bool:
    """Return True for trusted encyclopedias, .edu/.gov institutions, and bookmarked sites."""
    norm = _normalize_domain(domain)
    if source == "wikipedia" or norm in bm_set or float(authority) >= 0.75:
        return True
    if any(norm.endswith(sfx) for sfx in _REFERENCE_SUFFIXES):
        return True
    return any(norm == d or norm.endswith(f".{d}") for d in _REFERENCE_DOMAINS)


def _fallback_title(url: str, domain: str, text: str) -> str:
    """Synthesize a readable headline for legacy JSONL corpora without stored titles."""
    try:
        path = unquote(urlparse(url).path)
        parts = [p for p in path.split("/") if p]
        if parts:
            seg = re.sub(r"\.(html?|php|aspx?|md|txt)$", "", parts[-1], flags=re.IGNORECASE)
            words = [w for w in re.split(r"[-_+]+", seg) if w and not w.isdigit()]
            if len(words) >= 2 and sum(1 for w in words if any(c.isalpha() for c in w)) >= 2:
                return " ".join(w.capitalize() if w.islower() else w for w in words)[:100]
    except ValueError:
        pass
    first = " ".join(text.split())[:80]
    return first or domain


@dataclass(frozen=True)
class _StoredDoc:
    doc_id: int
    title: str
    url: str
    domain: str
    authority: float
    source: str
    text: str
    published_ts: int | None = None


class _MemoryDocStore:
    """In-memory document metadata lookup for legacy JSONL and synthetic corpora."""

    def __init__(self, crawl_docs: list[CrawlDocument]) -> None:
        self._docs: dict[int, _StoredDoc] = {
            int(d.doc_id): _StoredDoc(
                doc_id=int(d.doc_id),
                title=_fallback_title(d.url, d.domain, d.text),
                url=d.url,
                domain=d.domain,
                authority=float(d.authority),
                source="indie" if float(d.authority) == 0.0 else "web",
                text=d.text,
            )
            for d in crawl_docs
        }

    def __len__(self) -> int:
        return len(self._docs)

    def get_many(self, doc_ids: Sequence[int]) -> dict[int, _StoredDoc]:
        out: dict[int, _StoredDoc] = {}
        for did in doc_ids:
            doc = self._docs.get(int(did))
            if doc is not None:
                out[int(did)] = doc
        return out

    def filter_indie_ids(self, doc_ids: Sequence[int]) -> list[int]:
        """Return deduplicated doc_ids with `authority == 0.0`, preserving order."""
        out: list[int] = []
        seen: set[int] = set()
        for raw_id in doc_ids:
            did = int(raw_id)
            if did in seen:
                continue
            seen.add(did)
            doc = self._docs.get(did)
            if doc is not None and float(doc.authority) == 0.0:
                out.append(did)
        return out

    def close(self) -> None:
        return None


class _SqliteDocStore:
    """Thread-safe read-only SQLite metadata store for million-page corpora."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path).resolve()
        self._local = threading.local()
        self._lock = threading.Lock()
        self._conns: list[sqlite3.Connection] = []
        self._count = int(self._get_conn().execute("SELECT COUNT(*) FROM docs;").fetchone()[0])

    def _get_conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            uri = f"{self._db_path.as_uri()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=30.0, check_same_thread=False)
            self._local.conn = conn
            with self._lock:
                self._conns.append(conn)
        return conn

    def __len__(self) -> int:
        return self._count

    def get_many(self, doc_ids: Sequence[int]) -> dict[int, _StoredDoc]:
        unique_ids = list(dict.fromkeys(int(x) for x in doc_ids))
        if not unique_ids:
            return {}
        conn = self._get_conn()
        out: dict[int, _StoredDoc] = {}
        for off in range(0, len(unique_ids), 500):
            chunk = unique_ids[off : off + 500]
            placeholders = ",".join("?" for _ in chunk)
            sql = (
                f"SELECT doc_id, title, url, domain, authority, source, text "
                f"FROM docs WHERE doc_id IN ({placeholders});"
            )
            rows = conn.execute(sql, chunk).fetchall()
            for did, title, url, dom, auth, src, text in rows:
                out[int(did)] = _StoredDoc(
                    doc_id=int(did),
                    title=str(title),
                    url=str(url),
                    domain=str(dom),
                    authority=float(auth),
                    source=str(src),
                    text=str(text),
                )
        return out

    def filter_indie_ids(self, doc_ids: Sequence[int]) -> list[int]:
        """Return deduplicated SQLite doc_ids with `authority = 0.0`, preserving order."""
        unique_ids = list(dict.fromkeys(int(x) for x in doc_ids))
        if not unique_ids:
            return []
        indie_set: set[int] = set()
        conn = self._get_conn()
        for off in range(0, len(unique_ids), 500):
            chunk = unique_ids[off : off + 500]
            placeholders = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT doc_id FROM docs WHERE doc_id IN ({placeholders}) AND authority = 0.0;",
                chunk,
            ).fetchall()
            indie_set.update(int(row[0]) for row in rows)
        return [did for did in unique_ids if did in indie_set]

    def close(self) -> None:
        with self._lock:
            for conn in self._conns:
                conn.close()
            self._conns.clear()
        if hasattr(self._local, "conn"):
            delattr(self._local, "conn")


@dataclass
class _QuerySession:
    """Cached deep candidate pool and incrementally reranked/verified pages for a query."""

    raw_candidate_ids: list[int]
    raw_cursor: int = 0
    eligible_found: int = 0
    reranked_queue: deque[_StoredDoc] = field(default_factory=deque)
    verified_docs: list[_StoredDoc] = field(default_factory=list)
    seen_doc_ids: set[int] = field(default_factory=set)
    inj_map: dict[int, bool] = field(default_factory=dict)
    dead_links_hidden: int = 0
    exhausted: bool = False
    swarm_info: dict[str, Any] | None = None
    active_lenses: list[TrustLens] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


def _build_sqlite_index_lazy(cdir: Path, embed_model: str) -> bytes:
    """Build `index.mrd2` from `docs.sqlite` + `embeddings.fp16.npy` on demand."""
    try:
        from scripts.build_seed_corpus import build_sqlite_index
    except ImportError:
        import importlib.util

        script_path = Path(__file__).resolve().parent.parent / "scripts" / "build_seed_corpus.py"
        spec = importlib.util.spec_from_file_location("meridian_build_seed_corpus", script_path)
        if spec is None or spec.loader is None:
            raise
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        build_sqlite_index = mod.build_sqlite_index

    manifest = build_sqlite_index(cdir, embed_model=embed_model)
    idx_file = cdir / str(manifest.get("index_file", "index.mrd2"))
    return idx_file.read_bytes()


class MeridianSearchEngine:
    """Thread-safe local search engine backed by Rust `meridian-compress` and `meridian-rank`."""

    def __init__(
        self,
        *,
        index: MeridianIndex | ShardedMeridianIndex | SwarmMeridianIndex,
        doc_store: _MemoryDocStore | _SqliteDocStore,
        total_index_bytes: int,
        embed_model: str = _DEFAULT_EMBED_MODEL,
        corpus_label: str = "in-memory",
        bookmarks_path: Path | None = None,
        link_cache_path: Path | None = None,
        link_checker: Callable[[Sequence[str]], dict[str, bool]] | None = None,
        query_embedder: Callable[[str], np.ndarray] | None = None,
        reranker: RustEpistemicReranker | None = None,
        hot_delta_store: HotDeltaStore | None = None,
        corpus_dir: Path | None = None,
        lenses_path: Path | None = None,
        synthesizer: LocalSynthesizer | None = None,
    ) -> None:
        self.index = index
        self.dim = int(index.dim)
        self._doc_store = doc_store
        self._hot_delta_store = hot_delta_store
        self._corpus_dir = Path(corpus_dir) if corpus_dir is not None else None
        self._is_sqlite_corpus = isinstance(doc_store, _SqliteDocStore)
        self._is_sharded = isinstance(index, (ShardedMeridianIndex, SwarmMeridianIndex))

        if isinstance(index, (ShardedMeridianIndex, SwarmMeridianIndex)):
            self._mdl_fast = None
            self._mdl_dict = {}
        else:
            n_idx = len(index.doc_ids)
            if (
                n_idx > 0
                and int(index.doc_ids[0]) == 0
                and int(index.doc_ids[-1]) == n_idx - 1
                and np.array_equal(index.doc_ids, np.arange(n_idx, dtype=np.uint32))
            ):
                self._mdl_fast = index.mdl_surprisals
                self._mdl_dict = {}
            else:
                self._mdl_fast = None
                self._mdl_dict = {
                    int(did): float(m) for did, m in zip(index.doc_ids, index.mdl_surprisals)
                }

        self.total_index_bytes = int(total_index_bytes)
        self.num_docs = len(doc_store)
        self.bytes_per_page = round(self.total_index_bytes / max(1, self.num_docs), 3)
        self.embed_model = embed_model
        self.corpus_label = corpus_label

        self._bookmarks_path = bookmarks_path
        self._bm_lock = threading.Lock()
        self._bookmarks: list[str] = self._load_bookmarks_unlocked()
        self._lens_store = TrustLensStore(lenses_path)
        self._synthesizer = synthesizer if synthesizer is not None else LocalSynthesizer()

        self._custom_link_checker = link_checker
        self._link_cache = (
            LinkHealthCache(link_cache_path)
            if (link_checker is None and link_cache_path is not None)
            else None
        )

        self._model_lock = threading.Lock()
        self._qcache_lock = threading.Lock()
        self._query_cache: OrderedDict[tuple[Any, ...], _QuerySession] = OrderedDict()
        self._custom_embedder = query_embedder
        self._st_model: Any = None
        self._reranker: RustEpistemicReranker | None = reranker
        self._owns_reranker = reranker is None
        self._warmup_state: str = (
            "ready" if (query_embedder is not None and reranker is not None) else "idle"
        )
        self._warmup_error: str | None = None

    def _get_mdl(self, doc_id: int) -> float:
        if self._hot_delta_store is not None and doc_id >= HOT_DELTA_DOC_ID_BASE:
            return self._hot_delta_store.get_mdl(doc_id)
        if isinstance(self.index, (ShardedMeridianIndex, SwarmMeridianIndex)):
            return self.index.get_mdl(doc_id)
        if self._mdl_fast is not None:
            if 0 <= doc_id < len(self._mdl_fast):
                return float(self._mdl_fast[doc_id])
            return 0.5
        return self._mdl_dict.get(doc_id, 0.5)

    @classmethod
    def from_corpus_dir(
        cls,
        corpus_dir: Path | str | None = None,
        *,
        bookmarks_path: Path | None = None,
        link_cache_path: Path | None = None,
        swarm_config: Path | str | None = None,
        lenses_path: Path | None = None,
        synthesizer: LocalSynthesizer | None = None,
    ) -> MeridianSearchEngine:
        cdir = Path(corpus_dir) if corpus_dir is not None else default_corpus_dir()
        embed_model = _DEFAULT_EMBED_MODEL
        manifest: dict[str, Any] = {}
        manifest_path = cdir / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            embed_model = str(manifest.get("embed_model", embed_model))

        bm_path = bookmarks_path if bookmarks_path is not None else (cdir / ".meridian_bookmarks.json")
        ln_path = lenses_path if lenses_path is not None else (cdir / ".meridian_lenses.json")
        db_path = cdir / "docs.sqlite"
        if db_path.is_file():
            lk_path = (
                link_cache_path
                if link_cache_path is not None
                else (cdir / ".meridian_link_cache.json")
            )
            doc_store = _SqliteDocStore(db_path)
            hot_store = HotDeltaStore(cdir / "hot_deltas.sqlite")
            offline_embedder: Callable[[str], np.ndarray] | None = None
            offline_reranker: RustEpistemicReranker | None = None
            if embed_model == OFFLINE_DEMO_EMBED_MODEL:
                def _offline_embed(text: str) -> np.ndarray:
                    return hash_embed_text(text, dim=256)

                def _offline_detector(texts: list[str]) -> np.ndarray:
                    return np.full(len(texts), 0.85, dtype=np.float32)

                offline_embedder = _offline_embed
                offline_reranker = RustEpistemicReranker(
                    RerankerConfig(top_n=48),
                    relevance_scorer=lexical_relevance_scores,
                    primary_detector=_offline_detector,
                    robust_detector=_offline_detector,
                )
            if (cdir / "atlas.json").is_file() and (cdir / "atlas_centroids.f32.npy").is_file():
                idx: ShardedMeridianIndex | SwarmMeridianIndex
                if swarm_config is not None:
                    idx = SwarmMeridianIndex(cdir, swarm_config)
                    if hot_store.count() > 0:
                        idx.sync_hot_deltas(hot_store.iter_all_for_sync())
                else:
                    idx = ShardedMeridianIndex(cdir)
                return cls(
                    index=idx,
                    doc_store=doc_store,
                    total_index_bytes=idx.total_index_bytes,
                    embed_model=embed_model,
                    corpus_label=str(cdir),
                    bookmarks_path=bm_path,
                    link_cache_path=lk_path,
                    query_embedder=offline_embedder,
                    reranker=offline_reranker,
                    hot_delta_store=hot_store,
                    corpus_dir=cdir,
                    lenses_path=ln_path,
                    synthesizer=synthesizer,
                )

            idx_name = str(manifest.get("index_file", "index.mrd2"))
            idx_path = cdir / idx_name
            if idx_path.is_file():
                blob = idx_path.read_bytes()
            else:
                blob = _build_sqlite_index_lazy(cdir, embed_model)
            reloaded = MeridianIndex.deserialize(blob)
            return cls(
                index=reloaded,
                doc_store=doc_store,
                total_index_bytes=len(blob),
                embed_model=embed_model,
                corpus_label=str(cdir),
                bookmarks_path=bm_path,
                link_cache_path=lk_path,
                query_embedder=offline_embedder,
                reranker=offline_reranker,
                hot_delta_store=hot_store,
                corpus_dir=cdir,
                lenses_path=ln_path,
                synthesizer=synthesizer,
            )

        if not (cdir / "corpus.jsonl").is_file():
            raise FileNotFoundError(
                f"No Meridian search index found at {cdir}. "
                "Run `uv run meridian init --demo` to build a ready-to-search starter index in seconds, "
                "or see README.md to build the 1M/10M corpus."
            )

        ds = load_external_benchmark(cdir)
        crawl_docs = ds.crawl_documents()
        cache_path = cdir / ".meridian_rust_cache.mrd1"
        if cache_path.is_file():
            blob = cache_path.read_bytes()
        else:
            idx = MeridianIndex.build(crawl_docs, dim=ds.dim)
            blob = idx.serialize()
            cache_path.write_bytes(blob)
            del idx

        reloaded = MeridianIndex.deserialize(blob)
        return cls(
            index=reloaded,
            doc_store=_MemoryDocStore(crawl_docs),
            total_index_bytes=len(blob),
            embed_model=embed_model,
            corpus_label=str(cdir),
            bookmarks_path=bm_path,
            lenses_path=ln_path,
            synthesizer=synthesizer,
        )

    @classmethod
    def from_dataset(
        cls,
        dataset: BenchmarkDataset,
        *,
        corpus_label: str = "synthetic",
        bookmarks_path: Path | None = None,
        query_embedder: Callable[[str], np.ndarray] | None = None,
        reranker: RustEpistemicReranker | None = None,
        lenses_path: Path | None = None,
        synthesizer: LocalSynthesizer | None = None,
    ) -> MeridianSearchEngine:
        crawl_docs = dataset.crawl_documents()
        idx = MeridianIndex.build(crawl_docs, dim=dataset.dim)
        blob = idx.serialize()
        del idx
        reloaded = MeridianIndex.deserialize(blob)
        return cls(
            index=reloaded,
            doc_store=_MemoryDocStore(crawl_docs),
            total_index_bytes=len(blob),
            embed_model=_DEFAULT_EMBED_MODEL,
            corpus_label=corpus_label,
            bookmarks_path=bookmarks_path,
            query_embedder=query_embedder,
            reranker=reranker,
            lenses_path=lenses_path,
            synthesizer=synthesizer,
        )

    def _load_bookmarks_unlocked(self) -> list[str]:
        if self._bookmarks_path is None or not self._bookmarks_path.is_file():
            return []
        try:
            raw = json.loads(self._bookmarks_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                cleaned: list[str] = []
                seen: set[str] = set()
                for item in raw:
                    norm = _normalize_domain(str(item))
                    if norm and norm not in seen:
                        seen.add(norm)
                        cleaned.append(norm)
                return cleaned
        except (OSError, ValueError):
            pass
        return []

    def _save_bookmarks_unlocked(self) -> None:
        if self._bookmarks_path is None:
            return
        self._bookmarks_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._bookmarks_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._bookmarks, indent=2), encoding="utf-8")
        tmp.replace(self._bookmarks_path)

    def _clear_query_cache(self) -> None:
        with self._qcache_lock:
            self._query_cache.clear()

    def list_bookmarks(self) -> list[str]:
        with self._bm_lock:
            return list(self._bookmarks)

    def add_bookmark(self, domain: str) -> list[str]:
        norm = _normalize_domain(domain)
        if not norm:
            raise ValueError("Domain must be non-empty")
        with self._bm_lock:
            if norm not in self._bookmarks:
                self._bookmarks.append(norm)
                self._save_bookmarks_unlocked()
            out = list(self._bookmarks)
        self._clear_query_cache()
        return out

    def remove_bookmark(self, domain: str) -> list[str]:
        norm = _normalize_domain(domain)
        with self._bm_lock:
            self._bookmarks = [d for d in self._bookmarks if d != norm]
            self._save_bookmarks_unlocked()
            out = list(self._bookmarks)
        self._clear_query_cache()
        return out

    def list_lenses(self) -> list[dict[str, Any]]:
        return self._lens_store.list_lenses()

    def update_lens(
        self,
        lens_id: str,
        *,
        enabled: bool | None = None,
        weight: float | None = None,
    ) -> list[dict[str, Any]]:
        updated = self._lens_store.update_lens(lens_id, enabled=enabled, weight=weight)
        self._clear_query_cache()
        return updated

    def create_lens(
        self,
        name: str,
        *,
        domains: Sequence[str],
        description: str = "",
        suffixes: Sequence[str] = (),
        prefer_indie: bool = False,
        demote_domains: Sequence[str] = (),
        weight: float = 1.0,
        author: str = "You",
        enabled: bool = True,
    ) -> dict[str, Any]:
        lens = self._lens_store.create_custom_lens(
            name,
            domains=domains,
            description=description,
            suffixes=suffixes,
            prefer_indie=prefer_indie,
            demote_domains=demote_domains,
            weight=weight,
            author=author,
            enabled=enabled,
        )
        self._clear_query_cache()
        return lens

    def import_lens(self, payload: dict[str, Any]) -> dict[str, Any]:
        lens = self._lens_store.import_lens(payload)
        self._clear_query_cache()
        return lens

    def export_lens(self, lens_id: str | None = None) -> dict[str, Any]:
        return self._lens_store.export_lens(lens_id, bookmarks=self.list_bookmarks())

    def delete_lens(self, lens_id: str) -> list[dict[str, Any]]:
        updated = self._lens_store.delete_lens(lens_id)
        self._clear_query_cache()
        return updated

    def list_peers(self) -> list[dict[str, Any]]:
        if not isinstance(self.index, SwarmMeridianIndex):
            return []
        return self.index.list_peers_info()

    def export_peers_directory(self) -> dict[str, Any]:
        if not isinstance(self.index, SwarmMeridianIndex):
            return {
                "format": "meridian-swarm/v1",
                "swarm_mode": False,
                "num_shards": getattr(self.index, "num_shards", 0),
                "replicas": 0,
                "onion_hops": 0,
                "peers": [],
            }
        return self.index.export_public_directory()

    def join_peer(
        self,
        invite_or_dict: str | dict[str, Any],
        *,
        verify_ping: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(self.index, SwarmMeridianIndex):
            raise ValueError("Dynamic peer joining requires Meridian to be running in P2P swarm mode")
        if isinstance(invite_or_dict, str):
            peer = decode_peer_invite(invite_or_dict)
        elif isinstance(invite_or_dict, dict):
            raw = dict(invite_or_dict)
            raw["addr"] = validate_peer_addr(str(raw.get("addr") or ""))
            peer = SwarmPeer.from_dict(raw)
        else:
            raise ValueError("Expected peer invite string or descriptor object")
        joined = self.index.add_peer(peer, verify_ping=verify_ping)
        self._clear_query_cache()
        return joined

    def bootstrap_peers(
        self,
        bootstrap_url: str,
        *,
        verify_ping: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(self.index, SwarmMeridianIndex):
            raise ValueError("Bootstrap peer discovery requires Meridian to be running in P2P swarm mode")
        summary = self.index.bootstrap_from_url(bootstrap_url, verify_ping=verify_ping)
        self._clear_query_cache()
        return summary

    def remove_peer(self, peer_id: int) -> list[dict[str, Any]]:
        if not isinstance(self.index, SwarmMeridianIndex):
            raise ValueError("Removing swarm peers requires Meridian to be running in P2P swarm mode")
        updated = self.index.remove_peer(peer_id)
        self._clear_query_cache()
        return updated

    def _get_or_load_embedder_unlocked(self) -> Any:
        if self._st_model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                self._st_model = SentenceTransformer(
                    self.embed_model,
                    truncate_dim=self.dim,
                    device=device,
                    local_files_only=True,
                )
            except OSError:
                self._st_model = SentenceTransformer(
                    self.embed_model,
                    truncate_dim=self.dim,
                    device=device,
                )
        return self._st_model

    def _get_or_load_reranker_unlocked(self) -> RustEpistemicReranker:
        if self._reranker is None:
            self._reranker = RustEpistemicReranker(RerankerConfig(top_n=48))
        return self._reranker

    def warmup(self, *, load_ai_shield: bool = True) -> dict[str, Any]:
        """Preload query embedder and AI Spam Shield models cleanly into memory."""
        with self._model_lock:
            if self._warmup_state == "ready":
                return self.status()
            self._warmup_state = "warming"
            self._warmup_error = None
            try:
                if self._custom_embedder is None:
                    self._get_or_load_embedder_unlocked()
                rr = self._get_or_load_reranker_unlocked()
                if rr._custom_relevance is None:
                    rr._load_cross_encoder()
                if load_ai_shield:
                    if rr._custom_primary is None:
                        rr._load_classifier(rr.config.primary_detector_model)
                    if rr._custom_robust is None:
                        rr._load_classifier(rr.config.robust_detector_model)
                if isinstance(self.index, ShardedMeridianIndex):
                    self.index.warmup_shards()
                elif isinstance(self.index, SwarmMeridianIndex):
                    self.index.probe_peers()
                self._warmup_state = "ready"
            except Exception as exc:  # pragma: no cover - surfaced in /api/status
                self._warmup_state = "error"
                self._warmup_error = str(exc)
        return self.status()

    def _embed_query(self, query: str) -> np.ndarray:
        if self._custom_embedder is not None:
            vec = np.asarray(self._custom_embedder(query), dtype=np.float32)
            return np.ascontiguousarray(vec)
        with self._model_lock:
            model = self._get_or_load_embedder_unlocked()
            prompt_name = "query" if "query" in getattr(model, "prompts", {}) else None
            vec = model.encode(
                [query],
                prompt_name=prompt_name,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )[0]
            return np.ascontiguousarray(vec, dtype=np.float32)

    def _rank_sqlite_candidates(
        self,
        clean_q: str,
        eligible_ids: list[int],
        docs_map: dict[int, _StoredDoc],
        *,
        use_ai_shield: bool,
        indie_only: bool,
        prefer_recent: bool,
        bm_set: set[str],
        active_lenses: Sequence[TrustLens] = (),
    ) -> tuple[list[int], dict[int, str], dict[int, bool]]:
        """Relevance-first ranking with Wikipedia/reference protection against RoBERTa false flags."""
        if not eligible_ids:
            return [], {}, {}

        spans: list[tuple[str, str, str, str]] = []
        inj_map: dict[int, bool] = {}
        snippet_kwic: dict[int, str] = {}
        ce_pairs: list[tuple[str, str]] = []

        for did in eligible_ids:
            d = docs_map[did]
            full_text = (
                f"{d.title}. {d.text}"
                if d.title and not d.text.startswith(d.title)
                else d.text
            )
            sp = extract_spans_and_kwic_rust(full_text, clean_q, max_words=90)
            spans.append(sp)
            inj_map[did] = detect_prompt_injection_rust(d.text)
            kwic = sp[3] or d.text
            snippet_kwic[did] = kwic
            ce_text = (
                f"{d.title}. {kwic}" if d.title and not kwic.startswith(d.title) else kwic
            )
            ce_pairs.append((clean_q, ce_text))

        p_min_map: dict[int, float] = {}
        radar_map: dict[int, float] = {}

        with self._model_lock:
            rr = self._get_or_load_reranker_unlocked()
            rel_logits = rr._score_relevance(ce_pairs)

            if use_ai_shield:
                untrusted_pos = [
                    pos
                    for pos, did in enumerate(eligible_ids)
                    if not _is_reference_trusted(
                        docs_map[did].source,
                        docs_map[did].domain,
                        docs_map[did].authority,
                        bm_set,
                    )
                ]
                if untrusted_pos:
                    full_clips = [spans[pos][0] or " " for pos in untrusted_pos]
                    head_clips = [spans[pos][1] or " " for pos in untrusted_pos]
                    tail_clips = [spans[pos][2] or " " for pos in untrusted_pos]
                    all_p = rr._score_primary(full_clips + head_clips + tail_clips)
                    rad_s = rr._score_robust(full_clips)
                    u_n = len(untrusted_pos)
                    for idx, pos in enumerate(untrusted_pos):
                        did = eligible_ids[pos]
                        p_min = float(min(all_p[idx], all_p[u_n + idx], all_p[2 * u_n + idx]))
                        p_min_map[did] = p_min
                        radar_map[did] = float(rad_s[idx])

        lens_res = (
            score_domains_with_lenses_rust(
                [docs_map[did].domain for did in eligible_ids],
                bookmarks=bm_set,
                active_lenses=active_lenses,
            )
            if (active_lenses or bm_set)
            else None
        )

        scored: list[tuple[float, int]] = []
        for rank, did in enumerate(eligible_ids):
            d = docs_map[did]
            rel_logit = float(rel_logits[rank])
            rel_sig = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, rel_logit / 2.5))))
            tier1_prior = 1.0 / (1.0 + 0.04 * rank)
            mdl = self._get_mdl(did)

            score = (
                0.78 * rel_sig
                + 0.08 * tier1_prior
                + 0.08 * float(d.authority)
                + 0.06 * mdl
            )
            pub_year = extract_published_year(
                d.url, d.text, source=d.source, published_ts=d.published_ts
            )
            score += freshness_adjustment(pub_year, source=d.source, prefer_recent=prefer_recent)
            if inj_map[did]:
                score -= 1.0
            slop_flagged = False
            if use_ai_shield and did in p_min_map:
                p_min = p_min_map[did]
                radar = radar_map[did]
                if (p_min < -2.0 and radar < -1.0) or (float(d.authority) < 0.4 and p_min < -4.5):
                    slop_flagged = True
                    score -= 0.55
            norm_dom = _normalize_domain(d.domain)
            is_clean = (not inj_map[did]) and (not slop_flagged)
            if lens_res is not None and is_clean:
                dom_sc = float(lens_res.domain_scores.get(norm_dom, 0.0))
                if active_lenses:
                    score += 0.22 * dom_sc
                elif norm_dom not in bm_set and dom_sc > 0.0:
                    score += 0.12 * dom_sc
                if float(d.authority) == 0.0 and lens_res.indie_boost > 0.0:
                    score += lens_res.indie_boost
            if lens_res is not None and norm_dom in lens_res.demoted_domains:
                score -= 0.25
            if norm_dom in bm_set and not inj_map[did]:
                score += 0.15
            scored.append((score, did))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        if indie_only:
            return [did for _, did in scored], snippet_kwic, inj_map

        capped: list[int] = []
        overflow: list[int] = []
        dom_counts: dict[str, int] = {}
        for _, did in scored:
            norm_dom = _normalize_domain(docs_map[did].domain)
            cnt = dom_counts.get(norm_dom, 0)
            if cnt < 3:
                capped.append(did)
                dom_counts[norm_dom] = cnt + 1
            else:
                overflow.append(did)
        return capped + overflow, snippet_kwic, inj_map

    def _get_many_combined(self, doc_ids: Sequence[int]) -> dict[int, _StoredDoc]:
        static_ids = [int(d) for d in doc_ids if int(d) < HOT_DELTA_DOC_ID_BASE]
        hot_ids = [int(d) for d in doc_ids if int(d) >= HOT_DELTA_DOC_ID_BASE]
        docs_map = self._doc_store.get_many(static_ids) if static_ids else {}
        if hot_ids and self._hot_delta_store is not None:
            for did, rec in self._hot_delta_store.get_many(hot_ids).items():
                docs_map[did] = _StoredDoc(
                    doc_id=int(rec["doc_id"]),
                    title=str(rec["title"]),
                    url=str(rec["url"]),
                    domain=str(rec["domain"]),
                    authority=float(rec["authority"]),
                    source=str(rec["source"]),
                    text=str(rec["text"]),
                    published_ts=int(rec["published_ts"]),
                )
        return docs_map

    def _filter_indie_combined(self, scan_ids: Sequence[int]) -> list[int]:
        static_scan = [int(d) for d in scan_ids if int(d) < HOT_DELTA_DOC_ID_BASE]
        hot_scan = [int(d) for d in scan_ids if int(d) >= HOT_DELTA_DOC_ID_BASE]
        allowed: set[int] = set(self._doc_store.filter_indie_ids(static_scan) if static_scan else [])
        if hot_scan and self._hot_delta_store is not None:
            allowed.update(self._hot_delta_store.filter_indie_ids(hot_scan))
        return [int(d) for d in scan_ids if int(d) in allowed]

    def _fill_reranked_block(
        self,
        session: _QuerySession,
        clean_q: str,
        *,
        use_ai_shield: bool,
        indie_only: bool,
        prefer_recent: bool,
        per_page: int,
        bm_set: set[str],
    ) -> float:
        """Pull and rank the next up-to-48 unseen candidates into `session.reranked_queue`."""
        total_raw = len(session.raw_candidate_ids)
        eligible_ids: list[int] = []
        picked_set: set[int] = set()

        if not indie_only:
            while session.raw_cursor < total_raw and len(eligible_ids) < _RERANK_BLOCK_SIZE:
                take = _RERANK_BLOCK_SIZE - len(eligible_ids)
                chunk = session.raw_candidate_ids[session.raw_cursor : session.raw_cursor + take]
                session.raw_cursor += len(chunk)
                for raw_id in chunk:
                    did = int(raw_id)
                    if did not in session.seen_doc_ids and did not in picked_set:
                        picked_set.add(did)
                        eligible_ids.append(did)
        else:
            scan_step = 256
            while session.raw_cursor < total_raw and len(eligible_ids) < _RERANK_BLOCK_SIZE:
                scan = session.raw_candidate_ids[session.raw_cursor : session.raw_cursor + scan_step]
                indie_hits = [
                    did
                    for did in self._filter_indie_combined(scan)
                    if did not in session.seen_doc_ids and did not in picked_set
                ]
                needed = _RERANK_BLOCK_SIZE - len(eligible_ids)
                if len(indie_hits) > needed:
                    taken = indie_hits[:needed]
                    eligible_ids.extend(taken)
                    picked_set.update(taken)
                    last_pos = scan.index(taken[-1])
                    session.raw_cursor += last_pos + 1
                else:
                    eligible_ids.extend(indie_hits)
                    picked_set.update(indie_hits)
                    session.raw_cursor += len(scan)

        session.eligible_found += len(eligible_ids)
        if not eligible_ids:
            return 0.0

        docs_map = self._get_many_combined(eligible_ids)
        present_ids = [did for did in eligible_ids if did in docs_map]
        if not present_ids:
            return 0.0

        ai_shield_ms = 0.0
        if self._is_sqlite_corpus and (self._custom_embedder is None or self._reranker is not None):
            t_ai0 = time.perf_counter()
            ordered_ids, _, block_inj = self._rank_sqlite_candidates(
                clean_q,
                present_ids,
                docs_map,
                use_ai_shield=use_ai_shield,
                indie_only=indie_only,
                prefer_recent=prefer_recent,
                bm_set=bm_set,
                active_lenses=session.active_lenses,
            )
            ai_shield_ms = (time.perf_counter() - t_ai0) * 1000.0
            session.inj_map.update(block_inj)
        else:
            ordered_ids = list(present_ids)
            if use_ai_shield and ordered_ids:
                t_ai0 = time.perf_counter()
                cands: list[RerankCandidate] = []
                for rank, did in enumerate(ordered_ids):
                    stored = docs_map[did]
                    rerank_text = (
                        f"{stored.title}. {stored.text}"
                        if stored.title and not stored.text.startswith(stored.title)
                        else stored.text
                    )
                    cands.append(
                        RerankCandidate(
                            doc=CrawlDocument(
                                doc_id=stored.doc_id,
                                url=stored.url,
                                domain=stored.domain,
                                authority=stored.authority,
                                text=rerank_text,
                                embedding=np.empty(0, dtype=np.float32),
                            ),
                            tier1_rank=rank,
                            tier1_mdl=self._get_mdl(did),
                        )
                    )
                with self._model_lock:
                    rr = self._get_or_load_reranker_unlocked()
                    ordered_ids = rr.rerank(clean_q, cands, top_k=len(cands))
                ai_shield_ms = (time.perf_counter() - t_ai0) * 1000.0

            for did in present_ids:
                if did not in session.inj_map:
                    session.inj_map[did] = detect_prompt_injection_rust(docs_map[did].text)

            active_lenses = session.active_lenses
            if (bm_set or active_lenses) and ordered_ids:
                safe_window = max(per_page + 8, 20)
                head_ids = ordered_ids[:safe_window]
                tail_hits = ordered_ids[safe_window:]
                if active_lenses:
                    lens_res = score_domains_with_lenses_rust(
                        [docs_map[did].domain for did in head_ids if did in docs_map],
                        bookmarks=bm_set,
                        active_lenses=active_lenses,
                    )
                    ranked_head: list[tuple[tuple[int, int, float, int], int]] = []
                    for pos, did in enumerate(head_ids):
                        doc = docs_map.get(did)
                        if doc is None:
                            continue
                        nd = _normalize_domain(doc.domain)
                        is_inj = bool(session.inj_map.get(did, False))
                        is_bm = (nd in bm_set) and not is_inj
                        dom_sc = 0.0 if is_inj else float(lens_res.domain_scores.get(nd, 0.0))
                        indie_sc = (
                            float(lens_res.indie_boost)
                            if (float(doc.authority) == 0.0 and not is_inj)
                            else 0.0
                        )
                        demote_sc = 0.5 if nd in lens_res.demoted_domains else 0.0
                        ranked_head.append(
                            (
                                (
                                    0 if not is_inj else -1,
                                    1 if is_bm else 0,
                                    round(dom_sc + indie_sc - demote_sc, 4),
                                    -pos,
                                ),
                                did,
                            )
                        )
                    ranked_head.sort(key=lambda pair: pair[0], reverse=True)
                    ordered_ids = [did for _, did in ranked_head] + tail_hits
                else:
                    bm_hits: list[int] = []
                    other_hits: list[int] = []
                    for did in head_ids:
                        doc = docs_map.get(did)
                        if doc is None:
                            continue
                        norm_dom = _normalize_domain(doc.domain)
                        if norm_dom in bm_set and not session.inj_map.get(did, False):
                            bm_hits.append(did)
                        else:
                            other_hits.append(did)
                    ordered_ids = bm_hits + other_hits + tail_hits

        for did in ordered_ids:
            if did in session.seen_doc_ids:
                continue
            doc = docs_map.get(did)
            if doc is None:
                continue
            session.seen_doc_ids.add(did)
            session.reranked_queue.append(doc)
        return ai_shield_ms

    def _get_or_create_query_session(
        self,
        clean_q: str,
        *,
        use_ai_shield: bool,
        indie_only: bool,
        prefer_recent: bool,
        verify_links: bool,
        bm_set: set[str],
        active_lenses: Sequence[TrustLens] = (),
    ) -> tuple[_QuerySession, bool, float, float]:
        lens_sig = tuple((ln.id, round(ln.weight, 3)) for ln in active_lenses)
        cache_key = (
            clean_q,
            bool(use_ai_shield),
            bool(indie_only),
            bool(prefer_recent),
            bool(verify_links),
            tuple(sorted(bm_set)),
            lens_sig,
        )
        with self._qcache_lock:
            cached = self._query_cache.get(cache_key)
            if cached is not None:
                self._query_cache.move_to_end(cache_key)
                return cached, True, 0.0, 0.0

        t_emb0 = time.perf_counter()
        q_vec = self._embed_query(clean_q)
        embed_ms = (time.perf_counter() - t_emb0) * 1000.0

        q_tokens = _TOKEN_RE.findall(clean_q.lower())
        pool_k = min(self.num_docs, _MAX_DEEP_POOL) if self.num_docs > 0 else 0

        t_rust0 = time.perf_counter()
        candidate_ids = (
            [int(x) for x in self.index.search(q_vec, q_tokens, top_k=pool_k)]
            if pool_k > 0
            else []
        )
        rust_search_ms = (time.perf_counter() - t_rust0) * 1000.0

        if self._hot_delta_store is not None and self._hot_delta_store.count() > 0:
            local_hot = self._hot_delta_store.search_vectors(q_vec, q_tokens, top_k=24)
            if local_hot:
                if prefer_recent:
                    hot_set = set(local_hot)
                    candidate_ids = local_hot + [d for d in candidate_ids if d not in hot_set]
                else:
                    seen_c = set(candidate_ids)
                    extras = [d for d in local_hot if d not in seen_c]
                    if extras:
                        candidate_ids = extras + candidate_ids

        swarm_snapshot: dict[str, Any] | None = None
        if isinstance(self.index, SwarmMeridianIndex):
            swarm_snapshot = dict(self.index.last_query_telemetry)

        new_session = _QuerySession(
            raw_candidate_ids=candidate_ids,
            swarm_info=swarm_snapshot,
            active_lenses=list(active_lenses),
        )
        with self._qcache_lock:
            existing = self._query_cache.get(cache_key)
            if existing is not None:
                self._query_cache.move_to_end(cache_key)
                return existing, True, 0.0, 0.0
            self._query_cache[cache_key] = new_session
            self._query_cache.move_to_end(cache_key)
            while len(self._query_cache) > _MAX_QUERY_CACHE:
                self._query_cache.popitem(last=False)
            return new_session, False, embed_ms, rust_search_ms

    def _embed_documents(self, texts: list[str]) -> np.ndarray:
        if self._custom_embedder is not None:
            vecs = [np.asarray(self._custom_embedder(t), dtype=np.float32) for t in texts]
            return np.vstack(vecs).astype(np.float32)
        with self._model_lock:
            model = self._get_or_load_embedder_unlocked()
            vecs = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return np.ascontiguousarray(vecs, dtype=np.float32)

    def crawl_fresh(
        self,
        *,
        topic: str | None = None,
        url: str | None = None,
        feed_url: str | None = None,
        webindex_url: str | None = None,
        max_docs: int = 10,
        pow_bits: int = 12,
        allow_loopback_webindex_for_tests: bool = False,
    ) -> dict[str, Any]:
        """Crawl fresh live pages, studies, or `/.well-known/webindex` capsules."""
        if self._hot_delta_store is None:
            raise ValueError("Live crawling requires a disk-backed SQLite corpus directory")
        eff_max = max(1, min(int(max_docs), 30))
        eff_pow = max(4, min(20, int(pow_bits)))
        if webindex_url and webindex_url.strip():
            articles = fetch_well_known_webindex(
                webindex_url.strip(),
                min_pow_bits=eff_pow,
                max_docs=eff_max,
                allow_loopback_for_tests=allow_loopback_webindex_for_tests,
            )
        elif url and url.strip():
            art, status = crawl_url_polite(url.strip())
            if art is None:
                raise ValueError(f"Could not crawl URL ({status})")
            articles = [art]
        elif feed_url and feed_url.strip():
            articles = fetch_rss_feed_items(feed_url.strip(), max_items=eff_max)
        elif topic and topic.strip():
            articles = fetch_fresh_research_for_topic(topic.strip(), max_results=eff_max)
        else:
            raise ValueError("Provide a non-empty `topic`, `url`, `feed_url`, or `webindex_url`")

        cents = getattr(self.index, "centroids", None)
        swarm_idx = self.index if isinstance(self.index, SwarmMeridianIndex) else None
        summary = ingest_articles_into_corpus(
            self._hot_delta_store,
            articles,
            embed_fn=self._embed_documents,
            atlas_centroids=cents,
            swarm_index=swarm_idx,
            pow_bits=eff_pow,
        )
        self._clear_query_cache()
        return summary

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        page: int = 1,
        per_page: int | None = None,
        use_ai_shield: bool = True,
        indie_only: bool = False,
        prefer_recent: bool = False,
        verify_links: bool | None = None,
        lenses: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        clean_q = query.strip()
        if not clean_q:
            raise ValueError("Search query cannot be empty")
        eff_page = int(page)
        if eff_page < 1 or eff_page > _MAX_PAGE:
            raise ValueError(f"Page must be between 1 and {_MAX_PAGE}")
        eff_per_page = max(1, min(int(per_page if per_page is not None else top_k), 50))
        start = (eff_page - 1) * eff_per_page
        end = eff_page * eff_per_page

        has_link_probe = self._custom_link_checker is not None or self._link_cache is not None
        if verify_links is None:
            eff_verify_links = bool(self._is_sqlite_corpus and has_link_probe)
        else:
            eff_verify_links = bool(verify_links) and has_link_probe

        t_total0 = time.perf_counter()
        bm_set = set(self.list_bookmarks())
        active_lenses = self._lens_store.get_active_lenses(override_ids=lenses)
        session, cache_hit, embed_ms, rust_search_ms = self._get_or_create_query_session(
            clean_q,
            use_ai_shield=use_ai_shield,
            indie_only=indie_only,
            prefer_recent=prefer_recent,
            verify_links=eff_verify_links,
            bm_set=bm_set,
            active_lenses=active_lenses,
        )

        ai_shield_ms = 0.0
        link_check_ms = 0.0
        probe_fn = (
            self._custom_link_checker
            if self._custom_link_checker is not None
            else (self._link_cache.check_batch if self._link_cache is not None else None)
        )

        with session.lock:
            while len(session.verified_docs) < end and not session.exhausted:
                if not session.reranked_queue:
                    if session.raw_cursor >= len(session.raw_candidate_ids):
                        session.exhausted = True
                        break
                    ai_shield_ms += self._fill_reranked_block(
                        session,
                        clean_q,
                        use_ai_shield=use_ai_shield,
                        indie_only=indie_only,
                        prefer_recent=prefer_recent,
                        per_page=eff_per_page,
                        bm_set=bm_set,
                    )
                    if not session.reranked_queue and session.raw_cursor >= len(
                        session.raw_candidate_ids
                    ):
                        session.exhausted = True
                        break
                    continue

                if eff_verify_links and probe_fn is not None:
                    needed = end - len(session.verified_docs)
                    batch_n = min(len(session.reranked_queue), max(needed + 6, 16), 48)
                    batch_docs = [session.reranked_queue.popleft() for _ in range(batch_n)]
                    t_lk0 = time.perf_counter()
                    status_map = probe_fn([d.url for d in batch_docs])
                    link_check_ms += (time.perf_counter() - t_lk0) * 1000.0
                    for d in batch_docs:
                        if status_map.get(d.url, True):
                            session.verified_docs.append(d)
                        else:
                            session.dead_links_hidden += 1
                else:
                    take = min(len(session.reranked_queue), end - len(session.verified_docs))
                    for _ in range(take):
                        session.verified_docs.append(session.reranked_queue.popleft())

                session.exhausted = (
                    session.raw_cursor >= len(session.raw_candidate_ids)
                    and len(session.reranked_queue) == 0
                )

            page_docs = list(session.verified_docs[start:end])
            dead_links_hidden = session.dead_links_hidden
            verified_count = len(session.verified_docs)
            raw_total = len(session.raw_candidate_ids)
            raw_cursor = session.raw_cursor
            eligible_found = session.eligible_found
            queued_n = len(session.reranked_queue)
            exhausted = session.exhausted
            inj_snapshot = {d.doc_id: session.inj_map.get(d.doc_id, False) for d in page_docs}

        results: list[dict[str, Any]] = []
        for idx, doc in enumerate(page_docs):
            norm_dom = _normalize_domain(doc.domain)
            _, _, _, kwic = extract_spans_and_kwic_rust(doc.text, clean_q, max_words=55)
            snippet = kwic or " ".join(doc.text.split()[:55])
            pub_year = extract_published_year(
                doc.url, doc.text, source=doc.source, published_ts=doc.published_ts
            )
            inj_flag = inj_snapshot.get(
                doc.doc_id, detect_prompt_injection_rust(doc.text)
            )
            matched_lenses = (
                [
                    lens.name
                    for lens in active_lenses
                    if domain_matches_lens(norm_dom, lens)
                ]
                if not inj_flag
                else []
            )
            results.append(
                {
                    "rank": start + idx + 1,
                    "doc_id": int(doc.doc_id),
                    "title": doc.title or doc.domain,
                    "source": doc.source,
                    "domain": doc.domain,
                    "normalized_domain": norm_dom,
                    "url": _sanitize_http_url(doc.url),
                    "snippet": snippet,
                    "published_year": pub_year,
                    "is_fresh_delta": bool(
                        doc.source == "live_delta" or doc.doc_id >= HOT_DELTA_DOC_ID_BASE
                    ),
                    "is_indie": float(doc.authority) == 0.0,
                    "is_bookmarked": norm_dom in bm_set,
                    "matched_lenses": matched_lenses,
                    "originality_score": round(self._get_mdl(doc.doc_id), 3),
                    "injection_flagged": inj_flag,
                }
            )

        if exhausted:
            estimated_total = verified_count
        else:
            remaining_raw = max(0, raw_total - raw_cursor)
            if indie_only and raw_cursor > 0:
                est_rem_eligible = remaining_raw * (eligible_found / raw_cursor)
            else:
                est_rem_eligible = float(remaining_raw)
            est_eligible_rem_total = queued_n + est_rem_eligible
            checked_total = verified_count + dead_links_hidden
            if eff_verify_links and checked_total > 0:
                live_rate = verified_count / checked_total
                est_rem_live = round(est_eligible_rem_total * live_rate)
            else:
                est_rem_live = round(est_eligible_rem_total)
            estimated_total = max(verified_count + 1, verified_count + int(est_rem_live))

        has_prev = eff_page > 1
        has_more = (verified_count > end) or (not exhausted)
        total_pages = max(1, math.ceil(estimated_total / eff_per_page))
        if has_more:
            total_pages = max(total_pages, eff_page + 1)

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        payload: dict[str, Any] = {
            "query": clean_q,
            "total_docs": self.num_docs,
            "page": eff_page,
            "per_page": eff_per_page,
            "total_results": estimated_total,
            "total_results_exact": bool(exhausted),
            "total_pages": total_pages,
            "has_prev": has_prev,
            "has_more": has_more,
            "cached_query": cache_hit,
            "use_ai_shield": bool(use_ai_shield),
            "indie_only": bool(indie_only),
            "prefer_recent": bool(prefer_recent),
            "verify_links": bool(eff_verify_links),
            "dead_links_hidden": dead_links_hidden,
            "hot_deltas_count": (
                self._hot_delta_store.count() if self._hot_delta_store is not None else 0
            ),
            "active_lenses": [
                {"id": ln.id, "name": ln.name, "weight": ln.weight} for ln in active_lenses
            ],
            "timings": {
                "embed_ms": round(embed_ms, 2),
                "rust_search_ms": round(rust_search_ms, 2),
                "ai_shield_ms": round(ai_shield_ms, 2),
                "link_check_ms": round(link_check_ms, 2),
                "total_ms": round(total_ms, 2),
            },
            "results": results,
        }
        if session.swarm_info is not None:
            payload["swarm"] = dict(session.swarm_info)
        return payload

    def synthesize(
        self,
        query: str,
        *,
        results: Sequence[dict[str, Any]] | None = None,
        followup: str | None = None,
        max_sources: int = 5,
        top_k: int = 8,
        use_ai_shield: bool = True,
        indie_only: bool = False,
        prefer_recent: bool = False,
        verify_links: bool | None = None,
        lenses: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Generate a private cited AI answer from top verified search results."""
        clean_q = query.strip()
        if not clean_q:
            raise ValueError("Search query cannot be empty")
        if results is None:
            search_res = self.search(
                clean_q,
                top_k=max(1, min(int(top_k), 12)),
                page=1,
                use_ai_shield=use_ai_shield,
                indie_only=indie_only,
                prefer_recent=prefer_recent,
                verify_links=verify_links,
                lenses=lenses,
            )
            source_items = list(search_res.get("results") or [])
        else:
            source_items = list(results)
        return self._synthesizer.synthesize(
            clean_q,
            source_items,
            followup=followup,
            max_sources=max_sources,
        )

    def status(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "corpus": self.corpus_label,
            "num_docs": self.num_docs,
            "dim": self.dim,
            "total_index_bytes": self.total_index_bytes,
            "bytes_per_page": self.bytes_per_page,
            "embed_model": self.embed_model,
            "warmup_state": self._warmup_state,
            "warmup_error": self._warmup_error,
            "bookmarks": self.list_bookmarks(),
            "active_lenses": [
                {"id": ln.id, "name": ln.name, "weight": ln.weight}
                for ln in self._lens_store.get_active_lenses()
            ],
            "synthesizer": self._synthesizer.status_info(),
            "hot_deltas_count": (
                self._hot_delta_store.count() if self._hot_delta_store is not None else 0
            ),
            "rust_engines": [
                "meridian-compress",
                "meridian-net",
                "meridian-crawl",
                "meridian-rank",
            ],
        }
        if isinstance(self.index, (ShardedMeridianIndex, SwarmMeridianIndex)):
            payload.update(self.index.status_metadata())
        else:
            payload["sharded"] = False
        return payload

    def close(self) -> None:
        self._clear_query_cache()
        self._synthesizer.close()
        if isinstance(self.index, (ShardedMeridianIndex, SwarmMeridianIndex)):
            self.index.close()
        if self._hot_delta_store is not None:
            self._hot_delta_store.close()
        self._doc_store.close()
        with self._model_lock:
            self._st_model = None
            if self._owns_reranker and self._reranker is not None:
                self._reranker.close()
                self._reranker = None
            elif self._reranker is not None:
                self._reranker.close()
