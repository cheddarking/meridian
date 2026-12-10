"""Shared local search, warm neural caching, and Grassroots bookmark trust engine."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import numpy as np

from meridian_app.link_health import LinkHealthCache
from meridian_app.sharded_index import ShardedMeridianIndex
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
    """Prefer the 10M sharded seed when ready, then 1M clean seed, then 50k fallback."""
    seed_10m = Path("data/seed_10m")
    if (seed_10m / "atlas.json").is_file() and (seed_10m / "docs.sqlite").is_file():
        return seed_10m
    seed_1m = Path("data/seed_1m")
    if (seed_1m / "docs.sqlite").is_file():
        return seed_1m
    return Path("data/real_50k")


def _sanitize_http_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return parsed.geturl()
    return ""


def _normalize_domain(domain: str) -> str:
    d = domain.strip().lower()
    if "://" in d:
        d = urlparse(d).netloc
    d = d.split("/")[0].split(":")[0].strip()
    if d.startswith("www."):
        d = d[4:]
    return d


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
            conn = sqlite3.connect(uri, uri=True, timeout=30.0)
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
        placeholders = ",".join("?" for _ in unique_ids)
        sql = (
            f"SELECT doc_id, title, url, domain, authority, source, text "
            f"FROM docs WHERE doc_id IN ({placeholders});"
        )
        rows = self._get_conn().execute(sql, unique_ids).fetchall()
        out: dict[int, _StoredDoc] = {}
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

    def close(self) -> None:
        with self._lock:
            for conn in self._conns:
                conn.close()
            self._conns.clear()
        if hasattr(self._local, "conn"):
            delattr(self._local, "conn")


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
        index: MeridianIndex | ShardedMeridianIndex,
        doc_store: _MemoryDocStore | _SqliteDocStore,
        total_index_bytes: int,
        embed_model: str = _DEFAULT_EMBED_MODEL,
        corpus_label: str = "in-memory",
        bookmarks_path: Path | None = None,
        link_cache_path: Path | None = None,
        link_checker: Callable[[Sequence[str]], dict[str, bool]] | None = None,
        query_embedder: Callable[[str], np.ndarray] | None = None,
        reranker: RustEpistemicReranker | None = None,
    ) -> None:
        self.index = index
        self.dim = int(index.dim)
        self._doc_store = doc_store
        self._is_sqlite_corpus = isinstance(doc_store, _SqliteDocStore)
        self._is_sharded = isinstance(index, ShardedMeridianIndex)

        if isinstance(index, ShardedMeridianIndex):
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

        self._custom_link_checker = link_checker
        self._link_cache = (
            LinkHealthCache(link_cache_path)
            if (link_checker is None and link_cache_path is not None)
            else None
        )

        self._model_lock = threading.Lock()
        self._custom_embedder = query_embedder
        self._st_model: Any = None
        self._reranker: RustEpistemicReranker | None = reranker
        self._owns_reranker = reranker is None
        self._warmup_state: str = (
            "ready" if (query_embedder is not None and reranker is not None) else "idle"
        )
        self._warmup_error: str | None = None

    def _get_mdl(self, doc_id: int) -> float:
        if isinstance(self.index, ShardedMeridianIndex):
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
    ) -> MeridianSearchEngine:
        cdir = Path(corpus_dir) if corpus_dir is not None else default_corpus_dir()
        embed_model = _DEFAULT_EMBED_MODEL
        manifest: dict[str, Any] = {}
        manifest_path = cdir / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            embed_model = str(manifest.get("embed_model", embed_model))

        bm_path = bookmarks_path if bookmarks_path is not None else (cdir / ".meridian_bookmarks.json")
        db_path = cdir / "docs.sqlite"
        if db_path.is_file():
            lk_path = (
                link_cache_path
                if link_cache_path is not None
                else (cdir / ".meridian_link_cache.json")
            )
            doc_store = _SqliteDocStore(db_path)
            if (cdir / "atlas.json").is_file() and (cdir / "atlas_centroids.f32.npy").is_file():
                sharded_idx = ShardedMeridianIndex(cdir)
                return cls(
                    index=sharded_idx,
                    doc_store=doc_store,
                    total_index_bytes=sharded_idx.total_index_bytes,
                    embed_model=embed_model,
                    corpus_label=str(cdir),
                    bookmarks_path=bm_path,
                    link_cache_path=lk_path,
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
            return list(self._bookmarks)

    def remove_bookmark(self, domain: str) -> list[str]:
        norm = _normalize_domain(domain)
        with self._bm_lock:
            self._bookmarks = [d for d in self._bookmarks if d != norm]
            self._save_bookmarks_unlocked()
            return list(self._bookmarks)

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
        bm_set: set[str],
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
            if inj_map[did]:
                score -= 1.0
            if use_ai_shield and did in p_min_map:
                p_min = p_min_map[did]
                radar = radar_map[did]
                if (p_min < -2.0 and radar < -1.0) or (float(d.authority) < 0.4 and p_min < -4.5):
                    score -= 0.55
            if _normalize_domain(d.domain) in bm_set and not inj_map[did]:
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

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        use_ai_shield: bool = True,
        indie_only: bool = False,
        verify_links: bool | None = None,
    ) -> dict[str, Any]:
        clean_q = query.strip()
        if not clean_q:
            raise ValueError("Search query cannot be empty")
        eff_k = max(1, min(int(top_k), 50))

        t_total0 = time.perf_counter()

        t_emb0 = time.perf_counter()
        q_vec = self._embed_query(clean_q)
        embed_ms = (time.perf_counter() - t_emb0) * 1000.0

        q_tokens = _TOKEN_RE.findall(clean_q.lower())
        pool_k = (
            64
            if self._is_sqlite_corpus
            else (48 if (use_ai_shield or indie_only or eff_k > 10) else max(24, eff_k))
        )

        t_rust0 = time.perf_counter()
        candidate_ids = self.index.search(q_vec, q_tokens, top_k=pool_k)
        rust_search_ms = (time.perf_counter() - t_rust0) * 1000.0

        docs_map = self._doc_store.get_many(candidate_ids)
        bm_set = set(self.list_bookmarks())

        ai_shield_ms = 0.0
        inj_map: dict[int, bool] = {}

        if self._is_sqlite_corpus and (self._custom_embedder is None or self._reranker is not None):
            eligible_ids = [
                did
                for did in candidate_ids
                if did in docs_map and (not indie_only or float(docs_map[did].authority) == 0.0)
            ][:48]
            t_ai0 = time.perf_counter()
            ordered_ids, _, inj_map = self._rank_sqlite_candidates(
                clean_q,
                eligible_ids,
                docs_map,
                use_ai_shield=use_ai_shield,
                indie_only=indie_only,
                bm_set=bm_set,
            )
            ai_shield_ms = (time.perf_counter() - t_ai0) * 1000.0
        else:
            ordered_ids = list(candidate_ids)
            if use_ai_shield and ordered_ids:
                t_ai0 = time.perf_counter()
                cands: list[RerankCandidate] = []
                for rank, did in enumerate(ordered_ids[:48]):
                    stored = docs_map.get(did)
                    if stored is None:
                        continue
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

            # Legacy bookmark promotion for synthetic / 50k JSONL datasets
            if bm_set and ordered_ids:
                safe_window = max(eff_k + 8, 20)
                bm_hits: list[int] = []
                other_hits: list[int] = []
                tail_hits = ordered_ids[safe_window:]
                for did in ordered_ids[:safe_window]:
                    doc = docs_map.get(did)
                    if doc is None:
                        continue
                    norm_dom = _normalize_domain(doc.domain)
                    if norm_dom in bm_set and not detect_prompt_injection_rust(doc.text):
                        bm_hits.append(did)
                    else:
                        other_hits.append(did)
                ordered_ids = bm_hits + other_hits + tail_hits

        filtered_docs: list[_StoredDoc] = []
        seen: set[int] = set()
        for did in ordered_ids:
            if did in seen:
                continue
            doc = docs_map.get(did)
            if doc is None:
                continue
            seen.add(did)
            if indie_only and float(doc.authority) != 0.0:
                continue
            filtered_docs.append(doc)

        has_link_probe = self._custom_link_checker is not None or self._link_cache is not None
        if verify_links is None:
            eff_verify_links = bool(self._is_sqlite_corpus and has_link_probe)
        else:
            eff_verify_links = bool(verify_links) and has_link_probe

        dead_links_hidden = 0
        link_check_ms = 0.0
        selected_docs: list[_StoredDoc]
        if eff_verify_links and filtered_docs:
            t_lk0 = time.perf_counter()
            probe_fn = (
                self._custom_link_checker
                if self._custom_link_checker is not None
                else self._link_cache.check_batch  # type: ignore[union-attr]
            )
            first_n = min(len(filtered_docs), max(eff_k + 8, 18))
            status_map = probe_fn([d.url for d in filtered_docs[:first_n]])
            selected_docs = []
            for d in filtered_docs[:first_n]:
                if status_map.get(d.url, True):
                    selected_docs.append(d)
                else:
                    dead_links_hidden += 1

            if len(selected_docs) < eff_k and first_n < len(filtered_docs):
                second_batch = filtered_docs[first_n : min(len(filtered_docs), first_n + 16)]
                status_map2 = probe_fn([d.url for d in second_batch])
                for d in second_batch:
                    if status_map2.get(d.url, True):
                        selected_docs.append(d)
                    else:
                        dead_links_hidden += 1
            link_check_ms = (time.perf_counter() - t_lk0) * 1000.0
        else:
            selected_docs = filtered_docs

        results: list[dict[str, Any]] = []
        for doc in selected_docs[:eff_k]:
            norm_dom = _normalize_domain(doc.domain)
            _, _, _, kwic = extract_spans_and_kwic_rust(doc.text, clean_q, max_words=55)
            snippet = kwic or " ".join(doc.text.split()[:55])
            results.append(
                {
                    "rank": len(results) + 1,
                    "doc_id": int(doc.doc_id),
                    "title": doc.title or doc.domain,
                    "source": doc.source,
                    "domain": doc.domain,
                    "normalized_domain": norm_dom,
                    "url": _sanitize_http_url(doc.url),
                    "snippet": snippet,
                    "is_indie": float(doc.authority) == 0.0,
                    "is_bookmarked": norm_dom in bm_set,
                    "originality_score": round(self._get_mdl(doc.doc_id), 3),
                    "injection_flagged": inj_map.get(
                        doc.doc_id, detect_prompt_injection_rust(doc.text)
                    ),
                }
            )

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        return {
            "query": clean_q,
            "total_docs": self.num_docs,
            "use_ai_shield": bool(use_ai_shield),
            "indie_only": bool(indie_only),
            "verify_links": bool(eff_verify_links),
            "dead_links_hidden": dead_links_hidden,
            "timings": {
                "embed_ms": round(embed_ms, 2),
                "rust_search_ms": round(rust_search_ms, 2),
                "ai_shield_ms": round(ai_shield_ms, 2),
                "link_check_ms": round(link_check_ms, 2),
                "total_ms": round(total_ms, 2),
            },
            "results": results,
        }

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
            "rust_engines": [
                "meridian-compress",
                "meridian-net",
                "meridian-crawl",
                "meridian-rank",
            ],
        }
        if isinstance(self.index, ShardedMeridianIndex):
            payload.update(self.index.status_metadata())
        else:
            payload["sharded"] = False
        return payload

    def close(self) -> None:
        if isinstance(self.index, ShardedMeridianIndex):
            self.index.close()
        self._doc_store.close()
        with self._model_lock:
            self._st_model = None
            if self._owns_reranker and self._reranker is not None:
                self._reranker.close()
                self._reranker = None
            elif self._reranker is not None:
                self._reranker.close()
