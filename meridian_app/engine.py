"""Shared local search, warm neural caching, and Grassroots bookmark trust engine."""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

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


class MeridianSearchEngine:
    """Thread-safe local search engine backed by Rust `meridian-compress` and `meridian-rank`."""

    def __init__(
        self,
        *,
        index: MeridianIndex,
        crawl_docs: list[CrawlDocument],
        total_index_bytes: int,
        embed_model: str = _DEFAULT_EMBED_MODEL,
        corpus_label: str = "in-memory",
        bookmarks_path: Path | None = None,
        query_embedder: Callable[[str], np.ndarray] | None = None,
        reranker: RustEpistemicReranker | None = None,
    ) -> None:
        self.index = index
        self.dim = int(index.dim)
        self.docs_by_id: dict[int, CrawlDocument] = {int(d.doc_id): d for d in crawl_docs}
        self.mdl_by_id: dict[int, float] = {
            int(did): float(m) for did, m in zip(index.doc_ids, index.mdl_surprisals)
        }
        self.total_index_bytes = int(total_index_bytes)
        self.num_docs = len(crawl_docs)
        self.bytes_per_page = round(self.total_index_bytes / max(1, self.num_docs), 3)
        self.embed_model = embed_model
        self.corpus_label = corpus_label

        self._bookmarks_path = bookmarks_path
        self._bm_lock = threading.Lock()
        self._bookmarks: list[str] = self._load_bookmarks_unlocked()

        self._model_lock = threading.Lock()
        self._custom_embedder = query_embedder
        self._st_model: Any = None
        self._reranker: RustEpistemicReranker | None = reranker
        self._owns_reranker = reranker is None
        self._warmup_state: str = (
            "ready" if (query_embedder is not None and reranker is not None) else "idle"
        )
        self._warmup_error: str | None = None

    @classmethod
    def from_corpus_dir(
        cls,
        corpus_dir: Path | str = Path("data/real_50k"),
        *,
        bookmarks_path: Path | None = None,
    ) -> MeridianSearchEngine:
        cdir = Path(corpus_dir)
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
        embed_model = _DEFAULT_EMBED_MODEL
        manifest_path = cdir / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            embed_model = str(manifest.get("embed_model", embed_model))

        bm_path = bookmarks_path if bookmarks_path is not None else (cdir / ".meridian_bookmarks.json")
        return cls(
            index=reloaded,
            crawl_docs=crawl_docs,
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
            crawl_docs=crawl_docs,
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
                if load_ai_shield:
                    rr = self._get_or_load_reranker_unlocked()
                    if rr._custom_relevance is None:
                        rr._load_cross_encoder()
                    if rr._custom_primary is None:
                        rr._load_classifier(rr.config.primary_detector_model)
                    if rr._custom_robust is None:
                        rr._load_classifier(rr.config.robust_detector_model)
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

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        use_ai_shield: bool = True,
        indie_only: bool = False,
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
        pool_k = 48 if (use_ai_shield or indie_only or eff_k > 10) else max(24, eff_k)

        t_rust0 = time.perf_counter()
        candidate_ids = self.index.search(q_vec, q_tokens, top_k=pool_k)
        rust_search_ms = (time.perf_counter() - t_rust0) * 1000.0

        ai_shield_ms = 0.0
        ordered_ids = list(candidate_ids)
        if use_ai_shield and ordered_ids:
            t_ai0 = time.perf_counter()
            cands = [
                RerankCandidate(
                    doc=self.docs_by_id[did],
                    tier1_rank=rank,
                    tier1_mdl=self.mdl_by_id.get(did, 0.5),
                )
                for rank, did in enumerate(ordered_ids[:48])
                if did in self.docs_by_id
            ]
            with self._model_lock:
                rr = self._get_or_load_reranker_unlocked()
                ordered_ids = rr.rerank(clean_q, cands, top_k=len(cands))
            ai_shield_ms = (time.perf_counter() - t_ai0) * 1000.0

        bm_set = set(self.list_bookmarks())

        # Promote bookmarked sites within top quality window (never elevate flagged prompt injections)
        if bm_set and ordered_ids:
            safe_window = max(eff_k + 8, 20)
            bm_hits: list[int] = []
            other_hits: list[int] = []
            tail_hits = ordered_ids[safe_window:]
            for did in ordered_ids[:safe_window]:
                doc = self.docs_by_id.get(did)
                if doc is None:
                    continue
                norm_dom = _normalize_domain(doc.domain)
                if norm_dom in bm_set and not detect_prompt_injection_rust(doc.text):
                    bm_hits.append(did)
                else:
                    other_hits.append(did)
            ordered_ids = bm_hits + other_hits + tail_hits

        results: list[dict[str, Any]] = []
        seen: set[int] = set()
        for did in ordered_ids:
            if did in seen:
                continue
            doc = self.docs_by_id.get(did)
            if doc is None:
                continue
            seen.add(did)

            is_indie = float(doc.authority) == 0.0
            if indie_only and not is_indie:
                continue

            norm_dom = _normalize_domain(doc.domain)
            _, _, _, kwic = extract_spans_and_kwic_rust(doc.text, clean_q, max_words=55)
            snippet = kwic or " ".join(doc.text.split()[:55])
            results.append(
                {
                    "rank": len(results) + 1,
                    "doc_id": int(doc.doc_id),
                    "domain": doc.domain,
                    "normalized_domain": norm_dom,
                    "url": _sanitize_http_url(doc.url),
                    "snippet": snippet,
                    "is_indie": is_indie,
                    "is_bookmarked": norm_dom in bm_set,
                    "originality_score": round(self.mdl_by_id.get(did, 0.5), 3),
                    "injection_flagged": detect_prompt_injection_rust(doc.text),
                }
            )
            if len(results) >= eff_k:
                break

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        return {
            "query": clean_q,
            "total_docs": self.num_docs,
            "use_ai_shield": bool(use_ai_shield),
            "indie_only": bool(indie_only),
            "timings": {
                "embed_ms": round(embed_ms, 2),
                "rust_search_ms": round(rust_search_ms, 2),
                "ai_shield_ms": round(ai_shield_ms, 2),
                "total_ms": round(total_ms, 2),
            },
            "results": results,
        }

    def status(self) -> dict[str, Any]:
        return {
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

    def close(self) -> None:
        with self._model_lock:
            self._st_model = None
            if self._owns_reranker and self._reranker is not None:
                self._reranker.close()
                self._reranker = None
            elif self._reranker is not None:
                self._reranker.close()
