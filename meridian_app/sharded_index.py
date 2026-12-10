"""Tier-0B Semantic Atlas router and multi-shard MRD2 builder/loader."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from oracle1.rust_bridge import MeridianIndex

_ATLAS_FILENAME = "atlas.json"
_CENTROIDS_FILENAME = "atlas_centroids.f32.npy"
_MDL_U8_FILENAME = "mdl_surprisals.u8.npy"
_ASSIGNMENTS_FILENAME = "shard_assignments.u16.npy"


def _atomic_save_npy(target: Path, arr: np.ndarray) -> None:
    tmp = target.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
    tmp.replace(target)


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(target)


def _pack_byte_chunks(chunks: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.empty(len(chunks) + 1, dtype=np.uint64)
    offsets[0] = 0
    total = 0
    for pos, raw in enumerate(chunks, start=1):
        total += len(raw)
        offsets[pos] = total
    joined = b"".join(chunks)
    buf = np.frombuffer(joined, dtype=np.uint8) if joined else np.empty(0, dtype=np.uint8)
    return buf, offsets


class ShardedMeridianIndex:
    """Lazy-loading multi-shard Semantic Atlas routing queries across independent `.mrd2` slices."""

    def __init__(
        self,
        corpus_dir: Path | str,
        *,
        max_loaded_shards: int = 16,
    ) -> None:
        self._dir = Path(corpus_dir)
        atlas_path = self._dir / _ATLAS_FILENAME
        centroids_path = self._dir / _CENTROIDS_FILENAME
        if not atlas_path.is_file() or not centroids_path.is_file():
            raise FileNotFoundError(
                f"Expected {_ATLAS_FILENAME} and {_CENTROIDS_FILENAME} in {self._dir}"
            )

        self.atlas: dict[str, Any] = json.loads(atlas_path.read_text(encoding="utf-8"))
        self.dim = int(self.atlas["dim"])
        self.num_docs = int(self.atlas["num_docs"])
        self.num_shards = int(self.atlas["num_shards"])
        self.default_shard_probe = int(self.atlas.get("default_shard_probe", 3))
        self.total_index_bytes = int(self.atlas["total_index_bytes"])
        self.bytes_per_page = float(self.atlas["bytes_per_page"])

        shards_raw = sorted(self.atlas["shards"], key=lambda s: int(s["shard_id"]))
        self._shard_paths: list[Path] = [self._dir / str(s["file"]) for s in shards_raw]
        if len(self._shard_paths) != self.num_shards:
            raise ValueError("Shard count mismatch in atlas.json")

        cents = np.asarray(np.load(centroids_path), dtype=np.float32)
        norms = np.linalg.norm(cents, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        self.centroids: np.ndarray = np.ascontiguousarray(cents / norms, dtype=np.float32)

        mdl_path = self._dir / _MDL_U8_FILENAME
        self._mdl_u8: np.ndarray | None = (
            np.load(mdl_path, mmap_mode="r") if mdl_path.is_file() else None
        )

        self.max_loaded_shards = max(1, int(max_loaded_shards))
        self._cache: OrderedDict[int, MeridianIndex] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._shard_locks: list[threading.Lock] = [
            threading.Lock() for _ in range(self.num_shards)
        ]
        self._pool = ThreadPoolExecutor(max_workers=min(8, max(2, self.num_shards)))

    def _get_or_load_shard(self, shard_id: int) -> MeridianIndex:
        with self._cache_lock:
            cached = self._cache.get(shard_id)
            if cached is not None:
                self._cache.move_to_end(shard_id)
                return cached

        with self._shard_locks[shard_id]:
            with self._cache_lock:
                cached = self._cache.get(shard_id)
                if cached is not None:
                    self._cache.move_to_end(shard_id)
                    return cached

            blob = self._shard_paths[shard_id].read_bytes()
            shard_idx = MeridianIndex.deserialize(blob)

            with self._cache_lock:
                self._cache[shard_id] = shard_idx
                self._cache.move_to_end(shard_id)
                while len(self._cache) > self.max_loaded_shards:
                    self._cache.popitem(last=False)
                return shard_idx

    def warmup_shards(self, limit: int | None = None) -> int:
        """Deserialize shards concurrently into the LRU cache."""
        target = min(
            self.num_shards,
            self.max_loaded_shards if limit is None else max(1, int(limit)),
        )
        list(self._pool.map(self._get_or_load_shard, range(target)))
        with self._cache_lock:
            return len(self._cache)

    def get_mdl(self, doc_id: int) -> float:
        """O(1) originality score lookup backed by mmap `mdl_surprisals.u8.npy`."""
        if self._mdl_u8 is not None and 0 <= doc_id < len(self._mdl_u8):
            return float(int(self._mdl_u8[doc_id])) / 255.0
        return 0.5

    def status_metadata(self) -> dict[str, Any]:
        with self._cache_lock:
            loaded = len(self._cache)
        return {
            "sharded": True,
            "num_shards": self.num_shards,
            "shards_loaded": loaded,
            "shard_probe": self.default_shard_probe,
        }

    def search(
        self,
        query_vec: np.ndarray,
        query_tokens: Sequence[str],
        top_k: int = 64,
        shard_n_probe: int | None = None,
    ) -> list[int]:
        """Route query to top matching Semantic Atlas slices concurrently and fuse ranks."""
        if self.num_docs == 0 or self.num_shards == 0 or top_k <= 0:
            return []

        q = np.ascontiguousarray(np.asarray(query_vec, dtype=np.float32))
        if q.shape[0] != self.dim:
            raise ValueError(f"Expected query dim {self.dim}, got {q.shape[0]}")
        q_norm = float(np.linalg.norm(q))
        if q_norm > 1e-12:
            q = q / q_norm

        sims = self.centroids @ q
        n_probe = min(self.num_shards, max(1, int(shard_n_probe or self.default_shard_probe)))
        probed_ids = [int(x) for x in np.argsort(-sims)[:n_probe].tolist()]

        loaded = list(self._pool.map(self._get_or_load_shard, probed_ids))
        per_shard_k = max(32, int(top_k))
        tok_list = [str(t) for t in query_tokens]

        def _search_one(args: tuple[int, MeridianIndex]) -> tuple[int, list[int]]:
            sid, idx = args
            return sid, idx.search(q, tok_list, top_k=per_shard_k)

        per_shard_results = list(self._pool.map(_search_one, zip(probed_ids, loaded)))

        fused_scores: dict[int, float] = {}
        for sid, doc_ids in per_shard_results:
            shard_aff = max(0.0, float(sims[sid]))
            for local_rank, did in enumerate(doc_ids):
                score = 0.35 * shard_aff + 0.65 / (1.0 + 0.12 * local_rank)
                prev = fused_scores.get(did)
                if prev is None or score > prev:
                    fused_scores[did] = score

        ranked = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)
        return [int(did) for did, _ in ranked[: int(top_k)]]

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        with self._cache_lock:
            self._cache.clear()
        self._mdl_u8 = None


def build_sharded_atlas_from_sqlite(
    corpus_dir: Path | str,
    *,
    num_shards: int = 16,
    default_shard_probe: int = 3,
    embed_model: str = "Snowflake/snowflake-arctic-embed-m-v1.5",
    web_dump: str = "CC-MAIN-2025-26",
    seed: int = 1337,
) -> dict[str, Any]:
    """Cluster `docs.sqlite` + `embeddings.fp16.npy` into K independent MRD2 slices."""
    cdir = Path(corpus_dir)
    db_path = cdir / "docs.sqlite"
    emb_path = cdir / "embeddings.fp16.npy"
    if not db_path.is_file() or not emb_path.is_file():
        raise FileNotFoundError(f"Expected docs.sqlite and embeddings.fp16.npy in {cdir}")

    t0 = time.perf_counter()
    mm = np.load(emb_path, mmap_mode="r")
    dim = int(mm.shape[1])

    conn = sqlite3.connect(str(db_path), timeout=120.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        n_rows, min_id, max_id = conn.execute(
            "SELECT COUNT(*), COALESCE(MIN(doc_id), 0), COALESCE(MAX(doc_id), -1) FROM docs;"
        ).fetchone()
        n_rows = int(n_rows)
        if n_rows == 0:
            raise ValueError("Cannot build sharded atlas on empty docs.sqlite")
        if int(min_id) != 0 or int(max_id) != n_rows - 1:
            raise ValueError("docs.sqlite doc_id values must be contiguous 0..n_rows-1")
        if mm.shape[0] < n_rows:
            raise ValueError(f"embeddings.fp16.npy rows ({mm.shape[0]}) < docs.sqlite rows ({n_rows})")

        eff_shards = max(1, min(int(num_shards), n_rows))
        eff_probe = min(eff_shards, max(1, int(default_shard_probe)))

        # 1. Deterministic Spherical K-means on up to 200k vectors
        rng = np.random.default_rng(seed)
        sample_n = min(n_rows, 200_000)
        if n_rows > sample_n:
            sample_idx = np.sort(rng.choice(n_rows, size=sample_n, replace=False))
            x_sample = np.asarray(mm[sample_idx], dtype=np.float32)
        else:
            x_sample = np.asarray(mm[:n_rows], dtype=np.float32)

        x_norms = np.linalg.norm(x_sample, axis=1, keepdims=True)
        x_sample = np.ascontiguousarray(x_sample / np.maximum(x_norms, 1e-12), dtype=np.float32)

        init_picks = rng.choice(sample_n, size=eff_shards, replace=False)
        centroids = np.ascontiguousarray(x_sample[init_picks], dtype=np.float32)
        for _ in range(25):
            sims = x_sample @ centroids.T
            labels = np.argmax(sims, axis=1)
            new_c = np.empty_like(centroids)
            for sid in range(eff_shards):
                mask = labels == sid
                if np.any(mask):
                    vec = x_sample[mask].sum(axis=0)
                    vnorm = float(np.linalg.norm(vec))
                    new_c[sid] = vec / max(vnorm, 1e-12)
                else:
                    refill = int(rng.integers(0, sample_n))
                    new_c[sid] = x_sample[refill]
            centroids = new_c
        del x_sample

        # 2. Assign all N vectors in bounded 250k chunks
        assignments = np.empty(n_rows, dtype=np.uint16)
        assign_batch = 250_000
        for start in range(0, n_rows, assign_batch):
            end = min(n_rows, start + assign_batch)
            blk = np.asarray(mm[start:end], dtype=np.float32)
            b_norms = np.linalg.norm(blk, axis=1, keepdims=True)
            blk = blk / np.maximum(b_norms, 1e-12)
            sims = blk @ centroids.T
            assignments[start:end] = np.argmax(sims, axis=1).astype(np.uint16)

        _atomic_save_npy(cdir / _CENTROIDS_FILENAME, centroids)
        _atomic_save_npy(cdir / _ASSIGNMENTS_FILENAME, assignments)

        # 3. Populate indexed shard_map in SQLite cleanly for fast slice queries
        conn.execute("DROP TABLE IF EXISTS shard_map;")
        conn.execute(
            "CREATE TABLE shard_map (doc_id INTEGER PRIMARY KEY, shard_id INTEGER NOT NULL);"
        )
        map_chunk = 100_000
        with conn:
            for start in range(0, n_rows, map_chunk):
                end = min(n_rows, start + map_chunk)
                pairs = list(zip(range(start, end), assignments[start:end].tolist()))
                conn.executemany(
                    "INSERT INTO shard_map (doc_id, shard_id) VALUES (?, ?);",
                    pairs,
                )
            conn.execute("CREATE INDEX idx_shard_map ON shard_map (shard_id, doc_id);")

        # Count global sources and unique domains once cleanly
        src_counts: dict[str, int] = {
            str(src): int(cnt)
            for src, cnt in conn.execute("SELECT source, COUNT(*) FROM docs GROUP BY source;")
        }
        unique_domains = int(
            conn.execute("SELECT COUNT(DISTINCT domain) FROM docs;").fetchone()[0]
        )

        # 4. Build each slice independently into shards/shard_XX.mrd2
        shards_dir = cdir / "shards"
        shards_dir.mkdir(parents=True, exist_ok=True)
        mdl_u8 = np.full(n_rows, 128, dtype=np.uint8)
        shard_meta: list[dict[str, Any]] = []
        total_bytes = 0
        max_mrd_version = 1

        for sid in range(eff_shards):
            shard_n = int(
                conn.execute(
                    "SELECT COUNT(*) FROM shard_map WHERE shard_id = ?;", (sid,)
                ).fetchone()[0]
            )
            shard_file = f"shards/shard_{sid:02d}.mrd2"
            shard_path = cdir / shard_file
            if shard_n == 0:
                shard_meta.append(
                    {
                        "shard_id": sid,
                        "file": shard_file,
                        "doc_count": 0,
                        "bytes": 0,
                        "bytes_per_page": 0.0,
                        "unique_domains": 0,
                    }
                )
                continue

            s_doc_ids = np.empty(shard_n, dtype=np.uint32)
            s_auths = np.empty(shard_n, dtype=np.float32)
            url_bytes: list[bytes] = []
            dom_bytes: list[bytes] = []
            text_bytes: list[bytes] = []
            shard_domains: set[str] = set()

            cur = conn.execute(
                """
                SELECT d.doc_id, d.title, d.url, d.domain, d.authority, d.text
                  FROM shard_map m
                  JOIN docs d ON d.doc_id = m.doc_id
                 WHERE m.shard_id = ?
                 ORDER BY d.doc_id;
                """,
                (sid,),
            )
            for pos, (did, title, url, dom, auth, txt) in enumerate(cur):
                s_doc_ids[pos] = int(did)
                s_auths[pos] = float(auth)
                url_bytes.append(str(url).encode("utf-8"))
                dom_bytes.append(str(dom).encode("utf-8"))
                shard_domains.add(str(dom))
                full_txt = (
                    f"{title}. {txt}" if title and not str(txt).startswith(str(title)) else str(txt)
                )
                text_bytes.append(full_txt.encode("utf-8"))

            u_buf, u_off = _pack_byte_chunks(url_bytes)
            d_buf, d_off = _pack_byte_chunks(dom_bytes)
            t_buf, t_off = _pack_byte_chunks(text_bytes)
            del url_bytes, dom_bytes, text_bytes

            s_embs = np.empty((shard_n, dim), dtype=np.float32)
            for b_start in range(0, shard_n, 50_000):
                b_end = min(shard_n, b_start + 50_000)
                s_embs[b_start:b_end] = mm[s_doc_ids[b_start:b_end]]
            idx = MeridianIndex.build_from_arrays(
                doc_ids=s_doc_ids,
                authorities=s_auths,
                embeddings=s_embs,
                urls_data=u_buf,
                urls_offsets=u_off,
                domains_data=d_buf,
                domains_offsets=d_off,
                texts_data=t_buf,
                texts_offsets=t_off,
            )
            del s_embs, u_buf, u_off, d_buf, d_off, t_buf, t_off

            blob = idx.serialize()
            del idx
            reloaded = MeridianIndex.deserialize(blob)
            if len(reloaded.doc_ids) != shard_n:
                raise RuntimeError(f"Shard {sid} round-trip doc count mismatch")

            mdl_q = np.rint(np.clip(reloaded.mdl_surprisals, 0.0, 1.0) * 255.0).astype(np.uint8)
            mdl_u8[reloaded.doc_ids] = mdl_q
            del reloaded

            tmp_s = shard_path.with_suffix(".tmp")
            tmp_s.write_bytes(blob)
            tmp_s.replace(shard_path)

            max_mrd_version = max(max_mrd_version, int(blob[4]))
            s_bytes = len(blob)
            total_bytes += s_bytes
            shard_meta.append(
                {
                    "shard_id": sid,
                    "file": shard_file,
                    "doc_count": shard_n,
                    "bytes": s_bytes,
                    "bytes_per_page": round(s_bytes / max(1, shard_n), 3),
                    "unique_domains": len(shard_domains),
                }
            )
            del blob

        _atomic_save_npy(cdir / _MDL_U8_FILENAME, mdl_u8)

        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.commit()
    finally:
        conn.close()
        del mm

    total_s = round(time.perf_counter() - t0, 2)
    bytes_per_page = round(total_bytes / max(1, n_rows), 3)
    atlas: dict[str, Any] = {
        "format": "sqlite_sharded_mrd2",
        "web_dump": web_dump,
        "num_docs": n_rows,
        "dim": dim,
        "embed_model": embed_model,
        "num_shards": eff_shards,
        "default_shard_probe": eff_probe,
        "mrd_version": max_mrd_version,
        "total_index_bytes": total_bytes,
        "bytes_per_page": bytes_per_page,
        "unique_domains": unique_domains,
        "sources": src_counts,
        "shard_build_s": total_s,
        "shards": shard_meta,
    }
    _atomic_write_json(cdir / _ATLAS_FILENAME, atlas)
    _atomic_write_json(cdir / "manifest.json", atlas)
    return atlas
