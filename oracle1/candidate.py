"""Baseline Meridian Stage-0 Index (Cell-Residual RaBitQ + IDF Ribbon + MDL Track A/B).

This file contains `# EVOLVE-BLOCK-START` / `# EVOLVE-BLOCK-END` regions designed
for direct evolution by OpenEvolve and ShinkaEvolve against `oracle1/evaluate.py`.

Strict invariant: `MeridianIndex.build` receives ONLY `CrawlDocument` fields
(`doc_id`, `url`, `domain`, `authority`, `text`, `embedding`) and must never
consume evaluation labels.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
import zlib
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from oracle1.corpus import CrawlDocument

_MAGIC = b"MRD1"
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "for",
        "on",
        "with",
        "by",
        "is",
        "are",
        "was",
        "be",
        "this",
        "that",
        "it",
        "as",
        "at",
        "from",
        "about",
        "into",
        "here",
        "your",
        "you",
        "can",
        "how",
        "when",
        "what",
    }
)

# Precomputed lookup table mapping uint8 byte -> 8 float32 signs in {-1.0, +1.0}
_UNPACK_SIGNS_LUT = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="big"
).astype(np.float32)
_UNPACK_SIGNS_LUT = _UNPACK_SIGNS_LUT * 2.0 - 1.0


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _orthogonal_rotation(dim: int, seed: int) -> np.ndarray:
    """Regenerate a deterministic orthogonal matrix from a 32-bit integer seed."""
    rng = np.random.default_rng(seed)
    mat = rng.normal(0.0, 1.0, size=(dim, dim)).astype(np.float64)
    q, r = np.linalg.qr(mat)
    diag = np.sign(np.diag(r))
    diag[diag == 0.0] = 1.0
    q *= diag[None, :]
    return q.astype(np.float32)


def _token_hash32(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little")


def _rare_bit_positions(token: str, k_hashes: int = 4) -> tuple[int, ...]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    h1, h2 = struct.unpack("<II", digest)
    positions = []
    for i in range(k_hashes):
        bit = (h1 + i * h2 + i * i * 31) & 127
        positions.append(bit)
    return tuple(positions)


def _encode_rare_filter(tokens: Sequence[str], k_hashes: int = 4) -> tuple[int, int]:
    """Encode rare tokens into a 128-bit (lo, hi) bitmask."""
    mask = 0
    for tok in tokens:
        for bit in _rare_bit_positions(tok, k_hashes=k_hashes):
            mask |= 1 << bit
    lo = mask & ((1 << 64) - 1)
    hi = (mask >> 64) & ((1 << 64) - 1)
    return lo, hi


def _strip_url_prefix(url: str, domain: str) -> str:
    https_p = f"https://{domain}"
    http_p = f"http://{domain}"
    if url.startswith(https_p):
        return url[len(https_p) :]
    if url.startswith(http_p):
        return url[len(http_p) :]
    return url


# EVOLVE-BLOCK-START
@dataclass
class IndexParams:
    num_cells: int = 48
    kmeans_iters: int = 12
    n_probe: int = 14
    top_rare_per_doc: int = 6
    k_hashes: int = 4
    rot_seed: int = 1337
    max_per_domain_final: int = 14
    max_per_domain_track_b: int = 2
    track_b_slots: int = 10
# EVOLVE-BLOCK-END


class MeridianIndex:
    """Serialized, self-contained P2P Semantic Cell + RaBitQ + MDL index."""

    def __init__(
        self,
        *,
        dim: int,
        rot_seed: int,
        centroids: np.ndarray,
        doc_ids: np.ndarray,
        cell_ids: np.ndarray,
        rabitq_codes: np.ndarray,
        rabitq_ob_dots: np.ndarray,
        rabitq_res_norms: np.ndarray,
        rare_lo: np.ndarray,
        rare_hi: np.ndarray,
        domain_ids: np.ndarray,
        authorities: np.ndarray,
        mdl_surprisals: np.ndarray,
        domains: list[str],
        url_paths: list[str],
        common_token_hashes: np.ndarray,
        params: IndexParams,
    ) -> None:
        self.dim = dim
        self.rot_seed = rot_seed
        self.centroids = centroids
        self.doc_ids = doc_ids
        self.cell_ids = cell_ids
        self.rabitq_codes = rabitq_codes
        self.rabitq_ob_dots = rabitq_ob_dots
        self.rabitq_res_norms = rabitq_res_norms
        self.rare_lo = rare_lo
        self.rare_hi = rare_hi
        self.domain_ids = domain_ids
        self.authorities = authorities
        self.mdl_surprisals = mdl_surprisals
        self.domains = domains
        self.url_paths = url_paths
        self.common_token_hashes = common_token_hashes
        self.params = params

        self._rot = _orthogonal_rotation(dim, rot_seed)
        self._common_hash_set = set(int(x) for x in common_token_hashes.tolist())
        # Precompute cell -> doc indices lookup after deserialization
        self._cell_buckets: list[np.ndarray] = []
        num_cells = centroids.shape[0]
        order = np.argsort(cell_ids, kind="stable")
        sorted_cells = cell_ids[order]
        starts = np.searchsorted(sorted_cells, np.arange(num_cells), side="left")
        ends = np.searchsorted(sorted_cells, np.arange(num_cells), side="right")
        for c in range(num_cells):
            self._cell_buckets.append(order[starts[c] : ends[c]])

    # EVOLVE-BLOCK-START
    @classmethod
    def build(
        cls,
        docs: Sequence[CrawlDocument],
        dim: int = 256,
        params: IndexParams | None = None,
    ) -> MeridianIndex:
        if params is None:
            params = IndexParams()
        n = len(docs)
        if n == 0:
            raise ValueError("Cannot build MeridianIndex on empty corpus")
        if dim % 8 != 0:
            raise ValueError("dim must be divisible by 8 for byte-packed RaBitQ codes")

        num_cells = min(params.num_cells, max(4, n // 12))

        # 1. Stack normalized document embeddings
        embs = np.vstack([np.asarray(d.embedding, dtype=np.float32) for d in docs])
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        embs = embs / np.maximum(norms, 1e-12)

        # 2. Spherical K-means for Semantic Cell centroids
        rng = np.random.default_rng(params.rot_seed)
        init_idx = rng.choice(n, size=num_cells, replace=False)
        centroids = embs[init_idx].copy()
        for _ in range(params.kmeans_iters):
            sims = embs @ centroids.T
            assign = np.argmax(sims, axis=1)
            new_c = np.zeros_like(centroids)
            np.add.at(new_c, assign, embs)
            c_norms = np.linalg.norm(new_c, axis=1, keepdims=True)
            empty = (c_norms[:, 0] < 1e-8)
            if np.any(empty):
                refill = rng.choice(n, size=int(np.sum(empty)), replace=False)
                new_c[empty] = embs[refill]
                c_norms = np.linalg.norm(new_c, axis=1, keepdims=True)
            centroids = new_c / np.maximum(c_norms, 1e-12)

        # Quantize centroids to int8 + scale before assignment so assignment matches
        # serialized centroid geometry bit-for-bit.
        c_scales = np.max(np.abs(centroids), axis=1) / 127.0
        c_scales = np.maximum(c_scales, 1e-8).astype(np.float32)
        c_i8 = np.clip(np.round(centroids / c_scales[:, None]), -127, 127).astype(np.int8)
        centroids_q = (c_i8.astype(np.float32) * c_scales[:, None]).astype(np.float32)

        cell_ids = np.argmax(embs @ centroids_q.T, axis=1).astype(np.uint16)

        # 3. Cell-Residual RaBitQ (256-bit rotated residual quantization)
        rot = _orthogonal_rotation(dim, params.rot_seed)
        residuals = embs - centroids_q[cell_ids]
        res_norms = np.linalg.norm(residuals, axis=1).astype(np.float32)
        res_unit = residuals / np.maximum(res_norms[:, None], 1e-12)
        rotated = res_unit @ rot.T  # shape (n, dim)

        bits = (rotated >= 0.0).astype(np.uint8)
        rabitq_codes = np.packbits(bits, axis=1, bitorder="big")
        # Quantized unit vector o_bar = signs / sqrt(dim)
        signs = bits.astype(np.float32) * 2.0 - 1.0
        ob_dots = np.sum(signs * rotated, axis=1) / math.sqrt(dim)
        ob_dots = np.clip(ob_dots, 0.05, 1.0).astype(np.float32)
        ob_dots = np.clip(np.round(ob_dots * 255.0), 0, 255).astype(np.uint8).astype(np.float32) / 255.0
        res_norms_c = np.clip(res_norms, 0.0, 2.0).astype(np.float32)
        res_norms_c = (
            np.clip(np.round((res_norms_c / 2.0) * 255.0), 0, 255).astype(np.uint8).astype(np.float32)
            / 255.0
        ) * 2.0

        # 4. Corpus-wide token & bigram statistics (strictly from doc.text — zero labels)
        doc_tokens: list[list[str]] = []
        df: Counter[str] = Counter()
        bigram_df: Counter[tuple[str, str]] = Counter()
        for d in docs:
            toks = _tokenize(d.text)
            doc_tokens.append(toks)
            df.update(set(toks))
            if len(toks) > 1:
                bgs = set(zip(toks[:-1], toks[1:]))
                bigram_df.update(bgs)

        rare_cutoff = max(6, int(0.004 * n))
        common_tokens = [
            tok for tok, cnt in df.items() if cnt >= rare_cutoff and tok not in _STOPWORDS
        ]
        common_hashes = np.array(
            sorted({_token_hash32(t) for t in common_tokens}), dtype=np.uint32
        )

        # 5. IDF-gated rare-token filters + MDL Conditional Surprisal score
        rare_lo = np.zeros(n, dtype=np.uint64)
        rare_hi = np.zeros(n, dtype=np.uint64)
        mdl_scores = np.zeros(n, dtype=np.float32)

        log_n = math.log1p(n)
        for i, d in enumerate(docs):
            toks = doc_tokens[i]
            if not toks:
                mdl_scores[i] = 0.0
                continue

            uniq_toks = set(toks)
            ttr = len(uniq_toks) / len(toks)
            bgs = list(zip(toks[:-1], toks[1:])) if len(toks) > 1 else []
            bg_ttr = (len(set(bgs)) / len(bgs)) if bgs else 1.0

            # Occurrence-weighted unigram IDF quantiles (resists interleaved decoy tokens)
            occ_idfs = [
                math.log((n + 1.0) / (df[t] + 1.0)) / log_n
                for t in toks
                if t not in _STOPWORDS
            ]
            p45_idf = float(np.percentile(occ_idfs, 45)) if occ_idfs else 0.0
            p60_idf = float(np.percentile(occ_idfs, 60)) if occ_idfs else 0.0

            # Lower-quantile bigram novelty (beats shared LLM template boilerplate)
            if bgs:
                bg_novelties = [
                    math.log((n + 1.0) / (bigram_df[bg] + 1.0)) / log_n for bg in set(bgs)
                ]
                p20_bg_novelty = float(np.percentile(bg_novelties, 20))
            else:
                p20_bg_novelty = 0.0

            # Select highest-IDF tokens for the 128-bit rare filter
            ranked_rare = sorted(
                (t for t in uniq_toks if t not in _STOPWORDS and df[t] < rare_cutoff),
                key=lambda t: (df[t], t),
            )[: params.top_rare_per_doc]
            lo, hi = _encode_rare_filter(ranked_rare, k_hashes=params.k_hashes)
            rare_lo[i] = lo
            rare_hi[i] = hi

            # Quantile MDL conditional surprisal: immune to interleaved decoy tokens
            # and single-document high-TTR boilerplate stitching.
            rep_penalty = min(ttr, bg_ttr)
            raw_mdl = (
                0.40 * p20_bg_novelty
                + 0.35 * p45_idf
                + 0.25 * p60_idf
            ) * (rep_penalty ** 1.5)
            mdl_q = int(np.clip(round(float(np.clip(raw_mdl, 0.0, 1.0)) * 255.0), 0, 255))
            mdl_scores[i] = mdl_q / 255.0

        # 6. Domain dictionary + stripped URL paths
        domain_map: dict[str, int] = {}
        domains: list[str] = []
        domain_ids = np.zeros(n, dtype=np.uint16)
        url_paths: list[str] = []
        doc_ids = np.zeros(n, dtype=np.uint32)
        authorities = np.zeros(n, dtype=np.float32)

        for i, d in enumerate(docs):
            did = domain_map.get(d.domain)
            if did is None:
                did = len(domains)
                domain_map[d.domain] = did
                domains.append(d.domain)
            domain_ids[i] = did
            doc_ids[i] = d.doc_id
            auth_q = int(np.clip(round(float(np.clip(d.authority, 0.0, 1.0)) * 255.0), 0, 255))
            authorities[i] = auth_q / 255.0
            url_paths.append(_strip_url_prefix(d.url, d.domain))

        return cls(
            dim=dim,
            rot_seed=params.rot_seed,
            centroids=centroids_q,
            doc_ids=doc_ids,
            cell_ids=cell_ids,
            rabitq_codes=rabitq_codes,
            rabitq_ob_dots=ob_dots,
            rabitq_res_norms=res_norms_c,
            rare_lo=rare_lo,
            rare_hi=rare_hi,
            domain_ids=domain_ids,
            authorities=authorities,
            mdl_surprisals=mdl_scores,
            domains=domains,
            url_paths=url_paths,
            common_token_hashes=common_hashes,
            params=params,
        )
    # EVOLVE-BLOCK-END

    def serialize(self) -> bytes:
        """Serialize entire index (centroids, tables, per-doc payloads) into compact binary."""
        n = len(self.doc_ids)
        num_cells = self.centroids.shape[0]
        num_domains = len(self.domains)

        # Quantize centroids as int8 + float32 scale
        c_scales = (np.max(np.abs(self.centroids), axis=1) / 127.0).astype(np.float32)
        c_scales = np.maximum(c_scales, 1e-8)
        c_i8 = np.clip(np.round(self.centroids / c_scales[:, None]), -127, 127).astype(np.int8)

        # Quantize scalars to uint8
        ob_u8 = np.clip(np.round(self.rabitq_ob_dots * 255.0), 0, 255).astype(np.uint8)
        norm_u8 = np.clip(np.round((self.rabitq_res_norms / 2.0) * 255.0), 0, 255).astype(np.uint8)
        auth_u8 = np.clip(np.round(self.authorities * 255.0), 0, 255).astype(np.uint8)
        mdl_u8 = np.clip(np.round(self.mdl_surprisals * 255.0), 0, 255).astype(np.uint8)

        domain_blob = zlib.compress("\n".join(self.domains).encode("utf-8"), level=9)
        path_blob = zlib.compress("\n".join(self.url_paths).encode("utf-8"), level=9)
        common_blob = self.common_token_hashes.astype(np.uint32).tobytes()

        header = struct.pack(
            "<4sBIIIHHHIIII",
            _MAGIC,
            1,  # format version
            n,
            self.dim,
            self.rot_seed,
            num_cells,
            num_domains,
            self.params.n_probe,
            self.params.k_hashes,
            len(domain_blob),
            len(path_blob),
            len(self.common_token_hashes),
        )
        # Pack params footer minimally in header or fixed fields
        extra_params = struct.pack(
            "<BBBB",
            self.params.max_per_domain_final,
            self.params.max_per_domain_track_b,
            self.params.track_b_slots,
            self.params.top_rare_per_doc,
        )

        parts = [
            header,
            extra_params,
            c_scales.tobytes(),
            c_i8.tobytes(),
            domain_blob,
            path_blob,
            common_blob,
            self.doc_ids.astype(np.uint32).tobytes(),
            self.cell_ids.astype(np.uint16).tobytes(),
            self.rabitq_codes.astype(np.uint8).tobytes(),
            ob_u8.tobytes(),
            norm_u8.tobytes(),
            self.rare_lo.astype(np.uint64).tobytes(),
            self.rare_hi.astype(np.uint64).tobytes(),
            self.domain_ids.astype(np.uint16).tobytes(),
            auth_u8.tobytes(),
            mdl_u8.tobytes(),
        ]
        return b"".join(parts)

    @classmethod
    def deserialize(cls, blob: bytes) -> MeridianIndex:
        """Reconstruct a ready-to-query MeridianIndex strictly from serialized bytes."""
        hdr_fmt = "<4sBIIIHHHIIII"
        hdr_size = struct.calcsize(hdr_fmt)
        (
            magic,
            version,
            n,
            dim,
            rot_seed,
            num_cells,
            num_domains,
            n_probe,
            k_hashes,
            dom_len,
            path_len,
            common_cnt,
        ) = struct.unpack_from(hdr_fmt, blob, 0)
        if magic != _MAGIC or version != 1:
            raise ValueError("Invalid MeridianIndex serialized header")
        offset = hdr_size

        max_dom_final, max_dom_b, track_b_slots, top_rare = struct.unpack_from("<BBBB", blob, offset)
        offset += 4
        params = IndexParams(
            num_cells=num_cells,
            n_probe=n_probe,
            k_hashes=k_hashes,
            rot_seed=rot_seed,
            max_per_domain_final=max_dom_final,
            max_per_domain_track_b=max_dom_b,
            track_b_slots=track_b_slots,
            top_rare_per_doc=top_rare,
        )

        def take(nbytes: int) -> memoryview:
            nonlocal offset
            view = memoryview(blob)[offset : offset + nbytes]
            offset += nbytes
            return view

        c_scales = np.frombuffer(take(num_cells * 4), dtype=np.float32).copy()
        c_i8 = np.frombuffer(take(num_cells * dim), dtype=np.int8).reshape(num_cells, dim)
        centroids = (c_i8.astype(np.float32) * c_scales[:, None]).astype(np.float32)

        domains_raw = zlib.decompress(bytes(take(dom_len))).decode("utf-8")
        domains = domains_raw.split("\n") if domains_raw else []
        if len(domains) != num_domains:
            raise ValueError("Corrupt domain table in serialized MeridianIndex")

        paths_raw = zlib.decompress(bytes(take(path_len))).decode("utf-8")
        url_paths = paths_raw.split("\n") if n > 0 else []

        common_token_hashes = np.frombuffer(take(common_cnt * 4), dtype=np.uint32).copy()
        doc_ids = np.frombuffer(take(n * 4), dtype=np.uint32).copy()
        cell_ids = np.frombuffer(take(n * 2), dtype=np.uint16).copy()
        code_bytes = dim // 8
        rabitq_codes = np.frombuffer(take(n * code_bytes), dtype=np.uint8).reshape(n, code_bytes).copy()
        rabitq_ob_dots = (np.frombuffer(take(n), dtype=np.uint8).astype(np.float32) / 255.0)
        rabitq_res_norms = (np.frombuffer(take(n), dtype=np.uint8).astype(np.float32) / 255.0) * 2.0
        rare_lo = np.frombuffer(take(n * 8), dtype=np.uint64).copy()
        rare_hi = np.frombuffer(take(n * 8), dtype=np.uint64).copy()
        domain_ids = np.frombuffer(take(n * 2), dtype=np.uint16).copy()
        authorities = (np.frombuffer(take(n), dtype=np.uint8).astype(np.float32) / 255.0)
        mdl_surprisals = (np.frombuffer(take(n), dtype=np.uint8).astype(np.float32) / 255.0)

        if offset != len(blob):
            raise ValueError(f"Trailing bytes in serialized index: {len(blob) - offset}")

        return cls(
            dim=dim,
            rot_seed=rot_seed,
            centroids=centroids,
            doc_ids=doc_ids,
            cell_ids=cell_ids,
            rabitq_codes=rabitq_codes,
            rabitq_ob_dots=rabitq_ob_dots,
            rabitq_res_norms=rabitq_res_norms,
            rare_lo=rare_lo,
            rare_hi=rare_hi,
            domain_ids=domain_ids,
            authorities=authorities,
            mdl_surprisals=mdl_surprisals,
            domains=domains,
            url_paths=url_paths,
            common_token_hashes=common_token_hashes,
            params=params,
        )

    # EVOLVE-BLOCK-START
    def search(
        self,
        query_vec: np.ndarray,
        query_tokens: Sequence[str],
        top_k: int = 20,
    ) -> list[int]:
        """Execute dual-coordinate retrieval + Two-Channel Track A / Track B fusion."""
        q = np.asarray(query_vec, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        q_rot = self._rot @ q

        # 1. Local Semantic Cell routing
        c_dots = self.centroids @ q
        n_probe = min(self.params.n_probe, self.centroids.shape[0])
        top_cells = np.argpartition(c_dots, -n_probe)[-n_probe:]
        cand_parts = [self._cell_buckets[int(c)] for c in top_cells if len(self._cell_buckets[int(c)]) > 0]

        # 2. Rare-token auxiliary lookup (exact-match Bloom/Ribbon filter probe)
        rare_q_tokens = [
            t.lower()
            for t in query_tokens
            if t.lower() not in _STOPWORDS and _token_hash32(t.lower()) not in self._common_hash_set
        ]
        rare_masks: list[tuple[int, int]] = []
        if rare_q_tokens:
            for rt in rare_q_tokens:
                lo_m, hi_m = _encode_rare_filter((rt,), k_hashes=self.params.k_hashes)
                rare_masks.append((lo_m, hi_m))

        rare_matched_idx = np.empty(0, dtype=np.int64)
        if rare_masks:
            any_match = np.zeros(len(self.doc_ids), dtype=bool)
            for lo_m, hi_m in rare_masks:
                m = ((self.rare_lo & np.uint64(lo_m)) == np.uint64(lo_m)) & (
                    (self.rare_hi & np.uint64(hi_m)) == np.uint64(hi_m)
                )
                any_match |= m
            rare_matched_idx = np.flatnonzero(any_match)
            if len(rare_matched_idx) > 0:
                cand_parts.append(rare_matched_idx)

        if not cand_parts:
            return []
        cand_idx = np.unique(np.concatenate(cand_parts))

        # 3. Cell-Residual RaBitQ inner-product estimation
        codes = self.rabitq_codes[cand_idx]  # (M, dim//8)
        signs = _UNPACK_SIGNS_LUT[codes].reshape(len(cand_idx), self.dim)
        bar_o_dot_q = (signs @ q_rot) / math.sqrt(self.dim)
        res_est = self.rabitq_res_norms[cand_idx] * (
            bar_o_dot_q / np.maximum(self.rabitq_ob_dots[cand_idx], 0.05)
        )
        sim_est = np.clip(c_dots[self.cell_ids[cand_idx]] + res_est, -1.0, 1.0)
        # Preserve sharp angular margins in [0.5, 1.0] instead of compressing via (sim+1)/2
        sim_sharp = np.clip((sim_est - 0.50) / 0.50, 0.0, 1.0) ** 2

        # Rare-token match count boost on candidates
        rare_hits = np.zeros(len(cand_idx), dtype=np.float32)
        if rare_masks:
            c_lo = self.rare_lo[cand_idx]
            c_hi = self.rare_hi[cand_idx]
            for lo_m, hi_m in rare_masks:
                hit = ((c_lo & np.uint64(lo_m)) == np.uint64(lo_m)) & (
                    (c_hi & np.uint64(hi_m)) == np.uint64(hi_m)
                )
                rare_hits += hit.astype(np.float32)
        rare_boost = np.minimum(rare_hits, 2.0) * 0.35

        # 4. Corpus-derived MDL conditional surprisal gate (blocks boilerplate & stuffing)
        mdl = self.mdl_surprisals[cand_idx]
        mdl_gate = np.where(mdl >= 0.50, np.clip((mdl - 0.35) / 0.40, 0.0, 1.0), 0.0)

        auth = self.authorities[cand_idx]

        # Track A: Cosine-dominant semantic match with gentle authority tie-breaker
        score_a = (sim_sharp * (0.94 + 0.06 * auth) * mdl_gate) + rare_boost * mdl_gate

        # Track B: Cold-start discovery boosts low/zero-authority high-MDL pages
        score_b = (
            sim_sharp * (1.0 + 0.65 * (1.0 - auth)) * (0.4 + 0.6 * mdl) * mdl_gate
            + rare_boost * (0.4 + 0.6 * mdl) * mdl_gate
        )

        # 5. Two-Channel interleaved fusion with soft domain diversity
        order_a = np.argsort(-score_a)
        order_b = np.argsort(-score_b)

        selected: list[int] = []
        seen_docs: set[int] = set()
        dom_counts_total: dict[int, int] = {}
        dom_counts_b: dict[int, int] = {}

        # Pull top Track B cold-start candidates (preferring distinct high-MDL sites)
        track_b_picked: list[int] = []
        for pos in order_b:
            if len(track_b_picked) >= self.params.track_b_slots:
                break
            g_idx = int(cand_idx[pos])
            if mdl[pos] < 0.50 or sim_est[pos] < 0.72:
                continue
            dom = int(self.domain_ids[g_idx])
            if dom_counts_b.get(dom, 0) >= self.params.max_per_domain_track_b:
                continue
            doc_id = int(self.doc_ids[g_idx])
            track_b_picked.append(g_idx)
            seen_docs.add(doc_id)
            dom_counts_b[dom] = dom_counts_b.get(dom, 0) + 1

        # Rank remaining Track A candidates with gentle soft diversity penalty
        a_scored: list[tuple[float, int]] = []
        for pos in order_a:
            if mdl[pos] < 0.50:
                continue
            g_idx = int(cand_idx[pos])
            doc_id = int(self.doc_ids[g_idx])
            if doc_id in seen_docs:
                continue
            dom = int(self.domain_ids[g_idx])
            cnt = dom_counts_total.get(dom, 0)
            if cnt >= self.params.max_per_domain_final:
                continue
            adj = float(score_a[pos]) * (0.985 ** min(cnt, 6))
            a_scored.append((adj, g_idx))
            seen_docs.add(doc_id)
            dom_counts_total[dom] = cnt + 1
        a_scored.sort(key=lambda pair: -pair[0])
        a_list = [g_idx for _, g_idx in a_scored[:top_k]]

        # Interleave: 1 Track A, then 1 Track B while Track B remains (keeps top-10 balanced)
        ia = 0
        ib = 0
        while len(selected) < top_k and (ia < len(a_list) or ib < len(track_b_picked)):
            if ia < len(a_list) and len(selected) < top_k:
                selected.append(int(self.doc_ids[a_list[ia]]))
                ia += 1
            if ib < len(track_b_picked) and len(selected) < top_k:
                selected.append(int(self.doc_ids[track_b_picked[ib]]))
                ib += 1

        # Backfill only with MDL-verified candidates if domain caps left fewer than top_k
        if len(selected) < top_k:
            picked_set = set(selected)
            for pos in order_a:
                if len(selected) >= top_k:
                    break
                if mdl[pos] < 0.50:
                    continue
                doc_id = int(self.doc_ids[int(cand_idx[pos])])
                if doc_id not in picked_set:
                    selected.append(doc_id)
                    picked_set.add(doc_id)

        return selected
    # EVOLVE-BLOCK-END
