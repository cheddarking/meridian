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
    num_cells: int = 64
    kmeans_iters: int = 12
    n_probe: int = 24
    top_rare_per_doc: int = 10
    k_hashes: int = 4
    rot_seed: int = 1337
    max_per_domain_final: int = 14
    max_per_domain_track_b: int = 2
    track_b_slots: int = 12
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

        target_cells = min(256, max(params.num_cells, int(round(math.sqrt(n)))))
        num_cells = min(target_cells, max(4, n // 12))
        eff_n_probe = min(num_cells, max(params.n_probe, int(round(0.32 * num_cells))))
        eff_params = IndexParams(
            num_cells=num_cells,
            kmeans_iters=params.kmeans_iters,
            n_probe=eff_n_probe,
            top_rare_per_doc=params.top_rare_per_doc,
            k_hashes=params.k_hashes,
            rot_seed=params.rot_seed,
            max_per_domain_final=params.max_per_domain_final,
            max_per_domain_track_b=params.max_per_domain_track_b,
            track_b_slots=params.track_b_slots,
        )

        # 1. Domain dictionary + metadata tables (zero labels; needed before domain-EB MDL)
        domain_map: dict[str, int] = {}
        domains: list[str] = []
        domain_ids = np.zeros(n, dtype=np.uint16)
        url_paths: list[str] = []
        doc_ids = np.zeros(n, dtype=np.uint32)
        authorities = np.zeros(n, dtype=np.float32)

        for i, d in enumerate(docs):
            dom_idx = domain_map.get(d.domain)
            if dom_idx is None:
                dom_idx = len(domains)
                if dom_idx >= 65535:
                    raise ValueError("Exceeded uint16 distinct domain capacity (65535)")
                domain_map[d.domain] = dom_idx
                domains.append(d.domain)
            domain_ids[i] = dom_idx
            doc_ids[i] = d.doc_id
            auth_q = int(np.clip(round(float(np.clip(d.authority, 0.0, 1.0)) * 255.0), 0, 255))
            authorities[i] = auth_q / 255.0
            url_paths.append(_strip_url_prefix(d.url, d.domain))

        # 2. Stack normalized document embeddings
        embs = np.vstack([np.asarray(d.embedding, dtype=np.float32) for d in docs])
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        embs = embs / np.maximum(norms, 1e-12)

        # 3. Spherical K-means for adaptive Semantic Cell centroids
        rng = np.random.default_rng(eff_params.rot_seed)
        init_idx = rng.choice(n, size=num_cells, replace=False)
        centroids = embs[init_idx].copy()
        for _ in range(eff_params.kmeans_iters):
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

        # 4. Cell-Residual RaBitQ (256-bit rotated residual quantization)
        rot = _orthogonal_rotation(dim, eff_params.rot_seed)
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

        # 5. Corpus-wide token, bigram, and scale-invariant cross-cell dispersion stats
        from collections import defaultdict

        from oracle1.lm_prior import compute_lm_surprisal_features, should_use_lm_prior

        def _rank_norm(vals: np.ndarray) -> np.ndarray:
            if len(vals) <= 1:
                return np.ones_like(vals, dtype=np.float32)
            order = np.argsort(vals, kind="mergesort")
            out = np.empty(len(vals), dtype=np.float32)
            out[order] = np.linspace(0.0, 1.0, len(vals), dtype=np.float32)
            return out

        doc_tokens: list[list[str]] = []
        win_tokens: list[list[str]] = []
        df: Counter[str] = Counter()
        bigram_df: Counter[tuple[str, str]] = Counter()
        win_bg_df: Counter[tuple[str, str]] = Counter()
        bg_cells: dict[tuple[str, str], set[int]] = defaultdict(set)

        for i, d in enumerate(docs):
            toks = _tokenize(d.text)
            doc_tokens.append(toks)
            df.update(set(toks))
            if len(toks) > 1:
                bgs = set(zip(toks[:-1], toks[1:]))
                bigram_df.update(bgs)

            # Equal-length capped window of content tokens for length-invariant dispersion
            w_toks = [t for t in toks[:90] if t not in _STOPWORDS and len(t) >= 3]
            win_tokens.append(w_toks)
            cid = int(cell_ids[i])
            if len(w_toks) > 1:
                w_bgs_set = set(zip(w_toks[:-1], w_toks[1:]))
                win_bg_df.update(w_bgs_set)
                for bg in w_bgs_set:
                    bg_cells[bg].add(cid)

        bg_disp_counts = {bg: len(cset) for bg, cset in bg_cells.items()}
        df_disp_cut = max(6, int(0.0008 * n))
        cell_disp_cut = max(4, int(0.10 * num_cells))

        rare_cutoff = min(40, max(6, int(0.004 * n)))
        common_tokens = [
            tok for tok, cnt in df.items() if cnt >= rare_cutoff and tok not in _STOPWORDS
        ]
        common_hashes = np.array(
            sorted({_token_hash32(t) for t in common_tokens}), dtype=np.uint32
        )

        # 6. Semantic-Cell local NN-redundancy (pure vector originality inside cell)
        nn10_sim = np.zeros(n, dtype=np.float32)
        for cid in range(num_cells):
            members = np.flatnonzero(cell_ids == cid)
            m_len = len(members)
            if m_len <= 1:
                continue
            c_embs = embs[members]
            sim_mat = c_embs @ c_embs.T
            np.fill_diagonal(sim_mat, -1.0)
            k_nn = min(10, m_len - 1)
            part = np.partition(sim_mat, -k_nn, axis=1)[:, -k_nn:]
            nn10_sim[members] = np.mean(part, axis=1).astype(np.float32)

        # 7. IDF-gated rare-token filters + length-invariant MDL + domain-EB coherence
        rare_lo = np.zeros(n, dtype=np.uint64)
        rare_hi = np.zeros(n, dtype=np.uint64)
        mdl_scores = np.zeros(n, dtype=np.float32)

        raw_texts = [d.text for d in docs]
        sample_words = [len(t.split()) for t in raw_texts[: min(n, 500)]]
        is_long_prose = float(np.median(sample_words)) >= 70.0 if sample_words else False
        use_lm = should_use_lm_prior(raw_texts)
        lm_feats = compute_lm_surprisal_features(raw_texts) if use_lm else None

        filler_bg_arr = np.zeros(n, dtype=np.float32)
        mean_bg_disp_arr = np.zeros(n, dtype=np.float32)
        rep_penalty_arr = np.ones(n, dtype=np.float32)
        synth_mdl_arr = np.zeros(n, dtype=np.float32)

        log_n = math.log1p(n)
        for i in range(n):
            toks = doc_tokens[i]
            if not toks:
                continue

            uniq_toks = set(toks)
            ttr = len(uniq_toks) / len(toks)
            bgs = list(zip(toks[:-1], toks[1:])) if len(toks) > 1 else []
            bg_ttr = (len(set(bgs)) / len(bgs)) if bgs else 1.0

            # Prioritize longest highest-IDF tokens for the 128-bit rare filter
            ranked_rare = sorted(
                (t for t in uniq_toks if t not in _STOPWORDS and df[t] < rare_cutoff),
                key=lambda t: (df[t], -len(t), t),
            )[: eff_params.top_rare_per_doc]
            lo, hi = _encode_rare_filter(ranked_rare, k_hashes=eff_params.k_hashes)
            rare_lo[i] = lo
            rare_hi[i] = hi

            # Equal-length window metrics for prose anti-slop
            w_toks = win_tokens[i]
            w_bgs = list(zip(w_toks[:-1], w_toks[1:])) if len(w_toks) > 1 else []
            w_ttr = (len(set(w_toks)) / len(w_toks)) if w_toks else ttr
            w_bg_ttr = (len(set(w_bgs)) / len(w_bgs)) if w_bgs else bg_ttr
            rep_penalty_arr[i] = min(w_ttr, w_bg_ttr) if is_long_prose else min(ttr, bg_ttr)

            if w_bgs:
                filler_cnt = sum(
                    1
                    for bg in w_bgs
                    if win_bg_df.get(bg, 0) >= df_disp_cut
                    and bg_disp_counts.get(bg, 0) >= cell_disp_cut
                )
                filler_bg_arr[i] = filler_cnt / len(w_bgs)
                mean_bg_disp_arr[i] = sum(bg_disp_counts.get(bg, 1) for bg in w_bgs) / len(w_bgs)
            else:
                filler_bg_arr[i] = 1.0
                mean_bg_disp_arr[i] = float(num_cells)

            if not is_long_prose:
                occ_idfs = [
                    math.log((n + 1.0) / (df[t] + 1.0)) / log_n
                    for t in toks
                    if t not in _STOPWORDS
                ]
                p45_idf = float(np.percentile(occ_idfs, 45)) if occ_idfs else 0.0
                p60_idf = float(np.percentile(occ_idfs, 60)) if occ_idfs else 0.0
                if bgs:
                    bg_novelties = [
                        math.log((n + 1.0) / (bigram_df[bg] + 1.0)) / log_n for bg in set(bgs)
                    ]
                    p20_bg_novelty = float(np.percentile(bg_novelties, 20))
                else:
                    p20_bg_novelty = 0.0
                synth_mdl_arr[i] = (
                    0.40 * p20_bg_novelty + 0.35 * p45_idf + 0.25 * p60_idf
                ) * (rep_penalty_arr[i] ** 1.5)

        if is_long_prose:
            r_neg_filler = _rank_norm(-filler_bg_arr)
            r_neg_disp = _rank_norm(-mean_bg_disp_arr)
            r_neg_nn10 = _rank_norm(-nn10_sim)
            if lm_feats is not None:
                r_p90 = _rank_norm(lm_feats["p90_nll"])
                r_std = _rank_norm(lm_feats["std_nll"])
                r_ratio = _rank_norm(lm_feats["nll_over_ent"])
                raw_mdl_arr = (
                    0.30 * r_neg_nn10
                    + 0.20 * r_std
                    + 0.16 * r_p90
                    + 0.10 * r_ratio
                    + 0.12 * r_neg_filler
                    + 0.12 * r_neg_disp
                )
            else:
                raw_mdl_arr = 0.33 * r_neg_filler + 0.30 * r_neg_disp + 0.37 * r_neg_nn10

            coh_guard = np.where(rep_penalty_arr >= 0.56, 1.0, 0.05)
            page_mdl = raw_mdl_arr * coh_guard

            # Leave-One-Out Empirical Bayes Domain-Level MDL Coherence (zero extra bytes)
            dom_sum = np.zeros(len(domains), dtype=np.float64)
            dom_cnt = np.zeros(len(domains), dtype=np.float64)
            np.add.at(dom_sum, domain_ids, page_mdl)
            np.add.at(dom_cnt, domain_ids, 1.0)
            prior_strength = 3.0
            dom_other_sum = dom_sum[domain_ids] - page_mdl
            dom_other_cnt = np.maximum(dom_cnt[domain_ids] - 1.0, 0.0)
            dom_prior = (
                (dom_other_sum + prior_strength * page_mdl)
                / (dom_other_cnt + prior_strength)
            ).astype(np.float32)
            raw_mdl_arr = (0.20 * page_mdl + 0.80 * dom_prior) * coh_guard
        else:
            raw_mdl_arr = synth_mdl_arr

        mdl_q = np.clip(np.round(np.clip(raw_mdl_arr, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
        mdl_scores = (mdl_q.astype(np.float32) / 255.0).astype(np.float32)

        return cls(
            dim=dim,
            rot_seed=eff_params.rot_seed,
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
            params=eff_params,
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
            if len(t) >= 3
            and t.lower() not in _STOPWORDS
            and _token_hash32(t.lower()) not in self._common_hash_set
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
        # Scale-invariant relative angular margins (works across synthetic and real embeddings)
        sim_max = float(np.max(sim_est))
        sim_floor = max(0.0, sim_max - 0.35)
        sim_sharp = np.clip((sim_est - sim_floor) / max(sim_max - sim_floor, 1e-4), 0.0, 1.0) ** 2

        # Rare-token match count boost gated by semantic proximity (blocks Bloom FPs)
        rare_hits = np.zeros(len(cand_idx), dtype=np.float32)
        if rare_masks:
            c_lo = self.rare_lo[cand_idx]
            c_hi = self.rare_hi[cand_idx]
            for lo_m, hi_m in rare_masks:
                hit = ((c_lo & np.uint64(lo_m)) == np.uint64(lo_m)) & (
                    (c_hi & np.uint64(hi_m)) == np.uint64(hi_m)
                )
                rare_hits += hit.astype(np.float32)

        # 4. Corpus-adaptive MDL conditional surprisal gate (blocks boilerplate & stuffing)
        regime = getattr(self, "_cached_mdl_regime", None)
        if regime is None:
            p55 = float(np.percentile(self.mdl_surprisals, 55))
            p85 = float(np.percentile(self.mdl_surprisals, 85))
            is_bimodal = (p55 < 0.42) and ((p85 - p55) > 0.36)
            mdl_cut = 0.50 if is_bimodal else 0.35
            regime = (is_bimodal, mdl_cut)
            self._cached_mdl_regime = regime
        is_bimodal, mdl_cut = regime

        mdl = self.mdl_surprisals[cand_idx]
        if is_bimodal:
            mdl_gate = np.where(
                mdl >= mdl_cut,
                np.clip((mdl - 0.25) / 0.55, 0.0, 1.0) ** 2.5,
                0.0,
            )
            sim_guard = np.clip((sim_est - max(0.28, sim_max - 0.38)) / 0.22, 0.0, 1.0)
        else:
            mdl_gate = np.where(
                mdl >= mdl_cut,
                np.clip((mdl - 0.15) / 0.70, 0.15, 1.0) ** 0.80,
                0.0,
            )
            sim_guard = np.clip((sim_est - max(0.24, sim_max - 0.42)) / 0.20, 0.0, 1.0)

        rare_mdl_mult = np.where(mdl >= mdl_cut, 0.60 + 0.40 * mdl, 0.0)
        rare_term = np.minimum(rare_hits, 2.0) * 0.90 * sim_guard * rare_mdl_mult

        auth = self.authorities[cand_idx]

        # Track A: Cosine-dominant semantic match with gentle authority tie-breaker
        score_a = (sim_sharp * (0.94 + 0.06 * auth) * mdl_gate) + rare_term

        # Track B: Cold-start discovery boosts low/zero-authority high-MDL pages
        score_b = (
            sim_sharp * (1.0 + 0.65 * (1.0 - auth)) * (0.35 + 0.65 * mdl) * mdl_gate
            + rare_term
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
        rel_sim_thresh = sim_max - 0.25
        for pos in order_b:
            if len(track_b_picked) >= self.params.track_b_slots:
                break
            g_idx = int(cand_idx[pos])
            if mdl[pos] < mdl_cut or (sim_est[pos] < rel_sim_thresh and rare_hits[pos] < 1.0):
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
            if mdl[pos] < mdl_cut:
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
                if mdl[pos] < mdl_cut:
                    continue
                doc_id = int(self.doc_ids[int(cand_idx[pos])])
                if doc_id not in picked_set:
                    selected.append(doc_id)
                    picked_set.add(doc_id)

        return selected
    # EVOLVE-BLOCK-END
