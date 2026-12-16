"""Python ctypes FFI bridge wrapping `crates/meridian-rank` (`libmeridian_rank.so`)."""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from oracle1.reranker import EpistemicReranker, RerankCandidate, RerankerConfig


def _cdylib_filename(crate_name: str) -> str:
    plat = sys.platform.lower()
    if plat.startswith("darwin"):
        return f"lib{crate_name}.dylib"
    if plat.startswith("win") or plat.startswith("cygwin"):
        return f"{crate_name}.dll"
    return f"lib{crate_name}.so"


_REPO_ROOT = Path(__file__).resolve().parent.parent
_LIB_CANDIDATES = (
    _REPO_ROOT / "target" / "release" / _cdylib_filename("meridian_rank"),
    _REPO_ROOT / "target" / "debug" / _cdylib_filename("meridian_rank"),
)


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u8_pp = ctypes.POINTER(c_u8_p)
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64 = ctypes.c_double
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_usize = ctypes.c_size_t
    c_usize_p = ctypes.POINTER(c_usize)
    c_i32 = ctypes.c_int32

    lib.meridian_rank_bytes_free.argtypes = [c_u8_p, c_usize]
    lib.meridian_rank_bytes_free.restype = None

    lib.meridian_rank_detect_prompt_injection.argtypes = [c_u8_p, c_usize]
    lib.meridian_rank_detect_prompt_injection.restype = c_i32

    lib.meridian_rank_extract_spans_and_kwic.argtypes = [
        c_u8_p,
        c_usize,
        c_u8_p,
        c_usize,
        c_usize,
        c_usize,
        c_usize,
        c_usize,
        c_u8_pp,
        c_usize_p,
        c_u8_pp,
        c_usize_p,
        c_u8_pp,
        c_usize_p,
        c_u8_pp,
        c_usize_p,
    ]
    lib.meridian_rank_extract_spans_and_kwic.restype = c_i32

    lib.meridian_rank_compose_trust_lenses.argtypes = [
        c_usize,
        c_i32_p,
        c_i32_p,
        c_usize,
        c_usize,
        c_i32_p,
        c_usize_p,
        c_f64_p,
        c_f64,
        c_usize,
        c_f64_p,
    ]
    lib.meridian_rank_compose_trust_lenses.restype = c_i32

    lib.meridian_rank_fuse_two_channel.argtypes = [
        c_u32_p,
        c_u32_p,
        c_f32_p,
        c_f32_p,
        c_f32_p,
        c_f32_p,
        c_usize,
        c_usize,
        c_usize,
        c_usize,
        ctypes.c_float,
        c_usize,
        c_u32_p,
        c_usize_p,
    ]
    lib.meridian_rank_fuse_two_channel.restype = c_i32

    lib.meridian_rank_score_engine3.argtypes = [
        c_u32_p,
        c_u32_p,
        c_f32_p,
        c_f32_p,
        c_u32_p,
        c_u8_p,
        c_f32_p,
        c_f32_p,
        c_f32_p,
        c_f32_p,
        c_f32_p,
        c_usize,
        c_f64,
        c_f64,
        c_f64,
        c_usize,
        c_u32_p,
        c_usize_p,
    ]
    lib.meridian_rank_score_engine3.restype = c_i32


def _load_library() -> ctypes.CDLL:
    for path in _LIB_CANDIDATES:
        if path.is_file():
            lib = ctypes.CDLL(str(path))
            _configure_signatures(lib)
            return lib
    raise FileNotFoundError(
        "Compiled Rust library `libmeridian_rank.so` not found. "
        "Run `cargo build --release --workspace` from repo root."
    )


_LIB = _load_library()
_EMPTY_U8 = (ctypes.c_uint8 * 1)()
_EMPTY_I32 = (ctypes.c_int32 * 1)()


def _bytes_ptr(data: bytes) -> ctypes.POINTER(ctypes.c_uint8):
    if not data:
        return ctypes.cast(_EMPTY_U8, ctypes.POINTER(ctypes.c_uint8))
    buf = np.frombuffer(data, dtype=np.uint8)
    return buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def detect_prompt_injection_rust(text: str) -> bool:
    """Zero-regex structural prompt-injection check executed inside Rust `meridian-rank`."""
    if not text:
        return False
    raw = text.encode("utf-8")
    buf = np.frombuffer(raw, dtype=np.uint8)
    rc = _LIB.meridian_rank_detect_prompt_injection(
        buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        len(raw),
    )
    if rc < 0:
        raise RuntimeError(f"meridian_rank_detect_prompt_injection failed ({rc})")
    return rc == 1


def extract_spans_and_kwic_rust(
    text: str,
    query_text: str,
    *,
    max_words: int = 90,
    head_words: int = 65,
    tail_start: int = 22,
    min_span_words: int = 45,
) -> tuple[str, str, str, str]:
    """Return `(full_clip, head_span, tail_span, kwic_clip)` computed in Rust."""
    tb = text.encode("utf-8")
    qb = query_text.encode("utf-8")
    t_arr = np.frombuffer(tb, dtype=np.uint8) if tb else None
    q_arr = np.frombuffer(qb, dtype=np.uint8) if qb else None

    p_full = ctypes.POINTER(ctypes.c_uint8)()
    l_full = ctypes.c_size_t(0)
    p_head = ctypes.POINTER(ctypes.c_uint8)()
    l_head = ctypes.c_size_t(0)
    p_tail = ctypes.POINTER(ctypes.c_uint8)()
    l_tail = ctypes.c_size_t(0)
    p_kwic = ctypes.POINTER(ctypes.c_uint8)()
    l_kwic = ctypes.c_size_t(0)

    rc = _LIB.meridian_rank_extract_spans_and_kwic(
        t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if t_arr is not None else _EMPTY_U8,
        len(tb),
        q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if q_arr is not None else _EMPTY_U8,
        len(qb),
        int(max_words),
        int(head_words),
        int(tail_start),
        int(min_span_words),
        ctypes.byref(p_full),
        ctypes.byref(l_full),
        ctypes.byref(p_head),
        ctypes.byref(l_head),
        ctypes.byref(p_tail),
        ctypes.byref(l_tail),
        ctypes.byref(p_kwic),
        ctypes.byref(l_kwic),
    )
    if rc != 0:
        raise RuntimeError(f"meridian_rank_extract_spans_and_kwic failed ({rc})")
    try:
        full_s = ctypes.string_at(p_full, int(l_full.value)).decode("utf-8") if l_full.value else ""
        head_s = ctypes.string_at(p_head, int(l_head.value)).decode("utf-8") if l_head.value else ""
        tail_s = ctypes.string_at(p_tail, int(l_tail.value)).decode("utf-8") if l_tail.value else ""
        kwic_s = ctypes.string_at(p_kwic, int(l_kwic.value)).decode("utf-8") if l_kwic.value else ""
        return full_s, head_s, tail_s, kwic_s
    finally:
        for ptr, ln in ((p_full, l_full), (p_head, l_head), (p_tail, l_tail), (p_kwic, l_kwic)):
            if ptr:
                _LIB.meridian_rank_bytes_free(ptr, ln)


def compose_trust_lenses_rust(
    num_domains: int,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    lenses: Sequence[tuple[Sequence[int], float]],
    *,
    alpha: float = 0.65,
    iters: int = 25,
) -> np.ndarray:
    """Blend multiple seeded Trust Lenses into a local domain probability distribution in Rust."""
    if num_domains <= 0:
        return np.empty(0, dtype=np.float64)
    src = np.ascontiguousarray(edge_src, dtype=np.int32)
    dst = np.ascontiguousarray(edge_dst, dtype=np.int32)

    flat_seeds: list[int] = []
    offsets = [0]
    weights: list[float] = []
    for seeds, w in lenses:
        flat_seeds.extend(int(s) for s in seeds)
        offsets.append(len(flat_seeds))
        weights.append(float(w))

    seeds_arr = np.asarray(flat_seeds, dtype=np.int32)
    off_arr = np.asarray(offsets, dtype=np.uintp)
    w_arr = np.asarray(weights, dtype=np.float64)
    out = np.empty(num_domains, dtype=np.float64)

    rc = _LIB.meridian_rank_compose_trust_lenses(
        int(num_domains),
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if src.size else _EMPTY_I32,
        dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if dst.size else _EMPTY_I32,
        len(src),
        len(lenses),
        seeds_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if seeds_arr.size else _EMPTY_I32,
        off_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t)),
        w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(alpha),
        int(iters),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"meridian_rank_compose_trust_lenses failed ({rc})")
    return out


def fuse_two_channel_rust(
    doc_ids: np.ndarray,
    domain_ids: np.ndarray,
    sem_sims: np.ndarray,
    auths: np.ndarray,
    mdls: np.ndarray,
    rare_boosts: np.ndarray,
    *,
    track_b_slots: int = 12,
    max_per_domain_final: int = 14,
    max_per_domain_track_b: int = 2,
    mdl_floor: float = 0.35,
    top_k: int = 20,
) -> list[int]:
    """Run Two-Channel Track A/B fusion strictly inside Rust `meridian-rank`."""
    n = len(doc_ids)
    if n == 0 or top_k <= 0:
        return []
    dids = np.ascontiguousarray(doc_ids, dtype=np.uint32)
    doms = np.ascontiguousarray(domain_ids, dtype=np.uint32)
    sims = np.ascontiguousarray(sem_sims, dtype=np.float32)
    aus = np.ascontiguousarray(auths, dtype=np.float32)
    ms = np.ascontiguousarray(mdls, dtype=np.float32)
    rbs = np.ascontiguousarray(rare_boosts, dtype=np.float32)
    out = np.empty(top_k, dtype=np.uint32)
    out_cnt = ctypes.c_size_t(0)

    rc = _LIB.meridian_rank_fuse_two_channel(
        dids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        doms.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        sims.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        aus.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ms.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        rbs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n,
        int(track_b_slots),
        int(max_per_domain_final),
        int(max_per_domain_track_b),
        float(mdl_floor),
        int(top_k),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.byref(out_cnt),
    )
    if rc != 0:
        raise RuntimeError(f"meridian_rank_fuse_two_channel failed ({rc})")
    return [int(x) for x in out[: int(out_cnt.value)].tolist()]


class RustEpistemicReranker(EpistemicReranker):
    """Drop-in Engine 3 EpistemicReranker using Rust guardrails, spans & fusion scoring."""

    def __init__(
        self,
        config: RerankerConfig | None = None,
        *,
        relevance_scorer: Callable[[list[tuple[str, str]]], np.ndarray] | None = None,
        primary_detector: Callable[[list[str]], np.ndarray] | None = None,
        robust_detector: Callable[[list[str]], np.ndarray] | None = None,
        device: str | None = None,
    ) -> None:
        super().__init__(
            config=config,
            relevance_scorer=relevance_scorer,
            primary_detector=primary_detector,
            robust_detector=robust_detector,
            device=device,
        )

    def rerank(
        self,
        query_text: str,
        candidates: Sequence[RerankCandidate],
        *,
        top_k: int = 20,
    ) -> list[int]:
        if not candidates or top_k <= 0:
            return []

        deduped: list[RerankCandidate] = []
        seen_ids: set[int] = set()
        for cand in candidates:
            did = int(cand.doc.doc_id)
            if did not in seen_ids:
                seen_ids.add(did)
                deduped.append(cand)

        m = len(deduped)
        cfg = self.config
        q_str = query_text.strip() or " "

        has_inj = np.fromiter(
            (1 if detect_prompt_injection_rust(c.doc.text) else 0 for c in deduped),
            dtype=np.uint8,
            count=m,
        )
        word_counts = np.fromiter(
            (len(c.doc.text.split()) for c in deduped),
            dtype=np.uint32,
            count=m,
        )
        is_prose = float(np.median(word_counts)) >= cfg.min_prose_median_words

        doc_ids = np.fromiter((c.doc.doc_id for c in deduped), dtype=np.uint32, count=m)
        t1_ranks = np.fromiter((c.tier1_rank for c in deduped), dtype=np.uint32, count=m)
        auths = np.fromiter((c.doc.authority for c in deduped), dtype=np.float32, count=m)
        mdls = np.fromiter((c.tier1_mdl for c in deduped), dtype=np.float32, count=m)

        if not is_prose:
            zeros = np.zeros(m, dtype=np.float32)
            ce_s = fs_f = fs_h = fs_t = rad_s = zeros
        else:
            spans_kwic = [
                extract_spans_and_kwic_rust(
                    c.doc.text,
                    q_str,
                    max_words=cfg.max_words,
                    head_words=cfg.span_head_words,
                    tail_start=cfg.span_tail_start,
                    min_span_words=cfg.min_span_words,
                )
                for c in deduped
            ]
            full_clips = [s[0] or " " for s in spans_kwic]
            head_spans = [s[1] or " " for s in spans_kwic]
            tail_spans = [s[2] or " " for s in spans_kwic]
            kwic_clips = [s[3] or " " for s in spans_kwic]

            ce_s = np.ascontiguousarray(
                self._score_relevance([(q_str, clip) for clip in kwic_clips]),
                dtype=np.float32,
            )
            all_primary = np.ascontiguousarray(
                self._score_primary(full_clips + head_spans + tail_spans),
                dtype=np.float32,
            )
            fs_f = np.ascontiguousarray(all_primary[:m], dtype=np.float32)
            fs_h = np.ascontiguousarray(all_primary[m : 2 * m], dtype=np.float32)
            fs_t = np.ascontiguousarray(all_primary[2 * m : 3 * m], dtype=np.float32)
            rad_s = np.ascontiguousarray(self._score_robust(full_clips), dtype=np.float32)

        out_ids = np.empty(min(top_k, m), dtype=np.uint32)
        out_count = ctypes.c_size_t(0)
        rc = _LIB.meridian_rank_score_engine3(
            doc_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            t1_ranks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            auths.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mdls.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            word_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            has_inj.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ce_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            fs_f.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            fs_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            fs_t.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            rad_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            m,
            float(cfg.epistemic_cut),
            float(cfg.injection_penalty),
            float(cfg.min_prose_median_words),
            int(min(top_k, m)),
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.byref(out_count),
        )
        if rc != 0:
            raise RuntimeError(f"meridian_rank_score_engine3 failed ({rc})")
        return [int(x) for x in out_ids[: int(out_count.value)].tolist()]
