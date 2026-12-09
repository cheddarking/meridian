"""Python ctypes FFI bridge wrapping `crates/meridian-compress` for Oracle #1.

Drop-in replacement candidate for `oracle1/evaluate.py --candidate oracle1/rust_bridge.py`
and `oracle1/redteam.py --candidate oracle1/rust_bridge.py`. Enforces strict
`CrawlDocument`-only input isolation and real binary `MRD1` round-trip reconstruction.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Sequence

import numpy as np

from oracle1.corpus import CrawlDocument

_REPO_ROOT = Path(__file__).resolve().parent.parent
_LIB_CANDIDATES = (
    _REPO_ROOT / "target" / "release" / "libmeridian_compress.so",
    _REPO_ROOT / "target" / "debug" / "libmeridian_compress.so",
)


def _load_library() -> ctypes.CDLL:
    for path in _LIB_CANDIDATES:
        if path.is_file():
            lib = ctypes.CDLL(str(path))
            _configure_signatures(lib)
            return lib
    raise FileNotFoundError(
        "Compiled Rust library not found. Run `cargo build --release --workspace` from repo root."
    )


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_usize = ctypes.c_size_t

    lib.meridian_index_build.argtypes = [
        c_usize,
        c_usize,
        c_u32_p,
        c_f32_p,
        c_f32_p,
        c_u8_p,
        c_u64_p,
        c_u8_p,
        c_u64_p,
        c_u8_p,
        c_u64_p,
    ]
    lib.meridian_index_build.restype = ctypes.c_void_p

    lib.meridian_index_serialize.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(c_u8_p),
        ctypes.POINTER(c_usize),
    ]
    lib.meridian_index_serialize.restype = ctypes.c_int32

    lib.meridian_bytes_free.argtypes = [c_u8_p, c_usize]
    lib.meridian_bytes_free.restype = None

    lib.meridian_index_deserialize.argtypes = [c_u8_p, c_usize]
    lib.meridian_index_deserialize.restype = ctypes.c_void_p

    lib.meridian_index_search.argtypes = [
        ctypes.c_void_p,
        c_f32_p,
        c_usize,
        c_u8_p,
        c_u64_p,
        c_usize,
        c_usize,
        c_u32_p,
        ctypes.POINTER(c_usize),
    ]
    lib.meridian_index_search.restype = ctypes.c_int32

    lib.meridian_index_doc_count.argtypes = [ctypes.c_void_p]
    lib.meridian_index_doc_count.restype = c_usize

    lib.meridian_index_copy_doc_ids_and_mdl.argtypes = [
        ctypes.c_void_p,
        c_u32_p,
        c_f32_p,
        c_usize,
    ]
    lib.meridian_index_copy_doc_ids_and_mdl.restype = ctypes.c_int32

    lib.meridian_index_free.argtypes = [ctypes.c_void_p]
    lib.meridian_index_free.restype = None


_LIB = _load_library()
_EMPTY_U8 = (ctypes.c_uint8 * 1)()


def _pack_strs(items: Sequence[str]) -> tuple[bytes, np.ndarray, np.ndarray]:
    encoded = [s.encode("utf-8") for s in items]
    lens = np.fromiter((len(b) for b in encoded), dtype=np.uint64, count=len(encoded))
    offsets = np.empty(len(encoded) + 1, dtype=np.uint64)
    offsets[0] = 0
    np.cumsum(lens, out=offsets[1:])
    joined = b"".join(encoded)
    buf = np.frombuffer(joined, dtype=np.uint8) if joined else np.empty(0, dtype=np.uint8)
    return joined, buf, offsets


def _u8_ptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_uint8):
    if arr.size == 0:
        return ctypes.cast(_EMPTY_U8, ctypes.POINTER(ctypes.c_uint8))
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


class MeridianIndex:
    """Oracle #1 compatible wrapper backed by Rust `meridian-compress` (`MRD1` v1)."""

    def __init__(self, handle: int, dim: int) -> None:
        self._handle: int | None = handle
        self._lib = _LIB
        self.dim = int(dim)

        n = int(self._lib.meridian_index_doc_count(self._handle))
        doc_ids = np.empty(n, dtype=np.uint32)
        mdl = np.empty(n, dtype=np.float32)
        if n > 0:
            rc = self._lib.meridian_index_copy_doc_ids_and_mdl(
                self._handle,
                doc_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                mdl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n,
            )
            if rc != 0:
                raise RuntimeError(f"meridian_index_copy_doc_ids_and_mdl failed ({rc})")
        self.doc_ids = doc_ids
        self.mdl_surprisals = mdl

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib is not None:
            lib.meridian_index_free(handle)
            self._handle = None

    @classmethod
    def build(cls, docs: Sequence[CrawlDocument], dim: int = 256) -> MeridianIndex:
        """Build a compressed index directly in Rust using only `CrawlDocument` fields."""
        n = len(docs)
        if n == 0:
            raise ValueError("Cannot build MeridianIndex on empty corpus")

        doc_ids = np.fromiter((d.doc_id for d in docs), dtype=np.uint32, count=n)
        authorities = np.fromiter((d.authority for d in docs), dtype=np.float32, count=n)
        embs = np.ascontiguousarray(
            np.vstack([np.asarray(d.embedding, dtype=np.float32) for d in docs]),
            dtype=np.float32,
        )

        _uj, u_buf, u_off = _pack_strs([d.url for d in docs])
        _dj, d_buf, d_off = _pack_strs([d.domain for d in docs])
        _tj, t_buf, t_off = _pack_strs([d.text for d in docs])

        handle = _LIB.meridian_index_build(
            n,
            dim,
            doc_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            authorities.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            embs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            _u8_ptr(u_buf),
            u_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            _u8_ptr(d_buf),
            d_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            _u8_ptr(t_buf),
            t_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        if not handle:
            raise RuntimeError("Rust meridian_index_build returned null handle")
        return cls(handle, dim)

    def serialize(self) -> bytes:
        """Serialize the Rust index into an exact RFC-001 `MRD1` byte blob."""
        if not self._handle:
            raise RuntimeError("Index handle already freed")
        out_ptr = ctypes.POINTER(ctypes.c_uint8)()
        out_len = ctypes.c_size_t(0)
        rc = self._lib.meridian_index_serialize(
            self._handle,
            ctypes.byref(out_ptr),
            ctypes.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"meridian_index_serialize failed ({rc})")
        try:
            return ctypes.string_at(out_ptr, int(out_len.value))
        finally:
            self._lib.meridian_bytes_free(out_ptr, out_len)

    @classmethod
    def deserialize(cls, blob: bytes) -> MeridianIndex:
        """Reconstruct a ready-to-query Rust `MeridianIndex` from `MRD1` bytes."""
        if len(blob) < 43:
            raise ValueError("Serialized MeridianIndex blob too short")
        arr = np.frombuffer(blob, dtype=np.uint8)
        dim = int(np.frombuffer(blob[9:13], dtype="<u4")[0])
        handle = _LIB.meridian_index_deserialize(
            _u8_ptr(arr),
            len(blob),
        )
        if not handle:
            raise ValueError("Rust meridian_index_deserialize failed on MRD1 blob")
        return cls(handle, dim)

    def search(
        self,
        query_vec: np.ndarray,
        query_tokens: Sequence[str],
        top_k: int = 20,
    ) -> list[int]:
        """Execute L1-LUT RaBitQ + Rare-Token + Track A/B search in Rust."""
        if not self._handle or top_k <= 0:
            return []
        q = np.ascontiguousarray(np.asarray(query_vec, dtype=np.float32))
        if q.shape[0] != self.dim:
            raise ValueError(f"Expected query dim {self.dim}, got {q.shape[0]}")

        tok_list = [str(t) for t in query_tokens]
        _qj, q_buf, q_off = _pack_strs(tok_list)
        out_ids = np.empty(top_k, dtype=np.uint32)
        out_count = ctypes.c_size_t(0)

        rc = self._lib.meridian_index_search(
            self._handle,
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.dim,
            _u8_ptr(q_buf),
            q_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            len(tok_list),
            top_k,
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.byref(out_count),
        )
        if rc != 0:
            raise RuntimeError(f"meridian_index_search failed ({rc})")
        return [int(x) for x in out_ids[: int(out_count.value)].tolist()]
