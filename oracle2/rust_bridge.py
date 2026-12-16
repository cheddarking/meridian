"""Python ctypes FFI bridge wrapping `crates/meridian-net` for Oracle #2.

Drop-in replacement candidate for `oracle2/evaluate.py --candidate oracle2/rust_bridge.py`
and `oracle2/redteam.py --candidate oracle2/rust_bridge.py`. Consumes strictly `Observable*`
inputs and executes all P2P routing, trust, flood-control, onion planning, and reciprocity
logic inside compiled Rust (`libmeridian_net.so`).
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np

from oracle2.network import (
    ObservableBandwidthRequest,
    ObservableCapsuleSubmission,
    ObservableCrawlProposal,
    ObservableDomainGraph,
)
from oracle2.protocol import ObliviousRoutePlan, ProtocolParams


def _cdylib_filename(crate_name: str) -> str:
    plat = sys.platform.lower()
    if plat.startswith("darwin"):
        return f"lib{crate_name}.dylib"
    if plat.startswith("win") or plat.startswith("cygwin"):
        return f"{crate_name}.dll"
    return f"lib{crate_name}.so"


_CELL_SALT_OUTER = 0x0A11CE01
_CELL_SALT_INNER = 0x0BEEF001
_CRAWL_SALT_OUTER = 0x0C4A0101
_CRAWL_SALT_INNER = 0x0D03A101

_REPO_ROOT = Path(__file__).resolve().parent.parent
_LIB_CANDIDATES = (
    _REPO_ROOT / "target" / "release" / _cdylib_filename("meridian_net"),
    _REPO_ROOT / "target" / "debug" / _cdylib_filename("meridian_net"),
)


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_u8 = ctypes.c_uint8
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u64 = ctypes.c_uint64
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_f64 = ctypes.c_double
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_usize = ctypes.c_size_t
    c_i32 = ctypes.c_int32

    lib.meridian_net_hrw_select_k.argtypes = [
        c_u64_p,
        c_u64_p,
        c_i32_p,
        c_usize,
        c_u64_p,
        c_usize,
        c_usize,
        c_i32,
        c_u8,
        c_usize,
        c_u64,
        c_u64,
        c_i64_p,
        c_usize,
    ]
    lib.meridian_net_hrw_select_k.restype = c_i32

    lib.meridian_net_compute_trust_lens.argtypes = [
        c_usize,
        c_i32_p,
        c_i32_p,
        c_usize,
        c_i32_p,
        c_usize,
        c_f64,
        c_usize,
        c_f64_p,
        c_usize,
    ]
    lib.meridian_net_compute_trust_lens.restype = c_i32

    lib.meridian_net_admit_crawl_update.argtypes = [
        c_u64_p,
        c_u64_p,
        c_i64_p,
        c_usize,
        c_u64_p,
        c_usize,
        c_usize,
        c_u8_p,
        c_i64_p,
    ]
    lib.meridian_net_admit_crawl_update.restype = c_i32

    lib.meridian_net_required_publish_pow_seconds.argtypes = [c_f64, c_f64, c_usize]
    lib.meridian_net_required_publish_pow_seconds.restype = c_f64

    lib.meridian_net_admit_delta_capsules.argtypes = [
        c_u64_p,
        c_u64_p,
        c_u64_p,
        c_u64_p,
        c_f64_p,
        c_usize,
        c_usize,
        c_f64,
        c_f64,
        c_usize,
        c_usize,
        c_u64_p,
        c_usize,
        ctypes.POINTER(c_usize),
    ]
    lib.meridian_net_admit_delta_capsules.restype = c_i32

    lib.meridian_net_plan_oblivious_routes_batch.argtypes = [
        c_i64_p,
        c_usize,
        c_u64_p,
        c_usize,
        c_usize,
        c_i64_p,
        c_i64_p,
        c_usize,
        c_usize,
        c_usize,
        c_u8,
        c_usize,
        c_u64,
        c_i64_p,
        c_i64_p,
        c_u8_p,
    ]
    lib.meridian_net_plan_oblivious_routes_batch.restype = c_i32

    lib.meridian_net_allocate_bandwidth.argtypes = [
        c_u64_p,
        c_u64_p,
        c_f64_p,
        c_f64_p,
        c_usize,
        c_f64,
        c_f64,
        c_f64,
        c_f64,
        c_f64_p,
    ]
    lib.meridian_net_allocate_bandwidth.restype = c_i32


def _load_library() -> ctypes.CDLL:
    for path in _LIB_CANDIDATES:
        if path.is_file():
            lib = ctypes.CDLL(str(path))
            _configure_signatures(lib)
            return lib
    raise FileNotFoundError(
        "Compiled Rust library `libmeridian_net.so` not found. "
        "Run `cargo build --release --workspace` from repo root."
    )


_LIB = _load_library()
_EMPTY_I32 = (ctypes.c_int32 * 1)()
_EMPTY_I64 = (ctypes.c_int64 * 1)()
_EMPTY_U64 = (ctypes.c_uint64 * 1)()

# Preallocated stack buffers avoid NumPy allocations on 4,800 tiny admit_crawl_update calls.
_CRAWL_BUF_CAP = 64
_CRAWL_PIDS = (ctypes.c_uint64 * _CRAWL_BUF_CAP)()
_CRAWL_SUBS = (ctypes.c_uint64 * _CRAWL_BUF_CAP)()
_CRAWL_DIGS = (ctypes.c_int64 * _CRAWL_BUF_CAP)()
_CRAWL_LEASES = (ctypes.c_uint64 * _CRAWL_BUF_CAP)()


def _ptr_u64(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_uint64):
    if arr.size == 0:
        return ctypes.cast(_EMPTY_U64, ctypes.POINTER(ctypes.c_uint64))
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))


def _ptr_i32(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_int32):
    if arr.size == 0:
        return ctypes.cast(_EMPTY_I32, ctypes.POINTER(ctypes.c_int32))
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _ptr_i64(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_int64):
    if arr.size == 0:
        return ctypes.cast(_EMPTY_I64, ctypes.POINTER(ctypes.c_int64))
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


class MeridianProtocol:
    """Oracle #2 compatible protocol wrapper backed by Rust `crates/meridian-net`."""

    def __init__(self, params: ProtocolParams | None = None) -> None:
        self.params = params or ProtocolParams()

    def _hrw_select_k(
        self,
        peer_ids: np.ndarray,
        subnet_prefixes: np.ndarray,
        pow_bits_arr: np.ndarray,
        bucket_ids: np.ndarray,
        k: int,
        salt_outer: int,
        salt_inner: int,
    ) -> np.ndarray:
        n_buckets = len(bucket_ids)
        if k <= 0 or n_buckets == 0:
            return np.full((n_buckets, max(0, k)), -1, dtype=np.int64)

        p_u64 = np.ascontiguousarray(peer_ids, dtype=np.uint64)
        s_u64 = np.ascontiguousarray(subnet_prefixes, dtype=np.uint64)
        pow_i32 = np.ascontiguousarray(pow_bits_arr, dtype=np.int32)
        b_u64 = np.ascontiguousarray(bucket_ids, dtype=np.uint64)
        out = np.empty((n_buckets, k), dtype=np.int64)

        rc = _LIB.meridian_net_hrw_select_k(
            _ptr_u64(p_u64),
            _ptr_u64(s_u64),
            _ptr_i32(pow_i32),
            len(p_u64),
            _ptr_u64(b_u64),
            n_buckets,
            k,
            int(self.params.pow_bits),
            1 if self.params.subnet_first_hrw else 0,
            max(1, int(self.params.max_per_subnet)),
            int(salt_outer),
            int(salt_inner),
            _ptr_i64(out),
            out.size,
        )
        if rc != 0:
            raise RuntimeError(f"meridian_net_hrw_select_k failed ({rc})")
        return out

    def assign_cell_replicas(
        self,
        peer_ids: np.ndarray,
        subnet_prefixes: np.ndarray,
        pow_bits_arr: np.ndarray,
        num_cells: int,
        epoch: int,
    ) -> np.ndarray:
        del epoch
        cell_ids = np.arange(num_cells, dtype=np.uint64)
        return self._hrw_select_k(
            peer_ids=peer_ids,
            subnet_prefixes=subnet_prefixes,
            pow_bits_arr=pow_bits_arr,
            bucket_ids=cell_ids,
            k=self.params.r_replicas,
            salt_outer=_CELL_SALT_OUTER,
            salt_inner=_CELL_SALT_INNER,
        )

    def select_crawl_lease_holders(
        self,
        peer_ids: np.ndarray,
        subnet_prefixes: np.ndarray,
        pow_bits_arr: np.ndarray,
        domain_ids: np.ndarray,
        epoch: int,
    ) -> np.ndarray:
        del epoch
        return self._hrw_select_k(
            peer_ids=peer_ids,
            subnet_prefixes=subnet_prefixes,
            pow_bits_arr=pow_bits_arr,
            bucket_ids=np.asarray(domain_ids, dtype=np.uint64),
            k=self.params.crawl_quorum_k,
            salt_outer=_CRAWL_SALT_OUTER,
            salt_inner=_CRAWL_SALT_INNER,
        )

    def compute_trust_lens(
        self,
        graph: ObservableDomainGraph,
        seed_domains: np.ndarray | None,
    ) -> np.ndarray:
        n = int(graph.num_domains)
        if n == 0:
            return np.empty(0, dtype=np.float64)

        src = np.ascontiguousarray(graph.edge_src, dtype=np.int32)
        dst = np.ascontiguousarray(graph.edge_dst, dtype=np.int32)
        seeds = (
            np.ascontiguousarray(seed_domains, dtype=np.int32)
            if seed_domains is not None and len(seed_domains) > 0
            else np.empty(0, dtype=np.int32)
        )
        out = np.empty(n, dtype=np.float64)
        rc = _LIB.meridian_net_compute_trust_lens(
            n,
            _ptr_i32(src),
            _ptr_i32(dst),
            len(src),
            _ptr_i32(seeds),
            len(seeds),
            float(self.params.ppr_alpha),
            max(1, int(self.params.ppr_iters)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n,
        )
        if rc != 0:
            raise RuntimeError(f"meridian_net_compute_trust_lens failed ({rc})")
        return out

    def admit_crawl_update(
        self,
        proposals: list[ObservableCrawlProposal],
        lease_holders: set[int],
    ) -> int | None:
        if not proposals or not lease_holders:
            return None

        n_p = len(proposals)
        n_l = len(lease_holders)
        has_digest = ctypes.c_uint8(0)
        out_digest = ctypes.c_int64(0)

        if n_p <= _CRAWL_BUF_CAP and n_l <= _CRAWL_BUF_CAP:
            for i, prop in enumerate(proposals):
                _CRAWL_PIDS[i] = prop.peer_id
                _CRAWL_SUBS[i] = prop.subnet_prefix
                _CRAWL_DIGS[i] = prop.content_digest
            for j, lid in enumerate(lease_holders):
                _CRAWL_LEASES[j] = lid
            rc = _LIB.meridian_net_admit_crawl_update(
                _CRAWL_PIDS,
                _CRAWL_SUBS,
                _CRAWL_DIGS,
                n_p,
                _CRAWL_LEASES,
                n_l,
                int(self.params.crawl_quorum_threshold),
                ctypes.byref(has_digest),
                ctypes.byref(out_digest),
            )
        else:
            pids = np.fromiter((p.peer_id for p in proposals), dtype=np.uint64, count=n_p)
            subs = np.fromiter((p.subnet_prefix for p in proposals), dtype=np.uint64, count=n_p)
            digs = np.fromiter((p.content_digest for p in proposals), dtype=np.int64, count=n_p)
            leases = np.fromiter(lease_holders, dtype=np.uint64, count=n_l)
            rc = _LIB.meridian_net_admit_crawl_update(
                _ptr_u64(pids),
                _ptr_u64(subs),
                _ptr_i64(digs),
                n_p,
                _ptr_u64(leases),
                n_l,
                int(self.params.crawl_quorum_threshold),
                ctypes.byref(has_digest),
                ctypes.byref(out_digest),
            )
        if rc != 0:
            raise RuntimeError(f"meridian_net_admit_crawl_update failed ({rc})")
        return int(out_digest.value) if has_digest.value else None

    def required_publish_pow_seconds(self, domain_update_index: int) -> float:
        return float(
            _LIB.meridian_net_required_publish_pow_seconds(
                float(self.params.base_publish_pow_s),
                float(self.params.progressive_pow_exponent),
                max(0, int(domain_update_index)),
            )
        )

    def admit_delta_capsules(
        self,
        submissions: list[ObservableCapsuleSubmission],
        capacity: int,
    ) -> list[int]:
        if capacity <= 0 or not submissions:
            return []
        n = len(submissions)
        sids = np.fromiter((s.submission_id for s in submissions), dtype=np.uint64, count=n)
        dids = np.fromiter((s.domain_id for s in submissions), dtype=np.uint64, count=n)
        pids = np.fromiter((s.peer_id for s in submissions), dtype=np.uint64, count=n)
        subs = np.fromiter((s.subnet_prefix for s in submissions), dtype=np.uint64, count=n)
        pows = np.fromiter((s.pow_seconds for s in submissions), dtype=np.float64, count=n)

        out_cap = min(capacity, n)
        out_ids = np.empty(out_cap, dtype=np.uint64)
        out_count = ctypes.c_size_t(0)
        rc = _LIB.meridian_net_admit_delta_capsules(
            _ptr_u64(sids),
            _ptr_u64(dids),
            _ptr_u64(pids),
            _ptr_u64(subs),
            pows.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n,
            int(capacity),
            float(self.params.base_publish_pow_s),
            float(self.params.progressive_pow_exponent),
            max(1, int(self.params.max_capsules_per_domain_per_epoch)),
            max(1, int(self.params.max_capsules_per_subnet_per_epoch)),
            _ptr_u64(out_ids),
            out_cap,
            ctypes.byref(out_count),
        )
        if rc != 0:
            raise RuntimeError(f"meridian_net_admit_delta_capsules failed ({rc})")
        return out_ids[: int(out_count.value)].tolist()

    def plan_oblivious_routes_batch(
        self,
        online_peer_indices: np.ndarray,
        peer_subnets: np.ndarray,
        num_cells: int,
        user_peer_indices: np.ndarray,
        query_target_cells: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_n, k_real = query_target_cells.shape
        hops = max(0, int(self.params.relay_hops))
        n_decoy = max(0, int(self.params.decoy_cells_per_query))

        online = np.ascontiguousarray(online_peer_indices, dtype=np.int64)
        subnets = np.ascontiguousarray(peer_subnets, dtype=np.uint64)
        users = np.ascontiguousarray(user_peer_indices, dtype=np.int64)
        targets = np.ascontiguousarray(query_target_cells, dtype=np.int64)

        out_hops = np.empty((q_n, hops), dtype=np.int64)
        out_fetch = np.empty((q_n, k_real + n_decoy), dtype=np.int64)
        out_real_u8 = np.empty((q_n, k_real + n_decoy), dtype=np.uint8)
        seed = int(rng.integers(0, (1 << 63) - 1, dtype=np.int64))

        rc = _LIB.meridian_net_plan_oblivious_routes_batch(
            _ptr_i64(online),
            len(online),
            _ptr_u64(subnets),
            len(subnets),
            int(num_cells),
            _ptr_i64(users),
            _ptr_i64(targets),
            q_n,
            k_real,
            hops,
            1 if self.params.subnet_diverse_relays else 0,
            n_decoy,
            seed,
            _ptr_i64(out_hops) if hops > 0 else _EMPTY_I64,
            _ptr_i64(out_fetch),
            out_real_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError(f"meridian_net_plan_oblivious_routes_batch failed ({rc})")
        return out_hops, out_fetch, out_real_u8.astype(bool)

    def plan_oblivious_route(
        self,
        online_peer_indices: np.ndarray,
        peer_subnets: np.ndarray,
        num_cells: int,
        user_peer_index: int,
        target_cells: list[int],
        rng: np.random.Generator,
    ) -> ObliviousRoutePlan:
        hops, fetch_cells, _ = self.plan_oblivious_routes_batch(
            online_peer_indices=online_peer_indices,
            peer_subnets=peer_subnets,
            num_cells=num_cells,
            user_peer_indices=np.array([user_peer_index], dtype=np.int64),
            query_target_cells=np.asarray([target_cells], dtype=np.int64),
            rng=rng,
        )
        return ObliviousRoutePlan(
            relay_hops=self.params.relay_hops,
            hop_peers=hops.tolist(),
            query_cells=fetch_cells.tolist(),
            mix_jitter_ms=self.params.mix_jitter_ms,
            fixed_frame_padding=self.params.fixed_frame_padding,
        )

    def allocate_bandwidth(
        self,
        requests: list[ObservableBandwidthRequest],
        total_capacity: float,
    ) -> dict[int, float]:
        if total_capacity <= 0.0 or not requests:
            return {}
        n = len(requests)
        pids = np.fromiter((r.peer_id for r in requests), dtype=np.uint64, count=n)
        subs = np.fromiter((r.subnet_prefix for r in requests), dtype=np.uint64, count=n)
        dems = np.fromiter((r.demand_units for r in requests), dtype=np.float64, count=n)
        creds = np.fromiter((r.reciprocity_credit for r in requests), dtype=np.float64, count=n)
        out = np.empty(n, dtype=np.float64)

        rc = _LIB.meridian_net_allocate_bandwidth(
            _ptr_u64(pids),
            _ptr_u64(subs),
            dems.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            creds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n,
            float(total_capacity),
            float(self.params.free_tier_capacity_frac),
            float(self.params.free_tier_per_peer_cap),
            float(self.params.free_tier_per_subnet_cap),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"meridian_net_allocate_bandwidth failed ({rc})")
        return dict(zip(pids.tolist(), out.tolist()))
