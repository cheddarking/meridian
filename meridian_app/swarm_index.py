"""Rust-backed P2P Swarm Atlas router speaking 2-hop encrypted MNET v1 onion circuits."""

from __future__ import annotations

import ctypes
import json
import random
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from meridian_app.peers import (
    SWARM_DIRECTORY_FORMAT,
    encode_peer_invite,
    fetch_bootstrap_peers,
    validate_peer_addr,
    write_swarm_config,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_LIB_CANDIDATES = (
    _REPO_ROOT / "target" / "release" / "libmeridian_net.so",
    _REPO_ROOT / "target" / "debug" / "libmeridian_net.so",
)

_CELL_SALT_OUTER = 0x0A11CE01
_CELL_SALT_INNER = 0x0BEEF001
_MAX_ONION_DOC_IDS = 494
_PEER_COOLDOWN_S = 10.0


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_u8 = ctypes.c_uint8
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u16 = ctypes.c_uint16
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_i32 = ctypes.c_int32
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u32 = ctypes.c_uint32
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)
    c_u64 = ctypes.c_uint64
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_usize = ctypes.c_size_t
    c_usize_p = ctypes.POINTER(ctypes.c_size_t)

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

    lib.meridian_net_onion_shard_search.argtypes = [
        c_u8_p,
        c_usize,
        c_u64,
        c_usize,
        c_u8_p,
        c_u64_p,
        c_u8_p,
        c_u8_p,
        c_u16,
        c_f32_p,
        c_usize,
        c_u8_p,
        c_u64_p,
        c_usize,
        c_u16,
        c_u64,
        c_u64,
        c_u32_p,
        c_usize,
        c_usize_p,
    ]
    lib.meridian_net_onion_shard_search.restype = c_i32

    lib.meridian_net_onion_ping.argtypes = [
        c_u8_p,
        c_usize,
        c_u64,
        c_usize,
        c_u8_p,
        c_u64_p,
        c_u8_p,
        c_u8_p,
        c_u64,
        c_u64,
        c_u64_p,
        c_u16_p,
        c_u64_p,
        c_u64_p,
    ]
    lib.meridian_net_onion_ping.restype = c_i32

    lib.meridian_net_onion_delta_ingest.argtypes = [
        c_u8_p,
        c_usize,
        c_u64,
        c_usize,
        c_u8_p,
        c_u64_p,
        c_u8_p,
        c_u8_p,
        c_u16,
        c_u32,
        c_u64,
        ctypes.c_float,
        ctypes.c_float,
        c_f32_p,
        c_usize,
        c_u8_p,
        c_u64_p,
        c_usize,
        c_u64,
        c_u64,
        c_u32_p,
    ]
    lib.meridian_net_onion_delta_ingest.restype = c_i32


def _load_net_lib() -> ctypes.CDLL:
    for path in _LIB_CANDIDATES:
        if path.is_file():
            lib = ctypes.CDLL(str(path))
            _configure_signatures(lib)
            return lib
    raise FileNotFoundError(
        "Compiled Rust library `libmeridian_net.so` not found. "
        "Run `cargo build --release --workspace` from repo root."
    )


_LIB = _load_net_lib()
_EMPTY_U8 = (ctypes.c_uint8 * 1)()
_EMPTY_U64 = (ctypes.c_uint64 * 1)()
_EMPTY_U32 = (ctypes.c_uint32 * 1)()


def _pack_utf8_strings(items: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.empty(len(items) + 1, dtype=np.uint64)
    offsets[0] = 0
    total = 0
    chunks: list[bytes] = []
    for pos, text in enumerate(items, start=1):
        b = str(text).encode("utf-8")
        chunks.append(b)
        total += len(b)
        offsets[pos] = total
    joined = b"".join(chunks)
    data = np.frombuffer(joined, dtype=np.uint8).copy() if joined else np.empty(0, dtype=np.uint8)
    return data, offsets


def _u8_ptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_uint8):
    if arr.size == 0:
        return ctypes.cast(_EMPTY_U8, ctypes.POINTER(ctypes.c_uint8))
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _u64_ptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_uint64):
    if arr.size == 0:
        return ctypes.cast(_EMPTY_U64, ctypes.POINTER(ctypes.c_uint64))
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))


@dataclass(frozen=True)
class SwarmPeer:
    """Descriptor for an online/configured `meridian-node` swarm member."""

    peer_id: int
    subnet_prefix: int
    pow_bits: int
    addr: str
    key_bytes: bytes
    assigned_shards: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "peer_id": int(self.peer_id),
            "subnet_prefix": int(self.subnet_prefix),
            "pow_bits": int(self.pow_bits),
            "addr": str(self.addr),
            "key_hex": self.key_bytes.hex(),
            "assigned_shards": [int(s) for s in self.assigned_shards],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SwarmPeer:
        key_bytes = bytes.fromhex(str(raw["key_hex"]).strip())
        if len(key_bytes) != 32:
            raise ValueError(f"Expected 32-byte key_hex for peer {raw.get('peer_id')}")
        shards = tuple(int(s) for s in (raw.get("assigned_shards") or ()))
        return cls(
            peer_id=int(raw["peer_id"]),
            subnet_prefix=int(raw.get("subnet_prefix", 1)),
            pow_bits=int(raw.get("pow_bits", 18)),
            addr=str(raw["addr"]),
            key_bytes=key_bytes,
            assigned_shards=shards,
        )


def assign_shards_hrw(
    peers: Sequence[SwarmPeer],
    num_shards: int,
    *,
    replicas: int = 3,
    min_pow_bits: int = 18,
) -> dict[int, list[int]]:
    """Assign each shard `0..num_shards-1` to `replicas` distinct-subnet peers via Rust HRW."""
    if num_shards <= 0 or not peers or replicas <= 0:
        return {sid: [] for sid in range(max(0, num_shards))}

    k_eff = min(len(peers), int(replicas))
    p_ids = np.array([p.peer_id for p in peers], dtype=np.uint64)
    p_subs = np.array([p.subnet_prefix for p in peers], dtype=np.uint64)
    p_pows = np.array([p.pow_bits for p in peers], dtype=np.int32)
    buckets = np.arange(num_shards, dtype=np.uint64)
    out = np.full(num_shards * k_eff, -1, dtype=np.int64)

    rc = _LIB.meridian_net_hrw_select_k(
        p_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        p_subs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        p_pows.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        len(peers),
        buckets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        num_shards,
        k_eff,
        int(min_pow_bits),
        1,
        1,
        _CELL_SALT_OUTER,
        _CELL_SALT_INNER,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out.size,
    )
    if rc != 0:
        raise RuntimeError(f"meridian_net_hrw_select_k failed with rc={rc}")

    mapping: dict[int, list[int]] = {}
    for sid in range(num_shards):
        row = out[sid * k_eff : (sid + 1) * k_eff]
        mapping[sid] = [int(pid) for pid in row if pid >= 0]
    return mapping


def _build_onion_circuit(
    relays: Sequence[SwarmPeer],
    host: SwarmPeer,
) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble entry addr + Sphinx hop `(next_hop_addr, this_hop_key)` arrays in Rust order."""
    if not relays:
        entry_b = host.addr.encode("utf-8")
        empty_d, empty_o = _pack_utf8_strings(())
        empty_k = np.empty(0, dtype=np.uint8)
        host_k = np.frombuffer(host.key_bytes, dtype=np.uint8).copy()
        return entry_b, empty_d, empty_o, empty_k, host_k

    entry_b = relays[0].addr.encode("utf-8")
    hop_addrs = [r.addr for r in relays[1:]] + [host.addr]
    hop_data, hop_offsets = _pack_utf8_strings(hop_addrs)
    hop_keys_bytes = b"".join(r.key_bytes for r in relays)
    hop_keys = np.frombuffer(hop_keys_bytes, dtype=np.uint8).copy()
    host_k = np.frombuffer(host.key_bytes, dtype=np.uint8).copy()
    return entry_b, hop_data, hop_offsets, hop_keys, host_k


def onion_shard_search_rpc(
    relays: Sequence[SwarmPeer],
    host: SwarmPeer,
    shard_id: int,
    query_vec: np.ndarray,
    query_tokens: Sequence[str],
    top_k: int,
    *,
    circuit_id: int,
    seed: int,
    timeout_ms: int = 2500,
) -> tuple[int, list[int]]:
    """Execute one 0..2-hop encrypted MNET v1 shard search RPC via Rust C-ABI."""
    entry_b, hop_d, hop_o, hop_k, host_k = _build_onion_circuit(relays, host)
    entry_arr = np.frombuffer(entry_b, dtype=np.uint8)
    q = np.ascontiguousarray(query_vec, dtype=np.float32)
    tok_d, tok_o = _pack_utf8_strings([str(t) for t in query_tokens])

    cap = max(1, min(_MAX_ONION_DOC_IDS, int(top_k)))
    out_ids = np.empty(cap, dtype=np.uint32)
    out_count = ctypes.c_size_t(0)

    rc = _LIB.meridian_net_onion_shard_search(
        _u8_ptr(entry_arr),
        len(entry_b),
        int(circuit_id),
        len(relays),
        _u8_ptr(hop_d),
        _u64_ptr(hop_o),
        _u8_ptr(hop_k),
        _u8_ptr(host_k),
        int(shard_id),
        q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(q.shape[0]),
        _u8_ptr(tok_d),
        _u64_ptr(tok_o),
        len(query_tokens),
        int(cap),
        int(seed),
        int(timeout_ms),
        out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        cap,
        ctypes.byref(out_count),
    )
    if rc == 0:
        cnt = min(cap, int(out_count.value))
        return 0, [int(x) for x in out_ids[:cnt].tolist()]
    return int(rc), []


def onion_ping_rpc(
    host: SwarmPeer,
    relays: Sequence[SwarmPeer] = (),
    *,
    circuit_id: int = 1,
    seed: int = 1,
    timeout_ms: int = 1200,
) -> dict[str, Any] | None:
    """Ping a peer via encrypted MNET v1 frame; returns live stats dict or None if offline."""
    entry_b, hop_d, hop_o, hop_k, host_k = _build_onion_circuit(relays, host)
    entry_arr = np.frombuffer(entry_b, dtype=np.uint8)

    out_pid = ctypes.c_uint64(0)
    out_shards = ctypes.c_uint16(0)
    out_queries = ctypes.c_uint64(0)
    out_relayed = ctypes.c_uint64(0)

    rc = _LIB.meridian_net_onion_ping(
        _u8_ptr(entry_arr),
        len(entry_b),
        int(circuit_id),
        len(relays),
        _u8_ptr(hop_d),
        _u64_ptr(hop_o),
        _u8_ptr(hop_k),
        _u8_ptr(host_k),
        int(seed),
        int(timeout_ms),
        ctypes.byref(out_pid),
        ctypes.byref(out_shards),
        ctypes.byref(out_queries),
        ctypes.byref(out_relayed),
    )
    if rc != 0:
        return None
    return {
        "peer_id": int(out_pid.value),
        "shards_loaded": int(out_shards.value),
        "queries_served": int(out_queries.value),
        "frames_relayed": int(out_relayed.value),
        "online": True,
    }


def onion_delta_ingest_rpc(
    relays: Sequence[SwarmPeer],
    host: SwarmPeer,
    shard_id: int,
    doc_id: int,
    published_ts: int,
    authority: float,
    mdl: float,
    embedding: np.ndarray,
    tokens: Sequence[str],
    *,
    circuit_id: int,
    seed: int,
    timeout_ms: int = 2500,
) -> tuple[int, int]:
    """Push a newly crawled page into a peer node's live ring buffer via encrypted onion RPC."""
    entry_b, hop_d, hop_o, hop_k, host_k = _build_onion_circuit(relays, host)
    entry_arr = np.frombuffer(entry_b, dtype=np.uint8)
    emb = np.ascontiguousarray(np.asarray(embedding, dtype=np.float32))
    tok_d, tok_o = _pack_utf8_strings([str(t) for t in tokens])
    out_cnt = ctypes.c_uint32(0)

    rc = _LIB.meridian_net_onion_delta_ingest(
        _u8_ptr(entry_arr),
        len(entry_b),
        int(circuit_id),
        len(relays),
        _u8_ptr(hop_d),
        _u64_ptr(hop_o),
        _u8_ptr(hop_k),
        _u8_ptr(host_k),
        int(shard_id),
        int(doc_id),
        int(max(0, published_ts)),
        float(authority),
        float(mdl),
        emb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(emb.shape[0]),
        _u8_ptr(tok_d),
        _u64_ptr(tok_o),
        len(tokens),
        int(seed),
        int(timeout_ms),
        ctypes.byref(out_cnt),
    )
    return int(rc), int(out_cnt.value)


class SwarmMeridianIndex:
    """Distributed P2P index routing Tier-0B slice queries over encrypted 2-hop onion circuits."""

    def __init__(
        self,
        corpus_dir: Path | str,
        swarm_config_path: Path | str,
        *,
        rpc_timeout_ms: int = 2500,
    ) -> None:
        self._dir = Path(corpus_dir)
        self._swarm_path = Path(swarm_config_path)
        atlas_path = self._dir / "atlas.json"
        centroids_path = self._dir / "atlas_centroids.f32.npy"
        if not atlas_path.is_file() or not centroids_path.is_file():
            raise FileNotFoundError(f"Expected atlas.json and atlas_centroids.f32.npy in {self._dir}")
        if not self._swarm_path.is_file():
            raise FileNotFoundError(f"Expected swarm config file {self._swarm_path}")

        self.atlas: dict[str, Any] = json.loads(atlas_path.read_text(encoding="utf-8"))
        self.dim = int(self.atlas["dim"])
        self.num_docs = int(self.atlas["num_docs"])
        self.num_shards = int(self.atlas["num_shards"])
        self.default_shard_probe = int(self.atlas.get("default_shard_probe", 3))
        self.total_index_bytes = int(self.atlas["total_index_bytes"])
        self.bytes_per_page = float(self.atlas["bytes_per_page"])

        cents = np.asarray(np.load(centroids_path), dtype=np.float32)
        norms = np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
        self.centroids: np.ndarray = np.ascontiguousarray(cents / norms, dtype=np.float32)

        mdl_path = self._dir / "mdl_surprisals.u8.npy"
        self._mdl_u8: np.ndarray | None = (
            np.load(mdl_path, mmap_mode="r") if mdl_path.is_file() else None
        )

        cfg = json.loads(self._swarm_path.read_text(encoding="utf-8"))
        self.replication_factor = int(cfg.get("replicas", 3))
        self._mix_jitter_ms = int(cfg.get("mix_jitter_ms", 4))
        self._peers: list[SwarmPeer] = [
            SwarmPeer.from_dict(p) for p in (cfg.get("peers") or [])
        ]
        if not self._peers:
            raise ValueError(f"No swarm peers configured in {self._swarm_path}")
        self._peer_by_id: dict[int, SwarmPeer] = {}
        self._peer_idx_by_id: dict[int, int] = {}
        self._shard_replicas: dict[int, list[int]] = {}
        self._rebuild_routing_unlocked()

        self._rpc_timeout_ms = int(rpc_timeout_ms)
        self._rng = random.SystemRandom()
        self._circuit_seq = 1
        self._state_lock = threading.Lock()
        self._unhealthy_until: dict[int, float] = {}
        self._peer_online: dict[int, bool] = {p.peer_id: True for p in self._peers}
        self._peer_stats: dict[int, dict[str, Any]] = {}
        self.queries_routed_via_onion = 0
        self.decoy_circuits_sent = 0
        self.failovers_recovered = 0
        self.hot_deltas_ingested = 0
        self.last_query_telemetry: dict[str, Any] = {
            "enabled": True,
            "real_shards": 0,
            "decoy_circuits": 0,
            "circuits_total": 0,
            "onion_hops": 0,
            "failovers": 0,
            "online_peers": len(self._peers),
            "total_peers": len(self._peers),
            "replicas": self.replication_factor,
        }
        self._pool = ThreadPoolExecutor(
            max_workers=max(4, min(16, (self.default_shard_probe + 2) * 2))
        )

    def _rebuild_routing_unlocked(self) -> None:
        self._peer_by_id = {p.peer_id: p for p in self._peers}
        self._peer_idx_by_id = {p.peer_id: idx for idx, p in enumerate(self._peers)}
        hrw_full = assign_shards_hrw(
            self._peers,
            self.num_shards,
            replicas=len(self._peers),
            min_pow_bits=0,
        )
        shard_replicas: dict[int, list[int]] = {}
        for sid in range(self.num_shards):
            actual_hosts = {p.peer_id for p in self._peers if sid in p.assigned_shards}
            ordered = [pid for pid in hrw_full.get(sid, []) if pid in actual_hosts]
            for pid in sorted(actual_hosts):
                if pid not in ordered:
                    ordered.append(pid)
            shard_replicas[sid] = ordered
        self._shard_replicas = shard_replicas

    def _peer_entry_unlocked(self, peer: SwarmPeer, now: float) -> dict[str, Any]:
        online = bool(
            self._peer_online.get(peer.peer_id, True)
            and self._unhealthy_until.get(peer.peer_id, 0.0) <= now
        )
        entry = peer.to_dict()
        entry["online"] = online
        entry["stats"] = dict(self._peer_stats.get(peer.peer_id, {}))
        entry["invite"] = encode_peer_invite(peer)
        return entry

    def list_peers_info(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._state_lock:
            return [self._peer_entry_unlocked(p, now) for p in self._peers]

    def export_public_directory(self) -> dict[str, Any]:
        peers_info = self.list_peers_info()
        return {
            "format": SWARM_DIRECTORY_FORMAT,
            "swarm_mode": True,
            "num_shards": self.num_shards,
            "replicas": self.replication_factor,
            "onion_hops": min(2, max(0, len(peers_info) - 1)),
            "peers": peers_info,
        }

    def add_peer(
        self,
        peer: SwarmPeer,
        *,
        verify_ping: bool = True,
        persist: bool = True,
        timeout_ms: int = 2000,
    ) -> dict[str, Any]:
        """Verify and dynamically admit a remote `meridian-node` peer into the live swarm."""
        norm_addr = validate_peer_addr(peer.addr)
        clean_peer = SwarmPeer(
            peer_id=int(peer.peer_id),
            subnet_prefix=int(peer.subnet_prefix),
            pow_bits=int(peer.pow_bits),
            addr=norm_addr,
            key_bytes=bytes(peer.key_bytes),
            assigned_shards=tuple(int(s) for s in peer.assigned_shards),
        )
        ping_stats: dict[str, Any] | None = None
        if verify_ping:
            ping_stats = onion_ping_rpc(clean_peer, timeout_ms=timeout_ms)
            if ping_stats is None:
                raise ValueError(
                    f"Peer {clean_peer.peer_id} at {clean_peer.addr} failed encrypted MNET v1 handshake"
                )

        now = time.monotonic()
        with self._state_lock:
            idx = next(
                (i for i, existing in enumerate(self._peers) if existing.peer_id == clean_peer.peer_id),
                None,
            )
            if idx is not None:
                self._peers[idx] = clean_peer
            else:
                self._peers.append(clean_peer)
            self._rebuild_routing_unlocked()
            self._peer_online[clean_peer.peer_id] = True
            self._unhealthy_until.pop(clean_peer.peer_id, None)
            if ping_stats is not None:
                self._peer_stats[clean_peer.peer_id] = ping_stats
            if persist:
                write_swarm_config(
                    self._swarm_path,
                    self._peers,
                    corpus_dir=self._dir,
                    num_shards=self.num_shards,
                    replicas=self.replication_factor,
                    mix_jitter_ms=self._mix_jitter_ms,
                )
            return self._peer_entry_unlocked(clean_peer, now)

    def remove_peer(self, peer_id: int, *, persist: bool = True) -> list[dict[str, Any]]:
        """Remove a peer by ID while keeping at least one active peer in the swarm."""
        target = int(peer_id)
        now = time.monotonic()
        with self._state_lock:
            if target not in self._peer_by_id:
                raise ValueError(f"Unknown swarm peer_id: {target}")
            if len(self._peers) <= 1:
                raise ValueError("Cannot remove the last remaining peer from swarm")
            self._peers = [p for p in self._peers if p.peer_id != target]
            self._peer_online.pop(target, None)
            self._unhealthy_until.pop(target, None)
            self._peer_stats.pop(target, None)
            self._rebuild_routing_unlocked()
            if persist:
                write_swarm_config(
                    self._swarm_path,
                    self._peers,
                    corpus_dir=self._dir,
                    num_shards=self.num_shards,
                    replicas=self.replication_factor,
                    mix_jitter_ms=self._mix_jitter_ms,
                )
            return [self._peer_entry_unlocked(p, now) for p in self._peers]

    def bootstrap_from_url(
        self,
        bootstrap_url: str,
        *,
        verify_ping: bool = True,
    ) -> dict[str, Any]:
        """Discover remote swarm peers from a bootstrap URL and admit reachable ones."""
        remote_peers = fetch_bootstrap_peers(bootstrap_url)
        admitted = 0
        rejected = 0
        for peer in remote_peers:
            try:
                self.add_peer(peer, verify_ping=verify_ping, persist=False)
                admitted += 1
            except ValueError:
                rejected += 1
        with self._state_lock:
            if admitted > 0:
                write_swarm_config(
                    self._swarm_path,
                    self._peers,
                    corpus_dir=self._dir,
                    num_shards=self.num_shards,
                    replicas=self.replication_factor,
                    mix_jitter_ms=self._mix_jitter_ms,
                )
            total_peers = len(self._peers)
        return {
            "bootstrap_url": bootstrap_url,
            "discovered": len(remote_peers),
            "admitted": admitted,
            "rejected": rejected,
            "total_peers": total_peers,
        }

    def get_mdl(self, doc_id: int) -> float:
        if self._mdl_u8 is not None and 0 <= doc_id < len(self._mdl_u8):
            return float(int(self._mdl_u8[doc_id])) / 255.0
        return 0.5

    def probe_peers(self, timeout_ms: int = 1200) -> dict[int, dict[str, Any]]:
        """Ping all configured swarm peers concurrently via encrypted MNET v1 ping."""

        def _ping_one(peer: SwarmPeer) -> tuple[int, dict[str, Any] | None]:
            return peer.peer_id, onion_ping_rpc(peer, timeout_ms=timeout_ms)

        results = list(self._pool.map(_ping_one, self._peers))
        now = time.monotonic()
        snapshot: dict[int, dict[str, Any]] = {}
        with self._state_lock:
            for pid, stats in results:
                if stats is not None:
                    self._peer_online[pid] = True
                    self._unhealthy_until.pop(pid, None)
                    self._peer_stats[pid] = stats
                    snapshot[pid] = dict(stats)
                else:
                    self._peer_online[pid] = False
                    self._unhealthy_until[pid] = now + _PEER_COOLDOWN_S
                    prev = {
                        "peer_id": pid,
                        "shards_loaded": len(self._peer_by_id[pid].assigned_shards),
                        "queries_served": self._peer_stats.get(pid, {}).get("queries_served", 0),
                        "frames_relayed": self._peer_stats.get(pid, {}).get("frames_relayed", 0),
                        "online": False,
                    }
                    self._peer_stats[pid] = prev
                    snapshot[pid] = dict(prev)
        return snapshot

    def status_metadata(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._state_lock:
            online_cnt = sum(
                1
                for p in self._peers
                if self._peer_online.get(p.peer_id, True)
                and self._unhealthy_until.get(p.peer_id, 0.0) <= now
            )
            return {
                "sharded": True,
                "swarm_mode": True,
                "num_shards": self.num_shards,
                "shards_loaded": self.num_shards,
                "shard_probe": self.default_shard_probe,
                "swarm_peers_total": len(self._peers),
                "swarm_peers_online": online_cnt,
                "swarm_replicas": self.replication_factor,
                "onion_hops": min(2, max(0, len(self._peers) - 1)),
                "queries_routed_via_onion": self.queries_routed_via_onion,
                "decoy_circuits_sent": self.decoy_circuits_sent,
                "failovers_recovered": self.failovers_recovered,
                "hot_deltas_ingested": self.hot_deltas_ingested,
                "swarm_last_query": dict(self.last_query_telemetry),
            }

    def _select_relays_unlocked(self, host_pid: int, seed: int) -> list[SwarmPeer]:
        now = time.monotonic()
        candidates = [
            p
            for p in self._peers
            if p.peer_id != host_pid
            and self._unhealthy_until.get(p.peer_id, 0.0) <= now
        ]
        if not candidates:
            return []
        if len(candidates) == 1:
            return [candidates[0]]

        online_indices = np.array(
            [self._peer_idx_by_id[p.peer_id] for p in candidates],
            dtype=np.int64,
        )
        all_subnets = np.array([p.subnet_prefix for p in self._peers], dtype=np.uint64)
        user_idx = np.array([self._peer_idx_by_id[host_pid]], dtype=np.int64)
        target_cells = np.array([0], dtype=np.int64)
        hop_peers = np.full(2, -1, dtype=np.int64)
        fetch_cells = np.zeros(1, dtype=np.int64)
        is_real = np.zeros(1, dtype=np.uint8)

        distinct_subs = len({p.subnet_prefix for p in candidates})
        rc = _LIB.meridian_net_plan_oblivious_routes_batch(
            online_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            len(candidates),
            all_subnets.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            len(self._peers),
            max(1, self.num_shards),
            user_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            target_cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            1,
            1,
            2,
            1 if distinct_subs >= 2 else 0,
            0,
            int(seed),
            hop_peers.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            fetch_cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            is_real.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc == 0:
            r0 = self._peers[int(hop_peers[0])]
            r1 = self._peers[int(hop_peers[1])]
            if r0.peer_id != r1.peer_id and host_pid not in (r0.peer_id, r1.peer_id):
                return [r0, r1]
        picks = self._rng.sample(candidates, 2)
        return picks

    def _mark_failed_circuit_peers(self, peers_used: Sequence[SwarmPeer]) -> list[int]:
        """Probe peers involved in a failed circuit to isolate strictly dead node(s)."""
        now = time.monotonic()
        dead_pids: list[int] = []
        for p in peers_used:
            st = onion_ping_rpc(p, timeout_ms=400)
            with self._state_lock:
                if st is None:
                    self._peer_online[p.peer_id] = False
                    self._unhealthy_until[p.peer_id] = now + _PEER_COOLDOWN_S
                    dead_pids.append(p.peer_id)
                else:
                    self._peer_online[p.peer_id] = True
                    self._unhealthy_until.pop(p.peer_id, None)
                    self._peer_stats[p.peer_id] = st
        if not dead_pids:
            # Transient error without failed ping: give entry/host short cooldown so next pick rotates.
            with self._state_lock:
                for p in peers_used:
                    self._unhealthy_until[p.peer_id] = now + 2.0
        return dead_pids

    def _query_one_shard(
        self,
        sid: int,
        is_decoy: bool,
        q_vec: np.ndarray,
        tok_list: list[str],
        per_shard_k: int,
    ) -> tuple[int, bool, list[int], int, int]:
        with self._state_lock:
            now = time.monotonic()
            replicas = list(self._shard_replicas.get(sid, []))
            healthy = [
                pid for pid in replicas if self._unhealthy_until.get(pid, 0.0) <= now
            ]
            stale = [pid for pid in replicas if pid not in healthy]
        ordered_hosts = healthy + stale
        if not ordered_hosts:
            return sid, is_decoy, [], 0, 0

        failovers = 0
        max_hops = 0
        for host_pid in ordered_hosts:
            host_peer = self._peer_by_id[host_pid]
            for _attempt in range(2):
                with self._state_lock:
                    self._circuit_seq += 1
                    cid = self._circuit_seq
                    seed = (self._rng.getrandbits(63)) ^ (cid * 0x9E3779B97F4A7C15)
                    relays = self._select_relays_unlocked(host_pid, seed)

                rc, doc_ids = onion_shard_search_rpc(
                    relays,
                    host_peer,
                    sid,
                    q_vec,
                    tok_list,
                    per_shard_k,
                    circuit_id=cid,
                    seed=seed,
                    timeout_ms=self._rpc_timeout_ms,
                )
                if rc == 0:
                    max_hops = max(max_hops, len(relays))
                    return sid, is_decoy, doc_ids, failovers, max_hops

                failovers += 1
                if rc == -2:
                    break  # Host does not have this shard; fail over to next replica directly.

                dead_pids = self._mark_failed_circuit_peers(list(relays) + [host_peer])
                if host_pid in dead_pids:
                    break  # Host is offline; fail over to next replica immediately.
                # Only a relay failed; retry this same healthy host once through fresh relays.

        return sid, is_decoy, [], failovers, max_hops

    def search(
        self,
        query_vec: np.ndarray,
        query_tokens: Sequence[str],
        top_k: int = 64,
        shard_n_probe: int | None = None,
    ) -> list[int]:
        """Route query across remote peer replicas over encrypted 2-hop MNET v1 circuits."""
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

        tasks: list[tuple[int, bool]] = [(sid, False) for sid in probed_ids]
        decoy_choices = [
            sid
            for sid in range(self.num_shards)
            if sid not in probed_ids and self._shard_replicas.get(sid)
        ]
        decoy_count = 0
        if decoy_choices:
            tasks.append((int(self._rng.choice(decoy_choices)), True))
            decoy_count = 1

        per_shard_k = min(_MAX_ONION_DOC_IDS, max(32, int(top_k)))
        tok_list = [str(t) for t in query_tokens]

        futs = [
            self._pool.submit(self._query_one_shard, sid, is_decoy, q, tok_list, per_shard_k)
            for sid, is_decoy in tasks
        ]
        outcomes = [fut.result() for fut in futs]

        fused_scores: dict[int, float] = {}
        total_failovers = 0
        max_hops = 0
        for sid, is_decoy, doc_ids, fovers, hops in outcomes:
            total_failovers += fovers
            max_hops = max(max_hops, hops)
            if is_decoy or not doc_ids:
                continue
            shard_aff = max(0.0, float(sims[sid]))
            for local_rank, did in enumerate(doc_ids):
                score = 0.35 * shard_aff + 0.65 / (1.0 + 0.12 * local_rank)
                prev = fused_scores.get(did)
                if prev is None or score > prev:
                    fused_scores[did] = score

        now = time.monotonic()
        with self._state_lock:
            self.queries_routed_via_onion += len(probed_ids)
            self.decoy_circuits_sent += decoy_count
            self.failovers_recovered += total_failovers
            online_cnt = sum(
                1
                for p in self._peers
                if self._peer_online.get(p.peer_id, True)
                and self._unhealthy_until.get(p.peer_id, 0.0) <= now
            )
            self.last_query_telemetry = {
                "enabled": True,
                "real_shards": len(probed_ids),
                "decoy_circuits": decoy_count,
                "circuits_total": len(tasks),
                "onion_hops": max_hops,
                "failovers": total_failovers,
                "online_peers": online_cnt,
                "total_peers": len(self._peers),
                "replicas": self.replication_factor,
            }

        ranked = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)
        return [int(did) for did, _ in ranked[: int(top_k)]]

    def ingest_hot_delta(
        self,
        *,
        shard_id: int,
        doc_id: int,
        published_ts: int,
        authority: float,
        mdl: float,
        embedding: np.ndarray,
        tokens: Sequence[str],
    ) -> int:
        """Replicate a fresh hot-delta page across all online replica hosts for `shard_id`."""
        with self._state_lock:
            now = time.monotonic()
            replicas = [
                pid
                for pid in self._shard_replicas.get(int(shard_id), [])
                if self._unhealthy_until.get(pid, 0.0) <= now
            ]
        if not replicas:
            return 0

        def _push_one(host_pid: int) -> bool:
            host_peer = self._peer_by_id[host_pid]
            with self._state_lock:
                self._circuit_seq += 1
                cid = self._circuit_seq
                seed = (self._rng.getrandbits(63)) ^ (cid * 0x9E3779B97F4A7C15)
                relays = self._select_relays_unlocked(host_pid, seed)
            rc, _cnt = onion_delta_ingest_rpc(
                relays,
                host_peer,
                shard_id,
                doc_id,
                published_ts,
                authority,
                mdl,
                embedding,
                tokens,
                circuit_id=cid,
                seed=seed,
                timeout_ms=self._rpc_timeout_ms,
            )
            if rc == 0:
                return True
            if rc != -2:
                self._mark_failed_circuit_peers(list(relays) + [host_peer])
                # Fallback direct host delivery if relay dropped
                if relays:
                    rc2, _ = onion_delta_ingest_rpc(
                        (),
                        host_peer,
                        shard_id,
                        doc_id,
                        published_ts,
                        authority,
                        mdl,
                        embedding,
                        tokens,
                        circuit_id=cid + 1,
                        seed=seed ^ 1,
                        timeout_ms=self._rpc_timeout_ms,
                    )
                    return rc2 == 0
            return False

        pushed = sum(1 for ok in self._pool.map(_push_one, replicas) if ok)
        if pushed > 0:
            with self._state_lock:
                self.hot_deltas_ingested += 1
        return pushed

    def sync_hot_deltas(self, records: Sequence[dict[str, Any]]) -> int:
        """Warm live peer ring buffers with persisted hot deltas from disk."""
        synced = 0
        for rec in records:
            if (
                self.ingest_hot_delta(
                    shard_id=int(rec["shard_id"]),
                    doc_id=int(rec["doc_id"]),
                    published_ts=int(rec["published_ts"]),
                    authority=float(rec["authority"]),
                    mdl=float(rec["mdl"]),
                    embedding=rec["embedding"],
                    tokens=rec["tokens"],
                )
                > 0
            ):
                synced += 1
        return synced

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self._mdl_u8 = None
