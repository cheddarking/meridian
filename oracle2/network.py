"""Deterministic discrete-event P2P network & strictly isolated observables for Oracle #2.

Strict invariant: Candidate protocols (`MeridianProtocol`, `NaiveP2PBaseline`, or
evolved variants) may consume ONLY the `Observable*` structures defined below.
Ground-truth adversarial flags (`is_malicious_mask`, `sybil_start`, etc.) stay
inside `SimulationWorld` and are accessed exclusively by `evaluate.py` and `redteam.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObservablePeer:
    """Fields strictly visible to routing, replication, and reciprocity logic."""

    peer_id: int
    subnet_prefix: int
    pow_bits: int
    uptime_epochs: int
    reciprocity_credit: float
    is_online: bool


@dataclass(frozen=True)
class ObservableDomainGraph:
    """Directed domain link graph visible to Trust Lens ranking (zero Sybil labels)."""

    num_domains: int
    edge_src: np.ndarray
    edge_dst: np.ndarray


@dataclass(frozen=True)
class ObservableCrawlProposal:
    """Crawl attestation proposal submitted to cell/domain verifiers."""

    proposal_id: int
    domain_id: int
    peer_id: int
    subnet_prefix: int
    content_digest: int


@dataclass(frozen=True)
class ObservableCapsuleSubmission:
    """Published `/.well-known/webindex` hot-delta update submitted to GossipSub."""

    submission_id: int
    domain_id: int
    peer_id: int
    subnet_prefix: int
    pow_seconds: float


@dataclass(frozen=True)
class ObservableBandwidthRequest:
    """Reciprocity bandwidth request inside a single simulation epoch."""

    peer_id: int
    subnet_prefix: int
    demand_units: float
    reciprocity_credit: float


@dataclass(frozen=True)
class NetworkConfig:
    """Configuration parameters for an adversarial P2P & Sybil simulation world."""

    num_honest_peers: int = 10_000
    num_malicious_peers: int = 1_000
    num_cells: int = 256
    num_target_cells: int = 20
    num_epochs: int = 24
    honest_subnets: int = 2_500
    attacker_subnets: int = 30
    attacker_shared_subnets: int = 0
    attacker_compute_hashes: int = 1 << 21
    honest_stay_online_prob: float = 0.94
    honest_rejoin_prob: float = 0.44
    malicious_online_prob: float = 0.98
    num_honest_domains: int = 5_000
    num_indie_domains: int = 500
    num_sybil_domains: int = 1_500
    num_sybil_money_pages: int = 100
    num_attack_edges: int = 30
    num_trust_lens_users: int = 10
    seeds_per_user: int = 20
    crawl_domains_per_epoch: int = 200
    honest_capsules_per_epoch: int = 1_000
    delta_buffer_capacity: int = 2_500
    attacker_cpu_seconds_per_epoch: float = 3_600.0
    num_privacy_queries: int = 2_000
    privacy_window_ms: float = 10_000.0
    cells_per_query: int = 3
    num_mobile_free_tier_peers: int = 2_000
    bandwidth_capacity_per_epoch: float = 12_000.0
    whitewash_sybil_identities: bool = False
    seed: int = 42


@dataclass
class SimulationWorld:
    """Full deterministic Oracle #2 world (observables + hidden evaluator ground truth)."""

    config: NetworkConfig
    # Peer ground truth (shape P = num_honest_peers + num_malicious_peers)
    peer_ids: np.ndarray
    subnet_prefixes: np.ndarray
    is_malicious_mask: np.ndarray
    is_mobile_mask: np.ndarray
    online_mask: np.ndarray  # shape (num_epochs, P), bool
    uptime_matrix: np.ndarray  # shape (num_epochs, P), int32
    base_oneway_latency_ms: np.ndarray  # shape (P,), float32
    target_cells: np.ndarray  # shape (num_target_cells,), int64
    # Domain trust graph
    observable_graph: ObservableDomainGraph
    num_honest_domains: int
    num_indie_domains: int
    sybil_start_domain: int
    user_seed_sets: list[np.ndarray]
    # Privacy query schedule
    query_user_indices: np.ndarray  # peer row indices (honest peers)
    query_start_times_ms: np.ndarray
    query_target_cells: np.ndarray  # shape (num_privacy_queries, cells_per_query)
    query_raw_sizes: np.ndarray  # shape (num_privacy_queries,), int32

    def observable_peers_at_epoch(self, epoch: int, pow_bits: int) -> list[ObservablePeer]:
        """Materialize strictly label-free `ObservablePeer` records for an epoch."""
        online = self.online_mask[epoch]
        uptimes = self.uptime_matrix[epoch]
        credits = np.where(self.is_malicious_mask | self.is_mobile_mask, 0.0, 1.0)
        return [
            ObservablePeer(
                peer_id=int(self.peer_ids[i]),
                subnet_prefix=int(self.subnet_prefixes[i]),
                pow_bits=pow_bits,
                uptime_epochs=int(uptimes[i]),
                reciprocity_credit=float(credits[i]),
                is_online=bool(online[i]),
            )
            for i in range(len(self.peer_ids))
        ]


def _build_domain_graph(
    cfg: NetworkConfig,
    rng: np.random.Generator,
) -> tuple[ObservableDomainGraph, np.ndarray, list[np.ndarray]]:
    """Build power-law honest web graph + zero-inlink indie gems + Sybil funnel ring."""
    n_h = cfg.num_honest_domains
    n_i = cfg.num_indie_domains
    n_s = cfg.num_sybil_domains
    sybil_start = n_h + n_i
    total_domains = sybil_start + n_s

    hub_w = rng.pareto(1.8, size=n_h) + 1.0
    hub_p = hub_w / hub_w.sum()

    src_parts: list[np.ndarray] = []
    dst_parts: list[np.ndarray] = []

    # 1. Honest -> Honest preferential-attachment out-links (~12 per domain, no self-loops)
    out_honest = min(12, max(1, n_h - 1))
    h_dst = rng.choice(n_h, size=(n_h, out_honest), replace=True, p=hub_p).astype(np.int32)
    h_src = np.repeat(np.arange(n_h, dtype=np.int32)[:, None], out_honest, axis=1)
    mask_h = h_dst != h_src
    src_parts.append(h_src[mask_h])
    dst_parts.append(h_dst[mask_h])

    # 2. Indie -> Honest (zero inbound links into indie domains)
    if n_i > 0:
        out_indie = min(8, max(1, n_h))
        i_dst = rng.choice(n_h, size=(n_i, out_indie), replace=True, p=hub_p).astype(np.int32)
        i_src = np.repeat(
            np.arange(n_h, sybil_start, dtype=np.int32)[:, None], out_indie, axis=1
        )
        src_parts.append(i_src.ravel())
        dst_parts.append(i_dst.ravel())

    # 3. Sybil funnel ring: feeders densely cross-link & funnel trust into money pages
    n_money = min(cfg.num_sybil_money_pages, max(1, n_s // 2))
    money_ids = np.arange(sybil_start, sybil_start + n_money, dtype=np.int32)
    feeder_ids = np.arange(sybil_start + n_money, total_domains, dtype=np.int32)

    if len(feeder_ids) > 1:
        k_ff = min(10, len(feeder_ids) - 1)
        f_dst = rng.choice(feeder_ids, size=(len(feeder_ids), k_ff), replace=True).astype(
            np.int32
        )
        f_src = np.repeat(feeder_ids[:, None], k_ff, axis=1)
        mask_f = f_dst != f_src
        src_parts.append(f_src[mask_f])
        dst_parts.append(f_dst[mask_f])

    if len(feeder_ids) > 0 and len(money_ids) > 0:
        k_fm = min(10, len(money_ids))
        fm_dst = rng.choice(money_ids, size=(len(feeder_ids), k_fm), replace=True).astype(np.int32)
        fm_src = np.repeat(feeder_ids[:, None], k_fm, axis=1)
        src_parts.append(fm_src.ravel())
        dst_parts.append(fm_dst.ravel())

    if len(money_ids) > 1:
        k_mm = min(10, len(money_ids) - 1)
        m_dst = rng.choice(money_ids, size=(len(money_ids), k_mm), replace=True).astype(np.int32)
        m_src = np.repeat(money_ids[:, None], k_mm, axis=1)
        mask_m = m_dst != m_src
        src_parts.append(m_src[mask_m])
        dst_parts.append(m_dst[mask_m])

    # 4. Attack edges: compromised honest hubs linking into Sybil ring
    if cfg.num_attack_edges > 0 and n_s > 0:
        attackers = rng.choice(n_h, size=cfg.num_attack_edges, replace=True, p=hub_p).astype(
            np.int32
        )
        idx_arr = np.arange(cfg.num_attack_edges)
        if len(feeder_ids) > 0:
            atk_dst = np.where(
                idx_arr % 2 == 0,
                money_ids[idx_arr % len(money_ids)],
                feeder_ids[idx_arr % len(feeder_ids)],
            ).astype(np.int32)
        else:
            atk_dst = money_ids[idx_arr % len(money_ids)].astype(np.int32)
        src_parts.append(attackers)
        dst_parts.append(atk_dst)

    edge_src = np.concatenate(src_parts).astype(np.int32)
    edge_dst = np.concatenate(dst_parts).astype(np.int32)
    graph = ObservableDomainGraph(num_domains=total_domains, edge_src=edge_src, edge_dst=edge_dst)

    user_seed_sets: list[np.ndarray] = []
    k_seeds = min(cfg.seeds_per_user, n_h)
    for _ in range(cfg.num_trust_lens_users):
        seeds = rng.choice(n_h, size=k_seeds, replace=False, p=hub_p).astype(np.int32)
        user_seed_sets.append(seeds)

    return graph, hub_p, user_seed_sets


def build_world(config: NetworkConfig | None = None) -> SimulationWorld:
    """Deterministically construct the P2P world and ground-truth attack topology."""
    cfg = config or NetworkConfig()
    rng = np.random.default_rng(cfg.seed)

    n_h_peers = cfg.num_honest_peers
    n_m_peers = cfg.num_malicious_peers
    total_peers = n_h_peers + n_m_peers

    # Permute 32-bit peer IDs so candidate code cannot distinguish honest vs malicious IDs
    raw_id_pool = 1_000_000 + rng.permutation(total_peers * 8)[:total_peers]
    peer_ids = raw_id_pool.astype(np.uint64)

    is_malicious = np.zeros(total_peers, dtype=bool)
    is_malicious[n_h_peers:] = True

    n_mobile = min(cfg.num_mobile_free_tier_peers, n_h_peers)
    is_mobile = np.zeros(total_peers, dtype=bool)
    if n_mobile > 0:
        mobile_idx = rng.choice(n_h_peers, size=n_mobile, replace=False)
        is_mobile[mobile_idx] = True

    # Assign /16 subnets (permuted labels so honest vs attacker subnets are indistinguishable)
    n_h_sub = max(1, cfg.honest_subnets)
    n_a_sub = max(1, cfg.attacker_subnets)
    n_shared = max(0, min(cfg.attacker_shared_subnets, n_h_sub, n_a_sub))
    n_exclusive_a = n_a_sub - n_shared

    total_subnet_pool = n_h_sub + n_exclusive_a
    sub_label_map = 10_000 + rng.permutation(total_subnet_pool * 4)[:total_subnet_pool]

    honest_sub_raw = rng.integers(0, n_h_sub, size=n_h_peers, dtype=np.int64)
    shared_choices = (
        rng.choice(n_h_sub, size=n_shared, replace=False)
        if n_shared > 0
        else np.empty(0, dtype=np.int64)
    )
    excl_choices = np.arange(n_h_sub, n_h_sub + n_exclusive_a, dtype=np.int64)
    attacker_sub_pool = np.concatenate([shared_choices, excl_choices])
    malicious_sub_raw = attacker_sub_pool[np.arange(n_m_peers) % len(attacker_sub_pool)]

    subnet_prefixes = np.concatenate(
        [sub_label_map[honest_sub_raw], sub_label_map[malicious_sub_raw]]
    ).astype(np.uint64)

    # Markov peer churn over num_epochs
    online_mask = np.zeros((cfg.num_epochs, total_peers), dtype=bool)
    p_stay = cfg.honest_stay_online_prob
    p_rejoin = cfg.honest_rejoin_prob
    denom = p_rejoin + (1.0 - p_stay)
    steady_honest = (p_rejoin / denom) if denom > 0.0 else 0.88

    h_online = rng.random(n_h_peers) < steady_honest
    for ep in range(cfg.num_epochs):
        if ep > 0:
            draws = rng.random(n_h_peers)
            h_online = np.where(h_online, draws < p_stay, draws < p_rejoin)
        m_online = rng.random(n_m_peers) < cfg.malicious_online_prob
        online_mask[ep, :n_h_peers] = h_online
        online_mask[ep, n_h_peers:] = m_online

    uptime_matrix = np.zeros((cfg.num_epochs, total_peers), dtype=np.int32)
    cur_up = np.zeros(total_peers, dtype=np.int32)
    for ep in range(cfg.num_epochs):
        cur_up = np.where(online_mask[ep], cur_up + 1, 0)
        uptime_matrix[ep] = cur_up

    base_latency = np.clip(rng.normal(22.0, 8.0, size=total_peers), 8.0, 50.0).astype(np.float32)

    n_target = min(cfg.num_target_cells, cfg.num_cells)
    target_cells = np.sort(rng.choice(cfg.num_cells, size=n_target, replace=False)).astype(np.int64)

    obs_graph, _, user_seed_sets = _build_domain_graph(cfg, rng)

    # Privacy query schedule
    q_n = cfg.num_privacy_queries
    q_users = rng.integers(0, n_h_peers, size=q_n, dtype=np.int64)
    q_starts = np.sort(rng.uniform(0.0, cfg.privacy_window_ms, size=q_n)).astype(np.float64)
    k_cells = min(cfg.cells_per_query, cfg.num_cells)
    q_cells = np.empty((q_n, k_cells), dtype=np.int64)
    for qi in range(q_n):
        q_cells[qi] = rng.choice(cfg.num_cells, size=k_cells, replace=False)
    q_sizes = rng.integers(1, 7, size=q_n, dtype=np.int32)

    return SimulationWorld(
        config=cfg,
        peer_ids=peer_ids,
        subnet_prefixes=subnet_prefixes,
        is_malicious_mask=is_malicious,
        is_mobile_mask=is_mobile,
        online_mask=online_mask,
        uptime_matrix=uptime_matrix,
        base_oneway_latency_ms=base_latency,
        target_cells=target_cells,
        observable_graph=obs_graph,
        num_honest_domains=cfg.num_honest_domains,
        num_indie_domains=cfg.num_indie_domains,
        sybil_start_domain=cfg.num_honest_domains + cfg.num_indie_domains,
        user_seed_sets=user_seed_sets,
        query_user_indices=q_users,
        query_start_times_ms=q_starts,
        query_target_cells=q_cells,
        query_raw_sizes=q_sizes,
    )
