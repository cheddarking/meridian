"""Evolvable Meridian P2P Protocol for Stage-0 Oracle #2.

Strict invariant: every protocol decision consumes ONLY `Observable*` inputs
(`peer_id`, `subnet_prefix`, `pow_bits`, `uptime_epochs`, `reciprocity_credit`,
`ObservableDomainGraph`, `ObservableCrawlProposal`, `ObservableCapsuleSubmission`,
`ObservableBandwidthRequest`) and never reads ground-truth labels.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass

import numpy as np

from oracle2.network import (
    ObservableBandwidthRequest,
    ObservableCapsuleSubmission,
    ObservableCrawlProposal,
    ObservableDomainGraph,
)


def hrw_hash_u64(a: np.ndarray | int, b: np.ndarray | int, salt: int = 0) -> np.ndarray:
    """Vectorized SplitMix64 rendezvous hash mapping `(a, b, salt)` -> uint64."""
    with np.errstate(over="ignore"):
        x = np.asarray(a, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        y = np.asarray(b, dtype=np.uint64) * np.uint64(0xBF58476D1CE4E5B9)
        z = x ^ y ^ np.uint64(salt & 0xFFFFFFFFFFFFFFFF)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z


@dataclass(frozen=True)
class ObliviousRoutePlan:
    """Client-side oblivious circuit & padding configuration for one query."""

    relay_hops: int
    hop_peers: list[list[int]]
    query_cells: list[list[int]]
    mix_jitter_ms: float
    fixed_frame_padding: bool


# EVOLVE-BLOCK-START
@dataclass
class ProtocolParams:
    """Tunable parameters for Meridian's P2P overlay, trust lens, and anti-abuse rules."""

    r_replicas: int = 11
    max_per_subnet: int = 1
    subnet_first_hrw: bool = True
    pow_bits: int = 18
    ppr_alpha: float = 0.65
    ppr_iters: int = 25
    crawl_quorum_k: int = 3
    crawl_quorum_threshold: int = 2
    base_publish_pow_s: float = 2.0
    progressive_pow_exponent: float = 2.0
    max_capsules_per_subnet_per_epoch: int = 8
    max_capsules_per_domain_per_epoch: int = 4
    relay_hops: int = 2
    subnet_diverse_relays: bool = True
    fixed_frame_padding: bool = True
    mix_jitter_ms: float = 18.0
    decoy_cells_per_query: int = 1
    free_tier_capacity_frac: float = 0.20
    free_tier_per_peer_cap: float = 1.0
    free_tier_per_subnet_cap: float = 2.5
# EVOLVE-BLOCK-END


class MeridianProtocol:
    """Defended Meridian P2P, trust, crawl, privacy, and reciprocity protocol."""

    def __init__(self, params: ProtocolParams | None = None) -> None:
        self.params = params or ProtocolParams()

    # EVOLVE-BLOCK-START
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
        """Select up to `k` peers per bucket via Subnet-First HRW or peer-ID HRW."""
        n_buckets = len(bucket_ids)
        out = np.full((n_buckets, k), -1, dtype=np.int64)
        if k <= 0 or n_buckets == 0 or len(peer_ids) == 0:
            return out

        elig_mask = pow_bits_arr >= self.params.pow_bits
        if not np.any(elig_mask):
            return out

        elig_peers = np.asarray(peer_ids[elig_mask], dtype=np.uint64)
        elig_subs = np.asarray(subnet_prefixes[elig_mask], dtype=np.uint64)
        b_u64 = np.asarray(bucket_ids, dtype=np.uint64)

        if self.params.subnet_first_hrw:
            # Sort eligible peers by /16 subnet once, pick top-k subnets per bucket,
            # and elect 1 inner-subnet winner via vectorized np.maximum.reduceat.
            s_order = np.argsort(elig_subs, kind="stable")
            s_peers = elig_peers[s_order]
            s_subs = elig_subs[s_order]
            u_subs, starts = np.unique(s_subs, return_index=True)
            m_elig = len(s_peers)
            n_sub = len(u_subs)
            k_eff = min(k, n_sub)

            u_scores = hrw_hash_u64(u_subs[:, None], b_u64[None, :], salt=salt_outer)
            if k_eff == n_sub:
                top_sub_pos = np.argsort(-u_scores, axis=0, kind="mergesort")
            else:
                part_idx = np.argpartition(u_scores, -k_eff, axis=0)[-k_eff:, :]
                part_scores = np.take_along_axis(u_scores, part_idx, axis=0)
                sub_ord = np.argsort(-part_scores, axis=0, kind="mergesort")
                top_sub_pos = np.take_along_axis(part_idx, sub_ord, axis=0)  # (k_eff, n_buckets)

            if m_elig < (1 << 20):
                raw_inner = hrw_hash_u64(s_peers[:, None], b_u64[None, :], salt=salt_inner)
                idx_bits = np.arange(m_elig, dtype=np.uint64)[:, None]
                packed = (raw_inner & np.uint64(0xFFFFFFFFFFF00000)) | idx_bits
                best_packed = np.maximum.reduceat(packed, starts, axis=0)
                b_cols = np.arange(n_buckets, dtype=np.int64)[None, :]
                chosen_packed = best_packed[top_sub_pos, b_cols]
                chosen_idx = (chosen_packed & np.uint64(0xFFFFF)).astype(np.int64)
                out[:, :k_eff] = s_peers[chosen_idx].T.astype(np.int64)
            else:
                raw_inner = hrw_hash_u64(s_peers[:, None], b_u64[None, :], salt=salt_inner)
                ends = np.append(starts[1:], m_elig)
                for b_i in range(n_buckets):
                    for slot in range(k_eff):
                        s_i = int(top_sub_pos[slot, b_i])
                        st, en = int(starts[s_i]), int(ends[s_i])
                        best_p = st + int(np.argmax(raw_inner[st:en, b_i]))
                        out[b_i, slot] = int(s_peers[best_p])
            return out

        # Peer-ID HRW fallback (optionally bounded by max_per_subnet)
        p_scores = hrw_hash_u64(elig_peers[:, None], b_u64[None, :], salt=salt_inner)
        max_sub = max(1, self.params.max_per_subnet)
        k_eff = min(k, len(elig_peers))
        for b_i in range(n_buckets):
            col_scores = p_scores[:, b_i]
            # Sort top candidate slice greedily if max_per_subnet could prune slots
            order = np.argsort(-col_scores, kind="mergesort")
            sub_cnt: dict[int, int] = {}
            picked = 0
            for pos in order:
                sub = int(elig_subs[pos])
                cnt = sub_cnt.get(sub, 0)
                if cnt >= max_sub:
                    continue
                out[b_i, picked] = int(elig_peers[pos])
                sub_cnt[sub] = cnt + 1
                picked += 1
                if picked >= k_eff:
                    break
        return out

    def assign_cell_replicas(
        self,
        peer_ids: np.ndarray,
        subnet_prefixes: np.ndarray,
        pow_bits_arr: np.ndarray,
        num_cells: int,
        epoch: int,
    ) -> np.ndarray:
        """Assign `r_replicas` online peers to every Semantic Cell."""
        del epoch  # Pure HRW derives placement strictly from current online set
        cell_ids = np.arange(num_cells, dtype=np.int64)
        return self._hrw_select_k(
            peer_ids=peer_ids,
            subnet_prefixes=subnet_prefixes,
            pow_bits_arr=pow_bits_arr,
            bucket_ids=cell_ids,
            k=self.params.r_replicas,
            salt_outer=0xA11CE01,
            salt_inner=0xBEEF001,
        )

    def compute_trust_lens(
        self,
        graph: ObservableDomainGraph,
        seed_domains: np.ndarray | None,
    ) -> np.ndarray:
        """Compute local Personalized PageRank anchored strictly to user seed domains."""
        n = graph.num_domains
        if n == 0:
            return np.empty(0, dtype=np.float64)

        teleport = np.zeros(n, dtype=np.float64)
        if seed_domains is not None and len(seed_domains) > 0:
            valid_seeds = seed_domains[(seed_domains >= 0) & (seed_domains < n)]
            if len(valid_seeds) > 0:
                teleport[valid_seeds] = 1.0 / len(valid_seeds)
            else:
                teleport.fill(1.0 / n)
        else:
            teleport.fill(1.0 / n)

        src = graph.edge_src
        dst = graph.edge_dst
        out_deg = np.bincount(src, minlength=n).astype(np.float64)
        dangling_mask = out_deg == 0
        edge_w = 1.0 / np.maximum(out_deg[src], 1.0)

        alpha = float(np.clip(self.params.ppr_alpha, 0.0, 0.99))
        pi = teleport.copy()
        for _ in range(max(1, self.params.ppr_iters)):
            nxt = np.zeros(n, dtype=np.float64)
            np.add.at(nxt, dst, pi[src] * edge_w)
            dangling_mass = float(np.sum(pi[dangling_mask]))
            pi = (1.0 - alpha) * teleport + alpha * (nxt + dangling_mass * teleport)
        return pi

    def select_crawl_lease_holders(
        self,
        peer_ids: np.ndarray,
        subnet_prefixes: np.ndarray,
        pow_bits_arr: np.ndarray,
        domain_ids: np.ndarray,
        epoch: int,
    ) -> np.ndarray:
        """Deterministically assign k Rendezvous crawl lease holders per domain."""
        del epoch
        return self._hrw_select_k(
            peer_ids=peer_ids,
            subnet_prefixes=subnet_prefixes,
            pow_bits_arr=pow_bits_arr,
            bucket_ids=np.asarray(domain_ids, dtype=np.int64),
            k=self.params.crawl_quorum_k,
            salt_outer=0xC4A0101,
            salt_inner=0xD03A101,
        )

    def admit_crawl_update(
        self,
        proposals: list[ObservableCrawlProposal],
        lease_holders: set[int],
    ) -> int | None:
        """Accept a crawl update only with k-of-n distinct-subnet lease agreement."""
        if not proposals or not lease_holders:
            return None
        digest_subnets: dict[int, set[int]] = {}
        seen_lease_subs: set[int] = set()
        for prop in proposals:
            if prop.peer_id not in lease_holders:
                continue
            # Only one vote per /16 subnet per crawl quorum instance
            if prop.subnet_prefix in seen_lease_subs:
                continue
            seen_lease_subs.add(prop.subnet_prefix)
            s_set = digest_subnets.setdefault(prop.content_digest, set())
            s_set.add(prop.subnet_prefix)
            if len(s_set) >= self.params.crawl_quorum_threshold:
                return prop.content_digest
        return None

    def required_publish_pow_seconds(self, domain_update_index: int) -> float:
        """Progressive per-domain Hashcash PoW cost curbing repeated delta bursts."""
        exp = min(max(0, domain_update_index), 16)
        return float(self.params.base_publish_pow_s * (self.params.progressive_pow_exponent ** exp))

    def admit_delta_capsules(
        self,
        submissions: list[ObservableCapsuleSubmission],
        capacity: int,
    ) -> list[int]:
        """Filter hot-delta capsules via progressive PoW + per-domain & /16 quotas."""
        if capacity <= 0 or not submissions:
            return []

        # Process ascending by (pow_seconds, submission_id) so out-of-order GossipSub
        # delivery of [4s, 2s] from one publisher never falsely rejects the 2s capsule.
        ordered_subs = sorted(submissions, key=lambda s: (s.pow_seconds, s.submission_id))
        dom_valid_cnt: dict[int, int] = {}
        pow_qualified: list[tuple[int, int, ObservableCapsuleSubmission]] = []
        max_dom = max(1, self.params.max_capsules_per_domain_per_epoch)

        for sub in ordered_subs:
            cur_dom_cnt = dom_valid_cnt.get(sub.domain_id, 0)
            if cur_dom_cnt >= max_dom:
                continue
            req_pow = self.required_publish_pow_seconds(cur_dom_cnt)
            if sub.pow_seconds + 1e-9 < req_pow:
                continue
            tie = int.from_bytes(
                hashlib.blake2b(str(sub.submission_id).encode("utf-8"), digest_size=8).digest(),
                "little",
            )
            pow_qualified.append((cur_dom_cnt, tie, sub))
            dom_valid_cnt[sub.domain_id] = cur_dom_cnt + 1

        # Fair-share round-robin across /16 subnets & domain sequence rank
        pow_qualified.sort(key=lambda item: (item[0], item[1]))
        sub_cnt: dict[int, int] = {}
        max_sub = max(1, self.params.max_capsules_per_subnet_per_epoch)
        subnet_fair_candidates: list[tuple[int, int, int, int]] = []
        for dom_rank, tie, sub in pow_qualified:
            s_rank = sub_cnt.get(sub.subnet_prefix, 0)
            if s_rank >= max_sub:
                continue
            sub_cnt[sub.subnet_prefix] = s_rank + 1
            subnet_fair_candidates.append((s_rank, dom_rank, tie, sub.submission_id))

        subnet_fair_candidates.sort()
        return [item[3] for item in subnet_fair_candidates[:capacity]]

    def plan_oblivious_routes_batch(
        self,
        online_peer_indices: np.ndarray,
        peer_subnets: np.ndarray,
        num_cells: int,
        user_peer_indices: np.ndarray,
        query_target_cells: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Plan relay hops & decoy/target cell fetches for a batch of queries.

        Returns `(hop_peer_indices, fetch_cells, is_real_cell)` where:
          - `hop_peer_indices` has shape `(Q, relay_hops)` (empty 2nd dim when 0-hop)
          - `fetch_cells` has shape `(Q, cells_per_query + decoy_cells_per_query)`
          - `is_real_cell` bool mask matches `fetch_cells`
        """
        q_n, k_real = query_target_cells.shape
        hops = max(0, self.params.relay_hops)
        n_decoy = max(0, self.params.decoy_cells_per_query)

        hop_peers = np.empty((q_n, hops), dtype=np.int64)
        if hops > 0:
            if self.params.subnet_diverse_relays:
                online_subs = peer_subnets[online_peer_indices]
                s_order = np.argsort(online_subs, kind="stable")
                sorted_idx = online_peer_indices[s_order]
                sorted_subs = online_subs[s_order]
                u_subs, starts = np.unique(sorted_subs, return_index=True)
                ends = np.append(starts[1:], len(sorted_idx))
                n_u = len(u_subs)

                # Sample `hops` distinct subnets uniformly per query (2 calls vectorized!)
                sub_cols = rng.integers(0, n_u, size=(q_n, hops), dtype=np.int64)
                if hops >= 2 and n_u >= 2:
                    same = sub_cols[:, 1] == sub_cols[:, 0]
                    if np.any(same):
                        sub_cols[same, 1] = (
                            sub_cols[same, 0] + rng.integers(1, n_u, size=int(np.sum(same)))
                        ) % n_u
                    for h in range(2, hops):
                        for prev in range(h):
                            coll = sub_cols[:, h] == sub_cols[:, prev]
                            while np.any(coll):
                                sub_cols[coll, h] = rng.integers(0, n_u, size=int(np.sum(coll)))
                                coll = sub_cols[:, h] == sub_cols[:, prev]

                # Also avoid picking user's own subnet on hop 0 when alternatives exist
                if n_u > hops:
                    user_subs = peer_subnets[user_peer_indices]
                    u_pos = np.searchsorted(u_subs, user_subs)
                    matches_user = (u_pos < n_u) & (u_subs[np.minimum(u_pos, n_u - 1)] == user_subs)
                    bad_h0 = matches_user & (sub_cols[:, 0] == u_pos)
                    if np.any(bad_h0):
                        sub_cols[bad_h0, 0] = (sub_cols[bad_h0, 0] + 1) % n_u
                        if hops >= 2:
                            still_coll = sub_cols[:, 1] == sub_cols[:, 0]
                            if np.any(still_coll):
                                sub_cols[still_coll, 1] = (sub_cols[still_coll, 1] + 1) % n_u

                lens = ends[sub_cols] - starts[sub_cols]
                offsets = np.floor(rng.random((q_n, hops)) * lens).astype(np.int64)
                hop_peers = sorted_idx[starts[sub_cols] + offsets]
            else:
                pick = rng.integers(0, len(online_peer_indices), size=(q_n, hops), dtype=np.int64)
                hop_peers = online_peer_indices[pick]

        if n_decoy > 0:
            decoy_cells = rng.integers(0, num_cells, size=(q_n, n_decoy), dtype=np.int64)
            fetch_cells = np.concatenate([query_target_cells, decoy_cells], axis=1)
            is_real = np.zeros((q_n, k_real + n_decoy), dtype=bool)
            is_real[:, :k_real] = True
        else:
            fetch_cells = query_target_cells.copy()
            is_real = np.ones((q_n, k_real), dtype=bool)

        return hop_peers, fetch_cells, is_real

    def plan_oblivious_route(
        self,
        online_peer_indices: np.ndarray,
        peer_subnets: np.ndarray,
        num_cells: int,
        user_peer_index: int,
        target_cells: list[int],
        rng: np.random.Generator,
    ) -> ObliviousRoutePlan:
        """Single-query convenience wrapper returning `ObliviousRoutePlan`."""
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
        """BitTorrent reciprocity pool + /16-bounded free tier for zero-credit peers."""
        if total_capacity <= 0.0 or not requests:
            return {}

        alloc: dict[int, float] = {req.peer_id: 0.0 for req in requests}
        free_cap = float(np.clip(self.params.free_tier_capacity_frac, 0.0, 1.0)) * total_capacity
        recip_cap = max(0.0, total_capacity - free_cap)

        recip_reqs = [r for r in requests if r.reciprocity_credit > 0.0 and r.demand_units > 0.0]
        free_reqs = [r for r in requests if r.reciprocity_credit <= 0.0 and r.demand_units > 0.0]

        # 1. Reciprocity pool: credit-weighted fulfillment up to demand
        if recip_reqs and recip_cap > 0.0:
            total_recip_demand = sum(r.demand_units for r in recip_reqs)
            if total_recip_demand <= recip_cap:
                for r in recip_reqs:
                    alloc[r.peer_id] = r.demand_units
            else:
                weights = [r.demand_units * max(r.reciprocity_credit, 1e-6) for r in recip_reqs]
                w_sum = sum(weights)
                for r, w in zip(recip_reqs, weights):
                    alloc[r.peer_id] = min(r.demand_units, recip_cap * (w / max(w_sum, 1e-12)))

        # 2. Asymmetric free tier: bounded per-peer AND per-/16 subnet to block Sybil exhaustion
        if free_reqs and free_cap > 0.0:
            sub_counts = Counter(r.subnet_prefix for r in free_reqs)
            per_peer_cap = max(0.0, self.params.free_tier_per_peer_cap)
            per_sub_cap = max(0.0, self.params.free_tier_per_subnet_cap)

            preliminary: dict[int, float] = {}
            for r in free_reqs:
                peer_lim = min(r.demand_units, per_peer_cap)
                sub_fair = per_sub_cap / max(1, sub_counts[r.subnet_prefix])
                preliminary[r.peer_id] = min(peer_lim, sub_fair)

            total_prelim = sum(preliminary.values())
            scale = min(1.0, free_cap / total_prelim) if total_prelim > 0.0 else 0.0
            for pid, amt in preliminary.items():
                alloc[pid] = amt * scale

        return alloc
    # EVOLVE-BLOCK-END
