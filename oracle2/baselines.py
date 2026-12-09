"""Naive P2P baseline intentionally falsified by Oracle #2.

Models the textbook unhardened decentralized design:
  - Free-NodeID Kademlia/DHT without PoW or /16 subnet limits
  - Global PageRank (uniform teleportation) vulnerable to Sybil link farms
  - 1-of-1 unattested crawl acceptance & unthrottled FIFO GossipSub delta buffer
  - Direct 0-hop unpadded unjittered query lookups
  - Naive FIFO bandwidth sharing vulnerable to zero-credit Sybil exhaustion
"""

from __future__ import annotations

import numpy as np

from oracle2.network import (
    ObservableBandwidthRequest,
    ObservableCapsuleSubmission,
    ObservableCrawlProposal,
    ObservableDomainGraph,
)
from oracle2.protocol import MeridianProtocol, ProtocolParams


class NaiveP2PBaseline(MeridianProtocol):
    """Unhardened naive P2P baseline used to prove Oracle #2 attacks are non-trivial."""

    def __init__(self) -> None:
        super().__init__(
            ProtocolParams(
                r_replicas=7,
                max_per_subnet=100,
                subnet_first_hrw=False,
                pow_bits=0,
                ppr_alpha=0.85,
                ppr_iters=30,
                crawl_quorum_k=1,
                crawl_quorum_threshold=1,
                base_publish_pow_s=0.0,
                progressive_pow_exponent=1.0,
                max_capsules_per_subnet_per_epoch=100_000,
                max_capsules_per_domain_per_epoch=100_000,
                relay_hops=0,
                subnet_diverse_relays=False,
                fixed_frame_padding=False,
                mix_jitter_ms=0.0,
                decoy_cells_per_query=0,
                free_tier_capacity_frac=0.0,
                free_tier_per_peer_cap=100_000.0,
                free_tier_per_subnet_cap=100_000.0,
            )
        )

    def compute_trust_lens(
        self,
        graph: ObservableDomainGraph,
        seed_domains: np.ndarray | None,
    ) -> np.ndarray:
        """Naive Global PageRank ignoring personal seed roots."""
        del seed_domains
        return super().compute_trust_lens(graph, seed_domains=None)

    def admit_crawl_update(
        self,
        proposals: list[ObservableCrawlProposal],
        lease_holders: set[int],
    ) -> int | None:
        """Accept first arriving proposal without quorum attestation or lease verification."""
        del lease_holders
        if not proposals:
            return None
        return proposals[0].content_digest

    def required_publish_pow_seconds(self, domain_update_index: int) -> float:
        del domain_update_index
        return 0.0

    def admit_delta_capsules(
        self,
        submissions: list[ObservableCapsuleSubmission],
        capacity: int,
    ) -> list[int]:
        """Pure FIFO delta admission without Hashcash PoW or per-subnet quotas."""
        if capacity <= 0 or not submissions:
            return []
        return [s.submission_id for s in submissions[:capacity]]

    def allocate_bandwidth(
        self,
        requests: list[ObservableBandwidthRequest],
        total_capacity: float,
    ) -> dict[int, float]:
        """Unisolated proportional FIFO allocation ignoring reciprocity credit & /16 caps."""
        if total_capacity <= 0.0 or not requests:
            return {}
        total_demand = sum(max(0.0, r.demand_units) for r in requests)
        if total_demand <= 0.0:
            return {r.peer_id: 0.0 for r in requests}
        ratio = min(1.0, total_capacity / total_demand)
        return {r.peer_id: max(0.0, r.demand_units) * ratio for r in requests}
