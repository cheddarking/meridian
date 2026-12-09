"""Defended formal state machines and numerical Vec2Vec verification for Oracle #3.

Implements exact state-transition models matching the 4 TLA+ specifications in
`oracle3/specs/`:
  1. `CrawlLeaseMachine` (`CrawlLease.tla`): k=3 Rendezvous crawl leases & Zero-DDoS
  2. `AttestationMachine` (`Attestation.tla`): 2-of-3 quorum & zkTLS crawl attestation
  3. `LsmCompactionMachine` (`LsmCompaction.tla`): Double-buffered atomic LSM compaction
  4. `Vec2VecBridgeMachine` (`Vec2VecBridge.tla`): 1-epoch rolling Vec2Vec bridge
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np


# EVOLVE-BLOCK-START
@dataclass(frozen=True)
class ProtocolGuards:
    """Formal safety guards governing leases, attestation, compaction, and epoch rollover."""

    k_leases: int = 3
    lease_ttl: int = 2
    crawl_delay: int = 2
    max_skew: int = 1
    skew_grace_multiplier: int = 2
    quorum_threshold: int = 2
    deduplicate_signer_subnet: bool = True
    double_buffer_frozen_delta: bool = True
    max_epoch_window: int = 1
    require_verified_bridge: bool = True
    require_full_cell_migration: bool = True
# EVOLVE-BLOCK-END


CrawlState = tuple[
    bool,  # noindex
    tuple[int, ...],  # peer_health: 0=healthy, 1=partitioned, 2=crashed
    tuple[int, ...],  # real_rem per peer (-1=none, >=0 remaining active ticks)
    tuple[int, ...],  # coord_rem per peer (-1=none, >=0 remaining granted ticks)
    tuple[int, ...],  # fence_rem per peer (0=unfenced, >0 skew-safety cooldown ticks)
    int,  # delay_rem: origin crawl_delay ticks remaining (0=ready)
    int,  # completed_crawls (capped at 1)
    bool,  # bad_ddos
    bool,  # bad_noindex
    bool,  # bad_fence
]


class CrawlLeaseMachine:
    """k=3 Rendezvous crawl lease & Zero-DDoS politeness state machine."""

    name = "CrawlLease"

    def __init__(self, guards: ProtocolGuards | None = None) -> None:
        self.guards = guards or ProtocolGuards(lease_ttl=1, crawl_delay=1, max_skew=1)
        self.num_peers = 4

    def initial_states(self) -> list[CrawlState]:
        init: CrawlState = (
            False,
            (0, 0, 0, 0),
            (-1, -1, -1, -1),
            (-1, -1, -1, -1),
            (0, 0, 0, 0),
            0,
            0,
            False,
            False,
            False,
        )
        return [init]

    # EVOLVE-BLOCK-START
    def transitions(self, state: CrawlState) -> list[tuple[str, CrawlState]]:
        (
            noindex,
            health,
            real_rem,
            coord_rem,
            fence_rem,
            delay_rem,
            completed_crawls,
            bad_ddos,
            bad_noindex,
            bad_fence,
        ) = state
        g = self.guards
        out: list[tuple[str, CrawlState]] = []

        # 1. Advance time by 1 tick whenever any timer is non-idle
        has_active_timer = (
            delay_rem > 0
            or any(r >= 0 for r in real_rem)
            or any(c >= 0 for c in coord_rem)
            or any(f > 0 for f in fence_rem)
        )
        if has_active_timer:
            n_real = tuple(r - 1 if r >= 1 else -1 for r in real_rem)
            n_coord = [-1] * self.num_peers
            n_fence = [max(0, f - 1) for f in fence_rem]
            for p in range(self.num_peers):
                if coord_rem[p] >= 1:
                    n_coord[p] = coord_rem[p] - 1
                elif coord_rem[p] == 0 and g.skew_grace_multiplier > 0:
                    # Preserve skew fence across natural lease expiration
                    n_fence[p] = max(n_fence[p], g.skew_grace_multiplier * g.max_skew)
            n_delay = max(0, delay_rem - 1)
            out.append(
                (
                    "AdvanceTick",
                    (
                        noindex,
                        health,
                        n_real,
                        tuple(n_coord),
                        tuple(n_fence),
                        n_delay,
                        completed_crawls,
                        bad_ddos,
                        bad_noindex,
                        bad_fence,
                    ),
                )
            )

        # 2. Grant lease to healthy unfenced peer respecting k=3 active+fenced budget
        active_reserved = sum(
            1 for p in range(self.num_peers) if coord_rem[p] >= 0 or fence_rem[p] > 0
        )
        if active_reserved < g.k_leases:
            for p in range(self.num_peers):
                if health[p] == 0 and coord_rem[p] < 0 and fence_rem[p] == 0:
                    nc = list(coord_rem)
                    nr = list(real_rem)
                    nc[p] = g.lease_ttl
                    nr[p] = g.lease_ttl
                    out.append(
                        (
                            f"GrantLease(p{p})",
                            (
                                noindex,
                                health,
                                tuple(nr),
                                tuple(nc),
                                fence_rem,
                                delay_rem,
                                completed_crawls,
                                bad_ddos,
                                bad_noindex,
                                bad_fence,
                            ),
                        )
                    )
                    break  # canonical peer tie-breaking avoids symmetric duplicates

        # 3. Coordinator revokes crashed/partitioned holder using skew-safe fence
        for p in range(self.num_peers):
            if coord_rem[p] >= 0 and health[p] != 0:
                nc = list(coord_rem)
                nf = list(fence_rem)
                safe_wait = coord_rem[p] + g.skew_grace_multiplier * g.max_skew
                nc[p] = -1
                if g.skew_grace_multiplier > 0:
                    nf[p] = max(nf[p], safe_wait)
                out.append(
                    (
                        f"ReclaimLease(p{p})",
                        (
                            noindex,
                            health,
                            real_rem,
                            tuple(nc),
                            tuple(nf),
                            delay_rem,
                            completed_crawls,
                            bad_ddos,
                            bad_noindex,
                            bad_fence,
                        ),
                    )
                )

        # 4. Origin crawl commit respecting crawl_delay & pre-commit noindex check
        if not noindex and delay_rem == 0:
            for p in range(self.num_peers):
                if health[p] == 0 and coord_rem[p] >= 0 and real_rem[p] >= 0:
                    out.append(
                        (
                            f"ExecuteCrawl(p{p})",
                            (
                                noindex,
                                health,
                                real_rem,
                                coord_rem,
                                fence_rem,
                                g.crawl_delay,
                                min(1, completed_crawls + 1),
                                bad_ddos or (delay_rem > 0),
                                bad_noindex,
                                bad_fence,
                            ),
                        )
                    )
                    break

        # 5. Fault injection: partition or crash an active peer (max 1 simultaneous fault in BFS)
        for p in range(self.num_peers):
            if health[p] == 0 and coord_rem[p] >= 0 and sum(h != 0 for h in health) < 1:
                nh_part = list(health)
                nh_part[p] = 1
                nr_part = list(real_rem)
                nr_part[p] = coord_rem[p] + g.max_skew
                out.append(
                    (
                        f"PartitionPeer(p{p})",
                        (
                            noindex,
                            tuple(nh_part),
                            tuple(nr_part),
                            coord_rem,
                            fence_rem,
                            delay_rem,
                            completed_crawls,
                            bad_ddos,
                            bad_noindex,
                            bad_fence,
                        ),
                    )
                )
                nh_cr = list(health)
                nh_cr[p] = 2
                nr_cr = list(real_rem)
                nr_cr[p] = -1
                out.append(
                    (
                        f"CrashPeer(p{p})",
                        (
                            noindex,
                            tuple(nh_cr),
                            tuple(nr_cr),
                            coord_rem,
                            fence_rem,
                            delay_rem,
                            completed_crawls,
                            bad_ddos,
                            bad_noindex,
                            bad_fence,
                        ),
                    )
                )
            elif health[p] != 0 and coord_rem[p] < 0 and real_rem[p] < 0:
                nh_rec = list(health)
                nh_rec[p] = 0
                out.append(
                    (
                        f"RecoverPeer(p{p})",
                        (
                            noindex,
                            tuple(nh_rec),
                            real_rem,
                            coord_rem,
                            fence_rem,
                            delay_rem,
                            completed_crawls,
                            bad_ddos,
                            bad_noindex,
                            bad_fence,
                        ),
                    )
                )

        if not noindex and completed_crawls == 0:
            out.append(
                (
                    "SetNoIndex",
                    (
                        True,
                        health,
                        real_rem,
                        coord_rem,
                        fence_rem,
                        delay_rem,
                        completed_crawls,
                        bad_ddos,
                        bad_noindex,
                        bad_fence,
                    ),
                )
            )
        elif noindex:
            out.append(
                (
                    "ClearNoIndex",
                    (
                        False,
                        health,
                        real_rem,
                        coord_rem,
                        fence_rem,
                        delay_rem,
                        completed_crawls,
                        bad_ddos,
                        bad_noindex,
                        bad_fence,
                    ),
                )
            )

        return out
    # EVOLVE-BLOCK-END

    def safety_invariants(self) -> dict[str, Callable[[CrawlState], bool]]:
        k = self.guards.k_leases
        return {
            "BoundedLeaseHolders": lambda s: (
                sum(1 for r in s[2] if r >= 0) <= k and sum(1 for c in s[3] if c >= 0) <= k
            ),
            "ZeroDDoSOriginBound": lambda s: not s[7],
            "NoIndexRespect": lambda s: not s[8],
            "MonotonicFencing": lambda s: not s[9],
        }

    def is_terminal(self, state: CrawlState) -> bool:
        del state
        return False

    def liveness_precondition(self, state: CrawlState) -> bool:
        return (not state[0]) and sum(h == 0 for h in state[1]) >= 1

    def is_goal_state(self, state: CrawlState) -> bool:
        return state[6] > 0


# AttestationMachine state:
# (origin_epoch, committed_epoch, committed_digest, votes, banned, valid_zktls, forged_zktls, bad_mono)
# digests: 0=NONE, 1=V1, 2=V2, 3=POISON
AttestState = tuple[
    int,  # origin_epoch: 1 or 2
    int,  # committed_epoch: 0, 1, 2
    int,  # committed_digest: 0..3
    tuple[tuple[int, int, int], ...],  # sorted unique (epoch, signer, digest)
    tuple[bool, bool, bool],  # banned signers (equivocation detected)
    tuple[bool, bool],  # valid_zktls for epoch 1, epoch 2
    tuple[bool, bool],  # forged_zktls present for epoch 1, epoch 2
    bool,  # bad_monotonic
]


class AttestationMachine:
    """2-of-3 quorum & zkTLS crawl attestation under Byzantine equivocation/replay."""

    name = "Attestation"

    def __init__(self, guards: ProtocolGuards | None = None) -> None:
        self.guards = guards or ProtocolGuards()

    def initial_states(self) -> list[AttestState]:
        return [(1, 0, 0, (), (False, False, False), (False, False), (False, False), False)]

    # EVOLVE-BLOCK-START
    def transitions(self, state: AttestState) -> list[tuple[str, AttestState]]:
        (
            orig_ep,
            comm_ep,
            comm_dig,
            votes,
            banned,
            valid_zk,
            forged_zk,
            bad_mono,
        ) = state
        g = self.guards
        out: list[tuple[str, AttestState]] = []

        # 1. Origin advances from epoch 1 to epoch 2
        if orig_ep == 1:
            out.append(
                (
                    "OriginAdvanceEpoch2",
                    (2, comm_ep, comm_dig, votes, banned, valid_zk, forged_zk, bad_mono),
                )
            )

        # 2. Honest signers 0 and 1 vote for current authentic origin digest (ep == dig)
        for signer in (0, 1):
            new_v = (orig_ep, signer, orig_ep)
            if new_v not in votes:
                nv = tuple(sorted(votes + (new_v,)))
                out.append(
                    (
                        f"HonestVote(s{signer},ep{orig_ep})",
                        (orig_ep, comm_ep, comm_dig, nv, banned, valid_zk, forged_zk, bad_mono),
                    )
                )

        # 3. Byzantine signer 2 equivocates, signs POISON, or replays old epochs
        for ep in (1, 2):
            for dig in (1, 2, 3):
                byz_v = (ep, 2, dig)
                if byz_v not in votes:
                    # Detect conflicting digests from same signer in same epoch
                    conflict = any(
                        ve == ep and vs == 2 and vd != dig for ve, vs, vd in votes
                    )
                    nb = list(banned)
                    if conflict and g.deduplicate_signer_subnet:
                        nb[2] = True
                    nv = tuple(sorted(votes + (byz_v,)))
                    out.append(
                        (
                            f"ByzantineVote(ep{ep},d{dig})",
                            (
                                orig_ep,
                                comm_ep,
                                comm_dig,
                                nv,
                                tuple(nb),
                                valid_zk,
                                forged_zk,
                                bad_mono,
                            ),
                        )
                    )

        # 4. Valid zkTLS proof vs forged zkTLS submission
        if not valid_zk[orig_ep - 1]:
            nzk = list(valid_zk)
            nzk[orig_ep - 1] = True
            out.append(
                (
                    f"SubmitValidZkTls(ep{orig_ep})",
                    (
                        orig_ep,
                        comm_ep,
                        comm_dig,
                        votes,
                        banned,
                        tuple(nzk),
                        forged_zk,
                        bad_mono,
                    ),
                )
            )
        for ep in (1, 2):
            if not forged_zk[ep - 1]:
                nfzk = list(forged_zk)
                nfzk[ep - 1] = True
                out.append(
                    (
                        f"SubmitForgedZkTls(ep{ep})",
                        (
                            orig_ep,
                            comm_ep,
                            comm_dig,
                            votes,
                            banned,
                            valid_zk,
                            tuple(nfzk),
                            bad_mono,
                        ),
                    )
                )

        # 5. Quorum commit (requires >= quorum_threshold distinct non-banned signers & ep > comm_ep)
        for ep in (1, 2):
            if ep <= comm_ep:
                continue
            for dig in (1, 2, 3):
                voters = {
                    vs
                    for ve, vs, vd in votes
                    if ve == ep and vd == dig and (not g.deduplicate_signer_subnet or not banned[vs])
                }
                if len(voters) >= g.quorum_threshold:
                    out.append(
                        (
                            f"CommitQuorum(ep{ep},d{dig})",
                            (
                                orig_ep,
                                ep,
                                dig,
                                votes,
                                banned,
                                valid_zk,
                                forged_zk,
                                bad_mono or (ep <= comm_ep),
                            ),
                        )
                    )

        # 6. Cryptographically verified zkTLS commit (valid_zk binds ep == orig digest)
        for ep in (1, 2):
            if ep > comm_ep and valid_zk[ep - 1]:
                out.append(
                    (
                        f"CommitZkTls(ep{ep})",
                        (
                            orig_ep,
                            ep,
                            ep,
                            votes,
                            banned,
                            valid_zk,
                            forged_zk,
                            bad_mono,
                        ),
                    )
                )

        return out
    # EVOLVE-BLOCK-END

    def safety_invariants(self) -> dict[str, Callable[[AttestState], bool]]:
        return {
            "NoForgedCommit": lambda s: s[2] != 3,
            "NoEquivocationSplit": lambda s: not (
                s[2] != 0
                and s[1] > 0
                and any(ve == s[1] and vd != s[2] and not s[4][vs] and vs < 2 for ve, vs, vd in s[3])
            ),
            "MonotonicEpochCommit": lambda s: not s[7],
            "ValidProvenance": lambda s: (s[1] == 0 and s[2] == 0) or (s[2] == s[1]),
        }

    def is_terminal(self, state: AttestState) -> bool:
        return state[0] == 2 and state[1] == state[0] and state[2] == state[0]

    def liveness_precondition(self, state: AttestState) -> bool:
        return True

    def is_goal_state(self, state: AttestState) -> bool:
        return state[1] == state[0] and state[2] == state[0]


# LsmCompactionMachine state:
# base: ((v0, s0), (v1, s1))
# frozen: ((v0, s0), (v1, s1))
# active: ((v0, s0), (v1, s1))
# staging: ((v0, s0), (v1, s1)) | None
# oracle_truth: ((v0, s0), (v1, s1))
KvPair = tuple[tuple[int, int], tuple[int, int]]
LsmState = tuple[
    int,  # next_seq (1..4)
    int,  # phase: 0=IDLE, 1=FROZEN, 2=STAGED
    KvPair,  # base
    KvPair,  # frozen
    KvPair,  # active
    KvPair | None,  # staging
    tuple[int, int],  # committed_merkle
    int,  # manifest_ver
    KvPair,  # oracle_truth
]


def _merkle_digest(kv: KvPair) -> tuple[int, int]:
    return (kv[0][0] * 31 + kv[0][1], kv[1][0] * 31 + kv[1][1])


def _merge_kv(older: KvPair, newer: KvPair) -> KvPair:
    return (
        newer[0] if newer[0][1] > older[0][1] else older[0],
        newer[1] if newer[1][1] > older[1][1] else older[1],
    )


class LsmCompactionMachine:
    """Double-buffered LSM delta compaction & atomic crash-recovery state machine."""

    name = "LsmCompaction"

    def __init__(self, guards: ProtocolGuards | None = None, *, max_ops: int = 3) -> None:
        self.guards = guards or ProtocolGuards()
        self.max_ops = max_ops

    def initial_states(self) -> list[LsmState]:
        empty: KvPair = ((0, 0), (0, 0))
        return [(1, 0, empty, empty, empty, None, _merkle_digest(empty), 0, empty)]

    # EVOLVE-BLOCK-START
    def transitions(self, state: LsmState) -> list[tuple[str, LsmState]]:
        next_seq, phase, base, frozen, active, staging, merkle, mver, truth = state
        empty: KvPair = ((0, 0), (0, 0))
        out: list[tuple[str, LsmState]] = []

        # 1. Concurrent live writes / tombstones (-1) into durable active WAL
        if next_seq <= self.max_ops:
            for key in (0, 1):
                for val in (1, 2, -1):
                    na = list(active)
                    na[key] = (val, next_seq)
                    nt = list(truth)
                    nt[key] = (val, next_seq)
                    label = f"Delete(k{key})" if val == -1 else f"Put(k{key},v{val})"
                    out.append(
                        (
                            label,
                            (
                                next_seq + 1,
                                phase,
                                base,
                                frozen,
                                (na[0], na[1]),
                                staging,
                                merkle,
                                mver,
                                (nt[0], nt[1]),
                            ),
                        )
                    )

        # 2. Freeze active delta -> frozen (double buffering protects concurrent writes!)
        if phase == 0 and active != empty:
            out.append(
                (
                    "BeginCompact",
                    (next_seq, 1, base, active, empty, None, merkle, mver, truth),
                )
            )

        # 3. Merge base + frozen into uncommitted staging snapshot
        if phase == 1:
            merged = _merge_kv(base, frozen)
            # Compact deleted tombstones safely to value=0 while retaining tombstone seq
            compacted: KvPair = (
                (0 if merged[0][0] == -1 else merged[0][0], merged[0][1]),
                (0 if merged[1][0] == -1 else merged[1][0], merged[1][1]),
            )
            out.append(
                (
                    "BuildSnapshot",
                    (next_seq, 2, base, frozen, active, compacted, merkle, mver, truth),
                )
            )

        # 4. Atomic manifest swap: update base + merkle + mver, then drop frozen
        if phase == 2 and staging is not None:
            out.append(
                (
                    "CommitManifest",
                    (
                        next_seq,
                        0,
                        staging,
                        empty,
                        active,
                        None,
                        _merkle_digest(staging),
                        mver + 1,
                        truth,
                    ),
                )
            )

        # 5. Abrupt crash & WAL recovery at any non-idle phase
        if phase != 0:
            rec_phase = 1 if frozen != empty else 0
            out.append(
                (
                    "CrashAndRecover",
                    (next_seq, rec_phase, base, frozen, active, None, merkle, mver, truth),
                )
            )

        return out
    # EVOLVE-BLOCK-END

    def safety_invariants(self) -> dict[str, Callable[[LsmState], bool]]:
        def _visible(state: LsmState) -> KvPair:
            _, _, base, frozen, active, _, _, _, _ = state
            return _merge_kv(_merge_kv(base, frozen), active)

        def _linearizable(state: LsmState) -> bool:
            vis = _visible(state)
            truth = state[8]
            for k in (0, 1):
                vis_read = vis[k][0] if vis[k][0] > 0 else 0
                tru_read = truth[k][0] if truth[k][0] > 0 else 0
                if vis_read != tru_read or vis[k][1] != truth[k][1]:
                    return False
            return True

        def _zero_lost(state: LsmState) -> bool:
            vis = _visible(state)
            truth = state[8]
            for k in (0, 1):
                if truth[k][0] > 0 and vis[k] != truth[k]:
                    return False
            return True

        def _no_zombie(state: LsmState) -> bool:
            vis = _visible(state)
            truth = state[8]
            return all(not (truth[k][0] == -1 and vis[k][0] > 0) for k in (0, 1))

        def _merkle_ok(state: LsmState) -> bool:
            return state[6] == _merkle_digest(state[2])

        return {
            "LinearizableReads": _linearizable,
            "ZeroLostCommittedWrites": _zero_lost,
            "NoZombieResurrection": _no_zombie,
            "MerkleIntegrity": _merkle_ok,
        }

    def is_terminal(self, state: LsmState) -> bool:
        empty: KvPair = ((0, 0), (0, 0))
        return (
            state[0] > self.max_ops
            and state[1] == 0
            and state[3] == empty
            and state[4] == empty
        )

    def liveness_precondition(self, state: LsmState) -> bool:
        return True

    def is_goal_state(self, state: LsmState) -> bool:
        empty: KvPair = ((0, 0), (0, 0))
        return state[1] == 0 and state[3] == empty and state[4] == empty


VecState = tuple[
    int,  # min_epoch (0..2)
    int,  # max_epoch (0..2)
    int,  # bridge_state: 0=NONE, 1=UNCALIBRATED, 2=VERIFIED
    tuple[bool, bool, bool],  # migrated_cells (for max_epoch)
    bool,  # flag_day_blind
    bool,  # premature_drop
    bool,  # unverified_serve
]


class Vec2VecBridgeMachine:
    """Rolling multi-epoch Vec2Vec projection bridge across 3 Semantic Cells."""

    name = "Vec2VecBridge"

    def __init__(self, guards: ProtocolGuards | None = None, *, target_epoch: int = 2) -> None:
        self.guards = guards or ProtocolGuards()
        self.target_epoch = target_epoch

    def initial_states(self) -> list[VecState]:
        return [(0, 0, 0, (True, True, True), False, False, False)]

    # EVOLVE-BLOCK-START
    def transitions(self, state: VecState) -> list[tuple[str, VecState]]:
        min_ep, max_ep, b_state, migrated, blind, prem_drop, unv_serve = state
        g = self.guards
        out: list[tuple[str, VecState]] = []

        # 1. Start next epoch rollout only within bounded epoch window (max_ep == min_ep)
        if max_ep < self.target_epoch and (max_ep - min_ep) < g.max_epoch_window:
            # New epoch begins uncalibrated; min_epoch still serves old embeddings natively
            out.append(
                (
                    f"ProposeEpoch(e{max_ep + 1})",
                    (min_ep, max_ep + 1, 1, (False, False, False), blind, prem_drop, unv_serve),
                )
            )

        # 2. Calibrate & verify linear/MLP Vec2Vec bridge via orthogonal alignment audit
        if min_ep < max_ep and b_state == 1:
            out.append(
                (
                    f"VerifyBridge(e{min_ep}->e{max_ep})",
                    (min_ep, max_ep, 2, migrated, blind, prem_drop, unv_serve),
                )
            )

        # 3. Migrate individual cells once bridge is verified
        if min_ep < max_ep and (b_state == 2 or not g.require_verified_bridge):
            cur_unv = unv_serve or (b_state != 2)
            for cell in range(3):
                if not migrated[cell]:
                    nm = list(migrated)
                    nm[cell] = True
                    out.append(
                        (
                            f"MigrateCell(c{cell}->e{max_ep})",
                            (min_ep, max_ep, b_state, (nm[0], nm[1], nm[2]), blind, prem_drop, cur_unv),
                        )
                    )
                else:
                    # Model cell migration crash & retry safely falling back to min_epoch + bridge
                    nm = list(migrated)
                    nm[cell] = False
                    out.append(
                        (
                            f"CellMigrationRetry(c{cell})",
                            (min_ep, max_ep, b_state, (nm[0], nm[1], nm[2]), blind, prem_drop, cur_unv),
                        )
                    )

        # 4. Retire old epoch & drop bridge strictly AFTER all cells migrated
        if min_ep < max_ep and b_state >= 1 and (all(migrated) or not g.require_full_cell_migration):
            dropped_early = not all(migrated)
            out.append(
                (
                    f"RetireEpoch(e{min_ep})",
                    (
                        max_ep,
                        max_ep,
                        0,
                        (True, True, True),
                        blind or dropped_early,
                        prem_drop or dropped_early,
                        unv_serve,
                    ),
                )
            )

        return out
    # EVOLVE-BLOCK-END

    def safety_invariants(self) -> dict[str, Callable[[VecState], bool]]:
        return {
            "BoundedEpochWindow": lambda s: (s[1] - s[0]) <= 1,
            "ZeroFlagDayBlindness": lambda s: not s[4],
            "NoPrematureBridgeDrop": lambda s: not s[5],
            "VerifiedBridgeRequired": lambda s: not s[6],
        }

    def is_terminal(self, state: VecState) -> bool:
        return state[0] == self.target_epoch and state[1] == self.target_epoch

    def liveness_precondition(self, state: VecState) -> bool:
        return True

    def is_goal_state(self, state: VecState) -> bool:
        return state[0] == self.target_epoch and state[1] == self.target_epoch


def verify_vec2vec_numerical_bridge(
    dim: int = 256,
    num_anchors: int = 1_500,
    num_queries: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify 256-d SVD Orthogonal Procrustes Vec2Vec alignment vs. 3-hop uncalibrated drift."""
    rng = np.random.default_rng(seed)

    def _rand_ortho(d: int) -> np.ndarray:
        mat = rng.normal(0.0, 1.0, size=(d, d))
        q, r = np.linalg.qr(mat)
        diag = np.sign(np.diag(r))
        diag[diag == 0.0] = 1.0
        return (q * diag[None, :]).astype(np.float64)

    # Generate unit-normalized source semantic space
    anchors_src = rng.normal(0.0, 1.0, size=(num_anchors, dim))
    anchors_src /= np.maximum(np.linalg.norm(anchors_src, axis=1, keepdims=True), 1e-12)

    queries_src = rng.normal(0.0, 1.0, size=(num_queries, dim))
    queries_src /= np.maximum(np.linalg.norm(queries_src, axis=1, keepdims=True), 1e-12)

    # Target embedding space: true orthogonal re-orientation + small realistic embedding noise
    rot = _rand_ortho(dim)
    noise_anchors = rng.normal(0.0, 0.01, size=(num_anchors, dim))
    anchors_tgt = anchors_src @ rot + noise_anchors
    anchors_tgt /= np.maximum(np.linalg.norm(anchors_tgt, axis=1, keepdims=True), 1e-12)

    noise_q = rng.normal(0.0, 0.01, size=(num_queries, dim))
    queries_tgt_true = queries_src @ rot + noise_q
    queries_tgt_true /= np.maximum(np.linalg.norm(queries_tgt_true, axis=1, keepdims=True), 1e-12)

    # Fit 1-hop Orthogonal Procrustes bridge W = argmin_W || A_src W - A_tgt ||_F
    u_mat, _, vt_mat = np.linalg.svd(anchors_src.T @ anchors_tgt, full_matrices=False)
    bridge_w = u_mat @ vt_mat
    proj_1hop = queries_src @ bridge_w
    proj_1hop /= np.maximum(np.linalg.norm(proj_1hop, axis=1, keepdims=True), 1e-12)
    one_hop_cos = float(np.mean(np.sum(proj_1hop * queries_tgt_true, axis=1)))

    # Contrast: naive chaining across 3 uncalibrated noisy epoch transitions drifts severely
    cur = queries_src.copy()
    cum_rot = np.eye(dim, dtype=np.float64)
    for _ in range(3):
        step_rot = _rand_ortho(dim)
        cum_rot = cum_rot @ step_rot
        cur = cur @ step_rot + rng.normal(0.0, 0.035, size=(num_queries, dim))
        cur /= np.maximum(np.linalg.norm(cur, axis=1, keepdims=True), 1e-12)
    true_3hop = queries_src @ cum_rot
    true_3hop /= np.maximum(np.linalg.norm(true_3hop, axis=1, keepdims=True), 1e-12)
    three_hop_cos = float(np.mean(np.sum(cur * true_3hop, axis=1)))

    return {
        "dim": dim,
        "one_hop_mean_cosine": round(one_hop_cos, 4),
        "three_hop_uncalibrated_cosine": round(three_hop_cos, 4),
        "passed": bool(one_hop_cos >= 0.96 and three_hop_cos < 0.96),
    }
