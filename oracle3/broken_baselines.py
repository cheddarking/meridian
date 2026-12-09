"""Intentionally broken protocol baselines proving Oracle #3 catches real protocol flaws."""

from __future__ import annotations

from oracle3.machines import (
    AttestationMachine,
    CrawlLeaseMachine,
    LsmCompactionMachine,
    LsmState,
    ProtocolGuards,
    Vec2VecBridgeMachine,
    _merge_kv,
)


class BrokenCrawlLeaseMachine(CrawlLeaseMachine):
    """Fails to wait 2*max_skew when reclaiming a partitioned lease -> concurrent DDoS."""

    name = "BrokenCrawlLease"

    def __init__(self) -> None:
        super().__init__(
            ProtocolGuards(lease_ttl=1, crawl_delay=1, max_skew=1, skew_grace_multiplier=0)
        )


class BrokenAttestationMachine(AttestationMachine):
    """Fails to deduplicate votes per (signer, subnet) -> Byzantine self-quorum."""

    name = "BrokenAttestation"

    def __init__(self) -> None:
        super().__init__(ProtocolGuards(deduplicate_signer_subnet=False))

    def transitions(self, state):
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
        out = super().transitions(state)
        # Model an un-deduplicated Byzantine node submitting a forged second vote
        if (orig_ep, 2, 3) in votes:
            out.append(
                (
                    f"NaiveDupVoteCommit(ep{orig_ep},d3)",
                    (
                        orig_ep,
                        orig_ep,
                        3,
                        votes,
                        banned,
                        valid_zk,
                        forged_zk,
                        bad_mono or (orig_ep <= comm_ep),
                    ),
                )
            )
        return out


class BrokenLsmCompactionMachine(LsmCompactionMachine):
    """Compacts directly from active delta and wipes active on commit -> lost writes."""

    name = "BrokenLsmCompaction"

    def __init__(self) -> None:
        super().__init__(ProtocolGuards(double_buffer_frozen_delta=False), max_ops=3)

    def transitions(self, state: LsmState):
        next_seq, phase, base, frozen, active, staging, merkle, mver, truth = state
        empty = ((0, 0), (0, 0))
        out = []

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

        # Buggy single-buffer compaction: merges active -> staging without freezing
        if phase == 0 and active != empty:
            merged = _merge_kv(base, active)
            compacted = (
                (0 if merged[0][0] == -1 else merged[0][0], merged[0][1]),
                (0 if merged[1][0] == -1 else merged[1][0], merged[1][1]),
            )
            out.append(
                (
                    "BuildSnapshotNoFreeze",
                    (next_seq, 2, base, empty, active, compacted, merkle, mver, truth),
                )
            )

        # Buggy commit wipes active WAL directly, losing any concurrent write!
        if phase == 2 and staging is not None:
            from oracle3.machines import _merkle_digest

            out.append(
                (
                    "CommitAndWipeActive",
                    (
                        next_seq,
                        0,
                        staging,
                        empty,
                        empty,
                        None,
                        _merkle_digest(staging),
                        mver + 1,
                        truth,
                    ),
                )
            )

        if phase != 0:
            out.append(
                (
                    "CrashAndRecover",
                    (next_seq, 0, base, empty, active, None, merkle, mver, truth),
                )
            )

        return out


class BrokenVec2VecBridgeMachine(Vec2VecBridgeMachine):
    """Permits E+2 opening before E retires and premature bridge drop -> flag-day blindness."""

    name = "BrokenVec2VecBridge"

    def __init__(self) -> None:
        super().__init__(
            ProtocolGuards(
                max_epoch_window=2,
                require_verified_bridge=False,
                require_full_cell_migration=False,
            ),
            target_epoch=2,
        )
