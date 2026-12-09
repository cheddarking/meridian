"""Property-based chaos fault injector & counterexample trace shrinker for Oracle #3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from oracle3.checker import StateMachine


@dataclass(frozen=True)
class FaultInjectionConfig:
    """Bounds for randomized trace fuzzing and chaos fault injection."""

    trials_per_machine: int = 200
    steps_per_trial: int = 40
    seed: int = 42


def _replay_trace(
    machine: StateMachine,
    init_state: Any,
    steps: list[tuple[str, int]],
) -> tuple[bool, list[str], list[dict[str, str]]]:
    """Replay `(action_name, choice_seed)` steps and return `(failed, violated, trace)`."""
    invariants = machine.safety_invariants()
    cur = init_state
    trace: list[dict[str, str]] = [{"step": "0", "action": "INIT", "state": repr(cur)}]

    for inv_name, inv_fn in invariants.items():
        if not inv_fn(cur):
            return True, [inv_name], trace

    for idx, (target_act, fallback_idx) in enumerate(steps, start=1):
        outs = machine.transitions(cur)
        if not outs:
            break
        chosen = None
        for act, nxt in outs:
            if act == target_act:
                chosen = (act, nxt)
                break
        if chosen is None:
            chosen = outs[fallback_idx % len(outs)]
        act, nxt = chosen
        cur = nxt
        trace.append({"step": str(idx), "action": act, "state": repr(cur)})
        violated = [name for name, fn in invariants.items() if not fn(cur)]
        if violated:
            return True, violated, trace

    return False, [], trace


def shrink_failing_trace(
    machine: StateMachine,
    init_state: Any,
    steps: list[tuple[str, int]],
) -> list[dict[str, str]]:
    """Greedily shrink a failing chaos action sequence while preserving the failure."""
    cur_steps = list(steps)
    failed, _, best_trace = _replay_trace(machine, init_state, cur_steps)
    if not failed:
        return []

    changed = True
    while changed and len(cur_steps) > 1:
        changed = False
        for drop_i in range(len(cur_steps)):
            cand = cur_steps[:drop_i] + cur_steps[drop_i + 1 :]
            cand_failed, _, cand_trace = _replay_trace(machine, init_state, cand)
            if cand_failed and len(cand_trace) < len(best_trace):
                cur_steps = cand
                best_trace = cand_trace
                changed = True
                break
    return best_trace


def run_chaos_trials(
    machine: StateMachine,
    config: FaultInjectionConfig,
    *,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run randomized fault-injection trials against a `StateMachine`."""
    invariants = machine.safety_invariants()
    inits = machine.initial_states()
    total_steps = 0
    failures = 0
    violated_names: list[str] = []
    minimal_cex: list[dict[str, str]] = []

    for _ in range(config.trials_per_machine):
        init_s = inits[int(rng.integers(0, len(inits)))]
        cur = init_s
        recorded_steps: list[tuple[str, int]] = []
        failed_here = False

        for _ in range(config.steps_per_trial):
            outs = machine.transitions(cur)
            if not outs:
                break
            pick = int(rng.integers(0, len(outs)))
            act, nxt = outs[pick]
            recorded_steps.append((act, pick))
            total_steps += 1
            cur = nxt

            violated = [name for name, fn in invariants.items() if not fn(cur)]
            if violated:
                failures += 1
                failed_here = True
                for name in violated:
                    if name not in violated_names:
                        violated_names.append(name)
                cex = shrink_failing_trace(machine, init_s, recorded_steps)
                if not minimal_cex or (cex and len(cex) < len(minimal_cex)):
                    minimal_cex = cex
                break

        if failed_here:
            continue

    return {
        "machine": machine.name,
        "trials_run": config.trials_per_machine,
        "total_steps": total_steps,
        "failures": failures,
        "violated_invariants": violated_names,
        "minimal_counterexample": minimal_cex,
        "passed": failures == 0,
    }


def fuzz_scaled_lsm_compaction(
    *,
    trials: int = 200,
    ops_per_trial: int = 50,
    num_keys: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """20-key, 50-op randomized crash-recovery chaos fuzzer for double-buffered LSM."""
    rng = np.random.default_rng(seed + 501)
    failures = 0
    total_steps = 0

    for _ in range(trials):
        base: dict[int, tuple[int, int]] = {}
        frozen: dict[int, tuple[int, int]] = {}
        active: dict[int, tuple[int, int]] = {}
        staging: dict[int, tuple[int, int]] | None = None
        phase = "IDLE"
        truth: dict[int, tuple[int, int]] = {}
        seq = 1

        def _check_all() -> bool:
            for k in range(num_keys):
                entries = [t[k] for t in (base, frozen, active) if k in t]
                vis = max(entries, key=lambda pair: pair[1]) if entries else (0, 0)
                vis_val = vis[0] if vis[0] > 0 else 0
                tru = truth.get(k, (0, 0))
                tru_val = tru[0] if tru[0] > 0 else 0
                if vis_val != tru_val or vis[1] != tru[1]:
                    return False
            return True

        for _ in range(ops_per_trial):
            total_steps += 1
            roll = float(rng.random())
            if roll < 0.55:
                k = int(rng.integers(0, num_keys))
                val = int(rng.choice([1, 2, 3, -1]))
                active[k] = (val, seq)
                truth[k] = (val, seq)
                seq += 1
            elif roll < 0.72 and phase == "IDLE" and active:
                frozen = dict(active)
                active = {}
                phase = "FROZEN"
            elif roll < 0.85 and phase == "FROZEN":
                staging = dict(base)
                for k, (val, s) in frozen.items():
                    if s > staging.get(k, (0, 0))[1]:
                        staging[k] = (0 if val == -1 else val, s)
                phase = "STAGED"
            elif roll < 0.94 and phase == "STAGED" and staging is not None:
                base = staging
                staging = None
                frozen = {}
                phase = "IDLE"
            elif phase != "IDLE":
                # Abrupt power-loss crash discarding volatile staging while keeping WAL
                staging = None
                phase = "FROZEN" if frozen else "IDLE"

            if not _check_all():
                failures += 1
                break

    return {
        "harness": "ScaledLsmCompactionFuzz(20keys,50ops)",
        "trials_run": trials,
        "total_steps": total_steps,
        "failures": failures,
        "passed": failures == 0,
    }


def fuzz_scaled_crawl_lease(
    *,
    trials: int = 200,
    ticks_per_trial: int = 40,
    num_peers: int = 10,
    k_leases: int = 3,
    lease_ttl: int = 3,
    crawl_delay: int = 2,
    max_skew: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """10-peer, 40-tick skewed partition/crash/noindex chaos fuzzer for crawl leases."""
    rng = np.random.default_rng(seed + 707)
    failures = 0
    total_steps = 0

    for _ in range(trials):
        health = [0] * num_peers  # 0=healthy, 1=partitioned, 2=crashed
        real_until = [-1] * num_peers
        coord_leases: dict[int, int] = {}
        fenced_until: dict[int, int] = {}
        next_origin_ok = 0
        noindex = False

        for tick in range(ticks_per_trial):
            total_steps += 1
            coord_leases = {p: exp for p, exp in coord_leases.items() if exp >= tick}
            fenced_until = {p: u for p, u in fenced_until.items() if u > tick}
            real_until = [u if u >= tick else -1 for u in real_until]

            # Random peer faults / recoveries
            p_fault = int(rng.integers(0, num_peers))
            r = float(rng.random())
            if r < 0.20 and health[p_fault] == 0:
                if p_fault in coord_leases and rng.random() < 0.5:
                    health[p_fault] = 1
                    real_until[p_fault] = coord_leases[p_fault] + max_skew
                else:
                    health[p_fault] = 2
                    real_until[p_fault] = -1
            elif r < 0.45 and health[p_fault] != 0:
                health[p_fault] = 0

            if float(rng.random()) < 0.10:
                noindex = not noindex

            # Skew-safe reclaim
            for p in list(coord_leases):
                if health[p] != 0:
                    safe_t = coord_leases[p] + 2 * max_skew
                    del coord_leases[p]
                    if safe_t > tick:
                        fenced_until[p] = safe_t

            # Fill lease slots up to k_leases while respecting fences
            while len(set(coord_leases) | set(fenced_until)) < k_leases:
                avail = [
                    p
                    for p in range(num_peers)
                    if health[p] == 0 and p not in coord_leases and p not in fenced_until
                ]
                if not avail:
                    break
                chosen = int(avail[int(rng.integers(0, len(avail)))])
                coord_leases[chosen] = tick + lease_ttl
                real_until[chosen] = tick + lease_ttl

            # Crawl execution under crawl_delay and noindex check
            if not noindex and tick >= next_origin_ok:
                if any(health[p] == 0 and real_until[p] >= tick for p in coord_leases):
                    next_origin_ok = tick + crawl_delay

            active_holders = sum(1 for t in real_until if t >= tick)
            if active_holders > k_leases or len(coord_leases) > k_leases:
                failures += 1
                break

    return {
        "harness": "ScaledCrawlLeaseFuzz(10peers,skew=2)",
        "trials_run": trials,
        "total_steps": total_steps,
        "failures": failures,
        "passed": failures == 0,
    }


def run_fault_injection_suite(
    machines: list[StateMachine],
    config: FaultInjectionConfig | None = None,
) -> dict[str, Any]:
    """Execute chaos trials across state machines and scaled fuzz harnesses."""
    cfg = config or FaultInjectionConfig()
    rng = np.random.default_rng(cfg.seed)

    per_machine = [run_chaos_trials(m, cfg, rng=rng) for m in machines]
    scaled_lsm = fuzz_scaled_lsm_compaction(trials=cfg.trials_per_machine, seed=cfg.seed)
    scaled_crawl = fuzz_scaled_crawl_lease(trials=cfg.trials_per_machine, seed=cfg.seed)

    all_passed = (
        all(item["passed"] for item in per_machine)
        and scaled_lsm["passed"]
        and scaled_crawl["passed"]
    )
    return {
        "config": {
            "trials_per_machine": cfg.trials_per_machine,
            "steps_per_trial": cfg.steps_per_trial,
            "seed": cfg.seed,
        },
        "machine_trials": per_machine,
        "scaled_fuzzers": [scaled_lsm, scaled_crawl],
        "all_passed": bool(all_passed),
    }
