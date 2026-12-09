"""Deterministic Evaluator for Stage-0 Oracle #3 (Formal Protocol Checker).

Combines:
  1. Exhaustive BFS safety, deadlock, and no-trap liveness model checking across
     4 formal Meridian state machines (or 4 broken falsification baselines).
  2. Property-based chaos fault injection + counterexample trace shrinking.
  3. 256-d SVD Orthogonal Procrustes numerical Vec2Vec bridge verification.
  4. 1-to-1 structural & invariant-name parity checks against `oracle3/specs/*.tla`.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from oracle3.broken_baselines import (
    BrokenAttestationMachine,
    BrokenCrawlLeaseMachine,
    BrokenLsmCompactionMachine,
    BrokenVec2VecBridgeMachine,
)
from oracle3.checker import ModelCheckResult, check_state_machine
from oracle3.fault_injection import FaultInjectionConfig, run_fault_injection_suite
from oracle3.machines import (
    AttestationMachine,
    CrawlLeaseMachine,
    LsmCompactionMachine,
    Vec2VecBridgeMachine,
    verify_vec2vec_numerical_bridge,
)

_EXPECTED_TLA_SPECS: dict[str, tuple[str, ...]] = {
    "CrawlLease": (
        "BoundedLeaseHolders",
        "ZeroDDoSOriginBound",
        "NoIndexRespect",
        "MonotonicFencing",
        "EventualCrawlRecovery",
    ),
    "Attestation": (
        "NoForgedCommit",
        "NoEquivocationSplit",
        "MonotonicEpochCommit",
        "ValidProvenance",
        "EventualHonestCommit",
    ),
    "LsmCompaction": (
        "ZeroLostCommittedWrites",
        "NoZombieResurrection",
        "MerkleIntegrity",
        "LinearizableReads",
        "EventualCompactionCompletion",
    ),
    "Vec2VecBridge": (
        "BoundedEpochWindow",
        "ZeroFlagDayBlindness",
        "NoPrematureBridgeDrop",
        "VerifiedBridgeRequired",
        "EventualFullMigration",
    ),
}


def verify_tla_specs_parity(specs_dir: Path | None = None) -> dict[str, Any]:
    """Verify every formal state machine has an in-sync `.tla` module & invariants."""
    root = specs_dir or (Path(__file__).resolve().parent / "specs")
    per_spec: dict[str, Any] = {}
    all_synced = True

    for mod_name, req_symbols in _EXPECTED_TLA_SPECS.items():
        path = root / f"{mod_name}.tla"
        if not path.is_file():
            per_spec[mod_name] = {"exists": False, "synced": False, "missing": list(req_symbols)}
            all_synced = False
            continue
        text = path.read_text(encoding="utf-8")
        has_header = f"MODULE {mod_name}" in text
        has_sections = all(tok in text for tok in ("VARIABLES", "Init ==", "Next ==", "===="))
        missing = [sym for sym in req_symbols if sym not in text]
        synced = bool(has_header and has_sections and not missing)
        per_spec[mod_name] = {
            "exists": True,
            "has_header": has_header,
            "has_sections": has_sections,
            "missing": missing,
            "synced": synced,
        }
        all_synced = all_synced and synced

    return {"specs_dir": str(root), "specs": per_spec, "all_synced": bool(all_synced)}


def evaluate(
    *,
    broken_baselines: bool = False,
    trials: int = 200,
    steps: int = 40,
    seed: int = 42,
    max_states: int = 100_000,
) -> dict[str, Any]:
    """Run exhaustive BFS, chaos fault injection, Vec2Vec Procrustes, and TLA+ parity checks."""
    t0 = time.perf_counter()

    if broken_baselines:
        machines = [
            BrokenCrawlLeaseMachine(),
            BrokenAttestationMachine(),
            BrokenLsmCompactionMachine(),
            BrokenVec2VecBridgeMachine(),
        ]
    else:
        machines = [
            CrawlLeaseMachine(),
            AttestationMachine(),
            LsmCompactionMachine(),
            Vec2VecBridgeMachine(),
        ]

    mc_results: list[ModelCheckResult] = [
        check_state_machine(m, max_states=max_states) for m in machines
    ]
    mc_dicts = [asdict(r) for r in mc_results]

    fi_cfg = FaultInjectionConfig(trials_per_machine=trials, steps_per_trial=steps, seed=seed)
    fault_res = run_fault_injection_suite(machines, fi_cfg)
    vec_num_res = verify_vec2vec_numerical_bridge(seed=seed)
    tla_res = verify_tla_specs_parity()

    crawl_ok = mc_results[0].all_passed and fault_res["machine_trials"][0]["passed"]
    attest_ok = mc_results[1].all_passed and fault_res["machine_trials"][1]["passed"]
    lsm_ok = mc_results[2].all_passed and fault_res["machine_trials"][2]["passed"]
    vec_ok = mc_results[3].all_passed and fault_res["machine_trials"][3]["passed"]
    fuzzer_ok = all(item["passed"] for item in fault_res["scaled_fuzzers"])
    vec_num_ok = bool(vec_num_res["passed"])
    tla_ok = bool(tla_res["all_synced"])

    gates_passed = {
        "crawl_lease_verified": bool(crawl_ok),
        "attestation_verified": bool(attest_ok),
        "lsm_compaction_verified": bool(lsm_ok),
        "vec2vec_bridge_verified": bool(vec_ok),
        "fault_injection_fuzzers_passed": bool(fuzzer_ok),
        "vec2vec_numerical_bridge_passed": vec_num_ok,
        "tla_specs_in_sync": tla_ok,
    }
    gates_passed["all_passed"] = all(gates_passed.values())

    eval_ms = (time.perf_counter() - t0) * 1000.0
    out: dict[str, Any] = {
        "mode": "broken_baselines" if broken_baselines else "meridian_defended",
        "model_checking": mc_dicts,
        "fault_injection": fault_res,
        "vec2vec_numerical_bridge": vec_num_res,
        "tla_specs_parity": tla_res,
        "total_states_explored": sum(r.states_explored for r in mc_results),
        "total_transitions_explored": sum(r.transitions_explored for r in mc_results),
        "eval_ms": round(eval_ms, 2),
        "gates_passed": gates_passed,
    }
    if broken_baselines:
        out["broken_baselines_all_caught"] = all(not r.all_passed for r in mc_results)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage-0 Oracle #3 formal protocol checker.")
    parser.add_argument(
        "--broken-baselines",
        action="store_true",
        help="Verify that all 4 intentionally flawed baseline machines fail BFS.",
    )
    parser.add_argument("--trials", type=int, default=200, help="Chaos fuzz trials per machine.")
    parser.add_argument("--steps", type=int, default=40, help="Max steps per chaos trial.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    res = evaluate(
        broken_baselines=args.broken_baselines,
        trials=args.trials,
        steps=args.steps,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        summary = ", ".join(
            f"{m['machine_name']}:{m['states_explored']}s/{'OK' if m['all_passed'] else 'FAIL'}"
            for m in res["model_checking"]
        )
        print(
            f"Oracle #3 ({res['mode']}) | {summary} | "
            f"Vec2VecCos={res['vec2vec_numerical_bridge']['one_hop_mean_cosine']} | "
            f"TLA={res['tla_specs_parity']['all_synced']} | "
            f"all_passed={res['gates_passed']['all_passed']} ({res['eval_ms']:.1f}ms)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
