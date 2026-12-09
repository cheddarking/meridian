"""Verification & falsification tests for Stage-0 Oracle #3 (`oracle3`)."""

from __future__ import annotations

import numpy as np

from oracle3.broken_baselines import (
    BrokenAttestationMachine,
    BrokenCrawlLeaseMachine,
    BrokenLsmCompactionMachine,
    BrokenVec2VecBridgeMachine,
)
from oracle3.checker import check_state_machine
from oracle3.evaluate import evaluate, verify_tla_specs_parity
from oracle3.fault_injection import FaultInjectionConfig, run_chaos_trials
from oracle3.machines import verify_vec2vec_numerical_bridge


def test_tla_specs_present_and_synced() -> None:
    res = verify_tla_specs_parity()
    assert res["all_synced"] is True, res
    for mod_name, info in res["specs"].items():
        assert info["exists"] is True, mod_name
        assert info["synced"] is True, (mod_name, info)


def test_broken_baselines_caught_with_minimal_counterexamples() -> None:
    broken = [
        (BrokenCrawlLeaseMachine(), {"BoundedLeaseHolders"}),
        (BrokenAttestationMachine(), {"NoForgedCommit", "ValidProvenance"}),
        (BrokenLsmCompactionMachine(), {"LinearizableReads", "ZeroLostCommittedWrites"}),
        (BrokenVec2VecBridgeMachine(), {"BoundedEpochWindow", "ZeroFlagDayBlindness"}),
    ]
    for machine, expected_hits in broken:
        res = check_state_machine(machine)
        assert res.all_passed is False, f"{machine.name} unexpectedly passed!"
        assert res.safety_passed is False, machine.name
        assert expected_hits & set(res.violated_invariants), (
            machine.name,
            res.violated_invariants,
        )
        assert len(res.counterexample_trace) >= 2, (machine.name, res.counterexample_trace)
        assert res.counterexample_trace[0]["action"] == "INIT"


def test_fault_injector_catches_and_shrinks_broken_protocol() -> None:
    rng = np.random.default_rng(123)
    cfg = FaultInjectionConfig(trials_per_machine=80, steps_per_trial=25, seed=123)
    res = run_chaos_trials(BrokenLsmCompactionMachine(), cfg, rng=rng)
    assert res["passed"] is False
    assert res["failures"] > 0
    assert len(res["minimal_counterexample"]) >= 2
    assert len(res["minimal_counterexample"]) <= 10


def test_meridian_formal_machines_exhaustively_verified_and_deterministic() -> None:
    r1 = evaluate(trials=100, steps=35, seed=42)
    r2 = evaluate(trials=100, steps=35, seed=42)

    assert r1["gates_passed"]["all_passed"] is True, r1["gates_passed"]
    for mc in r1["model_checking"]:
        assert mc["state_space_complete"] is True, mc
        assert mc["safety_passed"] is True, mc
        assert mc["deadlock_free"] is True, mc
        assert mc["liveness_passed"] is True, mc
        assert mc["all_passed"] is True, mc
        assert mc["counterexample_trace"] == [], mc

    for mc1, mc2 in zip(r1["model_checking"], r2["model_checking"]):
        c1 = {k: v for k, v in mc1.items() if k != "elapsed_ms"}
        c2 = {k: v for k, v in mc2.items() if k != "elapsed_ms"}
        assert c1 == c2
    assert r1["fault_injection"] == r2["fault_injection"]
    assert r1["vec2vec_numerical_bridge"] == r2["vec2vec_numerical_bridge"]


def test_vec2vec_numerical_bridge_fidelity_vs_multihop_drift() -> None:
    res = verify_vec2vec_numerical_bridge(dim=256, seed=42)
    assert res["passed"] is True, res
    assert res["one_hop_mean_cosine"] >= 0.96
    assert res["three_hop_uncalibrated_cosine"] < 0.96
