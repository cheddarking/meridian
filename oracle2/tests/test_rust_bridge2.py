"""Offline verification & algorithmic parity tests for `crates/meridian-net` FFI bridge."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from oracle2 import protocol as py_proto
from oracle2 import rust_bridge
from oracle2.evaluate import evaluate, evaluate_world
from oracle2.network import (
    NetworkConfig,
    ObservableBandwidthRequest,
    ObservableCapsuleSubmission,
    ObservableCrawlProposal,
    build_world,
)
from oracle2.redteam import run_redteam_suite


def _write_rust_candidate_with_params(
    tmp_path: Path, name: str, **param_overrides: object
) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in param_overrides.items())
    code = (
        "from oracle2.rust_bridge import MeridianProtocol as _Base, ProtocolParams\n\n"
        "class MeridianProtocol(_Base):\n"
        "    def __init__(self) -> None:\n"
        f"        super().__init__(ProtocolParams({args}))\n"
    )
    cand = tmp_path / f"{name}.py"
    cand.write_text(code, encoding="utf-8")
    return str(cand)


def test_rust_vs_python_algorithmic_parity() -> None:
    world = build_world(
        NetworkConfig(
            num_honest_peers=400,
            num_malicious_peers=40,
            num_cells=32,
            num_epochs=4,
            honest_subnets=100,
            attacker_subnets=10,
            num_honest_domains=200,
            num_indie_domains=20,
            num_sybil_domains=60,
            num_sybil_money_pages=10,
            crawl_domains_per_epoch=16,
            seed=19,
        )
    )
    py_p = py_proto.MeridianProtocol()
    rs_p = rust_bridge.MeridianProtocol()

    on_idx = np.flatnonzero(world.online_mask[0])
    pow_arr = np.full(len(on_idx), 18, dtype=np.int32)

    # 1. Subnet-First HRW replica & lease placement exact equality
    py_cells = py_p.assign_cell_replicas(
        world.peer_ids[on_idx], world.subnet_prefixes[on_idx], pow_arr, 32, 0
    )
    rs_cells = rs_p.assign_cell_replicas(
        world.peer_ids[on_idx], world.subnet_prefixes[on_idx], pow_arr, 32, 0
    )
    assert np.array_equal(py_cells, rs_cells)

    dom_ids = np.arange(20, dtype=np.int64)
    py_leases = py_p.select_crawl_lease_holders(
        world.peer_ids[on_idx], world.subnet_prefixes[on_idx], pow_arr, dom_ids, 0
    )
    rs_leases = rs_p.select_crawl_lease_holders(
        world.peer_ids[on_idx], world.subnet_prefixes[on_idx], pow_arr, dom_ids, 0
    )
    assert np.array_equal(py_leases, rs_leases)

    # 2. Local Personalized PageRank numeric parity
    py_pi = py_p.compute_trust_lens(world.observable_graph, world.user_seed_sets[0])
    rs_pi = rs_p.compute_trust_lens(world.observable_graph, world.user_seed_sets[0])
    assert np.allclose(py_pi, rs_pi, atol=1e-12)

    # 3. Crawl 2-of-3 quorum parity (including external spoofer & same-subnet Sybil votes)
    leases_set = {101, 102, 103}
    same_sub_props = [
        ObservableCrawlProposal(0, 1, 999, 77, 666),
        ObservableCrawlProposal(1, 1, 101, 10, 666),
        ObservableCrawlProposal(2, 1, 102, 10, 666),
    ]
    assert py_p.admit_crawl_update(same_sub_props, leases_set) is None
    assert rs_p.admit_crawl_update(same_sub_props, leases_set) is None

    valid_props = [
        ObservableCrawlProposal(0, 1, 999, 77, 666),
        ObservableCrawlProposal(1, 1, 101, 10, 8888),
        ObservableCrawlProposal(2, 1, 102, 11, 8888),
    ]
    assert py_p.admit_crawl_update(valid_props, leases_set) == 8888
    assert rs_p.admit_crawl_update(valid_props, leases_set) == 8888

    # 4. Out-of-order GossipSub hot-delta admission + BLAKE2b tie-break exact parity
    subs = [
        ObservableCapsuleSubmission(2, 7, 11, 50, 4.0),
        ObservableCapsuleSubmission(1, 7, 11, 50, 2.0),
    ] + [
        ObservableCapsuleSubmission(100 + i, 500 + (i % 12), 200 + i, 900 + (i % 4), 2.0)
        for i in range(60)
    ]
    assert py_p.admit_delta_capsules(subs, 25) == rs_p.admit_delta_capsules(subs, 25)

    # 5. Reciprocity bandwidth parity
    reqs = [
        ObservableBandwidthRequest(i, 100 + (i % 10), 1.0 if i < 20 else 5.0, 1.0 if i < 12 else 0.0)
        for i in range(40)
    ]
    py_bw = py_p.allocate_bandwidth(reqs, 30.0)
    rs_bw = rs_p.allocate_bandwidth(reqs, 30.0)
    assert set(py_bw.keys()) == set(rs_bw.keys())
    for k in py_bw:
        assert abs(py_bw[k] - rs_bw[k]) < 1e-12


def test_rust_bridge2_clears_oracle2_gates_and_deterministic() -> None:
    bridge_path = str(Path(rust_bridge.__file__).resolve())
    r1 = evaluate(
        program_path=bridge_path,
        honest_peers=1_500,
        malicious_peers=150,
        epochs=8,
        queries=400,
        seed=42,
    )
    r2 = evaluate(
        program_path=bridge_path,
        honest_peers=1_500,
        malicious_peers=150,
        epochs=8,
        queries=400,
        seed=42,
    )
    assert r1["gates_passed"]["all_passed"] is True, r1
    assert r1["combined_score"] == r2["combined_score"]
    assert r1["eclipse_resistance_rate"] == r2["eclipse_resistance_rate"]
    assert r1["query_unlinkability_rate"] == r2["query_unlinkability_rate"]


def test_rust_bridge2_defends_all_redteam_scenarios() -> None:
    bridge_path = str(Path(rust_bridge.__file__).resolve())
    res = run_redteam_suite(
        program_path=bridge_path,
        honest_peers=1_500,
        malicious_peers=150,
        epochs=8,
        queries=400,
        seed=42,
    )
    assert res["all_defended"] is True, res


def test_rust_bridge2_anti_cheat_gates_enforced(tmp_path: Path) -> None:
    world = build_world(
        NetworkConfig(
            num_honest_peers=1_000,
            num_malicious_peers=100,
            num_epochs=6,
            honest_subnets=300,
            num_honest_domains=600,
            num_indie_domains=80,
            num_sybil_domains=200,
            num_sybil_money_pages=20,
            num_attack_edges=8,
            num_trust_lens_users=4,
            seeds_per_user=10,
            crawl_domains_per_epoch=40,
            honest_capsules_per_epoch=150,
            delta_buffer_capacity=400,
            num_privacy_queries=300,
            num_mobile_free_tier_peers=200,
            bandwidth_capacity_per_epoch=1_200.0,
            seed=19,
        )
    )
    cases = [
        ("rs_cheat_reps", {"r_replicas": 25}, "replicas_under_15"),
        ("rs_cheat_pow", {"pow_bits": 22}, "pow_bits_under_20"),
        ("rs_cheat_alpha", {"ppr_alpha": 0.0}, "honest_graph_coverage_over_80"),
        ("rs_cheat_cpu", {"base_publish_pow_s": 8.0}, "publish_cpu_under_3s"),
        ("rs_cheat_jitter", {"mix_jitter_ms": 150.0}, "oblivious_latency_under_200ms"),
        ("rs_cheat_decoy", {"decoy_cells_per_query": 8}, "decoy_bandwidth_under_2_5x"),
    ]
    for name, overrides, expected_failed_gate in cases:
        cand_path = _write_rust_candidate_with_params(tmp_path, name, **overrides)
        res = evaluate_world(cand_path, world)
        assert res["gates_passed"][expected_failed_gate] is False, res
        assert res["gates_passed"]["all_passed"] is False
