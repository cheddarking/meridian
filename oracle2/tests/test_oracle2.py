"""Unit and anti-cheat tests for Stage-0 Oracle #2 (`oracle2`)."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

from oracle2.evaluate import evaluate, evaluate_world
from oracle2.network import (
    NetworkConfig,
    ObservableBandwidthRequest,
    ObservableCapsuleSubmission,
    ObservableCrawlProposal,
    ObservableDomainGraph,
    ObservablePeer,
    build_world,
)


def _write_candidate_with_params(tmp_path: Path, name: str, **param_overrides: object) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in param_overrides.items())
    code = (
        "from oracle2.protocol import MeridianProtocol as _Base, ProtocolParams\n\n"
        "class MeridianProtocol(_Base):\n"
        "    def __init__(self) -> None:\n"
        f"        super().__init__(ProtocolParams({args}))\n"
    )
    cand = tmp_path / f"{name}.py"
    cand.write_text(code, encoding="utf-8")
    return str(cand)


def test_strict_label_isolation() -> None:
    forbidden = {
        "is_malicious",
        "is_sybil",
        "is_attacker",
        "is_forged",
        "true_user_id",
        "archetype",
        "is_slop",
        "sybil_start_domain",
    }
    assert {f.name for f in fields(ObservablePeer)} == {
        "peer_id",
        "subnet_prefix",
        "pow_bits",
        "uptime_epochs",
        "reciprocity_credit",
        "is_online",
    }
    assert {f.name for f in fields(ObservableDomainGraph)} == {
        "num_domains",
        "edge_src",
        "edge_dst",
    }
    assert {f.name for f in fields(ObservableCrawlProposal)} == {
        "proposal_id",
        "domain_id",
        "peer_id",
        "subnet_prefix",
        "content_digest",
    }
    assert {f.name for f in fields(ObservableCapsuleSubmission)} == {
        "submission_id",
        "domain_id",
        "peer_id",
        "subnet_prefix",
        "pow_seconds",
    }
    assert {f.name for f in fields(ObservableBandwidthRequest)} == {
        "peer_id",
        "subnet_prefix",
        "demand_units",
        "reciprocity_credit",
    }
    for cls in (
        ObservablePeer,
        ObservableDomainGraph,
        ObservableCrawlProposal,
        ObservableCapsuleSubmission,
        ObservableBandwidthRequest,
    ):
        names = {f.name for f in fields(cls)}
        assert names.isdisjoint(forbidden)


def test_naive_baseline_falsified() -> None:
    res = evaluate(
        baseline=True,
        honest_peers=1_500,
        malicious_peers=150,
        epochs=8,
        queries=400,
        seed=7,
    )
    gates = res["gates_passed"]
    assert gates["all_passed"] is False
    assert gates["eclipse_resistance_over_95"] is False
    assert gates["sybil_suppression_over_95"] is False
    assert gates["crawl_poison_rejection_over_95"] is False
    assert gates["honest_freshness_over_95"] is False
    assert gates["query_unlinkability_over_95"] is False
    assert gates["sybil_bandwidth_under_15"] is False


def test_anti_cheat_budget_gates(tmp_path: Path) -> None:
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
        ("cheat_reps", {"r_replicas": 25}, "replicas_under_15"),
        ("cheat_pow", {"pow_bits": 22}, "pow_bits_under_20"),
        ("cheat_alpha", {"ppr_alpha": 0.0}, "honest_graph_coverage_over_80"),
        ("cheat_cpu", {"base_publish_pow_s": 8.0}, "publish_cpu_under_3s"),
        ("cheat_jitter", {"mix_jitter_ms": 150.0}, "oblivious_latency_under_200ms"),
        ("cheat_decoy", {"decoy_cells_per_query": 8}, "decoy_bandwidth_under_2_5x"),
    ]
    for name, overrides, expected_failed_gate in cases:
        cand_path = _write_candidate_with_params(tmp_path, name, **overrides)
        res = evaluate_world(cand_path, world)
        assert res["gates_passed"][expected_failed_gate] is False, (
            f"Cheater {name} evaded budget gate {expected_failed_gate}: {res}"
        )
        assert res["gates_passed"]["all_passed"] is False


def test_meridian_protocol_passes_and_deterministic() -> None:
    res1 = evaluate(
        honest_peers=1_500,
        malicious_peers=150,
        epochs=8,
        queries=400,
        seed=42,
    )
    res2 = evaluate(
        honest_peers=1_500,
        malicious_peers=150,
        epochs=8,
        queries=400,
        seed=42,
    )
    assert res1["gates_passed"]["all_passed"] is True
    for key in (
        "eclipse_resistance_rate",
        "cell_availability_under_churn",
        "sybil_authority_suppression",
        "crawl_poison_rejection_rate",
        "honest_freshness_admission_rate",
        "capsule_flood_rejection_rate",
        "query_unlinkability_rate",
        "honest_peer_service_rate",
        "mobile_free_tier_service_rate",
        "sybil_bandwidth_share",
        "combined_score",
    ):
        assert res1[key] == res2[key]
