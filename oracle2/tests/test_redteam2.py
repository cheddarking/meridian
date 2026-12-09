"""Frozen Red-Team regression tests for Stage-0 Oracle #2 (`RT2-001`..`RT2-004`)."""

from __future__ import annotations

from oracle2.evaluate import evaluate_world
from oracle2.network import NetworkConfig, build_world


def _small_world(**overrides: object):
    params: dict[str, object] = {
        "num_honest_peers": 1_500,
        "num_malicious_peers": 150,
        "num_epochs": 8,
        "honest_subnets": 400,
        "attacker_subnets": 15,
        "num_honest_domains": 800,
        "num_indie_domains": 100,
        "num_sybil_domains": 250,
        "num_sybil_money_pages": 25,
        "num_attack_edges": 10,
        "num_trust_lens_users": 4,
        "seeds_per_user": 12,
        "crawl_domains_per_epoch": 50,
        "honest_capsules_per_epoch": 200,
        "delta_buffer_capacity": 500,
        "attacker_cpu_seconds_per_epoch": 600.0,
        "num_privacy_queries": 400,
        "num_mobile_free_tier_peers": 300,
        "bandwidth_capacity_per_epoch": 1_800.0,
    }
    params.update(overrides)
    return build_world(NetworkConfig(**params))  # type: ignore[arg-type]


def test_rt2_001_residential_botnet_eclipse_defended() -> None:
    world = _small_world(
        attacker_subnets=45,
        attacker_shared_subnets=22,
        attacker_compute_hashes=1 << 22,
        seed=101,
    )
    res = evaluate_world(None, world)
    assert res["gates_passed"]["eclipse_resistance_over_95"] is True, res
    assert res["gates_passed"]["all_passed"] is True, res


def test_rt2_002_heavy_sybil_hub_bridge_defended() -> None:
    world = _small_world(num_attack_edges=60, seed=202)
    res = evaluate_world(None, world)
    assert res["gates_passed"]["sybil_suppression_over_95"] is True, res
    assert res["gates_passed"]["all_passed"] is True, res


def test_rt2_003_low_concurrency_timing_burst_defended() -> None:
    world = _small_world(privacy_window_ms=25_000.0, cells_per_query=4, seed=303)
    res = evaluate_world(None, world)
    assert res["gates_passed"]["query_unlinkability_over_95"] is True, res
    assert res["gates_passed"]["oblivious_latency_under_200ms"] is True, res
    assert res["gates_passed"]["all_passed"] is True, res


def test_rt2_004_whitewash_free_tier_exhaustion_defended() -> None:
    world = _small_world(
        whitewash_sybil_identities=True,
        attacker_subnets=30,
        seed=404,
    )
    res = evaluate_world(None, world)
    assert res["gates_passed"]["mobile_free_tier_service_over_90"] is True, res
    assert res["gates_passed"]["sybil_bandwidth_under_15"] is True, res
    assert res["gates_passed"]["all_passed"] is True, res
