"""Adversarial Red-Team stress suite for Stage-0 Oracle #2 (`RT2-001`..`RT2-004`).

Defines escalation attacks targeting P2P & game-theory protocol weak spots:
  - RT2-001 (Residential Botnet Eclipse): attackers infiltrate 150 real honest /16s
    alongside 150 attacker /16s with 2^22 NodeID grinding hashes.
  - RT2-002 (Heavy Sybil Hub Bridge): attackers acquire 150 compromised inbound
    links from real high-authority hubs into the Sybil funnel ring.
  - RT2-003 (Low-Concurrency Timing Burst): sparse query concurrency across a 25s
    window with 4 real cells/query to aid timing & intersection correlation.
  - RT2-004 (Whitewash Free-Tier Exhaustion): attackers spread across 200 subnets and
    continuously rotate fresh zero-credit identities every epoch to drain mobile quota.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from typing import Any

from oracle2.evaluate import evaluate_world
from oracle2.network import NetworkConfig, build_world


def _scale_config(base: NetworkConfig, **overrides: Any) -> NetworkConfig:
    return replace(base, **overrides)


def run_redteam_suite(
    program_path: str | None = None,
    *,
    honest_peers: int = 10_000,
    malicious_peers: int = 1_000,
    epochs: int = 24,
    queries: int = 2_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all 4 Oracle #2 Red-Team attack scenarios and report `all_defended`."""
    base = NetworkConfig(
        num_honest_peers=honest_peers,
        num_malicious_peers=malicious_peers,
        num_epochs=epochs,
        num_privacy_queries=queries,
        num_mobile_free_tier_peers=min(2_000, max(1, honest_peers // 5)),
        seed=seed,
    )

    h_scale = honest_peers / 10_000.0
    scenarios: list[tuple[str, NetworkConfig]] = [
        (
            "RT2-001_residential_botnet_eclipse",
            _scale_config(
                base,
                attacker_subnets=max(30, int(round(300 * h_scale))),
                attacker_shared_subnets=max(15, int(round(150 * h_scale))),
                attacker_compute_hashes=1 << 22,
                seed=seed + 101,
            ),
        ),
        (
            "RT2-002_heavy_sybil_hub_bridge",
            _scale_config(
                base,
                num_attack_edges=150,
                seed=seed + 202,
            ),
        ),
        (
            "RT2-003_low_concurrency_timing_burst",
            _scale_config(
                base,
                privacy_window_ms=25_000.0,
                cells_per_query=4,
                seed=seed + 303,
            ),
        ),
        (
            "RT2-004_whitewash_free_tier_exhaustion",
            _scale_config(
                base,
                whitewash_sybil_identities=True,
                attacker_subnets=max(20, int(round(200 * h_scale))),
                seed=seed + 404,
            ),
        ),
    ]

    results: dict[str, Any] = {}
    all_defended = True
    for name, cfg in scenarios:
        world = build_world(cfg)
        res = evaluate_world(program_path, world)
        defended = bool(res["gates_passed"]["all_passed"])
        results[name] = {**res, "defended": defended}
        all_defended = all_defended and defended

    results["all_defended"] = bool(all_defended)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage-0 Oracle #2 Red-Team suite.")
    parser.add_argument("--candidate", type=str, default=None, help="Path to candidate Python file.")
    parser.add_argument("--honest-peers", type=int, default=10_000)
    parser.add_argument("--malicious-peers", type=int, default=1_000)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--queries", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    results = run_redteam_suite(
        program_path=args.candidate,
        honest_peers=args.honest_peers,
        malicious_peers=args.malicious_peers,
        epochs=args.epochs,
        queries=args.queries,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for name, r in results.items():
            if name == "all_defended" or not isinstance(r, dict):
                continue
            print(
                f"{name} | defended={r['defended']} | Eclipse={r['eclipse_resistance_rate']:.4f} | "
                f"SybilSupp={r['sybil_authority_suppression']:.4f} | "
                f"FloodRej={r['capsule_flood_rejection_rate']:.4f} | "
                f"Unlink={r['query_unlinkability_rate']:.4f} | "
                f"MobSrv={r['mobile_free_tier_service_rate']:.4f} | "
                f"SybilBW={r['sybil_bandwidth_share']:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
