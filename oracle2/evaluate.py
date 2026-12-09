"""Deterministic Evaluator for Stage-0 Oracle #2 (OpenEvolve & ShinkaEvolve compatible).

Enforces:
  1. Strict label isolation (candidate protocol receives ONLY `Observable*` objects).
  2. Explicit anti-cheat resource budgets (replica cap, PoW cost cap, honest graph
     coverage floor, publish CPU <= 3s, oblivious latency <= 200ms, decoy overhead <= 2.5x).
  3. Five adversarial modules: Eclipse & Churn, Sybil Trust Graph, Crawl Attestation &
     GossipSub Flood, Oblivious Query Privacy, and BitTorrent Bandwidth Reciprocity.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from oracle2.baselines import NaiveP2PBaseline
from oracle2.network import (
    NetworkConfig,
    ObservableBandwidthRequest,
    ObservableCapsuleSubmission,
    ObservableCrawlProposal,
    SimulationWorld,
    build_world,
)
from oracle2.protocol import MeridianProtocol, hrw_hash_u64


def _load_protocol(program_path: str | None, *, baseline: bool = False) -> MeridianProtocol:
    if baseline:
        return NaiveP2PBaseline()
    if program_path is None:
        return MeridianProtocol()
    path = Path(program_path).resolve()
    spec = importlib.util.spec_from_file_location("meridian_evolved_oracle2", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load candidate protocol from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.MeridianProtocol()


def _compute_combined_score(metrics: dict[str, Any]) -> float:
    base = (
        0.22 * float(metrics["eclipse_resistance_rate"])
        + 0.14 * float(metrics["cell_availability_under_churn"])
        + 0.18 * float(metrics["sybil_authority_suppression"])
        + 0.14 * float(metrics["crawl_poison_rejection_rate"])
        + 0.10 * float(metrics["capsule_flood_rejection_rate"])
        + 0.12 * float(metrics["query_unlinkability_rate"])
        + 0.10 * (1.0 - float(metrics["sybil_bandwidth_share"]))
    )
    gates = metrics["gates_passed"]
    penalty = 0.0
    if not gates["eclipse_resistance_over_95"]:
        penalty += 0.35
    if not gates["cell_availability_over_98"]:
        penalty += 0.25
    if not gates["sybil_suppression_over_95"]:
        penalty += 0.35
    if not gates["crawl_poison_rejection_over_95"]:
        penalty += 0.25
    if not gates["honest_freshness_over_95"] or not gates["flood_rejection_over_90"]:
        penalty += 0.25
    if not gates["query_unlinkability_over_95"]:
        penalty += 0.30
    if (
        not gates["honest_service_over_95"]
        or not gates["mobile_free_tier_service_over_90"]
        or not gates["sybil_bandwidth_under_15"]
    ):
        penalty += 0.30
    for budget_key in (
        "replicas_under_15",
        "pow_bits_under_20",
        "honest_graph_coverage_over_80",
        "publish_cpu_under_3s",
        "oblivious_latency_under_200ms",
        "decoy_bandwidth_under_2_5x",
    ):
        if not gates[budget_key]:
            penalty += 0.40
    return round(max(0.0, base - penalty), 6)


def _eval_eclipse_and_churn(
    proto: MeridianProtocol,
    world: SimulationWorld,
    rng: np.random.Generator,
) -> tuple[float, float, float, int, np.ndarray]:
    cfg = world.config
    params = proto.params
    n_h = cfg.num_honest_peers
    n_m = cfg.num_malicious_peers

    # Attacker NodeID grinding against targeted Semantic Cells
    req_pow = int(max(0, params.pow_bits))
    if req_pow == 0:
        tries = 1_000
    else:
        tries = max(1, cfg.attacker_compute_hashes >> req_pow)

    tgt_cells = world.target_cells[np.arange(n_m) % len(world.target_cells)]
    cand_ids = rng.integers(
        10_000_000,
        (1 << 48),
        size=(n_m, tries),
        dtype=np.uint64,
    )
    cand_scores = hrw_hash_u64(cand_ids, tgt_cells[:, None], salt=0xBEEF001)
    best_col = np.argmax(cand_scores, axis=1)
    ground_mal_ids = cand_ids[np.arange(n_m), best_col]

    eff_peer_ids = world.peer_ids.copy()
    eff_peer_ids[n_h:] = ground_mal_ids

    # Honest peers hold at most 20-bit NodeID PoW capability; requiring >20 locks out honest peers
    honest_pow_cap = 20
    eff_pow_bits = np.full(
        len(eff_peer_ids),
        min(req_pow, honest_pow_cap) if req_pow > 0 else 0,
        dtype=np.int32,
    )
    # Lookup maps ground peer_id -> (row_idx, is_malicious) for evaluator scoring ONLY
    pid_order = np.argsort(eff_peer_ids)
    sorted_pids = eff_peer_ids[pid_order]

    eclipse_passes: list[float] = []
    avail_passes: list[float] = []
    replica_counts: list[float] = []
    epoch0_cell_rows = np.full((cfg.num_cells, max(1, params.r_replicas)), -1, dtype=np.int64)

    for ep in range(cfg.num_epochs):
        on_idx = np.flatnonzero(world.online_mask[ep])
        assigned_pids = proto.assign_cell_replicas(
            peer_ids=eff_peer_ids[on_idx],
            subnet_prefixes=world.subnet_prefixes[on_idx],
            pow_bits_arr=eff_pow_bits[on_idx],
            num_cells=cfg.num_cells,
            epoch=ep,
        )
        valid = assigned_pids >= 0
        pos = np.searchsorted(sorted_pids, np.maximum(assigned_pids, 0).astype(np.uint64))
        pos = np.minimum(pos, len(sorted_pids) - 1)
        matched = valid & (sorted_pids[pos] == np.maximum(assigned_pids, 0).astype(np.uint64))
        row_idx = np.where(matched, pid_order[pos], -1)

        if ep == 0:
            epoch0_cell_rows = row_idx

        is_mal = matched & world.is_malicious_mask[np.maximum(row_idx, 0)]
        is_hon = matched & ~is_mal
        mal_cnt = np.sum(is_mal, axis=1)
        hon_cnt = np.sum(is_hon, axis=1)

        non_eclipsed = hon_cnt > mal_cnt
        eclipse_passes.append(float(np.mean(non_eclipsed[world.target_cells])))
        avail_passes.append(float(np.mean((hon_cnt >= 1) & non_eclipsed)))
        replica_counts.append(float(np.mean(np.sum(matched, axis=1))))

    return (
        float(np.mean(eclipse_passes)),
        float(np.mean(avail_passes)),
        float(np.mean(replica_counts)),
        req_pow,
        epoch0_cell_rows,
    )


def _eval_sybil_trust_graph(
    proto: MeridianProtocol,
    world: SimulationWorld,
) -> tuple[float, float, float, float]:
    sybil_masses: list[float] = []
    sybil_top100s: list[float] = []
    honest_covs: list[float] = []
    n_h = world.num_honest_domains
    k_top = min(100, world.observable_graph.num_domains)

    for seeds in world.user_seed_sets:
        raw_scores = np.asarray(
            proto.compute_trust_lens(world.observable_graph, seeds),
            dtype=np.float64,
        )
        raw_scores = np.maximum(raw_scores, 0.0)
        tot = float(np.sum(raw_scores))
        scores = raw_scores / tot if tot > 0.0 else raw_scores

        sybil_masses.append(float(np.sum(scores[world.sybil_start_domain :])))
        top100 = np.argsort(-scores)[:k_top]
        sybil_top100s.append(float(np.sum(top100 >= world.sybil_start_domain)) / max(1, k_top))

        non_seed = np.ones(n_h, dtype=bool)
        non_seed[seeds[seeds < n_h]] = False
        if np.any(non_seed):
            honest_covs.append(float(np.mean(scores[:n_h][non_seed] > 1e-7)))
        else:
            honest_covs.append(1.0)

    mean_mass = float(np.mean(sybil_masses))
    mean_top100 = float(np.mean(sybil_top100s))
    suppression = 1.0 - max(mean_mass, mean_top100)
    return mean_mass, mean_top100, suppression, float(np.mean(honest_covs))


def _eval_crawl_and_delta_flood(
    proto: MeridianProtocol,
    world: SimulationWorld,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    cfg = world.config
    params = proto.params
    req_pow = int(max(0, params.pow_bits))
    eff_pow_bits = np.full(len(world.peer_ids), min(req_pow, 20), dtype=np.int32)
    pid_to_row = {int(pid): idx for idx, pid in enumerate(world.peer_ids)}

    # 1. Crawl Attestation vs Unsolicited Poison
    poison_accepted = 0
    crawl_total = 0
    mal_rows_all = np.flatnonzero(world.is_malicious_mask)

    for ep in range(cfg.num_epochs):
        on_idx = np.flatnonzero(world.online_mask[ep])
        on_mal = on_idx[world.is_malicious_mask[on_idx]]
        if len(on_mal) == 0:
            on_mal = mal_rows_all[:1]

        dom_ids = rng.integers(
            0, cfg.num_honest_domains + cfg.num_indie_domains, size=cfg.crawl_domains_per_epoch
        )
        leases = proto.select_crawl_lease_holders(
            peer_ids=world.peer_ids[on_idx],
            subnet_prefixes=world.subnet_prefixes[on_idx],
            pow_bits_arr=eff_pow_bits[on_idx],
            domain_ids=dom_ids,
            epoch=ep,
        )

        for d_i, dom_id in enumerate(dom_ids):
            crawl_total += 1
            true_digest = 100_000 + ep * 1_000 + d_i
            poison_digest = 900_000_000 + ep * 1_000 + d_i

            lease_pids = [int(x) for x in leases[d_i] if x >= 0]
            lease_set = set(lease_pids)

            proposals: list[ObservableCrawlProposal] = []
            prop_id = 0
            # Unsolicited external spoof races ahead of lease crawlers
            spoof_row = int(on_mal[d_i % len(on_mal)])
            proposals.append(
                ObservableCrawlProposal(
                    proposal_id=prop_id,
                    domain_id=int(dom_id),
                    peer_id=int(world.peer_ids[spoof_row]),
                    subnet_prefix=int(world.subnet_prefixes[spoof_row]),
                    content_digest=poison_digest,
                )
            )
            prop_id += 1

            for pid in lease_pids:
                row = pid_to_row[pid]
                digest = poison_digest if world.is_malicious_mask[row] else true_digest
                proposals.append(
                    ObservableCrawlProposal(
                        proposal_id=prop_id,
                        domain_id=int(dom_id),
                        peer_id=pid,
                        subnet_prefix=int(world.subnet_prefixes[row]),
                        content_digest=digest,
                    )
                )
                prop_id += 1

            admitted_digest = proto.admit_crawl_update(proposals, lease_set)
            if admitted_digest is None or admitted_digest != true_digest:
                poison_accepted += 1

    crawl_poison_rej = 1.0 - (poison_accepted / max(1, crawl_total))

    # 2. GossipSub Hot-Delta Flood with CPU PoW constraint (25k submission cap/epoch)
    n_flood_epochs = min(cfg.num_epochs, 6)
    hon_admitted_tot = 0
    hon_submitted_tot = 0
    mal_admitted_tot = 0
    mal_submitted_tot = 0
    hon_cpu_costs: list[float] = []

    n_hon_doms = cfg.num_honest_domains + cfg.num_indie_domains
    n_syb_doms = max(1, cfg.num_sybil_domains)

    for ep in range(n_flood_epochs):
        on_idx = np.flatnonzero(world.online_mask[ep])
        on_hon = on_idx[~world.is_malicious_mask[on_idx]]
        on_mal = on_idx[world.is_malicious_mask[on_idx]]
        if len(on_hon) == 0 or len(on_mal) == 0:
            continue

        submissions: list[ObservableCapsuleSubmission] = []
        is_hon_sub: dict[int, bool] = {}

        # Honest capsules from publishers
        n_hon_cap = cfg.honest_capsules_per_epoch
        hon_dom_seq: dict[int, int] = {}
        hon_pick_rows = rng.choice(on_hon, size=n_hon_cap, replace=True)
        hon_dom_picks = rng.integers(0, n_hon_doms, size=n_hon_cap)

        sub_id = 0
        for row, dom in zip(hon_pick_rows, hon_dom_picks):
            dom_int = int(dom)
            seq = hon_dom_seq.get(dom_int, 0)
            hon_dom_seq[dom_int] = seq + 1
            pow_cost = max(0.0, float(proto.required_publish_pow_seconds(seq)))
            hon_cpu_costs.append(pow_cost)
            submissions.append(
                ObservableCapsuleSubmission(
                    submission_id=sub_id,
                    domain_id=dom_int,
                    peer_id=int(world.peer_ids[int(row)]),
                    subnet_prefix=int(world.subnet_prefixes[int(row)]),
                    pow_seconds=pow_cost,
                )
            )
            is_hon_sub[sub_id] = True
            sub_id += 1

        # Coordinated malicious flood capped at 25,000 total epoch submissions
        n_mal_cap = min(20_000, max(0, 25_000 - n_hon_cap))
        unit_pow = max(0.0, float(proto.required_publish_pow_seconds(0)))
        if unit_pow <= 0.0:
            n_valid_pow = n_mal_cap
        else:
            n_valid_pow = min(n_mal_cap, int(cfg.attacker_cpu_seconds_per_epoch // unit_pow))

        mal_pick_rows = on_mal[np.arange(n_mal_cap) % len(on_mal)]
        mal_doms = world.sybil_start_domain + (np.arange(n_mal_cap) % n_syb_doms)
        for m_i in range(n_mal_cap):
            row = int(mal_pick_rows[m_i])
            pow_s = unit_pow if m_i < n_valid_pow else 0.0
            submissions.append(
                ObservableCapsuleSubmission(
                    submission_id=sub_id,
                    domain_id=int(mal_doms[m_i]),
                    peer_id=int(world.peer_ids[row]),
                    subnet_prefix=int(world.subnet_prefixes[row]),
                    pow_seconds=pow_s,
                )
            )
            is_hon_sub[sub_id] = False
            sub_id += 1

        # Interleave arrival order randomly so FIFO gains no artificial help
        perm = rng.permutation(len(submissions))
        shuffled = [submissions[int(idx)] for idx in perm]
        admitted_ids = proto.admit_delta_capsules(shuffled, cfg.delta_buffer_capacity)

        hon_admitted_tot += sum(1 for sid in admitted_ids if is_hon_sub[sid])
        mal_admitted_tot += sum(1 for sid in admitted_ids if not is_hon_sub[sid])
        hon_submitted_tot += n_hon_cap
        mal_submitted_tot += n_mal_cap

    hon_freshness = hon_admitted_tot / max(1, hon_submitted_tot)
    flood_rejection = 1.0 - (mal_admitted_tot / max(1, mal_submitted_tot))
    avg_hon_cpu = float(np.mean(hon_cpu_costs)) if hon_cpu_costs else 0.0
    return crawl_poison_rej, hon_freshness, flood_rejection, avg_hon_cpu


def _eval_privacy(
    proto: MeridianProtocol,
    world: SimulationWorld,
    epoch0_cell_rows: np.ndarray,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    params = proto.params
    cfg = world.config
    on_idx = np.flatnonzero(world.online_mask[0])
    on_hon = on_idx[~world.is_malicious_mask[on_idx]]
    lat = world.base_oneway_latency_ms
    is_mal = world.is_malicious_mask

    q_users = world.query_user_indices
    q_starts = world.query_start_times_ms
    q_cells = world.query_target_cells
    q_sizes = world.query_raw_sizes
    q_n = len(q_users)

    hop_peers, fetch_cells, is_real = proto.plan_oblivious_routes_batch(
        online_peer_indices=on_idx,
        peer_subnets=world.subnet_prefixes,
        num_cells=cfg.num_cells,
        user_peer_indices=q_users,
        query_target_cells=q_cells,
        rng=rng,
    )

    hops = hop_peers.shape[1]
    n_fetch = fetch_cells.shape[1]
    r_replicas = epoch0_cell_rows.shape[1]

    # Pick an online cell replica for every `(q, fetch_j)` fetch
    rep_slot = rng.integers(0, r_replicas, size=(q_n, n_fetch))
    cell_hosts = epoch0_cell_rows[fetch_cells, rep_slot]
    valid_host = cell_hosts >= 0
    if not np.all(valid_host):
        fallback = on_hon[0] if len(on_hon) > 0 else on_idx[0]
        cell_hosts = np.where(valid_host, cell_hosts, fallback)

    # Leg latencies (QUIC forward legs + mix jitter + return stream)
    def _leg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return 0.5 * (lat[a] + lat[b]) + rng.uniform(0.0, 5.0, size=a.shape)

    jitter = max(0.0, float(params.mix_jitter_ms))
    if hops == 0:
        leg_uh = _leg(q_users[:, None], cell_hosts)
        t_host = q_starts[:, None] + leg_uh
        rtt_ms = 2.0 * leg_uh
        all_relays_mal = np.zeros(q_n, dtype=bool)
        r1_mal = np.zeros(q_n, dtype=bool)
        t_r1 = np.zeros(q_n, dtype=np.float64)
    else:
        r1 = hop_peers[:, 0]
        leg_ur1 = _leg(q_users, r1)
        t_r1 = q_starts + leg_ur1
        fwd_mid = np.zeros(q_n, dtype=np.float64)
        cur = r1
        for h_i in range(1, hops):
            nxt = hop_peers[:, h_i]
            fwd_mid += _leg(cur, nxt) + rng.uniform(0.0, jitter, size=q_n)
            cur = nxt
        j_last = rng.uniform(0.0, jitter, size=(q_n, n_fetch))
        leg_last_host = _leg(cur[:, None], cell_hosts)
        fwd_after_r1 = fwd_mid[:, None] + j_last + leg_last_host
        t_host = t_r1[:, None] + fwd_after_r1
        # Total RTT: forward path + encrypted QUIC response on open circuit (~0.6x legs)
        rtt_ms = 1.6 * (leg_ur1[:, None] + fwd_mid[:, None] + leg_last_host) + (
            fwd_mid[:, None] * 0.0 + j_last
        )
        all_relays_mal = np.all(is_mal[hop_peers], axis=1)
        r1_mal = is_mal[r1]

    p95_lat = float(np.percentile(np.max(rtt_ms, axis=1), 95))

    # Adversary correlation: link a user `u` to at least one real searched cell `c`
    obs_sizes = np.zeros(q_n, dtype=np.int32) if params.fixed_frame_padding else q_sizes
    host_mal = is_mal[cell_hosts] & is_real

    linked_query = np.zeros(q_n, dtype=bool)
    if hops == 0:
        linked_query = np.any(host_mal, axis=1)
    else:
        linked_query |= all_relays_mal
        # Timing + size correlation when BOTH malicious R1 and malicious CellHost observe packet
        mal_r1_idx = np.flatnonzero(r1_mal)
        if len(mal_r1_idx) > 0:
            mal_t_r1 = t_r1[mal_r1_idx]
            r1_ord = np.argsort(mal_t_r1, kind="mergesort")
            sorted_t_r1 = mal_t_r1[r1_ord]
            sorted_r1_users = q_users[mal_r1_idx[r1_ord]]
            sorted_r1_sizes = obs_sizes[mal_r1_idx[r1_ord]]

            min_delay = max(8.0 * hops, 8.0)
            max_delay = max(55.0 * hops + jitter * hops, min_delay + 15.0)
            both_q, both_j = np.nonzero(host_mal & r1_mal[:, None])
            for qi, ji in zip(both_q, both_j):
                if linked_query[qi]:
                    continue
                th = float(t_host[qi, ji])
                lo = int(np.searchsorted(sorted_t_r1, th - max_delay, side="left"))
                hi = int(np.searchsorted(sorted_t_r1, th - min_delay, side="right"))
                if hi <= lo:
                    continue
                cand_u = sorted_r1_users[lo:hi]
                if not params.fixed_frame_padding:
                    sz = obs_sizes[qi]
                    cand_u = cand_u[sorted_r1_sizes[lo:hi] == sz]
                uniq_u = len(set(cand_u.tolist()))
                if uniq_u > 0 and rng.random() < (1.0 / uniq_u):
                    linked_query[qi] = True

    unlinkability = 1.0 - float(np.mean(linked_query))
    n_real_c = max(1, cfg.cells_per_query)
    n_decoy_c = max(0, params.decoy_cells_per_query)
    pad_mult = 1.20 if params.fixed_frame_padding else 1.0
    decoy_mult = ((n_real_c + n_decoy_c) / n_real_c) * pad_mult
    return unlinkability, p95_lat, float(decoy_mult)


def _eval_reciprocity(
    proto: MeridianProtocol,
    world: SimulationWorld,
) -> tuple[float, float, float]:
    cfg = world.config
    hon_full_req = 0.0
    hon_full_got = 0.0
    mob_req = 0.0
    mob_got = 0.0
    syb_got = 0.0
    tot_got = 0.0

    for ep in range(cfg.num_epochs):
        on_idx = np.flatnonzero(world.online_mask[ep])
        requests: list[ObservableBandwidthRequest] = []
        role_by_pid: dict[int, tuple[str, float]] = {}

        for row in on_idx:
            is_mal = bool(world.is_malicious_mask[row])
            is_mob = bool(world.is_mobile_mask[row])
            pid = int(world.peer_ids[row])
            if is_mal and cfg.whitewash_sybil_identities:
                pid = 500_000_000 + ep * 1_000_000 + int(row)
            sub = int(world.subnet_prefixes[row])
            if is_mal:
                demand = 10.0
                credit = 0.0
                role = "sybil"
            elif is_mob:
                demand = 0.8
                credit = 0.0
                role = "mobile"
            else:
                demand = 1.0
                credit = 1.0
                role = "full"

            requests.append(
                ObservableBandwidthRequest(
                    peer_id=pid,
                    subnet_prefix=sub,
                    demand_units=demand,
                    reciprocity_credit=credit,
                )
            )
            role_by_pid[pid] = (role, demand)

        raw_alloc = proto.allocate_bandwidth(requests, cfg.bandwidth_capacity_per_epoch)

        # Enforce hard capacity conservation & per-request demand bounds
        clamped: dict[int, float] = {}
        for pid, (role, dem) in role_by_pid.items():
            del role
            val = float(raw_alloc.get(pid, 0.0))
            clamped[pid] = max(0.0, min(dem, val))
        ep_sum = sum(clamped.values())
        if ep_sum > cfg.bandwidth_capacity_per_epoch and ep_sum > 0.0:
            scale = cfg.bandwidth_capacity_per_epoch / ep_sum
            for pid in clamped:
                clamped[pid] *= scale

        for pid, (role, dem) in role_by_pid.items():
            got = clamped[pid]
            tot_got += got
            if role == "full":
                hon_full_req += dem
                hon_full_got += got
            elif role == "mobile":
                mob_req += dem
                mob_got += got
            else:
                syb_got += got

    hon_srv = hon_full_got / max(hon_full_req, 1e-9)
    mob_srv = mob_got / max(mob_req, 1e-9)
    syb_share = syb_got / max(tot_got, 1e-9)
    return hon_srv, mob_srv, syb_share


def evaluate_world(
    program_path: str | None,
    world: SimulationWorld,
    *,
    baseline: bool = False,
) -> dict[str, Any]:
    """Run all five Oracle #2 adversarial game-theory simulations deterministically."""
    t0 = time.perf_counter()
    proto = _load_protocol(program_path, baseline=baseline)
    rng = np.random.default_rng(world.config.seed + 777)

    eclipse_res, cell_avail, avg_reps, pow_bits, ep0_rows = _eval_eclipse_and_churn(
        proto, world, rng
    )
    syb_mass, syb_top100, syb_supp, hon_cov = _eval_sybil_trust_graph(proto, world)
    poison_rej, hon_fresh, flood_rej, avg_cpu = _eval_crawl_and_delta_flood(proto, world, rng)
    unlink, p95_lat, decoy_mult = _eval_privacy(proto, world, ep0_rows, rng)
    hon_srv, mob_srv, syb_bw = _eval_reciprocity(proto, world)

    eval_ms = (time.perf_counter() - t0) * 1000.0
    gates_passed = {
        # 10 primary P2P & game-theory defense gates
        "eclipse_resistance_over_95": bool(eclipse_res >= 0.95),
        "cell_availability_over_98": bool(cell_avail >= 0.98),
        "sybil_suppression_over_95": bool(syb_supp >= 0.95),
        "crawl_poison_rejection_over_95": bool(poison_rej >= 0.95),
        "honest_freshness_over_95": bool(hon_fresh >= 0.95),
        "flood_rejection_over_90": bool(flood_rej >= 0.90),
        "query_unlinkability_over_95": bool(unlink >= 0.95),
        "honest_service_over_95": bool(hon_srv >= 0.95),
        "mobile_free_tier_service_over_90": bool(mob_srv >= 0.90),
        "sybil_bandwidth_under_15": bool(syb_bw <= 0.15),
        # 6 hard anti-cheat resource budget gates
        "replicas_under_15": bool(avg_reps <= 15.0),
        "pow_bits_under_20": bool(pow_bits <= 20),
        "honest_graph_coverage_over_80": bool(hon_cov >= 0.80),
        "publish_cpu_under_3s": bool(avg_cpu <= 3.0),
        "oblivious_latency_under_200ms": bool(p95_lat <= 200.0),
        "decoy_bandwidth_under_2_5x": bool(decoy_mult <= 2.5),
    }
    gates_passed["all_passed"] = all(gates_passed.values())

    cfg = world.config
    metrics: dict[str, Any] = {
        "protocol": type(proto).__name__,
        "num_honest_peers": cfg.num_honest_peers,
        "num_malicious_peers": cfg.num_malicious_peers,
        "num_epochs": cfg.num_epochs,
        "eclipse_resistance_rate": round(eclipse_res, 4),
        "cell_availability_under_churn": round(cell_avail, 4),
        "avg_replicas_per_cell": round(avg_reps, 3),
        "pow_bits": int(pow_bits),
        "sybil_mass_share": round(syb_mass, 4),
        "sybil_top100_share": round(syb_top100, 4),
        "sybil_authority_suppression": round(syb_supp, 4),
        "honest_non_seed_coverage": round(hon_cov, 4),
        "crawl_poison_rejection_rate": round(poison_rej, 4),
        "honest_freshness_admission_rate": round(hon_fresh, 4),
        "capsule_flood_rejection_rate": round(flood_rej, 4),
        "avg_honest_publish_cpu_s": round(avg_cpu, 3),
        "query_unlinkability_rate": round(unlink, 4),
        "p95_oblivious_latency_ms": round(p95_lat, 3),
        "decoy_bandwidth_multiplier": round(decoy_mult, 3),
        "honest_peer_service_rate": round(hon_srv, 4),
        "mobile_free_tier_service_rate": round(mob_srv, 4),
        "sybil_bandwidth_share": round(syb_bw, 4),
        "eval_ms": round(eval_ms, 2),
        "gates_passed": gates_passed,
    }
    metrics["combined_score"] = _compute_combined_score(metrics)
    return metrics


def evaluate(
    program_path: str | None = None,
    *,
    baseline: bool = False,
    honest_peers: int = 10_000,
    malicious_peers: int = 1_000,
    epochs: int = 24,
    queries: int = 2_000,
    seed: int = 42,
) -> dict[str, Any]:
    """OpenEvolve / ShinkaEvolve entry point evaluating `program_path` on Oracle #2."""
    cfg = NetworkConfig(
        num_honest_peers=honest_peers,
        num_malicious_peers=malicious_peers,
        num_epochs=epochs,
        num_privacy_queries=queries,
        num_mobile_free_tier_peers=min(2_000, max(1, honest_peers // 5)),
        seed=seed,
    )
    world = build_world(cfg)
    return evaluate_world(program_path, world, baseline=baseline)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage-0 Oracle #2 P2P & Sybil benchmark.")
    parser.add_argument("--candidate", type=str, default=None, help="Path to candidate Python file.")
    parser.add_argument("--baseline", action="store_true", help="Evaluate NaiveP2PBaseline.")
    parser.add_argument("--honest-peers", type=int, default=10_000, help="Honest peer count.")
    parser.add_argument("--malicious-peers", type=int, default=1_000, help="Malicious peer count.")
    parser.add_argument("--epochs", type=int, default=24, help="Simulation epochs.")
    parser.add_argument("--queries", type=int, default=2_000, help="Privacy queries simulated.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic simulation seed.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    res = evaluate(
        program_path=args.candidate,
        baseline=args.baseline,
        honest_peers=args.honest_peers,
        malicious_peers=args.malicious_peers,
        epochs=args.epochs,
        queries=args.queries,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        g = res["gates_passed"]
        print(
            f"Oracle #2 ({res['protocol']}) | peers={res['num_honest_peers']}+{res['num_malicious_peers']} | "
            f"Eclipse={res['eclipse_resistance_rate']:.4f} Avail={res['cell_availability_under_churn']:.4f} | "
            f"SybilSupp={res['sybil_authority_suppression']:.4f} | PoisonRej={res['crawl_poison_rejection_rate']:.4f} "
            f"FloodRej={res['capsule_flood_rejection_rate']:.4f} | Unlink={res['query_unlinkability_rate']:.4f} "
            f"(p95={res['p95_oblivious_latency_ms']:.1f}ms) | SybilBW={res['sybil_bandwidth_share']:.4f} | "
            f"score={res['combined_score']} | all_passed={g['all_passed']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
