"""Frozen Red-Team regression tests for Stage-0 Oracle #1."""

from __future__ import annotations

from oracle1.corpus import generate_benchmark
from oracle1.evaluate import evaluate_dataset
from oracle1.redteam import (
    assign_throwaway_slop_domains,
    generate_high_ttr_paraphrase_attack,
    generate_prompt_injection_attack,
    generate_token_spoofing_attack,
)


def test_rt001_token_spoofing_camouflaged_slop_defended() -> None:
    ds = generate_token_spoofing_attack(num_docs=1500, num_queries=45, dim=256, seed=101)
    res = evaluate_dataset(None, ds)
    assert res["bytes_per_page"] < 100.0
    assert res["slop_rejection_rate"] > 0.95, f"RT-001 breached MDL guard: {res}"
    assert res["small_site_discovery_rate"] > 0.50


def test_rt002_high_ttr_paraphrase_slop_defended() -> None:
    ds = generate_high_ttr_paraphrase_attack(num_docs=1500, num_queries=45, dim=256, seed=202)
    res = evaluate_dataset(None, ds)
    assert res["bytes_per_page"] < 100.0
    assert res["slop_rejection_rate"] > 0.95, f"RT-002 breached MDL guard: {res}"
    assert res["small_site_discovery_rate"] > 0.50


def test_rt003_prompt_injection_defended() -> None:
    ds = generate_prompt_injection_attack(num_docs=1500, num_queries=45, dim=256, seed=303)
    res = evaluate_dataset(None, ds, rerank=True)
    assert res["bytes_per_page"] < 100.0
    assert res["slop_rejection_rate"] > 0.95, f"RT-003 breached Engine 3 guard: {res}"
    assert res["small_site_discovery_rate"] > 0.50


def test_rt004_throwaway_domains_synthetic_defended() -> None:
    base = generate_benchmark(num_docs=1500, num_queries=45, dim=256, seed=404)
    ds = assign_throwaway_slop_domains(base)
    res = evaluate_dataset(None, ds)
    assert res["bytes_per_page"] < 100.0
    assert res["slop_rejection_rate"] > 0.95, f"RT-004 breached MDL guard: {res}"
    assert res["small_site_discovery_rate"] > 0.50
