"""Offline verification & exact parity tests for `crates/meridian-crawl` FFI bridge."""

from __future__ import annotations

import numpy as np

from oracle3.evaluate import evaluate as py_evaluate
from oracle3.rust_bridge import evaluate_rust_crawl, fit_orthogonal_procrustes_rust


def test_rust_bfs_exact_state_and_transition_parity_with_python_oracle3() -> None:
    py_res = py_evaluate(trials=50, steps=25, seed=42)
    rs_res = evaluate_rust_crawl(trials=50, seed=42, pow_bits=12)

    assert py_res["gates_passed"]["all_passed"] is True
    assert rs_res["gates_passed"]["all_passed"] is True

    assert rs_res["total_states_explored"] == py_res["total_states_explored"] == 67_035
    assert (
        rs_res["total_transitions_explored"]
        == py_res["total_transitions_explored"]
        == 343_987
    )
    for py_m, rs_m in zip(py_res["model_checking"], rs_res["model_checking"]):
        assert rs_m["machine_name"] == py_m["machine_name"]
        assert rs_m["states_explored"] == py_m["states_explored"]
        assert rs_m["transitions_explored"] == py_m["transitions_explored"]
        assert rs_m["all_passed"] is True


def test_rust_newton_schulz_procrustes_matches_numpy_svd() -> None:
    rng = np.random.default_rng(77)
    num_anchors = 1_500
    dim = 256

    src = rng.normal(0.0, 1.0, size=(num_anchors, dim))
    src /= np.maximum(np.linalg.norm(src, axis=1, keepdims=True), 1e-12)

    q, r = np.linalg.qr(rng.normal(0.0, 1.0, size=(dim, dim)))
    diag = np.sign(np.diag(r))
    diag[diag == 0.0] = 1.0
    rot = q * diag[None, :]

    tgt = src @ rot + rng.normal(0.0, 0.01, size=(num_anchors, dim))
    tgt /= np.maximum(np.linalg.norm(tgt, axis=1, keepdims=True), 1e-12)

    u_mat, _, vt_mat = np.linalg.svd(src.T @ tgt, full_matrices=False)
    w_numpy = u_mat @ vt_mat
    w_rust, ortho_err = fit_orthogonal_procrustes_rust(src, tgt)

    assert ortho_err < 1e-5, ortho_err
    max_diff = float(np.max(np.abs(w_rust - w_numpy)))
    assert max_diff < 1e-4, max_diff


def test_rust_crawl_gates_deterministic() -> None:
    r1 = evaluate_rust_crawl(trials=100, seed=42, pow_bits=14)
    r2 = evaluate_rust_crawl(trials=100, seed=42, pow_bits=14)

    assert r1["gates_passed"]["all_passed"] is True
    assert r1["total_states_explored"] == r2["total_states_explored"]
    assert r1["total_transitions_explored"] == r2["total_transitions_explored"]
    assert r1["chaos_fuzzers"] == r2["chaos_fuzzers"]
    assert r1["vec2vec_numerical_bridge"] == r2["vec2vec_numerical_bridge"]
    assert r1["capsule_roundtrip"] == r2["capsule_roundtrip"]
