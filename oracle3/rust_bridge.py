"""Python ctypes FFI bridge wrapping `crates/meridian-crawl` (`libmeridian_crawl.so`) for Oracle #3."""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from oracle3.evaluate import verify_tla_specs_parity


def _cdylib_filename(crate_name: str) -> str:
    plat = sys.platform.lower()
    if plat.startswith("darwin"):
        return f"lib{crate_name}.dylib"
    if plat.startswith("win") or plat.startswith("cygwin"):
        return f"{crate_name}.dll"
    return f"lib{crate_name}.so"


_REPO_ROOT = Path(__file__).resolve().parent.parent
_LIB_CANDIDATES = (
    _REPO_ROOT / "target" / "release" / _cdylib_filename("meridian_crawl"),
    _REPO_ROOT / "target" / "debug" / _cdylib_filename("meridian_crawl"),
)


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u64 = ctypes.c_uint64
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_usize = ctypes.c_size_t
    c_i32 = ctypes.c_int32
    c_f64_p = ctypes.POINTER(ctypes.c_double)

    lib.meridian_crawl_bfs_verify_all.argtypes = [c_u64_p, c_u64_p, c_u8_p, c_f64_p]
    lib.meridian_crawl_bfs_verify_all.restype = c_i32

    lib.meridian_crawl_fuzz_lsm.argtypes = [
        c_usize,
        c_usize,
        c_usize,
        c_u64,
        c_u64_p,
        c_u64_p,
    ]
    lib.meridian_crawl_fuzz_lsm.restype = c_i32

    lib.meridian_crawl_fuzz_leases.argtypes = [
        c_usize,
        c_usize,
        c_usize,
        c_usize,
        c_i32,
        c_i32,
        c_i32,
        c_u64,
        c_u64_p,
        c_u64_p,
    ]
    lib.meridian_crawl_fuzz_leases.restype = c_i32

    lib.meridian_crawl_fuzz_attestation.argtypes = [
        c_usize,
        c_usize,
        c_u64,
        c_u64_p,
        c_u64_p,
    ]
    lib.meridian_crawl_fuzz_attestation.restype = c_i32

    lib.meridian_crawl_fit_procrustes.argtypes = [
        c_f64_p,
        c_f64_p,
        c_usize,
        c_usize,
        c_f64_p,
        c_f64_p,
    ]
    lib.meridian_crawl_fit_procrustes.restype = c_i32

    lib.meridian_crawl_verify_vec2vec.argtypes = [
        c_usize,
        c_usize,
        c_usize,
        c_u64,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_u8_p,
    ]
    lib.meridian_crawl_verify_vec2vec.restype = c_i32

    lib.meridian_crawl_capsule_roundtrip_check.argtypes = [
        ctypes.c_uint8,
        ctypes.POINTER(c_usize),
        c_u64_p,
        c_u8_p,
    ]
    lib.meridian_crawl_capsule_roundtrip_check.restype = c_i32


def _load_library() -> ctypes.CDLL:
    for path in _LIB_CANDIDATES:
        if path.is_file():
            lib = ctypes.CDLL(str(path))
            _configure_signatures(lib)
            return lib
    raise FileNotFoundError(
        "Compiled Rust library `libmeridian_crawl.so` not found. "
        "Run `cargo build --release --workspace` from repo root."
    )


_LIB = _load_library()
_MACHINE_NAMES = ("CrawlLease", "Attestation", "LsmCompaction", "Vec2VecBridge")


def fit_orthogonal_procrustes_rust(
    anchors_src: np.ndarray,
    anchors_tgt: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute closest orthogonal matrix `W` via pure-Rust Newton-Schulz Procrustes."""
    src = np.ascontiguousarray(anchors_src, dtype=np.float64)
    tgt = np.ascontiguousarray(anchors_tgt, dtype=np.float64)
    if src.ndim != 2 or tgt.shape != src.shape:
        raise ValueError(f"Expected matching 2D matrices, got {src.shape} vs {tgt.shape}")
    num_anchors, dim = src.shape
    out_w = np.empty((dim, dim), dtype=np.float64)
    out_err = ctypes.c_double(0.0)

    rc = _LIB.meridian_crawl_fit_procrustes(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tgt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        num_anchors,
        dim,
        out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(out_err),
    )
    if rc != 0:
        raise RuntimeError(f"meridian_crawl_fit_procrustes failed ({rc})")
    return out_w, float(out_err.value)


def evaluate_rust_crawl(
    *,
    trials: int = 200,
    seed: int = 42,
    pow_bits: int = 16,
) -> dict[str, Any]:
    """Run all Oracle #3 formal BFS, chaos, Procrustes, capsule, and TLA+ checks via Rust."""
    t0 = time.perf_counter()

    out_states = np.empty(4, dtype=np.uint64)
    out_trans = np.empty(4, dtype=np.uint64)
    out_passed = np.empty(4, dtype=np.uint8)
    out_ms = np.empty(4, dtype=np.float64)
    rc = _LIB.meridian_crawl_bfs_verify_all(
        out_states.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        out_trans.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        out_passed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_ms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"meridian_crawl_bfs_verify_all failed ({rc})")

    mc_rows = [
        {
            "machine_name": _MACHINE_NAMES[i],
            "states_explored": int(out_states[i]),
            "transitions_explored": int(out_trans[i]),
            "all_passed": bool(out_passed[i]),
            "elapsed_ms": round(float(out_ms[i]), 3),
        }
        for i in range(4)
    ]

    lsm_steps = ctypes.c_uint64(0)
    lsm_fails = ctypes.c_uint64(0)
    if _LIB.meridian_crawl_fuzz_lsm(
        trials, 50, 20, seed, ctypes.byref(lsm_steps), ctypes.byref(lsm_fails)
    ) != 0:
        raise RuntimeError("meridian_crawl_fuzz_lsm failed")

    lease_steps = ctypes.c_uint64(0)
    lease_fails = ctypes.c_uint64(0)
    if _LIB.meridian_crawl_fuzz_leases(
        trials, 40, 10, 3, 3, 2, 2, seed, ctypes.byref(lease_steps), ctypes.byref(lease_fails)
    ) != 0:
        raise RuntimeError("meridian_crawl_fuzz_leases failed")

    att_steps = ctypes.c_uint64(0)
    att_fails = ctypes.c_uint64(0)
    if _LIB.meridian_crawl_fuzz_attestation(
        trials, 40, seed, ctypes.byref(att_steps), ctypes.byref(att_fails)
    ) != 0:
        raise RuntimeError("meridian_crawl_fuzz_attestation failed")

    one_cos = ctypes.c_double(0.0)
    three_cos = ctypes.c_double(0.0)
    ortho_err = ctypes.c_double(0.0)
    vec_ok = ctypes.c_uint8(0)
    if _LIB.meridian_crawl_verify_vec2vec(
        256,
        1_500,
        500,
        seed,
        ctypes.byref(one_cos),
        ctypes.byref(three_cos),
        ctypes.byref(ortho_err),
        ctypes.byref(vec_ok),
    ) != 0:
        raise RuntimeError("meridian_crawl_verify_vec2vec failed")

    wire_bytes = ctypes.c_size_t(0)
    hashes_tried = ctypes.c_uint64(0)
    cap_ok = ctypes.c_uint8(0)
    if _LIB.meridian_crawl_capsule_roundtrip_check(
        int(pow_bits),
        ctypes.byref(wire_bytes),
        ctypes.byref(hashes_tried),
        ctypes.byref(cap_ok),
    ) != 0:
        raise RuntimeError("meridian_crawl_capsule_roundtrip_check failed")

    tla_res = verify_tla_specs_parity()
    eval_ms = (time.perf_counter() - t0) * 1000.0

    bfs_all_ok = all(r["all_passed"] for r in mc_rows)
    fuzz_all_ok = int(lsm_fails.value) == 0 and int(lease_fails.value) == 0 and int(att_fails.value) == 0
    gates_passed = {
        "bfs_all_verified": bfs_all_ok,
        "lsm_fuzzer_passed": int(lsm_fails.value) == 0,
        "lease_fuzzer_passed": int(lease_fails.value) == 0,
        "attestation_fuzzer_passed": int(att_fails.value) == 0,
        "vec2vec_numerical_bridge_passed": bool(vec_ok.value),
        "capsule_mwi1_roundtrip_passed": bool(cap_ok.value),
        "tla_specs_in_sync": bool(tla_res["all_synced"]),
    }
    gates_passed["all_passed"] = bool(bfs_all_ok and fuzz_all_ok and all(gates_passed.values()))

    return {
        "mode": "rust_meridian_crawl",
        "model_checking": mc_rows,
        "total_states_explored": int(np.sum(out_states)),
        "total_transitions_explored": int(np.sum(out_trans)),
        "chaos_fuzzers": {
            "trials": trials,
            "lsm_steps": int(lsm_steps.value),
            "lsm_failures": int(lsm_fails.value),
            "lease_steps": int(lease_steps.value),
            "lease_failures": int(lease_fails.value),
            "attestation_steps": int(att_steps.value),
            "attestation_failures": int(att_fails.value),
        },
        "vec2vec_numerical_bridge": {
            "dim": 256,
            "one_hop_mean_cosine": round(float(one_cos.value), 4),
            "three_hop_uncalibrated_cosine": round(float(three_cos.value), 4),
            "max_ortho_error": float(ortho_err.value),
            "passed": bool(vec_ok.value),
        },
        "capsule_roundtrip": {
            "pow_bits": pow_bits,
            "wire_bytes": int(wire_bytes.value),
            "hashes_tried": int(hashes_tried.value),
            "valid": bool(cap_ok.value),
        },
        "tla_specs_parity": tla_res,
        "eval_ms": round(eval_ms, 2),
        "gates_passed": gates_passed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Rust meridian-crawl via Oracle #3 gates.")
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pow-bits", type=int, default=16)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    res = evaluate_rust_crawl(trials=args.trials, seed=args.seed, pow_bits=args.pow_bits)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"Rust meridian-crawl | states={res['total_states_explored']} "
            f"trans={res['total_transitions_explored']} | "
            f"Vec2VecCos={res['vec2vec_numerical_bridge']['one_hop_mean_cosine']} | "
            f"all_passed={res['gates_passed']['all_passed']} ({res['eval_ms']:.1f}ms)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
