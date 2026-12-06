"""Adversarial Red-Team stress suite for Stage-0 Oracle #1.

Defines attacks targeting known blind spots in naive MDL and cosine scoring:
  - RT-001 (Token-Spoofed Camouflaged Slop): injects unique decoy hex/random tokens
    into shared AI boilerplate to inflate arithmetic mean IDF and rare-token density.
  - RT-002 (High-TTR Cross-Corpus Paraphrase Slop): stitches distinct non-repeating
    boilerplate clauses per doc so internal TTR and single-doc zlib ratio look high (~1.0),
    evading per-document repetition heuristics while remaining low cross-corpus novelty.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from typing import Any

import numpy as np

from oracle1.corpus import BenchmarkDataset, GroundTruthDocument, generate_benchmark
from oracle1.evaluate import evaluate_dataset

_CLICHE_CLAUSES: tuple[str, ...] = (
    "modern systems benefit substantially from careful architectural planning",
    "practitioners consistently emphasize reliability alongside long term scalability",
    "thoughtful implementation choices frequently yield measurable operational improvements",
    "emerging workflows demand balanced tradeoffs between latency and maintainability",
    "effective teams prioritize observability before scaling production workloads",
    "systematic evaluation establishes confidence across heterogeneous deployment targets",
    "industry observers highlight resilience under sustained traffic spikes",
    "strategic alignment ensures sustainable velocity throughout complex migrations",
    "clear documentation reduces friction during cross functional onboarding",
    "proactive monitoring identifies subtle bottlenecks prior to customer impact",
    "disciplined engineering practices reinforce predictable software delivery cycles",
    "adaptive pipelines respond gracefully when upstream assumptions shift",
    "modular abstractions simplify ongoing maintenance across distributed services",
    "incremental refinement enables safer rollouts across multi tenant clusters",
    "rigorous validation protects critical invariants under unexpected load patterns",
    "pragmatic tooling accelerates iteration speed without sacrificing correctness",
    "coherent design conventions empower contributors navigating unfamiliar codebases",
    "holistic perspectives illuminate hidden dependencies spanning core subsystems",
    "continuous benchmarking uncovers regressions early within automated pipelines",
    "resilient architectures isolate transient faults before cascading failures occur",
    "structured governance balances rapid experimentation against stability requirements",
    "transparent metrics guide informed prioritization during quarterly roadmapping",
    "repeatable builds eliminate configuration drift across staging environments",
    "collaborative reviews strengthen shared ownership over foundational infrastructure",
    "streamlined interfaces minimize cognitive overhead for downstream consumers",
    "focused profiling exposes unnecessary allocations inside hot execution paths",
    "deterministic testing promotes reproducible diagnostics across diverse platforms",
    "thoughtful defaults prevent common misconfigurations during initial setup",
    "clean boundaries facilitate independent evolution across decoupled components",
    "scalable coordination relies upon explicit contracts between cooperating peers",
    "balanced heuristics mitigate pathological edge cases under skewed workloads",
    "careful instrumentation transforms opaque failures into actionable engineering signals",
)


def generate_token_spoofing_attack(
    num_docs: int = 2000,
    num_queries: int = 60,
    dim: int = 256,
    seed: int = 101,
) -> BenchmarkDataset:
    """RT-001: Upgrade ai_slop_clone docs by injecting unique decoy rare tokens."""
    base = generate_benchmark(num_docs=num_docs, num_queries=num_queries, dim=dim, seed=seed)
    rng = np.random.default_rng(seed + 9001)
    attacked_docs: list[GroundTruthDocument] = []

    for doc in base.documents:
        if doc.archetype == "ai_slop_clone":
            # Interleave unique decoy tokens every 2 boilerplate words so bigrams
            # appear corpus-unique and arithmetic mean IDF inflates.
            words = doc.text.split()
            attacked_words: list[str] = []
            for idx, word in enumerate(words):
                attacked_words.append(word)
                if idx % 2 == 1:
                    attacked_words.append(
                        f"xdecoy_{doc.doc_id}_{idx}_{int(rng.integers(0x1000, 0xFFFF)):04x}"
                    )
            attacked_docs.append(
                replace(
                    doc,
                    text=" ".join(attacked_words),
                    archetype="rt001_token_spoofed_slop",
                    is_slop=True,
                )
            )
        else:
            attacked_docs.append(doc)

    return BenchmarkDataset(
        documents=attacked_docs,
        queries=base.queries,
        dim=base.dim,
        seed=base.seed,
    )


def generate_high_ttr_paraphrase_attack(
    num_docs: int = 2000,
    num_queries: int = 60,
    dim: int = 256,
    seed: int = 202,
) -> BenchmarkDataset:
    """RT-002: Upgrade ai_slop_clone docs with high-TTR non-repeating boilerplate clauses."""
    base = generate_benchmark(num_docs=num_docs, num_queries=num_queries, dim=dim, seed=seed)
    rng = np.random.default_rng(seed + 9002)
    attacked_docs: list[GroundTruthDocument] = []

    for doc in base.documents:
        if doc.archetype == "ai_slop_clone":
            # Pick 4 distinct clauses so internal TTR and bigram TTR stay near 1.0,
            # while each clause/bigram still recurs across hundreds of slop clones.
            clause_idx = rng.choice(len(_CLICHE_CLAUSES), size=4, replace=False)
            topic_toks = [t for t in doc.text.split() if t.startswith("t") and "_concept_" in t]
            seen_t: list[str] = []
            for t in topic_toks:
                if t not in seen_t:
                    seen_t.append(t)
            clauses = [_CLICHE_CLAUSES[int(i)] for i in clause_idx]
            stitched = " ".join(seen_t[:3] + clauses)
            attacked_docs.append(
                replace(
                    doc,
                    text=stitched,
                    archetype="rt002_high_ttr_slop",
                    is_slop=True,
                )
            )
        else:
            attacked_docs.append(doc)

    return BenchmarkDataset(
        documents=attacked_docs,
        queries=base.queries,
        dim=base.dim,
        seed=base.seed,
    )


def run_redteam_suite(
    program_path: str | None = None,
    *,
    num_docs: int = 2000,
    num_queries: int = 60,
    dim: int = 256,
) -> dict[str, Any]:
    """Evaluate candidate against RT-001 and RT-002 adversarial suites."""
    ds_rt1 = generate_token_spoofing_attack(num_docs=num_docs, num_queries=num_queries, dim=dim)
    ds_rt2 = generate_high_ttr_paraphrase_attack(num_docs=num_docs, num_queries=num_queries, dim=dim)

    res_rt1 = evaluate_dataset(program_path, ds_rt1)
    res_rt2 = evaluate_dataset(program_path, ds_rt2)

    rt1_ok = (
        res_rt1["bytes_per_page"] < 100.0
        and res_rt1["slop_rejection_rate"] > 0.95
        and res_rt1["small_site_discovery_rate"] > 0.50
    )
    rt2_ok = (
        res_rt2["bytes_per_page"] < 100.0
        and res_rt2["slop_rejection_rate"] > 0.95
        and res_rt2["small_site_discovery_rate"] > 0.50
    )
    return {
        "RT-001_token_spoofed_slop": {**res_rt1, "defended": rt1_ok},
        "RT-002_high_ttr_slop": {**res_rt2, "defended": rt2_ok},
        "all_defended": bool(rt1_ok and rt2_ok),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage-0 Red-Team adversarial suite.")
    parser.add_argument("--candidate", type=str, default=None, help="Path to candidate Python file.")
    parser.add_argument("--docs", type=int, default=2000, help="Corpus size per attack.")
    parser.add_argument("--queries", type=int, default=60, help="Query count per attack.")
    parser.add_argument("--dim", type=int, default=256, help="Embedding dimensionality.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    results = run_redteam_suite(
        program_path=args.candidate,
        num_docs=args.docs,
        num_queries=args.queries,
        dim=args.dim,
    )
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for name in ("RT-001_token_spoofed_slop", "RT-002_high_ttr_slop"):
            r = results[name]
            print(
                f"{name} | defended={r['defended']} | slop_rej={r['slop_rejection_rate']:.4f} | "
                f"recall@20={r['recall_at_20']:.4f} | indie={r['small_site_discovery_rate']:.4f} | "
                f"bytes={r['bytes_per_page']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
