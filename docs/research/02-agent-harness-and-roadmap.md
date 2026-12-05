# Agent Harness Architecture & Falsification Roadmap

## 1. Why Single Agents and Naive Swarms Both Fail Here

Building Meridian combines two fundamentally different kinds of difficulty: **algorithmic invention** (compression layouts, anti-slop information-gain estimators, Sybil-resistant ranking) and **distributed systems engineering** (QUIC P2P routing, SIMD vector kernels, cryptographic verification).

- **Why a Single Agent Hits Hard Limits:** A single long-running agent preserves unified architectural taste—essential for clean protocol design—but cannot simultaneously run thousands of empirical quantization/routing ablations, adversarially stress-test protocols across 10,000 simulated Sybil peers, and build production Rust networking, SIMD storage, and ML pipelines without severe context degradation and blind spots.
- **Why a Naive Generalist Swarm Fails at Invention:** Spawning 10 generalist coding agents onto a shared message board without a mechanical ground-truth verifier causes **consensus mediocrity**. Agents debate interfaces and converge on plausible-sounding compromises while leaving fatal mathematical, bandwidth, or game-theoretic flaws undetected.

### The Breakthrough Pattern: Asymmetric Generator–Verifier–Evolution

Recent breakthroughs in automated mathematical proof and algorithm discovery—such as **AlphaProof**, **AlphaEvolve / FunSearch**, OpenAI’s proof-search/verification loops, and Anthropic’s long-horizon verified harnesses—share one decisive mechanism:

> **The breakthrough did not come from "more agents chatting." It came from an *Asymmetric Generator–Verifier–Evolution Loop* anchored to an incorruptible, deterministic oracle.**

- In formal theorem proving, **Lean 4** acts as an unforgiving binary judge: an agent cannot talk or persuade its way past a failed type-check.
- In **AlphaEvolve / FunSearch**, an automated benchmark and correctness verifier scores candidate algorithms and populates a **MAP-Elites / Quality-Diversity archive**, enabling mutator agents to evolve novel algorithms across hundreds of empirical generations.

Meridian therefore separates development into **two distinct agentic harnesses run in sequence**:
1. **Phase A — Oracle-First Evolutionary & Red-Team Research Harness** (to invent and falsify the core algorithms).
2. **Phase B — Spec-Driven Software Factory** (to compile frozen, proven algorithms into production crates).

---

## 2. Phase A: Oracle-First Evolutionary & Red-Team Research Harness

Before writing production P2P networking or browser UIs, Phase A builds **three deterministic, unforgiving Oracles** that score every algorithmic candidate mechanically.

### 2.1 The Three Deterministic Oracles

1. **Oracle 1 — Compression & Retrieval Oracle:**
   - **Fixed Benchmark Corpus:** 10M pages (5M real documents drawn from Common Crawl, Wikipedia, arXiv, and independent personal sites + **5M injected synthetic AI-slop, keyword-stuffed, and SEO-paraphrase pages**).
   - **Pareto Scoring Vector:** Every candidate encoder/quantizer/ranker is automatically measured on:
     $$\big(\text{bytes/page},\ \text{Recall@20},\ \text{nDCG@10},\ \text{Slop-Rejection Rate},\ \text{Small-Site Discovery Rate},\ \text{Query Latency}\big)$$

2. **Oracle 2 — Adversarial P2P & Sybil Game-Theory Simulator:**
   - Discrete-event network simulator modeling **10,000 honest peers + 1,000 coordinated malicious peers**.
   - Injects realistic peer churn, Eclipse attacks on Semantic Cells, adversarial vector-stuffing SEO campaigns, Sybil link-farm rings, and relay correlation timing attacks.

3. **Oracle 3 — Formal Protocol Checker:**
   - `Quint` / `TLA+` state-machine specifications paired with property-based fault injection (`proptest`).
   - Verifies safety and liveness invariants for $k=3$ Rendezvous crawl leases, 2-of-3 / zkTLS attestations, LSM delta compaction, and rolling multi-epoch `Vec2Vec` projection bridges.

### 2.2 The Co-Evolution Loop

```text
  ┌──────────────────────────┐        Candidate Algorithm        ┌──────────────────────────┐
  │   Inventor / Mutator     │ ───────────────────────────────▶  │  Deterministic Oracles   │
  │   Agents (High-Reason)   │                                   │  (Corpus / Sim / TLA+)   │
  └──────────────────────────┘                                   └──────────────────────────┘
               ▲                                                              │
               │                                                  Pareto Score & Failures
     Surviving Champions                                                      ▼
  ┌──────────────────────────┐        Permanent Regression       ┌──────────────────────────┐
  │    MAP-Elites Archive    │ ◀─────────── Tests ────────────── │    Red-Team Adversary    │
  │  (Quality-Diversity Grid)│                                   │    Agents (GAN Loop)     │
  └──────────────────────────┘                                   └──────────────────────────┘
```

- **Inventor / Mutator Agents:** Propose and mutate concrete implementations of:
  - Cell-Residual RaBitQ + IDF-Gated Ribbon/Golomb hybrid record layouts
  - MDL Conditional-Surprisal anti-slop estimators
  - Two-Channel Track A / Track B fusion formulas and Semantic-Cell split/merge policies
- **Dedicated Red-Team / Adversary Agents (GAN Co-Evolution):** Their *sole* objective is to break the current champion—e.g., optimize adversarial text to hijack Track B cold-start discovery, construct Sybil subgraphs that fool local EigenTrust, or de-anonymize 2-hop oblivious queries. **Whenever the Red Team breaks a champion, that exploit is permanently frozen into the Oracle regression suite.**
- **MAP-Elites Quality-Diversity Archive:** Maintains diverse Pareto-optimal champions across niches (e.g., an ultra-compact ~50 B/page profile alongside an ultra-high-recall ~150 B/page profile), preventing premature collapse onto a single local optimum.

---

## 3. Phase B: Spec-Driven Software Factory

Only after Phase A algorithms beat centralized baselines on all three Oracles does the workflow shift to a **Spec-Driven Software Factory** with strict ownership boundaries:

- **1 Chief Architect / Coordinator:** Owns unified architectural coherence, frozen RFC specifications, and binary wire formats (protocols are *never* designed by committee).
- **Isolated Specialist Worker Agents:** Each worker operates in an isolated workspace/branch owning a dedicated, contract-tested crate:

| Crate / Module | Responsibility | Primary Verification Gate |
| :--- | :--- | :--- |
| `meridian-compress` | SIMD RaBitQ residuals, Ribbon/Golomb rare-token filters, BVGraph storage, MDL surprisal scorer (Rust) | Oracle 1 byte/recall/throughput benchmarks |
| `meridian-net` | QUIC / libp2p Semantic Cell DHT, GossipSub hot-delta ring buffer, 2-hop oblivious onion relay | Oracle 2 simulator + latency/privacy invariants |
| `meridian-crawl` | `/.well-known/webindex` capsule parser/emitter, Hashcash micro-PoW, Rendezvous lease scheduler, zkTLS / quorum verifier | Oracle 3 `Quint`/`TLA+` + `proptest` chaos suite |
| `meridian-rank` | Local Personalized PageRank, composable Trust Lenses, Track A/B fusion, local ONNX / `llama.cpp` epistemic reranker | Oracle 1 nDCG, small-site lift & prompt-injection tests |
| `meridian-eval` | Continuous chaos testing, Red-Team regression CI, automated Pareto tracking | Blocks any merge regressing Oracle thresholds |

No worker agent self-certifies completion; every merge is gated strictly by automated Oracle CI.

---

## 4. Stage-0: 4-Week Falsification Sprint

Rather than boiling the ocean with P2P sockets and frontends on Day 1, Meridian validates its riskiest scientific hypotheses first on a single machine in a bounded **Stage-0 Falsification Sprint**.

### Stage-0 Execution Sequence

1. **Week 1 — Benchmark & Oracle Construction:**
   - Assemble the fixed 10M-page benchmark dataset (5M real Common Crawl + Wikipedia + arXiv/IndieWeb pages; 5M synthetic AI-slop / SEO-clone adversaries) and labeled query set including zero-backlink "hidden gem" targets.
   - Build the automated deterministic evaluator computing exact bytes/page, `Recall@20`, `nDCG@10`, slop rejection, and cold-start surfacing metrics.
2. **Week 2 — Compression & Quantization Loop:**
   - Implement baseline Cell-Residual RaBitQ + IDF-Gated Ribbon/Golomb packing and run evolutionary ablations over residual bit-widths, cell counts, and rare-token thresholds.
3. **Week 3 — Track B MDL Surprisal & Red-Team Attacks:**
   - Implement Track A (local Trust Graph) + Track B (zero-authority MDL Conditional Surprisal) + local AI reranking over fetched pages.
   - Unleash Red-Team agents to attempt vector-stuffing, AI-paraphrase evasion, and Track B hijacking; patch until regression suite holds.
4. **Week 4 — End-to-End Single-Node Verification:**
   - Evaluate full pipeline on a single workstation/laptop against the hard falsification gates below.

### Stage-0 Hard Falsification Gates

| Metric | Stage-0 Target | Purpose |
| :--- | :---: | :--- |
| **Index Storage Footprint** | **`< 100 bytes / page`** *(target ~82 B)* | Proves global web index fits P2P swarm & single 4 TB NVMe budgets |
| **Retrieval Quality** | **`> 90% Recall@20`** | Proves Semantic Cell + rare-token Ribbon avoids dense/inverted blind spots |
| **AI-Slop Suppression** | **`> 95%` rejection** of synthetic clones | Proves MDL Conditional Surprisal defeats LLM SEO floods without central gatekeepers |
| **Small-Site Cold-Start Lift** | **Genuine surfacing of 0-backlink originals** | Proves Track B + local AI reranker breaks the Matthew Effect in practice |

If Stage 0 misses these targets, the compression/surprisal primitives are revised inside Phase A before a single line of distributed P2P networking is written. Once Stage 0 clears all four gates, Phase B's Software Factory proceeds on empirically proven foundations.
