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

Meridian therefore separates development into **two distinct agentic harnesses run in sequence**, backed by a hybrid **build-vs-reuse stack**:
1. **Phase A — Oracle-First Evolutionary & Red-Team Research Harness** (to invent and falsify the core algorithms).
2. **Phase B — Spec-Driven Software Factory** (to compile frozen, proven algorithms into production crates).

---

## 2. Build vs. Reuse: The Four-Layer Harness Stack

Building a general-purpose agent meta-harness from scratch is a distraction from falsifying Meridian’s core science. Meridian adopts a **reuse-the-engines, borrow-Cogentic’s-pattern, custom-build-the-Oracles** split:

| Meridian Layer | Job | Strategy | Concrete Stack |
| :--- | :--- | :--- | :--- |
| **1. Empirical Algorithm Discovery** *(Stage-0 compression, Cell-Residual RaBitQ, Ribbon filters, MDL anti-slop scoring, Track A/B fusion)* | Mutate real code against millisecond numeric Pareto metrics | **100% Reuse** | **ShinkaEvolve** *(Sakana AI — high sample efficiency, novelty rejection, bandit LLM ensemble)* or **OpenEvolve** *(MAP-Elites + island populations)* |
| **2. Theoretical Proofs, Protocol Design & Red-Teaming** *(Sybil bounds, incentive equilibria, adversarial SEO, cross-epoch memory)* | Explore competing hypotheses, attack them, never repeat dead ends | **Borrow Cogentic’s pattern (~300–500 LOC glue)** | Thin Python / workflow loop implementing **Orchestrator + Parallel Provers/Attackers + Adversarial Verifiers + Auditor + Persistent Verified Ledger** (`docs/ledger/verified_ledger.jsonl`) |
| **3. On-Device Local AI Reranker & Agent Skill Optimization** *(Layer-4 frozen 3B–8B reranker + Phase-B coding/red-team skills)* | Improve frozen models in open-world unseen tasks without runtime labels | **Selective Reuse** | **Google Research `Harness²`** (`github.com/google-research/harness2`) for offline Propose–Probe–Compose optimization of prompts, guardrails, scripts, and skills |
| **4. Production Systems Factory** *(Phase-B Rust crates: `meridian-compress`, `meridian-net`, `meridian-crawl`, `meridian-rank`, `meridian-eval`)* | Parallel, contract-tested systems implementation | **100% Reuse** | Existing coding-agent harnesses (isolated worktrees/branches, frozen RFC interfaces, automated Oracle CI gates) |
| **5. The Three Deterministic Oracles** *(10M-page real+slop benchmark, 10k-node Sybil/P2P simulator, `Quint`/`TLA+` specs)* | The incorruptible ground-truth judge | **100% Custom Build** | **Primary early engineering investment (~80% of effort):** every external harness is only as strong as its verifier |

### 2.1 Google Research *Cogentic* (`arXiv:2609.40324`)

*Cogentic: Multi-Agent Orchestration for Automated Proof Discovery* (Yang Cai, Vineet Gupta, Yanchen Jiang, Christopher Liaw, Aranyak Mehta, Grigoris Velegkas, and Di Wang; September/October 2026) demonstrates how to structure long-horizon reasoning without drifting or hallucinating:
- **Availability Check:** The Google Research Cogentic codebase has **not** been open-sourced on GitHub (note: the community repository `knifeyspoony/cogentic` is an unrelated lightweight AutoGen group-chat wrapper).
- **Five Patterns Meridian Borrows Directly:**
  1. **Macro Orchestrator:** Decomposes problem trajectories and allocates compute without forcing mathematical conclusions.
  2. **Parallel Provers + Tailored Summarizers:** Explores competing hypotheses/attacks concurrently while feeding concise, state-grounded briefings to prevent context bloat.
  3. **Adversarial Verifiers:** Assumes every step, claim, and citation is false until rigorously verified (including cross-draft comparative audits).
  4. **The Auditor:** Inspects *rejected* attempts and salvages valid intermediate lemmas or empirical insights rather than throwing failed rollouts away.
  5. **Persistent Verified Ledger:** Promotes confirmed facts and refuted dead ends into a permanent shared ledger so later epochs build cumulatively.

### 2.2 Google Research *`Harness²`* (`github.com/google-research/harness2`, `arXiv:2610.14224`)

Released by Google Research (Xu et al., 2026, Apache-2.0, zero-dependency Python 3.12–3.13 core), `Harness²` formalizes `Agent = Model + Harness` and keeps model weights strictly frozen while optimizing **8 editable harness components** around the model: **system prompt, guardrails, memory, skills, tool guidance, scripts, subagents, and plugins**.

- **Two-Level Recursion:**
  - *Task-level recursion:* Executes a label-free contrastive **Propose–Probe–Compose** step, strictly bounded by rollout ledger accounting (`harness2/core/ledger.py`: $R = 4k$ rollouts and $P = 3k$ improvement stages).
  - *Harnessing-level recursion:* Updates a persistent improvement library (`library.py`) with adopted harnesses and evidence-supported lessons for future unseen tasks.
- **Where NOT to Use `Harness²`:** Do **not** use `Harness²` to discover Stage-0 compression, quantization, or scoring algorithms. For Stage-0, we have a deterministic, millisecond numeric judge (**Oracle #1**), so evolutionary code search (**ShinkaEvolve / OpenEvolve**) is far cheaper and mutates the algorithm source directly rather than surrounding prompt/skill wrappers.
- **Where `Harness²` IS High-Leverage for Meridian:**
  1. **Layer-4 Local AI Epistemic Reranker:** A small frozen on-device LLM (3B–8B) must evaluate arbitrary live origin HTML, reject SEO filler, and resist hidden prompt injections in an open world with *zero* runtime ground-truth labels. `Harness²` can be run offline to optimize and distill a hardened 8-component reranker harness (system prompts, injection guardrails, DOM-cleaning scripts, verification steps).
  2. **Phase-B Software Factory & Red-Team Skills:** Recursively improve coding/red-team agent skills and tool guidance across milestones while borrowing `Harness²`’s strict $R=4k / P=3k$ rollout budget-ledger discipline.

### 2.3 The Persistent Verified Ledger (`docs/ledger/`)

To combine the strengths of evolutionary code search and Cogentic-style cumulative memory, Meridian maintains an append-only JSONL ledger at `docs/ledger/verified_ledger.jsonl` (see `docs/ledger/README.md` for schema):
- **Between evolutionary epochs** (`ShinkaEvolve` / `OpenEvolve`), an **Auditor** inspects both top Pareto champions and failed mutations, writing `empirical_win`, `salvaged_insight`, `dead_end`, and `redteam_regression` records backed by deterministic Oracle IDs and metrics.
- Subsequent research prompts and mutator runs seed directly from this ledger, preventing redundant exploration of already-falsified designs.

---

## 3. Phase A: Oracle-First Evolutionary & Red-Team Research Harness

Before writing production P2P networking or browser UIs, Phase A builds **three deterministic, unforgiving Oracles** that score every algorithmic candidate mechanically.

### 3.1 The Three Deterministic Oracles

1. **Oracle 1 — Compression & Retrieval Oracle (`oracle1/`):**
   - **Stage-0 Microcosm → 10M-Page Benchmark Corpus:** Starts with a fast, deterministic multi-archetype corpus (`oracle1/corpus.py`) scaling via external JSONL/NPY ingestion to 10M pages (5M real documents from Common Crawl, Wikipedia, arXiv, and independent personal sites + **5M injected synthetic AI-slop, keyword-stuffed, and SEO-paraphrase pages**).
   - **Mandatory Anti-Reward-Hacking Round-Trip:** `oracle1/evaluate.py` serializes each candidate index (`blob = index.serialize()`), measures `bytes_per_page = len(blob) / len(docs)` directly from the exact serialized byte length, discards the in-memory object, and reloads via `MeridianIndex.deserialize(blob)` before scoring any query.
   - **Pareto Scoring Vector:** Every candidate encoder/quantizer/ranker is automatically measured on:
     $$\big(\text{bytes/page},\ \text{Recall@20},\ \text{nDCG@10},\ \text{Slop-Rejection Rate},\ \text{Small-Site Discovery Rate},\ \text{p95 Query Latency}\big)$$

2. **Oracle 2 — Adversarial P2P & Sybil Game-Theory Simulator:**
   - Discrete-event network simulator modeling **10,000 honest peers + 1,000 coordinated malicious peers**.
   - Injects realistic peer churn, Eclipse attacks on Semantic Cells, adversarial vector-stuffing SEO campaigns, Sybil link-farm rings, and relay correlation timing attacks.

3. **Oracle 3 — Formal Protocol Checker:**
   - `Quint` / `TLA+` state-machine specifications paired with property-based fault injection (`proptest`).
   - Verifies safety and liveness invariants for $k=3$ Rendezvous crawl leases, 2-of-3 / zkTLS attestations, LSM delta compaction, and rolling multi-epoch `Vec2Vec` projection bridges.

### 3.2 The Co-Evolution Loop

```text
  ┌──────────────────────────┐        Candidate Algorithm        ┌──────────────────────────┐
  │   ShinkaEvolve /         │ ───────────────────────────────▶  │  Deterministic Oracles   │
  │   OpenEvolve Mutators    │                                   │  (Corpus / Sim / TLA+)   │
  └──────────────────────────┘                                   └──────────────────────────┘
               ▲                                                              │
               │                                                  Pareto Score & Failures
     Surviving Champions                                                      ▼
  ┌──────────────────────────┐       Cogentic Auditor &          ┌──────────────────────────┐
  │    MAP-Elites Archive    │ ◀── Verified Ledger + Regression ─│    Red-Team Adversary    │
  │  (Quality-Diversity Grid)│                                   │    Agents (GAN Loop)     │
  └──────────────────────────┘                                   └──────────────────────────┘
```

- **Inventor / Mutator Agents (`ShinkaEvolve` / `OpenEvolve`):** Propose and mutate concrete implementations inside `# EVOLVE-BLOCK` regions of:
  - Cell-Residual RaBitQ + IDF-Gated Ribbon/Golomb hybrid record layouts
  - MDL Conditional-Surprisal anti-slop estimators
  - Two-Channel Track A / Track B fusion formulas and Semantic-Cell split/merge policies
- **Dedicated Red-Team / Adversary Agents (GAN Co-Evolution):** Their *sole* objective is to break the current champion—e.g., optimize adversarial text to hijack Track B cold-start discovery, construct Sybil subgraphs that fool local EigenTrust, or de-anonymize 2-hop oblivious queries. **Whenever the Red Team breaks a champion, that exploit is permanently frozen into the Oracle regression suite and recorded in `docs/ledger/verified_ledger.jsonl`.**
- **MAP-Elites Quality-Diversity Archive:** Maintains diverse Pareto-optimal champions across niches (e.g., an ultra-compact ~50 B/page profile alongside an ultra-high-recall ~150 B/page profile), preventing premature collapse onto a single local optimum.

---

## 4. Phase B: Spec-Driven Software Factory

Only after Phase A algorithms beat centralized baselines on all three Oracles does the workflow shift to a **Spec-Driven Software Factory** with strict ownership boundaries:

- **1 Chief Architect / Coordinator:** Owns unified architectural coherence, frozen RFC specifications, and binary wire formats (protocols are *never* designed by committee).
- **Isolated Specialist Worker Agents:** Each worker operates in an isolated workspace/branch owning a dedicated, contract-tested crate, with agent skills and guardrails continuously refined via `Harness²`:

| Crate / Module | Responsibility | Primary Verification Gate |
| :--- | :--- | :--- |
| `meridian-compress` | SIMD RaBitQ residuals, Ribbon/Golomb rare-token filters, BVGraph storage, MDL surprisal scorer (Rust) | Oracle 1 byte/recall/throughput benchmarks |
| `meridian-net` | QUIC / libp2p Semantic Cell DHT, GossipSub hot-delta ring buffer, 2-hop oblivious onion relay | Oracle 2 simulator + latency/privacy invariants |
| `meridian-crawl` | `/.well-known/webindex` capsule parser/emitter, Hashcash micro-PoW, Rendezvous lease scheduler, zkTLS / quorum verifier | Oracle 3 `Quint`/`TLA+` + `proptest` chaos suite |
| `meridian-rank` | Local Personalized PageRank, composable Trust Lenses, Track A/B fusion, local ONNX / `llama.cpp` epistemic reranker *(harness tuned via `Harness²`)* | Oracle 1 nDCG, small-site lift & prompt-injection tests |
| `meridian-eval` | Continuous chaos testing, Red-Team regression CI, automated Pareto tracking | Blocks any merge regressing Oracle thresholds |

No worker agent self-certifies completion; every merge is gated strictly by automated Oracle CI.

---

## 5. Stage-0: 4-Week Falsification Sprint

Rather than boiling the ocean with P2P sockets and frontends on Day 1, Meridian validates its riskiest scientific hypotheses first on a single machine in a bounded **Stage-0 Falsification Sprint**.

### Stage-0 Execution Sequence

1. **Week 1 — Benchmark & Oracle Construction:**
   - Stand up the deterministic microcosm benchmark and automated evaluator (`oracle1/`) enforcing strict label isolation and full serialize/deserialize round-trips, then scale ingestion to the fixed 10M-page corpus (5M real Common Crawl + Wikipedia + arXiv/IndieWeb pages; 5M synthetic AI-slop / SEO-clone adversaries).
   - Build the automated evaluator computing exact bytes/page, `Recall@20`, `nDCG@10`, slop rejection, and cold-start surfacing metrics.
2. **Week 2 — Compression & Quantization Loop (`ShinkaEvolve` / `OpenEvolve`):**
   - Run evolutionary ablations over Cell-Residual RaBitQ bit-widths, cell counts, domain-table compression, and IDF-Gated Ribbon/Golomb parameters against `oracle1/evaluate.py`.
3. **Week 3 — Track B MDL Surprisal & Red-Team Attacks:**
   - Evolve Track A (local Trust Graph) + Track B (zero-authority MDL Conditional Surprisal) fusion, plus `Harness²`-hardened local AI reranking over fetched pages.
   - Unleash Red-Team agents to attempt vector-stuffing, AI-paraphrase evasion, and Track B hijacking; freeze exploits into regression tests and log salvaged insights in `docs/ledger/verified_ledger.jsonl`.
4. **Week 4 — End-to-End Single-Node Verification:**
   - Evaluate the full pipeline on a single workstation/laptop against the hard falsification gates below.

### Stage-0 Hard Falsification Gates

| Metric | Stage-0 Target | Purpose |
| :--- | :---: | :--- |
| **Index Storage Footprint** | **`< 100 bytes / page`** *(target ~82 B)* | Proves global web index fits P2P swarm & single 4 TB NVMe budgets |
| **Retrieval Quality** | **`> 90% Recall@20`** | Proves Semantic Cell + rare-token Ribbon avoids dense/inverted blind spots |
| **AI-Slop Suppression** | **`> 95%` rejection** of synthetic clones | Proves MDL Conditional Surprisal defeats LLM SEO floods without central gatekeepers |
| **Small-Site Cold-Start Lift** | **Genuine surfacing of 0-backlink originals** | Proves Track B + local AI reranker breaks the Matthew Effect in practice |

If Stage 0 misses these targets, the compression/surprisal primitives are revised inside Phase A before a single line of distributed P2P networking is written. Once Stage 0 clears all four gates, Phase B's Software Factory proceeds on empirically proven foundations.
