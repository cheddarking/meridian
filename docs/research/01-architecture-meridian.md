# Meridian: Architecture & Protocol Research

## 1. Problem Statement & The Five Structural Bottlenecks

When Tim Berners-Lee created the World Wide Web, it was designed as a decentralized hypertext commons where any publisher could link to and be discovered by anyone else without permission from an intermediary. Modern web discovery has inverted that topology around a single centralized gatekeeper that owns the crawl, the index, the ranking function, and the monetization layer.

Prior decentralized search efforts (such as YaCy, Kademlia-based keyword DHTs, IPFS search layers, and tokenized search wrappers) failed to displace centralized search because every naive P2P design collides with **five simultaneous mathematical, systems, and game-theoretic bottlenecks**:

1. **Shannon’s Compression Limit:** You cannot losslessly compress a Google-scale, full-text positional inverted index plus cached HTML snapshots onto a consumer laptop. Information theory places a hard lower bound on lossless compression of high-entropy web text.
2. **The Li et al. (2003) P2P Bandwidth Impossibility:**
   - *Keyword-partitioned (inverted) DHTs* explode network bandwidth when intersecting multi-word queries containing frequent terms (`"how to fix async error"` ships gigabytes of posting lists across the overlay).
   - *Document-partitioned networks* avoid list shipping but force an $O(N)$ broadcast (or high fan-out) to peers for every query.
3. **The Sybil & AI-Slop Apocalypse:** In an open, permissionless network without a central gatekeeper, an adversary can trivially generate 100 million synthetic SEO pages and spin up 100,000 Sybil nodes to dominate retrieval and ranking.
4. **The Matthew Effect vs. Spam Dilemma:** If ranking relies strictly on authority/citation graphs (like PageRank), established mega-sites monopolize attention and obscure independent creators stay invisible. Conversely, if ranking gives every site an "equal chance" without epistemic filtering, spam captures 99.999% of top results.
5. **The Crawling DDoS & Query Privacy Trap:** Millions of autonomous peers crawling independently overwhelm small independent origin servers; meanwhile, routing plaintext search queries across untrusted peers exposes users’ private browsing and intellectual interests.

### Why a Naive Blockchain Is the Wrong Primitive

Bolting BitTorrent onto a blockchain does not solve these bottlenecks and actively worsens several of them:
- **Storage Bloat & Latency:** Replicating global web state or index updates through consensus blocks is orders of magnitude too slow and storage-heavy for web-scale freshness.
- **Plutocratic Ranking:** Proof-of-Work or Proof-of-Stake weighting on search results does not eliminate the gatekeeper—it replaces an ad-auction monopoly with a capital plutocracy where the wealthiest stakers purchase rank #1.

Meridian replaces global consensus on *index state and rank* with **prior-relative neural compression**, **dual-coordinate semantic sharding**, **cryptographically verifiable crawling/capsules**, and **local subjective epistemic ranking**.

---

## 2. Layer 1: Residual Knowledge Indexing (*MDL-Web*)

You do not beat Shannon’s bound by inventing magic lossless compression for raw HTML. You beat Google’s petabyte moat by **changing what an index stores**. Centralized web indexes reach petabytes because they archive cached full HTML, full positional postings for common words, >100B redundant/spam/boilerplate documents, surveillance click-logs, and ad-auction tables.

Meridian exploits **three massive redundancies** that classical inverted indexes ignore:

### 2.1 Three Redundancy Axes

1. **Prior-Knowledge Redundancy (LLM-as-Prior / Minimum Description Length):**
   Every modern laptop or desktop can hold a frozen ~1B–3B open-weight language model. That shared model *already* captures grammar, common knowledge, boilerplate idioms, and predictable prose. By the Minimum Description Length (MDL) principle, an index only needs to capture what is **surprising or irreducible** relative to that shared prior.
2. **Corpus Redundancy (Canonical Semantic Deltas):**
   Over 90% of the crawlable web consists of mirrors, template chrome, syndicated wire copies, scraped aggregations, and low-effort AI paraphrases. At ingestion, Meridian scores **conditional information gain** and collapses redundant copies onto canonical semantic clusters, refusing to allocate scarce global index capacity to zero-delta duplicates.
3. **Metric & Graph Hyper-Compression:**
   - **Cell-Residual RaBitQ (1-bit Randomized Binary Quantization):** Instead of storing 4,096-byte FP32 embeddings, each passage/page is routed to a fine-grained Semantic Cell centroid and encoded solely as its **256-bit residual vector** relative to that centroid (**32 bytes**—a 128× reduction with mathematically bounded angular inner-product error).
   - **IDF-Gated Ribbon / Golomb Filters:** Common stopwords and medium-frequency vocabulary are *never* stored in global posting lists. Only a page’s top ~12–16 rarest, highest-IDF tokens (error codes, proper nouns, part numbers, formulas, unique identifiers) are hashed into a compact **16–20 byte** static Ribbon or Golomb-coded filter.
   - **Boldi-Vigna `WebGraph` (BVGraph):** Real web link graphs exhibit strong host locality and adjacency similarity, compressing reliably to **~2–3 bits per directed edge**.

### 2.2 Exact Per-Page Byte Budget & Multi-Tier Residency

| Component | Per-Page Byte Budget (Index-Only) | Notes |
| :--- | :---: | :--- |
| Prefix-compressed URL / domain-relative slug | **20 B** | Relative to domain/cell host table |
| Cell-Residual RaBitQ (256-bit) | **32 B** | Quantized residual from cell centroid |
| IDF-Gated Ribbon / Golomb rare-token filter | **16 B** | Top ~12–16 highest-IDF tokens only |
| Provenance, MDL novelty/surprisal & graph flags | **14 B** | Epoch, timestamp, hash/PoW proof bit, local degree |
| **Total (Index-Only Record)** | **~82 B / page** | **1B pages ≈ 82 GB · 10B pages ≈ 820 GB** |
| *Optional Enriched Record (+ zstd-dict title & gist)* | **~200 B / page** | **1B pages ≈ 200 GB · 10B pages ≈ 2 TB** |

Aggregated across the global network:

| Tier | Contents | Compressed Size | Residency |
| :--- | :--- | :--- | :--- |
| **Tier 0A: Global Domain Link Graph** | ~100M active non-parked domains + ~2B inter-domain edges (BVGraph @ ~2–3 bits/edge) | **~1–2 GB** | **Every device** (fits in RAM) |
| **Tier 0B: Universal Semantic Atlas** | ~2M Semantic Cell centroids + ~64-byte semantic/topic sketches of ~50–100M substantive sites | **~4–7 GB** | **Every laptop / phone** |
| **Tier 1: Full-Resolution Sharded Index** | 1B–10B MDL-pruned pages (~82–200 B/page; ~2–5 TB at fine passage granularity) | **~82 GB – 2 TB** *(~2–5 TB passage-level)* | **Sharded across P2P swarm** (10–50 GB/peer); fits whole on a single consumer 4 TB NVMe |
| **Tier 2: Live Origin Content** | Full HTML, DOM, images, live updates | **0 bytes in index** | **Origin websites** (parallel live fetch for top ~10–15 candidates at query time) |

Every participating consumer machine holds a complete structural map of ~100 million real websites and the planet’s inter-domain trust graph locally in under 10 GB, while the full web index shrinks by roughly three orders of magnitude compared to centralized full-text clusters.

---

## 3. Layer 2: Dual-Coordinate Semantic Sharding & Query Routing

To break the Li et al. (2003) P2P query bandwidth barrier and achieve sub-second search without broadcasting:

### 3.1 Dual-Coordinate Sharding

1. **Primary Coordinate — Semantic-Locality Concept Cells:**
   - The global embedding space is partitioned hierarchically (via the Tier-0B Atlas) into roughly **~2 million Semantic Cells** (~0.5–2 MB each, containing ~5,000 tightly related passages).
   - Because virtually all documents relevant to `"rust async websocket timeout"` map to **3–6 neighboring cells**, the client’s local Tier-0 Atlas resolves a query directly to exact Cell IDs in **~5–15 ms with zero network hops**.
   - Fetching those few compact cells (or running remote inner-product filtering inside the cell host) avoids ever transmitting giant multi-word inverted lists.

2. **Secondary Coordinate — Rare-Token Auxiliary DHT:**
   - Pure dense semantic vectors notoriously fail on exact opaque strings: hex error codes (`0x80070005`), CVE identifiers, chemical formulas, part numbers, or obscure personal names.
   - Tokens with extreme global inverse document frequency (appearing in `< 10,000` pages globally) are indexed in a lightweight **Exact-Match Rare-Token Auxiliary DHT** where each bucket is `< 100 KB`.
   - Common and moderately common tokens never cross the network; they are filtered locally or matched purely via semantic cell geometry plus the per-record 16-byte Ribbon filter.

### 3.2 Freshness, Load Balancing & Oblivious Query Privacy

- **BitTorrent-Style Organic Hotspot Replication:** Cells experiencing sudden query spikes (breaking news, viral software releases) automatically replicate across querying peers, converting read hotspots into increased swarm capacity.
- **LSM Hot Delta Ring Buffer (GossipSub):** Each Semantic Cell maintains an ephemeral GossipSub **Hot Delta Ring Buffer** for minute-level freshness (new `/.well-known/webindex` capsules and fresh crawls). Periodically, deltas compact into immutable, Merkle-addressed cell snapshots distributed via BitTorrent-like chunk exchange.
- **Zero-Surveillance Oblivious Queries:** Cell and rare-token lookups traverse **1–2 ephemeral QUIC onion-relay hops** (Oblivious HTTP / lightweight P2P mixnet), padded with optional decoy cell requests. No storage peer or relay learns both *who* asked and *what* cells were queried.

### 3.3 End-to-End Query Latency Budget

| Stage | Operation | Target Latency |
| :--- | :--- | :---: |
| **1. Local Resolution** | Query embedding + Tier-0B Atlas lookup → 3–6 Cell IDs + rare tokens | **5–15 ms** |
| **2. Oblivious Retrieval** | 2-hop QUIC relay fetch/scan of Semantic Cells + Rare-Token DHT | **80–200 ms** |
| **3. Local Trust & Fusion** | Apply local Tier-0A Personalized PageRank lens + Track A/B fusion | **5–10 ms** |
| **4. Live Origin Verification** | Parallel HTTP/TLS fetch of top ~10–15 candidate URLs from origins | **200–500 ms** |
| **5. Local AI Synthesis** | On-device LLM epistemic reranking + streaming cited answer | **150–400 ms** (first token) |

- **Ranked Result List Ready:** **~250–350 ms**
- **Verified Live-Fetched AI Rerank & Synthesis:** **~0.8–1.2 s**

---

## 4. Layer 3: Self-Indexing Web + Verifiable Swarm Crawling

### 4.1 Native Publisher Protocol (`/.well-known/webindex`)

Meridian upgrades the web’s publishing stack directly so creators do not wait weeks for a centralized crawler:
- Any static site generator, CMS (WordPress, Ghost), reverse proxy (Nginx, Caddy), or edge CDN emits a **Signed Site Capsule** at `/.well-known/webindex`.
- A capsule contains clean semantic passage chunks, canonical URLs, content hashes, update timestamps, and an Ed25519 signature anchored to the domain’s key/DNSSEC/TLS identity.
- **Hashcash Micro-PoW Anti-Flood:** Publishing or updating a capsule into the GossipSub hot delta attaches a **~2-second CPU Hashcash proof-of-work**. To a human blogger publishing an essay or a site shipping product docs, 2 seconds is imperceptible; to an SEO spam farm attempting to flood 100 million synthetic pages, the compute cost is prohibitive.

### 4.2 Deterministic Swarm Crawling for the Legacy Web

For the existing web that does not yet publish Signed Site Capsules:
- **Zero-DDoS Rendezvous Leases:** Rendezvous Hashing deterministically assigns at most **$k = 3$ geographically distributed peers** a time-bounded crawl lease per domain, strictly enforcing `robots.txt`, crawl-delay directives, and `noindex` metadata.
- **Cryptographic Crawl Attestation (No Blockchain Required):** Crawling peers compute embeddings using a pinned open-weight reference encoder and attach either:
  1. A **2-of-3 Quorum Attestation** from the independent lease holders, and/or
  2. A lightweight **zkTLS / MPC-TLS proof** demonstrating mathematically that `domain.com` actually served those exact bytes over TLS at timestamp $T$.
- Untrusted peers can therefore validate index updates without trusting the crawler and without writing crawl payloads to a global ledger.

---

## 5. Layer 4: Unbiased Pluralistic Ranking & Small-Site Discovery

Centralized search assumes there must exist *One True Global Ranking Function*. Any single global ranking function inevitably becomes both a political/commercial bottleneck and a Goodhart’s Law target for adversarial SEO.

Meridian replaces the global ranker with a **Three-Engine Epistemic Stack executing entirely on the user’s own machine**:

### 5.1 Engine 1 — Decoupled Subjective "Trust Lenses" (Local Personalized PageRank)

Because the entire ~100M-domain Tier-0A `WebGraph` fits in ~1–2 GB of RAM on the user’s computer, your device computes **Personalized PageRank / EigenTrust locally** rather than consuming a corporate authority score:
- **Personal Trust Roots:** Seeded from sites you bookmark, cite, subscribe to, or explicitly trust.
- **Composable Community Lenses:** Users can blend open-source, auditable community Trust Lenses (e.g., *Independent Science*, *Indie Web*, *Open-Source Engineering*, *Investigative Journalism*, *No-Affiliate Consumer Reviews*).
- **Sybil Immunity by Construction:** Because every user’s trust root is personal or community-selected, there is **no global ranking scalar** for a link cartel to purchase or manipulate. A Sybil ring isolated from your trust roots receives near-zero weight.

### 5.2 Engine 2 — Two-Channel Retrieval + MDL Conditional Surprisal

Trust graphs alone still suffer from the **Matthew Effect**: sites with historical backlinks crowd out brilliant newcomers. To give small, unlinked websites a structural path to immediate discovery without opening the floodgates to spam, every query retrieves candidates from **two independent channels**:

- **Track A — Trusted Authority Channel:** Top Semantic Cell + Rare-Token matches weighted by your local Trust Lens.
- **Track B — Cold-Start Discovery / Information-Gain Channel:**
  - Sets domain authority strictly to **zero** (`authority = 0`).
  - Ranks candidates by:
    $$\text{Score}_B(d \mid q, \mathcal{M}, \mathcal{A}) = \text{SemanticRelevance}(q, d) \times \text{ConditionalInformationGain}(d \mid \mathcal{M}, \mathcal{A})$$
    where $\mathcal{M}$ is the shared frozen LLM prior and $\mathcal{A}$ represents the top Track A results.
  - Enforces **strict per-domain diversity caps** so a single prolific domain cannot occupy multiple Track B slots.

**Why Conditional Surprisal Crushes AI Slop and Elevates Small Sites:**
- Automated LLM SEO spam is sampled from high-probability model modes and rephrases top-ranking articles. Relative to the shared prior $\mathcal{M}$ and Track A pages $\mathcal{A}$, its conditional cross-entropy / compression residual is near zero—it contributes almost no new non-redundant bits.
- Conversely, an unlinked personal blog reporting real benchmark measurements, primary-source documents, niche debugging traces, original code, or firsthand field observations introduces **high irreducible surprisal** aligned with the query intent. Track B surfaces it immediately alongside established sources.

### 5.3 Engine 3 — Local AI Epistemic Reranker & Grassroots Flywheel

1. The user’s device fetches the top **~8 Track A** candidates and **~4 Track B** discoveries directly from their origin servers in parallel.
2. The on-device LLM reads the **live actual pages** (never trusting unverified P2P snippets blindly), inspecting for vector-stuffing, hidden prompt injections, stale/broken claims, affiliate fluff, and factual alignment.
3. The UI presents both a **transparent ranked list** (highlighting high-substance Track B discoveries that outperform established incumbents) and a **live-cited synthesis**.
4. **The Grassroots Discovery Flywheel:** Whenever you bookmark, upvote, or link to a hidden gem discovered through Track B, it enters your local Trust Graph and optionally propagates to community lenses you participate in—building organic reputation without any central gatekeeper.

---

## 6. Layer 5: Incentives, Day-1 Bootstrap & Hard Engineering Pitfalls

### 6.1 Incentives Without a Speculative Token

- **Bilateral BitTorrent Tit-for-Tat Reciprocity:** Peers that store assigned Semantic Cells, serve index slices, and verify $k=3$ crawl leases earn prioritized low-latency routing and relay bandwidth from neighbors.
- **Inclusive Asymmetric Free Tier:** Mobile phones, browser extensions, and low-resource clients can query via generous rate-limited reciprocity pools without needing full index storage.

### 6.2 Day-1 Bootstrap & Distribution Wedge

Waiting for general consumers to leave Google before the network has rich coverage is a fatal chicken-and-egg trap. Meridian targets a high-urgency **2026 distribution wedge**:
- **Wedge — Local AI Agents & Developer Tooling:** Millions of local coding and research agents need fast, un-rate-limited, low-slop web retrieval without paying per-query SERP API tolls or hitting anti-bot walls. Exposing Meridian as a drop-in local **MCP server** and CLI/browser plugin provides immediate standalone value.
- **Epoch-0 Open Seed Snapshot:** Bootstrap the initial network from **Common Crawl + Wikipedia + arXiv + GitHub + OpenAlex + IndieWeb directories**, pre-compiled into a **~150 GB BitTorrent-distributable Epoch-0 Tier-1 snapshot** and **~5 GB Tier-0 Atlas**. Peer #1 already gets a fast, complete, uncensored search engine on Day 1.

### 6.3 Hard Pitfalls & Adversarial Defenses

| Risk / Pitfall | Failure Mode | Meridian Architectural Defense |
| :--- | :--- | :--- |
| **Embedding Model Drift** | New embedding models emerge every 6–12 months; re-indexing 10B pages across a P2P network on a flag day is impossible. | Freeze a stable **Coarse Semantic Cell Taxonomy** across long multi-year eras and ship lightweight **Vec2Vec linear/MLP projection bridges** during rolling multi-epoch transitions. |
| **Adversarial Embedding / Vector-Stuffing** | Spammers craft gibberish/keyword-stuffed text engineered to collide with target query vectors. | **Three-layer defense:** (1) 16-byte rare-token Ribbon filter verification, (2) MDL surprisal scoring flags unnatural token-distribution anomalies, and (3) on-device LLM inspects live origin HTML before ranking or citing. |
| **Prompt Injection via Origin Pages** | Malicious pages embed hidden instructions targeting the local AI reranker. | Strict structural separation of untrusted retrieved DOM bytes from system instructions, plus adversarial prompt-injection filtering trained into the Stage-0 Red-Team suite. |
| **Copyright & DMCA Liability** | P2P nodes storing copyrighted full text invite legal takedowns against volunteers. | Tier-1 index cells store **strictly non-invertible mathematical sketches** (quantized residuals, hashed rare-token filters, URLs)—never raw cached HTML or media. Full content is fetched directly from the publisher’s origin server by the end user. |
| **Abusive Content (CSAM / Malware)** | Zero-gatekeeper networks risk hosting pointers to illegal or harmful endpoints. | Strict origin `robots.txt` / `noindex` compliance plus **transparent, opt-in local cryptographic safety hash lists** (checked client-side / at capsule admission) so harmful pointers are dropped without creating a centralized political censorship switch. |
