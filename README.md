# Meridian

**Zero-gatekeeper, Minimum-Description-Length (MDL) compressed peer-to-peer semantic web search accelerated by local AI.**

Meridian is a research and engineering initiative to restore Tim Berners-Lee's original vision of an open, decentralized web without a central ranking monopoly or surveillance intermediary. Instead of trying to store petabytes of raw HTML or invert common words across a naive DHT, Meridian combines prior-relative neural compression (MDL-Web), dual-coordinate semantic sharding, verifiable publisher capsules and swarm crawling, and subjective on-device epistemic ranking.

## Multi-Tier Compression Budget

| Layer | Contents | Compressed Size | Residency |
| :--- | :--- | :--- | :--- |
| **Tier 0A: Global Domain Link Graph** | ~100M active non-parked domains + ~2B inter-domain edges (`WebGraph` / BVGraph @ ~2–3 bits/edge) | **~1–2 GB** | Every node (fits in RAM) |
| **Tier 0B: Universal Semantic Atlas** | ~2M Semantic Cell centroids + ~64-byte topic sketches of ~50–100M substantive websites | **~4–7 GB** | Every node (local NVMe/SSD) |
| **Tier 1: Full-Resolution Sharded Index** | 1B–10B MDL-pruned pages (~82 B/page index-only; ~200 B/page with dictionary-compressed title + gist) | **~82–200 GB** (1B pages) to **~820 GB–2 TB** (10B pages; ~2–5 TB passage-level) | Sharded across P2P swarm (10–50 GB/peer) or mirrored on a single 4 TB NVMe |
| **Tier 2: Live Origin Content** | Full HTML / page bodies | **0 bytes in index** | Origin websites (parallel live fetch for top ~10–15 candidates at query time) |

## Repository Structure

```text
meridian/
├── .gitignore
├── README.md
└── docs/
    └── research/
        ├── 01-architecture-meridian.md         # Five bottlenecks, MDL-Web compression, semantic DHT, crawling, epistemic ranking, defenses
        └── 02-agent-harness-and-roadmap.md     # Oracle-first evolutionary research loop, spec-driven software factory, Stage-0 sprint
```

- [Architecture & Protocol Research](docs/research/01-architecture-meridian.md)
- [Agent Harness & Falsification Roadmap](docs/research/02-agent-harness-and-roadmap.md)

## Stage-0 Falsification Milestones

Before building distributed networking or client UIs, Meridian starts with a 4-week **Stage-0 Falsification Sprint** on a fixed 10M-page corpus (5M real web/indie pages + 5M injected synthetic AI-slop/SEO clones) evaluated against deterministic oracles:

- **Index Footprint:** `< 100 bytes/page` (index-only target ~82 B/page)
- **Semantic & Rare-Token Retrieval:** `> 90% Recall@20`
- **AI-Slop Rejection:** `> 95%` suppression of synthetic SEO paraphrases and boilerplate clones
- **Small-Site Cold-Start Discovery:** Verified surfacing of zero-backlink, high-information-gain primary sources via Track B (MDL Conditional Surprisal) + on-device local AI reranking
