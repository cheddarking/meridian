"""Build a self-contained starter Meridian search index in seconds.

Used by `meridian init --demo` and CI smoke checks so fresh clones work out of the box
with zero manual corpus setup, either with neural embeddings or completely offline via
deterministic 256-d SHA-256 feature hashing (`hash-demo-v1`).
"""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from meridian_app.sharded_index import build_sharded_atlas_from_sqlite

OFFLINE_DEMO_EMBED_MODEL = "hash-demo-v1"
NEURAL_DEMO_EMBED_MODEL = "Snowflake/snowflake-arctic-embed-m-v1.5"

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")

# Curated clean educational, institutional, and indie-web articles across diverse topics.
# Strictly benign, factual starter pages for local onboarding and offline CI smoke tests.
_CURATED_DEMO_DOCS: tuple[dict[str, Any], ...] = (
    {
        "title": "How Black Holes Form from Massive Stars",
        "url": "https://science.nasa.gov/universe/black-holes/anatomy/",
        "domain": "science.nasa.gov",
        "authority": 0.90,
        "source": "web",
        "text": (
            "Published 2025. Stellar black holes form when massive stars exhaust their nuclear "
            "fuel and undergo core-collapse supernovae. When the remaining core mass exceeds the "
            "Tolman-Oppenheimer-Volkoff limit, gravity overwhelms neutron degeneracy pressure and "
            "compresses matter past an event horizon from which even light cannot escape."
        ),
    },
    {
        "title": "Supermassive Black Holes and Galactic Seeds",
        "url": "https://en.wikipedia.org/wiki/Black_hole",
        "domain": "en.wikipedia.org",
        "authority": 0.85,
        "source": "wikipedia",
        "text": (
            "Published 2025. A black hole is a region of spacetime where gravity is so intense "
            "that nothing, not even electromagnetic radiation or light, can escape. Supermassive "
            "black holes at galactic centers grow through gas accretion and hierarchical mergers."
        ),
    },
    {
        "title": "Observing Event Horizons with Very Long Baseline Interferometry",
        "url": "https://astro.indieweb.example/event-horizon-notes",
        "domain": "astro.indieweb.example",
        "authority": 0.0,
        "source": "indie",
        "text": (
            "Published 2026. By synchronizing atomic clocks across radio telescopes on multiple "
            "continents, astronomers achieve Earth-sized angular resolution to image photon rings "
            "surrounding compact relativistic black holes."
        ),
    },
    {
        "title": "Photosynthesis Light Reactions and the Calvin Cycle",
        "url": "https://en.wikipedia.org/wiki/Photosynthesis",
        "domain": "en.wikipedia.org",
        "authority": 0.85,
        "source": "wikipedia",
        "text": (
            "Published 2025. Photosynthesis converts solar energy into chemical energy inside "
            "chloroplasts. Chlorophyll absorbs photons to split water molecules, releasing oxygen "
            "while generating ATP and NADPH that drive carbon fixation in the Calvin cycle."
        ),
    },
    {
        "title": "Chloroplast Electron Transport in Plant Leaves",
        "url": "https://biosciences.lbl.gov/research/photosynthesis-overview/",
        "domain": "biosciences.lbl.gov",
        "authority": 0.88,
        "source": "web",
        "text": (
            "Published 2025. Photosystem II and Photosystem I operate in series along thylakoid "
            "membranes, transferring excited electrons through plastoquinone and cytochrome b6f "
            "complexes to fix atmospheric carbon dioxide into carbohydrates."
        ),
    },
    {
        "title": "Ovarian Cancer Research and BRCA Screening Advances",
        "url": "https://www.cancer.gov/types/ovarian/research",
        "domain": "www.cancer.gov",
        "authority": 0.90,
        "source": "web",
        "text": (
            "Published 2025. Recent ovarian cancer clinical trials evaluate PARP inhibitors, "
            "antibody-drug conjugates, and early fallopian-tube biomarker screening for patients "
            "with BRCA1 and BRCA2 DNA-repair mutations."
        ),
    },
    {
        "title": "Single-Cell Spatial Profiling in High-Grade Ovarian Tumors",
        "url": "https://pubmed.ncbi.nlm.nih.gov/research/ovarian-spatial-2025",
        "domain": "pubmed.ncbi.nlm.nih.gov",
        "authority": 0.88,
        "source": "web",
        "text": (
            "Published 2025. Spatial transcriptomics maps immune T-cell infiltration around "
            "high-grade serous ovarian carcinoma lesions, predicting platinum sensitivity and "
            "targeted immunotherapy response."
        ),
    },
    {
        "title": "Zero-Dependency Rust Systems Programming Patterns",
        "url": "https://systems.indieblog.example/zero-dep-rust",
        "domain": "systems.indieblog.example",
        "authority": 0.0,
        "source": "indie",
        "text": (
            "Published 2026. Building network daemons and storage engines in Rust with only the "
            "standard library reduces supply-chain risk, speeds up release compilation, and keeps "
            "C-ABI shared libraries compact across Linux, macOS, and Windows."
        ),
    },
    {
        "title": "Deterministic Binary Serialization and C-ABI FFI Safety",
        "url": "https://doc.rust-lang.org/nomicon/ffi.html",
        "domain": "doc.rust-lang.org",
        "authority": 0.85,
        "source": "web",
        "text": (
            "Published 2025. Safe Rust FFI boundaries validate pointer nullability, slice lengths, "
            "and panic boundaries via catch_unwind before crossing into Python ctypes callers."
        ),
    },
    {
        "title": "Rendezvous Hashing in Decentralized Peer-to-Peer Networks",
        "url": "https://en.wikipedia.org/wiki/Rendezvous_hashing",
        "domain": "en.wikipedia.org",
        "authority": 0.85,
        "source": "wikipedia",
        "text": (
            "Published 2025. Highest Random Weight hashing lets peers independently compute which "
            "replicas host each shard without central coordinators, minimizing key movement when "
            "nodes join or leave the swarm."
        ),
    },
    {
        "title": "Onion Routing and Metadata Privacy on Peer Overlays",
        "url": "https://p2p.notebook.example/two-hop-onion-circuits",
        "domain": "p2p.notebook.example",
        "authority": 0.0,
        "source": "indie",
        "text": (
            "Published 2026. Wrapping queries in layered ChaCha20-Poly1305 frames separates relay "
            "knowledge from query destination, while fixed-size padding prevents traffic-analysis "
            "size leaks across untrusted network hops."
        ),
    },
    {
        "title": "Personalized PageRank for Subjective Search Trust Lenses",
        "url": "https://ml.stanford.edu/notes/personalized-pagerank",
        "domain": "ml.stanford.edu",
        "authority": 0.86,
        "source": "web",
        "text": (
            "Published 2025. Teleporting random walks seeded from user-chosen domains resist Sybil "
            "link farms because total trust mass injected from the seed set remains strictly bounded."
        ),
    },
    {
        "title": "Model Context Protocol (MCP) for Local Tool Integration",
        "url": "https://agents.craft.example/mcp-stdio-tools",
        "domain": "agents.craft.example",
        "authority": 0.0,
        "source": "indie",
        "text": (
            "Published 2026. Standard JSON-RPC 2.0 stdio MCP servers let AI coding assistants such "
            "as Claude Code and Codex query private local indexes without shipping user prompts to "
            "cloud search APIs."
        ),
    },
    {
        "title": "Binary Vector Quantization with RaBitQ Projections",
        "url": "https://vectors.research.example/rabitq-overview",
        "domain": "vectors.research.example",
        "authority": 0.55,
        "source": "web",
        "text": (
            "Published 2025. Random orthogonal rotation and sign quantization compress 256-d "
            "dense embeddings into 32 bytes per vector with lookup-table POPCNT distance estimation."
        ),
    },
    {
        "title": "Companion Planting and Soil Biology in Organic Gardens",
        "url": "https://extension.iastate.edu/yard-and-garden/soil-compost",
        "domain": "extension.iastate.edu",
        "authority": 0.85,
        "source": "web",
        "text": (
            "Published 2025. Healthy garden loam depends on fungal mycorrhizae, nitrogen-fixing "
            "legume nodules, leaf-mold mulch, and drip irrigation to prevent foliar fungal blight."
        ),
    },
    {
        "title": "Small-Plot Raised Bed Gardening Without Synthetic Fertilizers",
        "url": "https://homestead.indie.example/no-dig-tomatoes",
        "domain": "homestead.indie.example",
        "authority": 0.0,
        "source": "indie",
        "text": (
            "Published 2026. Top-dressing raised vegetable beds with mature compost feeds tomatoes, "
            "basil, and winter squash while retaining soil moisture through dry midsummer weeks."
        ),
    },
    {
        "title": "mRNA Vaccine Lipid Nanoparticles and Cold-Chain Stability",
        "url": "https://www.nih.gov/research-matters/mrna-nanoparticles",
        "domain": "www.nih.gov",
        "authority": 0.90,
        "source": "web",
        "text": (
            "Published 2025. Ionizable lipids encapsulate modified messenger RNA inside uniform "
            "nanoparticles, protecting transcripts from ribonucleases during cellular endocytosis."
        ),
    },
    {
        "title": "Running Quantized Language Models Locally on Consumer Hardware",
        "url": "https://localai.garden.example/quantized-inference",
        "domain": "localai.garden.example",
        "authority": 0.0,
        "source": "indie",
        "text": (
            "Published 2026. Compact 0.5B to 2B parameter instruction models answer grounded citation "
            "prompts in bfloat16 or 4-bit weights on modest desktop GPUs without internet access."
        ),
    },
    {
        "title": "Defending RAG and Search Pipelines Against Indirect Prompt Injection",
        "url": "https://security.owasp.example/indirect-prompt-injection",
        "domain": "security.owasp.example",
        "authority": 0.65,
        "source": "web",
        "text": (
            "Published 2025. Untrusted web pages can hide override directives inside body text. "
            "Strip untrusted DOM markup, avoid innerHTML, and exclude injected spans before AI "
            "synthesis."
        ),
    },
    {
        "title": "Well-Known WebIndex Capsules for Independent Publishers",
        "url": "https://indieweb.org/well-known-webindex-spec",
        "domain": "indieweb.org",
        "authority": 0.70,
        "source": "web",
        "text": (
            "Published 2026. Publishing a signed /.well-known/webindex file lets small blogs and "
            "documentation portals announce verified pages directly to peer search engines with "
            "Hashcash spam resistance and robots.txt respect."
        ),
    },
    {
        "title": "Minimum Description Length (MDL) Principles in Data Compression",
        "url": "https://en.wikipedia.org/wiki/Minimum_description_length",
        "domain": "en.wikipedia.org",
        "authority": 0.85,
        "source": "wikipedia",
        "text": (
            "Published 2025. Minimum Description Length measures how many unexpected bits a document "
            "carries beyond a baseline predictive prior, distinguishing original prose from "
            "repetitive boilerplate."
        ),
    },
    {
        "title": "CRISPR Prime Editing Mechanisms and Clinical Gene Therapy",
        "url": "https://www.nature.com/articles/prime-editing-review-2025",
        "domain": "www.nature.com",
        "authority": 0.88,
        "source": "web",
        "text": (
            "Published 2025. Prime editing couples a Cas9 nickase with an engineered reverse "
            "transcriptase to install precise base substitutions and small insertions without "
            "double-stranded DNA breaks."
        ),
    },
    {
        "title": "Grid-Scale Sodium-Ion Batteries and Renewable Storage",
        "url": "https://energy.mit.edu/research/sodium-ion-grid-storage",
        "domain": "energy.mit.edu",
        "authority": 0.87,
        "source": "web",
        "text": (
            "Published 2025. Sodium-ion cells replace scarce lithium and cobalt cathodes with "
            "abundant layered oxides and Prussian white chemistry for stationary solar and wind "
            "balancing."
        ),
    },
    {
        "title": "HTTP/3 QUIC Transport and NAT Traversal Basics",
        "url": "https://networking.notes.example/quic-nat-hole-punching",
        "domain": "networking.notes.example",
        "authority": 0.0,
        "source": "indie",
        "text": (
            "Published 2026. Because residential routers perform stateful NAT filtering, peer nodes "
            "behind home connections rely on coordinated UDP hole-punching or relays to accept "
            "inbound encrypted traffic."
        ),
    },
    {
        "title": "Ocean Thermohaline Circulation and Heat Transport",
        "url": "https://en.wikipedia.org/wiki/Thermohaline_circulation",
        "domain": "en.wikipedia.org",
        "authority": 0.85,
        "source": "wikipedia",
        "text": (
            "Published 2025. Differences in temperature and salinity drive deep ocean overturning "
            "currents, redistributing equatorial solar heat toward subpolar basins over centuries."
        ),
    },
    {
        "title": "Deep-Sea Hydrothermal Vent Chemosynthesis Ecosystems",
        "url": "https://oceans.noaa.gov/explorations/hydrothermal-vents",
        "domain": "oceans.noaa.gov",
        "authority": 0.88,
        "source": "web",
        "text": (
            "Published 2025. Extremophile bacteria oxidize hydrogen sulfide around black smokers on "
            "mid-ocean ridges, anchoring food webs for giant tube worms without sunlight."
        ),
    },
    {
        "title": "SQLite WAL Mode and Concurrent Read-Only Snapshots",
        "url": "https://sqlite.org/wal.html",
        "domain": "sqlite.org",
        "authority": 0.88,
        "source": "web",
        "text": (
            "Published 2025. Write-Ahead Logging enables multiple concurrent threads to query "
            "read-only SQLite databases quickly alongside atomic transaction commits."
        ),
    },
    {
        "title": "Sourdough Fermentation Microbiology: Wild Yeast and Lactic Acid",
        "url": "https://kitchen.indieblog.example/sourdough-starter-ph",
        "domain": "kitchen.indieblog.example",
        "authority": 0.0,
        "source": "indie",
        "text": (
            "Published 2026. Balanced sourdough cultures pair acid-tolerant yeasts with "
            "heterofermentative lactobacilli to leaven wheat loaves while extending natural crumb "
            "freshness."
        ),
    },
    {
        "title": "Plate Tectonics, Subduction Zones, and Deep Earthquakes",
        "url": "https://www.usgs.gov/programs/earthquake-hazards/plate-tectonics",
        "domain": "www.usgs.gov",
        "authority": 0.90,
        "source": "web",
        "text": (
            "Published 2025. Dense oceanic lithosphere bends beneath continental plates at ocean "
            "trenches, generating megathrust earthquakes and arc volcanism along subduction zones."
        ),
    },
    {
        "title": "Sieve of Eratosthenes and Modern Elliptic Curve Primality",
        "url": "https://en.wikipedia.org/wiki/Prime_number",
        "domain": "en.wikipedia.org",
        "authority": 0.85,
        "source": "wikipedia",
        "text": (
            "Published 2025. Prime numbers greater than one have no positive divisors besides one "
            "and themselves, underpinning modern public-key cryptography and hash construction."
        ),
    },
    {
        "title": "Bloom Filters and Cuckoo Filters for Compact Membership Tests",
        "url": "https://algorithms.cafe.example/bloom-rare-tokens",
        "domain": "algorithms.cafe.example",
        "authority": 0.0,
        "source": "indie",
        "text": (
            "Published 2026. Probabilistic bitsets answer rare-token membership queries in sub-byte "
            "space per element with tunable false-positive bounds and zero false negatives."
        ),
    },
    {
        "title": "James Webb Space Telescope Exoplanet Transmission Spectroscopy",
        "url": "https://webbtelescope.org/science/exoplanet-atmospheres",
        "domain": "webbtelescope.org",
        "authority": 0.88,
        "source": "web",
        "text": (
            "Published 2025. Infrared transit spectra measure water vapor, carbon dioxide, methane, "
            "and silicate cloud bands across distant transiting exoplanet atmospheres."
        ),
    },
    {
        "title": "Ancient Roman Concrete Self-Healing Lime Clasts",
        "url": "https://archaeology.indie.example/roman-marine-concrete",
        "domain": "archaeology.indie.example",
        "authority": 0.0,
        "source": "indie",
        "text": (
            "Published 2025. Hot-mixed volcanic pozzolana and reactive quicklime clasts allow "
            "seawater-exposed Roman harbor concrete to recrystallize cracks autonomously."
        ),
    },
    {
        "title": "Bayesian Inference and Markov Chain Monte Carlo Sampling",
        "url": "https://en.wikipedia.org/wiki/Bayesian_inference",
        "domain": "en.wikipedia.org",
        "authority": 0.85,
        "source": "wikipedia",
        "text": (
            "Published 2025. Bayes theorem updates prior belief distributions cleanly as new "
            "observations arrive, quantifying parameter uncertainty across scientific models."
        ),
    },
    {
        "title": "WebAssembly WASI Components on Edge and Desktop Runtimes",
        "url": "https://wasm.devnotes.example/wasi-components-2026",
        "domain": "wasm.devnotes.example",
        "authority": 0.0,
        "source": "indie",
        "text": (
            "Published 2026. Typed component interfaces sandbox untrusted search plugins safely "
            "with capability-based filesystem and socket permissions."
        ),
    },
    {
        "title": "Cognitive Neuroscience of Sleep Spindles and Memory Consolidation",
        "url": "https://neuro.edu.example/sleep-memory-consolidation",
        "domain": "neuro.edu.example",
        "authority": 0.80,
        "source": "web",
        "text": (
            "Published 2025. During slow-wave sleep, hippocampal sharp-wave ripples coordinate with "
            "thalamocortical sleep spindles to stabilize newly encoded episodic memories."
        ),
    },
    {
        "title": "OpenStreetMap Vector Tiles for Offline Hiking Maps",
        "url": "https://maps.outdoors.example/offline-osm-vector",
        "domain": "maps.outdoors.example",
        "authority": 0.0,
        "source": "indie",
        "text": (
            "Published 2026. Compact PMTiles archives pack elevation contours, trail networks, "
            "and topographic styling into single static files readable directly on mobile devices."
        ),
    },
    {
        "title": "Quantum Error Correction with Surface Codes",
        "url": "https://physics.arxiv.org/notes/surface-code-thresholds",
        "domain": "physics.arxiv.org",
        "authority": 0.86,
        "source": "web",
        "text": (
            "Published 2025. Logical qubits encoded across two-dimensional stabilizer lattices "
            "suppress physical gate noise exponentially below the fault-tolerance error threshold."
        ),
    },
    {
        "title": "Acoustic Ecology and Bioacoustic Bird Migration Monitoring",
        "url": "https://birds.fieldnotes.example/nocturnal-flight-calls",
        "domain": "birds.fieldnotes.example",
        "authority": 0.0,
        "source": "indie",
        "text": (
            "Published 2026. Autonomous rooftop microphones record nocturnal songbird flight calls "
            "above urban corridors to map spring migration density without disturbing wildlife."
        ),
    },
    {
        "title": "TLA+ Formal Specification for Distributed Consensus Protocols",
        "url": "https://lamport.archive.example/tlaplus-invariants",
        "domain": "lamport.archive.example",
        "authority": 0.82,
        "source": "web",
        "text": (
            "Published 2025. Exhaustive state-space model checking discovers subtle lease, crash "
            "recovery, and Byzantine quorum edge cases before distributed software ships."
        ),
    },
)


def _hash_token_into(vec: np.ndarray, key: str, weight: float) -> None:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    dim = vec.shape[0]
    for off in (0, 8, 16, 24):
        idx = int.from_bytes(digest[off : off + 4], "little") % dim
        sign = 1.0 if (digest[off + 4] & 1) == 0 else -1.0
        vec[idx] += sign * weight


def hash_embed_text(text: str, *, dim: int = 256) -> np.ndarray:
    """Deterministic 256-d normalized vector via multi-scale SHA-256 feature hashing."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        vec[0] = 1.0
        return vec

    for tok in tokens:
        _hash_token_into(vec, f"w:{tok}", 1.5)
        if len(tok) >= 4:
            for i in range(len(tok) - 3):
                _hash_token_into(vec, f"g:{tok[i : i + 4]}", 0.35)
    for i in range(len(tokens) - 1):
        _hash_token_into(vec, f"b:{tokens[i]}_{tokens[i + 1]}", 1.1)

    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        vec[0] = 1.0
        return vec
    return np.ascontiguousarray(vec / norm, dtype=np.float32)


def lexical_relevance_scores(pairs: Sequence[tuple[str, str]]) -> np.ndarray:
    """Deterministic offline relevance logits compatible with `RustEpistemicReranker`."""
    scores = np.empty(len(pairs), dtype=np.float32)
    for idx, (query, doc_text) in enumerate(pairs):
        q_tokens = _TOKEN_RE.findall(query.lower())
        d_lower = doc_text.lower()
        d_tokens = set(_TOKEN_RE.findall(d_lower))
        if not q_tokens:
            scores[idx] = 0.0
            continue
        unique_q = list(dict.fromkeys(q_tokens))
        hits = sum(1 for tok in unique_q if tok in d_tokens)
        cov = hits / max(1, len(unique_q))
        phrase_bonus = 2.0 if query.strip().lower() in d_lower else 0.0
        bigram_hits = sum(
            1
            for i in range(len(q_tokens) - 1)
            if f"{q_tokens[i]} {q_tokens[i + 1]}" in d_lower
        )
        scores[idx] = float(-3.5 + 8.5 * cov + 1.5 * math.log1p(bigram_hits) + phrase_bonus)
    return scores


def _embed_demo_texts(
    texts: list[str],
    *,
    offline: bool,
    dim: int = 256,
) -> tuple[np.ndarray, str, str | None]:
    if not offline:
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                model = SentenceTransformer(
                    NEURAL_DEMO_EMBED_MODEL,
                    truncate_dim=dim,
                    device=device,
                    local_files_only=True,
                )
            except OSError:
                model = SentenceTransformer(
                    NEURAL_DEMO_EMBED_MODEL,
                    truncate_dim=dim,
                    device=device,
                )
            vecs = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            arr = np.asarray(vecs, dtype=np.float16)
            return np.ascontiguousarray(arr), NEURAL_DEMO_EMBED_MODEL, None
        except Exception as exc:  # pragma: no cover - clean offline fallback
            fallback_note = f"{type(exc).__name__}: {exc}"
            vecs_f32 = np.vstack([hash_embed_text(t, dim=dim) for t in texts])
            return (
                np.ascontiguousarray(vecs_f32.astype(np.float16)),
                OFFLINE_DEMO_EMBED_MODEL,
                fallback_note,
            )

    vecs_f32 = np.vstack([hash_embed_text(t, dim=dim) for t in texts])
    return np.ascontiguousarray(vecs_f32.astype(np.float16)), OFFLINE_DEMO_EMBED_MODEL, None


def build_demo_corpus(
    output_dir: Path | str = "data/demo",
    *,
    offline: bool = False,
    num_shards: int = 2,
    seed: int = 1337,
) -> dict[str, Any]:
    """Build a ready-to-search sharded MRD2 demo atlas under `output_dir`."""
    cdir = Path(output_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    db_path = cdir / "docs.sqlite"
    emb_path = cdir / "embeddings.fp16.npy"

    conn = sqlite3.connect(str(db_path), timeout=60.0)
    try:
        conn.execute("DROP TABLE IF EXISTS shard_map;")
        conn.execute("DROP TABLE IF EXISTS docs;")
        conn.execute(
            """
            CREATE TABLE docs (
                doc_id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                domain TEXT NOT NULL,
                authority REAL NOT NULL,
                source TEXT NOT NULL,
                text TEXT NOT NULL
            );
            """
        )
        rows = [
            (
                idx,
                str(doc["title"]),
                str(doc["url"]),
                str(doc["domain"]),
                float(doc["authority"]),
                str(doc["source"]),
                str(doc["text"]),
            )
            for idx, doc in enumerate(_CURATED_DEMO_DOCS)
        ]
        with conn:
            conn.executemany(
                "INSERT INTO docs (doc_id, title, url, domain, authority, source, text) "
                "VALUES (?, ?, ?, ?, ?, ?, ?);",
                rows,
            )
    finally:
        conn.close()

    full_texts = [f"{doc['title']}. {doc['text']}" for doc in _CURATED_DEMO_DOCS]
    embs_fp16, used_model, fallback_reason = _embed_demo_texts(full_texts, offline=offline, dim=256)
    tmp_emb = emb_path.with_suffix(".tmp")
    with open(tmp_emb, "wb") as fh:
        np.save(fh, embs_fp16)
    tmp_emb.replace(emb_path)

    eff_shards = max(1, min(int(num_shards), len(_CURATED_DEMO_DOCS)))
    atlas = build_sharded_atlas_from_sqlite(
        cdir,
        num_shards=eff_shards,
        default_shard_probe=min(2, eff_shards),
        embed_model=used_model,
        web_dump="meridian-demo-v1",
        seed=seed,
    )
    out: dict[str, Any] = {
        "output_dir": str(cdir.resolve()),
        "num_docs": int(atlas["num_docs"]),
        "num_shards": int(atlas["num_shards"]),
        "embed_model": used_model,
        "total_index_bytes": int(atlas["total_index_bytes"]),
        "bytes_per_page": float(atlas["bytes_per_page"]),
        "shard_build_s": float(atlas["shard_build_s"]),
    }
    if fallback_reason is not None:
        out["fallback_reason"] = fallback_reason
    return out
