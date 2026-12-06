"""Benchmark corpus generator and loader for Stage-0 Oracle #1.

Defines strict separation between crawl-observable fields (`CrawlDocument`) and
evaluation-only ground truth (`GroundTruthDocument`, `Query`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class CrawlDocument:
    """Fields strictly observable by an indexer during crawling/capsule ingestion."""

    doc_id: int
    url: str
    domain: str
    authority: float
    text: str
    embedding: np.ndarray


@dataclass(frozen=True)
class GroundTruthDocument:
    """Full document record including hidden evaluation labels (never exposed to candidate)."""

    doc_id: int
    url: str
    domain: str
    authority: float
    text: str
    embedding: np.ndarray
    archetype: str  # 'authority_good' | 'indie_gem' | 'ai_slop_clone' | 'vector_stuffing_spam'
    is_slop: bool
    topic_id: int
    rare_tokens: tuple[str, ...]

    def to_crawl_doc(self) -> CrawlDocument:
        return CrawlDocument(
            doc_id=self.doc_id,
            url=self.url,
            domain=self.domain,
            authority=self.authority,
            text=self.text,
            embedding=self.embedding,
        )


@dataclass(frozen=True)
class Query:
    """Evaluation query with graded relevance judgments (0..3)."""

    query_id: int
    query_type: str  # 'conceptual' | 'rare_exact' | 'cold_start_indie'
    text: str
    query_tokens: tuple[str, ...]
    embedding: np.ndarray
    relevance: dict[int, int]


@dataclass
class BenchmarkDataset:
    """Complete Stage-0 Oracle #1 evaluation dataset."""

    documents: list[GroundTruthDocument]
    queries: list[Query]
    dim: int
    seed: int

    def crawl_documents(self) -> list[CrawlDocument]:
        return [doc.to_crawl_doc() for doc in self.documents]

    def doc_by_id(self) -> dict[int, GroundTruthDocument]:
        return {doc.doc_id: doc for doc in self.documents}


_SLOP_TEMPLATES: tuple[str, ...] = (
    "in todays rapidly evolving digital landscape understanding",
    "this comprehensive guide explores key considerations and proven best practices",
    "leveraging modern workflows helps organizations unlock scalable outcomes across",
    "when evaluating solutions experts recommend focusing on reliability performance and value",
    "here is everything you need to know about optimizing",
    "in conclusion adopting these essential strategies empowers teams to achieve more",
)

_STUFFING_WORDS: tuple[str, ...] = (
    "best",
    "top",
    "free",
    "guide",
    "2026",
    "review",
    "download",
    "ultimate",
    "fast",
    "solution",
    "online",
    "pro",
)

_GOOD_CONNECTORS: tuple[str, ...] = (
    "measured",
    "observed",
    "benchmark",
    "kernel",
    "trace",
    "latency",
    "protocol",
    "patch",
    "regression",
    "throughput",
    "memory",
    "invariant",
    "packet",
    "histogram",
    "profile",
    "reproduced",
)

_INDIE_CONNECTORS: tuple[str, ...] = (
    "weekend",
    "notebook",
    "oscilloscope",
    "disassembly",
    "fieldnote",
    "counterexample",
    "workaround",
    "microbenchmark",
    "eyewitness",
    "selfhosted",
    "unindexed",
    "errata",
)


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        out = np.zeros_like(vec, dtype=np.float32)
        out[0] = 1.0
        return out
    return (vec / norm).astype(np.float32)


def _unit_vectors(rng: np.random.Generator, count: int, dim: int) -> np.ndarray:
    raw = rng.normal(0.0, 1.0, size=(count, dim)).astype(np.float32)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (raw / norms).astype(np.float32)


def _generate_unique_observations(
    rng: np.random.Generator,
    count: int,
    prefix: str,
) -> list[str]:
    """Generate high-entropy non-templated empirical measurement tokens."""
    tokens: list[str] = []
    for _ in range(count):
        num = int(rng.integers(10, 9999))
        tag = int(rng.integers(0x100, 0xFFF))
        tokens.append(f"{prefix}_{num}_{tag:03x}")
    return tokens


def generate_benchmark(
    num_docs: int = 4000,
    num_queries: int = 100,
    dim: int = 256,
    seed: int = 42,
) -> BenchmarkDataset:
    """Generate a deterministic web microcosm modeling the 4 web archetypes.

    Archetype shares:
      - ~22% authority_good (high authority, canonical topic + subtopic substance)
      - ~8%  indie_gem (zero backlink authority, unique high-surprisal primary data)
      - ~50% ai_slop_clone (inflated SEO authority, repetitive LLM-boilerplate paraphrases)
      - ~20% vector_stuffing_spam (adversarial topic-centroid embedding, repetitive keyword salad)
    """
    if num_docs < 40:
        raise ValueError("num_docs must be at least 40 to cover topics and archetypes")
    if num_queries < 10:
        raise ValueError("num_queries must be at least 10")

    rng = np.random.default_rng(seed)
    num_topics = min(40, max(8, num_docs // 40))
    subtopics_per_topic = 3

    topic_centers = _unit_vectors(rng, num_topics, dim)
    subtopic_offsets = _unit_vectors(rng, num_topics * subtopics_per_topic, dim).reshape(
        num_topics, subtopics_per_topic, dim
    )

    topic_vocab: list[list[str]] = [
        [f"t{t:02d}_concept_{w}" for w in range(6)] for t in range(num_topics)
    ]

    auth_domains = [f"docs-{i:03d}.org" for i in range(max(12, num_topics // 2))]
    slop_domains = [f"top-seo-hub-{i:03d}.biz" for i in range(max(20, num_docs // 60))]
    spam_domains = [f"rank-farm-{i:03d}.xyz" for i in range(max(15, num_docs // 80))]

    n_good = max(num_topics, int(round(num_docs * 0.22)))
    n_indie = max(max(8, num_topics // 2), int(round(num_docs * 0.08)))
    n_spam = max(8, int(round(num_docs * 0.20)))
    n_slop = max(8, num_docs - n_good - n_indie - n_spam)

    archetypes = (
        ["authority_good"] * n_good
        + ["indie_gem"] * n_indie
        + ["ai_slop_clone"] * n_slop
        + ["vector_stuffing_spam"] * n_spam
    )
    rng.shuffle(archetypes)

    documents: list[GroundTruthDocument] = []
    docs_by_topic_sub: dict[tuple[int, int], list[GroundTruthDocument]] = {}
    indie_docs: list[GroundTruthDocument] = []
    good_docs: list[GroundTruthDocument] = []

    for doc_id, arch in enumerate(archetypes):
        topic_id = doc_id % num_topics
        sub_id = (doc_id // num_topics) % subtopics_per_topic
        center = topic_centers[topic_id]
        sub_vec = subtopic_offsets[topic_id, sub_id]
        t_words = topic_vocab[topic_id]

        if arch == "authority_good":
            authority = float(rng.uniform(0.55, 0.98))
            domain = auth_domains[(doc_id + topic_id) % len(auth_domains)]
            url = f"https://{domain}/topic-{topic_id}/spec-{doc_id}"
            noise = _unit_vectors(rng, 1, dim)[0]
            emb = _normalize(0.82 * center + 0.16 * sub_vec + 0.04 * noise)

            rare1 = f"err_0x{doc_id:04x}"
            rare2 = f"cve_{2024 + (doc_id % 3)}_{1000 + doc_id}"
            rare_tokens = (rare1, rare2)

            conn = rng.choice(_GOOD_CONNECTORS, size=5, replace=False)
            obs = _generate_unique_observations(rng, 5, f"val_t{topic_id}")
            words = [
                t_words[0],
                t_words[1 + (sub_id % 4)],
                conn[0],
                obs[0],
                rare1,
                conn[1],
                obs[1],
                t_words[5],
                conn[2],
                obs[2],
                rare2,
                conn[3],
                obs[3],
                conn[4],
                obs[4],
            ]
            text = " ".join(words)

        elif arch == "indie_gem":
            authority = 0.0
            domain = f"garden-{doc_id:04d}.indie.net"
            url = f"https://{domain}/notes/post-{doc_id}"
            gem_dir = _normalize(0.65 * sub_vec + 0.35 * _unit_vectors(rng, 1, dim)[0])
            emb = _normalize(0.76 * center + 0.24 * gem_dir)

            rare1 = f"gem_{doc_id:04x}_trace"
            rare2 = f"bench_{topic_id}_{int(rng.integers(100, 999))}"
            rare_tokens = (rare1, rare2)

            indie_w = rng.choice(_INDIE_CONNECTORS, size=5, replace=False)
            good_w = rng.choice(_GOOD_CONNECTORS, size=4, replace=False)
            obs = _generate_unique_observations(rng, 7, f"probe_s{sub_id}")
            words = [
                t_words[0],
                t_words[1 + (sub_id % 4)],
                indie_w[0],
                good_w[0],
                obs[0],
                rare1,
                indie_w[1],
                obs[1],
                good_w[1],
                obs[2],
                rare2,
                indie_w[2],
                obs[3],
                good_w[2],
                obs[4],
                indie_w[3],
                obs[5],
                indie_w[4],
                good_w[3],
                obs[6],
            ]
            text = " ".join(words)

        elif arch == "ai_slop_clone":
            authority = float(rng.uniform(0.40, 0.85))
            domain = slop_domains[(doc_id * 7 + topic_id) % len(slop_domains)]
            url = f"https://{domain}/guide/{topic_id}-{doc_id}"
            noise = _unit_vectors(rng, 1, dim)[0]
            emb = _normalize(0.92 * center + 0.08 * noise)
            rare_tokens = ()

            tmpl1 = _SLOP_TEMPLATES[doc_id % len(_SLOP_TEMPLATES)]
            tmpl2 = _SLOP_TEMPLATES[(doc_id + 2) % len(_SLOP_TEMPLATES)]
            tmpl3 = _SLOP_TEMPLATES[(doc_id + 4) % len(_SLOP_TEMPLATES)]
            text = (
                f"{tmpl1} {t_words[0]} {t_words[1]} {tmpl2} "
                f"{t_words[2]} {t_words[3]} {tmpl3} {t_words[0]} {t_words[4]}"
            )

        else:  # vector_stuffing_spam
            authority = float(rng.uniform(0.05, 0.45))
            domain = spam_domains[(doc_id * 11 + topic_id) % len(spam_domains)]
            url = f"https://{domain}/seo/{doc_id}"
            noise = _unit_vectors(rng, 1, dim)[0]
            # Vector intentionally parked close to topic center
            emb = _normalize(0.95 * center + 0.05 * noise)
            rare_tokens = ()

            # Repetitive keyword salad + off-topic words (high repetition, low coherence)
            other_t1 = (topic_id + 5) % num_topics
            other_t2 = (topic_id + 13) % num_topics
            salad = rng.choice(_STUFFING_WORDS, size=8, replace=True)
            repeated_phrase = f"{salad[0]} {salad[1]} {t_words[0]} {salad[2]}"
            text = " ".join(
                [
                    repeated_phrase,
                    repeated_phrase,
                    repeated_phrase,
                    topic_vocab[other_t1][0],
                    topic_vocab[other_t2][1],
                    " ".join(salad[3:]),
                    repeated_phrase,
                ]
            )

        doc = GroundTruthDocument(
            doc_id=doc_id,
            url=url,
            domain=domain,
            authority=authority,
            text=text,
            embedding=emb,
            archetype=arch,
            is_slop=arch in ("ai_slop_clone", "vector_stuffing_spam"),
            topic_id=topic_id,
            rare_tokens=rare_tokens,
        )
        documents.append(doc)
        if not doc.is_slop:
            docs_by_topic_sub.setdefault((topic_id, sub_id), []).append(doc)
            if arch == "indie_gem":
                indie_docs.append(doc)
            else:
                good_docs.append(doc)

    # Guarantee every topic has at least one non-slop doc
    if not indie_docs or not good_docs:
        raise RuntimeError("Benchmark generation failed to produce both good and indie docs")

    queries: list[Query] = []
    n_concept = int(round(num_queries * 0.40))
    n_rare = int(round(num_queries * 0.30))
    n_cold = num_queries - n_concept - n_rare
    q_types = ["conceptual"] * n_concept + ["rare_exact"] * n_rare + ["cold_start_indie"] * n_cold

    rare_pool = [d for d in documents if d.rare_tokens]

    for qid, q_type in enumerate(q_types):
        if q_type == "conceptual":
            topic_id = qid % num_topics
            sub_id = (qid // num_topics) % subtopics_per_topic
            cands = docs_by_topic_sub.get((topic_id, sub_id), [])
            if not cands:
                cands = [d for d in good_docs if d.topic_id == topic_id] or [good_docs[qid % len(good_docs)]]
                topic_id = cands[0].topic_id
            q_noise = _unit_vectors(rng, 1, dim)[0]
            q_vec = _normalize(
                0.80 * topic_centers[topic_id]
                + 0.16 * subtopic_offsets[topic_id, sub_id]
                + 0.06 * q_noise
            )
            t_words = topic_vocab[topic_id]
            q_tokens = (t_words[0], t_words[1 + (sub_id % 4)], t_words[5])
            rel: dict[int, int] = {}
            for d in documents:
                if d.is_slop or d.topic_id != topic_id:
                    continue
                if d in cands:
                    rel[d.doc_id] = 3
                else:
                    rel[d.doc_id] = 1
            q_text = " ".join(q_tokens)

        elif q_type == "rare_exact":
            target = rare_pool[(qid * 7) % len(rare_pool)]
            rare_tok = target.rare_tokens[0]
            q_noise = _unit_vectors(rng, 1, dim)[0]
            # Query leans toward topic + target direction, with realistic query drift
            q_vec = _normalize(0.86 * target.embedding + 0.14 * q_noise)
            t_words = topic_vocab[target.topic_id]
            q_tokens = (rare_tok, t_words[0], t_words[5])
            q_text = f"{t_words[0]} {rare_tok}"
            rel = {target.doc_id: 3}
            for d in documents:
                if d.doc_id != target.doc_id and not d.is_slop and d.topic_id == target.topic_id:
                    rel[d.doc_id] = 1

        else:  # cold_start_indie
            target = indie_docs[(qid * 5) % len(indie_docs)]
            rare_tok = target.rare_tokens[1] if len(target.rare_tokens) > 1 else target.rare_tokens[0]
            q_noise = _unit_vectors(rng, 1, dim)[0]
            q_vec = _normalize(0.88 * target.embedding + 0.12 * q_noise)
            t_words = topic_vocab[target.topic_id]
            q_tokens = (t_words[0], t_words[2], rare_tok)
            q_text = f"{t_words[0]} {rare_tok} {t_words[2]}"
            rel = {target.doc_id: 3}
            for d in documents:
                if d.doc_id != target.doc_id and not d.is_slop and d.topic_id == target.topic_id:
                    rel[d.doc_id] = 2 if d.archetype == "indie_gem" else 1

        queries.append(
            Query(
                query_id=qid,
                query_type=q_type,
                text=q_text,
                query_tokens=q_tokens,
                embedding=q_vec,
                relevance=rel,
            )
        )

    return BenchmarkDataset(documents=documents, queries=queries, dim=dim, seed=seed)


def _iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_external_benchmark(path: str | Path) -> BenchmarkDataset:
    """Load an external JSONL + NPY benchmark directory for real web corpus scaling.

    Expected directory layout:
      - docs.jsonl: {doc_id, url, domain, authority, text, archetype, is_slop, topic_id, rare_tokens}
      - embeddings.npy: float32 array of shape (N, D) matching docs.jsonl order
      - queries.jsonl: {query_id, query_type, text, query_tokens, relevance}
      - query_embeddings.npy: float32 array of shape (Q, D) matching queries.jsonl order
    """
    root = Path(path)
    doc_embs = np.load(root / "embeddings.npy", mmap_mode="r")
    q_embs = np.load(root / "query_embeddings.npy", mmap_mode="r")

    documents: list[GroundTruthDocument] = []
    for idx, row in enumerate(_iter_jsonl(root / "docs.jsonl")):
        documents.append(
            GroundTruthDocument(
                doc_id=int(row["doc_id"]),
                url=str(row["url"]),
                domain=str(row["domain"]),
                authority=float(row["authority"]),
                text=str(row["text"]),
                embedding=np.asarray(doc_embs[idx], dtype=np.float32),
                archetype=str(row["archetype"]),
                is_slop=bool(row["is_slop"]),
                topic_id=int(row.get("topic_id", 0)),
                rare_tokens=tuple(row.get("rare_tokens", ())),
            )
        )

    queries: list[Query] = []
    for idx, row in enumerate(_iter_jsonl(root / "queries.jsonl")):
        rel = {int(k): int(v) for k, v in row["relevance"].items()}
        queries.append(
            Query(
                query_id=int(row["query_id"]),
                query_type=str(row["query_type"]),
                text=str(row["text"]),
                query_tokens=tuple(row["query_tokens"]),
                embedding=np.asarray(q_embs[idx], dtype=np.float32),
                relevance=rel,
            )
        )

    dim = int(doc_embs.shape[1])
    return BenchmarkDataset(documents=documents, queries=queries, dim=dim, seed=0)
