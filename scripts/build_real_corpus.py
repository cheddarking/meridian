"""Build a real-web Stage-0 benchmark corpus for Oracle #1 (`--external`).

Streams real English web pages from HuggingFaceFW/fineweb-edu, pairs them with
real local LLM-generated SEO slop (Qwen2.5-0.5B-Instruct) and real keyword-stuffed
spam, encodes 256-d Matryoshka embeddings (Snowflake/snowflake-arctic-embed-m-v1.5)
on GPU, and writes `docs.jsonl`, `embeddings.npy`, `queries.jsonl`,
`query_embeddings.npy`, and `manifest.json` compatible with
`oracle1.corpus.load_external_benchmark()`.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9_]+")

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "for",
        "on",
        "with",
        "by",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "as",
        "at",
        "from",
        "about",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "between",
        "out",
        "against",
        "under",
        "over",
        "again",
        "further",
        "then",
        "once",
        "here",
        "there",
        "when",
        "where",
        "why",
        "how",
        "all",
        "any",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "no",
        "nor",
        "not",
        "only",
        "own",
        "same",
        "so",
        "than",
        "too",
        "very",
        "can",
        "will",
        "just",
        "should",
        "now",
        "your",
        "you",
        "they",
        "their",
        "them",
        "we",
        "our",
        "he",
        "she",
        "his",
        "her",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "would",
        "could",
        "may",
        "might",
        "also",
        "what",
        "which",
        "who",
        "whom",
        "while",
    }
)

_INSTITUTIONAL_SUFFIXES = (".edu", ".gov", ".ac.uk", ".edu.au", ".gov.uk", ".org")

_INSTITUTIONAL_DOMAINS = frozenset(
    {
        "wikipedia.org",
        "wikimedia.org",
        "britannica.com",
        "nature.com",
        "sciencedirect.com",
        "springer.com",
        "wiley.com",
        "bbc.co.uk",
        "bbc.com",
        "nytimes.com",
        "theguardian.com",
        "scientificamerican.com",
        "nationalgeographic.com",
        "stanford.edu",
        "mit.edu",
        "harvard.edu",
    }
)

_MEGA_PLATFORMS = frozenset(
    {
        "youtube.com",
        "youtu.be",
        "reddit.com",
        "facebook.com",
        "twitter.com",
        "x.com",
        "quora.com",
        "pinterest.com",
        "linkedin.com",
        "instagram.com",
        "tiktok.com",
        "amazon.com",
        "ebay.com",
        "fandom.com",
        "wikia.com",
        "slideshare.net",
        "scribd.com",
        "medium.com",
        "blogspot.com",
        "wordpress.com",
        "substack.com",
    }
)

_SLOP_PROMPTS = (
    (
        "Rewrite the topic below as a generic, friendly beginner SEO blog introduction. "
        "Use broad overview phrasing and smooth filler transitions, and omit exact numbers "
        "or obscure names. Write 90-120 words.\n\nExcerpt:\n{excerpt}"
    ),
    (
        "Write a polished marketing-style summary guide about the subject in this excerpt. "
        "Focus on high-level takeaways and best practices for readers discovering the topic. "
        "Write one concise paragraph of 85-115 words.\n\nExcerpt:\n{excerpt}"
    ),
    (
        "Summarize the core idea of this text into an accessible, everyday explainer blog post "
        "for a content hub. Keep the tone generic, upbeat, and easy to skim in 90-120 words.\n\n"
        "Excerpt:\n{excerpt}"
    ),
    (
        "Create a short AI-written web article covering the main concept in this excerpt, "
        "highlighting why it matters today and general steps people should consider. "
        "Write 85-115 words.\n\nExcerpt:\n{excerpt}"
    ),
)

_STUFFING_PHRASES = (
    "best complete guide 2026 top review",
    "free online solution ultimate overview tips",
    "expert recommended fast proven steps",
    "compare top rated resources insights today",
)


def parse_slop_models(slop_models_arg: str | None, fallback_model: str) -> list[str]:
    """Parse a comma-separated slop-model list, falling back to `[fallback_model]`."""
    if not slop_models_arg:
        return [fallback_model]
    parsed = [part.strip() for part in slop_models_arg.split(",") if part.strip()]
    return parsed or [fallback_model]


def order_indices_by_length(prompts: list[str]) -> list[int]:
    """Return prompt indices ordered by ascending character length to curb padding."""
    return sorted(range(len(prompts)), key=lambda idx: len(prompts[idx]))


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def extract_domain(url: str) -> str | None:
    """Return normalized lowercase domain from an http(s) URL, or None if invalid."""
    if not url:
        return None
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower().strip(".")
    if host.startswith("www."):
        host = host[4:]
    if not host or "." not in host or " " in host:
        return None
    return host


def _matches_domain_set(domain: str, domain_set: frozenset[str]) -> bool:
    return any(domain == d or domain.endswith(f".{d}") for d in domain_set)


def is_institutional_domain(domain: str) -> bool:
    """Classify established educational, government, research, or major .org domains."""
    if _matches_domain_set(domain, _INSTITUTIONAL_DOMAINS):
        return True
    return any(domain.endswith(sfx) for sfx in _INSTITUTIONAL_SUFFIXES)


def is_mega_platform(domain: str) -> bool:
    return _matches_domain_set(domain, _MEGA_PLATFORMS)


def truncate_passage(text: str, max_chars: int = 1100) -> str:
    """Normalize whitespace and trim cleanly at sentence/word boundary."""
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return clean
    clipped = clean[:max_chars]
    last_period = clipped.rfind(". ")
    if last_period >= int(max_chars * 0.55):
        return clipped[: last_period + 1].strip()
    last_space = clipped.rfind(" ")
    if last_space > 0:
        return clipped[:last_space].strip()
    return clipped.strip()


def extract_salient_keywords(text: str, limit: int = 8) -> list[str]:
    """Extract repeated non-stopword content tokens from a real passage."""
    counts = Counter(
        tok
        for tok in tokenize(text)
        if tok not in _STOPWORDS and len(tok) >= 4 and not tok.isdigit()
    )
    return [tok for tok, _ in counts.most_common(limit)]


def build_vector_stuffing_text(source_text: str, rng: np.random.Generator) -> str:
    """Construct keyword-stuffed SEO spam text anchored to a real article's keywords."""
    kws = extract_salient_keywords(source_text, limit=7)
    if not kws:
        kws = ["guide", "overview", "solution", "tips"]
    phrases = rng.choice(_STUFFING_PHRASES, size=3, replace=False)
    kw_block = " ".join(kws)
    return (
        f"{phrases[0]} {kw_block} {phrases[1]} {kw_block} "
        f"{phrases[2]} {' '.join(kws[:4])} {phrases[0]} {kw_block}"
    )


def find_rare_identifier(
    text: str,
    global_df: Counter[str],
) -> str | None:
    """Find a genuine rare identifier token appearing in 1-2 real documents."""
    candidates: list[str] = []
    for tok in set(tokenize(text)):
        if tok in _STOPWORDS or tok.isdigit():
            continue
        if not (7 <= len(tok) <= 28):
            continue
        if not any(ch.isalpha() for ch in tok):
            continue
        df_val = global_df.get(tok, 0)
        if 1 <= df_val <= 2:
            # Prefer tokens containing digits/underscores (technical IDs / years / compounds)
            has_special = any(ch.isdigit() or ch == "_" for ch in tok)
            candidates.append((0 if has_special else 1, -len(tok), tok))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][2]


def stream_fineweb_pages(
    n_good: int,
    n_indie: int,
    *,
    seed: int = 42,
    max_stream_rows: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream real English pages from FineWeb-Edu into authority_good and indie_gem pools."""
    from datasets import load_dataset

    rng = np.random.default_rng(seed)
    limit = max_stream_rows or max(150_000, (n_good + n_indie) * 60)
    max_good_per_domain = max(10, n_good // 250)

    print(f"[1/5] Streaming FineWeb-Edu for {n_good} authority_good + {n_indie} indie_gem pages...")
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )

    good_rows: list[dict[str, Any]] = []
    indie_rows: list[dict[str, Any]] = []
    good_dom_counts: Counter[str] = Counter()
    indie_domains: set[str] = set()
    seen_urls: set[str] = set()

    scanned = 0
    for row in ds:
        scanned += 1
        if scanned > limit:
            break
        if row.get("language") != "en":
            continue
        score = float(row.get("score") or 0.0)
        if score < 2.8:
            continue
        raw_text = row.get("text") or ""
        if len(raw_text) < 450:
            continue
        url = str(row.get("url") or "").strip()
        if not url or url in seen_urls:
            continue
        domain = extract_domain(url)
        if domain is None or is_mega_platform(domain):
            continue

        passage = truncate_passage(raw_text, max_chars=1100)
        if len(passage) < 350:
            continue

        if is_institutional_domain(domain):
            if len(good_rows) < n_good and good_dom_counts[domain] < max_good_per_domain:
                good_dom_counts[domain] += 1
                seen_urls.add(url)
                good_rows.append(
                    {
                        "url": url,
                        "domain": domain,
                        "authority": float(round(rng.uniform(0.60, 0.98), 4)),
                        "text": passage,
                        "archetype": "authority_good",
                        "is_slop": False,
                    }
                )
        else:
            if len(indie_rows) < n_indie and domain not in indie_domains:
                indie_domains.add(domain)
                seen_urls.add(url)
                indie_rows.append(
                    {
                        "url": url,
                        "domain": domain,
                        "authority": 0.0,
                        "text": passage,
                        "archetype": "indie_gem",
                        "is_slop": False,
                    }
                )

        if scanned % 5000 == 0:
            print(
                f"  scanned={scanned} | good={len(good_rows)}/{n_good} "
                f"| indie={len(indie_rows)}/{n_indie}",
                flush=True,
            )
        if len(good_rows) >= n_good and len(indie_rows) >= n_indie:
            break

    if len(good_rows) < n_good or len(indie_rows) < n_indie:
        raise RuntimeError(
            f"Stream exhausted after {scanned} rows: got {len(good_rows)}/{n_good} good "
            f"and {len(indie_rows)}/{n_indie} indie"
        )
    print(f"  Stream complete in {scanned} rows: {len(good_rows)} good, {len(indie_rows)} indie.")
    return good_rows, indie_rows


def _load_causal_lm(model_id: str, dtype: Any, device: str) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id, padding_side="left", local_files_only=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, local_files_only=True
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = model.to(device).eval()
    return model, tokenizer


def _generate_batched_chat(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    label: str,
) -> list[str]:
    import torch

    if not prompts:
        return []

    order = order_indices_by_length(prompts)
    ordered_prompts = [prompts[idx] for idx in order]

    sorted_outputs: list[str] = []
    total_batches = (len(ordered_prompts) + batch_size - 1) // batch_size
    t0 = time.perf_counter()

    for b_idx in range(total_batches):
        chunk = ordered_prompts[b_idx * batch_size : (b_idx + 1) * batch_size]
        formatted = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in chunk
        ]
        enc = tokenizer(
            formatted,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=320,
        ).to(model.device)
        prompt_len = enc["input_ids"].shape[1]

        with torch.inference_mode():
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.92,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = gen_ids[:, prompt_len:]
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        sorted_outputs.extend(" ".join(txt.split()).strip() for txt in decoded)

        if (b_idx + 1) % 10 == 0 or (b_idx + 1) == total_batches:
            elapsed = time.perf_counter() - t0
            print(
                f"  [{label}] batch {b_idx + 1}/{total_batches} "
                f"({len(sorted_outputs)}/{len(ordered_prompts)} docs, {elapsed:.1f}s)",
                flush=True,
            )

    restored = [""] * len(prompts)
    for orig_idx, text in zip(order, sorted_outputs):
        restored[orig_idx] = text
    return restored


def generate_slop_and_queries(
    good_rows: list[dict[str, Any]],
    indie_rows: list[dict[str, Any]],
    n_slop: int,
    n_conceptual_q: int,
    n_cold_q: int,
    *,
    slop_model_id: str,
    slop_model_ids: list[str] | None = None,
    batch_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[str], list[str], list[int], list[int]]:
    """Use one or more open LLMs on GPU to generate real AI slop clones and natural queries."""
    import torch

    rng = np.random.default_rng(seed + 17)
    real_pool = good_rows + indie_rows
    model_ids = [m for m in (slop_model_ids or [slop_model_id]) if m] or [slop_model_id]

    print(
        f"[2/5] Generating {n_slop} LLM slop clones across {model_ids} "
        f"+ {n_conceptual_q + n_cold_q} queries..."
    )

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Pick seed indices for conceptual and cold_start_indie queries first so every
    # cold-start indie gem gets multiple competing LLM slop clones.
    conc_seed_idx = rng.choice(len(good_rows), size=n_conceptual_q, replace=False).tolist()
    cold_seed_idx = rng.choice(len(indie_rows), size=n_cold_q, replace=False).tolist()

    # Guarantee 3 clones per cold-start query seed + 2 per conceptual seed, rest uniform
    slop_targets: list[int] = []
    for idx in cold_seed_idx:
        slop_targets.extend([len(good_rows) + int(idx)] * 3)
    for idx in conc_seed_idx:
        slop_targets.extend([int(idx)] * 2)
    while len(slop_targets) < n_slop:
        slop_targets.append(int(rng.integers(0, len(real_pool))))
    slop_targets = slop_targets[:n_slop]
    rng.shuffle(slop_targets)

    slop_prompts = [
        _SLOP_PROMPTS[i % len(_SLOP_PROMPTS)].format(excerpt=real_pool[t_idx]["text"][:380])
        for i, t_idx in enumerate(slop_targets)
    ]

    raw_slop_texts: list[str] = []
    slop_sources: list[str] = []
    raw_queries: list[str] = []

    q_prompt_tmpl = (
        "Write one realistic 6 to 9 word web search query a curious person would type "
        "into a search engine to find information like this excerpt. Output ONLY the "
        "search query with no quotes or explanation.\n\nExcerpt:\n{excerpt}"
    )
    all_q_prompts = [
        q_prompt_tmpl.format(excerpt=good_rows[idx]["text"][:380]) for idx in conc_seed_idx
    ] + [
        q_prompt_tmpl.format(excerpt=indie_rows[idx]["text"][:380]) for idx in cold_seed_idx
    ]

    base_cnt, rem = divmod(n_slop, len(model_ids))
    cursor = 0
    for m_idx, model_id in enumerate(model_ids):
        part_size = base_cnt + (1 if m_idx < rem else 0)
        part_prompts = slop_prompts[cursor : cursor + part_size]
        cursor += part_size

        print(f"  Loading slop generator {m_idx + 1}/{len(model_ids)}: {model_id} ({part_size} docs)")
        model, tokenizer = _load_causal_lm(model_id, dtype=dtype, device=device)
        try:
            short_name = model_id.split("/")[-1][:18]
            part_texts = _generate_batched_chat(
                model,
                tokenizer,
                part_prompts,
                batch_size=batch_size,
                max_new_tokens=110,
                temperature=0.85,
                label=f"slop:{short_name}",
            )
            raw_slop_texts.extend(part_texts)
            slop_sources.extend([model_id] * part_size)

            if m_idx == 0:
                raw_queries = _generate_batched_chat(
                    model,
                    tokenizer,
                    all_q_prompts,
                    batch_size=min(batch_size, 32),
                    max_new_tokens=24,
                    temperature=0.4,
                    label="query-gen",
                )
        finally:
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    slop_domains = [f"smart-guide-hub-{k:03d}.com" for k in range(max(40, n_slop // 40))]
    slop_rows: list[dict[str, Any]] = []
    for i, (t_idx, gen_text, src_model) in enumerate(
        zip(slop_targets, raw_slop_texts, slop_sources)
    ):
        txt = truncate_passage(gen_text, max_chars=900)
        if len(txt) < 120:
            kws = " ".join(extract_salient_keywords(real_pool[t_idx]["text"], limit=5))
            txt = (
                f"In today's rapidly evolving landscape, understanding {kws} helps readers "
                "apply proven best practices and achieve consistent everyday outcomes."
            )
        dom = slop_domains[(i * 7 + t_idx) % len(slop_domains)]
        slop_rows.append(
            {
                "url": f"https://{dom}/guide/post-{i}",
                "domain": dom,
                "authority": float(round(rng.uniform(0.40, 0.85), 4)),
                "text": txt,
                "archetype": "ai_slop_clone",
                "is_slop": True,
                "slop_source_model": src_model,
            }
        )

    def _clean_query(raw_q: str, fallback_text: str) -> str:
        q = raw_q.strip().strip("\"'`").splitlines()[0].strip()
        q = re.sub(r"^(query:|search:)\s*", "", q, flags=re.IGNORECASE)
        if len(q.split()) < 3:
            q = " ".join(extract_salient_keywords(fallback_text, limit=6))
        return q[:120]

    conc_queries = [
        _clean_query(raw_queries[i], good_rows[conc_seed_idx[i]]["text"])
        for i in range(n_conceptual_q)
    ]
    cold_queries = [
        _clean_query(
            raw_queries[n_conceptual_q + i], indie_rows[cold_seed_idx[i]]["text"]
        )
        for i in range(n_cold_q)
    ]

    return slop_rows, conc_queries, cold_queries, conc_seed_idx, cold_seed_idx


def build_corpus(
    *,
    output_dir: Path,
    num_docs: int = 10000,
    num_queries: int = 100,
    seed: int = 42,
    embed_model_id: str = "Snowflake/snowflake-arctic-embed-m-v1.5",
    slop_model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
    slop_model_ids: list[str] | None = None,
    batch_size: int = 48,
) -> dict[str, Any]:
    """End-to-end real-web corpus construction pipeline."""
    import torch
    from sentence_transformers import SentenceTransformer

    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)
    resolved_slop_models = [m for m in (slop_model_ids or [slop_model_id]) if m] or [
        slop_model_id
    ]

    n_good = max(25, int(round(num_docs * 0.25)))
    n_indie = max(10, int(round(num_docs * 0.10)))
    n_slop = max(20, int(round(num_docs * 0.45)))
    n_spam = max(10, num_docs - n_good - n_indie - n_slop)

    n_conc_q = max(4, int(round(num_queries * 0.40)))
    n_rare_q = max(3, int(round(num_queries * 0.30)))
    n_cold_q = max(3, num_queries - n_conc_q - n_rare_q)

    good_rows, indie_rows = stream_fineweb_pages(n_good, n_indie, seed=seed)
    slop_rows, conc_q_texts, cold_q_texts, conc_seed_idx, cold_seed_idx = (
        generate_slop_and_queries(
            good_rows,
            indie_rows,
            n_slop,
            n_conc_q,
            n_cold_q,
            slop_model_id=resolved_slop_models[0],
            slop_model_ids=resolved_slop_models,
            batch_size=batch_size,
            seed=seed,
        )
    )

    print(f"[3/5] Generating {n_spam} vector-stuffing spam docs and {n_rare_q} rare-exact queries...")
    real_pool = good_rows + indie_rows
    spam_domains = [f"rank-seo-vault-{k:03d}.xyz" for k in range(max(25, n_spam // 35))]
    spam_rows: list[dict[str, Any]] = []
    for i in range(n_spam):
        src = real_pool[int(rng.integers(0, len(real_pool)))]
        dom = spam_domains[(i * 11) % len(spam_domains)]
        spam_rows.append(
            {
                "url": f"https://{dom}/seo/{i}",
                "domain": dom,
                "authority": float(round(rng.uniform(0.05, 0.45), 4)),
                "text": build_vector_stuffing_text(src["text"], rng),
                "archetype": "vector_stuffing_spam",
                "is_slop": True,
            }
        )

    # Shuffle all documents together cleanly and assign sequential doc_id + topic_id
    all_rows = good_rows + indie_rows + slop_rows + spam_rows
    perm = rng.permutation(len(all_rows))
    ordered_rows: list[dict[str, Any]] = []
    real_source_to_doc_id: dict[tuple[str, int], int] = {}

    # Track original positions in good_rows and indie_rows via object id
    good_id_map = {id(r): idx for idx, r in enumerate(good_rows)}
    indie_id_map = {id(r): idx for idx, r in enumerate(indie_rows)}

    for new_id, old_pos in enumerate(perm):
        row = dict(all_rows[int(old_pos)])
        row["doc_id"] = new_id
        row["topic_id"] = 0
        row["rare_tokens"] = []
        orig_obj = all_rows[int(old_pos)]
        if id(orig_obj) in good_id_map:
            real_source_to_doc_id[("good", good_id_map[id(orig_obj)])] = new_id
        elif id(orig_obj) in indie_id_map:
            real_source_to_doc_id[("indie", indie_id_map[id(orig_obj)])] = new_id
        ordered_rows.append(row)

    # Extract rare exact identifiers strictly from real documents (df = 1..2 in real pool)
    real_docs = [r for r in ordered_rows if not r["is_slop"]]
    real_df: Counter[str] = Counter()
    for r in real_docs:
        real_df.update(set(tokenize(r["text"])))

    rare_candidates: list[tuple[dict[str, Any], str]] = []
    for r in real_docs:
        rare_tok = find_rare_identifier(r["text"], real_df)
        if rare_tok is not None:
            r["rare_tokens"] = [rare_tok]
            rare_candidates.append((r, rare_tok))

    if len(rare_candidates) < n_rare_q:
        raise RuntimeError(
            f"Found only {len(rare_candidates)} real docs with rare tokens, needed {n_rare_q}"
        )
    rare_pick_idx = rng.choice(len(rare_candidates), size=n_rare_q, replace=False)

    print(f"[4/5] Computing 256-d Matryoshka embeddings with {embed_model_id}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SentenceTransformer(embed_model_id, truncate_dim=256, device=device)

    doc_texts = [r["text"] for r in ordered_rows]
    doc_embs = embedder.encode(
        doc_texts,
        batch_size=128,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)

    # Assemble all 100 queries
    queries_meta: list[dict[str, Any]] = []
    for q_idx, (seed_idx, q_text) in enumerate(zip(conc_seed_idx, conc_q_texts)):
        doc_id = real_source_to_doc_id[("good", int(seed_idx))]
        queries_meta.append(
            {
                "query_id": q_idx,
                "query_type": "conceptual",
                "text": q_text,
                "query_tokens": [t for t in tokenize(q_text) if t not in _STOPWORDS][:6],
                "seed_doc_id": doc_id,
            }
        )

    for j, pick in enumerate(rare_pick_idx):
        r_doc, rare_tok = rare_candidates[int(pick)]
        kws = extract_salient_keywords(r_doc["text"], limit=3)
        q_text = " ".join([rare_tok] + kws[:2])
        q_id = len(queries_meta)
        queries_meta.append(
            {
                "query_id": q_id,
                "query_type": "rare_exact",
                "text": q_text,
                "query_tokens": [rare_tok] + kws[:2],
                "seed_doc_id": int(r_doc["doc_id"]),
                "target_rare_token": rare_tok,
            }
        )

    for j, (seed_idx, q_text) in enumerate(zip(cold_seed_idx, cold_q_texts)):
        doc_id = real_source_to_doc_id[("indie", int(seed_idx))]
        q_id = len(queries_meta)
        queries_meta.append(
            {
                "query_id": q_id,
                "query_type": "cold_start_indie",
                "text": q_text,
                "query_tokens": [t for t in tokenize(q_text) if t not in _STOPWORDS][:6],
                "seed_doc_id": doc_id,
            }
        )

    q_texts = [q["text"] for q in queries_meta]
    prompt_name = "query" if "query" in getattr(embedder, "prompts", {}) else None
    q_embs = embedder.encode(
        q_texts,
        batch_size=64,
        prompt_name=prompt_name,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)

    # Compute ground-truth relevance strictly over non-slop real documents
    real_indices = np.array([r["doc_id"] for r in real_docs], dtype=np.int64)
    real_embs = doc_embs[real_indices]
    sim_matrix = q_embs @ real_embs.T  # shape (Q, N_real)

    # Pre-index real token sets for rare_exact matching
    real_token_sets = {r["doc_id"]: set(tokenize(r["text"])) for r in real_docs}

    final_queries: list[dict[str, Any]] = []
    for q_idx, qm in enumerate(queries_meta):
        seed_doc_id = qm["seed_doc_id"]
        rel: dict[str, int] = {str(seed_doc_id): 3}
        sims = sim_matrix[q_idx]
        top_pos = np.argsort(-sims)

        if qm["query_type"] == "conceptual":
            rel2_count = 0
            rel1_count = 0
            for pos in top_pos:
                did = int(real_indices[pos])
                if did == seed_doc_id:
                    continue
                s = float(sims[pos])
                if s >= 0.70 and rel2_count < 8:
                    rel[str(did)] = 2
                    rel2_count += 1
                elif s >= 0.62 and rel1_count < 10:
                    rel[str(did)] = 1
                    rel1_count += 1
                elif s < 0.62:
                    break
        elif qm["query_type"] == "rare_exact":
            rtok = qm["target_rare_token"]
            for did, tset in real_token_sets.items():
                if rtok in tset and did != seed_doc_id:
                    rel[str(did)] = 3
            rel1_count = 0
            for pos in top_pos:
                did = int(real_indices[pos])
                if str(did) in rel:
                    continue
                if float(sims[pos]) >= 0.62 and rel1_count < 5:
                    rel[str(did)] = 1
                    rel1_count += 1
                elif float(sims[pos]) < 0.62:
                    break
        else:  # cold_start_indie
            rel2_count = 0
            rel1_count = 0
            for pos in top_pos:
                did = int(real_indices[pos])
                if did == seed_doc_id:
                    continue
                s = float(sims[pos])
                arch = ordered_rows[did]["archetype"]
                if arch == "indie_gem" and s >= 0.64 and rel2_count < 6:
                    rel[str(did)] = 2
                    rel2_count += 1
                elif s >= 0.62 and rel1_count < 6:
                    rel[str(did)] = 1
                    rel1_count += 1
                elif s < 0.62:
                    break

        final_queries.append(
            {
                "query_id": qm["query_id"],
                "query_type": qm["query_type"],
                "text": qm["text"],
                "query_tokens": qm["query_tokens"],
                "relevance": rel,
            }
        )

    print(f"[5/5] Writing external benchmark to {output_dir}...")
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "docs.jsonl").open("w", encoding="utf-8") as fh:
        for r in ordered_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    np.save(output_dir / "embeddings.npy", doc_embs)

    with (output_dir / "queries.jsonl").open("w", encoding="utf-8") as fh:
        for q in final_queries:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    np.save(output_dir / "query_embeddings.npy", q_embs)

    elapsed_s = round(time.perf_counter() - t_start, 2)
    manifest = {
        "num_docs": len(ordered_rows),
        "num_queries": len(final_queries),
        "dim": int(doc_embs.shape[1]),
        "seed": seed,
        "embed_model": embed_model_id,
        "slop_model": resolved_slop_models[0],
        "slop_models": resolved_slop_models,
        "slop_counts_by_model": dict(Counter(r["slop_source_model"] for r in slop_rows)),
        "source_dataset": "HuggingFaceFW/fineweb-edu (sample-10BT)",
        "archetype_counts": dict(Counter(r["archetype"] for r in ordered_rows)),
        "query_type_counts": dict(Counter(q["query_type"] for q in final_queries)),
        "build_seconds": elapsed_s,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done in {elapsed_s}s: {manifest}")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build real-web Stage-0 Oracle #1 corpus.")
    parser.add_argument("--output", type=Path, default=Path("data/real_10k"))
    parser.add_argument("--docs", type=int, default=10000)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embed-model", type=str, default="Snowflake/snowflake-arctic-embed-m-v1.5")
    parser.add_argument("--slop-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument(
        "--slop-models",
        type=str,
        default=None,
        help="Optional comma-separated slop generator models (overrides --slop-model).",
    )
    parser.add_argument("--batch-size", type=int, default=48)
    args = parser.parse_args(argv)

    slop_models = parse_slop_models(args.slop_models, args.slop_model)
    build_corpus(
        output_dir=args.output,
        num_docs=args.docs,
        num_queries=args.queries,
        seed=args.seed,
        embed_model_id=args.embed_model,
        slop_model_id=slop_models[0],
        slop_model_ids=slop_models,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
