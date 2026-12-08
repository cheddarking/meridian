"""Offline unit tests for scripts/build_real_corpus.py helpers."""

from __future__ import annotations

from collections import Counter

import numpy as np

from scripts.build_real_corpus import (
    build_vector_stuffing_text,
    extract_domain,
    extract_salient_keywords,
    find_rare_identifier,
    is_institutional_domain,
    is_mega_platform,
    order_indices_by_length,
    parse_slop_models,
    truncate_passage,
)


def test_extract_domain_and_classification() -> None:
    assert extract_domain("https://www.cs.stanford.edu/papers/abc") == "cs.stanford.edu"
    assert extract_domain("http://Blog.Example.IO:8080/notes/1") == "blog.example.io"
    assert extract_domain("ftp://files.example.org/test") is None
    assert extract_domain("not-a-url") is None

    assert is_institutional_domain("cs.stanford.edu")
    assert is_institutional_domain("en.wikipedia.org")
    assert is_institutional_domain("cdc.gov")
    assert not is_institutional_domain("alice-notebook.dev")

    assert is_mega_platform("reddit.com")
    assert is_mega_platform("old.reddit.com")
    assert not is_mega_platform("alice-notebook.dev")


def test_truncate_passage_sentence_boundary() -> None:
    s = "First complete sentence here. Second sentence follows cleanly. " + ("word " * 100)
    out = truncate_passage(s, max_chars=70)
    assert len(out) <= 70
    assert out.endswith("Second sentence follows cleanly.")


def test_vector_stuffing_and_rare_identifier_extraction() -> None:
    text = (
        "Latency spikes during epoll_wait77 calibration occurred at 14ms under sustained "
        "quic_rx_9b2f packet bursts across linux kernel socket buffers."
    )
    kws = extract_salient_keywords(text, limit=5)
    assert len(kws) > 0

    rng = np.random.default_rng(123)
    spam = build_vector_stuffing_text(text, rng)
    assert any(k in spam for k in kws)
    assert len(spam) > 80

    df = Counter({"latency": 40, "spikes": 25, "epoll_wait77": 1, "quic_rx_9b2f": 2, "kernel": 90})
    rare = find_rare_identifier(text, df)
    assert rare in {"epoll_wait77", "quic_rx_9b2f"}


def test_parse_slop_models_and_length_ordering() -> None:
    assert parse_slop_models(None, "Qwen/Qwen2.5-0.5B-Instruct") == [
        "Qwen/Qwen2.5-0.5B-Instruct"
    ]
    assert parse_slop_models(" ,  ", "fallback/model") == ["fallback/model"]
    assert parse_slop_models("modelA, modelB , ", "fallback") == ["modelA", "modelB"]

    prompts = ["long prompt text", "a", "medium len"]
    order = order_indices_by_length(prompts)
    assert [prompts[i] for i in order] == ["a", "medium len", "long prompt text"]

    # Simulate batched decode & restoration back to original prompt order
    sorted_outputs = [f"out({prompts[i]})" for i in order]
    restored = [""] * len(prompts)
    for orig_idx, text in zip(order, sorted_outputs):
        restored[orig_idx] = text
    assert restored == [f"out({p})" for p in prompts]
