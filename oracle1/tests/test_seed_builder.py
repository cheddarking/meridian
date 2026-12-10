"""Offline tests for the clean seed builder helpers and SQLite + MRD2 pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from oracle1.corpus import generate_benchmark
from oracle1.rust_bridge import MeridianIndex
from scripts.build_seed_corpus import (
    apply_authority_tiers,
    build_sqlite_index,
    extract_domain,
    extract_web_title,
    init_sqlite_db,
    is_clean_modern_web_url,
    should_keep_wikipedia_article,
)


def test_extract_web_title_headline_slug_and_fallbacks() -> None:
    # 1. Clean headline on first non-empty line
    t1 = extract_web_title(
        "\nUnderstanding Soil Microbiology in Gardens\n\nSoil microbes form networks...",
        "https://soilnotes.example/article/12",
        "soilnotes.example",
    )
    assert t1 == "Understanding Soil Microbiology in Gardens"

    # 2. Boilerplate first line falls back cleanly to humanized URL slug
    t2 = extract_web_title(
        "Skip to main content\nThis essay explains solar photovoltaics across residential roofs.",
        "https://energy-blog.example/2025/solar-panel-efficiency-basics.html",
        "energy-blog.example",
    )
    assert t2 == "Solar Panel Efficiency Basics"

    # 3. Numeric/UUID slug + long first paragraph falls back cleanly to crisp first sentence
    t3 = extract_web_title(
        "Privacy Policy\nPhotosynthesis turns sunlight into chemical energy inside chloroplasts. "
        "More text follows here to describe chlorophyll.",
        "https://example.org/posts/9928371",
        "example.org",
    )
    assert t3 == "Photosynthesis turns sunlight into chemical energy inside chloroplasts"


def test_wikipedia_filter_and_domain_extraction() -> None:
    long_body = "Scientific prose about astronomy and black holes. " * 40
    assert should_keep_wikipedia_article("Black hole", long_body) is True
    assert should_keep_wikipedia_article("List of astronomers", long_body) is False
    assert should_keep_wikipedia_article("Saturn (disambiguation)", long_body) is False
    assert should_keep_wikipedia_article("Short", "tiny stub") is False

    assert extract_domain("https://www.Nature.COM/articles/s123") == "www.nature.com"
    assert extract_domain("ftp://bad.example/file") is None


def test_modern_web_url_and_noise_title_filters() -> None:
    assert is_clean_modern_web_url("https://science.example.org/2025/black-holes", "science.example.org")
    assert not is_clean_modern_web_url("http://example.com/article", "example.com")
    assert not is_clean_modern_web_url("https://spam.info/post", "spam.info")
    assert not is_clean_modern_web_url("https://mirror.ru/page", "mirror.ru")
    assert not is_clean_modern_web_url("https://old.org/article.aspx", "old.org")
    assert not is_clean_modern_web_url("https://notes.tumblr.com/post/123", "notes.tumblr.com")
    assert not is_clean_modern_web_url("https://blog.org/tag/astronomy/", "blog.org")
    assert not is_clean_modern_web_url("https://site.org/?page_id=42", "site.org")

    t_date = extract_web_title(
        "Friday, October 12, 2012\nFollow @universetoday\nHow Binary Black Holes Form",
        "https://astro.example.org/2025/binary-black-holes",
        "astro.example.org",
    )
    assert t_date == "How Binary Black Holes Form"

    t_pipe = extract_web_title(
        "By Martyn Bull 26/05/2014\n|Institute||Home|\nThis article explains photosynthesis.",
        "https://bio.example.org/2025/photosynthesis-explained",
        "bio.example.org",
    )
    assert t_pipe == "Photosynthesis Explained"


def test_apply_authority_tiers_and_sqlite_mrd2_roundtrip(tmp_path: Path) -> None:
    ds = generate_benchmark(num_docs=80, num_queries=10, dim=64, seed=29)
    db_path = tmp_path / "docs.sqlite"
    emb_path = tmp_path / "embeddings.fp16.npy"

    emb_mm = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float16, shape=(80, 64))
    conn = init_sqlite_db(db_path, wal_mode=True)
    try:
        rows = []
        for i, doc in enumerate(ds.documents):
            emb_mm[i] = np.asarray(doc.embedding, dtype=np.float16)
            if i < 10:
                src = "wikipedia"
                dom = "en.wikipedia.org"
                url = f"https://en.wikipedia.org/wiki/Topic_{i}"
                title = f"Encyclopedia Article {i}"
            elif i < 20:
                src = "web"
                dom = "mit.edu"
                url = f"https://mit.edu/research/{i}"
                title = f"MIT Paper {i}"
            elif i < 40:
                src = "web"
                dom = "multi-hub.example"
                url = f"https://multi-hub.example/post/{i}"
                title = f"Multi Hub Article {i}"
            else:
                src = "web"
                dom = f"tiny-indie-{i}.net"
                url = f"https://{dom}/notes/{i}"
                title = f"Indie Field Note {i}"
            rows.append((i, title, url, dom, 0.5, src, f"{title}. {doc.text}"))

        emb_mm.flush()
        del emb_mm
        with conn:
            conn.executemany(
                "INSERT INTO docs (doc_id, title, url, domain, authority, source, text) "
                "VALUES (?, ?, ?, ?, ?, ?, ?);",
                rows,
            )

        counts = apply_authority_tiers(conn)
        assert counts["wikipedia"] == 10
        assert counts["web"] == 30
        assert counts["indie"] == 40
    finally:
        conn.close()

    manifest = build_sqlite_index(tmp_path, index_filename="index.mrd2")
    assert manifest["num_docs"] == 80
    assert manifest["bytes_per_page"] < 100.0
    assert (tmp_path / "index.mrd2").is_file()

    reloaded = MeridianIndex.deserialize((tmp_path / "index.mrd2").read_bytes())
    assert len(reloaded.doc_ids) == 80
    res = reloaded.search(ds.queries[0].embedding, ds.queries[0].query_tokens, top_k=10)
    assert len(res) > 0
