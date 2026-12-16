"""Live polite crawling (`meridian-crawl` FFI), signed MWI1 capsules, and HotDeltaStore."""

from __future__ import annotations

import ctypes
import email.utils
import hashlib
import html as html_lib
import json
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import numpy as np

from meridian_app.link_health import _SafeRedirectHandler, is_public_http_url
from oracle1.rust_rank_bridge import detect_prompt_injection_rust

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CRAWL_LIB_CANDIDATES = (
    _REPO_ROOT / "target" / "release" / "libmeridian_crawl.so",
    _REPO_ROOT / "target" / "debug" / "libmeridian_crawl.so",
)

HOT_DELTA_DOC_ID_BASE = 100_000_000
_CRAWL_USER_AGENT = "MeridianBot/0.2 (+https://meridian.local/bot)"
_DEFAULT_CAPSULE_SECRET = hashlib.blake2b(b"meridian-live-crawl-v1", digest_size=32).digest()
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_JSONLD_DATE_RE = re.compile(r'"datePublished"\s*:\s*"([^"]{8,40})"', re.IGNORECASE)
_OPENER = urllib.request.build_opener(_SafeRedirectHandler())
_MAX_FETCH_BYTES = 1_500_000


def _configure_crawl_lib(lib: ctypes.CDLL) -> None:
    c_u8 = ctypes.c_uint8
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u64 = ctypes.c_uint64
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_usize = ctypes.c_size_t
    c_usize_p = ctypes.POINTER(ctypes.c_size_t)
    c_i32 = ctypes.c_int32

    lib.meridian_crawl_check_robots.argtypes = [
        c_u8_p,
        c_usize,
        c_u8_p,
        c_usize,
        c_u8_p,
        c_usize,
        c_u8_p,
        c_f64_p,
    ]
    lib.meridian_crawl_check_robots.restype = c_i32

    lib.meridian_crawl_check_noindex.argtypes = [
        c_u8_p,
        c_usize,
        c_u8_p,
        c_usize,
        c_u8_p,
    ]
    lib.meridian_crawl_check_noindex.restype = c_i32

    lib.meridian_crawl_mint_capsule.argtypes = [
        c_u8_p,
        c_usize,
        c_u8_p,
        c_usize,
        c_u8_p,
        c_usize,
        c_u64,
        c_u64,
        c_u8,
        c_u8_p,
        c_u8_p,
        c_usize,
        c_usize_p,
        c_u64_p,
    ]
    lib.meridian_crawl_mint_capsule.restype = c_i32

    lib.meridian_crawl_verify_capsule.argtypes = [
        c_u8_p,
        c_usize,
        c_u8,
        c_u8_p,
        c_u8_p,
    ]
    lib.meridian_crawl_verify_capsule.restype = c_i32


def _load_crawl_lib() -> ctypes.CDLL:
    for path in _CRAWL_LIB_CANDIDATES:
        if path.is_file():
            lib = ctypes.CDLL(str(path))
            _configure_crawl_lib(lib)
            return lib
    raise FileNotFoundError(
        "Compiled Rust library `libmeridian_crawl.so` not found. "
        "Run `cargo build --release --workspace` from repo root."
    )


_CRAWL_LIB = _load_crawl_lib()
_EMPTY_U8 = (ctypes.c_uint8 * 1)()


def _bytes_buf(data: bytes) -> tuple[ctypes.POINTER(ctypes.c_uint8), int]:
    if not data:
        return ctypes.cast(_EMPTY_U8, ctypes.POINTER(ctypes.c_uint8)), 0
    arr = np.frombuffer(data, dtype=np.uint8)
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(data)


def check_robots_rust(
    robots_txt: str,
    path: str,
    *,
    user_agent: str = "MeridianBot",
) -> tuple[bool, float]:
    """Check `robots.txt` rules inside compiled Rust `meridian-crawl`."""
    r_p, r_n = _bytes_buf(robots_txt.encode("utf-8", errors="ignore"))
    u_p, u_n = _bytes_buf(user_agent.encode("utf-8", errors="ignore"))
    p_p, p_n = _bytes_buf(path.encode("utf-8", errors="ignore"))
    allowed = ctypes.c_uint8(1)
    delay = ctypes.c_double(0.0)
    rc = _CRAWL_LIB.meridian_crawl_check_robots(
        r_p,
        r_n,
        u_p,
        u_n,
        p_p,
        p_n,
        ctypes.byref(allowed),
        ctypes.byref(delay),
    )
    if rc != 0:
        raise RuntimeError(f"meridian_crawl_check_robots failed with rc={rc}")
    return bool(allowed.value), float(delay.value)


def check_noindex_rust(html_text: str, x_robots_tag: str = "") -> bool:
    """Detect HTML `<meta robots noindex>` or HTTP `X-Robots-Tag` inside compiled Rust."""
    h_p, h_n = _bytes_buf(html_text.encode("utf-8", errors="ignore"))
    x_p, x_n = _bytes_buf(x_robots_tag.encode("utf-8", errors="ignore"))
    blocked = ctypes.c_uint8(0)
    rc = _CRAWL_LIB.meridian_crawl_check_noindex(h_p, h_n, x_p, x_n, ctypes.byref(blocked))
    if rc != 0:
        raise RuntimeError(f"meridian_crawl_check_noindex failed with rc={rc}")
    return bool(blocked.value)


def mint_and_verify_capsule_rust(
    domain: str,
    url: str,
    text: str,
    *,
    epoch: int = 1,
    timestamp_unix: int | None = None,
    pow_bits: int = 12,
    secret: bytes | None = None,
) -> tuple[bytes, int]:
    """Mint, Hashcash-mine, sign, and round-trip verify an MWI1 capsule via Rust FFI."""
    sec = secret if secret is not None else _DEFAULT_CAPSULE_SECRET
    if len(sec) != 32:
        raise ValueError("Capsule secret must be 32 bytes")
    ts = int(timestamp_unix) if timestamp_unix is not None else int(time.time())

    d_p, d_n = _bytes_buf(domain.encode("utf-8"))
    u_p, u_n = _bytes_buf(url.encode("utf-8"))
    t_b = text.encode("utf-8")
    t_p, t_n = _bytes_buf(t_b)
    sec_arr = np.frombuffer(sec, dtype=np.uint8)
    s_p = sec_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    cap = max(4096, len(t_b) + len(url.encode("utf-8")) + 1024)
    out_buf = (ctypes.c_uint8 * cap)()
    out_len = ctypes.c_size_t(0)
    out_hashes = ctypes.c_uint64(0)

    rc = _CRAWL_LIB.meridian_crawl_mint_capsule(
        d_p,
        d_n,
        u_p,
        u_n,
        t_p,
        t_n,
        int(epoch),
        ts,
        int(pow_bits),
        s_p,
        ctypes.cast(out_buf, ctypes.POINTER(ctypes.c_uint8)),
        cap,
        ctypes.byref(out_len),
        ctypes.byref(out_hashes),
    )
    if rc == -2 and int(out_len.value) > cap:
        cap = int(out_len.value)
        out_buf = (ctypes.c_uint8 * cap)()
        rc = _CRAWL_LIB.meridian_crawl_mint_capsule(
            d_p,
            d_n,
            u_p,
            u_n,
            t_p,
            t_n,
            int(epoch),
            ts,
            int(pow_bits),
            s_p,
            ctypes.cast(out_buf, ctypes.POINTER(ctypes.c_uint8)),
            cap,
            ctypes.byref(out_len),
            ctypes.byref(out_hashes),
        )
    if rc != 0:
        raise RuntimeError(f"meridian_crawl_mint_capsule failed with rc={rc}")
    return bytes(out_buf[: int(out_len.value)]), int(out_hashes.value)


def verify_capsule_wire_rust(
    wire: bytes,
    *,
    min_pow_bits: int = 12,
    secret: bytes | None = None,
) -> bool:
    """Verify MWI1 Hashcash PoW + content digest + signature via Rust FFI."""
    sec = secret if secret is not None else _DEFAULT_CAPSULE_SECRET
    if len(sec) != 32:
        raise ValueError("Capsule secret must be 32 bytes")
    w_p, w_n = _bytes_buf(wire)
    sec_arr = np.frombuffer(sec, dtype=np.uint8)
    s_p = sec_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    valid = ctypes.c_uint8(0)
    rc = _CRAWL_LIB.meridian_crawl_verify_capsule(
        w_p,
        w_n,
        int(min_pow_bits),
        s_p,
        ctypes.byref(valid),
    )
    if rc != 0:
        return False
    return bool(valid.value)


@dataclass(frozen=True)
class CrawledArticle:
    """Clean normalized article ready for MWI1 capsule minting & HotDeltaStore ingest."""

    url: str
    domain: str
    title: str
    text: str
    published_ts: int
    authority: float = 0.70
    source: str = "live_delta"


def _parse_date_to_unix(raw: str) -> int:
    text = str(raw or "").strip()
    if not text:
        return 0
    iso_cand = text.replace("Z", "+00:00")
    for candidate in (iso_cand, iso_cand[:10]):
        try:
            dt = datetime.fromisoformat(candidate)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            ts = int(dt.timestamp())
            return ts if ts > 0 else 0
        except ValueError:
            pass
    try:
        dt = email.utils.parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        ts = int(dt.timestamp())
        return ts if ts > 0 else 0
    except (TypeError, ValueError):
        pass
    m = re.search(r"\b(20\d{2}|199\d)(?:[-/](\d{1,2})(?:[-/](\d{1,2}))?)?\b", text)
    if m:
        y = int(m.group(1))
        max_yr = datetime.now(UTC).year
        if not (1995 <= y <= max_yr):
            return 0
        mo = max(1, min(12, int(m.group(2) or 1)))
        d = max(1, min(28, int(m.group(3) or 1)))
        return int(datetime(y, mo, d, tzinfo=UTC).timestamp())
    return 0


def _clean_html_fragment(raw: str) -> str:
    txt = _TAG_STRIP_RE.sub(" ", str(raw or ""))
    return _WHITESPACE_RE.sub(" ", html_lib.unescape(txt)).strip()


def _http_fetch_bytes(
    url: str,
    *,
    timeout_s: float = 6.0,
    accept: str = "text/html,application/xml,application/json;q=0.9,*/*;q=0.8",
) -> tuple[int, dict[str, str], bytes]:
    if not is_public_http_url(url):
        raise ValueError(f"Blocked non-public URL: {url}")
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _CRAWL_USER_AGENT,
            "Accept": accept,
        },
        method="GET",
    )
    with _OPENER.open(req, timeout=timeout_s) as resp:
        raw = resp.read(_MAX_FETCH_BYTES)
        headers = {k.lower(): str(v) for k, v in resp.headers.items()}
        status = int(getattr(resp, "status", 200) or 200)
        return status, headers, raw


class _ArticleHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.meta_dates: list[str] = []
        self.og_title: str = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        attr_map = {k.lower(): (v or "").strip() for k, v in attrs}
        if low in ("script", "style", "noscript", "svg", "nav", "footer", "header"):
            self._skip_depth += 1
        elif low == "title":
            self._in_title = True
        elif low == "meta":
            key = (attr_map.get("property") or attr_map.get("name") or "").lower()
            content = attr_map.get("content", "")
            if content and key in (
                "article:published_time",
                "article:modified_time",
                "og:updated_time",
                "dc.date",
                "dc.date.issued",
                "pubdate",
                "publishdate",
                "date",
                "citation_publication_date",
                "citation_date",
            ):
                self.meta_dates.append(content)
            elif content and key == "og:title" and not self.og_title:
                self.og_title = content
        elif low == "time" and attr_map.get("datetime"):
            self.meta_dates.append(attr_map["datetime"])

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in ("script", "style", "noscript", "svg", "nav", "footer", "header"):
            if self._skip_depth > 0:
                self._skip_depth -= 1
        elif low == "title":
            self._in_title = False
        elif low in ("p", "h1", "h2", "h3", "li", "article", "section") and self._skip_depth == 0:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        elif self._skip_depth == 0:
            cleaned = data.strip()
            if cleaned:
                self.text_parts.append(cleaned + " ")


def crawl_url_polite(
    url: str,
    *,
    fetch_fn: Callable[[str], tuple[int, dict[str, str], bytes]] | None = None,
    robots_cache: dict[str, str] | None = None,
    allow_non_public_for_tests: bool = False,
) -> tuple[CrawledArticle | None, str]:
    """Fetch a single URL politely respecting SSRF safety, robots.txt, noindex, and injections."""
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None, "invalid_url"
    if not allow_non_public_for_tests and not is_public_http_url(url):
        return None, "blocked_non_public"

    fetcher = fetch_fn if fetch_fn is not None else _http_fetch_bytes
    host = (parsed.hostname or "").lower()
    origin = f"{parsed.scheme}://{parsed.netloc}"
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    robots_txt = ""
    if robots_cache is not None and origin in robots_cache:
        robots_txt = robots_cache[origin]
    else:
        try:
            r_status, _, r_raw = fetcher(f"{origin}/robots.txt")
            if 200 <= r_status < 400:
                robots_txt = r_raw.decode("utf-8", errors="ignore")
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError):
            robots_txt = ""
        if robots_cache is not None:
            robots_cache[origin] = robots_txt

    allowed, _ = check_robots_rust(robots_txt, path, user_agent="MeridianBot")
    if not allowed:
        return None, "blocked_by_robots"

    try:
        status, headers, raw = fetcher(url)
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError):
        return None, "fetch_error"
    if status < 200 or status >= 400 or not raw:
        return None, f"http_{status}"

    x_robots = headers.get("x-robots-tag", "")
    html_text = raw.decode("utf-8", errors="replace")
    if check_noindex_rust(html_text, x_robots):
        return None, "blocked_by_noindex"

    parser = _ArticleHTMLParser()
    parser.feed(html_text)
    parser.close()

    title = _WHITESPACE_RE.sub(" ", "".join(parser.title_parts)).strip() or parser.og_title or host
    body_text = _WHITESPACE_RE.sub(" ", "".join(parser.text_parts)).strip()
    if len(body_text) < 120:
        return None, "too_short"
    if detect_prompt_injection_rust(body_text):
        return None, "blocked_by_injection"

    pub_ts = 0
    for d_str in parser.meta_dates:
        pub_ts = _parse_date_to_unix(d_str)
        if pub_ts > 0:
            break
    if pub_ts == 0:
        m = _JSONLD_DATE_RE.search(html_text)
        if m:
            pub_ts = _parse_date_to_unix(m.group(1))
    if pub_ts == 0:
        m_url = re.search(r"/(20\d{2})[-/](\d{1,2})(?:[-/](\d{1,2}))?", url)
        if m_url:
            pub_ts = _parse_date_to_unix(m_url.group(0).strip("/"))

    norm_dom = host[4:] if host.startswith("www.") else host
    return (
        CrawledArticle(
            url=url.strip(),
            domain=norm_dom,
            title=title[:180],
            text=body_text[:1350],
            published_ts=pub_ts,
            authority=0.45,
            source="live_delta",
        ),
        "ok",
    )


def fetch_rss_feed_items(
    feed_url: str,
    max_items: int = 10,
    *,
    fetch_fn: Callable[[str], tuple[int, dict[str, str], bytes]] | None = None,
    allow_non_public_for_tests: bool = False,
) -> list[CrawledArticle]:
    """Parse an RSS 2.0 or Atom feed into normalized `CrawledArticle` objects."""
    if not allow_non_public_for_tests and not is_public_http_url(feed_url):
        return []
    fetcher = fetch_fn if fetch_fn is not None else _http_fetch_bytes
    try:
        status, _, raw = fetcher(feed_url)
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError):
        return []
    if status < 200 or status >= 400 or not raw:
        return []

    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return []

    out: list[CrawledArticle] = []
    # RSS 2.0 <item> or Atom <entry>
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    items = root.findall(".//item")
    is_atom = False
    if not items:
        items = root.findall(".//atom:entry", ns) or root.findall(".//entry")
        is_atom = True

    for node in items[: max(1, int(max_items))]:
        if is_atom:
            title = _clean_html_fragment(
                node.findtext("{http://www.w3.org/2005/Atom}title")
                or node.findtext("title")
                or ""
            )
            link_el = node.find("{http://www.w3.org/2005/Atom}link") or node.find("link")
            link = str(link_el.attrib.get("href", "")).strip() if link_el is not None else ""
            if not link:
                link = (
                    node.findtext("{http://www.w3.org/2005/Atom}id")
                    or node.findtext("id")
                    or ""
                ).strip()
            body = _clean_html_fragment(
                node.findtext("{http://www.w3.org/2005/Atom}summary")
                or node.findtext("{http://www.w3.org/2005/Atom}content")
                or node.findtext("summary")
                or ""
            )
            dt_str = (
                node.findtext("{http://www.w3.org/2005/Atom}published")
                or node.findtext("{http://www.w3.org/2005/Atom}updated")
                or node.findtext("published")
                or node.findtext("updated")
                or ""
            )
        else:
            title = _clean_html_fragment(node.findtext("title") or "")
            link = (node.findtext("link") or "").strip()
            body = _clean_html_fragment(node.findtext("description") or "")
            dt_str = node.findtext("pubDate") or ""

        if not link.startswith(("https://", "http://")) or len(body) < 80:
            continue
        if detect_prompt_injection_rust(body):
            continue
        host = (urllib.parse.urlparse(link).hostname or "").lower()
        norm_dom = host[4:] if host.startswith("www.") else host
        out.append(
            CrawledArticle(
                url=link,
                domain=norm_dom,
                title=title[:180] or norm_dom,
                text=body[:1350],
                published_ts=_parse_date_to_unix(dt_str),
                authority=0.55,
                source="live_delta",
            )
        )
    return out


_QUERY_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "what",
        "how",
        "why",
        "when",
        "where",
        "which",
        "about",
        "into",
        "research",
        "study",
        "studies",
        "paper",
        "papers",
        "article",
        "articles",
        "latest",
        "recent",
        "news",
        "guide",
        "beginner",
    }
)


def _core_topic_keywords(topic: str) -> list[str]:
    tokens = [t for t in _TOKEN_RE.findall(topic.lower()) if len(t) >= 3]
    filtered = [t for t in tokens if t not in _QUERY_STOPWORDS]
    dedup: list[str] = []
    for tok in filtered or tokens:
        if tok not in dedup:
            dedup.append(tok)
    return dedup[:6]


def filter_and_rank_topic_articles(
    articles: Sequence[CrawledArticle],
    topic: str,
    max_results: int = 12,
    *,
    current_year: int | None = None,
) -> list[CrawledArticle]:
    """Enforce on-topic keyword matches, reject invalid future years, and rank newest first."""
    max_yr = int(current_year) if current_year is not None else datetime.now(UTC).year
    max_valid_ts = int(datetime(max_yr, 12, 31, 23, 59, 59, tzinfo=UTC).timestamp())
    core = _core_topic_keywords(topic)
    min_hits = min(2, len(core)) if core else 0

    scored: list[tuple[int, int, CrawledArticle]] = []
    for art in articles:
        if art.published_ts > max_valid_ts:
            continue
        if core:
            hay_tokens = set(_TOKEN_RE.findall(f"{art.title} {art.text}".lower()))
            hits = sum(1 for kw in core if kw in hay_tokens)
            if hits < min_hits:
                continue
        else:
            hits = 0
        scored.append((hits, int(art.published_ts), art))

    scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    unique: list[CrawledArticle] = []
    for _, _, art in scored:
        tkey = re.sub(r"[^a-z0-9]+", "", art.title.lower())
        if art.url in seen_urls or (tkey and tkey in seen_titles):
            continue
        seen_urls.add(art.url)
        if tkey:
            seen_titles.add(tkey)
        unique.append(art)
        if len(unique) >= int(max_results):
            break
    return unique


def _fetch_pubmed_topic(topic: str, limit: int) -> list[CrawledArticle]:
    core = _core_topic_keywords(topic)
    term_expr = " AND ".join(f"{kw}[Title/Abstract]" for kw in core) if core else topic
    q = urllib.parse.quote_plus(term_expr)
    esearch_url = (
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        f"?db=pubmed&term={q}&sort=pub+date&retmax={limit}&retmode=json"
    )
    st, _, raw = _http_fetch_bytes(esearch_url, timeout_s=6.0, accept="application/json")
    if st != 200:
        return []
    pmids = (json.loads(raw.decode("utf-8", errors="ignore")).get("esearchresult") or {}).get(
        "idlist"
    ) or []
    if not pmids:
        return []
    ids_arg = ",".join(str(pid) for pid in pmids[:limit])
    efetch_url = (
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=pubmed&id={ids_arg}&retmode=xml"
    )
    st2, _, xml_raw = _http_fetch_bytes(efetch_url, timeout_s=7.0, accept="application/xml")
    if st2 != 200:
        return []
    max_yr = datetime.now(UTC).year
    root = ET.fromstring(xml_raw)
    articles: list[CrawledArticle] = []
    for art in root.findall(".//PubmedArticle"):
        pmid = (art.findtext(".//MedlineCitation/PMID") or "").strip()
        if not pmid:
            continue
        title_el = art.find(".//Article/ArticleTitle")
        title = _WHITESPACE_RE.sub(
            " ", "".join(title_el.itertext()) if title_el is not None else ""
        ).strip()
        abs_parts = [
            _WHITESPACE_RE.sub(" ", "".join(el.itertext())).strip()
            for el in art.findall(".//Abstract/AbstractText")
        ]
        abstract = " ".join(p for p in abs_parts if p).strip()
        journal = _WHITESPACE_RE.sub(
            " ", art.findtext(".//Journal/Title") or "PubMed"
        ).strip()
        if len(abstract) < 100 or not title:
            continue

        pub_ts = 0
        for date_node in (
            art.find(".//PubmedData/History/PubMedPubDate[@PubStatus='pubmed']"),
            art.find(".//Article/ArticleDate"),
            art.find(".//JournalIssue/PubDate"),
        ):
            if date_node is None:
                continue
            y_txt = (date_node.findtext("Year") or "").strip()
            m_txt = (date_node.findtext("Month") or "1").strip()
            d_txt = (date_node.findtext("Day") or "1").strip()
            if y_txt.isdigit() and 1995 <= int(y_txt) <= max_yr:
                pub_ts = _parse_date_to_unix(f"{y_txt}-{m_txt}-{d_txt}")
                if pub_ts > 0:
                    break
        if pub_ts == 0:
            continue
        dt_label = datetime.fromtimestamp(pub_ts, tz=UTC).strftime("%B %d, %Y")
        full_text = f"Published: {dt_label} ({journal}). {abstract}"
        if detect_prompt_injection_rust(full_text):
            continue
        articles.append(
            CrawledArticle(
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                domain="pubmed.ncbi.nlm.nih.gov",
                title=title[:180],
                text=full_text[:1350],
                published_ts=pub_ts,
                authority=0.80,
                source="live_delta",
            )
        )
    return articles


def _fetch_arxiv_topic(topic: str, limit: int) -> list[CrawledArticle]:
    core = _core_topic_keywords(topic)
    expr = " AND ".join(f"all:{kw}" for kw in core) if core else f"all:{topic}"
    q = urllib.parse.quote_plus(expr)
    url = (
        f"https://export.arxiv.org/api/query?search_query={q}"
        f"&start=0&max_results={limit}&sortBy=submittedDate&sortOrder=descending"
    )
    items = fetch_rss_feed_items(url, max_items=limit, allow_non_public_for_tests=True)
    fixed: list[CrawledArticle] = []
    for item in items:
        clean_url = item.url.replace("http://arxiv.org/", "https://arxiv.org/", 1)
        dt_label = (
            datetime.fromtimestamp(item.published_ts, tz=UTC).strftime("%B %d, %Y")
            if item.published_ts > 0
            else "Recent"
        )
        txt = f"Published: {dt_label} (arXiv preprint). {item.text}"
        fixed.append(
            CrawledArticle(
                url=clean_url,
                domain="arxiv.org",
                title=item.title,
                text=txt[:1350],
                published_ts=item.published_ts,
                authority=0.78,
                source="live_delta",
            )
        )
    return fixed


def _fetch_crossref_topic(topic: str, limit: int) -> list[CrawledArticle]:
    core = _core_topic_keywords(topic)
    q = urllib.parse.quote_plus(" ".join(core) if core else topic)
    now_dt = datetime.now(UTC)
    max_yr = now_dt.year
    from_date = f"{max(2020, max_yr - 2)}-01-01"
    until_date = now_dt.strftime("%Y-%m-%d")
    url = (
        f"https://api.crossref.org/works?query.bibliographic={q}"
        f"&sort=relevance&rows={limit}"
        f"&filter=has-abstract:true,from-pub-date:{from_date},until-pub-date:{until_date}"
    )
    st, _, raw = _http_fetch_bytes(url, timeout_s=6.0, accept="application/json")
    if st != 200:
        return []
    items = ((json.loads(raw.decode("utf-8", errors="ignore")).get("message") or {}).get("items")) or []
    out: list[CrawledArticle] = []
    for row in items:
        raw_url = str(row.get("URL") or "").strip()
        if raw_url.startswith("http://dx.doi.org/"):
            raw_url = raw_url.replace("http://dx.doi.org/", "https://doi.org/", 1)
        elif raw_url.startswith("http://doi.org/"):
            raw_url = raw_url.replace("http://doi.org/", "https://doi.org/", 1)
        if not raw_url.startswith("https://"):
            continue
        titles = row.get("title") or []
        title = _clean_html_fragment(str(titles[0])) if titles else ""
        abstract = _clean_html_fragment(str(row.get("abstract") or ""))
        if not title or len(abstract) < 100:
            continue

        pub_ts = 0
        for key in ("published-online", "published-print", "published", "issued"):
            parts = ((row.get(key) or {}).get("date-parts") or [[]])[0]
            if parts and 1995 <= int(parts[0]) <= max_yr:
                y = int(parts[0])
                mo = max(1, min(12, int(parts[1]) if len(parts) > 1 else 1))
                d = max(1, min(28, int(parts[2]) if len(parts) > 2 else 1))
                cand_ts = int(datetime(y, mo, d, tzinfo=UTC).timestamp())
                if cand_ts <= int(now_dt.timestamp()) + 86400:
                    pub_ts = cand_ts
                    break
        if pub_ts == 0:
            continue
        host = (urllib.parse.urlparse(raw_url).hostname or "doi.org").lower()
        norm_dom = host[4:] if host.startswith("www.") else host
        dt_label = datetime.fromtimestamp(pub_ts, tz=UTC).strftime("%B %d, %Y")
        full_text = f"Published: {dt_label}. {abstract}"
        if detect_prompt_injection_rust(full_text):
            continue
        out.append(
            CrawledArticle(
                url=raw_url,
                domain=norm_dom,
                title=title[:180],
                text=full_text[:1350],
                published_ts=pub_ts,
                authority=0.76,
                source="live_delta",
            )
        )
    return out


def fetch_fresh_research_for_topic(
    topic: str,
    max_results: int = 12,
) -> list[CrawledArticle]:
    """Concurrently fetch fresh recent articles from open public scholarly endpoints."""
    clean_topic = topic.strip()
    if not clean_topic:
        return []
    per_source = max(6, min(16, int(max_results)))

    def _safe_run(fn: Callable[[str, int], list[CrawledArticle]]) -> list[CrawledArticle]:
        try:
            return fn(clean_topic, per_source)
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [
            pool.submit(_safe_run, _fetch_pubmed_topic),
            pool.submit(_safe_run, _fetch_arxiv_topic),
            pool.submit(_safe_run, _fetch_crossref_topic),
        ]
        combined: list[CrawledArticle] = []
        for fut in futs:
            combined.extend(fut.result())

    return filter_and_rank_topic_articles(combined, clean_topic, max_results=int(max_results))


class HotDeltaStore:
    """Thread-safe persistent SQLite store for freshly crawled pages (`doc_id >= 100,000,000`)."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._vec_ids: list[int] = []
        self._vec_ts: list[int] = []
        self._vec_shards: list[int] = []
        self._vec_tokens: list[frozenset[str]] = []
        self._vec_mdl: dict[int, float] = {}
        self._vec_matrix: np.ndarray | None = None
        if self._db_path.is_file():
            with self._lock:
                self._ensure_open_unlocked()
                self._reload_cache_unlocked()

    def _ensure_open_unlocked(self) -> sqlite3.Connection:
        if self._conn is None:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self._db_path), timeout=30.0, check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hot_docs (
                    doc_id INTEGER PRIMARY KEY,
                    url TEXT UNIQUE NOT NULL,
                    domain TEXT NOT NULL,
                    title TEXT NOT NULL,
                    text TEXT NOT NULL,
                    authority REAL NOT NULL,
                    source TEXT NOT NULL,
                    published_ts INTEGER NOT NULL,
                    shard_id INTEGER NOT NULL,
                    mdl REAL NOT NULL,
                    embedding BLOB NOT NULL,
                    capsule_wire BLOB NOT NULL,
                    pow_bits INTEGER NOT NULL,
                    ingested_ts INTEGER NOT NULL
                );
                """
            )
            conn.commit()
            self._conn = conn
        return self._conn

    def _reload_cache_unlocked(self) -> None:
        if self._conn is None:
            return
        rows = self._conn.execute(
            "SELECT doc_id, title, text, published_ts, shard_id, mdl, embedding "
            "FROM hot_docs ORDER BY doc_id;"
        ).fetchall()
        ids: list[int] = []
        ts_list: list[int] = []
        shards: list[int] = []
        toks: list[frozenset[str]] = []
        mdl_map: dict[int, float] = {}
        vecs: list[np.ndarray] = []
        for did, title, text, pub_ts, sid, mdl, emb_blob in rows:
            arr = np.frombuffer(emb_blob, dtype=np.float32).copy()
            if arr.size == 0:
                continue
            nrm = float(np.linalg.norm(arr))
            if nrm > 1e-12:
                arr /= nrm
            ids.append(int(did))
            ts_list.append(int(pub_ts))
            shards.append(int(sid))
            mdl_map[int(did)] = float(mdl)
            t_set = frozenset(t for t in _TOKEN_RE.findall(f"{title} {text}".lower()) if len(t) >= 3)
            toks.append(t_set)
            vecs.append(arr)

        self._vec_ids = ids
        self._vec_ts = ts_list
        self._vec_shards = shards
        self._vec_tokens = toks
        self._vec_mdl = mdl_map
        self._vec_matrix = np.vstack(vecs).astype(np.float32) if vecs else None

    def count(self) -> int:
        with self._lock:
            return len(self._vec_ids)

    def get_mdl(self, doc_id: int) -> float:
        with self._lock:
            return self._vec_mdl.get(int(doc_id), 0.78)

    def filter_indie_ids(self, doc_ids: Sequence[int]) -> list[int]:
        ids = [int(x) for x in doc_ids if int(x) >= HOT_DELTA_DOC_ID_BASE]
        if not ids:
            return []
        with self._lock:
            if self._conn is None:
                return []
            placeholders = ",".join("?" for _ in ids)
            rows = self._conn.execute(
                f"SELECT doc_id FROM hot_docs WHERE doc_id IN ({placeholders}) AND authority = 0.0;",
                ids,
            ).fetchall()
            indie_set = {int(r[0]) for r in rows}
            return [did for did in ids if did in indie_set]

    def get_many(self, doc_ids: Sequence[int]) -> dict[int, dict[str, Any]]:
        ids = [int(x) for x in doc_ids if int(x) >= HOT_DELTA_DOC_ID_BASE]
        if not ids:
            return {}
        with self._lock:
            if self._conn is None:
                return {}
            placeholders = ",".join("?" for _ in ids)
            rows = self._conn.execute(
                f"SELECT doc_id, title, url, domain, authority, source, text, published_ts "
                f"FROM hot_docs WHERE doc_id IN ({placeholders});",
                ids,
            ).fetchall()
            out: dict[int, dict[str, Any]] = {}
            for did, title, url, dom, auth, src, text, pub_ts in rows:
                out[int(did)] = {
                    "doc_id": int(did),
                    "title": str(title),
                    "url": str(url),
                    "domain": str(dom),
                    "authority": float(auth),
                    "source": str(src),
                    "text": str(text),
                    "published_ts": int(pub_ts),
                }
            return out

    def search_vectors(
        self,
        query_vec: np.ndarray,
        query_tokens: Sequence[str],
        *,
        top_k: int = 24,
    ) -> list[int]:
        if top_k <= 0:
            return []
        q = np.ascontiguousarray(np.asarray(query_vec, dtype=np.float32))
        q_norm = float(np.linalg.norm(q))
        if q_norm > 1e-12:
            q = q / q_norm
        q_toks = frozenset(t.lower() for t in query_tokens if len(t) >= 3)

        with self._lock:
            if self._vec_matrix is None or self._vec_matrix.shape[1] != q.shape[0]:
                return []
            sims = self._vec_matrix @ q
            scored: list[tuple[float, int, int]] = []
            for pos, did in enumerate(self._vec_ids):
                ov = len(q_toks & self._vec_tokens[pos]) if q_toks else 0
                score = float(sims[pos]) + 0.06 * min(4, ov)
                if score >= 0.40:
                    scored.append((score, self._vec_ts[pos], did))
        scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
        return [row[2] for row in scored[: int(top_k)]]

    def upsert_article(
        self,
        article: CrawledArticle,
        *,
        embedding: np.ndarray,
        shard_id: int,
        mdl: float,
        capsule_wire: bytes,
        pow_bits: int,
    ) -> tuple[int, bool]:
        emb = np.ascontiguousarray(np.asarray(embedding, dtype=np.float32))
        nrm = float(np.linalg.norm(emb))
        if nrm > 1e-12:
            emb = emb / nrm
        emb_blob = emb.tobytes()
        now_ts = int(time.time())

        with self._lock:
            conn = self._ensure_open_unlocked()
            row = conn.execute(
                "SELECT doc_id FROM hot_docs WHERE url = ?;", (article.url,)
            ).fetchone()
            with conn:
                if row is not None:
                    doc_id = int(row[0])
                    conn.execute(
                        """
                        UPDATE hot_docs
                           SET domain = ?, title = ?, text = ?, authority = ?, source = ?,
                               published_ts = ?, shard_id = ?, mdl = ?, embedding = ?,
                               capsule_wire = ?, pow_bits = ?, ingested_ts = ?
                         WHERE doc_id = ?;
                        """,
                        (
                            article.domain,
                            article.title,
                            article.text,
                            float(article.authority),
                            article.source,
                            int(article.published_ts),
                            int(shard_id),
                            float(mdl),
                            emb_blob,
                            bytes(capsule_wire),
                            int(pow_bits),
                            now_ts,
                            doc_id,
                        ),
                    )
                    inserted_new = False
                else:
                    nxt = conn.execute(
                        "SELECT COALESCE(MAX(doc_id), ?) + 1 FROM hot_docs;",
                        (HOT_DELTA_DOC_ID_BASE - 1,),
                    ).fetchone()[0]
                    doc_id = int(nxt)
                    conn.execute(
                        """
                        INSERT INTO hot_docs (
                            doc_id, url, domain, title, text, authority, source,
                            published_ts, shard_id, mdl, embedding, capsule_wire,
                            pow_bits, ingested_ts
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            doc_id,
                            article.url,
                            article.domain,
                            article.title,
                            article.text,
                            float(article.authority),
                            article.source,
                            int(article.published_ts),
                            int(shard_id),
                            float(mdl),
                            emb_blob,
                            bytes(capsule_wire),
                            int(pow_bits),
                            now_ts,
                        ),
                    )
                    inserted_new = True
            self._reload_cache_unlocked()
            return doc_id, inserted_new

    def iter_all_for_sync(self) -> list[dict[str, Any]]:
        with self._lock:
            if self._conn is None:
                return []
            rows = self._conn.execute(
                "SELECT doc_id, title, text, authority, published_ts, shard_id, mdl, embedding "
                "FROM hot_docs ORDER BY doc_id;"
            ).fetchall()
            out: list[dict[str, Any]] = []
            for did, title, text, auth, pub_ts, sid, mdl, emb_blob in rows:
                toks = list(dict.fromkeys(_TOKEN_RE.findall(f"{title} {text}".lower())))[:24]
                out.append(
                    {
                        "doc_id": int(did),
                        "published_ts": int(pub_ts),
                        "authority": float(auth),
                        "shard_id": int(sid),
                        "mdl": float(mdl),
                        "embedding": np.frombuffer(emb_blob, dtype=np.float32).copy(),
                        "tokens": toks,
                    }
                )
            return out

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


def ingest_articles_into_corpus(
    store: HotDeltaStore,
    articles: Sequence[CrawledArticle],
    *,
    embed_fn: Callable[[list[str]], np.ndarray],
    atlas_centroids: np.ndarray | None = None,
    swarm_index: Any = None,
    pow_bits: int = 12,
) -> dict[str, Any]:
    """Embed articles, mint signed MWI1 Hashcash capsules, persist, and push to swarm peers."""
    clean_articles = [a for a in articles if a.url and len(a.text.strip()) >= 80]
    if not clean_articles:
        return {
            "fetched": 0,
            "ingested": 0,
            "updated_existing": 0,
            "total_hot_deltas": store.count(),
            "total_pow_hashes": 0,
            "shard_counts": {},
            "swarm_replicas_updated": 0,
            "sample_titles": [],
        }

    texts = [f"{a.title}. {a.text}" for a in clean_articles]
    embs = np.asarray(embed_fn(texts), dtype=np.float32)
    if embs.ndim == 1:
        embs = embs.reshape(1, -1)

    cents = None
    if atlas_centroids is not None and atlas_centroids.size > 0:
        norms = np.maximum(np.linalg.norm(atlas_centroids, axis=1, keepdims=True), 1e-12)
        cents = np.ascontiguousarray(atlas_centroids / norms, dtype=np.float32)

    ingested = 0
    updated_existing = 0
    total_hashes = 0
    swarm_replicas = 0
    shard_counts: dict[str, int] = {}

    for idx, art in enumerate(clean_articles):
        vec = np.ascontiguousarray(embs[idx], dtype=np.float32)
        vn = float(np.linalg.norm(vec))
        unit = vec / max(vn, 1e-12)
        shard_id = (
            int(np.argmax(cents @ unit))
            if (cents is not None and cents.shape[1] == unit.shape[0])
            else 0
        )

        wire, tries = mint_and_verify_capsule_rust(
            art.domain,
            art.url,
            f"{art.title}\n\n{art.text}",
            timestamp_unix=art.published_ts if art.published_ts > 0 else int(time.time()),
            pow_bits=pow_bits,
        )
        total_hashes += tries
        mdl = 0.78
        doc_id, is_new = store.upsert_article(
            art,
            embedding=unit,
            shard_id=shard_id,
            mdl=mdl,
            capsule_wire=wire,
            pow_bits=pow_bits,
        )
        if is_new:
            ingested += 1
        else:
            updated_existing += 1
        shard_counts[str(shard_id)] = shard_counts.get(str(shard_id), 0) + 1

        if swarm_index is not None:
            toks = list(dict.fromkeys(_TOKEN_RE.findall(f"{art.title} {art.text}".lower())))[:24]
            swarm_replicas += int(
                swarm_index.ingest_hot_delta(
                    shard_id=shard_id,
                    doc_id=doc_id,
                    published_ts=art.published_ts,
                    authority=art.authority,
                    mdl=mdl,
                    embedding=unit,
                    tokens=toks,
                )
            )

    return {
        "fetched": len(clean_articles),
        "ingested": ingested,
        "updated_existing": updated_existing,
        "total_hot_deltas": store.count(),
        "total_pow_hashes": total_hashes,
        "shard_counts": shard_counts,
        "swarm_replicas_updated": swarm_replicas,
        "sample_titles": [a.title for a in clean_articles[:5]],
    }
