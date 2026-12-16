"""Publication-year extraction and freshness scoring for web & hot-delta search results."""

from __future__ import annotations

import re
from datetime import UTC, datetime

_URL_DATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # /2016/05/ or /2020/11/
    re.compile(r"https?://[^/]+[^?#]*/(20\d{2}|199\d)/(?:0?[1-9]|1[0-2])(?:/|$)"),
    # /2024-06-06/ or /2025-05-20-article
    re.compile(r"https?://[^/]+[^?#]*/(20\d{2}|199\d)-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])(?:/|$|[-_])"),
    # Cornell/university YYYYMMDD slugs like /news/20130307/...
    re.compile(r"https?://[^/]+[^?#]*/((?:20|19)\d{2})(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?:/|$)"),
    # /news/2016/... or /blog/2023/...
    re.compile(r"https?://[^/]+[^?#]*/(?:news|blog|articles?|posts?|press)/(20\d{2}|199\d)(?:/|$)"),
)

_ARXIV_ID_RE = re.compile(r"https?://(?:export\.)?arxiv\.org/(?:abs|pdf|html)/(\d{2})(?:0[1-9]|1[0-2])\.\d{4,5}")

_MONTH_NAMES = (
    "January|February|March|April|May|June|July|August|September|October|November|December|"
    "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
_TEXT_META_DATE_RE = re.compile(
    rf"(?:Published|Updated|Posted|Date|Modified)\s*[:\-]?\s*"
    rf"(?:(?:{_MONTH_NAMES})\.?\s+\d{{1,2}},?\s+|(?:\d{{1,2}}\s+(?:{_MONTH_NAMES})\.?\s+))?(20\d{{2}}|199\d)\b",
    re.IGNORECASE,
)
_LEADING_DATELINE_RE = re.compile(
    rf"^\s*(?:(?:[A-Za-z]+,\s+)?(?:{_MONTH_NAMES})\.?\s+\d{{1,2}},?\s+|\d{{1,2}}\s+(?:{_MONTH_NAMES})\.?\s+)(20\d{{2}})\b",
    re.IGNORECASE,
)


def extract_published_year(
    url: str,
    text: str,
    *,
    source: str = "web",
    published_ts: int | None = None,
    current_year: int | None = None,
) -> int | None:
    """Infer publication year from timestamp, URL date paths, or explicit dateline headers."""
    max_year = int(current_year) if current_year is not None else datetime.now(UTC).year

    if published_ts is not None and int(published_ts) > 0:
        yr = datetime.fromtimestamp(int(published_ts), tz=UTC).year
        return yr if 1995 <= yr <= max_year else None

    if source == "wikipedia":
        return None

    arxiv_match = _ARXIV_ID_RE.search(url)
    if arxiv_match:
        yr = 2000 + int(arxiv_match.group(1))
        if 1995 <= yr <= max_year:
            return yr

    url_years: list[int] = []
    for pat in _URL_DATE_PATTERNS:
        for grp in pat.findall(url):
            yr = int(grp)
            if 1995 <= yr <= max_year:
                url_years.append(yr)
    if url_years:
        return max(url_years)

    head = text[:320]
    hdr_years: list[int] = []
    for pat in (_TEXT_META_DATE_RE, _LEADING_DATELINE_RE):
        for grp in pat.findall(head):
            yr = int(grp)
            if 1995 <= yr <= max_year:
                hdr_years.append(yr)
    if hdr_years:
        return max(hdr_years)

    return None


def freshness_adjustment(
    published_year: int | None,
    *,
    source: str,
    prefer_recent: bool,
    current_year: int | None = None,
) -> float:
    """Compute bounded recency score adjustment while leaving undated evergreen pages neutral."""
    max_year = int(current_year) if current_year is not None else datetime.now(UTC).year
    is_live = source == "live_delta"

    if published_year is None:
        if is_live:
            return 0.16 if prefer_recent else 0.08
        return 0.0

    age = max(0, max_year - int(published_year))
    if prefer_recent:
        if age <= 1:
            return 0.22 if is_live else 0.16
        if age <= 3:
            return 0.08
        if age <= 5:
            return 0.0
        if age <= 8:
            return -0.07
        return -0.14

    if age <= 1:
        return 0.12 if is_live else 0.07
    if age <= 3:
        return 0.03
    if age <= 6:
        return 0.0
    if age <= 9:
        return -0.04
    return -0.07
