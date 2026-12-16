"""Native `/.well-known/webindex` Signed Site Capsule (`MWI1`) publisher & origin verifier."""

from __future__ import annotations

import base64
import ctypes
import json
import re
import struct
import time
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from meridian_app.link_health import is_public_http_url
from meridian_app.live_crawl import (
    _CRAWL_LIB,
    _WHITESPACE_RE,
    CrawledArticle,
    _ArticleHTMLParser,
    _bytes_buf,
    _http_fetch_bytes,
    _parse_date_to_unix,
    mint_and_verify_capsule_rust,
)
from meridian_app.trust_lenses import normalize_domain
from oracle1.rust_rank_bridge import detect_prompt_injection_rust

WEBINDEX_MANIFEST_FORMAT = "meridian-webindex/v1"
_MAX_WEBINDEX_BYTES = 2 * 1024 * 1024
_MAX_CAPSULES_PER_SITE = 25
_MAX_PUBLISH_FILES = 50
_MD_HEADING_RE = re.compile(r"(?m)^\s*#\s+(.+?)\s*$")


def _configure_public_capsule_ffi() -> None:
    c_u8 = ctypes.c_uint8
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_usize = ctypes.c_size_t
    c_i32 = ctypes.c_int32
    _CRAWL_LIB.meridian_crawl_verify_public_capsule.argtypes = [
        c_u8_p,
        c_usize,
        c_u8_p,
        c_usize,
        c_u8,
        c_u8_p,
    ]
    _CRAWL_LIB.meridian_crawl_verify_public_capsule.restype = c_i32


_configure_public_capsule_ffi()


def verify_public_capsule_wire_rust(
    wire: bytes,
    expected_domain: str,
    *,
    min_pow_bits: int = 12,
) -> bool:
    """Verify MWI1 Hashcash PoW, content digest, and domain binding via Rust FFI."""
    exp_dom = normalize_domain(expected_domain)
    if not wire or not exp_dom:
        return False
    w_p, w_n = _bytes_buf(wire)
    d_p, d_n = _bytes_buf(exp_dom.encode("utf-8"))
    valid = ctypes.c_uint8(0)
    rc = _CRAWL_LIB.meridian_crawl_verify_public_capsule(
        w_p,
        w_n,
        d_p,
        d_n,
        int(max(0, min(255, min_pow_bits))),
        ctypes.byref(valid),
    )
    if rc != 0:
        return False
    return bool(valid.value)


def parse_mwi1_wire(wire: bytes) -> dict[str, Any]:
    """Decode a Rust-serialized `MWI1` capsule wire blob into structured fields."""
    if len(wire) < 128 or wire[0:4] != b"MWI1":
        raise ValueError("Invalid MWI1 capsule header")
    if wire[4] != 1:
        raise ValueError(f"Unsupported MWI1 version: {wire[4]}")

    epoch, timestamp_unix, pow_nonce = struct.unpack_from("<QQQ", wire, 5)
    pow_bits = int(wire[29])
    publisher_key_id = wire[30:62]
    content_digest = wire[62:94]
    signature = wire[94:126]
    pos = 126

    def _read_u16_str() -> str:
        nonlocal pos
        if pos + 2 > len(wire):
            raise ValueError("Truncated MWI1 u16 length")
        ln = struct.unpack_from("<H", wire, pos)[0]
        pos += 2
        if pos + ln > len(wire):
            raise ValueError("Truncated MWI1 string payload")
        s = wire[pos : pos + ln].decode("utf-8")
        pos += ln
        return s

    domain = _read_u16_str()
    canonical_url = _read_u16_str()
    if pos + 2 > len(wire):
        raise ValueError("Truncated MWI1 chunk count")
    chunk_count = struct.unpack_from("<H", wire, pos)[0]
    pos += 2

    chunks: list[str] = []
    for _ in range(chunk_count):
        if pos + 4 > len(wire):
            raise ValueError("Truncated MWI1 chunk length")
        clen = struct.unpack_from("<I", wire, pos)[0]
        pos += 4
        if pos + clen > len(wire):
            raise ValueError("Truncated MWI1 chunk body")
        chunks.append(wire[pos : pos + clen].decode("utf-8"))
        pos += clen

    if pos != len(wire):
        raise ValueError("Trailing bytes in MWI1 blob")

    return {
        "domain": domain,
        "canonical_url": canonical_url,
        "epoch": int(epoch),
        "timestamp_unix": int(timestamp_unix),
        "pow_nonce": int(pow_nonce),
        "pow_bits": pow_bits,
        "publisher_key_id": publisher_key_id.hex(),
        "content_digest": content_digest.hex(),
        "signature": signature.hex(),
        "passage_chunks": chunks,
    }


def mint_webindex_manifest(
    domain: str,
    pages: Sequence[dict[str, Any]],
    *,
    pow_bits: int = 12,
    epoch: int = 1,
    secret: bytes | None = None,
) -> tuple[dict[str, Any], int]:
    """Mint signed Rust MWI1 capsules into a `meridian-webindex/v1` JSON manifest."""
    norm_dom = normalize_domain(domain)
    if not norm_dom:
        raise ValueError("Publisher domain must be non-empty")

    capsules_out: list[dict[str, Any]] = []
    total_hashes = 0
    now_ts = int(time.time())

    for page in pages:
        if not isinstance(page, dict):
            continue
        url = str(page.get("url") or "").strip()
        text = str(page.get("text") or "").strip()
        title = str(page.get("title") or "").strip()
        if not url or not text:
            continue
        if detect_prompt_injection_rust(f"{title} {text}"):
            continue
        pub_ts = int(page.get("published_ts") or now_ts)
        wire, hashes = mint_and_verify_capsule_rust(
            norm_dom,
            url,
            text[:4000],
            epoch=epoch,
            timestamp_unix=pub_ts,
            pow_bits=max(4, min(20, int(pow_bits))),
            secret=secret,
        )
        total_hashes += hashes
        capsules_out.append(
            {
                "title": title[:180] or url,
                "url": url,
                "published_ts": pub_ts,
                "mwi1_b64": base64.b64encode(wire).decode("ascii"),
            }
        )

    manifest = {
        "format": WEBINDEX_MANIFEST_FORMAT,
        "domain": norm_dom,
        "generated_at": now_ts,
        "pow_bits": int(pow_bits),
        "capsules": capsules_out,
    }
    return manifest, total_hashes


def _extract_markdown_or_text(raw: str, fallback_title: str) -> tuple[str, str]:
    m = _MD_HEADING_RE.search(raw)
    title = m.group(1).strip() if m else fallback_title
    cleaned = re.sub(r"(?m)^\s*#+\s*", "", raw)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    body = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return title[:180], body


def publish_directory_to_webindex(
    domain: str,
    input_dir: Path | str,
    output_file: Path | str,
    *,
    base_url: str | None = None,
    pow_bits: int = 12,
    secret: bytes | None = None,
) -> dict[str, Any]:
    """Scan local `.md`/`.html`/`.txt` pages and write a signed `/.well-known/webindex` file."""
    norm_dom = normalize_domain(domain)
    if not norm_dom:
        raise ValueError("Publisher domain must be non-empty")
    in_root = Path(input_dir).resolve()
    if not in_root.is_dir():
        raise FileNotFoundError(f"Input directory not found: {in_root}")

    root_url = (base_url or f"https://{norm_dom}").strip().rstrip("/")
    allowed_ext = {".md", ".html", ".htm", ".txt"}
    files = sorted(
        p for p in in_root.rglob("*") if p.is_file() and p.suffix.lower() in allowed_ext
    )[:_MAX_PUBLISH_FILES]

    pages: list[dict[str, Any]] = []
    for fpath in files:
        try:
            raw = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = fpath.relative_to(in_root).as_posix().lstrip("/")
        page_url = f"{root_url}/{rel}"
        fallback_title = fpath.stem.replace("-", " ").replace("_", " ").title()
        pub_ts = int(fpath.stat().st_mtime)

        if fpath.suffix.lower() in (".html", ".htm"):
            parser = _ArticleHTMLParser()
            parser.feed(raw)
            parser.close()
            title = _WHITESPACE_RE.sub(" ", "".join(parser.title_parts)).strip() or parser.og_title
            body = _WHITESPACE_RE.sub(" ", "".join(parser.text_parts)).strip()
            for md in parser.meta_dates:
                parsed_ts = _parse_date_to_unix(md)
                if parsed_ts > 0:
                    pub_ts = parsed_ts
                    break
        else:
            title, body = _extract_markdown_or_text(raw, fallback_title)

        if len(body) < 40:
            continue
        pages.append(
            {
                "title": title or fallback_title,
                "url": page_url,
                "text": body,
                "published_ts": pub_ts,
            }
        )

    manifest, total_hashes = mint_webindex_manifest(
        norm_dom,
        pages,
        pow_bits=pow_bits,
        secret=secret,
    )
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(manifest, indent=2)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(serialized, encoding="utf-8")
    tmp.replace(out_path)

    return {
        "domain": norm_dom,
        "pages_published": len(manifest["capsules"]),
        "total_pow_hashes": total_hashes,
        "output_file": str(out_path),
        "bytes": len(serialized.encode("utf-8")),
    }


def resolve_webindex_url(site_or_url: str, *, allow_loopback: bool = False) -> str:
    """Resolve a domain or site URL into its `/.well-known/webindex` endpoint."""
    raw = str(site_or_url or "").strip()
    if not raw:
        raise ValueError("Site domain or webindex URL cannot be empty")
    if "://" not in raw:
        dom = normalize_domain(raw)
        if not dom or "." not in dom:
            raise ValueError(f"Invalid site domain: {raw!r}")
        target = f"https://{dom}/.well-known/webindex"
    else:
        parsed = urllib.parse.urlparse(raw)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid http(s) URL: {raw!r}")
        if parsed.path in ("", "/"):
            target = f"{parsed.scheme}://{parsed.netloc}/.well-known/webindex"
        else:
            target = parsed.geturl()

    if not allow_loopback and not is_public_http_url(target):
        raise ValueError(f"Blocked non-public webindex URL: {target}")
    return target


def _verify_and_extract_article(
    wire: bytes,
    *,
    expected_domain: str,
    title_hint: str,
    min_pow_bits: int,
) -> CrawledArticle | None:
    if not verify_public_capsule_wire_rust(wire, expected_domain, min_pow_bits=min_pow_bits):
        return None
    try:
        cap = parse_mwi1_wire(wire)
    except (ValueError, UnicodeDecodeError):
        return None

    c_url = str(cap.get("canonical_url") or "").strip()
    parsed = urllib.parse.urlparse(c_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    url_host = normalize_domain(parsed.hostname or "")
    exp_norm = normalize_domain(expected_domain)
    if url_host != exp_norm and not url_host.endswith("." + exp_norm):
        return None

    text = _WHITESPACE_RE.sub(" ", "\n\n".join(cap.get("passage_chunks") or [])).strip()
    if len(text) < 20 or detect_prompt_injection_rust(text):
        return None

    title = str(title_hint or "").strip() or text[:100]
    pub_ts = int(cap.get("timestamp_unix") or 0)
    return CrawledArticle(
        url=c_url,
        domain=url_host,
        title=title[:180],
        text=text[:1350],
        published_ts=pub_ts,
        authority=0.72,
        source="live_delta",
    )


def fetch_well_known_webindex(
    site_or_url: str,
    *,
    min_pow_bits: int = 12,
    max_docs: int = 15,
    timeout_s: float = 6.0,
    allow_loopback_for_tests: bool = False,
) -> list[CrawledArticle]:
    """Fetch and cryptographically verify `/.well-known/webindex` capsules from a site."""
    target_url = resolve_webindex_url(site_or_url, allow_loopback=allow_loopback_for_tests)
    expected_domain = normalize_domain(urllib.parse.urlparse(target_url).hostname or "")
    limit = max(1, min(int(max_docs), _MAX_CAPSULES_PER_SITE))

    if allow_loopback_for_tests:
        req = urllib.request.Request(
            target_url,
            headers={"User-Agent": "MeridianBot/0.2", "Accept": "application/json,application/octet-stream"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = int(getattr(resp, "status", 200) or 200)
            raw = resp.read(_MAX_WEBINDEX_BYTES)
    else:
        status, _, raw = _http_fetch_bytes(
            target_url,
            timeout_s=timeout_s,
            accept="application/json,application/octet-stream",
        )
        raw = raw[:_MAX_WEBINDEX_BYTES]

    if status < 200 or status >= 400 or not raw:
        return []

    articles: list[CrawledArticle] = []
    if raw[:4] == b"MWI1":
        art = _verify_and_extract_article(
            raw,
            expected_domain=expected_domain,
            title_hint="",
            min_pow_bits=min_pow_bits,
        )
        if art is not None:
            articles.append(art)
        return articles

    payload = json.loads(raw.decode("utf-8", errors="replace"))
    if not isinstance(payload, dict):
        return []
    fmt = payload.get("format")
    if fmt is not None and fmt != WEBINDEX_MANIFEST_FORMAT:
        raise ValueError(f"Unsupported webindex format: {fmt!r}")

    for entry in payload.get("capsules") or []:
        if len(articles) >= limit:
            break
        if not isinstance(entry, dict):
            continue
        b64 = entry.get("mwi1_b64")
        if not isinstance(b64, str) or not b64.strip():
            continue
        try:
            wire = base64.b64decode(b64.encode("ascii"), validate=True)
        except ValueError:
            continue
        art = _verify_and_extract_article(
            wire,
            expected_domain=expected_domain,
            title_hint=str(entry.get("title") or ""),
            min_pow_bits=min_pow_bits,
        )
        if art is not None:
            articles.append(art)
    return articles
