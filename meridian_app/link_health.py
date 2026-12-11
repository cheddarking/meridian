"""Fast parallel live link-health checker with SSRF protection and disk cache."""

from __future__ import annotations

import ipaddress
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_ALWAYS_LIVE_DOMAINS: frozenset[str] = frozenset({"en.wikipedia.org"})

_PARKED_DOMAIN_HINTS: tuple[str, ...] = (
    "sedoparking.com",
    "hugedomains.com",
    "dan.com",
    "afternic.com",
    "bodis.com",
    "parkingcrew.net",
    "godaddy.com/domainsearch",
    "domainmarket.com",
    "buydomains.com",
    "undeveloped.com",
)

_ALIVE_TTL_S = 7 * 86400.0
_DEAD_TTL_S = 30 * 86400.0
_MAX_CACHE_ENTRIES = 50_000
_LIVE_AUTH_STATUSES: frozenset[int] = frozenset({401, 403, 429})


def _is_always_live(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower().strip(".")
    except ValueError:
        return False
    return host in _ALWAYS_LIVE_DOMAINS


def _is_parked_redirect(final_url: str) -> bool:
    low = final_url.lower()
    return any(hint in low for hint in _PARKED_DOMAIN_HINTS)


def is_public_http_url(url: str) -> bool:
    """Return True only when `url` is http(s) pointing strictly to global public IPs."""
    if not url:
        return False
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower().strip(".")
    if not host or host == "localhost" or host.endswith((".local", ".internal")):
        return False
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, OSError):
        try:
            infos = socket.getaddrinfo(host, None)
        except (socket.gaierror, OSError):
            return False
    if not infos:
        return False
    for _family, _type, _proto, _canonname, sockaddr in infos:
        ip_raw = str(sockaddr[0]).split("%", 1)[0]
        try:
            ip_obj = ipaddress.ip_address(ip_raw)
        except ValueError:
            return False
        if not ip_obj.is_global:
            return False
    return True


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP redirects that target private, loopback, or metadata IP addresses."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str):
        if not is_public_http_url(newurl):
            raise urllib.error.URLError("Blocked redirect to non-public address")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_SafeRedirectHandler())
_REQ_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; MeridianLinkCheck/0.1)",
    "Accept": "text/html,*/*;q=0.8",
}


def probe_single_url(url: str, timeout_s: float = 1.8) -> tuple[bool, int]:
    """Check whether a public URL resolves cleanly and returns a non-dead HTTP status."""
    if _is_always_live(url):
        return (True, 200)
    if not is_public_http_url(url):
        return (False, 0)

    def _run(method: str, extra_headers: dict[str, str] | None = None) -> tuple[bool, int]:
        hdrs = dict(_REQ_HEADERS)
        if extra_headers:
            hdrs.update(extra_headers)
        req = urllib.request.Request(url, headers=hdrs, method=method)
        with _OPENER.open(req, timeout=timeout_s) as resp:
            if method == "GET":
                resp.read(1024)
            final_url = str(resp.geturl() or url)
            if _is_parked_redirect(final_url):
                return (False, 410)
            code = int(getattr(resp, "status", 200) or 200)
            if (200 <= code < 400) or (code in _LIVE_AUTH_STATUSES):
                return (True, code)
            return (False, code)

    try:
        return _run("HEAD")
    except urllib.error.HTTPError as exc:
        if exc.code in (405, 501):
            try:
                return _run("GET", {"Range": "bytes=0-1023"})
            except urllib.error.HTTPError as gexc:
                final_url = str(gexc.geturl() or url)
                if _is_parked_redirect(final_url):
                    return (False, 410)
                if (200 <= gexc.code < 400) or (gexc.code in _LIVE_AUTH_STATUSES):
                    return (True, int(gexc.code))
                return (False, int(gexc.code))
            except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                return (False, 0)
        final_url = str(exc.geturl() or url)
        if _is_parked_redirect(final_url):
            return (False, 410)
        if (200 <= exc.code < 400) or (exc.code in _LIVE_AUTH_STATUSES):
            return (True, int(exc.code))
        return (False, int(exc.code))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return (False, 0)


class LinkHealthCache:
    """Thread-safe parallel link verifier backed by a persistent JSON cache."""

    def __init__(
        self,
        cache_path: Path | None = None,
        *,
        probe_fn: Any = None,
    ) -> None:
        self._cache_path = Path(cache_path) if cache_path is not None else None
        self._probe_fn = probe_fn or probe_single_url
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = self._load_unlocked()

    def _load_unlocked(self) -> dict[str, dict[str, Any]]:
        if self._cache_path is None or not self._cache_path.is_file():
            return {}
        try:
            raw = json.loads(self._cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {
                    str(k): v
                    for k, v in raw.items()
                    if isinstance(v, dict) and "alive" in v and "ts" in v
                }
        except (OSError, ValueError):
            pass
        return {}

    def _save_unlocked(self) -> None:
        if self._cache_path is None:
            return
        if len(self._entries) > _MAX_CACHE_ENTRIES:
            trimmed = sorted(
                self._entries.items(),
                key=lambda kv: float(kv[1].get("ts", 0.0)),
                reverse=True,
            )[:_MAX_CACHE_ENTRIES]
            self._entries = dict(trimmed)
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._entries), encoding="utf-8")
        tmp.replace(self._cache_path)

    def check_batch(
        self,
        urls: Sequence[str],
        *,
        timeout_s: float = 1.8,
        max_workers: int = 16,
    ) -> dict[str, bool]:
        """Return `{url: is_alive}` checking uncached/expired URLs concurrently."""
        unique_urls = list(dict.fromkeys(u for u in urls if u))
        if not unique_urls:
            return {}

        now = time.time()
        results: dict[str, bool] = {}
        to_probe: list[str] = []

        with self._lock:
            for url in unique_urls:
                if _is_always_live(url):
                    results[url] = True
                    continue
                rec = self._entries.get(url)
                if rec is not None:
                    alive = bool(rec.get("alive", False))
                    ttl = _ALIVE_TTL_S if alive else _DEAD_TTL_S
                    if (now - float(rec.get("ts", 0.0))) < ttl:
                        results[url] = alive
                        continue
                to_probe.append(url)

        if to_probe:
            workers = max(1, min(int(max_workers), len(to_probe)))
            probed: dict[str, tuple[bool, int]] = {}
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [(u, pool.submit(self._probe_fn, u, timeout_s)) for u in to_probe]
                for u, fut in futs:
                    try:
                        alive, status = fut.result()
                    except Exception:  # pragma: no cover - defensive probe isolation
                        alive, status = (False, 0)
                    probed[u] = (bool(alive), int(status))

            stamp = time.time()
            with self._lock:
                for u, (alive, status) in probed.items():
                    self._entries[u] = {"alive": alive, "status": status, "ts": stamp}
                    results[u] = alive
                self._save_unlocked()

        return results
