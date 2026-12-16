"""Shareable P2P peer invite links (`meridian://peer/...`) and bootstrap peer discovery."""

from __future__ import annotations

import base64
import ipaddress
import json
import re
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from meridian_app.swarm_index import SwarmPeer

PEER_INVITE_FORMAT = "meridian-peer/v1"
PEER_INVITE_PREFIX = "meridian://peer/"
SWARM_DIRECTORY_FORMAT = "meridian-swarm/v1"

_HOST_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$")
_MAX_BOOTSTRAP_BYTES = 2 * 1024 * 1024


def validate_peer_addr(addr: str) -> str:
    """Validate and normalize a `host:port` (or `[ipv6]:port`) peer TCP address."""
    clean = str(addr or "").strip()
    if not clean or "://" in clean or "/" in clean or any(c.isspace() for c in clean):
        raise ValueError(f"Invalid peer address {addr!r}; expected host:port")

    if clean.startswith("["):
        end_br = clean.find("]")
        if end_br <= 1 or end_br + 1 >= len(clean) or clean[end_br + 1] != ":":
            raise ValueError(f"Invalid IPv6 peer address {addr!r}")
        host = clean[1:end_br]
        port_str = clean[end_br + 2 :]
        try:
            ipaddress.IPv6Address(host)
        except ValueError as exc:
            raise ValueError(f"Invalid IPv6 host in {addr!r}") from exc
    else:
        if clean.count(":") != 1:
            raise ValueError(f"Invalid peer address {addr!r}; expected host:port")
        host, port_str = clean.split(":", 1)
        host = host.strip()
        try:
            ipaddress.IPv4Address(host)
        except ValueError:
            low = host.lower().rstrip(".")
            if not low or len(low) > 253 or not _HOST_RE.match(low):
                raise ValueError(f"Invalid hostname in peer address {addr!r}")
            host = low

    if not port_str.isdigit():
        raise ValueError(f"Invalid port in peer address {addr!r}")
    port = int(port_str)
    if port < 1 or port > 65535:
        raise ValueError(f"Port out of range (1-65535) in {addr!r}")

    if ":" in host:
        return f"[{host}]:{port}"
    return f"{host}:{port}"


def encode_peer_invite(peer: SwarmPeer) -> str:
    """Encode a `SwarmPeer` descriptor into a shareable `meridian://peer/...` invite link."""
    payload = dict(peer.to_dict())
    payload["addr"] = validate_peer_addr(str(payload["addr"]))
    payload["format"] = PEER_INVITE_FORMAT
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    token = base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
    return f"{PEER_INVITE_PREFIX}{token}"


def decode_peer_invite(invite: str) -> SwarmPeer:
    """Decode and validate a `meridian://peer/...` shareable invite link into `SwarmPeer`."""
    from meridian_app.swarm_index import SwarmPeer

    clean = str(invite or "").strip()
    if not clean.startswith(PEER_INVITE_PREFIX):
        raise ValueError(f"Peer invite must start with {PEER_INVITE_PREFIX!r}")
    token = clean[len(PEER_INVITE_PREFIX) :].strip()
    if not token:
        raise ValueError("Empty peer invite payload")
    pad = "=" * ((4 - len(token) % 4) % 4)
    try:
        raw = base64.urlsafe_b64decode((token + pad).encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("Malformed peer invite encoding") from exc
    if not isinstance(data, dict):
        raise ValueError("Peer invite payload must decode to an object")
    fmt = data.get("format")
    if fmt is not None and fmt != PEER_INVITE_FORMAT:
        raise ValueError(f"Unsupported peer invite format: {fmt!r}")
    data["addr"] = validate_peer_addr(str(data.get("addr") or ""))
    return SwarmPeer.from_dict(data)


def normalize_bootstrap_url(bootstrap_url: str) -> str:
    """Normalize a LAN/DNS Meridian HTTP bootstrap URL to its `/api/peers` endpoint."""
    clean = str(bootstrap_url or "").strip()
    parsed = urllib.parse.urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid bootstrap URL: {bootstrap_url!r}")
    if parsed.path in ("", "/"):
        parsed = parsed._replace(path="/api/peers", query="", fragment="")
    return parsed.geturl()


def fetch_bootstrap_peers(bootstrap_url: str, *, timeout_s: float = 5.0) -> list[SwarmPeer]:
    """Fetch and validate remote swarm peers from a running Meridian node directory."""
    from meridian_app.swarm_index import SwarmPeer

    endpoint = normalize_bootstrap_url(bootstrap_url)
    req = urllib.request.Request(
        endpoint,
        headers={"Accept": "application/json", "User-Agent": "MeridianNode/0.2"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read(_MAX_BOOTSTRAP_BYTES)
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Bootstrap response must be a JSON object")

    raw_peers = data.get("peers")
    if not isinstance(raw_peers, list):
        raise ValueError("Bootstrap directory missing `peers` list")

    peers: list[SwarmPeer] = []
    seen_ids: set[int] = set()
    for entry in raw_peers:
        if not isinstance(entry, dict):
            continue
        if isinstance(entry.get("invite"), str) and "key_hex" not in entry:
            peer = decode_peer_invite(entry["invite"])
        else:
            item = dict(entry)
            item["addr"] = validate_peer_addr(str(item.get("addr") or ""))
            peer = SwarmPeer.from_dict(item)
        if peer.peer_id not in seen_ids:
            seen_ids.add(peer.peer_id)
            peers.append(peer)
    return peers


def write_swarm_config(
    path: Path | str,
    peers: Sequence[SwarmPeer],
    *,
    corpus_dir: Path | str,
    num_shards: int,
    replicas: int = 3,
    mix_jitter_ms: int = 4,
) -> Path:
    """Atomically write a `swarm_peers.json` configuration file."""
    out_path = Path(path)
    payload = {
        "corpus_dir": str(corpus_dir),
        "num_shards": int(num_shards),
        "replicas": int(replicas),
        "mix_jitter_ms": int(mix_jitter_ms),
        "peers": [p.to_dict() for p in peers],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    return out_path
