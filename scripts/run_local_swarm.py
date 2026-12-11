"""Spawn a local multi-node Meridian P2P swarm over a sharded Epoch-0 Semantic Atlas.

Distributes all K topic slices across N independent `meridian-node` Rust daemons
using Subnet-First Rendezvous Hashing (HRW) replication, writes `swarm_peers.json`,
and optionally launches the private browser search server connected strictly over
2-hop encrypted `MNET` v1 onion circuits.

Usage:
    uv run python scripts/run_local_swarm.py --corpus data/seed_10m --nodes 6 --replicas 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from meridian_app.engine import MeridianSearchEngine
from meridian_app.server import create_server
from meridian_app.swarm_index import SwarmPeer, assign_shards_hrw

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _find_node_binary() -> Path:
    for cand in (
        _REPO_ROOT / "target" / "release" / "meridian-node",
        _REPO_ROOT / "target" / "debug" / "meridian-node",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Compiled `meridian-node` binary not found. "
        "Run `cargo build --release --workspace` from repo root."
    )


def _derive_peer_key(peer_id: int) -> bytes:
    return hashlib.blake2b(f"meridian-local-peer:{peer_id}".encode("utf-8"), digest_size=32).digest()


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(target)


def spawn_local_swarm(
    *,
    corpus_dir: Path,
    nodes: int = 6,
    replicas: int = 3,
    base_port: int = 9101,
    mix_jitter_ms: int = 4,
    config_out: Path | None = None,
) -> tuple[list[subprocess.Popen[str]], list[SwarmPeer], Path]:
    """Plan HRW slice placement and spawn N independent `meridian-node` processes."""
    cdir = Path(corpus_dir)
    atlas_path = cdir / "atlas.json"
    if not atlas_path.is_file():
        raise FileNotFoundError(f"Expected sharded atlas at {atlas_path}")
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    num_shards = int(atlas["num_shards"])

    node_count = max(1, int(nodes))
    eff_replicas = max(1, min(node_count, int(replicas)))
    node_bin = _find_node_binary()
    shards_dir = cdir / "shards"

    skeleton_peers = [
        SwarmPeer(
            peer_id=1001 + i,
            subnet_prefix=101 + i,
            pow_bits=18,
            addr=f"127.0.0.1:{(base_port + i) if base_port > 0 else 0}",
            key_bytes=_derive_peer_key(1001 + i),
            assigned_shards=(),
        )
        for i in range(node_count)
    ]

    hrw_map = assign_shards_hrw(skeleton_peers, num_shards, replicas=eff_replicas, min_pow_bits=18)
    by_peer: dict[int, list[int]] = {p.peer_id: [] for p in skeleton_peers}
    for sid, holders in sorted(hrw_map.items()):
        for pid in holders:
            by_peer[pid].append(sid)

    procs: list[subprocess.Popen[str]] = []
    ready_infos: list[dict[str, Any]] = []

    def _launch_one(peer: SwarmPeer) -> tuple[subprocess.Popen[str], dict[str, Any]]:
        assigned = sorted(by_peer[peer.peer_id])
        cmd = [
            str(node_bin),
            "--peer-id",
            str(peer.peer_id),
            "--subnet",
            str(peer.subnet_prefix),
            "--bind",
            peer.addr,
            "--key-hex",
            peer.key_bytes.hex(),
            "--shards-dir",
            str(shards_dir),
            "--shards",
            ",".join(str(s) for s in assigned),
            "--mix-jitter-ms",
            str(max(0, int(mix_jitter_ms))),
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdout is not None
        ready_line = proc.stdout.readline().strip()
        if not ready_line:
            err_out = proc.stderr.read() if proc.stderr is not None else ""
            proc.terminate()
            proc.wait(timeout=3)
            raise RuntimeError(
                f"meridian-node peer {peer.peer_id} failed to start cleanly: {err_out}"
            )
        info = json.loads(ready_line)
        if info.get("event") != "ready":
            proc.terminate()
            proc.wait(timeout=3)
            raise RuntimeError(f"Unexpected ready handshake from peer {peer.peer_id}: {info}")
        return proc, info

    try:
        with ThreadPoolExecutor(max_workers=min(8, node_count)) as pool:
            futs = [pool.submit(_launch_one, p) for p in skeleton_peers]
            for fut in futs:
                proc, info = fut.result()
                procs.append(proc)
                ready_infos.append(info)
    except Exception:
        shutdown_swarm_procs(procs)
        raise

    live_peers: list[SwarmPeer] = []
    for skel, info in zip(skeleton_peers, ready_infos):
        live_peers.append(
            SwarmPeer(
                peer_id=skel.peer_id,
                subnet_prefix=skel.subnet_prefix,
                pow_bits=skel.pow_bits,
                addr=str(info["addr"]),
                key_bytes=skel.key_bytes,
                assigned_shards=tuple(int(s) for s in info.get("shards", [])),
            )
        )

    out_path = Path(config_out) if config_out is not None else (cdir / "swarm_peers.json")
    payload = {
        "corpus_dir": str(cdir),
        "num_shards": num_shards,
        "replicas": eff_replicas,
        "mix_jitter_ms": int(mix_jitter_ms),
        "peers": [p.to_dict() for p in live_peers],
    }
    _atomic_write_json(out_path, payload)

    for info in ready_infos:
        mb = float(info.get("loaded_bytes", 0)) / (1024.0 * 1024.0)
        print(
            f"[node {info['peer_id']}] subnet=/16:{info['subnet']} | addr={info['addr']} "
            f"| slices={len(info['shards'])} {info['shards']} | {mb:.1f} MB loaded in {info['load_ms']:.0f} ms",
            flush=True,
        )
    print(
        f"[swarm] {len(live_peers)} nodes ready (R={eff_replicas} replication) -> {out_path}",
        flush=True,
    )
    return procs, live_peers, out_path


def shutdown_swarm_procs(procs: list[subprocess.Popen[str]]) -> None:
    """Gracefully shut down all child `meridian-node` processes via EOF + SIGTERM."""
    for proc in procs:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
    deadline = time.monotonic() + 2.5
    for proc in procs:
        if proc.poll() is not None:
            continue
        try:
            proc.terminate()
        except OSError:
            pass
    for proc in procs:
        rem = max(0.2, deadline - time.monotonic())
        try:
            proc.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except OSError:
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch N independent Meridian P2P nodes and optional local search UI."
    )
    parser.add_argument("--corpus", type=Path, default=Path("data/seed_10m"))
    parser.add_argument("--nodes", type=int, default=6)
    parser.add_argument("--replicas", type=int, default=3)
    parser.add_argument("--base-port", type=int, default=9101)
    parser.add_argument("--mix-jitter-ms", type=int, default=4)
    parser.add_argument("--config-out", type=Path, default=None)
    parser.add_argument("--web-port", type=int, default=8787)
    parser.add_argument(
        "--no-web",
        action="store_true",
        help="Start peer daemons and write swarm_peers.json without launching the web UI.",
    )
    args = parser.parse_args(argv)

    stop_event = threading.Event()
    procs, _, cfg_path = spawn_local_swarm(
        corpus_dir=args.corpus,
        nodes=args.nodes,
        replicas=args.replicas,
        base_port=args.base_port,
        mix_jitter_ms=args.mix_jitter_ms,
        config_out=args.config_out,
    )

    server = None
    engine = None

    def _on_sig(_signum: int, _frame: Any) -> None:
        stop_event.set()
        if server is not None:
            threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    try:
        if args.no_web:
            print("[swarm] peer swarm running (press Ctrl+C to stop)...", flush=True)
            stop_event.wait()
        else:
            engine = MeridianSearchEngine.from_corpus_dir(args.corpus, swarm_config=cfg_path)
            server = create_server(engine, host="127.0.0.1", port=args.web_port)
            host, port = server.server_address
            print(
                f"Meridian P2P Search ready at http://{host}:{port} "
                f"({engine.num_docs:,} pages across {args.nodes} nodes, 2-hop encrypted routing)",
                flush=True,
            )
            threading.Thread(
                target=engine.warmup,
                kwargs={"load_ai_shield": True},
                daemon=True,
            ).start()
            server.serve_forever()
    finally:
        if server is not None:
            server.server_close()
        if engine is not None:
            engine.close()
        shutdown_swarm_procs(procs)
        print("[swarm] all peer nodes stopped cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
