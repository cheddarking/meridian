"""Unified `meridian` command-line entrypoint for local search, swarm nodes, and publishing."""

from __future__ import annotations

import argparse
import json
import os
import platform
import secrets
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from meridian_app.engine import MeridianSearchEngine, default_corpus_dir
from meridian_app.peers import (
    encode_peer_invite,
    fetch_bootstrap_peers,
    normalize_bootstrap_url,
    write_swarm_config,
)
from meridian_app.swarm_index import SwarmPeer, onion_ping_rpc
from meridian_app.webindex_publisher import publish_directory_to_webindex

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _ensure_repo_on_path() -> None:
    root_str = str(_REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _find_rust_artifact(name: str) -> Path | None:
    for profile in ("release", "debug"):
        cand = _REPO_ROOT / "target" / profile / name
        if cand.is_file():
            return cand
    return None


def _hf_cache_dir() -> Path:
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _cmd_doctor(args: argparse.Namespace) -> int:
    libs = {}
    for lib_name in (
        "libmeridian_compress.so",
        "libmeridian_net.so",
        "libmeridian_crawl.so",
        "libmeridian_rank.so",
        "meridian-node",
        "meridian-eval",
    ):
        found = _find_rust_artifact(lib_name)
        libs[lib_name] = str(found) if found is not None else None

    gpu_info: dict[str, Any] = {"cuda_available": False}
    try:
        import torch

        gpu_info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            gpu_info["cuda_available"] = True
            gpu_info["device_name"] = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info()
            gpu_info["free_vram_mb"] = round(free_b / (1024 * 1024), 1)
            gpu_info["total_vram_mb"] = round(total_b / (1024 * 1024), 1)
    except ImportError:
        gpu_info["torch_version"] = None

    hub_dir = _hf_cache_dir()
    cached_models: dict[str, bool] = {}
    for model_id in (
        "Snowflake/snowflake-arctic-embed-m-v1.5",
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "cross-encoder/ms-marco-MiniLM-L6-v2",
    ):
        slug = "models--" + model_id.replace("/", "--")
        cached_models[model_id] = (hub_dir / slug).is_dir()

    cdir = default_corpus_dir()
    atlas_info: dict[str, Any] = {}
    atlas_path = cdir / "atlas.json"
    if atlas_path.is_file():
        try:
            atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
            atlas_info = {
                "num_docs": atlas.get("num_docs"),
                "num_shards": atlas.get("num_shards"),
                "bytes_per_page": atlas.get("bytes_per_page"),
            }
        except (OSError, ValueError):
            pass

    rust_ok = all(libs[k] is not None for k in libs if k.endswith(".so")) and (
        libs["meridian-node"] is not None
    )
    report = {
        "ok": rust_ok,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "rust_artifacts": libs,
        "gpu": gpu_info,
        "cached_models": cached_models,
        "default_corpus": str(cdir),
        "corpus_exists": cdir.is_dir(),
        "atlas": atlas_info,
    }

    if args.json:
        print(json.dumps(report, indent=2))
        return 0 if rust_ok else 1

    print(f"Meridian Doctor ({'OK' if rust_ok else 'NEEDS BUILD'})")
    print(f"  Python:   {report['python']}")
    for k, v in libs.items():
        print(f"  {k:<24s} {'OK (' + Path(v).parent.name + ')' if v else 'MISSING'}")
    if gpu_info.get("cuda_available"):
        print(
            f"  GPU:      {gpu_info['device_name']} "
            f"({gpu_info['free_vram_mb']} / {gpu_info['total_vram_mb']} MB free)"
        )
    else:
        print("  GPU:      CPU mode")
    print(f"  Corpus:   {cdir} ({'found' if report['corpus_exists'] else 'not built yet'})")
    if atlas_info:
        print(
            f"  Atlas:    {atlas_info.get('num_docs'):,} pages, "
            f"{atlas_info.get('num_shards')} slices, {atlas_info.get('bytes_per_page')} B/page"
        )
    cached_cnt = sum(1 for v in cached_models.values() if v)
    print(f"  Models:   {cached_cnt}/{len(cached_models)} HuggingFace models cached locally")
    return 0 if rust_ok else 1


def _cmd_start(args: argparse.Namespace) -> int:
    from meridian_app.server import main as server_main

    swarm_path: Path | None = args.swarm
    corpus_dir = args.corpus if args.corpus is not None else default_corpus_dir()
    if args.bootstrap and swarm_path is None:
        raw_peers = fetch_bootstrap_peers(args.bootstrap)
        verified: list[SwarmPeer] = []
        for peer in raw_peers:
            if onion_ping_rpc(peer, timeout_ms=2000) is not None:
                verified.append(peer)
        if not verified:
            raise RuntimeError(
                f"No reachable swarm peers found via bootstrap URL {args.bootstrap!r}"
            )
        atlas_path = Path(corpus_dir) / "atlas.json"
        if not atlas_path.is_file():
            raise FileNotFoundError(f"Expected sharded atlas at {atlas_path} for swarm bootstrap")
        atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
        swarm_path = write_swarm_config(
            Path(corpus_dir) / "bootstrap_swarm.json",
            verified,
            corpus_dir=corpus_dir,
            num_shards=int(atlas["num_shards"]),
            replicas=int(atlas.get("replicas", 3)),
        )
        print(
            f"Bootstrapped {len(verified)}/{len(raw_peers)} verified peers -> {swarm_path}",
            flush=True,
        )

    forwarded: list[str] = ["--corpus", str(corpus_dir), "--host", args.host, "--port", str(args.port)]
    if swarm_path is not None:
        forwarded.extend(["--swarm", str(swarm_path)])
    if args.no_warmup:
        forwarded.append("--no-warmup")
    return int(server_main(forwarded))


def _cmd_node(args: argparse.Namespace) -> int:
    node_bin = _find_rust_artifact("meridian-node")
    if node_bin is None:
        raise FileNotFoundError(
            "Compiled `meridian-node` binary not found. Run `cargo build --release --workspace`."
        )
    corpus_dir = Path(args.corpus) if args.corpus is not None else default_corpus_dir()
    shards_dir = (corpus_dir / "shards") if (corpus_dir / "shards").is_dir() else corpus_dir
    shard_ids = sorted(
        {int(s.strip()) for s in str(args.shards).split(",") if s.strip()}
    )
    if not shard_ids:
        raise ValueError("Provide at least one shard ID via --shards (e.g. --shards 0,1,2)")

    peer_id = int(args.peer_id) if args.peer_id is not None else (2000 + secrets.randbelow(8000))
    subnet = int(args.subnet) if args.subnet is not None else ((peer_id % 200) + 10)
    key_hex = str(args.key_hex).strip() if args.key_hex else secrets.token_bytes(32).hex()
    if len(key_hex) != 64:
        raise ValueError("--key-hex must be exactly 64 hex characters (32 bytes)")

    cmd = [
        str(node_bin),
        "--peer-id",
        str(peer_id),
        "--subnet",
        str(subnet),
        "--bind",
        str(args.bind),
        "--key-hex",
        key_hex,
        "--shards-dir",
        str(shards_dir),
        "--shards",
        ",".join(str(s) for s in shard_ids),
        "--mix-jitter-ms",
        str(max(0, int(args.mix_jitter_ms))),
        "--keep-alive",
    ]
    if args.advertise:
        cmd.extend(["--advertise-addr", str(args.advertise).strip()])
    if args.allow_public_relays:
        cmd.append("--allow-public-relays")

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stopping = False

    def _on_signal(signum: int, _frame: Any) -> None:
        nonlocal stopping
        del signum
        stopping = True
        if proc.poll() is None:
            proc.terminate()

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    try:
        assert proc.stdout is not None
        ready_line = proc.stdout.readline().strip()
        if not ready_line:
            err_msg = proc.stderr.read() if proc.stderr is not None else ""
            raise RuntimeError(f"meridian-node failed to start: {err_msg}")
        info = json.loads(ready_line)
        peer = SwarmPeer(
            peer_id=peer_id,
            subnet_prefix=subnet,
            pow_bits=18,
            addr=str(info["addr"]),
            key_bytes=bytes.fromhex(key_hex),
            assigned_shards=tuple(int(s) for s in info.get("shards", shard_ids)),
        )
        invite = encode_peer_invite(peer)
        print(
            f"Meridian Peer {peer.peer_id} online | addr={peer.addr} | shards={list(peer.assigned_shards)}",
            flush=True,
        )
        print(f"Share this invite link to connect another computer:\n  {invite}", flush=True)

        if args.announce:
            target = normalize_bootstrap_url(args.announce)
            req = urllib.request.Request(
                target,
                data=json.dumps({"invite": invite}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                print(f"Announced to {target} (HTTP {resp.status})", flush=True)

        while not stopping and proc.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
    return 0


def _cmd_join(args: argparse.Namespace) -> int:
    endpoint = normalize_bootstrap_url(args.target)
    if args.invite:
        payload: dict[str, Any] = {"invite": args.invite.strip()}
    elif args.bootstrap:
        payload = {"bootstrap_url": args.bootstrap.strip()}
    else:
        raise ValueError("Provide --invite or --bootstrap")

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    print(json.dumps(data, indent=2))
    return 0


def _cmd_crawl(args: argparse.Namespace) -> int:
    if not (args.topic or args.url or args.feed_url or args.webindex):
        raise ValueError("Provide --topic, --url, --feed-url, or --webindex")
    corpus_dir = args.corpus if args.corpus is not None else default_corpus_dir()
    eng = MeridianSearchEngine.from_corpus_dir(corpus_dir, swarm_config=args.swarm)
    try:
        summary = eng.crawl_fresh(
            topic=args.topic,
            url=args.url,
            feed_url=args.feed_url,
            webindex_url=args.webindex,
            max_docs=int(args.max_docs),
            pow_bits=int(args.pow_bits),
        )
    finally:
        eng.close()
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_publish(args: argparse.Namespace) -> int:
    summary = publish_directory_to_webindex(
        args.domain,
        args.input,
        args.output,
        base_url=args.base_url,
        pow_bits=int(args.pow_bits),
    )
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="meridian",
        description="Meridian decentralized peer-to-peer web search CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check Python, Rust libraries, GPU, models, and corpus.")
    p_doc.add_argument("--json", action="store_true", help="Output diagnostic summary as JSON.")

    p_start = sub.add_parser("start", help="Launch the local Meridian web search UI server.")
    p_start.add_argument("--corpus", type=Path, default=None)
    p_start.add_argument("--swarm", type=Path, default=None)
    p_start.add_argument("--bootstrap", type=str, default=None, help="Remote Meridian URL to bootstrap peers from.")
    p_start.add_argument("--host", type=str, default="127.0.0.1")
    p_start.add_argument("--port", type=int, default=8787)
    p_start.add_argument("--no-warmup", action="store_true")

    p_swarm = sub.add_parser("swarm", help="Launch a local N-node encrypted P2P swarm + UI.")
    p_swarm.add_argument("--corpus", type=Path, default=None)
    p_swarm.add_argument("--nodes", type=int, default=6)
    p_swarm.add_argument("--replicas", type=int, default=3)
    p_swarm.add_argument("--base-port", type=int, default=9101)
    p_swarm.add_argument("--mix-jitter-ms", type=int, default=4)
    p_swarm.add_argument("--web-host", type=str, default="127.0.0.1")
    p_swarm.add_argument("--web-port", type=int, default=8787)
    p_swarm.add_argument("--no-web", action="store_true")

    p_node = sub.add_parser("node", help="Run a standalone shard host peer and print invite link.")
    p_node.add_argument("--shards", type=str, required=True, help="Comma-separated shard IDs (e.g. 0,1,2).")
    p_node.add_argument("--corpus", type=Path, default=None)
    p_node.add_argument("--bind", type=str, default="0.0.0.0:9101")
    p_node.add_argument("--advertise", type=str, default=None, help="Public/LAN host:port advertised to peers.")
    p_node.add_argument("--peer-id", type=int, default=None)
    p_node.add_argument("--subnet", type=int, default=None)
    p_node.add_argument("--key-hex", type=str, default=None)
    p_node.add_argument("--mix-jitter-ms", type=int, default=4)
    p_node.add_argument("--allow-public-relays", action="store_true")
    p_node.add_argument("--announce", type=str, default=None, help="Running Meridian UI URL to join immediately.")

    p_join = sub.add_parser("join", help="Join a remote peer invite or bootstrap URL on a running UI.")
    p_join.add_argument("--target", type=str, default="http://127.0.0.1:8787")
    p_join.add_argument("--invite", type=str, default=None)
    p_join.add_argument("--bootstrap", type=str, default=None)

    p_search = sub.add_parser("search", help="Run a local or P2P search from the terminal.")
    p_search.add_argument("query", type=str)
    p_search.add_argument("--corpus", type=Path, default=None)
    p_search.add_argument("--swarm", type=Path, default=None)
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--page", type=int, default=1)
    p_search.add_argument("--prefer-recent", action="store_true")
    p_search.add_argument("--lens", action="append", default=None)
    p_search.add_argument("--summarize", action="store_true")
    p_search.add_argument("--rerank", action="store_true")
    p_search.add_argument("--no-verify-links", action="store_true")

    p_crawl = sub.add_parser("crawl", help="Crawl live research pages or ingest /.well-known/webindex.")
    p_crawl.add_argument("--corpus", type=Path, default=None)
    p_crawl.add_argument("--swarm", type=Path, default=None)
    p_crawl.add_argument("--topic", type=str, default=None)
    p_crawl.add_argument("--url", type=str, default=None)
    p_crawl.add_argument("--feed-url", type=str, default=None)
    p_crawl.add_argument("--webindex", type=str, default=None)
    p_crawl.add_argument("--max-docs", type=int, default=10)
    p_crawl.add_argument("--pow-bits", type=int, default=12)

    p_pub = sub.add_parser("publish", help="Generate a signed /.well-known/webindex MWI1 bundle.")
    p_pub.add_argument("--domain", type=str, required=True)
    p_pub.add_argument("--input", type=Path, required=True)
    p_pub.add_argument("--output", type=Path, required=True)
    p_pub.add_argument("--base-url", type=str, default=None)
    p_pub.add_argument("--pow-bits", type=int, default=12)

    p_mcp = sub.add_parser("mcp", help="Run the stdio JSON-RPC 2.0 MCP server.")
    p_mcp.add_argument("--corpus", type=Path, default=None)
    p_mcp.add_argument("--swarm", type=Path, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    _ensure_repo_on_path()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "start":
        return _cmd_start(args)
    if args.command == "swarm":
        from scripts.run_local_swarm import main as swarm_main

        fwd: list[str] = [
            "--nodes",
            str(args.nodes),
            "--replicas",
            str(args.replicas),
            "--base-port",
            str(args.base_port),
            "--mix-jitter-ms",
            str(args.mix_jitter_ms),
            "--web-host",
            args.web_host,
            "--web-port",
            str(args.web_port),
        ]
        if args.corpus is not None:
            fwd.extend(["--corpus", str(args.corpus)])
        if args.no_web:
            fwd.append("--no-web")
        return int(swarm_main(fwd))
    if args.command == "node":
        return _cmd_node(args)
    if args.command == "join":
        return _cmd_join(args)
    if args.command == "search":
        from scripts.search_demo import main as search_main

        fwd = [args.query, "--top-k", str(args.top_k), "--page", str(args.page)]
        if args.corpus is not None:
            fwd.extend(["--corpus", str(args.corpus)])
        if args.swarm is not None:
            fwd.extend(["--swarm", str(args.swarm)])
        if args.prefer_recent:
            fwd.append("--prefer-recent")
        if args.lens:
            for ln in args.lens:
                fwd.extend(["--lens", str(ln)])
        if args.summarize:
            fwd.append("--summarize")
        if args.rerank:
            fwd.append("--rerank")
        if args.no_verify_links:
            fwd.append("--no-verify-links")
        return int(search_main(fwd))
    if args.command == "crawl":
        return _cmd_crawl(args)
    if args.command == "publish":
        return _cmd_publish(args)
    if args.command == "mcp":
        from meridian_app.mcp_server import main as mcp_main

        fwd = []
        if args.corpus is not None:
            fwd.extend(["--corpus", str(args.corpus)])
        if args.swarm is not None:
            fwd.extend(["--swarm", str(args.swarm)])
        return int(mcp_main(fwd))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
