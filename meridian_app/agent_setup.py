"""Non-interactive MCP configuration generator and applier for AI coding agents."""

from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path
from typing import Any

SUPPORTED_AGENT_CLIENTS: tuple[str, ...] = (
    "claude-code",
    "codex",
    "cursor",
    "claude-desktop",
    "generic",
)


def _resolve_venv_python(repo_root: Path) -> Path:
    plat = sys.platform.lower()
    if plat.startswith("win") or plat.startswith("cygwin"):
        cand = repo_root / ".venv" / "Scripts" / "python.exe"
        if cand.is_file():
            return cand
    else:
        for name in ("python", "python3"):
            cand = repo_root / ".venv" / "bin" / name
            if cand.is_file():
                return cand
    return Path(sys.executable).resolve()


def _default_config_path(client: str, repo_root: Path) -> Path:
    home = Path.home()
    if client == "claude-code":
        return repo_root / ".mcp.json"
    if client == "codex":
        return home / ".codex" / "config.toml"
    if client == "cursor":
        return home / ".cursor" / "mcp.json"
    if client == "claude-desktop":
        plat = sys.platform.lower()
        if plat.startswith("darwin"):
            return home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
        if plat.startswith("win") or plat.startswith("cygwin"):
            appdata = os.environ.get("APPDATA", "").strip()
            base = Path(appdata) if appdata else (home / "AppData" / "Roaming")
            return base / "Claude" / "claude_desktop_config.json"
        return home / ".config" / "Claude" / "claude_desktop_config.json"
    return repo_root / "mcp_meridian.json"


def resolve_agent_paths(
    repo_root: Path,
    *,
    corpus_dir: Path | None = None,
    swarm_path: Path | None = None,
) -> dict[str, Any]:
    """Resolve absolute Python, corpus, and optional swarm paths for MCP servers."""
    abs_root = Path(repo_root).resolve()
    py_path = _resolve_venv_python(abs_root)
    if corpus_dir is not None:
        cpath = Path(corpus_dir)
        abs_corpus = cpath.resolve() if cpath.is_absolute() else (abs_root / cpath).resolve()
    else:
        from meridian_app.engine import default_corpus_dir

        rel = default_corpus_dir()
        abs_corpus = rel.resolve() if rel.is_absolute() else (abs_root / rel).resolve()

    abs_swarm: Path | None = None
    if swarm_path is not None:
        sp = Path(swarm_path)
        abs_swarm = sp.resolve() if sp.is_absolute() else (abs_root / sp).resolve()

    return {
        "repo_root": str(abs_root),
        "python": str(py_path),
        "corpus": str(abs_corpus),
        "swarm": str(abs_swarm) if abs_swarm is not None else None,
    }


def _toml_str(value: str) -> str:
    return json.dumps(str(value))


def _format_codex_toml_section(command: str, args: list[str], cwd: str) -> str:
    args_toml = ", ".join(_toml_str(a) for a in args)
    return "\n".join(
        [
            "[mcp_servers.meridian]",
            f"command = {_toml_str(command)}",
            f"args = [{args_toml}]",
            f"cwd = {_toml_str(cwd)}",
        ]
    )


def _merge_codex_toml(existing_text: str, section_block: str) -> str:
    """Replace or append `[mcp_servers.meridian]` cleanly while preserving other sections."""
    lines = existing_text.splitlines()
    kept: list[str] = []
    skipping_meridian = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            header = stripped.strip("[]").strip()
            if header == "mcp_servers.meridian" or header.startswith("mcp_servers.meridian."):
                skipping_meridian = True
                continue
            skipping_meridian = False
        if not skipping_meridian:
            kept.append(line)

    while kept and not kept[-1].strip():
        kept.pop()

    if kept:
        return "\n".join(kept) + "\n\n" + section_block + "\n"
    return section_block + "\n"


def build_agent_config(
    client: str,
    *,
    repo_root: Path,
    corpus_dir: Path | None = None,
    swarm_path: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Generate exact deterministic MCP config snippets and CLI setup instructions."""
    norm_client = client.strip().lower()
    if norm_client not in SUPPORTED_AGENT_CLIENTS:
        supported = ", ".join(SUPPORTED_AGENT_CLIENTS)
        raise ValueError(f"Unsupported client {client!r}. Expected one of: {supported}")

    paths = resolve_agent_paths(repo_root, corpus_dir=corpus_dir, swarm_path=swarm_path)
    py_exe = paths["python"]
    abs_root = paths["repo_root"]
    abs_corpus = paths["corpus"]
    abs_swarm = paths["swarm"]

    args = ["-m", "meridian_app.mcp_server", "--corpus", abs_corpus]
    if abs_swarm is not None:
        args.extend(["--swarm", abs_swarm])

    target = (
        Path(config_path).expanduser().resolve()
        if config_path is not None
        else _default_config_path(norm_client, Path(abs_root))
    )

    mcp_entry: dict[str, Any] = {
        "command": py_exe,
        "args": args,
        "cwd": abs_root,
    }
    json_payload = {"mcpServers": {"meridian": mcp_entry}}
    toml_snippet = _format_codex_toml_section(py_exe, args, abs_root)

    if norm_client == "codex":
        config_format = "toml"
        snippet = toml_snippet
        cli_cmd = "codex mcp add meridian -- " + " ".join(
            shlex.quote(part) for part in [py_exe, *args]
        )
    else:
        config_format = "json"
        snippet = json.dumps(json_payload, indent=2)
        if norm_client == "claude-code":
            cli_cmd = "claude mcp add --transport stdio meridian -- " + " ".join(
                shlex.quote(part) for part in [py_exe, *args]
            )
        else:
            cli_cmd = " ".join(shlex.quote(part) for part in [py_exe, *args])

    return {
        "client": norm_client,
        "repo_root": abs_root,
        "python": py_exe,
        "corpus": abs_corpus,
        "swarm": abs_swarm,
        "mcp_command": [py_exe, *args],
        "mcp_entry": mcp_entry,
        "cli_install_command": cli_cmd,
        "config_format": config_format,
        "config_path": str(target),
        "config_snippet": snippet,
        "verify_command": (
            f"{shlex.quote(py_exe)} -m meridian_app.cli search "
            f'"how do black holes form" --corpus {shlex.quote(abs_corpus)} --no-verify-links'
        ),
        "applied": False,
    }


def apply_agent_config(
    plan: dict[str, Any],
    *,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Idempotently merge Meridian MCP configuration into the target JSON/TOML file."""
    target = Path(config_path) if config_path is not None else Path(str(plan["config_path"]))
    target = target.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")

    if plan["config_format"] == "toml":
        existing_text = target.read_text(encoding="utf-8") if target.is_file() else ""
        merged_toml = _merge_codex_toml(existing_text, str(plan["config_snippet"]))
        tmp.write_text(merged_toml, encoding="utf-8")
        tmp.replace(target)
    else:
        existing_obj: dict[str, Any] = {}
        if target.is_file():
            raw_text = target.read_text(encoding="utf-8").strip()
            if raw_text:
                parsed = json.loads(raw_text)
                if not isinstance(parsed, dict):
                    raise ValueError(f"Expected JSON object in {target}")
                existing_obj = parsed
        servers = existing_obj.get("mcpServers")
        if servers is None:
            servers = {}
        if not isinstance(servers, dict):
            raise ValueError(f"Expected `mcpServers` object in {target}")
        servers["meridian"] = dict(plan["mcp_entry"])
        existing_obj["mcpServers"] = servers
        tmp.write_text(json.dumps(existing_obj, indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)

    out = dict(plan)
    out["config_path"] = str(target)
    out["applied"] = True
    return out
