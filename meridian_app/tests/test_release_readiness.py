"""Offline tests for release readiness, cross-platform native loaders, demo init & AI-agent setup."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml

from meridian_app.cli import main as cli_main
from meridian_app.demo_corpus import OFFLINE_DEMO_EMBED_MODEL
from meridian_app.engine import MeridianSearchEngine
from meridian_app.mcp_server import McpProtocolHandler
from meridian_app.native import binary_filename, cdylib_filename


def test_cross_platform_rust_filenames() -> None:
    assert cdylib_filename("meridian_compress", "linux") == "libmeridian_compress.so"
    assert cdylib_filename("meridian_compress", "darwin") == "libmeridian_compress.dylib"
    assert cdylib_filename("meridian_compress", "win32") == "meridian_compress.dll"

    assert binary_filename("meridian-node", "linux") == "meridian-node"
    assert binary_filename("meridian-node", "darwin") == "meridian-node"
    assert binary_filename("meridian-node", "win32") == "meridian-node.exe"


def test_offline_demo_init_search_synthesize_and_mcp(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MERIDIAN_SYNTH_MODE", "extractive")
    demo_dir = tmp_path / "demo_atlas"
    rc = cli_main(
        [
            "init",
            "--demo",
            "--offline",
            "--output",
            str(demo_dir),
            "--num-shards",
            "2",
            "--json",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["embed_model"] == OFFLINE_DEMO_EMBED_MODEL
    assert summary["num_docs"] >= 30
    assert summary["num_shards"] == 2
    assert (demo_dir / "docs.sqlite").is_file()
    assert (demo_dir / "atlas.json").is_file()
    assert (demo_dir / "shards" / "shard_00.mrd2").is_file()
    assert (demo_dir / "shards" / "shard_01.mrd2").is_file()

    eng = MeridianSearchEngine.from_corpus_dir(demo_dir)
    try:
        res = eng.search(
            "how do black holes form",
            top_k=5,
            verify_links=False,
            use_ai_shield=True,
        )
        assert res["results"]
        top_domains = [r["domain"] for r in res["results"][:3]]
        assert any("nasa.gov" in d or "wikipedia.org" in d for d in top_domains)

        synth = eng.synthesize("how do black holes form", results=res["results"], verify_links=False)
        assert synth["backend"] == "extractive"
        assert synth["answer"].strip()

        mcp = McpProtocolHandler(eng)
        call_resp = mcp.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {
                    "name": "meridian_search",
                    "arguments": {"query": "ovarian cancer research", "top_k": 3},
                },
            }
        )
        assert call_resp is not None
        payload = json.loads(call_resp["result"]["content"][0]["text"])
        assert payload["results"]
        assert any("cancer.gov" in r["domain"] or "nih.gov" in r["domain"] for r in payload["results"])
    finally:
        eng.close()

    with pytest.raises(FileNotFoundError, match="meridian init --demo"):
        MeridianSearchEngine.from_corpus_dir(tmp_path / "does_not_exist")


def test_setup_agent_formats_and_idempotent_apply(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus_dir = tmp_path / "demo_corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)

    for client in ("claude-code", "codex", "cursor", "claude-desktop", "generic"):
        rc = cli_main(
            [
                "setup-agent",
                "--client",
                client,
                "--corpus",
                str(corpus_dir),
                "--json",
            ]
        )
        assert rc == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["client"] == client
        assert Path(plan["corpus"]).is_absolute()
        assert Path(plan["python"]).is_absolute()
        assert "meridian_app.mcp_server" in plan["config_snippet"]

    mcp_json = tmp_path / ".mcp.json"
    mcp_json.write_text(
        json.dumps({"mcpServers": {"other_tool": {"command": "echo", "args": ["ok"]}}}),
        encoding="utf-8",
    )
    rc_cc = cli_main(
        [
            "setup-agent",
            "--client",
            "claude-code",
            "--corpus",
            str(corpus_dir),
            "--config-path",
            str(mcp_json),
            "--apply",
            "--json",
        ]
    )
    assert rc_cc == 0
    _ = capsys.readouterr()
    merged_json = json.loads(mcp_json.read_text(encoding="utf-8"))
    assert "other_tool" in merged_json["mcpServers"]
    assert merged_json["mcpServers"]["meridian"]["args"][0:2] == ["-m", "meridian_app.mcp_server"]

    codex_toml = tmp_path / "config.toml"
    codex_toml.write_text(
        'model = "gpt-5"\n\n[mcp_servers.existing]\ncommand = "foo"\n\n[mcp_servers.meridian]\ncommand = "/old"\n',
        encoding="utf-8",
    )
    for _ in range(2):
        rc_cx = cli_main(
            [
                "setup-agent",
                "--client",
                "codex",
                "--corpus",
                str(corpus_dir),
                "--config-path",
                str(codex_toml),
                "--apply",
                "--json",
            ]
        )
        assert rc_cx == 0
        _ = capsys.readouterr()
    final_toml = codex_toml.read_text(encoding="utf-8")
    assert 'model = "gpt-5"' in final_toml
    assert "[mcp_servers.existing]" in final_toml
    assert final_toml.count("[mcp_servers.meridian]") == 1
    assert "/old" not in final_toml


def test_open_source_release_files_and_ci_yaml() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    expected = (
        "LICENSE",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "AGENT_INSTALL.md",
        "llms.txt",
        os.path.join("skills", "meridian", "SKILL.md"),
        os.path.join("site", ".nojekyll"),
        os.path.join("site", "index.html"),
        os.path.join("site", "styles.css"),
        os.path.join("site", "app.js"),
        os.path.join("site", "assets", "hero-meridian.jpg"),
        os.path.join("site", "assets", "compression-diagram.jpg"),
        os.path.join("site", "assets", "onion-swarm.jpg"),
        os.path.join("site", "assets", "trust-lenses.jpg"),
        os.path.join(".github", "workflows", "ci.yml"),
        os.path.join(".github", "workflows", "pages.yml"),
    )
    for rel in expected:
        assert (root / rel).is_file(), f"Missing release artifact: {rel}"
        assert (root / rel).stat().st_size > 0 or rel.endswith(".nojekyll")

    # Launch planning notes stay private outside the public repository.
    assert not (root / "docs" / "LAUNCH_PLAN.md").exists()
    assert not (root / "docs" / "LAUNCH_DRAFTS.md").exists()

    ci_doc = yaml.safe_load((root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    assert "ubuntu-latest" in ci_doc["jobs"]["verify"]["strategy"]["matrix"]["os"]
    assert "macos-latest" in ci_doc["jobs"]["verify"]["strategy"]["matrix"]["os"]

    pages_doc = yaml.safe_load(
        (root / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    )
    steps = pages_doc["jobs"]["deploy"]["steps"]
    assert any(
        s.get("uses", "").startswith("actions/upload-pages-artifact")
        and s.get("with", {}).get("path") == "site"
        for s in steps
    )
    assert any(s.get("uses", "").startswith("actions/deploy-pages") for s in steps)

    site_html = (root / "site" / "index.html").read_text(encoding="utf-8")
    site_js = (root / "site" / "app.js").read_text(encoding="utf-8")
    readme_md = (root / "README.md").read_text(encoding="utf-8")
    llms_txt = (root / "llms.txt").read_text(encoding="utf-8")
    assert "innerHTML" not in site_html
    assert "innerHTML" not in site_js
    assert "meridian setup-agent" in site_html

    for asset_name in (
        "hero-meridian.jpg",
        "compression-diagram.jpg",
        "onion-swarm.jpg",
        "trust-lenses.jpg",
    ):
        assert f"assets/{asset_name}" in site_html, f"Missing {asset_name} in site/index.html"
        assert f"site/assets/{asset_name}" in readme_md, f"Missing {asset_name} in README.md"

    for doc_name, doc_text in (("README.md", readme_md), ("site/index.html", site_html), ("llms.txt", llms_txt)):
        assert "LAUNCH_PLAN" not in doc_text and "LAUNCH_DRAFTS" not in doc_text, doc_name

    banned_ai_tells = (
        "delve",
        "tapestry",
        "landscape",
        "groundbreaking",
        "game-changer",
        "thrilled to announce",
        "at its core",
        "seamless",
        "pivotal",
        "testament",
        "boasts",
    )
    for label, text in (("README.md", readme_md), ("site/index.html", site_html)):
        lowered = text.lower()
        for phrase in banned_ai_tells:
            assert phrase not in lowered, f"Humanizer violation in {label}: {phrase}"

    agents_md = (root / "AGENTS.md").read_text(encoding="utf-8")
    assert "/home/elvis" not in agents_md
    assert "## 6. Response Style" in agents_md
