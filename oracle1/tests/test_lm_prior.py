"""Offline unit tests for oracle1.lm_prior gating logic."""

from __future__ import annotations

from oracle1.lm_prior import should_use_lm_prior


def test_should_use_lm_prior_env_overrides(monkeypatch) -> None:
    short_texts = ["short text"] * 10
    long_texts = [("word " * 80).strip()] * 2500

    monkeypatch.delenv("MERIDIAN_LM_PRIOR", raising=False)
    assert should_use_lm_prior(long_texts) is False

    monkeypatch.setenv("MERIDIAN_LM_PRIOR", "off")
    assert should_use_lm_prior(long_texts) is False

    monkeypatch.setenv("MERIDIAN_LM_PRIOR", "on")
    assert should_use_lm_prior(short_texts) is True

    monkeypatch.setenv("MERIDIAN_LM_PRIOR", "auto")
    assert should_use_lm_prior(short_texts) is False
    # Short synthetic passages (even with long decoy tokens) stay off
    assert should_use_lm_prior(["xdecoy_1234_10_abcd " * 20] * 2500) is False
