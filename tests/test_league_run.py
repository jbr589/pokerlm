"""Tests of `pokerlm.league.run._make_client` — wiring of the
"reasoning off" setting: the client built for a model listed in
`REASONING_OFF_EXTRA_BODY` (the single registry of `pokerlm.llm.client`) must
carry the documented `extra_body`; that of a model missing from the registry
(Haiku, Gemini) carries none. No network — we inspect the `extra_body`
attribute of the built client, without ever calling `.complete()`.
"""

from __future__ import annotations

import pytest

from pokerlm.league.run import _make_client
from pokerlm.llm.client import REASONING_OFF_EXTRA_BODY

FAKE_KEY_VALUE = "FAKEKEY-abcdEFGH12345678-do-not-leak"


def test_make_client_sets_documented_extra_body_for_deepseek(monkeypatch):
    """`deepseek-v4-flash` is listed in `REASONING_OFF_EXTRA_BODY` — the client
    built by `_make_client` must carry this setting without the caller
    having to ask for it explicitly."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", FAKE_KEY_VALUE)

    client = _make_client("deepseek-v4-flash")

    assert client._extra_body == REASONING_OFF_EXTRA_BODY["deepseek-v4-flash"]


def test_make_client_sets_documented_extra_body_for_openrouter_reasoning_model(monkeypatch):
    """Same on the OpenRouter side, for a model of the registry (`qwen/qwen3.7-flash`)."""
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY_VALUE)

    client = _make_client("qwen/qwen3.7-flash")

    assert client._extra_body == REASONING_OFF_EXTRA_BODY["qwen/qwen3.7-flash"]


def test_make_client_leaves_anthropic_client_without_extra_body(monkeypatch):
    """`claude-haiku-4-5` is not in the registry (and `AnthropicClient` has
    no notion of `extra_body` anyway) — no wiring to do here."""
    pytest.importorskip("anthropic", reason="`llm` extra missing — `uv sync --extra llm`")
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY_VALUE)

    client = _make_client("claude-haiku-4-5")

    assert not hasattr(client, "extra_body")


def test_make_client_leaves_unflagged_openrouter_model_without_extra_body(monkeypatch):
    """An OpenRouter model missing from the registry (e.g. Gemini) must receive
    NOTHING in `extra_body` — the wiring must never flag an undocumented
    model."""
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY_VALUE)
    assert "google/gemini-3-flash-preview" not in REASONING_OFF_EXTRA_BODY

    client = _make_client("google/gemini-3-flash-preview")

    assert client._extra_body is None
