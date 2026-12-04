"""Tests of `pokerlm.league.agents` — no network (fake client), no trained
checkpoint (tiny model, pattern of `tests/test_ui_agent.py`).

Five families:

  1. `LLMAgent` strict parsing: a legal token on the first try consumes neither
     retry nor fallback; an EMPTY text (measured upstream) or an off-list one
     triggers the retry -> fallback path, never an exception;
  2. `LLMAgent` raises `LLMUnavailableError` (and ONLY that) when the
     `Completion` still carries `raw_error` — without ever touching the engine;
  3. `_fallback_token` (pure function) respects the `x -> c -> f` order;
  4. `PokerLMAgent` refuses `decide()` without a prior `reset_for_deal()`, and
     delegates a deterministic sampling stream once reseeded;
  5. the two free controls (`AlwaysFoldAgent`, `RandomLegalAgent`) never
     play a token outside `engine.legal_actions()`.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")  # pokerlm.league.agents imports pokerlm.ui.agent (torch)

from pokerlm.league.agents import (
    AlwaysFoldAgent,
    LLMAgent,
    LLMUnavailableError,
    PokerLMAgent,
    RandomLegalAgent,
    _fallback_token,
)
from pokerlm.llm.client import Completion
from pokerlm.model import build_model
from pokerlm.table.engine import Engine


def _empty_usage() -> dict:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }


class _FakeClient:
    """Returns the `Completion`s of `texts`, one per call, never any network."""

    def __init__(self, texts, *, usage=None):
        self._texts = list(texts)
        self._usage = usage or _empty_usage()
        self.calls = 0

    def complete(self, prompt_system, prompt_user, *, max_tokens, stop=None):
        self.calls += 1
        text = self._texts.pop(0)
        return Completion(text=text, usage=dict(self._usage), model="fake-model", latency_s=0.0, raw_error=None)


class _RawErrorClient:
    """Simulates a provider that keeps failing after its own internal
    retries (see `pokerlm.llm.client.OpenAICompatClient`, 3 attempts)."""

    def __init__(self, detail: str = "HTTP 500"):
        self._detail = detail
        self.calls = 0

    def complete(self, prompt_system, prompt_user, *, max_tokens, stop=None):
        self.calls += 1
        return Completion(text="", usage=_empty_usage(), model="fake-model", latency_s=0.0, raw_error=self._detail)


def _tiny_model(seed: int = 0):
    model = build_model(seed=seed, context_len=64, dim=32, n_layers=2, n_heads=2)
    model.eval()
    return model


def _fresh_hand(seed: int = 0):
    engine = Engine(seed=seed)
    engine.start_new_hand()
    return engine, engine.to_act


# ── 1. Strict parsing + retry -> fallback path ──────────────────────────────


def test_llm_agent_accepts_exact_legal_token_on_first_try():
    engine, seat = _fresh_hand()
    client = _FakeClient(["c"])
    decision = LLMAgent(client, "fake-model").decide(engine, seat)

    assert decision.applied.token == "c"
    assert decision.stats.illegal_responses == 0
    assert decision.stats.retries == 0
    assert decision.stats.fallbacks == 0
    assert client.calls == 1


def test_llm_agent_treats_empty_text_as_off_format_not_a_crash():
    """Measured upstream: deepseek-v4-flash / qwen3.7-flash return an
    empty text at a short `max_tokens` (they reason by default)."""
    engine, seat = _fresh_hand()
    client = _FakeClient(["", "f"])
    decision = LLMAgent(client, "fake-model").decide(engine, seat)

    assert decision.applied.token == "f"
    assert decision.stats.illegal_responses == 1
    assert decision.stats.retries == 1
    assert decision.stats.fallbacks == 0


def test_llm_agent_strips_whitespace_before_matching():
    engine, seat = _fresh_hand()
    client = _FakeClient([" c \n"])
    decision = LLMAgent(client, "fake-model").decide(engine, seat)
    assert decision.applied.token == "c"
    assert decision.stats.illegal_responses == 0


def test_llm_agent_on_usage_callback_fires_for_every_network_call():
    usages = []
    client = _FakeClient(["banana", "c"])
    LLMAgent(client, "fake-model", on_usage=usages.append).decide(*_fresh_hand())
    assert len(usages) == 2  # initial attempt + retry


# ── 2. LLMUnavailableError, and only that, on a persistent raw_error ────────


def test_llm_agent_raises_llm_unavailable_on_persistent_raw_error():
    engine, seat = _fresh_hand()
    client = _RawErrorClient()
    with pytest.raises(LLMUnavailableError):
        LLMAgent(client, "fake-model").decide(engine, seat)
    # No action was applied: it is still the same seat that must speak.
    assert engine.to_act == seat
    assert client.calls == 1  # no retry attempt on a network error


# ── 3. `_fallback_token` — x -> c -> f order ─────────────────────────────────


def test_fallback_token_priority_order():
    assert _fallback_token(["f", "x", "b_2x", "a"]) == "x"
    assert _fallback_token(["f", "c", "r_2x", "a"]) == "c"
    assert _fallback_token(["f"]) == "f"


# ── 4. PokerLMAgent: wiring safeguard + determinism ─────────────────────────


def test_pokerlm_agent_refuses_decide_without_reset_for_deal():
    engine, seat = _fresh_hand()
    with pytest.raises(RuntimeError):
        PokerLMAgent(_tiny_model()).decide(engine, seat)


def test_pokerlm_agent_is_deterministic_once_reset_for_deal():
    model = _tiny_model()

    def _play(seed: int):
        agents = {0: PokerLMAgent(model), 1: PokerLMAgent(model)}
        for agent in agents.values():
            agent.reset_for_deal(seed)
        engine = Engine(seed=seed)
        engine.start_new_hand()
        tokens = []
        while engine.to_act is not None:
            seat = engine.to_act
            tokens.append(agents[seat].decide(engine, seat).applied.token)
        return tokens

    assert _play(42) == _play(42)


# ── 5. Free controls: never a token outside legality ────────────────────────


def test_always_fold_agent_always_folds():
    engine = Engine(seed=3)
    for _ in range(5):
        engine.start_new_hand()
        seat = engine.to_act
        decision = AlwaysFoldAgent().decide(engine, seat)
        assert decision.applied.kind == "fold"
        assert decision.applied.token == "f"


def test_random_legal_agent_only_ever_requests_legal_tokens():
    agent = RandomLegalAgent(seed=11)
    engine = Engine(seed=11)
    engine.start_new_hand()
    steps = 0
    while engine.to_act is not None and steps < 300:
        seat = engine.to_act
        legal_before = set(engine.legal_actions(seat))
        decision = agent.decide(engine, seat)
        assert decision.applied.requested_token in legal_before
        steps += 1
    assert steps > 0


def test_random_legal_agent_is_deterministic_given_same_seed():
    def _play(seed: int):
        agent = RandomLegalAgent(seed=99)
        engine = Engine(seed=seed)
        engine.start_new_hand()
        tokens = []
        while engine.to_act is not None:
            seat = engine.to_act
            tokens.append(agent.decide(engine, seat).applied.requested_token)
        return tokens

    assert _play(5) == _play(5)
