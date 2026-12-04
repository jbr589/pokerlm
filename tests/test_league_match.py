"""Tests of `pokerlm.league.match` — no network (`ScriptedAgent`/`_FakeClient`,
no model loaded). Five properties, those required of the
league:

  (a) `play_deal(s, …)` deals the SAME cards whatever the actions;
  (b) `play_duplicate` serves the SAME cards to both orientations, with seats
      swapped;
  (c) an illegal response (`LLMAgent` facing a fake provider) is
      COUNTED and never applied to the engine;
  (d) an interrupted deal (`PrefixTooLongError`) returns `status="aborted"`
      without raising — and any OTHER exception is never swallowed;
  (e) the CPN views produced remain valid in the sense of
      `pokerlm.validity.validate_hand` (the engine's judge, never rewritten here
      — pattern of `pokerlm/ui/selfcheck.py`).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")  # pokerlm.league.agents imports pokerlm.ui.agent (torch)

from pokerlm.league.agents import AlwaysFoldAgent, LLMAgent, RandomLegalAgent
from pokerlm.league.match import (
    ORIENTATION_DIRECT,
    ORIENTATION_MIRROR,
    STATUS_ABORTED,
    STATUS_OK,
    play_deal,
    play_duplicate,
)
from pokerlm.llm.client import Completion
from pokerlm.ui.agent import PrefixTooLongError
from pokerlm.validity import validate_hand


def _empty_usage() -> dict:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }


class ScriptedAgent:
    """An `Agent` whose decision, on each turn, is computed by
    `policy(engine, seat, legal_tokens) -> token` — fixed responses, no
    randomness, no network."""

    def __init__(self, policy):
        self._policy = policy

    def decide(self, engine, seat):
        legal = engine.legal_actions(seat)
        token = self._policy(engine, seat, legal)
        applied = engine.apply_action(token)
        from dataclasses import dataclass

        @dataclass
        class _Decision:
            seat: int
            applied: object

        return _Decision(seat=seat, applied=applied)


def _passive_policy(engine, seat, legal):
    """Check if possible, otherwise call, otherwise fold — never any aggression:
    drives a hand quickly to showdown (or to a fold) in a few turns."""
    for token in ("x", "c"):
        if token in legal:
            return token
    return "f"


def _aggressive_policy(engine, seat, legal):
    """Biggest bet/raise available (often all-in) — produces an action
    history VERY different from `_passive_policy` on the same
    deal, a necessary condition for test (a) to prove something."""
    aggressive_tokens = [t for t in legal if t == "a" or t.startswith("b_") or t.startswith("r_")]
    if aggressive_tokens:
        return aggressive_tokens[-1]
    return _passive_policy(engine, seat, legal)


class _RaisingAgent:
    """Raises `exc` on the first `decide()` — never any action applied."""

    def __init__(self, exc: Exception):
        self._exc = exc

    def decide(self, engine, seat):
        raise self._exc


class _FakeClient:
    """Returns the `Completion`s of `texts`, in order, one per call —
    no socket opened (see `pokerlm.llm.client.Transport`, which is not even
    reused here: `LLMAgent` only knows `.complete(...)`)."""

    def __init__(self, texts):
        self._texts = list(texts)
        self.calls = 0

    def complete(self, prompt_system, prompt_user, *, max_tokens, stop=None):
        self.calls += 1
        text = self._texts.pop(0)
        return Completion(text=text, usage=_empty_usage(), model="fake-model", latency_s=0.0, raw_error=None)


# ── (a) same deal, identical cards whatever the actions ─────────────────────


def test_play_deal_same_seed_gives_same_cards_regardless_of_actions():
    seed = 4242
    passive = play_deal(seed, {0: ScriptedAgent(_passive_policy), 1: ScriptedAgent(_passive_policy)})
    aggressive = play_deal(
        seed, {0: ScriptedAgent(_aggressive_policy), 1: ScriptedAgent(_aggressive_policy)}
    )

    assert passive.status == STATUS_OK
    assert aggressive.status == STATUS_OK
    assert passive.hole_cards == aggressive.hole_cards
    assert passive.board == aggressive.board
    # Proof that the test really compares two different games — without which
    # the equality of the cards would prove nothing.
    assert passive.action_log != aggressive.action_log


def test_play_deal_distinct_seeds_give_distinct_cards():
    a = play_deal(1, {0: ScriptedAgent(_passive_policy), 1: ScriptedAgent(_passive_policy)})
    b = play_deal(2, {0: ScriptedAgent(_passive_policy), 1: ScriptedAgent(_passive_policy)})
    assert a.hole_cards != b.hole_cards or a.board != b.board


# ── (b) play_duplicate: same cards, seats swapped ───────────────────────────


def test_play_duplicate_swaps_seats_but_keeps_same_cards():
    seed = 777
    agent_a = ScriptedAgent(_passive_policy)
    agent_b = ScriptedAgent(_aggressive_policy)

    first, second = play_duplicate(seed, agent_a, agent_b)

    assert first.orientation == ORIENTATION_DIRECT
    assert second.orientation == ORIENTATION_MIRROR
    assert first.status == STATUS_OK
    assert second.status == STATUS_OK
    # Same seed => same shuffled deck, whichever agent is assigned to
    # each seat: `Engine.start_new_hand()` only knows the SEAT,
    # never the agent that occupies it (module docstring §). Both
    # orientations therefore serve the SAME cards, indexed by seat.
    assert first.hole_cards == second.hole_cards
    assert first.board == second.board
    # What really swaps is the agent assigned to each seat:
    # `agent_a` is in seat 0 in `first` (its hand there is
    # `first.hole_cards[0]`), in seat 1 in `second` (its hand there becomes
    # `second.hole_cards[1]` == `first.hole_cards[1]`) — two DIFFERENT
    # hands for the same agent, exactly the principle that cancels the
    # variance of the cards within the pair.
    assert first.hole_cards[0] != first.hole_cards[1]


# ── (c) illegal response: counted, never applied ────────────────────────────


def test_illegal_response_is_never_applied_but_counted_then_retried():
    # "banana" is not a legal token on any street — purely off-format.
    client = _FakeClient(["banana", "c"])
    llm_agent = LLMAgent(client, "fake-model")

    result = play_deal(1234, {0: llm_agent, 1: AlwaysFoldAgent()})

    assert result.status == STATUS_OK
    assert result.illegal_response_count == 1
    assert result.retry_count == 1
    assert result.fallback_count == 0
    assert client.calls == 2
    # Seat 0 did play "c" (the retry's return), never "banana".
    assert result.action_log[0].seat == 0
    assert result.action_log[0].token == "c"


def test_illegal_response_falls_back_when_retry_is_also_illegal():
    client = _FakeClient(["banana", "kiwi"])
    llm_agent = LLMAgent(client, "fake-model")

    result = play_deal(5678, {0: llm_agent, 1: AlwaysFoldAgent()})

    assert result.status == STATUS_OK
    assert result.illegal_response_count == 2
    assert result.retry_count == 1
    assert result.fallback_count == 1
    # Preflop, on the first turn, "x" is never legal (see Engine.legal_actions):
    # the documented fallback (x -> c -> f) therefore lands on "c".
    assert result.action_log[0].token == "c"


def test_empty_response_counts_as_off_format_not_a_crash():
    """Measured upstream: deepseek-v4-flash / qwen3.7-flash return an
    EMPTY text at a short max_tokens (they reason by default) — never an
    exception, always the retry -> fallback path."""
    client = _FakeClient(["", ""])
    llm_agent = LLMAgent(client, "fake-model")

    result = play_deal(2024, {0: llm_agent, 1: AlwaysFoldAgent()})

    assert result.status == STATUS_OK
    assert result.illegal_response_count == 2
    assert result.fallback_count == 1


# ── (d) interrupted deal: abort without raising, and nothing else aborts ────


def test_prefix_too_long_error_aborts_the_deal_without_raising():
    result = play_deal(
        99,
        {0: _RaisingAgent(PrefixTooLongError("prefix too long")), 1: AlwaysFoldAgent()},
    )

    assert result.status == STATUS_ABORTED
    assert result.abort_reason is not None
    assert "PrefixTooLongError" in result.abort_reason
    assert result.net_bb == [0.0, 0.0]
    assert result.winner_seat is None
    assert result.went_to_showdown is False
    # Even interrupted, the deal remains loggable (cards/board/CPN readable).
    assert all(len(cards) == 2 for cards in result.hole_cards)


def test_other_exceptions_are_never_swallowed_as_an_abort():
    with pytest.raises(ValueError):
        play_deal(1, {0: _RaisingAgent(ValueError("wiring bug")), 1: AlwaysFoldAgent()})


# ── (e) CPN validity over a sample of deals ─────────────────────────────────


def test_cpn_views_stay_valid_across_many_deals_and_agent_mixes():
    agent_pairs = [
        lambda: (ScriptedAgent(_passive_policy), ScriptedAgent(_aggressive_policy)),
        lambda: (AlwaysFoldAgent(), RandomLegalAgent(seed=1)),
        lambda: (RandomLegalAgent(seed=7), RandomLegalAgent(seed=8)),
    ]

    checked = 0
    for seed in range(15):
        for make_pair in agent_pairs:
            agent0, agent1 = make_pair()
            result = play_deal(seed, {0: agent0, 1: agent1})
            assert result.status == STATUS_OK
            for line in result.cpn_lines:
                tokens = ["[BOS]"] + line.split(" ")
                verdict = validate_hand(tokens)
                assert verdict.valid, f"seed={seed}: {verdict.category}/{verdict.reason} — {verdict.detail}"
                checked += 1
    assert checked == 15 * len(agent_pairs) * 2
