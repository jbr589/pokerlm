"""The judge of `pokerlm.league.{prompt,agents,match}` — written independently
of the code it judges (principle of the token-maxing experiment: the model
that proposes never writes its own judge). No network: only scripted agents
and a fake LLM client, never a real provider nor a real
checkpoint.

Six families, in order:

  1. end-to-end anonymity — a prompt built for one seat never contains
     the cards of the opposing seat, under any notation;
  2. legality — an illegal token never reaches `engine.apply_action`, an
     off-format response is counted and never applied as is;
  3. duplicate deals — `play_deal`/`play_duplicate` are deterministic by
     seed, and two distinct seeds give distinct cards;
  4. CPN validity — the views produced by the league pass
     `pokerlm.validity.validate_hand` at 100%;
  5. resume — a truncated log is re-read without raising, without replaying or
     skipping any deal already/not yet logged;
  6. log hygiene — never a full prompt nor a key-like value
     in a line of the league's log.

Two failure witnesses prove that the checks really bite (a judge
that has never been seen to bite protects nothing):

  - `test_anonymity_guard_detects_a_fabricated_leaking_prompt` (family 1);
  - `test_cpn_validity_guard_detects_a_deliberately_corrupted_line` (family 4).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import pytest

torch = pytest.importorskip("torch")  # pokerlm.league.agents imports pokerlm.ui.agent (torch)

from pokerlm.league.agents import AlwaysFoldAgent, LLMAgent, RandomLegalAgent
from pokerlm.league.match import (
    ORIENTATION_DIRECT,
    ORIENTATION_MIRROR,
    STATUS_OK,
    play_deal,
    play_duplicate,
)
from pokerlm.league.prompt import SYSTEM_PROMPT
from pokerlm.llm.client import Completion
from pokerlm.llm.runlog import RunLog
from pokerlm.table.engine import Engine
from pokerlm.validity import validate_hand


def _empty_usage() -> dict:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }


class _RecordingClient:
    """Always returns `policy_token` and records every `(system, user)`
    received — no socket ever opened. `LLMAgent` itself absorbs the case where
    `policy_token` is not legal (retry -> fallback), so the deal always ends,
    whatever the actual content of `policy_token`."""

    def __init__(self, policy_token: str = "x"):
        self._policy_token = policy_token
        self.calls: list = []  # [(prompt_system, prompt_user), ...]

    def complete(self, prompt_system, prompt_user, *, max_tokens, stop=None):
        self.calls.append((prompt_system, prompt_user))
        return Completion(
            text=self._policy_token,
            usage=_empty_usage(),
            model="fake-model",
            latency_s=0.0,
            raw_error=None,
        )


class _NonsenseClient:
    """Never returns a legal token, on any street — forces `LLMAgent`
    into its retry -> fallback path on EVERY decision, without ever crashing."""

    def __init__(self):
        self.calls = 0

    def complete(self, prompt_system, prompt_user, *, max_tokens, stop=None):
        self.calls += 1
        return Completion(
            text="I do not know what to answer",
            usage=_empty_usage(),
            model="fake-model",
            latency_s=0.0,
            raw_error=None,
        )


# ── 1. End-to-end anonymity ──────────────────────────────────────────────────


def _card_leak_variants(card: str):
    """All the spellings in which `card` (e.g. `"Ah"`) could
    appear by mistake in a prompt: inverted case, inverted rank/suit
    order, and suit symbol (even though this repository never emits one —
    defence in depth for the day an alternative rendering introduces it)."""
    rank, suit = card[0], card[1]
    suit_symbol = {"h": "♥", "d": "♦", "c": "♣", "s": "♠"}.get(suit.lower())
    suit_forms = {suit.upper(), suit.lower()}
    if suit_symbol:
        suit_forms.add(suit_symbol)
    variants = set()
    for r in {rank.upper(), rank.lower()}:
        for s in suit_forms:
            variants.add(r + s)
            variants.add(s + r)
    return variants


def _assert_prompt_has_no_card_leak(prompt_text: str, forbidden_cards, *, context: str) -> None:
    """Searches for each variant as an isolated TOKEN (bordered by anything other
    than a-z/A-Z, or start/end of string) — a bare substring search
    would trigger a false positive on ordinary words (e.g. `"ad"` of
    `"Ad"` appears in the French word "adverse" of the prompt)."""
    for card in forbidden_cards:
        for variant in _card_leak_variants(card):
            pattern = re.compile(
                rf"(?<![A-Za-z]){re.escape(variant)}(?![A-Za-z])"
            )
            assert not pattern.search(prompt_text), (
                f"{context}: opponent card {card!r} detected in the form {variant!r} "
                f"in the prompt — {prompt_text!r}"
            )


def test_anonymity_guard_detects_a_fabricated_leaking_prompt():
    """Failure witness: a judge that has never been seen to bite protects
    nothing. A fabricated prompt that explicitly mentions the opposing cards
    (under several spellings) MUST make the assertion fail."""
    fabricated = "Table state: your opponent has Ah Td in hand, your turn to play."
    with pytest.raises(AssertionError):
        _assert_prompt_has_no_card_leak(fabricated, ["Ah", "Td"], context="fabricated witness")
    # Other notations that the fabrication above does not cover on its own:
    # inverted order and lower case, checked independently.
    with pytest.raises(AssertionError):
        _assert_prompt_has_no_card_leak("the rival holds hA in its hand", ["Ah"], context="inverted witness")
    with pytest.raises(AssertionError):
        _assert_prompt_has_no_card_leak("opponent cards: ah td", ["Ah", "Td"], context="lowercase witness")


def test_prompts_never_leak_opponent_hole_cards_over_50_deals():
    """For 50 deals played with one `LLMAgent` per seat (fake client that
    records every prompt received): no prompt built for one seat
    contains the cards of the other seat, under any notation."""
    checked_prompts = 0
    for seed in range(50):
        client0, client1 = _RecordingClient(), _RecordingClient()
        agent0 = LLMAgent(client0, "fake-model")
        agent1 = LLMAgent(client1, "fake-model")
        result = play_deal(seed, {0: agent0, 1: agent1})

        assert result.status == STATUS_OK
        hole_seat0, hole_seat1 = result.hole_cards

        for _, prompt_user in client0.calls:
            _assert_prompt_has_no_card_leak(prompt_user, hole_seat1, context=f"seed={seed} seat=0")
            checked_prompts += 1
        for _, prompt_user in client1.calls:
            _assert_prompt_has_no_card_leak(prompt_user, hole_seat0, context=f"seed={seed} seat=1")
            checked_prompts += 1

    # Proof that the test really exercised something (no deal where
    # no prompt was generated, which would make the loop above empty).
    assert checked_prompts > 50


# ── 2. Legality ──────────────────────────────────────────────────────────────


def test_engine_itself_rejects_an_out_of_vocabulary_token():
    """Check of the instrument, before trusting the next test:
    `engine.apply_action` must really raise on an out-of-vocabulary token
    — otherwise an illegal token applied by mistake would go unnoticed."""
    engine = Engine(seed=1)
    engine.start_new_hand()
    with pytest.raises(ValueError):
        engine.apply_action("I do not know what to answer")


def test_off_format_responses_are_counted_and_only_fallback_tokens_are_applied():
    client = _NonsenseClient()
    agent = LLMAgent(client, "fake-model")
    result = play_deal(9001, {0: agent, 1: AlwaysFoldAgent()})

    # Off-format can NEVER abort a deal (contract §): this
    # holds even when ALL the responses of seat 0 are off-format.
    assert result.status == STATUS_OK
    assert result.retry_count > 0
    assert result.fallback_count > 0
    assert result.illegal_response_count >= result.retry_count + result.fallback_count

    # The only vocabulary a fallback can produce is x -> c -> f (never
    # the raw off-format response): had an illegal token reached
    # `engine.apply_action`, the call would have raised `ValueError` anyway
    # (previous test) and this line would never be reached.
    seat0_tokens = {entry.token for entry in result.action_log if entry.seat == 0}
    assert seat0_tokens, "seat 0 must have acted at least once"
    assert seat0_tokens <= {"x", "c", "f"}
    assert "I do not know what to answer" not in seat0_tokens


def test_fallback_count_is_never_zero_when_a_model_answers_gibberish_every_time():
    """Deliberate restatement, on another seed, of an explicit requirement:
    "the fallback counter is non-zero when a model is scripted to
    answer gibberish" — also checked at the start of the hand (preflop, where
    'x' is structurally always illegal)."""
    client = _NonsenseClient()
    agent = LLMAgent(client, "fake-model")
    result = play_deal(4242, {0: agent, 1: AlwaysFoldAgent()})
    assert result.fallback_count > 0


# ── 3. Duplicate deals ───────────────────────────────────────────────────────


@dataclass
class _ScriptedDecision:
    applied: object


class _CheckCallAgent:
    """NEVER folds — checks if possible, otherwise calls. Guarantees a full
    showdown (all 5 board cards revealed) on every HU deal: a
    necessary condition for comparing `.board` between two agents to prove
    something (with `AlwaysFoldAgent`, the board would stay empty on both
    sides — a trivial equality that would prove nothing)."""

    def decide(self, engine, seat):
        legal = engine.legal_actions(seat)
        token = "x" if "x" in legal else "c"
        return _ScriptedDecision(applied=engine.apply_action(token))


class _MaxAggressionAgent:
    """Bets/raises the largest legal amount on every turn (often
    all-in), never folding — produces an action history VERY
    different from `_CheckCallAgent` on the same deal, which makes the
    board comparison meaningful."""

    def decide(self, engine, seat):
        legal = engine.legal_actions(seat)
        aggressive = [t for t in legal if t == "a" or t.startswith("b_") or t.startswith("r_")]
        token = aggressive[-1] if aggressive else ("x" if "x" in legal else "c")
        return _ScriptedDecision(applied=engine.apply_action(token))


def test_play_deal_is_deterministic_by_seed_across_100_seeds_regardless_of_actions():
    """`play_deal(seed, …)` returns the SAME cards (hands AND board) whatever
    the actions played — the deck depends only on the seed (§
    docstring of `pokerlm.league.match`), never on how the hand unfolds."""
    for seed in range(100):
        passive = play_deal(seed, {0: _CheckCallAgent(), 1: _CheckCallAgent()})
        aggressive = play_deal(seed, {0: _MaxAggressionAgent(), 1: _MaxAggressionAgent()})

        assert passive.status == STATUS_OK
        assert aggressive.status == STATUS_OK
        assert passive.hole_cards == aggressive.hole_cards
        assert passive.board == aggressive.board
        assert len(passive.board) == 5  # full showdown on both sides — non-trivial comparison
        # Proof that the test really compares two different games.
        assert passive.action_log != aggressive.action_log


def test_play_duplicate_swaps_seats_but_keeps_the_same_cards_across_100_seeds():
    for seed in range(100):
        agent_a = _CheckCallAgent()
        agent_b = _MaxAggressionAgent()
        first, second = play_duplicate(seed, agent_a, agent_b)

        assert first.status == STATUS_OK
        assert second.status == STATUS_OK
        assert first.orientation == ORIENTATION_DIRECT
        assert second.orientation == ORIENTATION_MIRROR
        assert first.hole_cards == second.hole_cards
        assert first.board == second.board
        assert len(first.board) == 5
        # What really swaps is the agent assigned to each seat:
        # `agent_a` (passive) is in seat 0 in `first`, in seat 1 in
        # `second` — two different action histories for the same
        # agent, the property that cancels the cards' variance within the pair.
        assert first.action_log != second.action_log


def test_distinct_seeds_give_distinct_cards_anti_vacuous_over_100_seeds():
    """Anti-vacuous test: if all the seeds served the same cards, the
    three families above would "pass" without having proved anything."""
    seen = set()
    for seed in range(100):
        result = play_deal(seed, {0: AlwaysFoldAgent(), 1: AlwaysFoldAgent()})
        seen.add(tuple(tuple(cards) for cards in result.hole_cards))
    assert len(seen) == 100  # no collision over 100 distinct seeds


# ── 4. CPN validity ───────────────────────────────────────────────────────────


def test_cpn_validity_guard_detects_a_deliberately_corrupted_line():
    """Failure witness (family 4): before trusting the bulk validation
    below, we prove that a sabotaged CPN line is indeed
    detected as invalid — otherwise the next check could turn "green"
    without ever having verified anything."""
    result = play_deal(55, {0: AlwaysFoldAgent(), 1: AlwaysFoldAgent()})
    assert result.status == STATUS_OK

    line = result.cpn_lines[0]
    tokens = ["[BOS]"] + line.split(" ")
    # Sanity: the real, unsabotaged line is valid.
    assert validate_hand(tokens).valid

    # [BOS] [NLH] [CASH] [200BB] [HU] [HERO] <position> <card_1> <card_2> ...
    #   0     1      2       3     4     5         6         7         8
    hero_card_1_idx, hero_card_2_idx = 7, 8
    sabotaged = list(tokens)
    sabotaged[hero_card_2_idx] = sabotaged[hero_card_1_idx]  # hero card duplicated
    verdict = validate_hand(sabotaged)

    assert not verdict.valid
    assert verdict.category == "card_uniqueness"
    assert verdict.reason == "duplicate_card"


def test_league_cpn_views_are_100_percent_valid_across_varied_agent_mixes():
    def _dumb_llm_agent():
        return LLMAgent(_RecordingClient(policy_token="c"), "fake-model")

    agent_pair_factories = [
        lambda: (AlwaysFoldAgent(), AlwaysFoldAgent()),
        lambda: (RandomLegalAgent(seed=1), RandomLegalAgent(seed=2)),
        lambda: (_dumb_llm_agent(), _dumb_llm_agent()),
    ]

    checked = 0
    for seed in range(30):
        for make_pair in agent_pair_factories:
            agent0, agent1 = make_pair()
            result = play_deal(seed, {0: agent0, 1: agent1})
            assert result.status == STATUS_OK
            for line in result.cpn_lines:
                tokens = ["[BOS]"] + line.split(" ")
                verdict = validate_hand(tokens)
                assert verdict.valid, f"seed={seed}: {verdict.category}/{verdict.reason} — {verdict.detail}"
                checked += 1
    assert checked == 30 * len(agent_pair_factories) * 2


# ── 5. Resume ─────────────────────────────────────────────────────────────────


def test_resume_replays_nothing_logged_and_skips_nothing_pending(tmp_path):
    """Simulates the league's REAL key scheme
    (`f"{model_id}|{seed}|{orientation}"`, see `pokerlm.league.run.run`):
    a mid-run crash must neither replay what is already logged, nor
    skip what is not yet."""
    model_id = "fake-model"
    seeds = list(range(5))
    orientations = (ORIENTATION_DIRECT, ORIENTATION_MIRROR)
    all_keys = [f"{model_id}|{seed}|{orientation}" for seed in seeds for orientation in orientations]

    run_log = RunLog(tmp_path, "run-league-resume")
    done_before_crash = all_keys[: len(all_keys) // 2]
    for key in done_before_crash:
        run_log.record(
            key, model=model_id, prompt=SYSTEM_PROMPT, response_text=STATUS_OK, usage={}, cost_usd=0.0
        )
    run_log.close()  # "crash": nothing after this point was logged

    resumed = RunLog(tmp_path, "run-league-resume")
    done = resumed.already_done()
    remaining = [k for k in all_keys if k not in done]

    assert done == set(done_before_crash)
    assert not (set(remaining) & done)  # no deal already logged is replayed
    assert sorted(set(remaining) | done) == sorted(set(all_keys))  # none is skipped
    assert len(remaining) == len(all_keys) - len(done_before_crash)
    resumed.close()


def test_resume_tolerates_a_line_truncated_mid_write(tmp_path):
    run_log = RunLog(tmp_path, "run-league-truncation")
    key_ok = "fake-model|0|direct"
    run_log.record(
        key_ok, model="fake-model", prompt=SYSTEM_PROMPT, response_text=STATUS_OK, usage={}, cost_usd=0.0
    )
    # Cut in the middle of a `write`, simulated by hand — never via `record()`.
    with open(run_log.paths.jsonl, "a", encoding="utf-8") as fh:
        fh.write('{"idempotency_key": "fake-model|0|mirror", "model": "fake-mo')
    run_log.close()

    reopened = RunLog(tmp_path, "run-league-truncation")
    with pytest.warns(RuntimeWarning):
        done = reopened.already_done()  # does not raise despite the truncated line

    assert done == {key_ok}
    # The truncated deal is not counted as done: it will be replayed, never
    # silently lost.
    assert "fake-model|0|mirror" not in done
    reopened.close()


# ── 6. Log hygiene ────────────────────────────────────────────────────────────


def test_league_journal_line_never_carries_the_full_prompt_or_a_key_like_value(tmp_path):
    run_log = RunLog(tmp_path, "run-league-hygiene")
    seed = 321
    result = play_deal(seed, {0: AlwaysFoldAgent(), 1: AlwaysFoldAgent()})
    key = f"fake-model|{seed}|{ORIENTATION_DIRECT}"

    run_log.record(
        key,
        model="fake-model",
        prompt=SYSTEM_PROMPT,
        response_text=result.status,
        usage={},
        cost_usd=0.0,
        extra={"seed": seed, "status": result.status, "abort_reason": result.abort_reason},
    )
    run_log.close()

    raw = run_log.paths.jsonl.read_text(encoding="utf-8")
    assert SYSTEM_PROMPT not in raw
    assert "Tapis de départ" not in raw  # distinctive fragment of the system prompt in clear text
    assert "sk-" not in raw
    assert "sk-or-" not in raw

    line = json.loads(raw.strip())
    assert "prompt" not in line
    assert len(line["prompt_sha256"]) == 64  # sha256 hex, never the prompt in clear text
    assert line["response_excerpt"] == result.status
