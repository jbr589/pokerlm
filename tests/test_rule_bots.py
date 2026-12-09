"""Judges of the rule-based opponents (`pokerlm.league.rulebots`).

Three seats of the league that play a fixed, public rule set instead of a model:
`tight-passive`, `tight-aggressive` and `maniac`. Everything here is local: no
network, no key, no checkpoint, no PokerLM (the opponent is a free control or
another rule-based seat).

Laws pinned (each test name starts with its judge id):

  J1   legality: 200 deals against `RandomLegalAgent` and 200 against another
       rule-based seat; every requested token is legal, `reason` stays in its
       closed vocabulary, the CPN views pass `validity.validate_hand`.
  J2   determinism: two runs are identical; a pair played alone equals the same
       pair played inside a longer run (no state leaks from a deal to the next);
       `decide` before `reset_for_deal` is a `RuntimeError`; a profile outside
       the closed vocabulary is a `ValueError`, never cast.
  J3   information: the seat reads only what the contract lists, with the
       acting seat as argument, and applies exactly one action per decision
       (spy engine and spy snapshot, private attributes included).
  J4   rules on literal values: pot odds on `choose_action` (pot 10, 5 to call,
       so 1/3: tight-passive folds at 0.37 and calls at 0.39), thresholds of the
       other profiles, value bets, bluffs, sizing, the all-in cap, preflop
       tables; the big blind after a limp never folds.
  J5   the frozen preflop table matches a regeneration of `hand_equities()`
       within 0.015, ranks `AA` first and `32o` last, and is NOT recomputed at
       import time. J5b: the nine preflop cuts, mains / combos / last hand, and
       the law `cumul <= t * 1326 < cumul + combos(next)`.
  J7   the equity of a postflop decision is `equity_vs_board` drawn from the
       same generator (exact equality); the C evaluator gives the very same
       decisions as the numpy one (skipped loudly without `libpokereval.so`).
  J6   profile order on 200 pairs against `RandomLegalAgent`: VPIP and
       aggression frequency maniac > tight-aggressive > tight-passive.
  J11  competence: against `AlwaysFoldAgent` (200 pairs) BB/100 is positive and
       within 8 of `75 * combos(open) / 1326`; against `RandomLegalAgent`
       (400 pairs) BB/100 is positive.
  J12  `PROFILE_PARAMS` equals the table of the plan; `params_sha256()` follows
       its formula; `data/rule-bots/PRE-REGISTERED.md` exists and carries the
       table and the hash.

  J13  the cap of raises: a view whose counter is at `MAX_BOT_RAISES` never raises
       (the next test applies), one below does; the seat's counter grows by one
       after each of its raises, is back to 0 on a new street and on the next
       deal, and a fourth preflop raise is refused.
  J14  a small blind facing a raise does not play the unopened rules.
  J15  the bluff draw is the first value of the second stream spawned from
       `SeedSequence([seed, profile index])`, consumed only when the bluff test
       is reached.
  J16  the size is the legal token closest to the target in absolute BB.

Hand-computed values: BB/100 against an always-folding seat is `75 * f`, `f`
being the share of hands the profile opens (the bot wins 1 BB when it raises and
the other seat folds, loses 0.5 BB when it folds on the small blind, and wins
0.5 BB on the big blind: `1.5 * f` per pair, so `75 * f` per 100 hands).

These judges name the interface of the contract (`PROFILES`, `PROFILE_PARAMS`,
`PREFLOP_EQUITY`, `PREFLOP_RANKING`, `preflop_range`, `RuleBotAgent`,
`RuleBotDecision`, `view_of`, `choose_action`, `params_sha256`, `OPEN_TO_BB`,
`MAX_BOT_RAISES`). They import the module inside the tests, so a missing symbol
turns the judge red one test at a time and leaves the rest of the suite green.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import importlib
import json
import os
import random
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")  # `play_deal` imports `pokerlm.ui.agent` at the first deal

from pokerlm import eval7_c
from pokerlm.equity import canonical_hand_of, canonical_hands, card_index, equity_vs_board, hand_combos, hand_equities
from pokerlm.league.agents import AlwaysFoldAgent, RandomLegalAgent
from pokerlm.league.match import duplicate_pair_net_bb, play_deal, play_duplicate
from pokerlm.table.engine import Engine
from pokerlm.validity import validate_hand

REPO_ROOT = Path(__file__).resolve().parents[1]

PROFILE_NAMES = ("tight-passive", "tight-aggressive", "maniac")
TIGHT_PASSIVE, TIGHT_AGGRESSIVE, MANIAC = PROFILE_NAMES

REASONS = frozenset(
    {
        "preflop-raise", "preflop-call", "preflop-check", "preflop-fold",
        "value-bet", "value-raise", "pot-odds-call", "pot-odds-fold", "bluff", "check",
    }
)

#: The frozen parameters of the plan (the contract's table), never recomputed.
PARAMS_LITERAL = {
    "tight-passive": {
        "open": 0.20, "continue": 0.12, "reraise": 0.03, "sb_raise": 0.03, "value": 0.75, "value_raise": 0.90,
        "call_margin": 0.05, "bluff": 0.00, "bet_pot_fraction": 0.50, "raise_multiple": 2.5, "mc_samples": 1000,
    },
    "tight-aggressive": {
        "open": 0.30, "continue": 0.15, "reraise": 0.08, "sb_raise": 0.30, "value": 0.62, "value_raise": 0.62,
        "call_margin": 0.00, "bluff": 0.10, "bet_pot_fraction": 0.66, "raise_multiple": 3.0, "mc_samples": 1000,
    },
    "maniac": {
        "open": 0.85, "continue": 0.60, "reraise": 0.35, "sb_raise": 0.85, "value": 0.50, "value_raise": 0.50,
        "call_margin": -0.10, "bluff": 0.35, "bet_pot_fraction": 1.00, "raise_multiple": 3.5, "mc_samples": 1000,
    },
}

#: The table as printed in the contract (and so in the pre-registration), column order of `PARAM_COLUMNS`.
PARAM_COLUMNS = (
    "open", "continue", "reraise", "sb_raise", "value", "value_raise",
    "call_margin", "bluff", "bet_pot_fraction", "raise_multiple", "mc_samples",
)
PARAM_TEXT = {
    "tight-passive": ("0.20", "0.12", "0.03", "0.03", "0.75", "0.90", "0.05", "0.00", "0.50", "2.5", "1000"),
    "tight-aggressive": ("0.30", "0.15", "0.08", "0.30", "0.62", "0.62", "0.00", "0.10", "0.66", "3.0", "1000"),
    "maniac": ("0.85", "0.60", "0.35", "0.85", "0.50", "0.50", "-0.10", "0.35", "1.00", "3.5", "1000"),
}

#: (t, number of hands, number of combos, last hand) — measured on the frozen table.
PREFLOP_CUTS = (
    (0.03, 6, 36, "99"),
    (0.08, 16, 104, "KQs"),
    (0.12, 24, 154, "A7s"),
    (0.15, 28, 196, "A8o"),
    (0.20, 39, 264, "QJo"),
    (0.30, 55, 394, "Q9o"),
    (0.35, 64, 462, "T9s"),
    (0.60, 106, 786, "J5o"),
    (0.85, 148, 1122, "84o"),
)

#: BB/100 expected against an always-folding seat: 75 * combos(open) / 1326.
VS_FOLD_EXPECTED = {TIGHT_PASSIVE: 14.93, TIGHT_AGGRESSIVE: 22.29, MANIAC: 63.46}


def _rb():
    """The module under test, imported lazily: a missing module is one red judge, not a broken collection."""
    return importlib.import_module("pokerlm.league.rulebots")


def _python(script: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-c", script], cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=180
    )


# ── Engine helpers ────────────────────────────────────────────────────────────


def _engine(seed: int, *tokens: str) -> Engine:
    """A fresh hand at `seed`, advanced by `tokens` (each applied by the seat whose turn it is)."""
    engine = Engine(seed=seed)
    engine.start_new_hand()
    for token in tokens:
        engine.apply_action(token)
    return engine


def _hand_of(engine: Engine, seat: int) -> str:
    return canonical_hand_of(*engine.cpn_view(seat)[6:8])


@functools.lru_cache(maxsize=None)
def _seed_with_hand(hand: str, role: str) -> int:
    """Smallest seed whose small blind (`role="sb"`, the seat that acts first) or big blind (`role="bb"`) holds `hand`."""
    for seed in range(40_000):
        engine = Engine(seed=seed)
        engine.start_new_hand()
        seat = engine.to_act if role == "sb" else 1 - engine.to_act
        if _hand_of(engine, seat) == hand:
            return seed
    raise AssertionError(f"no seed found with {hand} on the {role}")


def _view(engine: Engine):
    seat = engine.to_act
    assert seat is not None
    return _rb().view_of(engine, seat)


def _flop_facing_bet():
    """Small blind raised to 2.5, big blind called, big blind bets 5 on the flop:
    the small blind faces pot 10 with 5 to call (pot odds 5 / 15 = 1/3)."""
    engine = _engine(7, "r_2.5x", "c", "b_5x")
    assert engine.street == "FLOP" and engine.to_act == 0
    snapshot = engine.snapshot(0)
    assert (snapshot.pot_bb, snapshot.to_call_bb, snapshot.call_target_bb) == (10.0, 5.0, 5.0)
    return engine


def _flop_no_bet():
    """Small blind raised to 2.5, big blind called: the big blind acts first on the flop with pot 5 and nothing to call."""
    engine = _engine(7, "r_2.5x", "c")
    assert engine.street == "FLOP" and engine.to_act == 1
    assert engine.snapshot(1).to_call_bb == 0.0
    return engine


# ── J1 legality ───────────────────────────────────────────────────────────────


class _LegalityChecked:
    """Wraps a rule-based seat: the requested token is legal at decision time and the decision is well formed."""

    def __init__(self, agent):
        self._agent = agent
        self.decisions = 0

    def reset_for_deal(self, seed):
        self._agent.reset_for_deal(seed)

    def decide(self, engine, seat):
        legal = engine.legal_actions(seat)
        decision = self._agent.decide(engine, seat)
        assert decision.applied.requested_token in legal, (decision.applied.requested_token, legal)
        assert decision.acting_seat == seat
        assert decision.reason in REASONS, decision.reason
        self.decisions += 1
        return decision


def _assert_valid_views(result):
    assert result.status == "ok"
    for line in result.cpn_lines:
        verdict = validate_hand(["[BOS]"] + line.split(" "))
        assert verdict.valid, f"seed={result.seed}: {verdict.category}/{verdict.reason} — {verdict.detail}"


def test_j1_legal_tokens_against_random_legal_agent():
    rb = _rb()
    decisions = 0
    for i in range(200):
        bot = _LegalityChecked(rb.RuleBotAgent(PROFILE_NAMES[i % 3]))
        bot_seat = i % 2
        result = play_deal(i, {bot_seat: bot, 1 - bot_seat: RandomLegalAgent(i)})
        _assert_valid_views(result)
        decisions += bot.decisions
    assert decisions >= 200


def test_j1_legal_tokens_against_another_rule_based_seat():
    rb = _rb()
    decisions = 0
    for i in range(200):
        seat_zero = _LegalityChecked(rb.RuleBotAgent(PROFILE_NAMES[i % 3]))
        seat_one = _LegalityChecked(rb.RuleBotAgent(PROFILE_NAMES[(i // 3) % 3]))
        result = play_deal(i, {0: seat_zero, 1: seat_one})
        _assert_valid_views(result)
        decisions += seat_zero.decisions + seat_one.decisions
    assert decisions >= 400


# ── J2 determinism and closed vocabulary ──────────────────────────────────────


def _action_logs(results):
    return [[(e.seat, e.token, e.street, e.pot_bb) for e in r.action_log] for pair in results for r in pair]


def test_j2_two_runs_are_identical_without_pokerlm():
    rb = _rb()
    for profile in PROFILE_NAMES:
        runs = []
        for _ in range(2):
            bot = rb.RuleBotAgent(profile)
            runs.append([play_duplicate(seed, bot, RandomLegalAgent(seed)) for seed in range(10)])
        assert _action_logs(runs[0]) == _action_logs(runs[1])
        assert [(r.net_bb, r.hole_cards, r.board) for pair in runs[0] for r in pair] == [
            (r.net_bb, r.hole_cards, r.board) for pair in runs[1] for r in pair
        ]


def test_j2_pair_five_alone_equals_pair_five_inside_zero_to_nine():
    rb = _rb()
    postflop = False
    for profile in PROFILE_NAMES:
        long_bot = rb.RuleBotAgent(profile)
        inside = {seed: play_duplicate(seed, long_bot, RandomLegalAgent(seed)) for seed in range(10)}
        alone = play_duplicate(5, rb.RuleBotAgent(profile), RandomLegalAgent(5))
        assert _action_logs([alone]) == _action_logs([inside[5]])
        assert [r.net_bb for r in alone] == [r.net_bb for r in inside[5]]
        postflop |= any(e.street != "PREFLOP" for pair in inside.values() for r in pair for e in r.action_log)
    assert postflop, "the seeds 0-9 reach the flop: the Monte Carlo stream is exercised"


def test_j2_decide_before_reset_for_deal_is_a_runtime_error():
    rb = _rb()
    engine = _engine(1)
    with pytest.raises(RuntimeError):
        rb.RuleBotAgent(MANIAC).decide(engine, engine.to_act)


def test_j2_a_profile_outside_the_closed_vocabulary_is_a_value_error():
    rb = _rb()
    assert tuple(rb.PROFILES) == PROFILE_NAMES
    for bad in ("loose", "Maniac", "", "tight_passive"):
        with pytest.raises(ValueError):
            rb.RuleBotAgent(bad)
    view = _view(_flop_facing_bet())
    with pytest.raises(ValueError):
        rb.choose_action(view, "loose", 0.5, 0.5)


# ── J3 information ────────────────────────────────────────────────────────────

_ENGINE_READS = frozenset({"cpn_view", "board", "street", "legal_actions", "snapshot", "apply_action"})
_SNAPSHOT_READS = frozenset({"pot_bb", "to_call_bb", "call_target_bb", "street_cap_bb"})


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


class _SpySnapshot:
    def __init__(self, snapshot, log):
        object.__setattr__(self, "_spy_snapshot", snapshot)
        object.__setattr__(self, "_spy_log", log)

    def __getattribute__(self, name):
        if name in ("_spy_snapshot", "_spy_log"):
            return object.__getattribute__(self, name)
        if not _is_dunder(name):
            object.__getattribute__(self, "_spy_log").append(("snapshot-field", name, None))
        return getattr(object.__getattribute__(self, "_spy_snapshot"), name)


class _SpyEngine:
    """Logs every attribute read on the engine (private ones included, dunder machinery aside)."""

    def __init__(self, engine, log):
        object.__setattr__(self, "_spy_engine", engine)
        object.__setattr__(self, "_spy_log", log)

    def __getattribute__(self, name):
        if name in ("_spy_engine", "_spy_log"):
            return object.__getattribute__(self, name)
        engine, log = object.__getattribute__(self, "_spy_engine"), object.__getattribute__(self, "_spy_log")
        value = getattr(engine, name)
        if _is_dunder(name):
            return value
        log.append(("engine-read", name, None))
        if not callable(value):
            return value

        def call(*args, **kwargs):
            log.append(("engine-call", name, (args, kwargs)))
            result = value(*args, **kwargs)
            return _SpySnapshot(result, log) if name == "snapshot" else result

        return call


def test_j3_the_seat_reads_only_its_own_public_information():
    rb = _rb()
    reads, fields, decisions = set(), set(), 0
    for seed in range(90):
        bots = {0: rb.RuleBotAgent(PROFILE_NAMES[seed % 3]), 1: rb.RuleBotAgent(PROFILE_NAMES[(seed + 1) % 3])}
        engine = Engine(seed=seed)
        engine.start_new_hand()
        for seat in bots:
            bots[seat].reset_for_deal(seed)
        while engine.to_act is not None:
            seat = engine.to_act
            log: list = []
            decision = bots[seat].decide(_SpyEngine(engine, log), seat)
            assert decision.acting_seat == seat
            decisions += 1
            names = {name for kind, name, _ in log if kind == "engine-read"}
            assert names <= _ENGINE_READS, f"unexpected engine reads: {sorted(names - _ENGINE_READS)}"
            reads |= names
            for kind, name, payload in log:
                if kind == "engine-call" and name in ("cpn_view", "legal_actions", "snapshot"):
                    args, kwargs = payload
                    assert args == (seat,) and not kwargs, f"{name} called with {payload}, acting seat is {seat}"
                if kind == "snapshot-field":
                    fields.add(name)
            applied = [payload for kind, name, payload in log if kind == "engine-call" and name == "apply_action"]
            assert len(applied) == 1, f"{len(applied)} apply_action calls in one decision"
    assert decisions >= 100
    assert {"cpn_view", "legal_actions", "snapshot", "apply_action"} <= reads
    assert fields <= _SNAPSHOT_READS, f"unexpected snapshot fields: {sorted(fields - _SNAPSHOT_READS)}"
    assert not {"street_bets_bb", "stacks_bb"} & fields


# ── J4 rules on literal values ────────────────────────────────────────────────


def test_j4_pot_odds_tight_passive_pot_10_to_call_5():
    rb = _rb()
    view = _view(_flop_facing_bet())
    # po = 5 / (10 + 5) = 1/3; tight-passive asks for po + 0.05 = 0.3833...
    assert rb.choose_action(view, TIGHT_PASSIVE, 0.37, 0.5) == ("f", "pot-odds-fold")
    assert rb.choose_action(view, TIGHT_PASSIVE, 0.38, 0.5) == ("f", "pot-odds-fold")
    assert rb.choose_action(view, TIGHT_PASSIVE, 0.385, 0.5) == ("c", "pot-odds-call")
    assert rb.choose_action(view, TIGHT_PASSIVE, 0.39, 0.5) == ("c", "pot-odds-call")


def test_j4_pot_odds_thresholds_of_the_other_profiles():
    rb = _rb()
    view = _view(_flop_facing_bet())
    # tight-aggressive: margin 0 -> threshold 1/3; the bluff draw (u = 0.5 > 0.10) does not fire.
    assert rb.choose_action(view, TIGHT_AGGRESSIVE, 0.33, 0.5) == ("f", "pot-odds-fold")
    assert rb.choose_action(view, TIGHT_AGGRESSIVE, 0.34, 0.5) == ("c", "pot-odds-call")
    # Equity exactly equal to the pot odds (margin 0): the rule is `>=`, so it calls.
    assert rb.choose_action(view, TIGHT_AGGRESSIVE, 5.0 / (10.0 + 5.0), 0.5) == ("c", "pot-odds-call")
    # maniac: margin -0.10 -> threshold 0.2333...; u = 0.99 > 0.35, no bluff.
    assert rb.choose_action(view, MANIAC, 0.23, 0.99) == ("f", "pot-odds-fold")
    assert rb.choose_action(view, MANIAC, 0.24, 0.99) == ("c", "pot-odds-call")


def test_j4_value_raise_and_bluff_facing_a_bet():
    rb = _rb()
    view = _view(_flop_facing_bet())
    # tight-aggressive: value_raise 0.62, target 3.0 x call_target 5 = 15 -> r_15x exactly.
    assert rb.choose_action(view, TIGHT_AGGRESSIVE, 0.70, 0.5) == ("r_15x", "value-raise")
    assert rb.choose_action(view, TIGHT_AGGRESSIVE, 0.62, 0.5) == ("r_15x", "value-raise")
    # Below value_raise, above the pot odds: a call, whatever the bluff draw.
    assert rb.choose_action(view, TIGHT_AGGRESSIVE, 0.50, 0.05) == ("c", "pot-odds-call")
    # Under the pot odds: the bluff draw decides between a raise and a fold.
    assert rb.choose_action(view, TIGHT_AGGRESSIVE, 0.10, 0.05) == ("r_15x", "bluff")
    assert rb.choose_action(view, TIGHT_AGGRESSIVE, 0.10, 0.15) == ("f", "pot-odds-fold")
    # tight-passive never bluffs (bluff = 0) and raises only from 0.90.
    assert rb.choose_action(view, TIGHT_PASSIVE, 0.10, 0.0) == ("f", "pot-odds-fold")
    token, reason = rb.choose_action(view, TIGHT_PASSIVE, 0.95, 0.5)
    assert reason == "value-raise" and token.startswith("r_")
    assert rb.choose_action(view, TIGHT_PASSIVE, 0.80, 0.5) == ("c", "pot-odds-call")


def test_j4_no_bet_value_bet_bluff_and_check_never_fold():
    rb = _rb()
    view = _view(_flop_no_bet())  # pot 5, nothing to call
    # tight-passive: value 0.75, bet 0.5 x pot = 2.5 -> b_2.5x.
    assert rb.choose_action(view, TIGHT_PASSIVE, 0.75, 0.5) == ("b_2.5x", "value-bet")
    assert rb.choose_action(view, TIGHT_PASSIVE, 0.74, 0.0) == ("x", "check")
    # tight-aggressive: 0.66 x 5 = 3.3 -> b_3.5x; bluff 0.10.
    assert rb.choose_action(view, TIGHT_AGGRESSIVE, 0.62, 0.5) == ("b_3.5x", "value-bet")
    assert rb.choose_action(view, TIGHT_AGGRESSIVE, 0.40, 0.05) == ("b_3.5x", "bluff")
    assert rb.choose_action(view, TIGHT_AGGRESSIVE, 0.40, 0.50) == ("x", "check")
    # maniac: value 0.50, bet 1.0 x pot = 5 -> b_5x.
    assert rb.choose_action(view, MANIAC, 0.50, 0.99) == ("b_5x", "value-bet")
    assert rb.choose_action(view, MANIAC, 0.49, 0.99) == ("x", "check")
    # Whatever the draws, nothing to call means never a fold.
    for profile in PROFILE_NAMES:
        for equity in (0.0, 0.3, 0.9):
            for u in (0.0, 0.5, 0.999):
                token, reason = rb.choose_action(view, profile, equity, u)
                assert token != "f" and reason in REASONS


def test_j4_a_target_beyond_the_street_cap_is_an_all_in():
    rb = _rb()
    engine = _engine(7, "r_80x", "c")  # pot 160, the big blind has 120 left on the street
    assert engine.to_act == 1 and engine.snapshot(1).street_cap_bb == 120.0
    view = _view(engine)
    # maniac: 1.0 x 160 = 160 >= 120 -> all-in.
    assert rb.choose_action(view, MANIAC, 0.9, 0.5) == ("a", "value-bet")


def test_j4_sizing_tie_goes_to_the_smaller_amount():
    rb = _rb()
    seed = _seed_with_hand("AA", "bb")
    view = _view(_engine(seed, "r_2.5x"))
    # tight-passive: 2.5 x call_target 2.5 = 6.25, equidistant from 5 and 7.5: the smaller amount.
    assert rb.choose_action(view, TIGHT_PASSIVE, 0.5, 0.5) == ("r_5x", "preflop-raise")


def test_j4_preflop_small_blind_unopened_rules():
    rb = _rb()
    cases = (
        (TIGHT_PASSIVE, "AA", ("r_2.5x", "preflop-raise")),
        (TIGHT_PASSIVE, "QJo", ("c", "preflop-call")),
        (TIGHT_PASSIVE, "32o", ("f", "preflop-fold")),
        (TIGHT_AGGRESSIVE, "Q9o", ("r_2.5x", "preflop-raise")),
        (TIGHT_AGGRESSIVE, "32o", ("f", "preflop-fold")),
        (MANIAC, "84o", ("r_2.5x", "preflop-raise")),
        (MANIAC, "32o", ("f", "preflop-fold")),
    )
    for profile, hand, expected in cases:
        engine = _engine(_seed_with_hand(hand, "sb"))
        assert _hand_of(engine, engine.to_act) == hand
        assert rb.choose_action(_view(engine), profile, 0.5, 0.5) == expected, (profile, hand)


def test_j4_preflop_big_blind_facing_a_raise():
    rb = _rb()
    cases = (
        (TIGHT_AGGRESSIVE, "AA", ("r_7.5x", "preflop-raise")),  # 3.0 x 2.5
        (TIGHT_AGGRESSIVE, "KQs", ("r_7.5x", "preflop-raise")),  # last hand of the 0.08 cut
        (TIGHT_AGGRESSIVE, "A8o", ("c", "preflop-call")),  # last hand of the 0.15 cut, outside 0.08
        (TIGHT_AGGRESSIVE, "32o", ("f", "preflop-fold")),
        (TIGHT_PASSIVE, "AA", None),  # raise, sizing checked by the tie judge
        (TIGHT_PASSIVE, "A8o", ("f", "preflop-fold")),  # outside the 0.12 continue cut (last: A7s)
        (MANIAC, "J5o", ("c", "preflop-call")),  # last hand of the 0.60 cut, outside 0.35
        (MANIAC, "32o", ("f", "preflop-fold")),
    )
    for profile, hand, expected in cases:
        view = _view(_engine(_seed_with_hand(hand, "bb"), "r_2.5x"))
        got = rb.choose_action(view, profile, 0.5, 0.5)
        if expected is None:
            assert got[1] == "preflop-raise" and got[0].startswith("r_"), (profile, hand, got)
        else:
            assert got == expected, (profile, hand, got)
    # maniac reraises 0.35 of the hands (last: T9s).
    token, reason = rb.choose_action(_view(_engine(_seed_with_hand("T9s", "bb"), "r_2.5x")), MANIAC, 0.5, 0.5)
    assert reason == "preflop-raise" and token.startswith("r_")


def test_j4_big_blind_after_a_limp_never_folds():
    rb = _rb()
    # AA raises target raise_multiple x call_target (1 BB): r_2.5x, r_3x, r_3.5x.
    for profile, raise_token in ((TIGHT_PASSIVE, "r_2.5x"), (TIGHT_AGGRESSIVE, "r_3x"), (MANIAC, "r_3.5x")):
        engine = _engine(_seed_with_hand("AA", "bb"), "c")
        assert engine.snapshot(engine.to_act).to_call_bb == 0.0
        view = _view(engine)
        assert rb.choose_action(view, profile, 0.5, 0.5) == (raise_token, "preflop-raise")
        trash = _view(_engine(_seed_with_hand("32o", "bb"), "c"))
        assert rb.choose_action(trash, profile, 0.5, 0.5) == ("c", "preflop-check")
    # Law over 150 deals and the three profiles: no fold, only a check or a raise.
    for seed in range(150):
        for profile in PROFILE_NAMES:
            token, reason = rb.choose_action(_view(_engine(seed, "c")), profile, 0.5, 0.5)
            assert token != "f" and reason in ("preflop-check", "preflop-raise"), (seed, profile, token, reason)


def test_j4_facing_an_all_in_the_raise_is_impossible_so_the_next_test_applies():
    rb = _rb()
    engine = _engine(_seed_with_hand("AA", "bb"), "a")
    assert engine.legal_actions(engine.to_act) == ["f", "c"], "an all-in leaves no raise"
    view = _view(engine)
    for profile in PROFILE_NAMES:
        assert rb.choose_action(view, profile, 0.5, 0.5) == ("c", "preflop-call"), profile


def test_j4_the_constants_of_the_contract():
    rb = _rb()
    assert rb.OPEN_TO_BB == 2.5
    assert rb.MAX_BOT_RAISES == 3


# ── J5 preflop table ──────────────────────────────────────────────────────────


def test_j5_table_matches_a_regeneration_and_ranks_aa_first_32o_last():
    rb = _rb()
    regenerated = hand_equities()
    assert set(rb.PREFLOP_EQUITY) == set(canonical_hands()) == set(regenerated)
    worst = max(abs(rb.PREFLOP_EQUITY[hand] - regenerated[hand]) for hand in regenerated)
    assert worst <= 0.015, f"largest gap {worst}"
    assert all(isinstance(v, float) for v in rb.PREFLOP_EQUITY.values())
    canonical = canonical_hands()
    expected_ranking = sorted(canonical, key=lambda hand: (-rb.PREFLOP_EQUITY[hand], canonical.index(hand)))
    assert list(rb.PREFLOP_RANKING) == expected_ranking
    assert rb.PREFLOP_RANKING[0] == "AA"
    assert rb.PREFLOP_RANKING[-1] == "32o"


def test_j5_table_is_frozen_not_recomputed_at_import():
    script = (
        "import pokerlm.equity as e\n"
        "def boom(*a, **k):\n"
        "    raise AssertionError('the preflop table is recomputed at import')\n"
        "e.hand_equities = boom\n"
        "e.equity_vs_random = boom\n"
        "import pokerlm.league.rulebots as rb\n"
        "assert len(rb.PREFLOP_EQUITY) == 169\n"
        "print('frozen-ok')\n"
    )
    done = _python(script)
    assert done.returncode == 0 and "frozen-ok" in done.stdout, done.stderr[-2000:]


def _combos(hand: str) -> int:
    return len(hand_combos(hand))


def test_j5b_the_nine_preflop_cuts():
    rb = _rb()
    for t, n_hands, n_combos, last in PREFLOP_CUTS:
        cut = list(rb.preflop_range(t))
        assert len(cut) == n_hands, (t, len(cut))
        assert sum(_combos(h) for h in cut) == n_combos, t
        assert cut[-1] == last, t
        assert cut == list(rb.PREFLOP_RANKING[:n_hands]), "a cut is a prefix of the ranking"


def test_j5b_cut_law_cumul_le_t_1326_lt_cumul_plus_next():
    rb = _rb()
    ranking = list(rb.PREFLOP_RANKING)
    checked = 0
    for t in [c[0] for c in PREFLOP_CUTS] + [0.01, 0.05, 0.1, 0.25, 0.4, 0.5, 0.7, 0.95]:
        cut = list(rb.preflop_range(t))
        cumul = sum(_combos(h) for h in cut)
        assert cumul <= t * 1326, (t, cumul)
        if len(cut) < len(ranking):
            assert t * 1326 < cumul + _combos(ranking[len(cut)]), (t, cumul)
        checked += 1
    assert checked == 17
    assert len(list(rb.preflop_range(1.0))) == 169
    assert list(rb.preflop_range(0.0)) == []


# ── J6 / J11 shared samples ───────────────────────────────────────────────────


@functools.lru_cache(maxsize=None)
def _pairs(profile: str, opponent: str, n_pairs: int):
    """`n_pairs` duplicate pairs of `profile` (agent_a) against a control; seeds 0..n_pairs-1."""
    rb = _rb()
    bot = rb.RuleBotAgent(profile)
    pairs = []
    for seed in range(n_pairs):
        other = AlwaysFoldAgent() if opponent == "always-fold" else RandomLegalAgent(seed)
        pairs.append(play_duplicate(seed, bot, other))
    return pairs


def _bb_per_100(pairs) -> float:
    return 100.0 * sum(duplicate_pair_net_bb(first, second) for first, second in pairs) / (2 * len(pairs))


def _is_aggressive(token: str) -> bool:
    return token == "a" or token.startswith(("b_", "r_"))


def _bot_entries(pairs):
    """Every logged action of the profile (seat 0 of the direct deal, seat 1 of the mirror one)."""
    for first, second in pairs:
        for entry in first.action_log:
            if entry.seat == 0:
                yield entry
        for entry in second.action_log:
            if entry.seat == 1:
                yield entry


def _vpip(pairs) -> float:
    """Share of small-blind hands (direct deals) where the first decision is not a fold."""
    firsts = [next(e for e in first.action_log if e.seat == 0) for first, _ in pairs]
    return sum(e.token != "f" for e in firsts) / len(firsts)


def _aggression(pairs) -> float:
    entries = [e for e in _bot_entries(pairs) if e.token != "f"]
    return sum(_is_aggressive(e.token) for e in entries) / len(entries)


def test_j6_profiles_are_ordered_on_vpip_and_aggression():
    vpip = {p: _vpip(_pairs(p, "random-legal", 400)[:200]) for p in PROFILE_NAMES}
    aggression = {p: _aggression(_pairs(p, "random-legal", 400)[:200]) for p in PROFILE_NAMES}
    assert vpip[MANIAC] > vpip[TIGHT_AGGRESSIVE] > vpip[TIGHT_PASSIVE], vpip
    assert aggression[MANIAC] > aggression[TIGHT_AGGRESSIVE] > aggression[TIGHT_PASSIVE], aggression


# ── J7 evaluators ─────────────────────────────────────────────────────────────


class _Recorder:
    """Records the state before each decision of the wrapped seat."""

    def __init__(self, agent, log):
        self._agent = agent
        self._log = log

    def reset_for_deal(self, seed):
        self._agent.reset_for_deal(seed)

    def decide(self, engine, seat):
        self._log.append((engine.street, list(engine.cpn_view(seat)[6:8]), list(engine.board)))
        return self._agent.decide(engine, seat)


def _play_recorded(rb, profile, seeds, *, numpy_only: bool = False):
    """Plays `profile` (seat 0) against `RandomLegalAgent` on `seeds`.

    Returns `[(seed, states, equities)]` — the state before each decision and the `equity`
    handed to `choose_action` — and the action logs. `numpy_only` hides the C evaluator."""
    per_deal, logs = [], []
    with pytest.MonkeyPatch.context() as patch:
        equities: list = []
        real = rb.choose_action

        def spy(*args, **kwargs):
            equities.append(kwargs["equity"] if "equity" in kwargs else args[2])
            return real(*args, **kwargs)

        patch.setattr(rb, "choose_action", spy)
        if numpy_only:
            patch.setattr(eval7_c, "is_available", lambda: False)
        for seed in seeds:
            before = len(equities)
            states: list = []
            result = play_deal(seed, {0: _Recorder(rb.RuleBotAgent(profile), states), 1: RandomLegalAgent(seed)})
            assert len(equities) - before == len(states), "one choose_action call per decision"
            per_deal.append((seed, states, equities[before:]))
            logs.append([(e.seat, e.token) for e in result.action_log])
    return per_deal, logs


def test_j7_numpy_path_draws_exactly_like_equity_vs_board():
    rb = _rb()
    spots = 0
    for profile in PROFILE_NAMES:
        per_deal, _ = _play_recorded(rb, profile, range(200), numpy_only=True)
        samples = rb.PROFILE_PARAMS[profile]["mc_samples"]
        for seed, states, equities in per_deal:
            seed_np, _ = np.random.SeedSequence([seed, PROFILE_NAMES.index(profile)]).spawn(2)
            rng = np.random.default_rng(seed_np)
            for (street, hole, board), equity in zip(states, equities):
                if street == "PREFLOP":
                    continue
                expected = equity_vs_board(
                    tuple(card_index(c) for c in hole), [card_index(c) for c in board], samples, rng
                )
                assert equity == expected, (profile, seed, street, equity, expected)
                spots += 1
    assert spots >= 200


@pytest.mark.skipif(
    not eval7_c.is_available(),
    reason=(
        f"{eval7_c.library_path()} missing — run `make -C eval libpokereval.so` "
        "(or point POKER_EVAL_DIR at a directory that contains it) to compare the C and numpy paths."
    ),
)
def test_j7_c_path_gives_the_same_decisions_as_the_numpy_path():
    rb = _rb()
    spots = 0
    for profile in PROFILE_NAMES:
        numpy_deals, numpy_logs = _play_recorded(rb, profile, range(200), numpy_only=True)
        c_deals, c_logs = _play_recorded(rb, profile, range(200))
        assert [eq for _, _, eq in c_deals] == [eq for _, _, eq in numpy_deals]
        assert c_logs == numpy_logs
        spots += sum(1 for _, states, _ in c_deals for street, _, _ in states if street != "PREFLOP")
    assert spots >= 200


# ── J11 competence ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_j11_profile_beats_an_always_folding_seat_by_its_opening_range(profile):
    value = _bb_per_100(_pairs(profile, "always-fold", 200))
    assert value > 0
    assert abs(value - VS_FOLD_EXPECTED[profile]) <= 8.0, value


@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_j11_profile_beats_a_random_legal_seat(profile):
    assert _bb_per_100(_pairs(profile, "random-legal", 400)) > 0


# ── J12 frozen parameters and pre-registration ────────────────────────────────


def test_j12_profile_params_equal_the_table_of_the_plan():
    rb = _rb()
    assert {p: dict(v) for p, v in rb.PROFILE_PARAMS.items()} == PARAMS_LITERAL
    assert set(PARAM_COLUMNS) == set(PARAMS_LITERAL[TIGHT_PASSIVE])
    assert rb.PROFILE_PARAMS[TIGHT_PASSIVE]["mc_samples"] == 1000


def test_j12_params_sha256_follows_its_formula():
    rb = _rb()
    payload = json.dumps(
        {
            "params": rb.PROFILE_PARAMS,
            "preflop_equity": rb.PREFLOP_EQUITY,
            "open_to_bb": 2.5,
            "max_bot_raises": 3,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    assert rb.params_sha256() == hashlib.sha256(payload.encode("utf-8")).hexdigest()


@pytest.mark.skipif(
    not (REPO_ROOT / "data" / "rule-bots").is_dir(),
    reason="data/rule-bots is not in the source distribution (a clone always has it)",
)
def test_j12_pre_registration_exists_with_the_table_and_the_hash():
    path = REPO_ROOT / "data" / "rule-bots" / "PRE-REGISTERED.md"
    assert path.is_file(), f"{path} is written by the implementation phase"
    text = path.read_text(encoding="utf-8")
    rb = _rb()
    assert rb.params_sha256() in text
    lines = text.splitlines()
    for profile in PROFILE_NAMES:
        row = next((line for line in lines if profile in line and line.count("|") >= 11), None)
        assert row is not None, f"no table row for {profile}"
        position = row.index(profile) + len(profile)
        for value in PARAM_TEXT[profile]:
            found = row.find(value, position)
            assert found >= 0, f"{profile}: value {value} missing or out of column order in {row!r}"
            position = found + len(value)


# ── Purity ────────────────────────────────────────────────────────────────────


def test_rulebots_module_is_pure_no_torch_no_network():
    script = (
        "import sys\n"
        "import pokerlm.league.rulebots as rb\n"
        "from pokerlm.table.engine import Engine\n"
        "engine = Engine(seed=3); engine.start_new_hand()\n"
        "bot = rb.RuleBotAgent('maniac'); bot.reset_for_deal(3)\n"
        "bot.decide(engine, engine.to_act)\n"
        "banned = [m for m in ('torch', 'anthropic', 'httpx', 'requests', 'urllib3') if m in sys.modules]\n"
        "assert not banned, banned\n"
        "print('pure-ok')\n"
    )
    done = _python(script)
    assert done.returncode == 0 and "pure-ok" in done.stdout, done.stderr[-2000:]


# ── J13 raise cap and counter ─────────────────────────────────────────────────


def _with_raises(view, count: int):
    return dataclasses.replace(view, bot_raises=count)


def test_j13_a_view_with_the_counter_at_the_cap_never_raises_and_the_next_test_applies():
    rb = _rb()
    assert rb.MAX_BOT_RAISES == 3
    # Facing a bet (flop, pot 10, 5 to call): value raise, then bluff raise, both stop at the cap.
    facing = _view(_flop_facing_bet())
    assert rb.choose_action(_with_raises(facing, 2), TIGHT_AGGRESSIVE, 0.70, 0.5) == ("r_15x", "value-raise")
    assert rb.choose_action(_with_raises(facing, 3), TIGHT_AGGRESSIVE, 0.70, 0.5) == ("c", "pot-odds-call")
    assert rb.choose_action(_with_raises(facing, 2), TIGHT_AGGRESSIVE, 0.10, 0.05) == ("r_15x", "bluff")
    assert rb.choose_action(_with_raises(facing, 3), TIGHT_AGGRESSIVE, 0.10, 0.05) == ("f", "pot-odds-fold")
    # Nothing to call: the value bet and the bluff bet become a check.
    open_view = _view(_flop_no_bet())
    assert rb.choose_action(_with_raises(open_view, 2), TIGHT_AGGRESSIVE, 0.70, 0.5) == ("b_3.5x", "value-bet")
    assert rb.choose_action(_with_raises(open_view, 3), TIGHT_AGGRESSIVE, 0.70, 0.5) == ("x", "check")
    assert rb.choose_action(_with_raises(open_view, 3), TIGHT_AGGRESSIVE, 0.20, 0.05) == ("x", "check")
    # Preflop: `AA` facing a raise re-raises below the cap and only calls at the cap.
    preflop = _view(_engine(_seed_with_hand("AA", "bb"), "r_2.5x"))
    assert rb.choose_action(_with_raises(preflop, 2), TIGHT_AGGRESSIVE, 0.5, 0.5) == ("r_7.5x", "preflop-raise")
    assert rb.choose_action(_with_raises(preflop, 3), TIGHT_AGGRESSIVE, 0.5, 0.5) == ("c", "preflop-call")
    # A target beyond the street cap is an all-in below the cap of raises and nothing at it.
    shove = _view(_engine(7, "r_80x", "c"))
    assert rb.choose_action(_with_raises(shove, 2), MANIAC, 0.9, 0.5) == ("a", "value-bet")
    assert rb.choose_action(_with_raises(shove, 3), MANIAC, 0.9, 0.5) == ("x", "check")


class _CounterSpy:
    """Records `bot_raises` of every view the seat hands to `choose_action`."""

    def __init__(self, rb, patch):
        self.seen: list = []
        real = rb.choose_action

        def spy(view, *args, **kwargs):
            self.seen.append(view.bot_raises)
            return real(view, *args, **kwargs)

        patch.setattr(rb, "choose_action", spy)


def test_j13_the_counter_follows_the_raises_resets_on_a_new_street_and_stops_a_fourth_raise():
    rb = _rb()
    seed = _seed_with_hand("AA", "sb")
    with pytest.MonkeyPatch.context() as patch:
        spy = _CounterSpy(rb, patch)
        bot = rb.RuleBotAgent(TIGHT_AGGRESSIVE)
        bot.reset_for_deal(seed)
        engine = Engine(seed=seed)
        engine.start_new_hand()
        assert engine.to_act == 0 and _hand_of(engine, 0) == "AA"
        # Preflop ladder: the bot raises three times, the big blind raising over each one.
        first = bot.decide(engine, 0)
        assert (first.applied.kind, first.reason) == ("raise", "preflop-raise")
        engine.apply_action("r_4x")
        second = bot.decide(engine, 0)
        assert (second.applied.kind, second.reason) == ("raise", "preflop-raise")
        engine.apply_action("r_20x")
        third = bot.decide(engine, 0)
        assert (third.applied.kind, third.reason) == ("raise", "preflop-raise")
        assert spy.seen == [0, 1, 2], "the counter grows by one after each raise of the seat"
        # A fourth raise is refused: the legal `a` would be the target (3 x 120 is beyond the cap), yet the seat calls.
        engine.apply_action("r_120x")
        assert "a" in engine.legal_actions(0)
        fourth = bot.decide(engine, 0)
        assert (fourth.applied.kind, fourth.reason) == ("call", "preflop-call")
        assert spy.seen == [0, 1, 2, 3]
        # New street: the counter is back at 0 on the flop.
        assert engine.street == "FLOP" and engine.to_act == 1
        engine.apply_action("x")
        bot.decide(engine, 0)
        assert spy.seen == [0, 1, 2, 3, 0], "the counter is reset when the street changes"


def test_j13_the_counter_is_zero_on_the_first_decision_of_the_next_deal():
    rb = _rb()
    seed = _seed_with_hand("AA", "sb")
    with pytest.MonkeyPatch.context() as patch:
        spy = _CounterSpy(rb, patch)
        bot = rb.RuleBotAgent(TIGHT_AGGRESSIVE)
        bot.reset_for_deal(seed)
        engine = Engine(seed=seed)
        engine.start_new_hand()
        assert bot.decide(engine, 0).applied.kind == "raise"
        # Same street (preflop) and same seed on the next deal: only `reset_for_deal` can clear the counter.
        bot.reset_for_deal(seed)
        engine = Engine(seed=seed)
        engine.start_new_hand()
        bot.decide(engine, 0)
        assert spy.seen == [0, 0], "no raise made on a deal leaks into the next one"


# ── J14 small blind facing a raise ────────────────────────────────────────────


def test_j14_the_small_blind_facing_a_raise_does_not_play_the_unopened_rules():
    rb = _rb()
    # `Q9o` is the last hand of the 0.30 cut (`sb_raise` / `open` of tight-aggressive) and lies outside the
    # 0.15 cut (`continue`): raised as an unopened small blind, folded when facing a raise.
    seed = _seed_with_hand("Q9o", "sb")
    assert "Q9o" in rb.preflop_range(0.30) and "Q9o" not in rb.preflop_range(0.15)
    unopened = _engine(seed)
    assert unopened.to_act == 0 and _hand_of(unopened, 0) == "Q9o"
    assert rb.choose_action(_view(unopened), TIGHT_AGGRESSIVE, 0.5, 0.5) == ("r_2.5x", "preflop-raise")
    facing = _engine(seed, "r_2.5x", "r_7.5x")
    assert facing.to_act == 0 and facing.snapshot(0).call_target_bb == 7.5 and _view(facing).position == "SB"
    assert rb.choose_action(_view(facing), TIGHT_AGGRESSIVE, 0.5, 0.5) == ("f", "preflop-fold")
    # The maniac with `J5o` (last hand of its 0.60 cut, outside its 0.35 re-raise cut): raise when unopened, call when facing.
    maniac_seed = _seed_with_hand("J5o", "sb")
    assert "J5o" in rb.preflop_range(0.60) and "J5o" not in rb.preflop_range(0.35)
    assert rb.choose_action(_view(_engine(maniac_seed)), MANIAC, 0.5, 0.5) == ("r_2.5x", "preflop-raise")
    maniac_facing = _engine(maniac_seed, "r_2.5x", "r_7.5x")
    assert rb.choose_action(_view(maniac_facing), MANIAC, 0.5, 0.5) == ("c", "preflop-call")


# ── J15 the bluff stream ──────────────────────────────────────────────────────


class _DrawProbe(float):
    """A float that notes when the rules compare it: the bluff test was reached."""

    reached: list = []

    def _note(self, result):
        _DrawProbe.reached.append(True)
        return result

    def __lt__(self, other):
        return self._note(float.__lt__(self, other))

    def __le__(self, other):
        return self._note(float.__le__(self, other))

    def __gt__(self, other):
        return self._note(float.__gt__(self, other))

    def __ge__(self, other):
        return self._note(float.__ge__(self, other))


class _CheckCallAgent:
    """Never folds, never raises: it keeps the deals going to the flop, the turn and the river."""

    def decide(self, engine, seat):
        token = "x" if "x" in engine.legal_actions(seat) else "c"
        return types.SimpleNamespace(applied=engine.apply_action(token), reason="check-call")


def test_j15_the_bluff_draw_comes_from_the_second_spawned_stream_and_only_when_the_bluff_test_is_reached():
    rb = _rb()
    reached_total = skipped_before_reached = 0
    for profile in PROFILE_NAMES:
        index = PROFILE_NAMES.index(profile)
        for seed in range(60):
            decisions: list = []  # (reached, u handed to choose_action)
            with pytest.MonkeyPatch.context() as patch:
                real = rb.choose_action

                def spy(view, prof, equity, u, _real=real, _out=decisions):
                    _DrawProbe.reached = []
                    _real(view, prof, equity, _DrawProbe(0.5))  # the same pure rules, asked whether they read `u`
                    _out.append((bool(_DrawProbe.reached), u))
                    return _real(view, prof, equity, u)

                patch.setattr(rb, "choose_action", spy)
                play_deal(seed, {0: rb.RuleBotAgent(profile), 1: _CheckCallAgent()})
            stream = np.random.SeedSequence([seed, index]).spawn(2)[1]
            expected = random.Random(int(stream.generate_state(1, dtype=np.uint64)[0]))
            seen_unreached = False
            for reached, u in decisions:
                if not reached:
                    seen_unreached = True
                    continue
                assert u == expected.random(), (profile, seed)
                reached_total += 1
                skipped_before_reached += seen_unreached
    assert reached_total >= 30, "the judge must reach the bluff test often enough to mean something"
    assert skipped_before_reached >= 30, "decisions that do not read the draw must come before reached ones"


# ── J16 the snap distance ─────────────────────────────────────────────────────


def test_j16_the_size_is_the_legal_token_closest_in_absolute_big_blinds():
    rb = _rb()
    # Pot 5, nothing to call: the maniac bets 1.0 x pot = 5 BB. Candidates 2 BB and 10 BB:
    # in absolute BB the distances are 3 and 5 (the 2 BB bet wins); relative to the candidate
    # (1.5 against 0.5) or in ratio (2.5 against 2.0) the 10 BB bet would win.
    view = rb.BotView(
        position="BB", hole_cards=("As", "Ad"), board_cards=("2c", "7d", "9h"), street="FLOP",
        legal_tokens=("x", "b_2x", "b_10x", "a"), pot_bb=5.0, to_call_bb=0.0, call_target_bb=0.0,
        street_cap_bb=100.0,
    )
    assert rb.choose_action(view, MANIAC, 0.9, 0.5) == ("b_2x", "value-bet")
