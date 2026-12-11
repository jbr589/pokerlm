"""Judge BJ12 (opponents of the benchmark, proxy candidates, dose calibration, logit bias) of
`pokerlm.benchhu.bots` and `pokerlm.benchhu.witness`.

Contract BC6: three opponents OUTSIDE `rulebots.PROFILES` (and outside `exploit.bots.EXPLOIT_BOT_PARAMS`), instances
of `pokerlm.exploit.bots.ExploitBotAgent(name, params=..., index=...)`: `bluff-lo` (the base with `bluff 0.00`, stream
index 6), `bluff-hi` (the base with `bluff 0.30`, index 7) and the reserved profile `overbet-polar` (another family,
index 8). The base is `tight-aggressive`. Contract BC12: the fold-more witness adds a logit bias to the token `f` and
only to it, facing a preflop raise above 30 BB in total; its two doses are fixed by a written bisection rule
(tolerance 0.05) on a lot of development, never on the pilot, the follow-up or the test.

API pinned by these judges:

- `pokerlm.benchhu.bots.BOT_PARAMS` (name -> params dict), `BOT_INDEX` (name -> int), `make_bot(name)` ->
  `ExploitBotAgent` (`.profile == name`, `.index`), `bots_params_sha256()` (64 hex, read at call time);
- `pokerlm.benchhu.witness.PROXIES == ("null", "t07", "t09", "fold-more-1", "fold-more-2")`;
- `pokerlm.benchhu.witness.make_proxy(name, model, *, deltas=None)`: `null` -> `DrawOffsetAgent` with offset
  `BENCH_DRAW`; `t07` / `t09` -> a `PokerLMAgent` of temperature 0.7 / 0.9; `fold-more-*` -> an agent that applies
  `apply_fold_bias` with `deltas[0]` / `deltas[1]`;
- `pokerlm.benchhu.witness.calibrate_dose(fn, target, *, lo, hi, tol=0.05) -> float`: bisection of an increasing
  `fn` on `[lo, hi]`; returns a dose whose `fn` is within `tol` of `target`; `ValueError` when the target is not
  bracketed; deterministic;
- `pokerlm.benchhu.witness.apply_fold_bias(probs, delta, *, street, facing_raise_bb)`: `probs` maps the legal
  tokens to probabilities; on `PREFLOP` and `facing_raise_bb > 30` the weight of `f` is multiplied by `exp(delta)`
  and the vector renormalised; in every other situation the input is returned unchanged (equal values).
"""

from __future__ import annotations

import math

import pytest

from pokerlm.benchhu import bots, inventory, witness
from pokerlm.exploit.bots import EXPLOIT_BOT_INDEX, EXPLOIT_BOT_PARAMS, ExploitBotAgent, _check_params
from pokerlm.league.rulebots import PROFILES

BASE = {
    "open": 0.30, "continue": 0.15, "reraise": 0.08, "sb_raise": 0.30, "value": 0.62, "value_raise": 0.62,
    "call_margin": 0.00, "bet_pot_fraction": 0.66, "raise_multiple": 3.0, "mc_samples": 1000,
}
EXPECTED = {
    "bluff-lo": {**BASE, "bluff": 0.00},
    "bluff-hi": {**BASE, "bluff": 0.30},
    "overbet-polar": {
        "open": 0.50, "continue": 0.28, "reraise": 0.12, "sb_raise": 0.50, "value": 0.58, "value_raise": 0.72,
        "call_margin": -0.03, "bluff": 0.18, "bet_pot_fraction": 1.50, "raise_multiple": 4.0, "mc_samples": 1000,
    },
}


def test_bj12_the_three_opponents_carry_the_written_parameters():
    """BJ12. Mutation caught: any parameter changed (a bluff rate, a sizing), a fourth opponent added, an
    opponent renamed."""
    assert set(bots.BOT_PARAMS) == set(EXPECTED)
    for name, params in EXPECTED.items():
        assert bots.BOT_PARAMS[name] == params, name


def test_bj12_the_parameters_pass_the_exploit_validator():
    """BJ12. Mutation caught: a parameter set the exploit bots would refuse (a missing or extra key, a share
    outside [0, 1]), validated with `exploit.bots._check_params` itself."""
    for name in EXPECTED:
        assert _check_params(bots.BOT_PARAMS[name]) == EXPECTED[name]


def test_bj12_the_two_bluff_bots_differ_from_the_base_by_the_bluff_alone():
    """BJ12. Mutation caught: a second parameter moved in `bluff-lo` or `bluff-hi` (the diagnostic would no longer
    measure the bluff frequency only): the symmetric difference of the two dicts is the `bluff` key."""
    lo, hi = bots.BOT_PARAMS["bluff-lo"], bots.BOT_PARAMS["bluff-hi"]
    differing = {k for k in lo if lo[k] != hi[k]}
    assert differing == {"bluff"}
    assert (lo["bluff"], hi["bluff"]) == (0.00, 0.30)
    for params in (lo, hi):
        assert {k: v for k, v in params.items() if k != "bluff"} == BASE


def test_bj12_the_stream_indices_are_6_7_8_and_distinct_from_every_existing_stream():
    """BJ12. Mutation caught: an index shared with a profile (0-2) or an exploit bot (3-5): two bots would draw
    the same bluff stream."""
    assert bots.BOT_INDEX == {"bluff-lo": 6, "bluff-hi": 7, "overbet-polar": 8}
    taken = set(range(len(PROFILES))) | set(EXPLOIT_BOT_INDEX.values())
    assert taken == {0, 1, 2, 3, 4, 5}
    assert not taken & set(bots.BOT_INDEX.values())


def test_bj12_the_bots_stay_outside_the_profiles_and_the_exploit_table():
    """BJ12. Mutation caught: a bot added to `PROFILES` or `EXPLOIT_BOT_PARAMS` (it would change the hash of the
    league report and of the exploit campaign)."""
    for name in EXPECTED:
        assert name not in PROFILES
        assert name not in EXPLOIT_BOT_PARAMS


def test_bj12_make_bot_builds_an_exploit_agent_with_the_written_index():
    """BJ12. Mutation caught: a bot built with the default stream index or with another bot's parameters."""
    for name, index in (("bluff-lo", 6), ("bluff-hi", 7), ("overbet-polar", 8)):
        bot = bots.make_bot(name)
        assert isinstance(bot, ExploitBotAgent)
        assert (bot.profile, bot.index) == (name, index)
        assert bot.params == EXPECTED[name]
    with pytest.raises(ValueError):
        bots.make_bot("tight-aggressive")


def test_bj12_the_parameter_fingerprint_is_stable_and_follows_the_parameters(monkeypatch):
    """BJ12. Mutation caught: a fingerprint computed once at import (a changed parameter would go unseen), or one
    that does not cover the parameters."""
    first = bots.bots_params_sha256()
    assert len(first) == 64 and set(first) <= set("0123456789abcdef")
    assert bots.bots_params_sha256() == first
    patched = {**bots.BOT_PARAMS, "bluff-hi": {**bots.BOT_PARAMS["bluff-hi"], "bluff": 0.31}}
    monkeypatch.setattr(bots, "BOT_PARAMS", patched)
    assert bots.bots_params_sha256() != first


# ══════════════════════════════════════════════════════════════════════════
# BJ12 - the logit bias of the fold-more witness
# ══════════════════════════════════════════════════════════════════════════


PROBS = {"f": 0.25, "c": 0.5, "r_3x": 0.25}


def test_bj12_the_bias_applies_on_f_only_facing_a_big_preflop_raise():
    """BJ12. Mutation caught: a bias spread over every token (c and r_3x lowered by a different ratio), a missing
    renormalisation. delta = ln 3: the weight of f becomes 0.75 over a total of 1.5 -> f 1/2, c 1/3, r_3x 1/6;
    the ratio c : r_3x stays 2."""
    out = witness.apply_fold_bias(PROBS, math.log(3.0), street="PREFLOP", facing_raise_bb=40.0)
    assert out["f"] == pytest.approx(0.5)
    assert out["c"] == pytest.approx(1 / 3)
    assert out["r_3x"] == pytest.approx(1 / 6)
    assert sum(out.values()) == pytest.approx(1.0)
    assert out["c"] / out["r_3x"] == pytest.approx(PROBS["c"] / PROBS["r_3x"])


def test_bj12_the_bias_is_off_outside_its_situation():
    """BJ12. Mutation caught: a threshold of `>= 30` instead of `> 30`, a bias applied postflop, a bias applied
    without a raise, a bias applied to a small raise."""
    for kwargs in (
        {"street": "PREFLOP", "facing_raise_bb": 30.0},
        {"street": "PREFLOP", "facing_raise_bb": 3.0},
        {"street": "PREFLOP", "facing_raise_bb": None},
        {"street": "FLOP", "facing_raise_bb": 80.0},
        {"street": "TURN", "facing_raise_bb": 80.0},
    ):
        assert witness.apply_fold_bias(PROBS, math.log(3.0), **kwargs) == PROBS, kwargs
    just_above = witness.apply_fold_bias(PROBS, math.log(3.0), street="PREFLOP", facing_raise_bb=30.01)
    assert just_above["f"] == pytest.approx(0.5)


def test_bj12_a_zero_dose_is_the_identity_and_a_larger_dose_folds_more():
    """BJ12. Mutation caught: a bias of the wrong sign, a dose that does nothing at 0. delta = 0 returns the input;
    P(f) increases with delta."""
    same = witness.apply_fold_bias(PROBS, 0.0, street="PREFLOP", facing_raise_bb=100.0)
    assert same == pytest.approx(PROBS)
    low = witness.apply_fold_bias(PROBS, 0.5, street="PREFLOP", facing_raise_bb=100.0)["f"]
    high = witness.apply_fold_bias(PROBS, 2.0, street="PREFLOP", facing_raise_bb=100.0)["f"]
    assert PROBS["f"] < low < high < 1.0


def test_bj12_the_bias_keeps_an_absent_fold_absent():
    """BJ12. Mutation caught: a token `f` invented in a situation where it is not legal (a raise cannot be faced
    without the option to fold, but a vector without `f` must stay without `f`)."""
    out = witness.apply_fold_bias({"c": 0.5, "r_3x": 0.5}, 2.0, street="PREFLOP", facing_raise_bb=100.0)
    assert set(out) == {"c", "r_3x"}
    assert out == pytest.approx({"c": 0.5, "r_3x": 0.5})


# ══════════════════════════════════════════════════════════════════════════
# BJ12 - the written calibration rule of the doses
# ══════════════════════════════════════════════════════════════════════════


def logistic(delta: float) -> float:
    """P(fold) as a function of the dose, increasing, 0.0998 at 0 (the weak strata fold about 10 percent)."""
    return 1.0 / (1.0 + math.exp(-(delta - 2.2)))


def test_bj12_bisection_finds_the_dose_that_reaches_each_target():
    """BJ12. Mutation caught: a tolerance ignored (a result off by more than 0.05), a search on the wrong side,
    targets swapped. Targets 0.50 (dose about 2.2) and 0.85 (dose about 3.93) on a literal increasing function."""
    low = witness.calibrate_dose(logistic, 0.50, lo=0.0, hi=8.0)
    high = witness.calibrate_dose(logistic, 0.85, lo=0.0, hi=8.0)
    assert abs(logistic(low) - 0.50) <= 0.05
    assert abs(logistic(high) - 0.85) <= 0.05
    assert 1.9 < low < 2.5
    assert 3.5 < high < 4.5
    assert low < high


def test_bj12_bisection_is_deterministic_and_bounded():
    """BJ12. Mutation caught: a random search, an unbounded loop. Same inputs, same dose, and fewer than 60
    evaluations of the function."""
    calls = []

    def counted(delta):
        calls.append(delta)
        return logistic(delta)

    first = witness.calibrate_dose(counted, 0.50, lo=0.0, hi=8.0)
    n = len(calls)
    second = witness.calibrate_dose(counted, 0.50, lo=0.0, hi=8.0)
    assert first == second
    assert 1 <= n < 60 and len(calls) == 2 * n


def test_bj12_a_target_that_is_not_bracketed_is_refused():
    """BJ12. Mutation caught: a dose returned at a bound when the target cannot be reached (a silent wrong
    dose): the target 0.99 is above `logistic(hi = 1.0)` = 0.23, the target 0.01 is below `logistic(lo = 0.0)` = 0.0998."""
    with pytest.raises(ValueError):
        witness.calibrate_dose(logistic, 0.99, lo=0.0, hi=1.0)
    with pytest.raises(ValueError):
        witness.calibrate_dose(logistic, 0.01, lo=0.0, hi=8.0)


# ══════════════════════════════════════════════════════════════════════════
# BJ12 - the proxy candidates
# ══════════════════════════════════════════════════════════════════════════


def test_bj12_the_proxy_names_are_the_five_of_the_contract():
    """BJ12. Mutation caught: a proxy dropped or added (the sizing takes the maximum over this closed list)."""
    assert witness.PROXIES == ("null", "t07", "t09", "fold-more-1", "fold-more-2")


def test_bj12_proxies_carry_their_temperature_and_draw_offset(monkeypatch):
    """BJ12. Mutation caught: a proxy at the wrong temperature, a null witness without the draw offset (it would
    replay the reference's own stream and prove nothing). Read from the `ModelAgent` the proxy builds."""
    import pokerlm.ui.agent as agent_module
    from pokerlm.model import build_model

    built = []

    class Spy:
        def __init__(self, model, *, device, seed, temperature, **_):
            built.append((seed, temperature))

    monkeypatch.setattr(agent_module, "ModelAgent", Spy)
    model = build_model(seed=0, context_len=64, dim=32, n_layers=2, n_heads=2)
    for name, expected in (
        ("null", (70001 ^ inventory.BENCH_DRAW, 0.8)),
        ("t07", (70001, 0.7)),
        ("t09", (70001, 0.9)),
    ):
        built.clear()
        witness.make_proxy(name, model).reset_for_deal(70001)
        assert built == [expected], name
    with pytest.raises(ValueError):
        witness.make_proxy("t08", model)
