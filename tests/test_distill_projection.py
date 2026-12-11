"""Judge J1 of the solver-distillation experiment: the projection of a solved node onto the token
vocabulary of the model.

Written BEFORE the implementation: RED until `pokerlm.distill.projection` exists (each test imports
it inside its body). A red on a missing symbol proves no law: each test names, in its docstring, the
mutation of the implementation it must catch (M1, M2 ... are the ids of the plan).

Interfaces chosen by this judge (the contract of phase 3, `projection` part):

* `SolvedNode(path, actor, pot_bb, to_call_bb, stack_bb, actions, strategy, reach, range_weights=...)`
  (a dataclass; the keyword `range_weights`, a `{combo: weight}` of the actor's normalised range at
  the node, is optional and used by the item draw only):
    - `pot_bb`: the node pot in the `Engine.snapshot` convention (street bets included);
    - `to_call_bb`: what the actor must add to call (0 when no bet is open);
    - `stack_bb`: the STREET CEILING of the actor, i.e. the `bb_stack` handed to
      `sizing.amount_to_token` (200 minus the chips committed before the street);
    - `actions`: `[(kind, amount_bb | None)]`, kind in `fold, check, call, bet, raise, allin`; the
      amount of a bet or raise is a STREET TOTAL ("raise to"), never an increment;
    - `strategy`: `{combo: [probability of each action, aligned with actions]}`;
* `token_of(kind, amount_bb, *, pot_bb, stack_bb) -> str`: `fold -> f`, `check -> x`, `call -> c`,
  `allin -> a`, `bet` / `raise` -> `sizing.amount_to_token(kind, amount, pot_bb=, bb_stack=)`; an
  unknown kind is a `ValueError` (closed vocabulary, never cast);
* `project(node, combo, legal) -> Projection` with `P` (`{token: probability}`, one key per token of
  `legal`, the probabilities of actions sharing a token SUMMED) and `outside` (`{token: mass}` of
  the tokens with mass that are not in `legal`), `discarded` being `bool(outside)`;
* `count_discarded(projections) -> (total, discarded)`;
* `merge_by_prompt([(prompt, P, weight)]) -> ([(prompt, P, weight)], n_colliding_prompts)`: entries of
  the same prompt are merged into one whose `P` is the weighted mean and whose weight is the sum.
"""

from __future__ import annotations

import re

import pytest

from pokerlm.lang.buckets import BB_BUCKETS
from pokerlm.table.sizing import legal_sizing_tokens, token_to_amount_bb


def _proj():
    from pokerlm.distill import projection

    return projection


def _open_legal(stack):
    return ["f", "x"] + legal_sizing_tokens("bet", min_raise_to_bb=1.0, bb_stack=stack)


def _face_legal(stack, min_to):
    return ["f", "c"] + legal_sizing_tokens("raise", min_raise_to_bb=min_to, bb_stack=stack)


def _node(p, **kw):
    base = dict(path=(), actor="BB", pot_bb=40.0, to_call_bb=0.0, stack_bb=180.0, reach=1.0)
    base.update(kw)
    return p.SolvedNode(**base)


def test_j1_pot_40_bets_33_67_100_percent_project_to_15x_30x_40x():
    """Pot 40, bets 13.2 / 26.8 / 40: `b_15x`, `b_30x`, `b_40x`, the check stays `x`, and the
    probabilities are carried to those tokens (M2, a rounding to the upper bucket, still gives 15 /
    30 / 40 here: the round-trip test below separates it)."""
    p = _proj()
    node = _node(
        p,
        actions=[("check", None), ("bet", 13.2), ("bet", 26.8), ("bet", 40.0)],
        strategy={"AhKd": [0.1, 0.2, 0.3, 0.4]},
    )
    out = p.project(node, "AhKd", _open_legal(180.0))
    assert out.P["x"] == pytest.approx(0.1)
    assert out.P["b_15x"] == pytest.approx(0.2)
    assert out.P["b_30x"] == pytest.approx(0.3)
    assert out.P["b_40x"] == pytest.approx(0.4)
    assert sum(out.P.values()) == pytest.approx(1.0)
    assert {t for t, v in out.P.items() if v > 0} == {"x", "b_15x", "b_30x", "b_40x"}
    assert out.outside == {} and not out.discarded
    assert set(out.P) == set(_open_legal(180.0))


def test_j1_actions_sharing_a_token_are_summed():
    """Two bets of the same bucket (13.2 and 14.0, both `b_15x`) carry 0.2 + 0.3 on that token:
    SUMMED, with the total still 1. M1 (a projection without summation: the last or the first
    action wins, or the dict is overwritten) gives 0.3 or 0.2."""
    p = _proj()
    node = _node(
        p,
        actions=[("check", None), ("bet", 13.2), ("bet", 14.0), ("bet", 40.0)],
        strategy={"c": [0.1, 0.2, 0.3, 0.4]},
    )
    out = p.project(node, "c", _open_legal(180.0))
    assert out.P["b_15x"] == pytest.approx(0.5)
    assert out.P["b_40x"] == pytest.approx(0.4)
    assert sum(out.P.values()) == pytest.approx(1.0)


def test_j1_all_in_is_a_and_a_bet_reaching_the_stack_is_summed_with_it():
    """The all-in action projects to `a`; a bet or raise whose amount reaches the street ceiling is
    the same token (`sizing.amount_to_token`), so the two probabilities add: 0.25 + 0.75 = 1.0 on
    `a`. M1 (no summation) keeps one of them; a projection that invents `b_200x` for the shove
    leaves `a` short."""
    p = _proj()
    node = _node(
        p,
        actions=[("bet", 180.0), ("allin", 180.0)],
        strategy={"c": [0.25, 0.75]},
    )
    out = p.project(node, "c", _open_legal(180.0))
    assert out.P["a"] == pytest.approx(1.0)
    assert all(v == 0.0 for t, v in out.P.items() if t != "a")
    shove = _node(p, actions=[("check", None), ("allin", 180.0)], strategy={"c": [0.6, 0.4]})
    out = p.project(shove, "c", _open_legal(180.0))
    assert (out.P["x"], out.P["a"]) == (pytest.approx(0.6), pytest.approx(0.4))


def test_j1_facing_a_bet_two_raises_in_one_bucket_are_summed():
    """Pot 30 facing 10: fold, call, raises 24.13 and 33.29 (both `r_30x`, the {67, 100 %} pair
    that collides), all-in. 0.15 + 0.35 land on `r_30x`. M1 fails; M11 (the rejected raise pair)
    would not change this test, it is caught by the abstraction judge."""
    p = _proj()
    node = _node(
        p,
        pot_bb=30.0,
        to_call_bb=10.0,
        stack_bb=170.0,
        actions=[("fold", None), ("call", 10.0), ("raise", 24.13), ("raise", 33.29), ("allin", 170.0)],
        strategy={"c": [0.1, 0.2, 0.15, 0.35, 0.2]},
    )
    out = p.project(node, "c", _face_legal(170.0, 20.0))
    assert out.P["f"] == pytest.approx(0.1) and out.P["c"] == pytest.approx(0.2)
    assert out.P["r_30x"] == pytest.approx(0.5)
    assert out.P["a"] == pytest.approx(0.2)
    assert sum(out.P.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("pot", [20.0, 22.25, 35.0, 47.5, 60.0, 80.0])
def test_j1_no_pot_fraction_token_is_ever_produced(pot):
    """Whatever the pot, the fractions and the stack, the token is never an `_*p` token (the pot
    sizings are outside the vocabulary of play). A projection through the `p` buckets
    (`closest_bucket(fraction, "p")` -> `b_0.33p`, `b_0.67p`, `b_1p`) fails here."""
    p = _proj()
    pot_free = re.compile(r"^[br]_[0-9.]+p$")
    for fraction in (0.33, 0.5, 0.67, 1.0):
        for kind in ("bet", "raise"):
            token = p.token_of(kind, fraction * pot, pot_bb=pot, stack_bb=180.0)
            assert not pot_free.match(token), (pot, fraction, token)
            assert token == "a" or re.fullmatch(r"[br]_[0-9.]+x", token)
    tokens = {p.token_of("bet", f * pot, pot_bb=pot, stack_bb=180.0) for f in (0.33, 0.67, 1.0)}
    assert all(t.endswith("x") for t in tokens)


def test_j1_a_p_token_in_the_legal_list_never_gets_mass():
    """If a `_*p` token were wrongly offered in `legal`, no mass is projected onto it."""
    p = _proj()
    node = _node(p, actions=[("check", None), ("bet", 13.2)], strategy={"c": [0.5, 0.5]})
    legal = _open_legal(180.0) + ["b_0.33p", "b_1p"]
    out = p.project(node, "c", legal)
    assert out.P["b_0.33p"] == 0.0 and out.P["b_1p"] == 0.0
    assert out.P["b_15x"] == pytest.approx(0.5)


def test_j1_token_outside_legal_is_discarded_and_counted():
    """A bet projecting to `b_40x` when the engine does not offer it (legal restricted) is NOT
    silently dropped nor renormalised: the projection reports `outside = {"b_40x": 0.4}`, is
    `discarded`, and `count_discarded` counts it. A sound projection is not counted."""
    p = _proj()
    node = _node(
        p,
        actions=[("check", None), ("bet", 13.2), ("bet", 40.0)],
        strategy={"c": [0.3, 0.3, 0.4]},
    )
    legal = [t for t in _open_legal(180.0) if t != "b_40x"]
    bad = p.project(node, "c", legal)
    assert bad.discarded and bad.outside == {"b_40x": pytest.approx(0.4)}
    assert "b_40x" not in bad.P
    good = p.project(node, "c", _open_legal(180.0))
    assert not good.discarded
    assert p.count_discarded([bad, good, good, bad, good]) == (5, 2)
    assert p.count_discarded([]) == (0, 0)


@pytest.mark.parametrize("factor", [0.97, 1.0, 1.03])
def test_j1_round_trip_of_every_interior_bucket(factor):
    """`token_to_amount_bb(token)` projects back to the same token, for bets and raises, and an
    amount 3 % off still snaps to the same bucket. M2 (rounding up to the upper bucket) breaks the
    0.97 row, a rounding down breaks the 1.03 row."""
    p = _proj()
    stack = 190.0
    for value, label in BB_BUCKETS:
        if not 5 <= value <= 80:
            continue
        for kind, prefix, pot, to_call in (("bet", "b_", 40.0, 0.0), ("raise", "r_", 40.0, 4.0)):
            token = prefix + label
            amount = token_to_amount_bb(token, pot_bb=pot, to_call_bb=to_call, bb_stack=stack)
            assert amount == pytest.approx(value)
            assert p.token_of(kind, amount * factor, pot_bb=pot, stack_bb=stack) == token


def test_j1_token_of_direct_tokens_and_closed_vocabulary():
    """`f`, `x`, `c` and `a` are direct; a kind outside the table is a `ValueError`, never a token
    made up (closed vocabulary)."""
    p = _proj()
    assert p.token_of("fold", None, pot_bb=40.0, stack_bb=180.0) == "f"
    assert p.token_of("check", None, pot_bb=40.0, stack_bb=180.0) == "x"
    assert p.token_of("call", 10.0, pot_bb=40.0, stack_bb=180.0) == "c"
    assert p.token_of("allin", 180.0, pot_bb=40.0, stack_bb=180.0) == "a"
    with pytest.raises(ValueError):
        p.token_of("limp", 1.0, pot_bb=40.0, stack_bb=180.0)


def test_j1_strategy_length_must_match_the_actions():
    """A strategy vector that does not align with the actions is a `ValueError`, not a silent
    truncation (zip) of the probabilities."""
    p = _proj()
    node = _node(p, actions=[("check", None), ("bet", 13.2)], strategy={"c": [1.0]})
    with pytest.raises(ValueError):
        p.project(node, "c", _open_legal(180.0))


def test_j1_two_paths_with_the_same_prompt_are_merged_weighted_and_counted():
    """Two entries of one prompt (weights 0.75 and 0.25) give one entry: `P` is the WEIGHTED mean
    (0.75 / 0.25 here, not 0.5 / 0.5), the weight is 1.0, and one colliding prompt is counted; a
    prompt seen once is untouched. An unweighted mean, or keeping the first path, fails."""
    p = _proj()
    merged, n = p.merge_by_prompt(
        [
            ("prompt A", {"x": 1.0, "c": 0.0}, 0.75),
            ("prompt B", {"x": 0.5, "c": 0.5}, 0.5),
            ("prompt A", {"x": 0.0, "c": 1.0}, 0.25),
        ]
    )
    assert n == 1
    by_prompt = {prompt: (P, w) for prompt, P, w in merged}
    assert set(by_prompt) == {"prompt A", "prompt B"}
    P, w = by_prompt["prompt A"]
    assert P["x"] == pytest.approx(0.75) and P["c"] == pytest.approx(0.25) and w == pytest.approx(1.0)
    P, w = by_prompt["prompt B"]
    assert P == {"x": pytest.approx(0.5), "c": pytest.approx(0.5)} and w == pytest.approx(0.5)
    again, n0 = p.merge_by_prompt([("only", {"x": 1.0}, 1.0)])
    assert n0 == 0 and len(again) == 1
