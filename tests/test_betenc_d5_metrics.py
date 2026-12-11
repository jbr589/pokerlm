"""Judge DJ7 (D5, metrics per pair) of `pokerlm.betenc.d5.metrics` (contract DC5).

A SIDE is one tree of the pair at its decision node, projected on tokens: `{"w": {hand: w}, "Q": {token: {hand: q}},
"pi": {token: {hand: p}}}` (`w` = own reach of the responder, `Q` = counterfactual values in BB, `pi` = the equilibrium
policy). Actions are matched by projected TOKEN; a token present in one tree only is outside the common term (counted apart).

- `C_floor = sum_h [ 1/2 max_a w_A Q_A + 1/2 max_a w_B Q_B - max_a 1/2 (w_A Q_A + w_B Q_B) ]` over the common tokens: what an
  encoding that separates A and B would gain at this node (the max is INSIDE the sum over hands);
- `C_cross = 1/2 [ L_A(pi_B) + L_B(pi_A) ]`, `L_t(pi) = sum_h w_t [ max_a Q_t - sum_a pi(a|h) Q_t(a|h) ]`, `pi` restricted to the
  common tokens and renormalised; expected `C_cross >= 2 C_floor` when `pi` are best responses.

API pinned by these judges (module `pokerlm.betenc.d5.metrics`):

- `merge_tokens(tokens, q_row, pi_row) -> (tokens, q, pi)`: actions sharing a token merge, `Q(token)` = the mean of their `Q`
  weighted by `pi` (uniform when the weights sum to 0), `pi(token)` = the sum;
- `c_floor(a, b)`, `c_cross(a, b)`, `pair_metrics(a, b) -> {"c_floor", "c_cross", "only_a", "only_b"}` (the tokens of one side only);
- `jsd(p, q)` (nats, dicts over tokens), `coarse_of(token)` (`fold` / `check-call` / `bet-raise`), `policy_jsd(a, b, grain)` with
  `grain` in `fine` / `coarse` on the node frequencies `sum_h w pi / sum_h w`;
- `cost_pct_of_pot(c_bb, pot_a, pot_b)` = `c / mean(pot_a, pot_b) x 100`;
- `E1_TABLE` (31 values), `refined_context(decision, table)` (the `context_refined` of a `collide.Decision` under a table: the
  snapping is the relative distance, a tie goes to the lower step, `a` from 1.5 x the largest), `share_removed_by_x2(pairs,
  table=E1_TABLE)` with `pairs = [(decision_a, decision_b, contribution)]`: the share of the contribution carried by the pairs
  whose refined contexts differ.

Mutations these judges must catch: weights ignored, the max taken outside the sum, policies averaged instead of values, the
non-rounded `REFINED_TABLE` used in place of E1.
"""

from __future__ import annotations

import math
import random

import pytest

from pokerlm.benchhu import collide
from pokerlm.betenc.d5 import metrics as M


def _side(w, Q, pi=None):
    hands = list(w)
    side = {"w": dict(w), "Q": {t: {h: Q[h][i] for h in hands} for i, t in enumerate(Q["tokens"])}}
    side["pi"] = {t: {h: (pi or {}).get(h, [0.0] * len(Q["tokens"]))[i] for h in hands} for i, t in enumerate(Q["tokens"])}
    return side


def _best(w, Q):
    """pi = the pure best response on each hand."""
    pi = {}
    for h in w:
        row = [Q[h][i] for i in range(len(Q["tokens"]))]
        pi[h] = [1.0 if v == max(row) else 0.0 for v in row]
    return pi


TOK = ["a1", "a2"]


def test_toy_one_single_hand():
    """`w = 1`, pot 1: `Q_A = (0.2, 0)`, `Q_B = (0, 0.2)`. `C_floor = 1/2 0.2 + 1/2 0.2 - max(0.1, 0.1) = 0.1`; with the best
    responses `pi_A = a1`, `pi_B = a2`: `L_A(pi_B) = 0.2 - 0 = 0.2`, `L_B(pi_A) = 0.2`, `C_cross = 0.2`."""
    w = {"h": 1.0}
    qa, qb = {"h": [0.2, 0.0], "tokens": TOK}, {"h": [0.0, 0.2], "tokens": TOK}
    a, b = _side(w, qa, _best(w, qa)), _side(w, qb, _best(w, qb))
    assert M.c_floor(a, b) == pytest.approx(0.1)
    assert M.c_cross(a, b) == pytest.approx(0.2)


def _toy2():
    """Two hands, `w_A = (0.8, 0.2)`, `w_B = (0.2, 0.8)`. `Q_A`: h1 (1, 0), h2 (0, 1); `Q_B`: h1 (0, 1), h2 (1, 0).
    `C_floor`: h1 = 1/2 0.8 + 1/2 0.2 - max(1/2 (0.8 + 0), 1/2 (0 + 0.2)) = 0.5 - 0.4 = 0.1; h2 = 1/2 0.2 + 1/2 0.8 - max(1/2 (0 + 0.8),
    1/2 (0.2 + 0)) = 0.1: total 0.2. `C_cross`: `L_A(pi_B) = 0.8 (1 - 0) + 0.2 (1 - 0) = 1.0`, `L_B(pi_A) = 0.2 + 0.8 = 1.0`: 1.0."""
    wa, wb = {"h1": 0.8, "h2": 0.2}, {"h1": 0.2, "h2": 0.8}
    qa = {"h1": [1.0, 0.0], "h2": [0.0, 1.0], "tokens": TOK}
    qb = {"h1": [0.0, 1.0], "h2": [1.0, 0.0], "tokens": TOK}
    return _side(wa, qa, _best(wa, qa)), _side(wb, qb, _best(wb, qb)), wa, wb, qa, qb


def test_toy_two_hands_with_different_weights():
    """Mutation: weights ignored (`C_floor` would be 1.0)."""
    a, b, *_ = _toy2()
    assert M.c_floor(a, b) == pytest.approx(0.2)
    assert M.c_cross(a, b) == pytest.approx(1.0)
    unweighted_a = dict(a, w={"h1": 1.0, "h2": 1.0})
    unweighted_b = dict(b, w={"h1": 1.0, "h2": 1.0})
    assert M.c_floor(unweighted_a, unweighted_b) == pytest.approx(1.0)


def test_agreement_costs_nothing_and_the_max_is_inside_the_sum():
    """Both trees prefer a1 on h1 and a2 on h2: `C_floor = 0` hand by hand. Mutation: the max taken outside the sum over hands
    (it would give 1.0)."""
    w = {"h1": 1.0, "h2": 1.0}
    q = {"h1": [1.0, 0.0], "h2": [0.0, 1.0], "tokens": TOK}
    a, b = _side(w, q, _best(w, q)), _side(w, q, _best(w, q))
    assert M.c_floor(a, b) == pytest.approx(0.0)
    assert M.c_cross(a, b) == pytest.approx(0.0)


def test_cross_at_least_twice_the_floor_on_fifty_random_toys():
    """With best responses as policies, `C_cross >= 2 C_floor` (up to 1e-9) and `C_floor >= 0`. Mutation: policies averaged
    instead of the values compared."""
    rng = random.Random(7)
    for _ in range(50):
        hands = ["h1", "h2", "h3"]
        tokens = ["t1", "t2", "t3"]
        wa = {h: rng.uniform(0.1, 1.0) for h in hands}
        wb = {h: rng.uniform(0.1, 1.0) for h in hands}
        qa = {h: [rng.gauss(0, 1) for _ in tokens] for h in hands}
        qb = {h: [rng.gauss(0, 1) for _ in tokens] for h in hands}
        a = _side(wa, dict(qa, tokens=tokens), _best(wa, dict(qa, tokens=tokens)))
        b = _side(wb, dict(qb, tokens=tokens), _best(wb, dict(qb, tokens=tokens)))
        floor, cross = M.c_floor(a, b), M.c_cross(a, b)
        assert floor >= -1e-12 and cross >= 2 * floor - 1e-9


def test_tokens_in_one_tree_only_are_apart_from_the_common_term():
    """`t_only` exists in A only: it neither enters `C_floor` nor `C_cross` and is reported."""
    w = {"h": 1.0}
    a = _side(w, {"h": [0.2, 0.0, 9.0], "tokens": ["a1", "a2", "t_only"]}, {"h": [0.0, 0.0, 1.0]})
    b = _side(w, {"h": [0.0, 0.2], "tokens": ["a1", "a2"]}, {"h": [0.0, 1.0]})
    m = M.pair_metrics(a, b)
    assert m["only_a"] == ["t_only"] and m["only_b"] == []
    assert m["c_floor"] == pytest.approx(0.1)


def test_merge_two_actions_on_one_token():
    """`b_15x` twice: `Q = (0.25 x 1 + 0.75 x 3) / 1.0 = 2.5`, `pi = 1.0`; the call keeps `0.5`. With zero weights the mean is
    uniform: `(1 + 3) / 2 = 2.0`."""
    tokens, q, pi = M.merge_tokens(["b_15x", "b_15x", "c"], [1.0, 3.0, 0.5], [0.25, 0.75, 0.0])
    assert tokens == ["b_15x", "c"] and q == pytest.approx([2.5, 0.5]) and pi == pytest.approx([1.0, 0.0])
    tokens, q, pi = M.merge_tokens(["b_15x", "b_15x", "c"], [1.0, 3.0, 0.5], [0.0, 0.0, 1.0])
    assert q == pytest.approx([2.0, 0.5]) and pi == pytest.approx([0.0, 1.0])


def test_normalisation_in_percent_of_the_pot():
    """`2.0 BB` over pots 40 and 60 (mean 50) = 4 % of the pot."""
    assert M.cost_pct_of_pot(2.0, 40.0, 60.0) == pytest.approx(4.0)


def _one(w, pi):
    return {"w": w, "Q": {}, "pi": pi}


def test_jensen_shannon_literals_fine_and_coarse():
    """Disjoint supports: `ln 2`. Two different bet tokens: `ln 2` fine, 0 coarse (both are bet-raise). Node frequencies are
    weighted by `w`: (0.75, 0.25) against (0.5, 0.5) = 0.0338221"""
    assert M.jsd({"a": 1.0}, {"b": 1.0}) == pytest.approx(math.log(2))
    a, b = _one({"h": 1.0}, {"b_15x": {"h": 1.0}}), _one({"h": 1.0}, {"b_20x": {"h": 1.0}})
    assert M.policy_jsd(a, b, "fine") == pytest.approx(math.log(2))
    assert M.policy_jsd(a, b, "coarse") == pytest.approx(0.0, abs=1e-12)
    assert [M.coarse_of(t) for t in ("f", "c", "x", "b_15x", "r_3x", "a")] == ["fold", "check-call", "check-call", "bet-raise", "bet-raise", "bet-raise"]
    wa = _one({"h1": 3.0, "h2": 1.0}, {"c": {"h1": 1.0, "h2": 0.0}, "b_15x": {"h1": 0.0, "h2": 1.0}})
    wb = _one({"h": 1.0}, {"c": {"h": 0.5}, "b_15x": {"h": 0.5}})
    assert M.policy_jsd(wa, wb, "fine") == pytest.approx(0.0338221, abs=1e-6)


E1 = (2, 2.2, 2.5, 2.7, 3, 3.2, 3.5, 3.7, 4, 4.5, 5, 6.1, 7.5, 8.7, 10, 12, 15, 17, 20, 24, 30, 35, 40, 49, 60, 69, 80, 98, 120, 150, 200)


def _turn_decisions(bets):
    rows = [{"text": ("[NLH] [CASH] [200BB] [HU] [HERO] SB Ah Kd [PREFLOP] r 10 x c [FLOP] 2c 7d 9h x x [TURN] Ks x b "
                      f"{bet:g} x f"), "src": f"m{i}fwd.phhs", "hand_id": f"h{i}", "seat": 0} for i, bet in enumerate(bets)]
    return {d.amount: d for d in collide.collect(rows).decisions["S2"].values()}


def test_e1_table_is_the_31_literal_values():
    assert tuple(M.E1_TABLE) == E1 and len(E1) == 31
    assert tuple(M.E1_TABLE) != tuple(collide.REFINED_TABLE)


def test_refined_context_matches_collide_under_the_refined_table():
    """The re-implemented snapping, given `REFINED_TABLE`, returns `Decision.context_refined` on nine raw amounts."""
    dec = _turn_decisions([9, 11, 13, 14, 16, 24, 34, 37, 120])
    for d in dec.values():
        assert M.refined_context(d, collide.REFINED_TABLE) == d.context_refined


def test_refined_context_under_e1_literal():
    """14 BB snaps to 15 and 16 BB to 17 under E1 (relative distance); the other tokens are those of the line."""
    dec = _turn_decisions([14, 16])
    assert M.refined_context(dec[14.0], M.E1_TABLE) == ("BB", (("r_10x", "c"), ("x", "x"), ("x", "b_15x")))
    assert M.refined_context(dec[16.0], M.E1_TABLE) == ("BB", (("r_10x", "c"), ("x", "x"), ("x", "b_17x")))


def test_share_removed_by_x2_uses_e1_not_the_refined_table():
    """Pairs and contributions: (14, 16) -> 6, (14.5, 15.5) -> 2, (13, 14) -> 4. E1 separates (14, 16) [15 / 17] and (13, 14)
    [12 / 15] but not (14.5, 15.5): share = 10 / 12. The non-rounded `REFINED_TABLE` keeps 14 and 16 together (both 15) and
    gives 4 / 12. Mutation: `REFINED_TABLE` used in place of E1."""
    d = _turn_decisions([13, 14, 14.5, 15.5, 16])
    pairs = [(d[14.0], d[16.0], 6.0), (d[14.5], d[15.5], 2.0), (d[13.0], d[14.0], 4.0)]
    assert M.share_removed_by_x2(pairs) == pytest.approx(10 / 12)
    assert M.share_removed_by_x2(pairs, collide.REFINED_TABLE) == pytest.approx(4 / 12)
    assert M.share_removed_by_x2([], ) == 0.0
