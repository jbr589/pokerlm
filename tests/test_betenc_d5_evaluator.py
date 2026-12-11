"""Judge DJ6 (D5, evaluator) of `pokerlm.betenc.d5.evaluator` (contract DC4). The dump holds no EV: the evaluator
recomputes the values of the solved profile (no patch of the solver).

CONVENTION OF `Q` (A6). For a decision node `t`: `R_t(h)` = OWN reach of the responder with hand `h` (range weight x its own
earlier action probabilities, e.g. its check), `r_t(o)` = reach of the bettor with `o`, `compat(h, o)` = no common card
(board included), `Z_t = sum_h sum_o R_t(h) r_t(o) compat(h, o)`. Then
`Q_t(a | h) = (1 / Z_t) sum_o r_t(o) compat(h, o) u_t(a, h, o)`, `u` = the net gain in BB from the node under the SOLVED
PROFILE (the strategies of the dump of both players, not a best response), `Q(fold) = 0`, `w_t(h) = R_t(h)`, so that
`sum_h w_t(h) Q_t(a | h)` is the expected gain in BB PER REACHED DECISION of playing `a` with the whole range (it does not
depend on the scale of the ranges).

API pinned by these judges (module `pokerlm.betenc.d5.evaluator`):

- `counterfactual_q(R, r, compat, u) -> (Q, Z)`: numpy `R` (H,), `r` (O,), boolean `compat` (H, O), `u` = {action: (H, O)};
  `Q` = {action: (H,)};
- `batch_showdown(board, hands_a, hands_b) -> np.ndarray` of `+1` (a wins), `0` (split), `-1` (b wins), one per pair, in batch;
- `compatible(hand_a, hand_b, board=()) -> bool`; `average_over_cards(per_card, blocked) -> float` (mean over the cards
  not blocked: the river cards of a turn node);
- `evaluate_nodes(dump, *, board, pot_bb, stack_bb, range_ip, range_oop) -> [NodeRecord]`, one per node where the
  responder (OOP, the first to act on the street, who checked) faces a bet; `NodeRecord` has `actions` (the raw action
  strings), `w` ({combo: R}), `Q` ({action: {combo: float}}), `strategy` ({combo: [p, ...]}) and `value(action) =
  sum_h w Q`; `board` = the 5 cards of a river root;
- `exploitability_pct(dump, *, board, pot_bb, stack_bb, range_ip, range_oop)` = `(BR_0 + BR_1) / 2 / pot x 100` in the
  ZERO-SUM convention (each player starts with half of the pot committed; payoffs are net of that half).

Mutations these judges must catch: the sense of the showdown reversed, the adverse reach ignored, `Z_t` omitted, the profile
replaced by a best response, the card average not restricted to unblocked cards.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from pokerlm.betenc.d5 import evaluator as EV
from pokerlm.distill import solver_io as S
from pokerlm.table.showdown import determine_winner

BOARD = ["2c", "7d", "9h", "Ks", "3d"]
HERO, VALUE, BLUFF = S.canon_combo("KhQh"), S.canon_combo("AdAc"), S.canon_combo("6c5c")


def test_counterfactual_q_convention_on_a_non_uniform_range():
    """Responder `h0, h1` reach (0.8, 0.2); bettor `o0, o1` reach (0.5, 0.25); `h1` is blocked with `o1`. The call wins 2 against
    `o0`, loses 1 against `o1`. `Z = 0.8 x 0.75 + 0.2 x 0.5 = 0.7`; `Q(call | h0) = (0.5 x 2 - 0.25) / 0.7 = 0.75 / 0.7`,
    `Q(call | h1) = 1.0 / 0.7`; `sum_h w Q = (0.6 + 0.2) / 0.7 = 0.8 / 0.7`. Mutations: adverse reach ignored (`Q(h0)` = 0.5),
    `Z` omitted (`Q(h0)` = 0.75), blocked pair counted."""
    R, r = np.array([0.8, 0.2]), np.array([0.5, 0.25])
    compat = np.array([[True, True], [True, False]])
    u = {"call": np.array([[2.0, -1.0], [2.0, 99.0]]), "fold": np.zeros((2, 2))}
    Q, Z = EV.counterfactual_q(R, r, compat, u)
    assert Z == pytest.approx(0.7)
    assert Q["call"] == pytest.approx([0.75 / 0.7, 1.0 / 0.7])
    assert Q["fold"] == pytest.approx([0.0, 0.0])
    assert float((R * Q["call"]).sum()) == pytest.approx(0.8 / 0.7)


def test_showdown_batch_matches_determine_winner_on_300_random_deals():
    """`batch_showdown` agrees with the scalar `determine_winner` (0 = the first hand wins, 1 = the second, None = split) on 300
    random deals. Mutation: the sense of the evaluator classes reversed (the best hand is the SMALLER class)."""
    rng, deck = random.Random(11), [r + s for r in "23456789TJQKA" for s in "cdhs"]
    deals = [rng.sample(deck, 9) for _ in range(300)]
    a = [d[:2] for d in deals]
    b = [d[2:4] for d in deals]
    boards = [d[4:] for d in deals]
    got = [int(EV.batch_showdown(bd, [x], [y])[0]) for bd, x, y in zip(boards, a, b)]
    want = [{0: 1, 1: -1, None: 0}[determine_winner(x, y, bd)] for x, y, bd in zip(a, b, boards)]
    assert got == want and {1, 0, -1} <= set(got)
    many = EV.batch_showdown(boards[0], a[:50], b[:50])  # one board, many pairs, in one call
    assert [int(v) for v in many] == [{0: 1, 1: -1, None: 0}[determine_winner(x, y, boards[0])] for x, y in zip(a[:50], b[:50])]


def test_showdown_literals():
    """Pair of kings beats nothing-but-king-high, loses to aces; a royal board splits."""
    assert list(EV.batch_showdown(BOARD, [["Kh", "Qh"]], [[ "6c", "5c"]])) == [1]
    assert list(EV.batch_showdown(BOARD, [["Kh", "Qh"]], [["Ad", "Ac"]])) == [-1]
    assert list(EV.batch_showdown(["As", "Ks", "Qs", "Js", "Ts"], [["2c", "3d"]], [["4c", "5d"]])) == [0]


def test_blocking_and_river_average():
    """Cards blocked by the other hand or by the board; the river average is over the unblocked cards only."""
    assert EV.compatible(["Ah", "Kd"], ["Qc", "Qs"]) is True
    assert EV.compatible(["Ah", "Kd"], ["Kd", "Qs"]) is False
    assert EV.compatible(["Ah", "Kd"], ["Qc", "Qs"], ["Qs", "2c", "3c", "4c"]) is False
    assert EV.average_over_cards({"Ac": 1.0, "Ad": 2.0, "Ah": 3.0, "As": 6.0}, {"Ad"}) == pytest.approx(10.0 / 3.0)


def _block(rows):
    combos = list(rows)
    return S.StrategyBlock(combos, np.array([rows[c] for c in combos], dtype=float))


def _node(player, actions, rows, children=None):
    return {"node_type": "action_node", "player": player, "actions": actions,
            "strategy": {"actions": actions, "strategy": _block(rows)}, "childrens": children or {}}


def _toy(bet=100, raise_child=None, ip_rows=None, oop_resp=None):
    """OOP (one bluff-catcher) checks; IP bets `bet` centi-BB with every hand; OOP faces the bet. Pot 1 BB."""
    actions = ["FOLD", "CALL"] + (["RAISE 300"] if raise_child else [])
    resp_rows = oop_resp or {HERO: [0.0, 1.0] + ([0.0] if raise_child else [])}
    resp = _node(S.OOP, actions, resp_rows, {"RAISE 300": raise_child} if raise_child else None)
    ip = _node(S.IP, ["CHECK", f"BET {bet}"], ip_rows or {VALUE: [0.0, 1.0], BLUFF: [0.0, 1.0]}, {f"BET {bet}": resp})
    return _node(S.OOP, ["CHECK"], {HERO: [1.0]}, {"CHECK": ip})


def _eval(dump, ip_range=None):
    return EV.evaluate_nodes(dump, board=BOARD, pot_bb=1.0, stack_bb=10.0, range_ip=ip_range or {VALUE: 0.6, BLUFF: 0.4},
                             range_oop={HERO: 1.0})


def test_toy_game_known_solution_call_and_fold():
    """Pot 1, the bettor's range holds a share `beta = 0.4` of bluffs and bets `b` always. `Q_call = beta (1 + b) - (1 -
    beta) b`: `b = 1` -> `0.4 x 2 - 0.6 = 0.2`; `b = 3` -> `0.4 x 4 - 0.6 x 3 = -0.2`; `Q_fold = 0`. Mutations: the showdown
    reversed (`-0.2` and `+0.2`), the bettor's reach ignored (`0.5 x 2 - 0.5 = 0.5`)."""
    (node,) = _eval(_toy(100))
    assert node.value("CALL") == pytest.approx(0.2) and node.value("FOLD") == pytest.approx(0.0)
    (node3,) = _eval(_toy(300))
    assert node3.value("CALL") == pytest.approx(-0.2)
    assert node.w[HERO] == pytest.approx(1.0) and node.Q["CALL"][HERO] == pytest.approx(0.2)


def test_toy_value_does_not_depend_on_the_scale_of_the_ranges():
    """`sum_h w Q` is per reached decision: scaling both ranges changes `w` and `Z`, not the value."""
    big = EV.evaluate_nodes(_toy(100), board=BOARD, pot_bb=1.0, stack_bb=10.0, range_ip={VALUE: 6.0, BLUFF: 4.0},
                            range_oop={HERO: 3.0})
    assert big[0].value("CALL") == pytest.approx(0.2)


def test_toy_with_a_raise_uses_the_solved_profile_below():
    """The raise to 3 BB is met by the value hand (calls, the raiser loses 3) and abandoned by the bluff (folds, the raiser wins
    1 + 1): `Q_raise = 0.6 x (-3) + 0.4 x 2 = -1.0`. Mutation: a best response below the raise instead of the profile."""
    child = _node(S.IP, ["FOLD", "CALL"], {VALUE: [0.0, 1.0], BLUFF: [1.0, 0.0]})
    (node,) = _eval(_toy(100, raise_child=child))
    assert node.value("RAISE 300") == pytest.approx(-1.0)
    assert node.value("CALL") == pytest.approx(0.2)
    half = _node(S.IP, ["FOLD", "CALL"], {VALUE: [0.5, 0.5], BLUFF: [1.0, 0.0]})
    (node2,) = _eval(_toy(100, raise_child=half))
    assert node2.value("RAISE 300") == pytest.approx(0.6 * (0.5 * -3 + 0.5 * 2) + 0.4 * 2)


def test_exploitability_zero_at_the_equilibrium():
    """Value hands bet, bluffs bet half the time (`beta = 1/3`, so the call is indifferent), the catcher calls half the time:
    both best responses are worth `-0.25` / `+0.25`, the sum is 0."""
    dump = _toy(100, ip_rows={VALUE: [0.0, 1.0], BLUFF: [0.5, 0.5]}, oop_resp={HERO: [0.5, 0.5]})
    got = EV.exploitability_pct(dump, board=BOARD, pot_bb=1.0, stack_bb=10.0, range_ip={VALUE: 0.5, BLUFF: 0.5},
                                range_oop={HERO: 1.0})
    assert got == pytest.approx(0.0, abs=1e-9)


def test_exploitability_of_a_non_optimal_strategy_is_the_literal_value():
    """The catcher always calls: the bettor's best response gains `0.5` (bets the value, checks the bluffs), the catcher's best
    response still earns `-0.25`: `(-0.25 + 0.5) / 2 = 0.125` BB = 12.5 % of the pot. Mutation: a one-sided best response."""
    dump = _toy(100, ip_rows={VALUE: [0.0, 1.0], BLUFF: [0.5, 0.5]}, oop_resp={HERO: [0.0, 1.0]})
    got = EV.exploitability_pct(dump, board=BOARD, pot_bb=1.0, stack_bb=10.0, range_ip={VALUE: 0.5, BLUFF: 0.5},
                                range_oop={HERO: 1.0})
    assert got == pytest.approx(12.5)
