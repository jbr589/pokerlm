"""Judge J1b of the solver-distillation experiment: the betting abstraction (bets {33, 67, 100 %},
raises {50, 100 %}) collides with no token of the vocabulary, on the exact tree of the three lines.

Written BEFORE the implementation: RED until `pokerlm.distill.abstraction` exists (each test imports
it inside its body). This file replays the collision calculation of the pre-registration
(`[abstraction]`), which is the test announced there as `tests/test_distill_abstraction`; the node
and action counts of the exact tree are PRINTED by the pre-registration and pinned HERE, under the
definition it states: "full tree by path, turn and river".

Definition of the exact tree (the one the literals below were computed with, by an enumeration
written independently of the implementation, and obtained again by an independent review)
-----------------------------------------------------------------------------------------
Root = the turn of a frozen line (`L1`: pot 20, stack ceiling 190; `L2`: 35, 182.5; `L3`: 60, 170).
At an OPEN node (the first actor, or the second after a check): check | bet 33 %, 67 %, 100 % of the
node pot | all-in; a bet that reaches the stack IS the all-in (one action). Facing a bet `b` (node
pot `N`, the bet included): fold | call | raise-to `b + f (N + b)` for f in {0.5, 1.0} | all-in; no
raise when the bettor is all-in; a raise that reaches the stack is the all-in. Facing the one
raise: fold | call only. A call that does not exhaust a stack closes the street, and the river
(open node, same actors) is entered from a turn node that ends the street (check-check or a call);
the river is the last street. Window: a node exists only with `20 <= pot <= 80` (the pot of the
`Engine.snapshot` convention, street bets included); a subtree above it is never entered.
Counts: "open" = nodes whose actor can open; "facing_bet", "facing_raise" as named; "actions" = the
actions of those nodes. A COLLISION is a node where two actions project to the same token;
"outside legal" counts tokens the engine would not offer at that node.

Interfaces chosen by this judge (the contract of phase 3, `abstraction` part)
-----------------------------------------------------------------------------
* constants `BET_FRACTIONS = (0.33, 0.67, 1.0)`, `RAISE_FRACTIONS = (0.5, 1.0)`, `WINDOW = (20.0, 80.0)`, the
  defaults of every function below that takes fractions;
* `line_root(line) -> (pot_bb, stack_bb)`: the root of `L1`, `L2`, `L3`;
* `raise_to(pot_bb, faced_bb, fraction, convention="snapshot") -> float` with `pot_bb` the node pot
  (the faced bet included): `"snapshot"`: `faced + f (pot + faced)`; `"token_to_amount"`:
  `faced + f (pot + 2 faced)`;
* `raise_tokens(pot_bb, faced_bb, fractions, convention="snapshot") -> [token]` through
  `sizing.amount_to_token` (never a re-implementation of the buckets);
* `raise_grid_collisions(fractions, convention="snapshot") -> (collisions, points)` on the 723-point
  grid (241 pots 20..80 step 0.25 x a faced bet of 33 / 67 / 100 % of the PRE-bet pot, so the node
  pot is `N` and the faced bet `b = f_b N / (1 + f_b)`); a point collides when two of the raises fall
  in the same bucket;
* `min_raise_ratio(fractions=(0.5, 1.0), convention="snapshot")`: the smallest ratio of the two
  raises on that grid; `max_cell_ratio()`: the largest upper / lower ratio of a bucket cell
  within the reachable range (the cell of `120x`: 150 / 96);
* `enumerate_tree(line, raise_fractions=(0.5, 1.0)) -> [TreeNode]`, a node having `path` (a tuple,
  unique per node, `()` for the root), `role` (`"opens"`, `"facing_bet"`, `"facing_raise"`),
  `street` (`"turn"` or `"river"`), `pot_bb`, `actions` (`[(kind, amount_bb | None)]`), `tokens` (the
  token of each action, aligned) and `legal` (the legal tokens of the engine at the node);
* `tree_summary(line, raise_fractions=(0.5, 1.0)) -> {"open_nodes", "facing_bet_nodes",
  "facing_raise_nodes", "actions", "collision_nodes", "outside_legal"}`.
"""

from __future__ import annotations

import re

import pytest

LINES = ("L1", "L2", "L3")
RETAINED = (0.5, 1.0)
REJECTED = (0.67, 1.0)
PER_LINE = {
    "L1": {"open_nodes": 20, "facing_bet_nodes": 36, "facing_raise_nodes": 12, "actions": 304},
    "L2": {"open_nodes": 8, "facing_bet_nodes": 16, "facing_raise_nodes": 0, "actions": 120},
    "L3": {"open_nodes": 4, "facing_bet_nodes": 4, "facing_raise_nodes": 0, "actions": 40},
}


def _abs():
    from pokerlm.distill import abstraction

    return abstraction


def test_j1b_retained_fractions_are_the_defaults():
    """The retained abstraction is what the module uses when nothing is passed: bets 33 / 67 /
    100 %, raises 50 / 100 %, window 20..80. M11 (raises {67, 100 %} as the default) fails here and
    on the default-argument calls of the tests below."""
    a = _abs()
    assert tuple(a.BET_FRACTIONS) == (0.33, 0.67, 1.0)
    assert tuple(a.RAISE_FRACTIONS) == RETAINED
    assert tuple(a.WINDOW) == (20.0, 80.0)
    assert a.tree_summary("L1")["collision_nodes"] == 0
    assert a.tree_summary("L1") == a.tree_summary("L1", RETAINED)
    assert a.min_raise_ratio() == pytest.approx(a.min_raise_ratio(RETAINED))
    assert [n.tokens for n in a.enumerate_tree("L2")] == [n.tokens for n in a.enumerate_tree("L2", RETAINED)]


def test_j1b_line_roots():
    """The three frozen roots: pot and stack ceiling of the turn (pre-registration `[universe]`)."""
    a = _abs()
    assert a.line_root("L1") == pytest.approx((20.0, 190.0))
    assert a.line_root("L2") == pytest.approx((35.0, 182.5))
    assert a.line_root("L3") == pytest.approx((60.0, 170.0))


def test_j1b_raise_grid_collisions_per_convention():
    """723 points. Raises {67, 100 %}: 141 collisions under the retained (snapshot) convention and
    105 under `token_to_amount_bb`; raises {50, 100 %}: 0 under both. M11 (raises {67, 100 %} in
    the abstraction) fails the retained rows; a convention mixed up fails the 141 / 105 pair."""
    a = _abs()
    assert a.raise_grid_collisions(REJECTED, "snapshot") == (141, 723)
    assert a.raise_grid_collisions(REJECTED, "token_to_amount") == (105, 723)
    assert a.raise_grid_collisions(RETAINED, "snapshot") == (0, 723)
    assert a.raise_grid_collisions(RETAINED, "token_to_amount") == (0, 723)


def test_j1b_minimal_ratio_of_the_two_raises_exceeds_the_widest_cell():
    """The ratio of the two retained raises is at least 1.60, above the widest bucket cell
    (1.5625, the cell of `120x`): two raises never share a bucket. The rejected pair falls below."""
    a = _abs()
    assert a.max_cell_ratio() == pytest.approx(1.5625, abs=1e-9)
    assert a.min_raise_ratio(RETAINED) == pytest.approx(1.60, abs=0.005)
    assert a.min_raise_ratio(RETAINED) > a.max_cell_ratio()
    assert a.min_raise_ratio(REJECTED) < a.max_cell_ratio()


def test_j1b_worked_example_node_pot_22_25_facing_33_percent():
    """Node pot 22.25 facing 33 % of the pre-bet pot (a faced bet of 5.5207): raises 24.13 and
    33.29 for {67, 100 %} -> `30x`, `30x` (a collision); 19.41 and 33.29 for {50, 100 %} ->
    `20x`, `30x`. M2 (rounding up to the upper bucket) turns the 33.29 raise (closest bucket `30x`) into `r_40x`."""
    a = _abs()
    pot, faced = 22.25, 0.33 * 22.25 / 1.33
    assert faced == pytest.approx(5.5207, abs=1e-4)
    assert a.raise_to(pot, faced, 0.67) == pytest.approx(24.13, abs=0.005)
    assert a.raise_to(pot, faced, 1.0) == pytest.approx(33.29, abs=0.005)
    assert a.raise_to(pot, faced, 0.5) == pytest.approx(19.41, abs=0.005)
    assert a.raise_tokens(pot, faced, REJECTED) == ["r_30x", "r_30x"]
    assert a.raise_tokens(pot, faced, RETAINED) == ["r_20x", "r_30x"]
    # the other convention: faced + f (pot + 2 faced)
    assert a.raise_to(pot, faced, 1.0, "token_to_amount") == pytest.approx(5.5207 + 22.25 + 2 * 5.5207, abs=1e-3)


@pytest.mark.parametrize("line", LINES)
def test_j1b_exact_tree_counts_per_line(line):
    """Exact tree of the line under the retained abstraction: 0 collision, 0 token outside
    `legal`, and the node / action counts of the definition above, per line."""
    a = _abs()
    s = a.tree_summary(line, RETAINED)
    expected = PER_LINE[line]
    for key, value in expected.items():
        assert s[key] == value, key
    assert s["collision_nodes"] == 0
    assert s["outside_legal"] == 0


def test_j1b_exact_tree_totals_over_the_three_lines():
    """Over the three lines: 32 open nodes, 56 nodes facing a bet, 12 facing the raise and 464
    actions (also obtained by an independent review under the same definition). 0 collision and 0
    token outside `legal` on the whole tree. The retained raises are never an all-in in the window."""
    a = _abs()
    total = {k: 0 for k in ("open_nodes", "facing_bet_nodes", "facing_raise_nodes", "actions", "collision_nodes", "outside_legal")}
    for line in LINES:
        for key, value in a.tree_summary(line, RETAINED).items():
            total[key] += value
    assert total == {
        "open_nodes": 32,
        "facing_bet_nodes": 56,
        "facing_raise_nodes": 12,
        "actions": 464,
        "collision_nodes": 0,
        "outside_legal": 0,
    }
    # the counts printed for the record (the pre-registration asks the test to print them)
    print("exact tree:", total)


def test_j1b_rejected_raise_pair_collides_on_the_exact_tree():
    """With raises {67, 100 %} the same tree has 8 + 4 + 0 = 12 nodes where two actions share a
    token: the abstraction test is able to fail (M11), and the node counts do not move."""
    a = _abs()
    collisions = {line: a.tree_summary(line, REJECTED)["collision_nodes"] for line in LINES}
    assert collisions == {"L1": 8, "L2": 4, "L3": 0}
    for line in LINES:
        s = a.tree_summary(line, REJECTED)
        for key, value in PER_LINE[line].items():
            assert s[key] == value


@pytest.mark.parametrize("line", LINES)
def test_j1b_tree_nodes_are_unique_in_the_window_and_projected_without_p(line):
    """The tree is enumerated BY PATH (unique paths, one root with the empty path), every node is
    in the window `[20, 80]`, every token is a bucket token, `a`, `f`, `x` or `c`, and none is a
    pot-fraction (`_*p`) token."""
    a = _abs()
    nodes = a.enumerate_tree(line, RETAINED)
    assert len({n.path for n in nodes}) == len(nodes)
    assert [n.path for n in nodes].count(()) == 1
    assert all(20.0 - 1e-9 <= n.pot_bb <= 80.0 + 1e-9 for n in nodes)
    assert {n.street for n in nodes} == {"turn", "river"}
    assert {n.role for n in nodes} <= {"opens", "facing_bet", "facing_raise"}
    for n in nodes:
        assert len(n.tokens) == len(n.actions)
        for token in n.tokens:
            assert token in ("f", "x", "c", "a") or re.fullmatch(r"[br]_[0-9.]+x", token), token
        assert set(n.tokens) <= set(n.legal)
    assert max(n.pot_bb for n in nodes) <= 80.0 + 1e-9


def test_j1b_root_of_l1_actions_and_tokens():
    """The root of L1 (pot 20, stack 190): check, bets 6.6 / 13.4 / 20 and the all-in, tokens
    `x`, `b_7.5x`, `b_15x`, `b_20x`, `a`. A bet table that snapped to the FLOOR bucket (`b_5x`, `b_10x`)
fails here."""
    a = _abs()
    root = [n for n in a.enumerate_tree("L1", RETAINED) if n.path == ()][0]
    assert root.role == "opens" and root.street == "turn"
    assert root.pot_bb == pytest.approx(20.0)
    assert [kind for kind, _ in root.actions] == ["check", "bet", "bet", "bet", "allin"]
    assert [amount for _, amount in root.actions[1:4]] == pytest.approx([6.6, 13.4, 20.0])
    assert root.actions[4][1] == pytest.approx(190.0)
    assert root.tokens == ["x", "b_7.5x", "b_15x", "b_20x", "a"]


def test_j1b_the_window_keeps_the_last_node_below_80_and_drops_above():
    """On L3 (root pot 60) the 33 % bet gives a facing node of pot 79.8 (kept), the 67 % bet one of
    100.2 (outside the window: never a node). A window that stopped at 79 would lose it."""
    a = _abs()
    nodes = a.enumerate_tree("L3", RETAINED)
    pots = sorted({round(n.pot_bb, 2) for n in nodes})
    assert 79.8 in pots
    assert all(p <= 80.0 for p in pots)
    facing = [n for n in nodes if n.role == "facing_bet" and n.street == "turn"]
    assert len(facing) == 2  # after the first actor's bet and after check + bet of the second
    assert all(n.pot_bb == pytest.approx(79.8) for n in facing)


def _with_root(monkeypatch, line, pot, stack):
    from pokerlm.distill import abstraction

    monkeypatch.setitem(abstraction._ROOTS, line, (pot, stack))
    return abstraction


def test_j1b_a_node_at_a_pot_of_exactly_80_belongs_to_the_window(monkeypatch):
    """The window `[20, 80]` is closed at BOTH ends (`20 <= pot <= 80`). On a constructed root (pot 40,
    stack 190) a 100 % bet gives a facing node of pot exactly 80 (kept), a bet of 101 % one of 80.4
    (dropped); on a root of pot 80 the check-check opens the river at pot exactly 80. Mutation M11d
    (the upper bound excluded) loses the node at 80 in both cases."""
    a = _with_root(monkeypatch, "L1", 40.0, 190.0)
    at_80 = [n for n in a.enumerate_tree("L1", bet_fractions=(1.0,)) if n.path == ("b100",)]
    assert len(at_80) == 1 and at_80[0].role == "facing_bet" and at_80[0].pot_bb == 80.0
    beyond = {n.path for n in a.enumerate_tree("L1", bet_fractions=(1.01,))}
    assert ("b101",) not in beyond
    a = _with_root(monkeypatch, "L1", 80.0, 190.0)
    river = [n for n in a.enumerate_tree("L1", bet_fractions=(1.0,)) if n.path == ("x", "x")]
    assert len(river) == 1 and river[0].street == "river" and river[0].pot_bb == 80.0


def test_j1b_a_bet_or_a_raise_that_reaches_the_stack_is_the_all_in_only(monkeypatch):
    """Root pot 20 with a stack of exactly 20: the 100 % bet IS the all-in, so the root offers check,
    bets of 6.6 and 13.4, and the all-in (4 actions, no `b100` child); no raise of the facing nodes is
    offered (23.2 and 39.8 both exceed 20). With a stack of 30 the facing node of the 33 % bet keeps the
    50 % raise (23.2) and drops the 100 % raise (39.8 > 30). Mutation M11l (no dedup of the bets that
    reach the stack) adds a 100 % bet equal to the all-in."""
    a = _with_root(monkeypatch, "L1", 20.0, 20.0)
    nodes = {n.path: n for n in a.enumerate_tree("L1")}
    root = nodes[()]
    assert [kind for kind, _ in root.actions] == ["check", "bet", "bet", "allin"]
    assert [amount for _, amount in root.actions[1:3]] == pytest.approx([6.6, 13.4])
    assert root.actions[3][1] == 20.0
    assert ("b100",) not in nodes and ("a",) in nodes
    assert [kind for kind, _ in nodes[("b33",)].actions] == ["fold", "call", "allin"]
    a = _with_root(monkeypatch, "L1", 20.0, 30.0)
    facing = {n.path: n for n in a.enumerate_tree("L1")}[("b33",)]
    assert [kind for kind, _ in facing.actions] == ["fold", "call", "raise", "allin"]
    assert facing.actions[2][1] == pytest.approx(23.2)


def test_j1b_the_river_stack_is_the_ceiling_minus_what_the_calls_put_in():
    """A call closes the turn and opens the river with the stack REDUCED by the called amount: on L1
    (ceiling 190), after `b33` (6.6) and a call the river node has pot 33.2 and stack 183.4; after the
    33 % bet, the 50 % raise to 23.2 and a call, pot 66.4 and stack 166.8; after check-check the stack
    is still 190. Mutation M11n (a call that does not shrink the river stack) keeps 190."""
    a = _abs()
    river = {n.path: n for n in a.enumerate_tree("L1") if n.street == "river"}
    assert river[("b33", "c")].pot_bb == pytest.approx(33.2)
    assert river[("b33", "c")].stack_bb == pytest.approx(183.4)
    assert river[("b33", "r50", "c")].pot_bb == pytest.approx(66.4)
    assert river[("b33", "r50", "c")].stack_bb == pytest.approx(166.8)
    assert river[("x", "x")].stack_bb == 190.0
