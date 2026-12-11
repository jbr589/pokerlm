"""D5 additions of the implementation phase (new file: the judges are never edited). Stack rule of a capped bet checked against
`collide._walk`, the sorted-cumulative showdown against brute force on four boards, a toy TURN tree against an enumeration of the
river cards, the token projection of a decision node, and (when the pinned solver is present) the recomputed exploitability of a real
synthetic tree against the one the solver logs."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pytest

from pokerlm.benchhu import collide
from pokerlm.betenc.d5 import evaluator as EV
from pokerlm.betenc.d5 import trees
from pokerlm.distill import solver_io as S
from pokerlm.table.showdown import determine_winner

TURN = ["2c", "7d", "9h", "Ks"]


def _decisions(bets, stack=200):
    rows = [{"text": (f"[NLH] [CASH] [{stack}BB] [HU] [HERO] SB Ah Kd [PREFLOP] r 10 x c [FLOP] 2c 7d 9h x x [TURN] Ks x b "
                      f"{bet:g} x f"), "src": f"m{i}fwd.phhs", "hand_id": f"h{i}", "seat": 0} for i, bet in enumerate(bets)]
    collected = collide.collect(rows)
    steps = {}
    for row in rows:
        parsed = collide.parse_line(row["text"])
        steps[row["hand_id"]] = list(collide._walk(parsed[0], parsed[1]))[-1]
    decisions = {d.key[1]: d for d in collected.decisions["S2"].values()}
    return decisions, steps


@pytest.mark.parametrize("bet", [14.0, 14.5, 95.0, 190.0, 191.5, 250.0, 500.0, 1234.0])
def test_paid_bet_rule_matches_the_walk_of_collide(bet):
    """`p = cote x pot / (1 - 2 cote)` recovers the bet really paid (`to_call` of `_walk`), capped by the stack included; the stack
    behind at the root is `tapis + p` = the 190 BB left after the preflop pot of 20 BB. Mutation: `Decision.amount` used as the bet."""
    decisions, steps = _decisions([bet])
    (d,), (step,) = decisions.values(), steps.values()
    assert trees.paid_bet_bb(d) == pytest.approx(round(step["to_call"], 2), abs=1e-9)
    spec = trees.tree_spec(d)
    assert spec.stack_bb == pytest.approx(190.0) and spec.pot_bb == pytest.approx(d.pot) and spec.bettor == "ip"
    assert spec.bet_bb == pytest.approx(min(bet, 190.0)) and spec.capped is (bet >= 190.0)


def test_capped_bet_is_not_the_raw_amount():
    decisions, _ = _decisions([500.0])
    (d,) = decisions.values()
    assert d.amount == 500.0 and trees.paid_bet_bb(d) == pytest.approx(190.0)


def test_action_tokens_of_a_decision_node():
    """`FOLD`, `CALL`, a 100 % raise and the all-in project on `f`, `c`, `r_..`, `a` (the closed vocabulary)."""
    spec = trees.TreeSpec("turn", 40.0, 80.0, 13.37, "ip")
    tokens = trees.action_tokens(["FOLD", "CALL", "RAISE 5000.000000", "RAISE 8000.000000"], spec)
    assert tokens[0] == "f" and tokens[1] == "c" and tokens[2].startswith("r_") and tokens[3] == "a"


def _brute_sorted(board, rng_seed):
    hands = EV._Hands({c: 1.0 for c in __import__("pokerlm.distill.ranges", fromlist=["x"]).all_combos()}, board)
    rnd = random.Random(rng_seed)
    sub = rnd.sample(range(len(hands)), 150)
    a = [[hands.combos[i][:2], hands.combos[i][2:]] for i in sub[:75]]
    b = [[hands.combos[i][:2], hands.combos[i][2:]] for i in sub[75:]]
    return a, b


@pytest.mark.parametrize("board", [["2c", "7d", "9h", "Ks", "3d"], ["As", "Ks", "Qs", "Js", "Ts"], ["2c", "2d", "2h", "9s", "9c"], ["Ah", "7h", "7d", "7c", "2s"]])
def test_sorted_cumulative_showdown_equals_brute_force(board):
    """`_Struct.value(r)[h] = sum_{o compatible} r[o] sign(s_h - s_o)` by sorted ranking and cumulative sums with card removal equals the sum
    of `determine_winner` over every compatible pair (four boards, including a royal board and quads on the board). Mutation: no card
    removal (the shared-card terms stay in the sum)."""
    a, b = _brute_sorted(board, 5)
    ranges = {"".join(h): 1.0 for h in a}, {"".join(h): 1.0 for h in b}
    ev = EV._Eval(board, 10.0, 10.0, ranges[0], ranges[1])
    r = np.random.default_rng(3).uniform(0.1, 1.0, len(ev.h[S.OOP]))
    got = ev.show(tuple(board))[S.IP].value(r)
    for i, combo in enumerate(ev.h[S.IP].combos):
        hand, want = [combo[:2], combo[2:]], 0.0
        for j, other in enumerate(ev.h[S.OOP].combos):
            o = [other[:2], other[2:]]
            if not EV.compatible(hand, o):
                continue
            winner = determine_winner(hand, o, board)
            want += r[j] * {0: 1, 1: -1, None: 0}[winner]
        assert got[i] == pytest.approx(want, abs=1e-9)


def test_toy_turn_tree_equals_an_enumeration_of_the_river_cards():
    """Turn root (4 cards), the call ends the street and the river is dealt without a decision (an all-in-like chance with no subtree): `Q_call` is the
    mean over the 44 river cards of the net gain, enumerated by `determine_winner`. Mutation: a card average over the blocked cards."""
    hero, value, bluff = S.canon_combo("KhQh"), S.canon_combo("AdAc"), S.canon_combo("6c5c")

    def blk(rows):
        combos = list(rows)
        return S.StrategyBlock(combos, np.array([rows[c] for c in combos], dtype=float))

    def node(player, actions, rows, children=None):
        return {"node_type": "action_node", "player": player, "actions": actions,
                "strategy": {"actions": actions, "strategy": blk(rows)}, "childrens": children or {}}

    resp = node(S.OOP, ["FOLD", "CALL"], {hero: [0.0, 1.0]})
    ip = node(S.IP, ["CHECK", "BET 100"], {value: [0.0, 1.0], bluff: [0.0, 1.0]}, {"BET 100": resp})
    dump = node(S.OOP, ["CHECK"], {hero: [1.0]}, {"CHECK": ip})
    (rec,) = EV.evaluate_nodes(dump, board=TURN, pot_bb=1.0, stack_bb=10.0, range_ip={value: 0.6, bluff: 0.4}, range_oop={hero: 1.0})
    want = 0.0
    for combo, weight in ((value, 0.6), (bluff, 0.4)):
        cards = [c for c in EV.DECK if c not in TURN + [hero[:2], hero[2:], combo[:2], combo[2:]]]
        assert len(cards) == 44
        gains = []
        for c in cards:
            winner = determine_winner([hero[:2], hero[2:]], [combo[:2], combo[2:]], TURN + [c])
            gains.append({0: 2.0, 1: -1.0, None: 0.5}[winner])
        want += weight * sum(gains) / len(gains)
    assert rec.value("CALL") == pytest.approx(want)
    assert rec.value("FOLD") == 0.0


SOLVER = Path(os.environ.get("POKERLM_BETENC_SOLVER", "/nonexistent"))


@pytest.mark.skipif(not SOLVER.is_file(), reason="set POKERLM_BETENC_SOLVER to the pinned console solver to run the real-tree check")
def test_recomputed_exploitability_matches_the_log_of_a_real_river_tree(tmp_path):
    """The validity witness of DC4 on the synthetic smoke river tree (uniform ranges, no tree of the population): the recomputed
    exploitability is within `EXPLOITABILITY_GAP_MAX_PCT` of the one the solver logs."""
    from pokerlm.betenc.d5 import config, smoke
    from pokerlm.betenc.d5.constants import EXPLOITABILITY_GAP_MAX_PCT
    from pokerlm.distill import ranges as R

    board = config.smoke_board("river")
    run = smoke.run_solver(SOLVER, SOLVER.parent / "TexasSolver" / "resources", tmp_path, config.smoke_config("river", threads=2, dump_file="dump.json"),
                           nice=10, timeout_s=120)
    dump = S.read_dump(run.dump)
    uniform = {c: 1.0 for c in R.all_combos() if c[:2] not in set(board) and c[2:] not in set(board)}
    got = EV.exploitability_pct(dump, board=board, pot_bb=40.0, stack_bb=80.0, range_ip=uniform, range_oop=uniform)
    assert abs(got - S.read_progress(run.log_text)["exploitability_pct"]) <= EXPLOITABILITY_GAP_MAX_PCT


def test_sizing_rule_is_pure_and_stops_under_a_tight_cap():
    """`census_pairs` follows `m_g = max(1, round(M n_g / sum n_g))`; the chosen sizes meet `MDE <= tau / 2` under the cap, a cap too tight
    gives `None` (never a raised cap), and `scope_of` closes the vocabulary of the scope."""
    from pokerlm.betenc.d5 import run, sizing

    assert sizing.census_pairs([300, 100, 1], 40) == [30, 10, 1]
    street = {s: {"n_g_cert": [200, 100, 50, 20], "sd_cert": 2.0, "sd_samp": 3.0, "N_S": 100, "T_r": 2000} for s in ("turn", "river")}
    f = {"turn": 0.96, "river": 0.69}
    got = sizing.choose(street, f, cap_pairs=2000)
    assert got is not None and got["mde"] <= 2.5 and got["pairs"] <= 2000
    assert sizing.choose(street, f, cap_pairs=20) is None
    assert run.scope_of({"turn": True, "river": True}) == "turn+river" and run.scope_of({"turn": False, "river": True}) == "river-only"
    assert run.scope_of({"turn": False, "river": False}) is None
