"""Judge of `report` (session 4.B): the detailed numeric summary of the main read, from synthetic results and records (no tree, no solver).

The report applies the written rules and changes none. Mutations it must catch (proved on a copy of the tree, never in place): the policy gap
read on the wrong pair of trees (A against A), the coarse grain merged with the fine one, the identical pairs or the extreme role counted in the
policy gap, a record loaded under another tree id, the convergence counted over the wrong role.
"""

from __future__ import annotations

import math

import pytest

from pokerlm.betenc.d5 import report, trees


def _record(strategy_fold: float):
    return {"actions": ["FOLD", "CALL"], "w": {"AhAd": 1.0}, "Q": {"FOLD": {"AhAd": 0.0}, "CALL": {"AhAd": 1.0}},
            "strategy": {"AhAd": [strategy_fold, 1.0 - strategy_fold]}}


SPEC = trees.TreeSpec(street="turn", pot_bb=20.0, stack_bb=100.0, bet_bb=10.0, bettor="oop")


def _result(rid, role="main", identical=False, **extra):
    return {"id": rid, "role": role, "identical": identical, **extra}


def test_policy_gap_is_the_jensen_shannon_of_the_two_trees_of_the_pair_and_skips_other_roles():
    """A folds always, B calls always: JS = ln 2 nats at both grains; A against itself would be 0. The identical pair, the extreme and the
    witness roles carry no gap. Mutation: A read twice (gap 0), the identical pair or the extreme read (a key missing in `load`)."""
    records = {"1|main|0|A": _record(1.0), "1|main|0|B": _record(0.0), "2|main|0|A": _record(0.5), "2|main|0|B": _record(0.5)}
    results = {r["id"]: r for r in (_result("1|main|0"), _result("2|main|0"), _result("3|main|0", identical=True), _result("4|extreme|0", role="extreme"))}
    specs = {"1|main|0": (SPEC, SPEC), "2|main|0": (SPEC, SPEC)}
    gaps = report.policy_gaps(results, specs, records.__getitem__)
    assert set(gaps) == {"1|main|0", "2|main|0"}
    assert math.isclose(gaps["1|main|0"]["fine"], math.log(2), rel_tol=1e-12) and math.isclose(gaps["1|main|0"]["coarse"], math.log(2), rel_tol=1e-12)
    assert gaps["2|main|0"] == {"fine": 0.0, "coarse": 0.0}


def test_convergence_counts_each_role_apart_and_the_total():
    """Every tree of every role is counted once under its role and once in `all`. Mutation: the roles merged, a role dropped from `all`."""
    ok = {"recomputed": 0.4, "logged": 0.4, "accuracy": True, "unconverged": False, "amount_gap_bb": 0.01}
    capped = {"recomputed": 0.9, "logged": 1.4, "accuracy": False, "unconverged": True, "amount_gap_bb": 0.0}
    results = {r["id"]: r for r in (_result("a", exploit=[ok, ok]), _result("b", role="witness", exploit=[ok, capped]))}
    doc = report._convergence(results)
    assert doc["main"]["trees"] == 2 and doc["main"]["unconverged"] == 0 and doc["main"]["stopped_by_accuracy"] == 2
    assert doc["witness"]["trees"] == 2 and doc["witness"]["unconverged"] == 1 and doc["witness"]["stopped_by_accuracy"] == 1
    assert doc["all"] == {"trees": 4, "unconverged": 1, "max_amount_gap_bb": 0.01}


def test_load_record_reads_the_file_named_by_the_tree_id(tmp_path):
    """The record of a tree is the gzip written by `trees.save_record` under the hash of its id. Mutation: another id hashed."""
    trees.save_record(tmp_path, "7|main|0|A", {"x": 1})
    assert report.load_record(tmp_path, "7|main|0|A")["x"] == 1 and report.load_record(tmp_path, "7|main|0|A")["id"] == "7|main|0|A"


def _turn_decisions(bets):
    from pokerlm.benchhu import collide

    rows = [{"text": ("[NLH] [CASH] [200BB] [HU] [HERO] SB Ah Kd [PREFLOP] r 10 x c [FLOP] 2c 7d 9h x x [TURN] Ks x b "
                      f"{bet:g} x f"), "src": f"m{i}fwd.phhs", "hand_id": f"h{i}", "seat": 0} for i, bet in enumerate(bets)]
    return {d.amount: d for d in collide.collect(rows).decisions["S2"].values()}


def test_shares_by_estimator_mass_differ_from_the_n_g_weighting_and_equal_the_hand_values():
    """Group 1 (`n_g` 10) holds one pair P1, group 2 (`n_g` 10) holds two pairs P2, P3; both groups are census groups, so a pair weighs `n_g / k`:
    P1 = 10, P2 = P3 = 5 (the `n_g` weighting would give 10 each). Costs 2, 1, 1 -> contributions `cost x mass` = 20, 5, 5 (total 30; by `cost x n_g`:
    20, 10, 10, total 40). P1 = (14, 16) BB is separated by E1 (15 / 17) not by the refined table, P2 = (14.5, 15.5) by neither, P3 = (13, 14) by both.
    E1 = (20 + 5) / 30 = 5/6 (n_g: 30/40), REFINED_TABLE = 5/30 = 1/6 (n_g: 10/40). P1 carries the stack difference (>= 20): 20/30 = 2/3 (n_g: 1/2);
    P3 the pot-odds difference (>= 0.02): 1/6 (n_g: 1/4); P2 the raise mask: 1/6 (n_g: 1/4). Mutation: weighting by `n_g` instead of the mass."""
    from types import SimpleNamespace

    from pokerlm.betenc.d5 import population

    d = _turn_decisions([13, 14, 14.5, 15.5, 16])
    pairs = {"1|main|0": (d[14.0], d[16.0]), "2|main|0": (d[14.5], d[15.5]), "2|main|1": (d[13.0], d[14.0])}
    pop = SimpleNamespace(groups=[population.Group(1, "turn", 10, ()), population.Group(2, "turn", 10, ())],
                          decisions={x.key: x for ab in pairs.values() for x in ab})
    plan = {rid: {"a": list(a.key), "b": list(b.key)} for rid, (a, b) in pairs.items()}
    extra = {"1|main|0": (1, 2.0, 25.0, 0.0, False), "2|main|0": (2, 1.0, 0.0, 0.0, True), "2|main|1": (2, 1.0, 0.0, 0.05, False)}
    results = {rid: _result(rid, gid=g, street="turn", cost_floor=c, n_g=10, d_tapis=t, d_cote=o, d_mask=m) for rid, (g, c, t, o, m) in extra.items()}
    got = report.mass_weighted_shares(pop, results, plan)
    assert got["E1"] == pytest.approx(5 / 6) and got["REFINED_TABLE"] == pytest.approx(1 / 6)
    assert got["breakdown"] == {"stack_ge_20": pytest.approx(2 / 3), "cote_ge_0.02": pytest.approx(1 / 6), "mask": pytest.approx(1 / 6)}
    # the descriptive block of `decision.json` (weights `cost x n_g`) is a different number: 3/4 for E1
    old = report.x2_comparison(pop, results, plan)
    assert old["E1"] == pytest.approx(30 / 40) and old["REFINED_TABLE"] == pytest.approx(10 / 40) and old["by_estimator_mass"] == got


def test_jsd_sums_in_sorted_token_order_whatever_the_string_hash():
    """`metrics.jsd` walks `sorted(set(p) | set(q))`, so the float sum (hence `report.json`) does not depend on the string hash seed. The tokens below are a
    `str` subclass whose hash puts them in the REVERSE order `f ... a` in a set; the same six values summed in that order give 0.04024547889279018,
    in the sorted order `a ... f` 0.040245478892790176 (they differ in the last bit). The result is compared to the byte, not with a tolerance.
    Mutation: `sorted(...)` removed (the set order, here reversed, is walked)."""
    from pokerlm.betenc.d5 import metrics

    slot = {name: 7 - i for i, name in enumerate("abcdef")}

    class Token(str):
        def __hash__(self):
            return slot[str(self)]

    p = dict(zip("abcdef", (0.18, 0.155, 0.13, 0.205, 0.28, 0.05)))
    q = dict(zip("abcdef", (0.069, 0.19, 0.046, 0.259, 0.278, 0.157)))
    tp, tq = {Token(k): v for k, v in p.items()}, {Token(k): v for k, v in q.items()}
    assert [str(t) for t in set(tp) | set(tq)] == list("fedcba")  # the premise: the set order is the reverse of the sorted one
    assert metrics.jsd(tp, tq) == 0.040245478892790176
    assert metrics.jsd(tq, tp) == 0.040245478892790176  # symmetric, and the dict insertion order is irrelevant too
