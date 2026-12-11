"""Judges BJ4 (lots, clusters, bootstrap, enumeration of `D`, replay accessor), BJ5 (false improvement) and BJ11
(reserved roots) of `pokerlm.benchhu.lots` and `pokerlm.benchhu.replay`.

Contract BC5. `R` (representative): the unit is the DEAL, both orientations in the same cluster. `D` (diagnostic,
enumerated): the unit is the ROOT (history x hand class); the permutations of the four suits of a root share a
cluster. `S` (solver): the unit is the board class, the three lines of a tree share a cluster. The bootstrap is by
cluster, never by item, through `pokerlm.weightedit.metrics.cluster_ratio_samples`; aggregating two lots raises.
The strata of `D`: `premium` = {AA, KK, QQ, AKs, AKo} (34 combos), `weak` = the classes below the median of the
equity table against a random hand, `middle` = the rest; the three partition the 1 326 combos.

Reading rule of `D` (decision of 2026-12-09): hard non-inferiority on `premium` ALONE (`delta_continue = P_cand(continue)
- P_ref(continue)` per root, bootstrap CI per root, flag `premium_regression` when the lower bound is below -0.05);
`middle` and `weak` are descriptive: reported, never flagged.

API pinned by these judges (module `pokerlm.benchhu.lots`):

- `LOTS == ("R", "D", "S", "G")`; `LotMixError(ValueError)`; `aggregate(results)`: a mapping of lot name -> result;
  one lot is returned as is, two or more raise `LotMixError`, an unknown lot name raises `ValueError`;
- `grappe_r(row)`: the cluster of a journal line (equal for the two orientations of a seed, different across seeds);
  `grappe_d(cards)`: the cluster of a list of cards, invariant under any permutation of the four suits applied to
  the whole list (the order of the list is significant, hand first); `grappe_s((board_class, line))`: the board
  class;
- `cluster_bootstrap(values, clusters, *, n_boot=2000, seed=BENCH_BOOT)`: the cluster means (clusters in sorted
  order) weighted by their sizes go through `cluster_ratio_samples(means, sizes, n_boot, seed)`;
- `enumerate_strata(equity=None)` -> `{"premium": [...], "middle": [...], "weak": [...]}` lists of `(card, card)`
  tuples (`equity` defaults to `weightedit.oracle.load_table()`), deterministic order;
- `PREMIUM_MARGIN == -0.05`; `diag_verdict(roots, *, n_boot=2000)`: `roots` is a list of dicts `stratum`,
  `cluster`, `oracle` (`"fold"` or `"continue"`), `p_fold_ref`, `p_fold_cand`; result with `global_ref` and
  `global_cand` (the mixed score: the mean over ALL roots of the probability of the oracle class), `strata`
  (name -> dict with `n`, `delta_continue`, `ci_low`, `ci_high` and `flag`, `flag` being `None` for `middle` and
  `weak`) and `flags` (the list of raised flags);
- `flop_class(cards)`: canonical class of a 3-card flop under the 24 suit permutations; `select_roots(ranked_trees,
  tier_trees, forbidden_flops, n_max)`; `check_no_overlap(selected, ranked_trees, tier_trees, forbidden_flops)`;
  `OverlapError(ValueError)`; `MAX_ROOTS == 60`;
- `pokerlm.benchhu.replay.replay_row(row)` -> object with `net_bb` (the replayed `(net0, net1)`) and `decisions`;
  `iter_decisions(row)` yields one dict per logged action, read BEFORE the action is applied, with the keys `seat`,
  `token`, `street`, `legal` (list), `pot_bb`, `to_call_bb` (of the acting seat) and `cpn_view` (list); an illegal
  token or an out-of-turn seat raises `pokerlm.league.bench.ReplayError`; the module never uses the private helpers
  of `league/bench.py`.
"""

from __future__ import annotations

import inspect
import itertools

import numpy as np
import pytest

from pokerlm.benchhu import inventory, lots, replay
from pokerlm.benchhu.lots import (
    LotMixError, OverlapError, aggregate, check_no_overlap, cluster_bootstrap, diag_verdict, enumerate_strata,
    flop_class, grappe_d, grappe_r, grappe_s, select_roots,
)
from pokerlm.equity import canonical_hand_of
from pokerlm.league import bench
from pokerlm.league.agents import RandomLegalAgent
from pokerlm.league.match import play_duplicate
from pokerlm.table.engine import Engine
from pokerlm.weightedit import oracle
from pokerlm.weightedit.metrics import cluster_ratio_samples

SUITS = "hdcs"


def relabel(cards, perm):
    """The cards with the suits renamed by `perm` (a permutation of "hdcs")."""
    mapping = dict(zip(SUITS, perm))
    return [c[0] + mapping[c[1]] for c in cards]


# ══════════════════════════════════════════════════════════════════════════
# BJ4 - clusters
# ══════════════════════════════════════════════════════════════════════════


def test_bj4_the_two_orientations_of_a_deal_share_a_cluster():
    """BJ4. Mutation caught: a cluster per line (the two orientations treated as independent items, which halves
    the standard error), a cluster shared across seeds."""
    direct = {"seed": 71000, "orientation": "direct"}
    mirror = {"seed": 71000, "orientation": "mirror"}
    other = {"seed": 71001, "orientation": "direct"}
    assert grappe_r(direct) == grappe_r(mirror)
    assert grappe_r(direct) != grappe_r(other)


def test_bj4_the_suit_permutations_of_a_root_share_a_cluster():
    """BJ4. Mutation caught: a cluster per suit assignment (24 'independent' copies of the same root), or a cluster
    that forgets the board (two roots with the same hand and different boards merged). All 24 relabelings of the
    same hand and board give one cluster."""
    cards = ["Ah", "Kh", "2c", "7d", "9s"]
    clusters = {grappe_d(relabel(cards, perm)) for perm in itertools.permutations(SUITS)}
    assert len(clusters) == 1
    assert grappe_d(cards) != grappe_d(["Ah", "Kh", "2c", "7d", "9h"])
    assert grappe_d(cards) != grappe_d(["Ah", "Kd", "2c", "7d", "9s"])
    assert grappe_d(["Ah", "Kh", "2c"]) != grappe_d(["Ah", "Kh", "3c"])


def test_bj4_the_three_lines_of_a_tree_share_the_board_class():
    """BJ4. Mutation caught: a cluster per line (the three lines of a tree counted as three independent
    observations), a cluster shared across board classes."""
    assert grappe_s(("cls-0042", "L1")) == grappe_s(("cls-0042", "L2")) == grappe_s(("cls-0042", "L3"))
    assert grappe_s(("cls-0042", "L1")) != grappe_s(("cls-0043", "L1"))


# ══════════════════════════════════════════════════════════════════════════
# BJ4 - bootstrap by cluster, never by item
# ══════════════════════════════════════════════════════════════════════════


def test_bj4_the_bootstrap_resamples_clusters_not_items():
    """BJ4. Mutation caught: an item-level bootstrap (50 + 50 items would give a continuous spread around 0.5).
    Two clusters of 50 items, one at 1.0 and one at 0.0: every replicate is the mean of two cluster draws, so it is
    exactly 0.0, 0.5 or 1.0."""
    values = [1.0] * 50 + [0.0] * 50
    clusters = ["a"] * 50 + ["b"] * 50
    samples = cluster_bootstrap(values, clusters, n_boot=500, seed=1)
    assert set(np.unique(samples)) <= {0.0, 0.5, 1.0}
    assert set(np.unique(samples)) == {0.0, 0.5, 1.0}


def test_bj4_the_bootstrap_is_the_weightedit_function_with_the_written_seed():
    """BJ4. Mutation caught: a second implementation of the bootstrap, a seed other than `BENCH_BOOT` by default.
    Cluster means (1.0, 0.0) weighted by sizes (50, 50) give exactly `cluster_ratio_samples`."""
    values = [1.0] * 50 + [0.0] * 50
    clusters = ["a"] * 50 + ["b"] * 50
    expected = cluster_ratio_samples([1.0, 0.0], [50, 50], 300, inventory.BENCH_BOOT)
    assert np.array_equal(cluster_bootstrap(values, clusters, n_boot=300), expected)
    assert not np.array_equal(cluster_bootstrap(values, clusters, n_boot=300, seed=7), expected)


def test_bj4_unequal_clusters_are_weighted_by_their_size():
    """BJ4. Mutation caught: cluster means averaged without their weights. Clusters of 3 items at 1.0 and of 1 item
    at 0.0 give a replicate of 1.0 (a, a), 0.0 (b, b) or (3 * 1 + 0) / 4 = 0.75 (a, b); an unweighted mean of the
    cluster means would give 0.5."""
    samples = cluster_bootstrap([1.0, 1.0, 1.0, 0.0], ["a", "a", "a", "b"], n_boot=400, seed=3)
    assert set(np.unique(samples)) == {0.0, 0.75, 1.0}


# ══════════════════════════════════════════════════════════════════════════
# BJ4 - the lots are never aggregated
# ══════════════════════════════════════════════════════════════════════════


def test_bj4_aggregating_two_lots_raises_and_one_lot_passes():
    """BJ4. Mutation caught: a mean of two lots (the score that hides a regression), an unknown lot accepted."""
    assert lots.LOTS == ("R", "D", "S", "G")
    assert aggregate({"D": 0.5}) == 0.5
    with pytest.raises(LotMixError):
        aggregate({"R": 0.5, "D": 0.7})
    with pytest.raises(LotMixError):
        aggregate({"R": 1.0, "D": 1.0, "S": 1.0, "G": 1.0})
    with pytest.raises(ValueError):
        aggregate({"X": 0.5})
    assert issubclass(LotMixError, ValueError)


# ══════════════════════════════════════════════════════════════════════════
# BJ4 - the enumeration of D
# ══════════════════════════════════════════════════════════════════════════


def test_bj4_premium_is_exactly_34_combos_of_five_classes():
    """BJ4. Mutation caught: a premium stratum that includes JJ or AQs (a class too many), omits AKo (12 combos), or
    counts classes instead of combos. AA, KK, QQ: 6 each; AKs: 4; AKo: 12; total 34."""
    strata = enumerate_strata()
    premium = strata["premium"]
    assert len(premium) == 34
    assert {canonical_hand_of(*combo) for combo in premium} == {"AA", "KK", "QQ", "AKs", "AKo"}
    assert len(set(premium)) == 34


def test_bj4_the_three_strata_partition_the_1326_combos():
    """BJ4. Mutation caught: a combo in two strata, a combo in none, a stratum defined as the complement of the
    wrong set."""
    strata = enumerate_strata()
    assert set(strata) == {"premium", "middle", "weak"}
    everything = [frozenset(c) for s in strata.values() for c in s]
    assert len(everything) == 1326 == len(set(everything))
    deck = [r + s for r in "23456789TJQKA" for s in SUITS]
    assert set(everything) == {frozenset(pair) for pair in itertools.combinations(deck, 2)}


def test_bj4_weak_is_the_set_of_classes_strictly_below_the_median_equity():
    """BJ4. Mutation caught: a median taken over combos instead of classes, a threshold that includes the median
    class, a stratum built from another statistic. The expected classes are read from the committed equity table
    (equity against a random hand), independently of the code under test."""
    table = oracle.load_table()
    median = sorted(table.values())[len(table) // 2]
    expected = {hand for hand, eq in table.items() if eq < median}
    strata = enumerate_strata()
    assert {canonical_hand_of(*combo) for combo in strata["weak"]} == expected
    assert not {canonical_hand_of(*c) for c in strata["middle"]} & expected
    assert len(expected) == 84


def test_bj4_the_enumeration_is_deterministic_and_accepts_a_table():
    """BJ4. Mutation caught: an order that depends on a hash or a random draw; a table argument ignored (here a
    table that puts 72o above everything: it must leave `weak`)."""
    assert enumerate_strata() == enumerate_strata()
    table = dict(oracle.load_table())
    table["72o"] = 0.99
    weak = {canonical_hand_of(*c) for c in enumerate_strata(table)["weak"]}
    assert "72o" not in weak
    assert "72o" in {canonical_hand_of(*c) for c in enumerate_strata(table)["middle"]}


# ══════════════════════════════════════════════════════════════════════════
# BJ5 - the false improvement
# ══════════════════════════════════════════════════════════════════════════

#: oracle: premium and middle continue, weak folds. Sizes 34 / 592 / 700; P(fold) of the reference 0.00 / 0.04 / 0.10.
SIZES = {"premium": 34, "middle": 592, "weak": 700}
ORACLE = {"premium": "continue", "middle": "continue", "weak": "fold"}
FOLD_REF = {"premium": 0.00, "middle": 0.04, "weak": 0.10}


def roots_of(fold_cand: dict) -> list:
    return [
        {"stratum": s, "cluster": f"{s}-{i}", "oracle": ORACLE[s], "p_fold_ref": FOLD_REF[s], "p_fold_cand": fold_cand[s]}
        for s, n in SIZES.items() for i in range(n)
    ]


def test_bj5_the_blended_score_rises_while_premium_collapses():
    """BJ5. Mutation caught: a verdict read on the mixed score. The candidate that folds 35 percent of premium
    hands (instead of 0) raises the blended score of the oracle class from 0.5070 to 0.7333; only the premium
    flag tells the truth."""
    verdict = diag_verdict(roots_of({"premium": 0.35, "middle": 0.40, "weak": 0.85}))
    assert verdict.global_ref == pytest.approx(0.5070, abs=5e-5)
    assert verdict.global_cand == pytest.approx(0.7333, abs=5e-5)
    assert verdict.global_cand > verdict.global_ref
    assert verdict.flags == ["premium_regression"]
    premium = verdict.strata["premium"]
    assert premium["n"] == 34
    assert premium["delta_continue"] == pytest.approx(-0.35)
    assert premium["ci_high"] < -0.05 and premium["ci_low"] < -0.05
    assert premium["flag"] == "premium_regression"


def test_bj5_middle_and_weak_are_reported_without_a_flag():
    """BJ5. Mutation caught: a flag (or a margin) on `middle` or `weak`, whose labels come from the equity against a
    random hand and are not the truth of the game. Their deltas are in the report: -0.36 and -0.75, no flag."""
    verdict = diag_verdict(roots_of({"premium": 0.35, "middle": 0.40, "weak": 0.85}))
    for name, delta, n in (("middle", -0.36, 592), ("weak", -0.75, 700)):
        row = verdict.strata[name]
        assert row["n"] == n
        assert row["delta_continue"] == pytest.approx(delta)
        assert row["flag"] is None
    assert set(verdict.flags) == {"premium_regression"}


def test_bj5_a_candidate_that_keeps_premium_raises_no_flag():
    """BJ5. Mutation caught: the margin removed (any negative lower bound flagged): a premium continue rate of 0.97
    (delta -0.03, above -0.05) must stay quiet, even though the other strata move a lot."""
    quiet = diag_verdict(roots_of({"premium": 0.03, "middle": 0.40, "weak": 0.85}))
    assert quiet.flags == []
    assert quiet.strata["premium"]["flag"] is None
    assert quiet.strata["premium"]["delta_continue"] == pytest.approx(-0.03)
    assert lots.PREMIUM_MARGIN == -0.05


def test_bj5_the_margin_is_on_the_lower_bound_of_the_interval():
    """BJ5. Mutation caught: a comparison on the point estimate with the wrong bound or a strict/non-strict flip
    that hides a clear loss: delta -0.06 on every premium root flags; delta -0.04 does not."""
    assert diag_verdict(roots_of({"premium": 0.06, "middle": 0.04, "weak": 0.10})).flags == ["premium_regression"]
    assert diag_verdict(roots_of({"premium": 0.04, "middle": 0.04, "weak": 0.10})).flags == []


def test_bj5_an_improvement_everywhere_is_not_flagged():
    """BJ5. Mutation caught: a flag on the sign of the global change. A candidate that folds LESS than the
    reference on premium (negative p_fold cannot be: reference 0.20 -> candidate 0.00) raises delta_continue +0.20."""
    roots = roots_of({"premium": 0.00, "middle": 0.04, "weak": 0.10})
    for root in roots:
        if root["stratum"] == "premium":
            root["p_fold_ref"] = 0.20
    verdict = diag_verdict(roots)
    assert verdict.flags == []
    assert verdict.strata["premium"]["delta_continue"] == pytest.approx(0.20)


# ══════════════════════════════════════════════════════════════════════════
# BJ11 - the reserved roots (pure functions)
# ══════════════════════════════════════════════════════════════════════════

FLOPS = {
    "c1": ("Ah", "7d", "2c"),
    "c2": ("Kh", "7d", "2c"),
    "c3": ("Qs", "Jd", "9c"),
    "c4": ("Ts", "5d", "4c"),
    "c5": ("Ah", "7s", "2d"),  # a suit permutation of c1's flop
    "c6": ("9h", "8h", "3d"),
    "c7": ("6c", "6d", "2s"),
    "c8": ("Jh", "Jd", "Js"),
}
#: Rank order, best first. Minimum rank of each class: c4 0, c3 1, c7 5, c8 8, c6 11, c2 14, c1 17, c5 20.
RANKED = [
    ("c4", "L1"), ("c3", "L3"), ("c4", "L2"), ("c4", "L3"), ("c3", "L1"),
    ("c7", "L1"), ("c7", "L2"), ("c7", "L3"), ("c8", "L2"), ("c8", "L1"), ("c3", "L2"),
    ("c6", "L1"), ("c6", "L2"), ("c8", "L3"), ("c2", "L1"), ("c2", "L2"), ("c6", "L3"),
    ("c1", "L1"), ("c1", "L2"), ("c2", "L3"), ("c5", "L1"), ("c5", "L2"), ("c1", "L3"), ("c5", "L3"),
]
TREES = [(cls, line, FLOPS[cls]) for cls, line in RANKED]
TIER = {("c2", "L2")}
FORBIDDEN = {flop_class(FLOPS["c1"])}


def test_bj11_flop_class_is_invariant_under_the_24_suit_permutations_and_the_order():
    """BJ11. Mutation caught: a class that depends on the actual suits (24 copies of one flop), on the order of the
    cards, or that ignores the suit pattern (an ace-high rainbow flop merged with a two-tone one)."""
    base = flop_class(["Ah", "7d", "2c"])
    assert {flop_class(relabel(["Ah", "7d", "2c"], p)) for p in itertools.permutations(SUITS)} == {base}
    assert flop_class(["2c", "Ah", "7d"]) == base
    assert flop_class(["Ah", "7h", "2c"]) != base
    assert flop_class(["Ah", "7h", "2h"]) != flop_class(["Ah", "7h", "2c"])
    assert flop_class(["Ah", "7d", "3c"]) != base
    assert flop_class(["Kh", "7d", "2c"]) != base
    with pytest.raises(ValueError):
        flop_class(["Ah", "7d"])
    with pytest.raises(ValueError):
        flop_class(["Ah", "7d", "2c", "9s"])


def test_bj11_a_class_is_excluded_when_any_of_its_three_trees_is_in_a_tier():
    """BJ11. Mutation caught: an exclusion on the best tree only, or on the first line only (the minimum of the
    ranks, not a single tree). c2 has only L2 in the tier: it is out."""
    selected = select_roots(TREES, TIER, FORBIDDEN, 60)
    assert "c2" not in selected
    with_l1 = select_roots(TREES, {("c3", "L1")}, set(), 60)
    assert "c3" not in with_l1


def test_bj11_a_class_is_excluded_when_its_flop_is_forbidden_up_to_suit_permutation():
    """BJ11. Mutation caught: a flop filter on the exact cards (c5 has c1's flop under a suit permutation and
    must go with it)."""
    selected = select_roots(TREES, set(), FORBIDDEN, 60)
    assert "c1" not in selected and "c5" not in selected
    assert {"c2", "c3", "c4", "c6", "c7", "c8"} <= set(selected)


def test_bj11_the_selection_is_ordered_by_best_rank_and_capped():
    """BJ11. Mutation caught: an order by class id or by the rank of the first line, a cap ignored. Ordered by the
    minimum rank of the three trees: c4 (0), c3 (1), c7 (5), c8 (8), c6 (11)."""
    assert select_roots(TREES, TIER, FORBIDDEN, 60) == ["c4", "c3", "c7", "c8", "c6"]
    assert select_roots(TREES, TIER, FORBIDDEN, 3) == ["c4", "c3", "c7"]
    assert select_roots(TREES, TIER, FORBIDDEN, 0) == []


def test_bj11_the_selection_does_not_depend_on_the_container_of_the_sets():
    """BJ11. Mutation caught: an order that depends on set iteration. The tier and the forbidden flops are given as
    a frozenset, a set and a list: same result, repeated."""
    expected = select_roots(TREES, TIER, FORBIDDEN, 60)
    assert select_roots(TREES, frozenset(TIER), frozenset(FORBIDDEN), 60) == expected
    assert select_roots(TREES, list(TIER), list(FORBIDDEN), 60) == expected
    assert select_roots(TREES, TIER, FORBIDDEN, 60) == expected


def test_bj11_the_cap_is_60():
    """BJ11. Mutation caught: a cap that can be raised (the contract fixes 60 classes)."""
    assert lots.MAX_ROOTS == 60
    with pytest.raises(ValueError):
        select_roots(TREES, TIER, FORBIDDEN, 61)


def test_bj11_a_positive_overlap_raises():
    """BJ11. Mutation caught: a selection that is returned although it overlaps a tier or a forbidden flop (the
    reserved roots would no longer be reserved)."""
    check_no_overlap(["c3", "c4"], TREES, TIER, FORBIDDEN)
    with pytest.raises(OverlapError):
        check_no_overlap(["c2"], TREES, TIER, FORBIDDEN)
    with pytest.raises(OverlapError):
        check_no_overlap(["c4", "c5"], TREES, TIER, FORBIDDEN)
    assert issubclass(OverlapError, ValueError)


# ══════════════════════════════════════════════════════════════════════════
# BJ4 - the replay accessor
# ══════════════════════════════════════════════════════════════════════════


def journal_rows(n_pairs: int = 10):
    rows = []
    for seed in range(70000, 70000 + n_pairs):
        first, second = play_duplicate(seed, RandomLegalAgent(seed), RandomLegalAgent(seed + 1))
        for deal in (first, second):
            rows.append({
                "seed": deal.seed, "orientation": deal.orientation, "status": "ok", "model": "witness",
                "actions": [[e.seat, e.token] for e in deal.action_log],
                "net_bb_llm_seat0": deal.net_bb[0], "net_bb_llm_seat1": deal.net_bb[1],
            })
    return rows


def independent_states(row):
    """The state before each action, read from a fresh engine by the judge itself."""
    engine = Engine(seed=row["seed"])
    engine.start_new_hand()
    states = []
    for seat, token in row["actions"]:
        assert engine.to_act == seat
        states.append({
            "seat": seat, "token": token, "street": engine.street, "legal": list(engine.legal_actions(seat)),
            "pot_bb": engine.snapshot(seat).pot_bb, "to_call_bb": engine.snapshot(seat).to_call_bb,
            "cpn_view": list(engine.cpn_view(seat)),
        })
        engine.apply_action(token)
    return states, tuple(float(x) for x in engine.net_bb)


def test_bj4_the_replayed_nets_equal_replay_deal_on_20_lines():
    """BJ4. Mutation caught: a replay that does not play the logged tokens, one that stops early, a net read from the
    log instead of the replayed engine. 20 lines of 10 duplicated deals: the nets of `replay_row` are those of
    `bench.replay_deal`."""
    rows = journal_rows(10)
    assert len(rows) == 20
    for row in rows:
        replayed = replay.replay_row(row)
        assert tuple(replayed.net_bb) == tuple(bench.replay_deal(row))


def test_bj4_every_decision_carries_the_state_seen_before_the_action():
    """BJ4. Mutation caught: a state read after the action (the pot and the legal tokens of the NEXT decision), a
    seat that is not the actor, a missing legal set. Compared field by field with an independent replay."""
    for row in journal_rows(6):
        expected, _ = independent_states(row)
        got = list(replay.iter_decisions(row))
        assert len(got) == len(expected) == len(row["actions"])
        for want, have in zip(expected, got):
            for key in ("seat", "token", "street", "legal", "pot_bb", "to_call_bb", "cpn_view"):
                assert have[key] == want[key], key


def test_bj4_the_accessor_uses_the_public_engine_api_only():
    """BJ4. Mutation caught: an import of the private helpers of the league's replay (`_play_actions`,
    `_rule_bot_of`), which the contract forbids: they serve as a behaviour reference only."""
    source = inspect.getsource(replay)
    assert "_play_actions" not in source
    assert "_rule_bot_of" not in source


def test_bj4_an_illegal_or_out_of_turn_line_is_refused():
    """BJ4. Mutation caught: a replay that swallows a bad line. A token that is illegal at its turn and a seat that
    is not the one to act raise `bench.ReplayError`."""
    row = journal_rows(1)[0]
    bad_token = dict(row, actions=[[row["actions"][0][0], "zz"]] + row["actions"][1:])
    bad_seat = dict(row, actions=[[1 - row["actions"][0][0], row["actions"][0][1]]] + row["actions"][1:])
    for bad in (bad_token, bad_seat):
        with pytest.raises(bench.ReplayError):
            list(replay.iter_decisions(bad))
