"""Judge BJ6 (D1, collisions of bet sizes) of `pokerlm.benchhu.collide`.

Contract BC7. A COLLISION GROUP is a set of at least two decisions whose RAW histories differ and whose tokenised
context WITHOUT THE CARDS is identical (same seats, same bucketed action sequence per street): the private hands of
the members are free to differ (a condition "same cards" would measure the rarity of a hand, not the loss of
information). A decision is TOUCHED (`coll_info`) when its group shows `d_cote >= 0.02`, or `d_tapis >= 20` BB, or a
non-empty `d_masque`. The BASE is the same flags recomputed with a table REFINED x2 (a geometric mean inserted
between two consecutive tokens of `BB_BUCKETS`, a table local to `collide.py`, `lang/` untouched) on the SAME
decisions; `excess = share(current table) - share(refined table)`. Strata are never mixed. `val.jsonl` carries two
perspectives per hand and fwd / rev pairs: decisions are deduplicated on (match, deal, decision index) and the
duplication factor (lines / unique decisions) is reported.

The corpus rows are the real format: `{"text", "src", "hand_id", "seat"}`; raw amounts are in BB; the first
preflop actor is the small blind, the first postflop actor the big blind; `r R x` is a raise TO R BB in total.

API pinned by these judges (module `pokerlm.benchhu.collide`):

- `COTE_THRESHOLD == 0.02`, `STACK_THRESHOLD == 20.0`; `cote(to_call, pot_before_payment)` = `to_call /
  (pot_before_payment + to_call)`; `touched(d_cote, d_tapis, d_masque)` (the three flags of the contract);
- `bucket_id(amount_bb)` -> the label of `closest_bucket(amount, "x")` (a local literal table, `lang/` intact),
  `"allin"` from 300 BB; `REFINED_TABLE` -> the 31 values of the x2 refinement, ascending; `refined_bucket_id(amount_bb)`;
- `measure(rows, stratum)` with `stratum` in `S1` (preflop facing a raise above 30 BB in total), `S2` (turn or river
  facing a bet `b_*`, pot before the bet from 20 to 80 BB), `S4` (the worst case: the decisions of `S1` whose raise
  is bucketed `200x`); the result has `lines` (decision lines before deduplication), `decisions` (unique),
  `duplication` (`lines / decisions`), `groups` (each with `members` = list of `(match, hand_id, index)` tuples,
  `d_cote`, `d_tapis`, `d_masque`), `coll_info` (number of touched decisions), `share`, `refined_share`, `excess`,
  `excess_ci` (low, high; bootstrap by deal, seed `BENCH_BOOT`) and `examples` (at most 3 dicts `prefix`, `cotes`,
  `tapis`, from touched groups first, members by increasing raw amount); an unknown stratum raises `ValueError`.
"""

from __future__ import annotations

import math

import pytest

from pokerlm.benchhu import collide
from pokerlm.benchhu.collide import REFINED_TABLE, bucket_id, cote, measure, refined_bucket_id, touched

FWD = "2009_logs_nolimit2009logs_nolimitFINAL_nolimitHU.HyperboreanNL-BR.Tartanian3.match13fwd.phhs"
REV = "2009_logs_nolimit2009logs_nolimitFINAL_nolimitHU.HyperboreanNL-BR.Tartanian3.match13rev.phhs"


def hand(hand_id: str, bb_hole: str, sb_hole: str, actions: str, *, src: str = FWD, result=("WIN", "LOSE")):
    """The two perspective lines of one hand: seat 0 is the big blind, seat 1 the small blind."""
    return [
        {"text": f"[NLH] [CASH] [200BB] [HU] [HERO] BB {bb_hole} {actions} [SHOWDOWN] [{result[0]}]",
         "src": src, "hand_id": hand_id, "seat": 0},
        {"text": f"[NLH] [CASH] [200BB] [HU] [HERO] SB {sb_hole} {actions} [SHOWDOWN] [{result[1]}]",
         "src": src, "hand_id": hand_id, "seat": 1},
    ]


def corpus():
    rows = []
    rows += hand("1", "3h Ad", "Qc 7d", "[PREFLOP] r 160 x f")                                  # r_200x, stack 40
    rows += hand("2", "8h 5c", "Js 2h", "[PREFLOP] r 200 x c")                                  # r_200x, stack 0
    rows += hand("3", "Kd 4s", "9c 9d", "[PREFLOP] r 31 x f")                                   # r_30x, stack 169
    rows += hand("4", "Td 2c", "As Ks", "[PREFLOP] r 32 x f")                                   # r_30x, stack 168
    rows += hand("5", "Qd Jc", "6h 6s", "[PREFLOP] r 60 x f")                                   # alone
    rows += hand("6", "7s 7d", "Ah 2d", "[PREFLOP] r 3 x c [FLOP] 5c 9c Kd x x [TURN] 2h x x [RIVER] 3d x x")  # not S1
    rows += hand("7", "Jd Tc", "5s 4s", "[PREFLOP] r 30 x f")                                  # exactly 30: not S1
    return rows


# ══════════════════════════════════════════════════════════════════════════
# BJ6 - the buckets
# ══════════════════════════════════════════════════════════════════════════


def test_bj6_the_bucket_snapping_matches_the_written_table():
    """BJ6. Mutation caught: a bucket boundary moved (100 and 148 on `120x`, 150.1 and 160 on `200x`), a missing
    `allin` from 300 BB. Literal values of `closest_bucket(amount, "x")`."""
    assert [bucket_id(a) for a in (100, 148)] == ["120x", "120x"]
    assert [bucket_id(a) for a in (150.1, 160, 200, 299)] == ["200x"] * 4
    assert [bucket_id(a) for a in (300, 301, 450)] == ["allin"] * 3
    assert [bucket_id(a) for a in (31, 32, 60)] == ["30x", "30x", "60x"]


def test_bj6_the_refined_table_inserts_the_geometric_means_and_leaves_lang_alone():
    """BJ6. Mutation caught: an arithmetic mean instead of the geometric one, a table that drops the original
    tokens, a refinement written into `lang/buckets.py`."""
    from pokerlm.lang.buckets import BB_BUCKETS

    original = [float(v) for v, _ in BB_BUCKETS]
    assert len(original) == 16 and original[0] == 2.0 and original[-1] == 200.0
    assert len(REFINED_TABLE) == 31
    assert list(REFINED_TABLE) == sorted(REFINED_TABLE)
    for value in original:
        assert any(math.isclose(value, r, rel_tol=1e-12) for r in REFINED_TABLE)
    for low, high in zip(original, original[1:]):
        assert any(math.isclose(math.sqrt(low * high), r, rel_tol=1e-9) for r in REFINED_TABLE)


def test_bj6_the_refined_table_separates_what_the_current_one_merges():
    """BJ6. Mutation caught: a refined table that merges the worst case again. 160 and 200 share `200x` today and
    are separated; 148 and 160 both fall on the geometric mean 154.9; 31 and 32 stay together."""
    assert bucket_id(160) == bucket_id(200)
    assert refined_bucket_id(160) != refined_bucket_id(200)
    assert refined_bucket_id(148) == refined_bucket_id(160)
    assert refined_bucket_id(31) == refined_bucket_id(32)


# ══════════════════════════════════════════════════════════════════════════
# BJ6 - the flags
# ══════════════════════════════════════════════════════════════════════════


def test_bj6_the_odds_are_to_call_over_pot_after_the_call():
    """BJ6. Mutation caught: odds over the pot before the payment only, a swapped numerator. The big blind facing a
    raise to R: to_call R - 1, pot before the payment R + 1, odds (R - 1) / (2 R): 159/320 for 160, 199/400 for 200."""
    assert cote(159.0, 161.0) == pytest.approx(159 / 320)
    assert cote(199.0, 201.0) == pytest.approx(199 / 400)
    assert cote(10.0, 20.0) == pytest.approx(10 / 30)


def test_bj6_the_touched_rule_has_its_thresholds_at_the_stated_values():
    """BJ6. Mutation caught: a threshold moved (0.02 odds, 20 BB of stack), a strict inequality instead of the
    stated `>=`, a mask difference ignored."""
    assert (collide.COTE_THRESHOLD, collide.STACK_THRESHOLD) == (0.02, 20.0)
    assert touched(0.02, 0.0, ()) is True
    assert touched(0.0199, 19.99, ()) is False
    assert touched(0.0, 20.0, ()) is True
    assert touched(0.0, 0.0, ("member",)) is True
    assert touched(0.0, 0.0, ()) is False


# ══════════════════════════════════════════════════════════════════════════
# BJ6 - the groups, on hand-written corpus lines
# ══════════════════════════════════════════════════════════════════════════


def test_bj6_a_group_is_formed_on_the_cardless_context_whatever_the_private_hands():
    """BJ6. Mutation caught: the condition "same cards" (a group would need the same hole cards: here the two
    members hold 3h Ad and 8h 5c, and the pair 31 / 32 holds Kd 4s and Td 2c, so no group would form), a grouping
    on the raw amounts (160 and 200 are different raw histories that share the token `r_200x`)."""
    result = measure(corpus(), "S1")
    by_hands = {frozenset(m[1] for m in g.members): g for g in result.groups}
    assert set(by_hands) == {frozenset({"1", "2"}), frozenset({"3", "4"})}
    assert len(result.groups) == 2


def test_bj6_the_group_attributes_are_measured_on_the_raw_histories():
    """BJ6. Mutation caught: attributes read on the bucketed tokens (which are equal by construction). 160 vs 200:
    odds 159/320 vs 199/400 (d_cote 0.000625), stack left 40 vs 0 (d_tapis 40), the masks differ (the all-in
    leaves no raise). 31 vs 32: d_cote 0.0005, d_tapis 1, same mask."""
    by_hands = {frozenset(m[1] for m in g.members): g for g in measure(corpus(), "S1").groups}
    big = by_hands[frozenset({"1", "2"})]
    assert big.d_cote == pytest.approx(199 / 400 - 159 / 320, abs=1e-9)
    assert big.d_tapis == pytest.approx(40.0)
    assert big.d_masque
    small = by_hands[frozenset({"3", "4"})]
    assert small.d_cote == pytest.approx(31 / 64 - 30 / 62, abs=1e-9)
    assert small.d_tapis == pytest.approx(1.0)
    assert not small.d_masque


def test_bj6_only_the_touched_decisions_count_and_the_excess_is_over_the_refined_base():
    """BJ6. Mutation caught: every decision of a group counted as touched, the base forgotten (the share of the
    refined table), a share over lines instead of decisions. 5 decisions in S1: the pair 160 / 200 is touched (2),
    the pair 31 / 32 collides without being touched, 60 is alone: share 2/5. On the refined table 160 and 200 are
    separated: refined share 0, excess 0.4."""
    result = measure(corpus(), "S1")
    assert result.decisions == 5
    assert result.coll_info == 2
    assert result.share == pytest.approx(0.4)
    assert result.refined_share == pytest.approx(0.0)
    assert result.excess == pytest.approx(0.4)


def test_bj6_the_excess_interval_is_a_deterministic_bootstrap_by_deal():
    """BJ6. Mutation caught: a bootstrap that is not seeded, an interval that excludes the estimate. Two calls give
    the same interval; the estimate lies inside."""
    first = measure(corpus(), "S1")
    second = measure(corpus(), "S1")
    assert first.excess_ci == second.excess_ci
    low, high = first.excess_ci
    assert low <= first.excess <= high


def test_bj6_two_perspectives_and_fwd_rev_pairs_count_as_one_decision():
    """BJ6. Mutation caught: no deduplication (each hand counted twice, or four times with the fwd / rev copy), a
    duplication factor that is not reported. Hand 1 played in the fwd and the rev files, both perspectives each:
    4 lines, 1 decision, duplication 4.0; without the rev copy, 2 lines and duplication 2.0."""
    one = hand("1", "3h Ad", "Qc 7d", "[PREFLOP] r 160 x f")
    both = one + hand("1", "3h Ad", "Qc 7d", "[PREFLOP] r 160 x f", src=REV)
    twice = measure(both, "S1")
    assert (twice.lines, twice.decisions, twice.duplication) == (4, 1, 4.0)
    once = measure(one, "S1")
    assert (once.lines, once.decisions, once.duplication) == (2, 1, 2.0)
    full = measure(corpus(), "S1")
    assert (full.lines, full.decisions, full.duplication) == (10, 5, 2.0)


def test_bj6_the_strata_are_counted_apart():
    """BJ6. Mutation caught: strata merged into one denominator. S1 excludes the 3x raise and the raise to exactly
    30 BB; S2 sees only the turn bet; S4 is the `r_200x` part of S1."""
    rows = corpus() + hand("8", "Ac Kd", "2s 2d", "[PREFLOP] r 15 x c [FLOP] 5c 9c Kd x x [TURN] 2h b 20 x f")
    assert measure(rows, "S1").decisions == 5
    s2 = measure(rows, "S2")
    assert s2.decisions == 1 and s2.lines == 2 and s2.groups == []
    s4 = measure(rows, "S4")
    assert s4.decisions == 2
    assert len(s4.groups) == 1
    with pytest.raises(ValueError):
        measure(rows, "S5")


def test_bj6_a_turn_bet_outside_the_pot_window_is_not_in_s2():
    """BJ6. Mutation caught: a pot window ignored. The pot before the turn bet is 4 BB (a 2 BB open called): it is
    outside 20-80 BB, so the decision is not in S2; the same line with a 15 BB open (pot 30) is."""
    small_pot = hand("9", "Ac Kd", "2s 2d", "[PREFLOP] r 2 x c [FLOP] 5c 9c Kd x x [TURN] 2h b 20 x f")
    in_window = hand("10", "Ac Kd", "2s 2d", "[PREFLOP] r 15 x c [FLOP] 5c 9c Kd x x [TURN] 2h b 20 x f")
    assert measure(small_pot, "S2").decisions == 0
    assert measure(in_window, "S2").decisions == 1


def test_bj6_the_examples_show_prefix_odds_and_stacks_side_by_side():
    """BJ6. Mutation caught: examples taken from untouched groups first, odds or stacks given in the wrong order.
    The first example is the touched pair: odds (159/320, 199/400) and stacks (40, 0) in increasing raw amount."""
    examples = measure(corpus(), "S1").examples
    assert 1 <= len(examples) <= 3
    first = examples[0]
    assert first["cotes"] == pytest.approx((159 / 320, 199 / 400))
    assert first["tapis"] == pytest.approx((40.0, 0.0))
    assert "prefix" in first
