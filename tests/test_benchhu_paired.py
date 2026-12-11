"""Judge BJ2 (paired gain of a candidate against the reference, primary family) of `pokerlm.benchhu.paired`.

Contract BC3: for a candidate `c`, the reference `r`, an opponent and a seed `s`, `d(s) = pair_c(s) - pair_r(s)`
where `pair` is the league's duplicate pair (`direct.net_bb_llm_seat0 + mirror.net_bb_llm_seat1`); the gain is
`50 * mean(d)` BB/100; the interval, p, SE and MDE are `pokerlm.league.report.compute_stat(d, alpha=...)` called
as is. The primary family is two comparisons (`tight-aggressive`, `maniac`), Holm-2, `alpha = 0.05`; the MDE is
computed at `alpha = 0.025`. Everything else is descriptive and carries no p-value read as a test.

API pinned by these judges (module `pokerlm.benchhu.paired`):

- `PRIMARY_CELLS == ("tight-aggressive", "maniac")`, `PRIMARY_ALPHA == 0.05`, `MDE_ALPHA == 0.025`;
- `paired_gain(candidate_rows, reference_rows, *, alpha=MDE_ALPHA) -> PairedResult` where the rows are journal
  lines of the league format (`seed`, `orientation` in `direct` / `mirror`, `net_bb_llm_seat0`,
  `net_bb_llm_seat1`); the result has `d` (the list of differences, by increasing seed), `n_pairs`, `excluded`
  (number of seeds dropped: a seed without both orientations on one side, or absent from the other side),
  `gain` (BB/100 of the candidate minus the reference) and `stat` (the `compute_stat` result itself);
- `primary_family(p_values) -> dict`: `p_values` maps exactly the two primary cells to raw p-values; returns
  `{cell: {"p": raw, "holm_p": adjusted, "reject": holm_p < PRIMARY_ALPHA}}`; any other key, or a missing key,
  raises `ValueError`;
- `cell_row(cell, result) -> dict` with `cell`, `primary` (bool), `gain`, `ci_low`, `ci_high`, `n_pairs`, `se`,
  `mde` and `p` (`result.stat.p` for a primary cell, `None` for a descriptive one).
"""

from __future__ import annotations

import pytest

from pokerlm.benchhu import paired
from pokerlm.benchhu.paired import PRIMARY_ALPHA, PRIMARY_CELLS, MDE_ALPHA, cell_row, paired_gain, primary_family
from pokerlm.league.report import compute_stat


def rows(pairs: dict, *, skip_mirror=(), skip_direct=()) -> list:
    """Journal lines for `{seed: pair score}`: the score is split in two exact halves (one per orientation)."""
    out = []
    for seed, score in pairs.items():
        half = score / 2
        if seed not in skip_direct:
            out.append({"seed": seed, "orientation": "direct", "net_bb_llm_seat0": half, "net_bb_llm_seat1": -half})
        if seed not in skip_mirror:
            out.append({"seed": seed, "orientation": "mirror", "net_bb_llm_seat0": -half, "net_bb_llm_seat1": half})
    return out


CAND = {71000: 1.0, 71001: 3.0, 71002: -2.0, 71003: 4.0}
REF = {71000: 0.5, 71001: 1.0, 71002: -1.0, 71003: 4.0}


def test_bj2_known_pairs_give_the_known_gain_and_differences():
    """BJ2. Mutation caught: the mean taken over the candidate instead of the differences, a scale other than
    `50 * mean(d)` (pairs counted as hands), an ordering of `d` that is not the seeds'. d = [0.5, 2, -1, 0],
    mean 0.375, gain 18.75 BB/100; the compute_stat SE of d is 31.25 and its MDE (alpha 0.025) 96.3445."""
    result = paired_gain(rows(CAND), rows(REF))
    assert result.d == [0.5, 2.0, -1.0, 0.0]
    assert result.n_pairs == 4 and result.excluded == 0
    assert result.gain == 18.75
    assert result.stat.bb_per_100 == 18.75
    assert result.stat.se == pytest.approx(31.25, rel=1e-12)
    assert result.stat.mde == pytest.approx(96.3444987868, rel=1e-9)


def test_bj2_the_default_alpha_is_the_mde_alpha_and_the_result_is_compute_stat_itself():
    """BJ2. Mutation caught: a re-implemented statistic (a bootstrap of the benchmark's own), the MDE computed at
    alpha 0.05 instead of 0.025, a different interval from the league's."""
    assert (PRIMARY_ALPHA, MDE_ALPHA) == (0.05, 0.025)
    result = paired_gain(rows(CAND), rows(REF))
    assert result.stat == compute_stat([0.5, 2.0, -1.0, 0.0], alpha=0.025)
    other = paired_gain(rows(CAND), rows(REF), alpha=0.05)
    assert other.stat == compute_stat([0.5, 2.0, -1.0, 0.0], alpha=0.05)
    assert other.stat.mde < result.stat.mde


def test_bj2_identical_policies_give_exactly_zero():
    """BJ2. Mutation caught: a floating residue (a gain of 1e-15), a bootstrap interval that does not collapse, a
    p-value that is not 1. The reference against itself on 5 seeds: gain exactly 0.0, interval [0, 0]."""
    same = {71000 + i: v for i, v in enumerate((1.5, -2.0, 0.25, 7.0, -3.5))}
    result = paired_gain(rows(same), rows(same))
    assert result.d == [0.0] * 5
    assert result.gain == 0.0
    assert (result.stat.ci_low, result.stat.ci_high) == (0.0, 0.0)
    assert result.stat.p == 1.0
    assert result.excluded == 0


def test_bj2_the_sign_is_candidate_minus_reference():
    """BJ2. Mutation caught: the sign flipped (reference minus candidate): a better candidate must be positive,
    and swapping the two sides negates the gain exactly."""
    better = paired_gain(rows(CAND), rows(REF))
    worse = paired_gain(rows(REF), rows(CAND))
    assert better.gain > 0 > worse.gain
    assert worse.gain == -better.gain
    assert worse.d == [-x for x in better.d]


def test_bj2_a_seed_with_one_orientation_is_excluded_and_counted():
    """BJ2. Mutation caught: a half pair counted as a full pair (its missing orientation read as 0), the
    exclusion not counted, or applied to only one side. Seed 71001 has no mirror line on the candidate side,
    seed 71002 has no direct line on the reference side: both are dropped from BOTH sides."""
    result = paired_gain(rows(CAND, skip_mirror=(71001,)), rows(REF, skip_direct=(71002,)))
    assert result.n_pairs == 2
    assert result.excluded == 2
    assert result.d == [0.5, 0.0]
    assert result.gain == 12.5


def test_bj2_a_seed_present_on_one_side_only_is_excluded_and_counted():
    """BJ2. Mutation caught: a seed played by the candidate only compared with an implicit 0 (the reference's
    missing pair), or silently ignored."""
    reference = {s: v for s, v in REF.items() if s != 71003}
    result = paired_gain(rows(CAND), rows(reference))
    assert result.n_pairs == 3
    assert result.excluded == 1
    assert result.d == [0.5, 2.0, -1.0]


def test_bj2_the_primary_family_is_two_comparisons_with_holm():
    """BJ2. Mutation caught: a family of three or four cells, no Holm step (raw p compared to 0.05), Holm
    applied over the wrong family size. p = (0.02, 0.03) -> adjusted (0.04, 0.04): both rejected;
    p = (0.04, 0.001) -> adjusted (0.04, 0.002); p = (0.03, 0.04) -> (0.06, 0.06): none rejected."""
    assert PRIMARY_CELLS == ("tight-aggressive", "maniac")
    both = primary_family({"tight-aggressive": 0.02, "maniac": 0.03})
    assert both["tight-aggressive"]["holm_p"] == pytest.approx(0.04)
    assert both["maniac"]["holm_p"] == pytest.approx(0.04)
    assert both["tight-aggressive"]["reject"] and both["maniac"]["reject"]
    mixed = primary_family({"tight-aggressive": 0.04, "maniac": 0.001})
    assert mixed["tight-aggressive"]["holm_p"] == pytest.approx(0.04)
    assert mixed["maniac"]["holm_p"] == pytest.approx(0.002)
    assert mixed["maniac"]["p"] == 0.001
    none = primary_family({"tight-aggressive": 0.03, "maniac": 0.04})
    assert none["tight-aggressive"]["holm_p"] == pytest.approx(0.06)
    assert none["maniac"]["holm_p"] == pytest.approx(0.06)
    assert not none["tight-aggressive"]["reject"] and not none["maniac"]["reject"]


def test_bj2_the_family_refuses_a_third_cell_or_a_missing_one():
    """BJ2. Mutation caught: a descriptive cell (bluff-lo, bluff-hi, overbet-polar) slipped into the family; a
    family computed on one cell only."""
    with pytest.raises(ValueError):
        primary_family({"tight-aggressive": 0.01, "maniac": 0.01, "bluff-hi": 0.01})
    with pytest.raises(ValueError):
        primary_family({"tight-aggressive": 0.01})
    with pytest.raises(ValueError):
        primary_family({"tight-aggressive": 0.01, "bluff-lo": 0.01})


def test_bj2_only_primary_cells_carry_a_p_value():
    """BJ2. Mutation caught: a p-value printed for a descriptive cell (bluff-lo, bluff-hi, overbet-polar),
    which would be read as a test."""
    result = paired_gain(rows(CAND), rows(REF))
    for cell in PRIMARY_CELLS:
        row = cell_row(cell, result)
        assert row["primary"] is True
        assert row["p"] == result.stat.p
        assert row["gain"] == 18.75
    for cell in ("bluff-lo", "bluff-hi", "overbet-polar"):
        row = cell_row(cell, result)
        assert row["primary"] is False
        assert row["p"] is None
        assert row["gain"] == 18.75 and row["n_pairs"] == 4
    assert paired.PRIMARY_CELLS == ("tight-aggressive", "maniac")
