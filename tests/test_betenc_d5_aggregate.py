"""Judge DJ9 (D5, stratified estimator, bootstrap, sizing) of `pokerlm.betenc.d5.aggregate` (contract DC7).

Per street `r`: `C_r = (1 / T_r) [ sum_{g in certainty_r} n_g cbar_g + (N_S,r / n_S,r) sum_{g in sampled_r} n_g c_g ]` with `cbar_g`
the mean of the `m_g` pair costs of a certainty group (an identical pair is a 0 in that mean), `n_g` the group weight, `N_S,r`
the number of groups of the sampled stratum, `T_r` known exactly. `K = sum_r f_rue[r] C_r` in BB/100 PER PLAYER. The 95 %
interval is a stratified bootstrap: inside a certainty (census) group the PAIRS are resampled, inside the sampled stratum the
GROUPS are resampled, the certainty groups never.

API pinned by these judges (module `pokerlm.betenc.d5.aggregate`):

- a STRATUM of a street is `{"certainty": [(n_g, [pair costs])], "sampled": [(n_g, c_g)], "N_S": int, "T_r": int}`;
- `rue_estimate(stratum) -> C_r`; `combine(c_by_street, f_rue) -> K`; `point_estimate(strata, f_rue) -> K`;
- `bootstrap_K(strata, f_rue, n_boot=2000) -> np.ndarray` (seed `D5_BOOT_SEED`, deterministic) and `ci_K(strata, f_rue) -> (low, high)`;
- `sd_upper(sd, df)` (upper bound of the 95 % chi-square interval of a standard deviation), `mde(se)` = `(z(0.975) + z(0.80)) se`;
- `choose_sizes(candidates, se_of, pairs_of, tau, cap)`: the candidate of fewest pairs with `pairs_of <= cap` and `mde(se_of) <= tau / 2`,
  `None` (the run stops `indeterminate`) when none qualifies.

Mutations these judges must catch: groups resampled inside the certainty stratum, a weight equal to the number of pairs instead of
`n_g`, `f_tot` (per 100 deals) in place of `f_joueur`, pairs not resampled inside a census group, a cap raised.
"""

from __future__ import annotations

import numpy as np
import pytest

from pokerlm.betenc.d5 import aggregate as AG

TURN = {"certainty": [(4, [1.0, 3.0]), (2, [0.0, 4.0])], "sampled": [(2, 1.0), (1, 3.0)], "N_S": 5, "T_r": 15}
RIVER = {"certainty": [(3, [2.0])], "sampled": [(1, 2.0), (1, 4.0)], "N_S": 3, "T_r": 7}


def test_street_estimate_hand_computed():
    """Turn: `cbar = 2` and `2`; `(1 / 15) [4 x 2 + 2 x 2 + (5 / 2)(2 x 1 + 1 x 3)] = 24.5 / 15`. River: `(1 / 7)[3 x 2 + (3 / 2)(1 x 2 +
    1 x 4)] = 15 / 7`. Mutation: the weight is the number of pairs (2 and 2) instead of `n_g` (4 and 2): 22.5 / 15 would follow."""
    assert AG.rue_estimate(TURN) == pytest.approx(24.5 / 15)
    assert AG.rue_estimate(RIVER) == pytest.approx(15 / 7)


def test_k_is_the_sum_over_streets_of_f_rue_times_c():
    """`f_rue` is per player (touched decisions of the street / (2 x deals) x 100). Mutation: the per-100-deals `f_tot` (twice as
    large) in place of `f_joueur`: the same costs would give 10.0."""
    assert AG.combine({"turn": 0.2, "river": 0.1}, {"turn": 15.625, "river": 18.75}) == pytest.approx(5.0)
    f = {"turn": 1.0, "river": 2.0}
    assert AG.point_estimate({"turn": TURN, "river": RIVER}, f) == pytest.approx(24.5 / 15 + 2 * 15 / 7)


def test_bootstrap_is_deterministic():
    strata, f = {"turn": TURN, "river": RIVER}, {"turn": 1.0, "river": 2.0}
    assert np.array_equal(AG.bootstrap_K(strata, f, n_boot=200), AG.bootstrap_K(strata, f, n_boot=200))
    low, high = AG.ci_K(strata, f)
    assert low < AG.point_estimate(strata, f) < high


def test_certainty_groups_are_never_resampled():
    """Two census groups whose pairs are all equal (1.0 and 3.0): only the pairs are resampled, so every replicate equals the point
    estimate and the interval is degenerate. Mutation: groups resampled inside the certainty stratum (the weights would move)."""
    census = {"certainty": [(5, [1.0, 1.0, 1.0]), (3, [3.0, 3.0])], "sampled": [], "N_S": 0, "T_r": 8}
    f = {"turn": 2.0}
    point = AG.point_estimate({"turn": census}, f)
    assert point == pytest.approx(2.0 * (5 * 1.0 + 3 * 3.0) / 8)
    samples = AG.bootstrap_K({"turn": census}, f, n_boot=300)
    assert np.allclose(samples, point)
    assert AG.ci_K({"turn": census}, f) == (pytest.approx(point), pytest.approx(point))


def test_pairs_are_resampled_inside_a_census_group():
    """One census group with pairs (0, 10): the replicates differ (the mean of the resampled pairs). Mutation: pairs not resampled."""
    one = {"certainty": [(2, [0.0, 10.0])], "sampled": [], "N_S": 0, "T_r": 2}
    low, high = AG.ci_K({"turn": one}, {"turn": 1.0})
    assert low < 5.0 < high and 0.0 <= low and high <= 10.0


def test_groups_are_resampled_inside_the_sampled_stratum():
    """Four sampled groups of weight 1 (costs 1, 3, 2, 5), `N_S = 4`: the point estimate is the mean 2.75; the groups are the
    resampling unit, so the interval is not degenerate."""
    strat = {"certainty": [], "sampled": [(1, 1.0), (1, 3.0), (1, 2.0), (1, 5.0)], "N_S": 4, "T_r": 4}
    assert AG.point_estimate({"turn": strat}, {"turn": 1.0}) == pytest.approx(2.75)
    low, high = AG.ci_K({"turn": strat}, {"turn": 1.0})
    assert 1.0 <= low < 2.75 < high <= 5.0


def test_sd_upper_and_mde_literals():
    """`chi2_{0.025, 7} = 1.68987`: `2.0 x sqrt(7 / 1.68987) = 4.0705`. `MDE = (1.959964 + 0.841621) se`."""
    assert AG.sd_upper(2.0, 7) == pytest.approx(4.0705, rel=2e-3)
    assert AG.sd_upper(2.0, 7) > 2.0
    assert AG.mde(1.0) == pytest.approx(2.801585, rel=1e-5)


CANDIDATES = [(80, 80), (10, 10), (40, 40), (20, 20)]


def _se(c):
    return 10.0 / c[0]


def test_sizing_picks_the_smallest_candidate_that_meets_the_mde():
    """`tau = 5`: the MDE must be <= 2.5, so `se <= 0.8923` and `10 / M <= 0.8923`, `M >= 11.2`: the smallest candidate is
    `(20, 20)`; `(10, 10)` fails (`MDE = 2.80 x 1.0`)."""
    assert AG.choose_sizes(CANDIDATES, _se, lambda c: c[0] + c[1], tau=5.0, cap=1000) == (20, 20)


def test_sizing_stops_under_the_cap_instead_of_raising_it():
    """With a cap of 30 pairs only `(10, 10)` is affordable and it misses the MDE: `None`, never a relaxed cap. Mutation: a
    cap raised, or the MDE criterion dropped."""
    assert AG.choose_sizes(CANDIDATES, _se, lambda c: c[0] + c[1], tau=5.0, cap=30) is None
    assert AG.choose_sizes(CANDIDATES, _se, lambda c: c[0] + c[1], tau=5.0, cap=40) == (20, 20)
