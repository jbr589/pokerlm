"""Judge J2 of the solver-distillation experiment: the metrics, the marginal base, the power
formula and the cluster bootstrap.

Written BEFORE the implementation: RED until `pokerlm.distill.metrics` and `pokerlm.distill.power`
exist (each test imports them inside its body). All values are computed by hand (or once with numpy
and pinned), never derived from the constants under test. The mutation each test must catch is
named in its docstring.

Interfaces chosen by this judge (the contract of phase 3, `metrics` and `power` parts):

`pokerlm.distill.metrics` (arrays are aligned token by token, any length):
* `Q_FLOOR = 1e-12`;
* `q_from_logits(logits, legal_mask) -> Q`: softmax at T = 1 restricted to the legal tokens (zero
  elsewhere), renormalised to sum 1;
* `kl(P, Q) = sum over P > 0 of P (ln P - ln max(Q, Q_FLOOR))`, `tv(P, Q) = 0.5 sum |P - Q|`,
  `mass_outside_support(P, Q) = sum of Q where P = 0`, `item_kl(P, logits, legal_mask)`;
* `coarse_probs(P, tokens) -> [fold, check/call, bet/raise]` (`f`; `x`, `c`; `b_*`, `r_*`, `a`) and
  `coarse_kl(P, Q, tokens)`;
* `fit_marginal(items) -> M` with `M.predict(item) -> [probability per legal token]`: the mean
  target distribution of the training items by (category x signature of the legal tokens); a cell
  absent from the training items falls back to the mean target distribution of the category (a token
  absent from an item counts 0), restricted to the legal tokens of the item and renormalised; a
  category absent too falls back to the uniform distribution on the legal tokens. An item is
  `{"category": str, "legal": [token], "P": [probability aligned with legal]}`;
* `reduction(kl_theta, kl_ref) = 1 - kl_theta / kl_ref` (R), `reduction_marginal(kl_theta, kl_m)`
  (R_marg), the same formula against the marginal base.

`pokerlm.distill.power`:
* `cv(values)`: standard deviation (ddof = 1) over the mean; `mde(cv_v, n_t=134, r_min=0.30) =
  (1.645 + 0.842) (1 - r_min) cv_v sqrt(2) / sqrt(n_t)`; `is_indeterminate(mde, r_min=0.30)` is
  `mde > r_min / 2`;
* `cluster_rows(values, clusters) -> (keys, sums, counts)`: one aggregate row per cluster, keys
  in ascending text order, `sums` the sum of the item values, `counts` their number;
* `bootstrap_ratio(sums, counts, n_boot=2000, seed=20270103)`: ONE level, `pick =
  numpy.random.default_rng(seed).integers(0, k, size=(n_boot, k))` in one call, the statistic of a
  resample `sum(sums[pick]) / sum(counts[pick])` along each row;
* `bootstrap_R(sums_ref, sums_thetas, counts, n_boot, seed)`: the same `pick` for the reference and
  every training seed, `R* = mean over seeds of (1 - KL*_theta / KL*_ref)` per resample.
"""

from __future__ import annotations

import math

import numpy as np
import pytest


def _m():
    from pokerlm.distill import metrics

    return metrics


def _pw():
    from pokerlm.distill import power

    return power


# ── KL, TV, mass outside the support ─────────────────────────────────────────


def test_j2_kl_is_zero_when_q_equals_p():
    """`KL(P || P) = 0`, also with zeros in `P` (the zero entries contribute nothing)."""
    m = _m()
    for P in ([0.5, 0.3, 0.2, 0.0], [1.0, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]):
        assert m.kl(P, P) == pytest.approx(0.0, abs=1e-15)


def test_j2_kl_on_hand_values_and_zero_entries_of_p():
    """P = (1, 0, 0), Q = (.5, .25, .25): KL = ln 2 (the zeros of P do not enter);
    P = (.5, .5, 0), Q = (.25, .25, .5): KL = ln 2 as well; the KL is not symmetric."""
    m = _m()
    assert m.kl([1.0, 0.0, 0.0], [0.5, 0.25, 0.25]) == pytest.approx(math.log(2), abs=1e-12)
    assert m.kl([0.5, 0.5, 0.0], [0.25, 0.25, 0.5]) == pytest.approx(math.log(2), abs=1e-12)
    assert m.kl([0.25, 0.25, 0.5], [0.5, 0.5, 0.0]) != pytest.approx(m.kl([0.5, 0.5, 0.0], [0.25, 0.25, 0.5]))


def test_j2_q_zero_where_p_is_positive_gives_a_finite_kl_by_the_documented_floor():
    """P = (.5, .5), Q = (1, 0): `Q` is floored at 1e-12 before the logarithm, KL = -.5 ln 2 +
    .5 (ln .5 - ln 1e-12) = 13.12236337740433, finite. Without the floor the KL is infinite or
    NaN; a floor of 1e-30 or 1e-9 gives another number."""
    m = _m()
    assert m.Q_FLOOR == 1e-12
    value = m.kl([0.5, 0.5], [1.0, 0.0])
    assert math.isfinite(value)
    assert value == pytest.approx(13.12236337740433, abs=1e-9)


def test_j2_tv_and_mass_outside_the_support():
    """P = (.5, .5, 0), Q = (.25, .25, .5): TV = .5 (|.25| + |.25| + |.5|, halved) and the mass Q puts
    outside the support of P is .5; with Q = P both are 0."""
    m = _m()
    P, Q = [0.5, 0.5, 0.0], [0.25, 0.25, 0.5]
    assert m.tv(P, Q) == pytest.approx(0.5)
    assert m.mass_outside_support(P, Q) == pytest.approx(0.5)
    assert m.tv(P, P) == 0.0 and m.mass_outside_support(P, P) == 0.0
    assert m.mass_outside_support([1.0, 0.0], [0.7, 0.3]) == pytest.approx(0.3)


def test_j2_q_is_a_softmax_masked_on_the_legal_tokens():
    """logits (0, 1, 2, 3) with the third token illegal: Q = softmax(0, 1, 3) padded with a zero,
    = (0.042010066134066, 0.114195199384594, 0, 0.843794734481339). M10 (a softmax over every token,
    mask forgotten) leaves 0.2 mass on the illegal token and other values for the rest."""
    m = _m()
    q = m.q_from_logits([0.0, 1.0, 2.0, 3.0], [True, True, False, True])
    assert q[2] == 0.0
    assert q == pytest.approx([0.042010066134066, 0.114195199384594, 0.0, 0.843794734481339], abs=1e-12)
    assert q.sum() == pytest.approx(1.0)


def test_j2_item_kl_uses_the_masked_distribution():
    """`P = (.2, .3, 0, .5)` against those logits: KL = 0.3401930054917121 with the legal mask; the
    KL against the unmasked softmax would be 0.6105366844966218. M10 returns the second number."""
    m = _m()
    value = m.item_kl([0.2, 0.3, 0.0, 0.5], [0.0, 1.0, 2.0, 3.0], [True, True, False, True])
    assert value == pytest.approx(0.3401930054917121, abs=1e-12)
    assert value != pytest.approx(0.6105366844966218, abs=1e-6)


# ── coarse KL ────────────────────────────────────────────────────────────────


def test_j2_coarse_classes_and_coarse_kl_on_three_classes():
    """fold = `f`; check / call = `x`, `c`; bet / raise = `b_*`, `r_*` and the all-in `a`. Tokens
    (f, x, b_15x, b_30x, a), P = (.1, .5, .2, .1, .1) -> (.1, .5, .4); Q = (.2, .4, .2, .1, .1) ->
    (.2, .4, .4); coarse KL = .1 ln(.5) + .5 ln(1.25) = 0.04225705760111036. Counting `a` as a
    call gives other classes."""
    m = _m()
    tokens = ["f", "x", "b_15x", "b_30x", "a"]
    P, Q = [0.1, 0.5, 0.2, 0.1, 0.1], [0.2, 0.4, 0.2, 0.1, 0.1]
    assert m.coarse_probs(P, tokens) == pytest.approx([0.1, 0.5, 0.4])
    assert m.coarse_probs(Q, tokens) == pytest.approx([0.2, 0.4, 0.4])
    assert m.coarse_kl(P, Q, tokens) == pytest.approx(0.04225705760111036, abs=1e-12)
    assert m.coarse_probs([0.2, 0.3, 0.1, 0.4], ["f", "c", "r_10x", "a"]) == pytest.approx([0.2, 0.3, 0.5])


def test_j2_coarse_kl_ignores_a_shift_inside_a_class():
    """P and Q differ inside the bet / raise class (`b_15x`, `b_30x`) and inside check / call (`x`, `c`)
    but have the same mass per class (.2, .3, .5): coarse KL is exactly 0 while the fine KL is
    positive. Mutation M10j (coarse KL computed on the fine tokens) returns the fine KL."""
    m = _m()
    tokens = ["f", "x", "c", "b_15x", "b_30x"]
    P, Q = [0.2, 0.2, 0.1, 0.4, 0.1], [0.2, 0.1, 0.2, 0.1, 0.4]
    assert m.coarse_probs(P, tokens) == pytest.approx([0.2, 0.3, 0.5])
    assert m.coarse_probs(Q, tokens) == pytest.approx([0.2, 0.3, 0.5])
    assert m.coarse_kl(P, Q, tokens) == pytest.approx(0.0, abs=1e-12)
    assert m.kl(P, Q) > 0.3


# ── marginal base, R, R_marg ──────────────────────────────────────────────────


def _item(category, legal, P):
    return {"category": category, "legal": legal, "P": P}


_TRAIN = [
    _item("A", ["f", "c", "a"], [0.2, 0.6, 0.2]),
    _item("A", ["f", "c", "a"], [0.4, 0.4, 0.2]),
    _item("A", ["f", "c"], [0.9, 0.1]),
    _item("B", ["f", "c", "a"], [0.9, 0.1, 0.0]),
]


def test_j2_marginal_base_is_the_mean_by_category_and_legal_signature():
    """Category `A` holds two signatures: (f, c, a) with two items, mean (.3, .5, .2), and (f, c) with
    one item (.9, .1); category `B` has the (f, c, a) signature too, with (.9, .1, 0). Each cell is
    its own mean: the category does not leak into another (a mean pooled over categories gives
    (.5, .367, .133) for A), and the signature does not leak into another of the same category."""
    m = _m()
    base = m.fit_marginal(_TRAIN)
    assert base.predict(_item("A", ["f", "c", "a"], [0, 0, 0])) == pytest.approx([0.3, 0.5, 0.2])
    assert base.predict(_item("A", ["f", "c"], [0, 0])) == pytest.approx([0.9, 0.1])
    assert base.predict(_item("B", ["f", "c", "a"], [0, 0, 0])) == pytest.approx([0.9, 0.1, 0.0])


def test_j2_marginal_base_falls_back_to_the_category_then_to_the_uniform():
    """A signature (c, a) absent from the training items of `A`: the category mean over its 3 items,
    a token absent from an item counting 0 (f .5, c .3667, a .1333), restricted to the legal tokens
    and renormalised, (.7333, .2667); counting a missing token as absent (a = .2) would give another
    result. A category absent too: uniform on the legal tokens."""
    m = _m()
    base = m.fit_marginal(_TRAIN)
    assert base.predict(_item("A", ["c", "a"], [0, 0])) == pytest.approx([0.11 / 0.15, 0.04 / 0.15])
    assert base.predict(_item("Z", ["f", "c", "x"], [0, 0, 0])) == pytest.approx([1 / 3, 1 / 3, 1 / 3])


def test_j2_reduction_and_marginal_reduction():
    """R = 1 - KL_theta / KL_ref: 0.7 for (0.3, 1.0), 0 when nothing is gained, negative when the
    model got worse; R_marg uses the marginal base as denominator: 0.75 for (0.2, 0.8)."""
    m = _m()
    assert m.reduction(0.3, 1.0) == pytest.approx(0.7)
    assert m.reduction(1.0, 1.0) == pytest.approx(0.0)
    assert m.reduction(1.5, 1.0) == pytest.approx(-0.5)
    assert m.reduction_marginal(0.2, 0.8) == pytest.approx(0.75)


# ── MDE, CV, indeterminate ────────────────────────────────────────────────────


def test_j2_mde_on_a_worked_example():
    """MDE = (1.645 + .842) (1 - .30) CV sqrt(2) / sqrt(134): the coefficient is 0.21268478567989,
    so 0.1063423928 for CV = 0.5 and 0.1488793500 for CV = 0.70. A r_min in place of (1 - r_min), a
    z of 1.96, or n_T under the root fails."""
    p = _pw()
    assert p.mde(1.0) == pytest.approx(0.21268478567989177, abs=1e-12)
    assert p.mde(0.5) == pytest.approx(0.10634239283994588, abs=1e-12)
    assert p.mde(0.70) == pytest.approx(0.14887934997592422, abs=1e-12)
    assert p.mde(0.5, n_t=67) == pytest.approx(0.5 * 2.487 * 0.7 * math.sqrt(2) / math.sqrt(67), abs=1e-12)


def test_j2_indeterminate_is_mde_above_r_min_over_two():
    """`indeterminate` iff MDE > 0.15 strictly: 0.1488 no, 0.15 exactly no, 0.1510 yes."""
    p = _pw()
    assert not p.is_indeterminate(p.mde(0.70))
    assert p.is_indeterminate(p.mde(0.71)) and p.mde(0.71) == pytest.approx(0.15100619783272315)
    assert not p.is_indeterminate(0.15)
    assert p.is_indeterminate(0.1500001)
    assert p.is_indeterminate(0.2, r_min=0.30) and not p.is_indeterminate(0.2, r_min=0.50)


def test_j2_cv_uses_the_sample_standard_deviation():
    """CV of (1, 2, 3) = 1 / 2 = 0.5 (ddof = 1; ddof = 0 gives 0.408)."""
    p = _pw()
    assert p.cv([1.0, 2.0, 3.0]) == pytest.approx(0.5)
    assert p.cv([5.0, 5.0, 5.0]) == pytest.approx(0.0)


# ── cluster bootstrap ─────────────────────────────────────────────────────────


def test_j2_cluster_rows_one_row_per_cluster_in_text_order():
    """Items of clusters b, a, b: keys (a, b) in text order, sums (2, 4), counts (1, 2)."""
    p = _pw()
    keys, sums, counts = p.cluster_rows([1.0, 2.0, 3.0], ["b", "a", "b"])
    assert list(keys) == ["a", "b"]
    assert list(sums) == [2.0, 4.0] and list(counts) == [1, 2]
    keys, _, _ = p.cluster_rows([1.0] * 3, ["10", "9", "2c2d3c4h"])
    assert list(keys) == sorted(["10", "9", "2c2d3c4h"])


def test_j2_bootstrap_is_the_one_level_draw_of_the_pre_registration():
    """rows (sums 1, 2, 3, 4; counts 2, 1, 2, 1), seed 20270103, 5 resamples: the five weighted
    ratios are (1, 1.25, 2, 5/3, 4/3), from `default_rng(seed).integers(0, 4, size=(5, 4))`; a
    resampling of items inside clusters, a per-row draw loop or another seed changes them."""
    p = _pw()
    sums, counts = [1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 2.0, 1.0]
    got = p.bootstrap_ratio(sums, counts, n_boot=5, seed=20270103)
    assert got == pytest.approx([1.0, 1.25, 2.0, 5 / 3, 4 / 3], abs=1e-12)
    pick = np.random.default_rng(20270103).integers(0, 4, size=(2000, 4))
    full = p.bootstrap_ratio(sums, counts)
    expected = np.array(sums)[pick].sum(axis=1) / np.array(counts)[pick].sum(axis=1)
    assert full == pytest.approx(expected, abs=1e-12)
    assert len(full) == 2000
    assert float(full.mean()) == pytest.approx(1.7554666666666667, abs=1e-12)
    assert float(np.std(full, ddof=1)) == pytest.approx(0.6056190536540108, abs=1e-12)


def test_j2_bootstrap_is_deterministic_and_depends_on_the_seed():
    """Same seed, same samples to the bit; another seed, other samples."""
    p = _pw()
    sums, counts = [1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 2.0, 1.0]
    a = p.bootstrap_ratio(sums, counts, n_boot=50, seed=20270103)
    b = p.bootstrap_ratio(sums, counts, n_boot=50, seed=20270103)
    c = p.bootstrap_ratio(sums, counts, n_boot=50, seed=20270104)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_j2_bootstrap_sees_only_the_cluster_aggregates():
    """Two datasets with the same per-cluster sums and counts but different items inside the
    clusters give identical samples: items are never resampled inside a drawn cluster."""
    p = _pw()
    clusters = ["a", "a", "b", "b", "b"]
    _, s1, c1 = p.cluster_rows([1.0, 3.0, 0.5, 0.5, 2.0], clusters)
    _, s2, c2 = p.cluster_rows([2.0, 2.0, 1.0, 1.0, 1.0], clusters)
    assert list(s1) == list(s2) and list(c1) == list(c2)
    assert np.array_equal(p.bootstrap_ratio(s1, c1, 100, 7), p.bootstrap_ratio(s2, c2, 100, 7))


def test_j2_the_reference_and_the_seeds_share_one_cluster_draw():
    """If the three trained models have exactly 0.4 x the reference KL on every cluster, every
    resample gives R* = 0.6 whatever the draw: R* is computed on the SAME resample for the reference
    and the seeds (independent draws would spread R*). Different seeds with other ratios: the mean
    of the three per-seed R*."""
    p = _pw()
    sums_ref = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    counts = np.array([2.0, 1.0, 2.0, 1.0, 3.0])
    r = p.bootstrap_R(sums_ref, [0.4 * sums_ref] * 3, counts, n_boot=200, seed=20270103)
    assert r == pytest.approx(np.full(200, 0.6), abs=1e-12)
    thetas = [0.2 * sums_ref, 0.4 * sums_ref, 0.6 * sums_ref]
    r = p.bootstrap_R(sums_ref, thetas, counts, n_boot=200, seed=20270103)
    assert r == pytest.approx(np.full(200, 0.6), abs=1e-12)
