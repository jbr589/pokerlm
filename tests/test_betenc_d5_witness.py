"""Judge DJ8 (D5, witnesses) of `pokerlm.betenc.d5.witness` (contract DC6; lesson of the bench F7).

Three DOSES on group roots: NULL (A against A+, the same tree with a bet +1 % and at least +0.01 BB: same tokens, token
index gap 0), INTERMEDIATE (bets at 33 % and 50 % of the pot, gap of 1 step of the token table) and STRONG (33 % and 100 %,
gap >= 2). `nu` is the MEAN of `C_floor` on the nulls (the bias of the max on an estimator that is a mean, not a p95 of 20
values); the IC is a percentile bootstrap over the pairs of the witness (2 000 resamples, seed `D5_WITNESS_SEED`). A null is
CONFORMING when `nu_high x f_joueur <= tau / 4`; the strong witness is ALIVE when the lower bound of the IC of its MEDIAN is at
least `W_FORT = 0.605` BB (fixed, independent of `tau`); the medians must be STRICTLY increasing null < intermediate <
strong; the pilot STOPS the run when `nu_pilot x f_joueur > tau / 4`.

API pinned by these judges (module `pokerlm.betenc.d5.witness`):

- `W_FORT == 0.605`, `WITNESS_PER_DOSE == 12`;
- `null_partner(amount_bb)`; `token_index_gap(a_bb, b_bb)` (distance in `BB_BUCKETS` of the buckets of `collide.bucket_id`);
  `dose_of(a_bb, b_bb)` in `null` / `intermediate` / `strong`;
- `null_mean(values)`; `bootstrap_ci(values, stat="mean" | "median") -> (low, high)`;
- `null_conforming(nu_high, f_joueur, tau)`, `strong_alive(low_of_median)`, `monotone(m_null, m_mid, m_strong)`,
  `pilot_stop(nu_pilot, f_joueur, tau)`;
- `check_witnesses(null, mid, strong, f_joueur, tau) -> {"nu", "nu_ci", "null_ok", "strong_alive", "monotone"}`.

Mutations these judges must catch: a non-monotone witness accepted, a p95 instead of the mean, the pilot stop ignored, the
strong threshold tied to `tau`, a non-strict monotony.
"""

from __future__ import annotations

import pytest

from pokerlm.betenc.d5 import witness as W


def test_constants():
    assert W.W_FORT == 0.605 and W.WITNESS_PER_DOSE == 12


def test_null_partner_is_one_percent_and_at_least_one_hundredth_of_a_bb():
    """13.37 x 1.01 = 13.5037 (the percentage wins); 0.5 x 1.01 = 0.505 < 0.5 + 0.01 (the floor of 0.01 BB wins)."""
    assert W.null_partner(13.37) == pytest.approx(13.5037)
    assert W.null_partner(0.5) == pytest.approx(0.51)


def test_doses_by_token_index_gap():
    """Token table `... 10, 15, 20, 30, 40 ...`: 15 -> 15.15 is gap 0 (null); 13.2 (bucket 15) -> 20 is gap 1; 13.2 -> 30 is
    gap 2 and 13.2 -> 40 is gap 3 (both strong). Mutation: the gap measured on raw amounts, or `>= 3` for strong."""
    assert W.token_index_gap(15.0, 15.15) == 0
    assert W.token_index_gap(13.2, 20.0) == 1
    assert W.token_index_gap(13.2, 30.0) == 2 and W.token_index_gap(13.2, 40.0) == 3
    assert [W.dose_of(15.0, W.null_partner(15.0)), W.dose_of(13.2, 20.0), W.dose_of(13.2, 30.0), W.dose_of(13.2, 40.0)] == [
        "null", "intermediate", "strong", "strong"]
    assert W.token_index_gap(40.0, 13.2) == 3  # symmetric


def test_nu_is_the_mean_not_a_high_quantile():
    """11 zeros and one 3.0: the mean is 0.25, whereas a p95 would be 1.35. Mutation: p95 in place of the mean."""
    assert W.null_mean([0.0] * 11 + [3.0]) == pytest.approx(0.25)


def test_bootstrap_ci_is_deterministic_and_degenerate_on_a_constant():
    sample = [0.1, 0.4, 0.2, 0.9, 0.3, 0.5, 0.2, 0.6, 0.1, 0.7, 0.3, 0.2]
    assert W.bootstrap_ci(sample, "mean") == W.bootstrap_ci(list(sample), "mean")
    low, high = W.bootstrap_ci(sample, "mean")
    assert low < sum(sample) / 12 < high
    assert W.bootstrap_ci([0.3] * 12, "mean") == (pytest.approx(0.3), pytest.approx(0.3))
    assert W.bootstrap_ci([0.3] * 12, "median") == (pytest.approx(0.3), pytest.approx(0.3))


def test_bootstrap_median_is_robust_to_one_outlier_where_the_mean_is_not():
    sample = [0.0] * 11 + [12.0]
    assert W.bootstrap_ci(sample, "median") == (pytest.approx(0.0), pytest.approx(0.0))
    assert W.bootstrap_ci(sample, "mean")[1] > 0.5


def test_null_is_conforming_at_the_exact_bound():
    """`nu_high x f_joueur <= tau / 4`: `0.625 x 2.0 = 1.25 = 5 / 4` conforms, a hair above does not. Mutation: `<` for `<=`."""
    assert W.null_conforming(0.625, 2.0, 5.0) is True
    assert W.null_conforming(0.6250001, 2.0, 5.0) is False
    assert W.null_conforming(0.0, 2.0, 5.0) is True


def test_strong_witness_threshold_is_fixed_not_tau_over_f():
    """`W_FORT = 0.605` BB at the bound; independent of `tau` (`tau / f_joueur` = 3.03 BB here would reject 1.0)."""
    assert W.strong_alive(0.605) is True and W.strong_alive(0.6049999) is False
    got = W.check_witnesses([0.1] * 12, [0.5] * 12, [1.0] * 12, f_joueur=1.6523, tau=5.0)
    assert got["strong_alive"] is True
    assert W.check_witnesses([0.1] * 12, [0.5] * 12, [1.0] * 12, f_joueur=1.6523, tau=1.0)["strong_alive"] is True


def test_monotony_is_strict():
    """Equal medians, or any inversion, break it. Mutation: a non-monotone witness accepted, `<=` in place of `<`."""
    assert W.monotone(0.1, 0.5, 1.0) is True
    assert W.monotone(0.1, 0.1, 1.0) is False
    assert W.monotone(0.1, 1.0, 1.0) is False
    assert W.monotone(0.5, 0.1, 1.0) is False
    assert W.monotone(0.1, 1.0, 0.5) is False


def test_pilot_stop_is_strictly_above_the_quarter_of_tau():
    """`nu_pilot x f_joueur > tau / 4`: exactly 1.25 does not stop, 1.25 + a hair stops. Mutation: the stop ignored."""
    assert W.pilot_stop(0.625, 2.0, 5.0) is False
    assert W.pilot_stop(0.6251, 2.0, 5.0) is True


def test_check_witnesses_on_literal_samples():
    ok = W.check_witnesses([0.1] * 12, [0.5] * 12, [1.0] * 12, f_joueur=2.0, tau=5.0)
    assert ok["nu"] == pytest.approx(0.1) and ok["null_ok"] and ok["strong_alive"] and ok["monotone"]
    noisy = W.check_witnesses([0.7] * 12, [0.9] * 12, [1.2] * 12, f_joueur=2.0, tau=5.0)
    assert noisy["null_ok"] is False and noisy["monotone"] is True          # 0.7 x 2 = 1.4 > 1.25
    mute = W.check_witnesses([0.1] * 12, [0.2] * 12, [0.5] * 12, f_joueur=2.0, tau=5.0)
    assert mute["strong_alive"] is False                                      # 0.5 < 0.605
    flat = W.check_witnesses([0.1] * 12, [0.5] * 12, [0.5] * 12, f_joueur=2.0, tau=5.0)
    assert flat["monotone"] is False
