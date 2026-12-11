"""Judge K3 of the solver-distillation experiment (tranche 2): the decision rule, a pure function.

Written BEFORE the implementation: RED until `pokerlm.distill.decide` exists (each test imports it inside
its body). Rule of the pre-registration (`[decision]`, tag `distill-prereg`, unchanged by the amendments):

* C1, the single primary test: `R = mean over the 3 training seeds of (1 - KL_theta / KL_ref)` on T;
  H0 `R <= r_min = 0.30`; one-sided bootstrap p `(1 + #{R* <= r_min}) / (B + 1)`; the sign of
  `R(seed) - r_min` must be the same on the three seeds, otherwise `p = 1` (an `R(seed) - r_min = 0` counts as
  a negative sign). Significant when `p <= alpha = 0.05` (Holm over 1);
* five vetoes G0, G0b, G1, G2, G9 (non-inferiority): `p = (1 + #{d* >= margin}) / (B + 1)`, Holm at 0.05 over
  the FIVE; a veto is raised when its adjusted p is above 0.05;
* verdict, first match wins: (1) a named stop -> no verdict; (2) indeterminate; (3) a failed seed at the
  verdict tier -> `below_threshold`; (4) NOT (C1 significant AND R > r_min) -> `below_threshold`; (5) C1
  significant AND R > r_min AND a raised veto -> `gain_vetoed`; (6) otherwise `pass`.

Interface chosen by this judge (the contract of phase 2, `decide` module; every function is pure):

* `holm_adjust(pvalues) -> list[float]` in the input order, capped at 1;
* `c1_pvalue(boot_r, seed_r, r_min=0.30) -> float`: `boot_r` the resampled `R*`, `seed_r` the three `R(seed)`;
* `veto_pvalue(boot_d, margin) -> float`: `boot_d` the resampled degradations `d*`;
* `reductions(kl_theta, kl_ref, kl_marginal) -> {"R", "R_marg", "R_seeds"}`: `kl_theta` one KL per seed;
* `decide(*, c1_p, R, veto_p, failed_seeds=(), indeterminate=False, stop=None, alpha=0.05, r_min=0.30) -> dict`
  with the keys `verdict` (`pass`, `below_threshold`, `gain_vetoed`, `indeterminate`, or `None` after a named
  stop), `stop`, `failed_seeds` (a list), `c1` (`p`, `R`, `significant`), `vetoes` (per guard `p`, `p_adj`,
  `raised`); `veto_p` maps the five guards to their raw p;
* `render_report(decision) -> str` and `decision_json(decision) -> str` (the content of `decision.json`,
  newline-terminated): byte-identical from one call to the next, no clock, no path.
"""

from __future__ import annotations

import copy
import json

import pytest

GUARDS = ("G0", "G0b", "G1", "G2", "G9")
VERDICTS = ("pass", "below_threshold", "gain_vetoed", "indeterminate")


def _d():
    from pokerlm.distill import decide

    return decide


def _all(p):
    return {g: p for g in GUARDS}


def _run(**kw):
    args = dict(c1_p=0.001, R=0.45, veto_p=_all(0.001))
    args.update(kw)
    return _d().decide(**args)


# ---------------------------------------------------------------------------------------------- the p-values


def test_holm_on_five_literal_p_values():
    """Mutation: Bonferroni (every p x 5), no running maximum (the 0.04 of rank 4 would give 0.08 < 0.09), a
    family of 4 or 6, or the adjusted values returned in rank order instead of the input order. By hand: sorted
    0.005, 0.01, 0.03, 0.04, 0.2 -> x5, x4, x3, x2, x1 = 0.025, 0.04, 0.09, 0.08 -> 0.09, 0.2."""
    got = _d().holm_adjust([0.01, 0.04, 0.03, 0.005, 0.2])
    assert got == pytest.approx([0.04, 0.09, 0.09, 0.025, 0.2], abs=1e-12)
    assert _d().holm_adjust([0.5, 0.9]) == pytest.approx([1.0, 1.0])  # capped at 1


def test_c1_p_value_counts_replicates_at_or_below_r_min_and_adds_one():
    """Mutation: `(count) / B` (no +1), `<` instead of `<=` (the four replicates equal to 0.30 must count), the
    wrong tail (`>=`), or a threshold other than r_min. 999 replicates, 9 of them <= 0.30 -> (1 + 9) / 1000."""
    boot = [0.3] * 4 + [0.1] * 5 + [0.5] * 990
    assert len(boot) == 999
    assert _d().c1_pvalue(boot, [0.40, 0.45, 0.50]) == pytest.approx(0.01, abs=1e-12)
    assert _d().c1_pvalue(boot, [0.40, 0.45, 0.50], r_min=0.30) == pytest.approx(0.01, abs=1e-12)
    assert _d().c1_pvalue([0.9] * 999, [0.4, 0.45, 0.5]) == pytest.approx(0.001, abs=1e-12)  # (1 + 0) / 1000


@pytest.mark.parametrize(
    "seed_r",
    [[0.40, 0.45, 0.29], [0.29, 0.45, 0.50], [0.40, 0.30, 0.50]],
    ids=["third-seed-below", "first-seed-below", "one-seed-exactly-at-r-min"],
)
def test_c1_is_not_significant_when_the_sign_differs_across_the_three_seeds(seed_r):
    """Mutation: the same-sign rule dropped (the replicates alone would give p = 0.001), or an exact `R(seed) -
    r_min = 0` counted as positive (the third case: 0.30 is a NEGATIVE sign, so 0.40 / 0.30 / 0.50 differ)."""
    assert _d().c1_pvalue([0.9] * 999, seed_r) == 1.0


def test_c1_with_three_negative_seeds_keeps_its_bootstrap_p_value():
    """Mutation: `p = 1` forced whenever a seed is not above r_min (the rule is 'same sign', and three negative
    signs are the same sign): 499 of 999 replicates <= 0.30 -> (1 + 499) / 1000."""
    boot = [0.2] * 499 + [0.9] * 500
    assert _d().c1_pvalue(boot, [0.2, 0.3, 0.1]) == pytest.approx(0.5, abs=1e-12)


def test_veto_p_value_counts_replicates_at_or_above_the_margin():
    """Mutation: the wrong tail (`<=`), `>` instead of `>=` (the replicate exactly at the margin counts), the
    +1 dropped, or a margin of 0. 199 replicates, 3 of them >= 0.05 -> (1 + 3) / 200 = 0.02."""
    boot = [0.05, 0.06, 0.07] + [0.0] * 196
    assert len(boot) == 199
    assert _d().veto_pvalue(boot, 0.05) == pytest.approx(0.02, abs=1e-12)


def test_reductions_on_a_numbered_example():
    """Mutation: `KL_ref / KL_theta - 1`, the marginal base used for R, the reference used for R_marg, a mean of
    the KLs taken before the ratio of the wrong quantity. By hand, KL_ref = 0.50, KL_M = 0.40, seeds
    0.30 / 0.25 / 0.20: R_seeds = 0.4, 0.5, 0.6, R = 0.5; R_marg_seeds = 0.25, 0.375, 0.5, R_marg = 0.375."""
    got = _d().reductions([0.30, 0.25, 0.20], 0.50, 0.40)
    assert got["R_seeds"] == pytest.approx([0.4, 0.5, 0.6], abs=1e-12)
    assert got["R"] == pytest.approx(0.5, abs=1e-12)
    assert got["R_marg"] == pytest.approx(0.375, abs=1e-12)
    worse = _d().reductions([0.6, 0.6, 0.6], 0.50, 0.40)
    assert worse["R"] == pytest.approx(-0.2, abs=1e-12)  # a student worse than the reference has a negative R


# ---------------------------------------------------------------------------------------------- the verdict


def test_pass_when_c1_is_significant_above_r_min_and_no_veto_is_raised():
    """Mutation: a `pass` that ignores the vetoes, the closed vocabulary left (a typo such as `passed`)."""
    out = _run()
    assert out["verdict"] == "pass"
    assert out["c1"]["significant"] is True
    assert out["c1"]["p"] == pytest.approx(0.001)
    assert out["c1"]["R"] == pytest.approx(0.45)
    assert all(out["vetoes"][g]["raised"] is False for g in GUARDS)
    assert out["vetoes"]["G0"]["p"] == pytest.approx(0.001)
    assert out["vetoes"]["G0"]["p_adj"] == pytest.approx(0.005)  # Holm over 5: 5 x 0.001


def test_below_threshold_when_c1_is_not_significant_even_if_a_veto_is_raised():
    """Mutation: `gain_vetoed` returned whenever a veto is raised (rule 4 comes BEFORE rule 5: a gain that is not
    significant is never 'vetoed'); the raised veto must still be REPORTED."""
    veto_p = _all(0.001)
    veto_p["G9"] = 0.9
    out = _run(c1_p=0.20, veto_p=veto_p)
    assert out["verdict"] == "below_threshold"
    assert out["c1"]["significant"] is False
    assert out["vetoes"]["G9"]["raised"] is True


@pytest.mark.parametrize("R, expected", [(0.30, "below_threshold"), (0.2999, "below_threshold"), (0.3001, "pass")])
def test_r_must_be_strictly_above_r_min_even_when_the_p_value_is_tiny(R, expected):
    """Mutation: the condition `R > r_min` dropped or written `>=` (R = 0.30 exactly is below the threshold)."""
    assert _run(R=R)["verdict"] == expected


def test_gain_vetoed_when_c1_is_significant_and_one_veto_is_raised():
    """Mutation: raised vetoes ignored, or all five reported as raised. G9 raw p = 0.4 is raised; the four others
    (raw 0.001, Holm 0.005) are not."""
    veto_p = _all(0.001)
    veto_p["G9"] = 0.4
    out = _run(veto_p=veto_p)
    assert out["verdict"] == "gain_vetoed"
    assert [g for g in GUARDS if out["vetoes"][g]["raised"]] == ["G9"]
    assert out["vetoes"]["G9"]["p_adj"] == pytest.approx(0.4)


def test_holm_over_the_five_vetoes_raises_what_each_raw_p_value_alone_would_clear():
    """Mutation: raw p-values compared with alpha (no Holm): five p = 0.02 are each below 0.05, but the Holm
    adjusted value is 5 x 0.02 = 0.10 > 0.05, so every veto is raised and the verdict is `gain_vetoed`."""
    out = _run(veto_p=_all(0.02))
    assert out["verdict"] == "gain_vetoed"
    assert all(out["vetoes"][g]["raised"] for g in GUARDS)
    assert all(out["vetoes"][g]["p_adj"] == pytest.approx(0.10) for g in GUARDS)


def test_the_alpha_boundary_is_inclusive_for_c1_and_for_the_adjusted_vetoes():
    """Mutation: `<` instead of `<=` (the rule says non-inferior / significant when the p is <= 0.05). Five raw
    p = 0.01 give an adjusted 0.05 exactly: not raised; C1 p = 0.05 exactly is significant; 0.0501 is not."""
    assert _run(veto_p=_all(0.01))["verdict"] == "pass"
    assert _run(c1_p=0.05)["verdict"] == "pass"
    assert _run(c1_p=0.0501)["verdict"] == "below_threshold"


def test_a_failed_seed_gives_below_threshold_and_is_named():
    """Mutation: a failed seed ignored, or not named in the decision (precedent: a failed run counts as
    pass = false). Priority 3 sits above the gain_vetoed / pass rules, so even the best numbers lose."""
    out = _run(failed_seeds=[2])
    assert out["verdict"] == "below_threshold"
    assert out["failed_seeds"] == [2]
    veto_p = _all(0.001)
    veto_p["G1"] = 0.9
    assert _run(failed_seeds=[1], veto_p=veto_p)["verdict"] == "below_threshold"  # not gain_vetoed
    assert _run()["failed_seeds"] == []


def test_indeterminate_wins_over_every_later_rule_and_a_named_stop_wins_over_it():
    """Mutation: the priority order changed. `indeterminate` (MDE too large, or no configuration passes on V) is
    reported even with excellent numbers or a failed seed; a NAMED STOP is no verdict at all (verdict `None`,
    the stop is carried), even when `indeterminate` is also true."""
    assert _run(indeterminate=True)["verdict"] == "indeterminate"
    assert _run(indeterminate=True, failed_seeds=[0])["verdict"] == "indeterminate"
    stopped = _run(indeterminate=True, stop="items outside legal: 3 % > 2 %")
    assert stopped["verdict"] is None
    assert stopped["stop"] == "items outside legal: 3 % > 2 %"
    assert _run()["stop"] is None


def test_every_combination_leads_to_a_member_of_the_closed_vocabulary():
    """Mutation: a combination that falls through to a value outside the vocabulary (or raises). 2 x 2 x 3 x 2
    combinations of C1, R, vetoes and failed seed."""
    for c1_p in (0.001, 0.2):
        for R in (0.2, 0.45):
            for veto in (0.001, 0.02, 0.9):
                for failed in ([], [1]):
                    out = _run(c1_p=c1_p, R=R, veto_p=_all(veto), failed_seeds=failed)
                    assert out["verdict"] in VERDICTS


def test_decide_does_not_modify_its_inputs():
    """Mutation: the p-value mapping or the failed-seed list edited in place (Holm done on the caller's dict)."""
    veto_p = {"G0": 0.3, "G0b": 0.001, "G1": 0.02, "G2": 0.001, "G9": 0.04}
    failed = [1]
    before = (copy.deepcopy(veto_p), copy.deepcopy(failed))
    _d().decide(c1_p=0.01, R=0.4, veto_p=veto_p, failed_seeds=failed)
    assert (veto_p, failed) == before


# ---------------------------------------------------------------------------------------------- the reports


def test_report_and_decision_json_are_byte_identical_and_independent_of_dict_order():
    """Mutation: a clock, a path, a set or a dict iteration order in the output (the report must be pure,
    byte-identical when produced twice). The same inputs with the vetoes given in another insertion order must give
    the same bytes; `decision.json` is the decision itself."""
    forward = {"G0": 0.3, "G0b": 0.001, "G1": 0.02, "G2": 0.001, "G9": 0.04}
    backward = dict(reversed(list(forward.items())))
    one = _d().decide(c1_p=0.01, R=0.4, veto_p=forward, failed_seeds=[])
    two = _d().decide(c1_p=0.01, R=0.4, veto_p=backward, failed_seeds=[])
    assert _d().render_report(one) == _d().render_report(one) == _d().render_report(two)
    assert _d().decision_json(one) == _d().decision_json(one) == _d().decision_json(two)
    text = _d().decision_json(one)
    assert text.endswith("\n")
    assert json.loads(text) == one
    report = _d().render_report(one)
    assert one["verdict"] in report
    assert all(g in report for g in GUARDS)
    assert isinstance(report, str) and report.endswith("\n")
