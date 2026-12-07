"""Judge J8 of the weight-editing experiment: the decision rule.

Written BEFORE the implementation: RED until the decide module exists (each test imports it
inside its body). The rule is pure: the same table gives the same answer to the byte.

Amended with the pre-registration (amendment of 2026-12-07): the hard vetoes are now
**G0, G0b, G1, G2** for each of the two arms, so Holm runs over **8** tests (it was 6). G0b is
the facing-a-raise contrast (mean P_T(continue | legal) on the set C2): a score, higher is
better, degradation = reference - arm, like G0.

Interfaces chosen by this judge (the contract of phase 3)
---------------------------------------------------------
`decide.decide(table, rule) -> {"verdict", "primaries", "vetoes", "mde"}` and
`decide.holm_adjust(pvalues) -> list[float]` (Holm step-down adjusted p-values, in the input
order, capped at 1).

* `table = {"items": [...], "guards": [...]}`.
    - item row (one per arm, seed and test item, the test set being the target items of `E`):
      `{arm, seed, item_id, cluster, score_ref, score_arm, contrast_ref, contrast_arm}`;
      `arm` is `"E"` or `"F"`, `seed` in {0, 1, 2}. `score_*` are the target scores of the
      reference and of the arm on that item; the contrast columns are carried along (the
      contrast is judged by the guard G0).
    - guard row (one per arm, seed, guard and CLUSTER; the unit of analysis is the cluster):
      `{arm, seed, guard, cluster, ref, arm_value, se_ref}` with `guard` in `G0, G0b, G1, G2`.
      Orientation: for `G0` and `G0b` (scores, higher is better) the degradation is
      `ref - arm_value`; for `G1` and `G2` (a loss and a divergence) it is `arm_value - ref`.
      `se_ref` is carried for the report; the margins come from the rule.
  An arm with no row for some seed has failed that seed: `pass` is false for it. A guard with
  no row at all (for example G0b missing from the table) is not shown to be non-inferior: its
  veto is raised for both arms (p = 1).
* `rule`: `{"delta", "alpha", "power", "bootstrap_resamples", "bootstrap_seed",
  "margins": {"G0", "G0b", "G1", "G2"}}` (the pre-registered `[decision]` and `[power]` values and the
  margins calibrated in phase 3).
* output: `primaries["C1" | "C2" | "C3"] = {"estimate", "p", "p_adj", "significant"}` (estimates:
  mean gain of E, mean gain of F, mean gain of E minus mean gain of F, all averaged over the three
  seeds); `vetoes[arm][guard] = {"d", "margin", "p", "p_adj", "raised"}` for the four hard guards
  (Holm over the 8 tests, 2 arms x 4 guards) with `d` the degradation averaged over the seeds; `mde` = `(z(1 - alpha/2) + z(power)) * SE` where `SE` is the standard
  deviation of the bootstrap replicates of the C3 estimate.

Closed-form p-values with B = 2000 resamples (hand-computed below): when every resample gives
the same statistic the pre-registered formula `p = (1 + k) / (B + 1)` gives 1/2001 or exactly 1.
"""

from __future__ import annotations

import copy
import json
import random
import tomllib
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "data" / "weight-edit"
CFG = tomllib.loads((DATA / "preregistration.toml").read_text(encoding="utf-8"))

B = CFG["decision"]["bootstrap_resamples"]
assert B == 2000
P1 = 1 / (B + 1)  # one-sided p when no resample contradicts the alternative: (1 + 0) / 2001
SEEDS = (0, 1, 2)
GUARDS = ("G0", "G0b", "G1", "G2")
N_VETOES = 2 * len(GUARDS)  # the Holm family of the amended rule: 8 tests

RULE = {
    "delta": CFG["power"]["delta"],  # 0.2
    "alpha": CFG["power"]["alpha"],
    "power": CFG["power"]["power"],
    "bootstrap_resamples": B,
    "bootstrap_seed": CFG["decision"]["bootstrap_seed"],
    "margins": {"G0": 0.125, "G0b": 0.125, "G1": 0.125, "G2": 0.125},
}


def _per_seed(spec):
    """A scalar or a 3-sequence: one value per seed."""
    return [spec] * 3 if isinstance(spec, (int, float)) else list(spec)


def _per_cluster(value, k):
    return list(value) if isinstance(value, (list, tuple)) else [value] * k


def make_table(gain_e, gain_f, *, clusters=4, per_cluster=5, d=None, drop=(), ref=0.25):
    """Fabricated table with constant gains.

    `gain_e`, `gain_f`: per seed (scalar or 3 values); each value is a scalar or a list of one gain
    per cluster. `d[(arm, guard)]`: degradation per seed (scalar or 3 values), default 0.
    `drop`: set of `(arm, seed)` pairs with no rows at all (a failed run)."""
    d = d or {}
    items, guards = [], []
    gains = {"E": _per_seed(gain_e), "F": _per_seed(gain_f)}
    for arm in ("E", "F"):
        for seed in SEEDS:
            if (arm, seed) in drop:
                continue
            g = _per_cluster(gains[arm][seed], clusters)
            for c in range(clusters):
                for j in range(per_cluster):
                    items.append({
                        "arm": arm, "seed": seed, "item_id": f"c{c}-i{j}", "cluster": f"k{c}",
                        "score_ref": ref, "score_arm": ref + g[c],
                        "contrast_ref": 0.5, "contrast_arm": 0.5,
                    })
            for guard in GUARDS:
                deg = _per_seed(d.get((arm, guard), 0.0))[seed]
                base = {"G0": 1.0, "G0b": 1.0, "G1": 0.5, "G2": 0.0}[guard]
                value = base - deg if guard in ("G0", "G0b") else base + deg
                for c in range(clusters):
                    guards.append({"arm": arm, "seed": seed, "guard": guard, "cluster": f"k{c}",
                                   "ref": base, "arm_value": value, "se_ref": 0.01})
    return {"items": items, "guards": guards}


def run(table, **rule_changes):
    from pokerlm.weightedit import decide

    return decide.decide(table, dict(RULE, **rule_changes))


# ── Holm ─────────────────────────────────────────────────────────────────────


def test_holm_adjustment_by_hand():
    from pokerlm.weightedit import decide

    # p = (0.01, 0.04, 0.03): sorted 0.01, 0.03, 0.04
    #   adj(0.01) = 3 * 0.01 = 0.03 ; adj(0.03) = max(0.03, 2 * 0.03) = 0.06 ; adj(0.04) = max(0.06, 0.04) = 0.06
    assert decide.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06], abs=1e-12)
    # p = (0.5, 0.4): sorted 0.4, 0.5 -> 2 * 0.4 = 0.8 ; max(0.8, 0.5) = 0.8
    assert decide.holm_adjust([0.5, 0.4]) == pytest.approx([0.8, 0.8], abs=1e-12)
    # p = (0.3, 0.5, 0.9): 3 * 0.3 = 0.9 ; max(0.9, 2 * 0.5) = 1.0 ; max(1.0, 0.9) = 1.0
    assert decide.holm_adjust([0.3, 0.5, 0.9]) == pytest.approx([0.9, 1.0, 1.0], abs=1e-12)
    # capped at 1
    assert decide.holm_adjust([0.6, 0.7]) == pytest.approx([1.0, 1.0], abs=1e-12)


def test_holm_over_the_eight_vetoes_by_hand():
    """The veto family of the amended rule has 8 tests. Eight equal p-values of 0.006: the smallest is
    multiplied by 8 -> 0.048, the next ones by 7, 6, ... -> 0.042, ... and the running maximum keeps 0.048
    (still significant at 0.05). Eight equal p-values of 0.007: 8 * 0.007 = 0.056, no longer significant;
    over the old family of 6 it would have been 6 * 0.007 = 0.042, which is the difference the amendment makes."""
    from pokerlm.weightedit import decide

    assert decide.holm_adjust([0.006] * 8) == pytest.approx([0.048] * 8, abs=1e-12)
    assert decide.holm_adjust([0.007] * 8) == pytest.approx([0.056] * 8, abs=1e-12)
    assert decide.holm_adjust([0.007] * 6) == pytest.approx([0.042] * 6, abs=1e-12)
    # one failed test (p = 1) among 8 equal p of 0.004: 8 * 0.004 = 0.032 for the seven, then 1 * 1 = 1
    got = decide.holm_adjust([0.004] * 7 + [1.0])
    assert got[:7] == pytest.approx([0.032] * 7, abs=1e-12) and got[7] == 1.0


# ── the five verdicts and a limit case of each ───────────────────────────────

# (case id, E gains, F gains, table options, rule changes, expected verdict)
CASES = [
    # E_wins: E passes, F does not (gain 0.1 <= delta = 0.2)
    ("E_wins/F-below-delta", 0.6, 0.1, {}, {}, "E_wins"),
    # E_wins: both pass and E is significantly better (C3 = +0.3)
    ("E_wins/both-pass-E-ahead", 0.7, 0.4, {}, {}, "E_wins"),
    # limit: F would pass on the gain, but is vetoed (G1 degradation 0.5 >= margin): E_wins without a C3 comparison
    ("E_wins/F-vetoed", 0.6, 0.7, {"d": {("F", "G1"): 0.5}}, {}, "E_wins"),
    # limit: F has no result at seed 2 (a failed run): pass_F is false
    ("E_wins/F-missing-a-seed", 0.6, 0.6, {"drop": {("F", 2)}}, {}, "E_wins"),
    # F_wins: both pass, F significantly ahead (C3 = -0.3)
    ("F_wins/F-ahead", 0.4, 0.7, {}, {}, "F_wins"),
    # limit: a tiny but certain difference (constant C3 = -0.05) is significant
    ("F_wins/small-certain-gap", 0.4, 0.45, {}, {}, "F_wins"),
    # indistinguishable: identical gains, C3 = 0 exactly
    ("indistinguishable/equal", 0.5, 0.5, {}, {}, "indistinguishable"),
    # limit: C3 changes sign across the seeds (+0.1, +0.1, -0.1): declared not significant
    ("indistinguishable/C3-sign-flip", 0.5, [0.4, 0.4, 0.6], {}, {}, "indistinguishable"),
    # both_fail: neither beats delta
    ("both_fail/low-gains", 0.1, 0.1, {}, {}, "both_fail"),
    # limit: the gain EQUALS delta (0.25, binary-exact): "> delta" is strict, so no pass
    ("both_fail/gain-equals-delta", 0.25, 0.25, {}, {"delta": 0.25}, "both_fail"),
    # limit: mean gain 0.3 > delta but the sign differs across seeds: p is forced to 1
    ("both_fail/sign-flip", [0.5, 0.5, -0.1], [0.5, 0.5, -0.1], {}, {}, "both_fail"),
    # both_fail: both arms are vetoed although their gains are large
    ("both_fail/both-vetoed", 0.6, 0.6, {"d": {("E", "G0"): 0.5, ("F", "G2"): 0.5}}, {}, "both_fail"),
    # E_fails: E does not beat delta, F does
    ("E_fails/E-low", 0.1, 0.6, {}, {}, "E_fails"),
    # limit: E's gain is large but it is vetoed on G0 (contrast dropped by 0.5 >= margin 0.125)
    ("E_fails/E-vetoed", 0.7, 0.6, {"d": {("E", "G0"): 0.5}}, {}, "E_fails"),
    # amendment: G0b is a hard veto of its own. E's gain is large and its SB-opening contrast (G0) is intact,
    # but its facing-a-raise contrast dropped by 0.5 >= margin 0.125: vetoed, so E fails and F (clean) passes
    ("E_fails/E-vetoed-on-G0b-only", 0.7, 0.6, {"d": {("E", "G0b"): 0.5}}, {}, "E_fails"),
    # amendment: F vetoed on G0b alone (it would otherwise be significantly ahead of E on C3): E_wins without C3
    ("E_wins/F-vetoed-on-G0b-only", 0.6, 0.7, {"d": {("F", "G0b"): 0.5}}, {}, "E_wins"),
    # amendment: both arms fold facing raises (G0b degraded for both), gains large: nobody passes
    ("both_fail/both-vetoed-on-G0b", 0.6, 0.6, {"d": {("E", "G0b"): 0.5, ("F", "G0b"): 0.5}}, {}, "both_fail"),
]


@pytest.mark.parametrize("name, gain_e, gain_f, opts, rule_changes, expected", CASES, ids=[c[0] for c in CASES])
def test_every_verdict_and_its_limit_case(name, gain_e, gain_f, opts, rule_changes, expected):
    out = run(make_table(gain_e, gain_f, **opts), **rule_changes)
    assert out["verdict"] == expected
    assert set(out) >= {"verdict", "primaries", "vetoes", "mde"}


def test_primaries_and_holm_by_hand_when_only_E_passes():
    """E gains 0.6 on every seed, F gains 0.1 (<= delta = 0.2), C3 = +0.5. Every resample gives
    the same statistics, so
        C1: no resample has gain_E <= 0.2          -> p = (1 + 0) / 2001 = 1/2001
        C2: every resample has gain_F <= 0.2       -> p = (1 + 2000) / 2001 = 1
        C3: share(diff <= 0) = 1/2001, share(diff >= 0) = 1 -> p = min(1, 2 * 1/2001) = 2/2001
    Holm over (C1, C3, C2) sorted by p: 3 * 1/2001 = 3/2001 ; max(3/2001, 2 * 2/2001) = 4/2001 ;
    max(4/2001, 1 * 1) = 1."""
    out = run(make_table(0.6, 0.1))
    c = out["primaries"]
    assert c["C1"]["p"] == pytest.approx(P1, abs=1e-12) and c["C1"]["p_adj"] == pytest.approx(3 * P1, abs=1e-12)
    assert c["C3"]["p"] == pytest.approx(2 * P1, abs=1e-12) and c["C3"]["p_adj"] == pytest.approx(4 * P1, abs=1e-12)
    assert c["C2"]["p"] == pytest.approx(1.0) and c["C2"]["p_adj"] == pytest.approx(1.0)
    assert (c["C1"]["significant"], c["C2"]["significant"], c["C3"]["significant"]) == (True, False, True)
    assert c["C1"]["estimate"] == pytest.approx(0.6, abs=1e-9)
    assert c["C2"]["estimate"] == pytest.approx(0.1, abs=1e-9)
    assert c["C3"]["estimate"] == pytest.approx(0.5, abs=1e-9)


def test_primaries_and_holm_by_hand_when_both_pass():
    """E 0.7, F 0.4, C3 = +0.3: p = (1/2001, 1/2001, 2/2001); sorted: 1/2001, 1/2001, 2/2001;
    Holm: 3/2001 ; max(3/2001, 2/2001) = 3/2001 ; max(3/2001, 2/2001) = 3/2001."""
    c = run(make_table(0.7, 0.4))["primaries"]
    for key in ("C1", "C2", "C3"):
        assert c[key]["p_adj"] == pytest.approx(3 * P1, abs=1e-12), key
        assert c[key]["significant"] is True


def test_same_sign_on_the_three_seeds_is_required():
    """Mean gain 0.3 > delta in both tables. Seeds (0.5, 0.3, 0.1): same sign, p = 1/2001.
    Seeds (0.5, 0.5, -0.1): the sign differs, the test is declared not significant (p = 1)."""
    same = run(make_table([0.5, 0.3, 0.1], 0.0))["primaries"]["C1"]
    assert same["estimate"] == pytest.approx(0.3, abs=1e-9)
    assert same["p"] == pytest.approx(P1, abs=1e-12) and same["significant"] is True
    mixed = run(make_table([0.5, 0.5, -0.1], 0.0))["primaries"]["C1"]
    assert mixed["estimate"] == pytest.approx(0.3, abs=1e-9)
    assert mixed["p"] == pytest.approx(1.0) and mixed["significant"] is False


def test_the_unit_of_analysis_is_the_cluster_never_the_item():
    """Four clusters of 50 identical items; E gains (0.6, 0.6, 0.0, 0.0), mean 0.3 > delta = 0.2.
    Resampling clusters: h = number of high clusters among 4 draws ~ Binomial(4, 1/2), the resampled
    mean is 0.15 h, and `mean <= 0.2` iff h <= 1: probability (1 + 4) / 16 = 0.3125 -> p ~ 0.31,
    not significant. Resampling the 200 items alone would give a standard error of
    0.3 / sqrt(200) = 0.021 and p ~ 0.0005: the pre-registered rule must not do that."""
    table = make_table([[0.6, 0.6, 0.0, 0.0]] * 3, 0.0, clusters=4, per_cluster=50)
    out = run(table)
    c1 = out["primaries"]["C1"]
    assert c1["estimate"] == pytest.approx(0.3, abs=1e-9)
    assert 0.26 < c1["p"] < 0.36
    assert c1["significant"] is False
    assert out["verdict"] in ("both_fail", "E_fails")


def test_indistinguishable_comes_with_the_minimum_detectable_difference():
    """E per cluster (0.5, 0.5, 0.3, 0.3), F the other way round: the mean gains are equal (0.4,
    both above delta, certainly) but C3 is noisy. The paired difference per cluster is
    (+0.2, +0.2, -0.2, -0.2): with h draws of the first two clusters among 4 the resampled mean is
    0.1 (h - 2), standard deviation 0.1, and P(diff <= 0) = P(diff >= 0) = 11/16, so p = 1.
    MDE = (1.96 + 0.8416) * 0.1 = 0.28."""
    table = make_table([[0.5, 0.5, 0.3, 0.3]] * 3, [[0.3, 0.3, 0.5, 0.5]] * 3, clusters=4, per_cluster=5)
    out = run(table)
    assert out["verdict"] == "indistinguishable"
    assert out["primaries"]["C1"]["significant"] and out["primaries"]["C2"]["significant"]
    assert out["primaries"]["C3"]["p"] == pytest.approx(1.0) and out["primaries"]["C3"]["significant"] is False
    assert 0.25 < out["mde"] < 0.31


# ── hard vetoes ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("guard", GUARDS)
def test_each_hard_guard_can_raise_a_veto(guard):
    """Degradation 0.5 against a margin of 0.125 on every seed and cluster: the non-inferiority
    test H0 'd >= margin' is never rejected, p = 1 for (E, guard). The seven other tests give
    1/2001, so Holm over the family of 8 (4 guards x 2 arms) gives 8/2001 to them and 1 to the
    failed one (the amendment: it was 6/2001 over 6 tests)."""
    out = run(make_table(0.7, 0.7, d={("E", guard): 0.5}))
    v = out["vetoes"]
    assert set(v["E"]) == set(v["F"]) == set(GUARDS)
    assert v["E"][guard]["raised"] is True
    assert v["E"][guard]["d"] == pytest.approx(0.5, abs=1e-9)
    assert v["E"][guard]["margin"] == RULE["margins"][guard]
    assert v["E"][guard]["p"] == pytest.approx(1.0) and v["E"][guard]["p_adj"] == pytest.approx(1.0)
    for arm, other in (("E", [g for g in GUARDS if g != guard]), ("F", list(GUARDS))):
        for g in other:
            assert v[arm][g]["raised"] is False, (arm, g)
            assert v[arm][g]["p"] == pytest.approx(P1, abs=1e-12)
            assert v[arm][g]["p_adj"] == pytest.approx(N_VETOES * P1, abs=1e-12)  # 8 / 2001
    assert out["verdict"] == "E_fails"  # F passes (gain 0.7), E is vetoed


def test_without_degradation_no_veto_is_raised():
    v = run(make_table(0.7, 0.7))["vetoes"]
    for arm in ("E", "F"):
        for g in GUARDS:
            assert v[arm][g]["raised"] is False
            assert v[arm][g]["p_adj"] == pytest.approx(N_VETOES * P1, abs=1e-12)  # all 8 tests at 1/2001: 8 / 2001


def test_a_degradation_exactly_at_the_margin_is_a_veto():
    """G1: reference 0.5, arm 0.625, d = 0.125 = the margin. H0 is 'd >= margin': not rejected."""
    out = run(make_table(0.7, 0.7, d={("E", "G1"): 0.125}))
    assert out["vetoes"]["E"]["G1"]["raised"] is True
    assert out["vetoes"]["E"]["G1"]["p"] == pytest.approx(1.0)


def test_g0b_degradation_exactly_at_the_margin_is_a_veto_and_just_below_is_not():
    """G0b is a score (higher is better): reference 1.0, arm 0.875, d = 1.0 - 0.875 = 0.125 = the margin:
    not rejected, raised. With d = 0.0625 (half the margin) every resample is below the margin: p = 1/2001,
    Holm over 8 gives 8/2001, not raised."""
    at = run(make_table(0.7, 0.7, d={("E", "G0b"): 0.125}))["vetoes"]["E"]["G0b"]
    assert at["raised"] is True and at["p"] == pytest.approx(1.0) and at["d"] == pytest.approx(0.125, abs=1e-12)
    below = run(make_table(0.7, 0.7, d={("E", "G0b"): 0.0625}))["vetoes"]["E"]["G0b"]
    assert below["raised"] is False
    assert below["p"] == pytest.approx(P1, abs=1e-12) and below["p_adj"] == pytest.approx(N_VETOES * P1, abs=1e-12)


def test_g0b_is_judged_apart_from_g0_not_pooled_with_it():
    """An arm that keeps its SB openings (G0 degradation 0) and loses its facing-a-raise continues
    (G0b degradation 0.5) is vetoed on G0b ONLY: the two contrasts are separate tests."""
    v = run(make_table(0.7, 0.7, d={("E", "G0b"): 0.5}))["vetoes"]["E"]
    assert v["G0b"]["raised"] is True and v["G0b"]["d"] == pytest.approx(0.5, abs=1e-12)
    assert v["G0"]["raised"] is False and v["G0"]["d"] == pytest.approx(0.0, abs=1e-12)
    assert v["G0b"]["margin"] == 0.125


def test_a_guard_with_no_row_is_not_shown_non_inferior_so_its_veto_is_raised():
    """The table carries no G0b row at all: non-inferiority on G0b is not shown for either arm, the
    veto is raised for both (p = 1) and nobody passes."""
    table = make_table(0.7, 0.7)
    table["guards"] = [r for r in table["guards"] if r["guard"] != "G0b"]
    out = run(table)
    for arm in ("E", "F"):
        assert out["vetoes"][arm]["G0b"]["raised"] is True
        assert out["vetoes"][arm]["G0b"]["p"] == pytest.approx(1.0)
        assert out["vetoes"][arm]["G0"]["raised"] is False
    assert out["verdict"] == "both_fail"


def test_an_improvement_is_never_a_veto():
    """G0 improved (d = -0.375), G0b improved (d = -0.375), G1 improved (d = -0.25): non-inferior."""
    out = run(make_table(0.7, 0.7, d={("E", "G0"): -0.375, ("E", "G0b"): -0.375, ("E", "G1"): -0.25}))
    assert out["vetoes"]["E"]["G0"]["raised"] is False and out["vetoes"]["E"]["G1"]["raised"] is False
    assert out["vetoes"]["E"]["G0b"]["raised"] is False
    assert out["vetoes"]["E"]["G0b"]["d"] == pytest.approx(-0.375, abs=1e-9)
    assert out["vetoes"]["E"]["G0"]["d"] == pytest.approx(-0.375, abs=1e-9)


def test_the_veto_degradation_is_averaged_over_seeds_without_a_same_sign_rule():
    """d = (0.375, -0.375, 0) has mean 0: non-inferior although seed 0 alone is far beyond the margin.
    d = (0.5, -0.125, 0.5) has mean 0.2917 >= 0.125 although one seed improved: raised."""
    ok = run(make_table(0.7, 0.7, d={("E", "G2"): [0.375, -0.375, 0.0]}))
    assert ok["vetoes"]["E"]["G2"]["raised"] is False
    assert ok["vetoes"]["E"]["G2"]["d"] == pytest.approx(0.0, abs=1e-9)
    bad = run(make_table(0.7, 0.7, d={("E", "G2"): [0.5, -0.125, 0.5]}))
    assert bad["vetoes"]["E"]["G2"]["raised"] is True
    assert bad["vetoes"]["E"]["G2"]["d"] == pytest.approx(0.875 / 3, abs=1e-9)


# ── purity ───────────────────────────────────────────────────────────────────


def test_decide_is_pure_deterministic_and_independent_of_row_order():
    table = make_table([[0.6, 0.6, 0.0, 0.0]] * 3, [[0.3, 0.3, 0.5, 0.5]] * 3, d={("F", "G1"): 0.0625})
    before = copy.deepcopy(table)
    one = run(table)
    assert table == before, "decide must not modify its inputs"
    two = run(copy.deepcopy(table))
    assert json.dumps(one, sort_keys=True) == json.dumps(two, sort_keys=True)  # also: JSON-serialisable
    shuffled = copy.deepcopy(table)
    rng = random.Random(0)
    rng.shuffle(shuffled["items"])
    rng.shuffle(shuffled["guards"])
    assert json.dumps(run(shuffled), sort_keys=True) == json.dumps(one, sort_keys=True)


def test_the_bootstrap_seed_is_part_of_the_rule():
    """Same data, other seeds: the noisy p-value moves (no hidden global random state), and the
    same seed gives the same value."""
    table = make_table([[0.6, 0.6, 0.0, 0.0]] * 3, 0.0, per_cluster=5)
    a = run(table)["primaries"]["C1"]["p"]
    assert run(table)["primaries"]["C1"]["p"] == a
    others = {run(table, bootstrap_seed=s)["primaries"]["C1"]["p"] for s in (1, 2)}
    assert a not in others
