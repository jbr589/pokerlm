"""Judges BJ7 (decision table, pure) and BJ10 (ex-ante liveness of each branch) of `pokerlm.benchhu.decide`.

Contract BC8. STAGE 0 (reference only, before T2), thresholds relative to a measured base: branch `d` (bet-size
encoding) when, on at least one stratum among S1, S2, S3, the excess is `>= tau_d` (a priori 0.05) AND the lower
bound of its interval is `> 0`; branch `c` (solver-engine correspondence) when the coverage is `< tau_c` (0.30) or the
excess of the p90 rounding error over the p90 of a log-uniform grid is `>= tau_r` (0.03) (the criterion "p90 > 0.10"
is RETIRED: it fires by construction); branch `obj` (learning signal) when the hero's share of the loss (D2) on at
least one street is `< tau_obj` (0.15); otherwise `proceed`. A missing input is `indeterminate`, never a default
value; priority `d > c > obj`. STAGE 1 (after the follow-up reads in T2): branch `b` (bigger model) is LOCKED
(`locked: D3 not executed`) until D3 is executed AND D1, D2, D4 are done; the lock key is an argument.
LIVENESS (BJ10): a branch is `alive` when at least one stratum of the development data triggers it and at least one
does not; otherwise the a priori threshold is recalibrated, before the tag, to the round value (1, 2 or 5 times a
power of ten) nearest to it in `(min, max]` of the strata, unless that value is below the noise floor 0.01, in which
case the recalibration is refused and the branch is declared `saturated` (all strata trigger) or `mute` (none).

Vocabulary (published in English): branches `d`, `c`, `obj`, `proceed`, `indeterminate`; liveness `alive`,
`saturated`, `mute`.

API pinned by these judges (module `pokerlm.benchhu.decide`):

- `TABLE == {"tau_d": 0.05, "tau_c": 0.30, "tau_r": 0.03, "tau_obj": 0.15}`; `NOISE_FLOOR == 0.01`;
- `decide(inputs, table=TABLE)` -> object with `branch` and `triggered` (list, in priority order); `inputs` is
  `{"d": {stratum: {"excess": x, "ci_low": y}}, "c": {"coverage": x, "rounding_p90": y, "grid_p90": z},
  "obj": {street: share}}` with the strata `S1`, `S2`, `S3`; any absent or `None` entry that the evaluation needs
  makes the answer `indeterminate` unless a branch of higher priority already fires; the inputs are never modified;
- `decide_stage1(state, *, lock)` -> object with `branch`, `steps` (list), `verdict` (str), `locked` (`None` or a
  reason) and `escalation_required` (bool); `state` is `{"train_fit": "capped" | "good", "reserved_fit": "weak" |
  "good", "duel_gain_null": bool}`; `lock` is `{"D1": bool, "D2": bool, "D3": bool, "D4": bool}` (done / executed);
- `branch_liveness(branch, strata)`: `branch = {"threshold": t, "direction": "ge" | "lt"}` (`ge`: a stratum
  triggers when `value >= t`; `lt`: when `value < t`); result with `status`, `threshold` (after recalibration),
  `original`, `recalibrated` (bool) and `triggered` (stratum -> bool, at the returned threshold).
"""

from __future__ import annotations

import copy

import pytest

from pokerlm.benchhu import decide
from pokerlm.benchhu.decide import TABLE, branch_liveness, decide as decide_stage0, decide_stage1

QUIET = {
    "d": {"S1": {"excess": 0.01, "ci_low": -0.01}, "S2": {"excess": 0.02, "ci_low": 0.0}, "S3": {"excess": 0.00, "ci_low": -0.02}},
    "c": {"coverage": 0.45, "rounding_p90": 0.148, "grid_p90": 0.14},
    "obj": {"preflop": 0.40, "flop": 0.35, "turn": 0.30, "river": 0.25},
}


def variant(**changes):
    inputs = copy.deepcopy(QUIET)
    for path, value in changes.items():
        branch, *rest = path.split("__")
        target = inputs[branch]
        for key in rest[:-1]:
            target = target[key]
        target[rest[-1]] = value
    return inputs


def test_bj7_the_table_carries_the_a_priori_thresholds():
    """BJ7. Mutation caught: a threshold changed (0.05, 0.30, 0.03, 0.15) or the noise floor moved."""
    assert TABLE == {"tau_d": 0.05, "tau_c": 0.30, "tau_r": 0.03, "tau_obj": 0.15}
    assert decide.NOISE_FLOOR == 0.01


def test_bj7_quiet_inputs_proceed():
    """BJ7. Mutation caught: a branch that fires by default. The retired criterion "p90 > 0.10" must stay silent:
    the p90 of V is 0.148 but its excess over the grid (0.14) is 0.008, below 0.03."""
    verdict = decide_stage0(QUIET)
    assert verdict.branch == "proceed"
    assert verdict.triggered == []


def test_bj7_branch_d_needs_the_excess_and_a_positive_lower_bound():
    """BJ7. Mutation caught: the excess alone (a noisy stratum fires), the lower bound alone, `>` instead of `>=`
    on the threshold, a strictness inversion on the bound."""
    assert decide_stage0(variant(d__S2__excess=0.05, d__S2__ci_low=0.001)).branch == "d"
    assert decide_stage0(variant(d__S2__excess=0.20, d__S2__ci_low=0.0)).branch == "proceed"
    assert decide_stage0(variant(d__S2__excess=0.20, d__S2__ci_low=-0.01)).branch == "proceed"
    assert decide_stage0(variant(d__S2__excess=0.0499, d__S2__ci_low=0.04)).branch == "proceed"
    assert decide_stage0(variant(d__S3__excess=0.07, d__S3__ci_low=0.02)).branch == "d"


def test_bj7_branch_c_by_coverage_or_by_the_rounding_excess():
    """BJ7. Mutation caught: `<=` instead of `<` on the coverage (0.30 does not fire), `>` instead of `>=` on the
    excess (0.03 fires), the absolute p90 compared instead of its excess over the grid."""
    assert decide_stage0(variant(c__coverage=0.29)).branch == "c"
    assert decide_stage0(variant(c__coverage=0.30)).branch == "proceed"
    assert decide_stage0(variant(c__rounding_p90=0.17, c__grid_p90=0.14)).branch == "c"
    assert decide_stage0(variant(c__rounding_p90=0.1699, c__grid_p90=0.14)).branch == "proceed"
    assert decide_stage0(variant(c__rounding_p90=0.60, c__grid_p90=0.59)).branch == "proceed"


def test_bj7_branch_obj_when_the_hero_share_is_low_on_a_street():
    """BJ7. Mutation caught: `<=` instead of `<` (0.15 does not fire), a mean over the streets instead of a street
    below the threshold (one low street fires although the mean is high)."""
    assert decide_stage0(variant(obj__river=0.149)).branch == "obj"
    assert decide_stage0(variant(obj__river=0.15)).branch == "proceed"
    assert decide_stage0(variant(obj__flop=0.10, obj__preflop=0.95, obj__turn=0.95, obj__river=0.95)).branch == "obj"


def test_bj7_priority_is_d_then_c_then_obj_and_all_fired_branches_are_listed():
    """BJ7. Mutation caught: a priority inverted (obj before d), a list of fired branches that stops at the first."""
    all_three = variant(d__S1__excess=0.10, d__S1__ci_low=0.05, c__coverage=0.10, obj__river=0.05)
    verdict = decide_stage0(all_three)
    assert verdict.branch == "d"
    assert verdict.triggered == ["d", "c", "obj"]
    c_obj = decide_stage0(variant(c__coverage=0.10, obj__river=0.05))
    assert c_obj.branch == "c" and c_obj.triggered == ["c", "obj"]


def test_bj7_a_missing_input_is_indeterminate_never_a_default():
    """BJ7. Mutation caught: a missing value read as 0 (the branch silently quiet), a missing entry that crashes, a
    missing stratum ignored. A missing entry blocks `proceed` and every lower branch, but not a higher branch that
    already fires."""
    missing_cov = variant(c__coverage=None)
    assert decide_stage0(missing_cov).branch == "indeterminate"
    missing_cov_key = copy.deepcopy(QUIET)
    del missing_cov_key["c"]["coverage"]
    assert decide_stage0(missing_cov_key).branch == "indeterminate"
    missing_obj = copy.deepcopy(QUIET)
    del missing_obj["obj"]
    assert decide_stage0(missing_obj).branch == "indeterminate"
    missing_stratum = copy.deepcopy(QUIET)
    del missing_stratum["d"]["S3"]
    assert decide_stage0(missing_stratum).branch == "indeterminate"
    fires_anyway = copy.deepcopy(missing_stratum)
    fires_anyway["d"]["S1"] = {"excess": 0.08, "ci_low": 0.03}
    assert decide_stage0(fires_anyway).branch == "d"
    higher_fires = copy.deepcopy(missing_obj)
    higher_fires["c"]["coverage"] = 0.1
    assert decide_stage0(higher_fires).branch == "c"
    lower_fires_but_higher_missing = copy.deepcopy(QUIET)
    del lower_fires_but_higher_missing["d"]
    lower_fires_but_higher_missing["obj"]["river"] = 0.01
    assert decide_stage0(lower_fires_but_higher_missing).branch == "indeterminate"


def test_bj7_the_decision_is_pure():
    """BJ7. Mutation caught: an input modified in place, a result that depends on a call count."""
    inputs = variant(c__coverage=0.1)
    snapshot = copy.deepcopy(inputs)
    first = decide_stage0(inputs)
    assert inputs == snapshot
    second = decide_stage0(inputs)
    assert (first.branch, first.triggered) == (second.branch, second.triggered)


# ══════════════════════════════════════════════════════════════════════════
# BJ7 - stage 1 and the lock of the bigger model
# ══════════════════════════════════════════════════════════════════════════

ALL_DONE = {"D1": True, "D2": True, "D3": True, "D4": True}


def test_bj7_a_capped_fit_verifies_first_and_the_bigger_model_is_locked():
    """BJ7. Mutation caught: `b` offered while D3 has not been executed, the verification of targets, mask and
    optimisation skipped. The reason is exactly `D3 not executed` and the verdict `locked: D3 not executed`."""
    state = {"train_fit": "capped", "reserved_fit": "good", "duel_gain_null": False}
    verdict = decide_stage1(state, lock={"D1": True, "D2": True, "D3": False, "D4": True})
    assert verdict.branch == "b"
    assert verdict.steps == ["verify-targets-mask-optimisation", "b"]
    assert verdict.locked == "D3 not executed"
    assert verdict.verdict == "locked: D3 not executed"
    assert verdict.escalation_required is True


def test_bj7_the_lock_needs_d3_executed_and_d1_d2_d4_done():
    """BJ7. Mutation caught: a lock that looks at D3 alone, or that never opens. Every other combination stays
    locked; only all four open it."""
    state = {"train_fit": "capped", "reserved_fit": "good", "duel_gain_null": False}
    for missing in ("D1", "D2", "D3", "D4"):
        lock = {**ALL_DONE, missing: False}
        assert decide_stage1(state, lock=lock).locked, missing
    assert decide_stage1(state, lock={k: False for k in ALL_DONE}).locked == "D3 not executed"
    opened = decide_stage1(state, lock=ALL_DONE)
    assert opened.locked is None
    assert opened.branch == "b"
    assert opened.verdict == "b"
    assert opened.escalation_required is True


def test_bj7_a_good_fit_that_is_weak_on_the_reserved_roots_asks_for_more_trees():
    """BJ7. Mutation caught: branch `a` reached without the escalation rule of the amendment."""
    state = {"train_fit": "good", "reserved_fit": "weak", "duel_gain_null": False}
    verdict = decide_stage1(state, lock=ALL_DONE)
    assert verdict.branch == "a"
    assert verdict.steps == ["a"]
    assert verdict.locked is None
    assert verdict.escalation_required is True


def test_bj7_a_good_reserved_fit_with_a_null_duel_gain_goes_to_c_then_d_before_a():
    """BJ7. Mutation caught: `a` tried before `c` and `d`, an escalation required for the cheap branches."""
    state = {"train_fit": "good", "reserved_fit": "good", "duel_gain_null": True}
    verdict = decide_stage1(state, lock=ALL_DONE)
    assert verdict.branch == "c"
    assert verdict.steps == ["c", "d", "a"]
    assert verdict.locked is None


def test_bj7_a_good_fit_with_a_duel_gain_proceeds_without_escalation():
    """BJ7. Mutation caught: a branch that fires on a model that is fine."""
    state = {"train_fit": "good", "reserved_fit": "good", "duel_gain_null": False}
    verdict = decide_stage1(state, lock={k: False for k in ALL_DONE})
    assert verdict.branch == "proceed"
    assert verdict.steps == []
    assert verdict.escalation_required is False
    assert verdict.locked is None


# ══════════════════════════════════════════════════════════════════════════
# BJ10 - ex-ante liveness
# ══════════════════════════════════════════════════════════════════════════

GE_005 = {"threshold": 0.05, "direction": "ge"}
LT_015 = {"threshold": 0.15, "direction": "lt"}


def test_bj10_a_branch_that_fires_on_some_strata_only_is_alive_and_untouched():
    """BJ10. Mutation caught: a recalibration of an already alive branch."""
    result = branch_liveness(GE_005, {"S1": 0.08, "S2": 0.02, "S3": 0.04})
    assert result.status == "alive"
    assert result.threshold == 0.05 and result.original == 0.05
    assert result.recalibrated is False
    assert result.triggered == {"S1": True, "S2": False, "S3": False}


def test_bj10_a_saturated_branch_is_recalibrated_to_the_nearest_round_value_between_min_and_max():
    """BJ10. Mutation caught: a recalibration to a non-round value (0.12), to a value outside (min, max], to the
    farthest round value. Strata (0.30, 0.12, 0.08) all fire at 0.05; the round values in (0.08, 0.30] are 0.1 and
    0.2: the nearest to 0.05 is 0.1, which leaves 0.08 quiet."""
    result = branch_liveness(GE_005, {"S1": 0.30, "S2": 0.12, "S3": 0.08})
    assert result.status == "alive"
    assert result.recalibrated is True
    assert result.original == 0.05
    assert result.threshold == pytest.approx(0.1)
    assert result.triggered == {"S1": True, "S2": True, "S3": False}


def test_bj10_the_recalibration_works_for_a_branch_that_fires_below_its_threshold():
    """BJ10. Mutation caught: a direction ignored. The `obj` branch fires when a share is < 0.15; no stratum does
    (min 0.2). The round values in (0.2, 0.9] are 0.5 only: the threshold becomes 0.5 and the streets below it fire."""
    result = branch_liveness(LT_015, {"preflop": 0.9, "flop": 0.6, "turn": 0.5, "river": 0.2})
    assert result.status == "alive"
    assert result.recalibrated is True
    assert result.threshold == pytest.approx(0.5)
    assert result.triggered == {"preflop": False, "flop": False, "turn": False, "river": True}


def test_bj10_no_round_value_in_the_range_leaves_the_branch_saturated_or_mute():
    """BJ10. Mutation caught: a round value invented outside the range, or a threshold moved when nothing round fits.
    (0.9, 0.8, 0.7) all fire at 0.05 and (0.7, 0.9] holds no 1, 2 or 5 times a power of ten; the shares (0.40, 0.35,
    0.30, 0.25) never fire below 0.15 and (0.25, 0.40] holds none either."""
    saturated = branch_liveness(GE_005, {"S1": 0.9, "S2": 0.8, "S3": 0.7})
    assert saturated.status == "saturated" and saturated.recalibrated is False and saturated.threshold == 0.05
    mute = branch_liveness(LT_015, {"preflop": 0.40, "flop": 0.35, "turn": 0.30, "river": 0.25})
    assert mute.status == "mute" and mute.recalibrated is False and mute.threshold == 0.15


def test_bj10_a_recalibration_below_the_noise_floor_is_refused():
    """BJ10. Mutation caught: a threshold shrunk to noise (0.005 is round and in range but below 0.01). Strata
    (0.009, 0.006, 0.004): all fire at 0.002, the only round value in (0.004, 0.009] is 0.005: refused, `saturated`.
    Strata (0.004, 0.002, 0.009) never fire at 0.05: refused, `mute`."""
    saturated = branch_liveness({"threshold": 0.002, "direction": "ge"}, {"S1": 0.009, "S2": 0.006, "S3": 0.004})
    assert saturated.status == "saturated"
    assert saturated.recalibrated is False and saturated.threshold == 0.002
    mute = branch_liveness(GE_005, {"S1": 0.004, "S2": 0.002, "S3": 0.009})
    assert mute.status == "mute"
    assert mute.recalibrated is False and mute.threshold == 0.05


def test_bj10_identical_strata_cannot_be_made_alive():
    """BJ10. Mutation caught: a recalibration of a degenerate range (min == max): the interval (min, max] is empty."""
    result = branch_liveness(GE_005, {"S1": 0.5, "S2": 0.5, "S3": 0.5})
    assert result.status == "saturated" and result.recalibrated is False
