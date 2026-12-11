"""Judge K6 of the solver-distillation experiment (tranche 2): the secondary league, paired with the reference.

Written BEFORE the implementation: RED until `pokerlm.distill.league` exists (each test imports it inside its
body). The league is never a success criterion; what is pinned is the arithmetic of the report. Rules
(`AMENDMENT-3`, point 3, which rules over the text of the pre-registration; `preregistration.toml` `[league]`):

* the reported statistic is a PAIRED difference, never two level intervals side by side. For each deal seed
  `d` of the league (20000-21999) the pair score of a journal is `direct.net_bb_llm_seat0 +
  mirror.net_bb_llm_seat1` (the journals of the witnesses hold the ADVERSARY's net result, so PokerLM's score
  is the opposite), in BB/100 units `50 x pair`; the arm score of a deal is the MEAN over the 3 training seeds;
  the statistic of a deal is `arm - reference` on the same deal seed, from PokerLM's side (positive = the
  distilled model does better than the reference); mean over the deals; 95 % percentile interval by bootstrap
  over the deals, 2 000 resamples drawn with `numpy.random.default_rng(BOOT_SEED + 2)` (`BOOT_SEED =
  20270103`), in ascending order of deal seed (`rng.integers(0, n, size=(2000, n))`, `numpy.percentile` with
  its default linear method at 2.5 and 97.5);
* a deal whose orientation is aborted (`status == "aborted"`, `net_bb_llm_seat* == null`) or missing, in ANY of
  the journals (the three arm runs and the reference), is EXCLUDED and counted, never scored as 0;
* escalation rule (binding on any tier above 1 000 trees): allowed only if the paired interval of the student
  lies ENTIRELY above 0 against `tight-aggressive` or `maniac` AND no adversary has an interval ENTIRELY below
  0; otherwise the next step is a study of the bet abstraction and of the state coverage, not more trees;
* the minimum detectable difference is conservative: standard deviation of the pair score of the REFERENCE,
  correlation 0 between the arm and the reference (so a factor `sqrt(2)`).

Interfaces chosen by this judge (the contract of phase 2, `league` module):

* `paired_difference(arm_runs, ref_records) -> dict`: `arm_runs` is a list of three journals (lists of
  records, one per training seed), `ref_records` the journal of the reference; keys `n_deals`,
  `excluded_seeds` (ascending list of deal seeds), `n_excluded`, `diffs_bb100` (per kept deal, ascending
  seed), `delta_bb100`, `ci95` (`[low, high]`);
* `mde_bb100(sd_pair, n_pairs, alpha=0.05, power=0.80) -> float`: `(z(1 - alpha / 2) + z(power)) x 50 x
  sd_pair x sqrt(2) / sqrt(n_pairs)`;
* `escalation(intervals) -> {"allowed": bool, "reasons": list}`: `intervals` maps adversary names among
  `tight-passive`, `tight-aggressive`, `maniac`, `always-fold`, `random-legal` to `(low, high)`; any other
  name is a `ValueError`.
"""

from __future__ import annotations

import copy
import json

import pytest

TA, MANIAC = "tight-aggressive", "maniac"
ADVERSARIES = ("tight-passive", "tight-aggressive", "maniac", "always-fold", "random-legal")


def _league():
    from pokerlm.distill import league

    return league


def _records(pairs: dict, aborted=(), drop_mirror=()):
    """Journal records of the adversary: for each deal seed, `direct.seat0 + mirror.seat1 = pair` (split as
    `pair/2 + 1` and `pair/2 - 1` so that both orientations matter)."""
    out = []
    for seed, pair in pairs.items():
        direct = pair / 2.0 + 1.0
        mirror = pair / 2.0 - 1.0
        out.append({"seed": seed, "orientation": "direct", "net_bb_llm_seat0": direct, "net_bb_llm_seat1": -direct,
                    "status": "ok"})
        if seed in drop_mirror:
            continue
        if seed in aborted:
            out.append({"seed": seed, "orientation": "mirror", "net_bb_llm_seat0": None, "net_bb_llm_seat1": None,
                        "status": "aborted"})
        else:
            out.append({"seed": seed, "orientation": "mirror", "net_bb_llm_seat0": -mirror,
                        "net_bb_llm_seat1": mirror, "status": "ok"})
    return out


# Reference (adversary side) pair scores per deal seed. PokerLM's gain per deal over the reference is, in pair
# units, G = (-1, 0.5, 1.5, 3, 2.25, -0.75, 4.5, 0.25), i.e. (-50, 25, 75, 150, 112.5, -37.5, 225, 12.5)
# BB/100. The adversary's score against the arm is REF - G (the adversary does worse when the student is
# ahead); the three training seeds sit at M - 1, M, M + 1 around it, so their mean is exactly M.
G = (-1.0, 0.5, 1.5, 3.0, 2.25, -0.75, 4.5, 0.25)
REF = {20000 + i: r for i, r in enumerate((5.0, 2.0, 0.0, -6.0, 3.0, 1.0, -2.0, 4.0))}
M = {s: REF[s] - g for s, g in zip(REF, G)}
REF.update({20008: 400.0, 20009: 400.0})
M.update({20008: -400.0, 20009: -400.0})


def _runs():
    low = {s: v - 1.0 for s, v in M.items()}
    high = {s: v + 1.0 for s, v in M.items()}
    # deal 20008: the mirror of the SECOND training seed is aborted; deal 20009 is missing a mirror in the
    # reference. Both carry absurd values that would show if they were scored.
    return [_records(low), _records(M, aborted=(20008,)), _records(high)], _records(REF, drop_mirror=(20009,))


def test_the_paired_statistic_on_a_hand_computed_example():
    """Mutation: the sign of the adversary's score kept (the journals hold the ADVERSARY's net result: PokerLM
    ahead must be positive), the first training seed used instead of the mean of the three, the level of the
    arm minus the level of the reference computed per seed then averaged wrongly, `50` replaced by `100` or
    by the number of hands, an aborted or incomplete deal scored (it would change `n_deals`), the deals not
    in ascending seed order. By hand: per-deal gains (-50, 25, 75, 150, 112.5, -37.5, 225, 12.5), mean 512.5 / 8 = 64.0625."""
    arms, ref = _runs()
    got = _league().paired_difference(arms, ref)
    assert got["n_deals"] == 8
    assert got["excluded_seeds"] == [20008, 20009]
    assert got["n_excluded"] == 2
    assert got["diffs_bb100"] == pytest.approx([-50.0, 25.0, 75.0, 150.0, 112.5, -37.5, 225.0, 12.5])
    assert got["delta_bb100"] == pytest.approx(64.0625)


def test_the_interval_is_the_percentile_bootstrap_of_the_pre_registered_procedure():
    """Mutation: the league report's own generator (`BOOTSTRAP_SEED` 20261008, 10 000 resamples), `BOOT_SEED`
    without the `+ 2`, 1 000 resamples, a normal-theory interval, or the deals resampled in another order. The
    literal (3.0859375, 129.6875) comes from the procedure written above run on the eight gains:
    `default_rng(20270105).integers(0, 8, size=(2000, 8))`, means, percentiles 2.5 and 97.5 (the same draw with
    seed 20270104, 1 000 resamples or the league report's generator gives (4.6875, 128.125), (0.0, 129.6875)
    and (4.6875, 128.125))."""
    arms, ref = _runs()
    low, high = _league().paired_difference(arms, ref)["ci95"]
    assert low == pytest.approx(3.0859375, abs=1e-9)
    assert high == pytest.approx(129.6875, abs=1e-9)


def test_the_interval_is_the_one_of_the_paired_difference_not_of_two_levels():
    """Mutation: two level intervals reported side by side (or a difference of their ends). When the arm is the
    reference shifted by one pair unit on every deal, the difference is a constant 50 BB/100: its interval is
    the single point 50, whereas the level intervals of the two journals are wide (their scores vary from -30
    to 50)."""
    ref_pairs = {20000 + i: v for i, v in enumerate([10.0, -30.0, 50.0, 2.0, -8.0, 22.0])}
    arm_pairs = {s: v - 1.0 for s, v in ref_pairs.items()}  # adversary scores 1 lower = PokerLM 1 pair unit better
    got = _league().paired_difference([_records(arm_pairs)] * 3, _records(ref_pairs))
    assert got["delta_bb100"] == pytest.approx(50.0)
    assert got["ci95"][0] == pytest.approx(50.0) and got["ci95"][1] == pytest.approx(50.0)
    assert got["excluded_seeds"] == [] and got["n_excluded"] == 0 and got["n_deals"] == 6


def test_a_better_adversary_result_is_a_loss_for_the_student():
    """Mutation: the sign flipped. The adversary does 3 pair units better against the arm on every deal: the
    student is 150 BB/100 BEHIND the reference."""
    ref_pairs = {20000 + i: v for i, v in enumerate([1.0, 2.0, 3.0, 4.0])}
    arm_pairs = {s: v + 3.0 for s, v in ref_pairs.items()}
    got = _league().paired_difference([_records(arm_pairs)] * 3, _records(ref_pairs))
    assert got["delta_bb100"] == pytest.approx(-150.0)
    assert got["ci95"][1] < 0


def test_the_paired_difference_is_deterministic_and_does_not_modify_its_inputs():
    """Mutation: a wall-clock or unseeded generator, or records edited in place (a journal sorted or filtered)."""
    arms, ref = _runs()
    before = copy.deepcopy((arms, ref))
    first = _league().paired_difference(arms, ref)
    second = _league().paired_difference(arms, ref)
    assert (arms, ref) == before
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_a_deal_aborted_in_any_single_journal_is_excluded_and_counted():
    """Mutation: an aborted orientation turned into a 0 (the `pair_scores_for_model` convention of the level
    report, which the paired report must NOT use), or only the reference's journal checked. Here the aborted
    mirror is in the arm journal of the third training seed only."""
    base = {20000: 5.0, 20001: 2.0, 20002: 0.0}
    arms = [_records(base), _records(base), _records(base, aborted=(20001,))]
    got = _league().paired_difference(arms, _records(base))
    assert got["excluded_seeds"] == [20001] and got["n_excluded"] == 1 and got["n_deals"] == 2
    assert got["diffs_bb100"] == pytest.approx([0.0, 0.0])


def test_the_mde_is_conservative_with_a_zero_correlation():
    """Mutation: no `sqrt(2)` (the correlation assumed perfect), `50` dropped, a one-sided z (1.645), `n`
    instead of `sqrt(n)`. By hand: z(0.975) + z(0.80) = 1.959964 + 0.841621 = 2.801585; 50 x 10 x sqrt(2) /
    sqrt(1000) = 22.360680; product 62.64535."""
    assert _league().mde_bb100(10.0, 1000) == pytest.approx(62.64535, rel=1e-6)
    assert _league().mde_bb100(10.0, 4000) == pytest.approx(62.64535 / 2.0, rel=1e-6)
    assert _league().mde_bb100(20.0, 1000) == pytest.approx(2 * 62.64535, rel=1e-6)


# ---------------------------------------------------------------------------------------------- escalation


def _intervals(**over):
    base = {name: (-5.0, 5.0) for name in ADVERSARIES}
    base.update({k.replace("_", "-"): v for k, v in over.items()})
    return base


def test_escalation_is_allowed_when_tight_aggressive_or_maniac_is_entirely_above_zero():
    """Mutation: a gain against another adversary counted (`tight-passive`, `always-fold`, `random-legal` do not
    justify more trees), or `or` written as `and` between the two target adversaries."""
    e = _league().escalation
    assert e(_intervals(tight_aggressive=(10.0, 80.0)))["allowed"] is True
    assert e(_intervals(maniac=(1.0, 9.0)))["allowed"] is True
    assert e(_intervals(tight_passive=(3.0, 9.0)))["allowed"] is False
    assert e(_intervals(always_fold=(70.0, 72.0), random_legal=(5.0, 9.0)))["allowed"] is False


def test_escalation_is_refused_when_nothing_is_entirely_above_zero():
    """Mutation: a point estimate above 0 taken as enough, an interval touching 0 (low == 0) taken as entirely
    above it."""
    e = _league().escalation
    assert e(_intervals())["allowed"] is False
    assert e(_intervals(tight_aggressive=(0.0, 80.0)))["allowed"] is False
    assert e(_intervals(maniac=(-0.01, 80.0)))["allowed"] is False


def test_escalation_is_refused_when_any_adversary_is_entirely_below_zero():
    """Mutation: the no-harm clause dropped, or checked on the two target adversaries only (the harm is on
    `random-legal`), or an interval touching 0 from below (high == 0) counted as 'entirely below'."""
    e = _league().escalation
    assert e(_intervals(tight_aggressive=(10.0, 80.0), random_legal=(-9.0, -1.0)))["allowed"] is False
    assert e(_intervals(tight_aggressive=(10.0, 80.0), tight_passive=(-9.0, -0.5)))["allowed"] is False
    assert e(_intervals(maniac=(1.0, 9.0), tight_aggressive=(-9.0, -1.0)))["allowed"] is False
    assert e(_intervals(tight_aggressive=(10.0, 80.0), always_fold=(-5.0, 0.0)))["allowed"] is True


def test_a_refused_escalation_names_its_reasons_and_an_allowed_one_has_none():
    """Mutation: a bare boolean with no reason (the report must say why more trees are not the next step)."""
    e = _league().escalation
    refused = e(_intervals())
    assert isinstance(refused["reasons"], list) and refused["reasons"]
    assert e(_intervals(tight_aggressive=(10.0, 80.0)))["reasons"] == []


def test_escalation_refuses_an_unknown_adversary_name():
    """Mutation: a typo (`tight-aggresive`) silently ignored, so that the rule would read a missing interval as
    'nothing to object to'."""
    bad = _intervals()
    bad["tight-aggresive"] = bad.pop("tight-aggressive")
    with pytest.raises(ValueError):
        _league().escalation(bad)
