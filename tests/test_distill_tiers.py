"""Judge J8 of the solver-distillation experiment: the choice of the training tier from the bench.

Written BEFORE the implementation: RED until `pokerlm.distill.tiers` exists (each test imports it
inside its body). The rule is pre-registered (`[generation]`): stop at the highest COMPLETE tier
whose projection fits under the ceiling of 36 wall hours, after reserving the hours of the trees of
the test set T; projection = number of trees x the p90 of the bench seconds per tree
(`numpy.percentile`, default linear method); STOP when 1 000 training trees plus the 603
evaluation trees (201 of V, 402 of T) do not fit. The resource rule is the one of `AMENDMENT-2` (the
solver is ONE multithreaded process, its threads share the memory, one dump per tree): STOP when the
peak RSS or the peak disk (one tree at a time) exceeds 15 GB; NO multiplication by the threads and no
automatic reduction of the threads (the original `dump size x threads` / `RSS x threads` rule is
amended away).

The function is PURE: a literal `bench.json` in, a plan out; no file, no clock.

Interfaces chosen by this judge (the contract of phase 4, `tiers` part):

`plan_tiers(bench, *, threads, ceiling_hours=36.0, other_hours=0.0) -> dict`
* `bench`: `{"seconds_per_tree": [float, ...], "dump_gb": float, "rss_gb": float, ...}` and optionally
  `"peak_disk_gb": float` (the peak disk is `max(dump_gb, peak_disk_gb)`, `peak_disk_gb` being absent
  from the minimal benches below); the other fields of `bench.json` are ignored; never mutated;
* `other_hours`: wall hours already spent elsewhere (the ceiling is cumulated over T1 and T2);
* the result has `status` (`"ok"` or `"stop"`), `tier` (1000, 3000 or 10000, `None` on a stop),
  `threads` (the threads requested, kept as they are; 0 on a stop), `p90_seconds`,
  `reserved_t_hours` (the 402 trees of T), `tier_hours` (`{n: (n + 603) x p90 / 3600}` for the three
  tiers, T and V included) and `reason` (a non-empty text on a stop).
  The projected hours are never rescaled by the threads (the bench is measured at the thread count of
  the run).
"""

from __future__ import annotations

import copy

import pytest


def _plan(bench, **kw):
    from pokerlm.distill import tiers

    kw.setdefault("threads", 10)
    return tiers.plan_tiers(bench, **kw)


def _flat(seconds, **extra):
    return {"seconds_per_tree": [float(seconds)] * 20, "dump_gb": 0.5, "rss_gb": 0.5, **extra}


def test_j8_fast_solver_reaches_the_top_tier():
    """10 s per tree: 10 603 trees take 29.45 h, under 36 h: tier 10 000. A rule that never goes
    above 3 000, or one that counts the tier alone against the ceiling, fails."""
    plan = _plan(_flat(10))
    assert plan["status"] == "ok" and plan["tier"] == 10000
    assert plan["tier_hours"][10000] == pytest.approx(10603 * 10 / 3600)
    assert plan["p90_seconds"] == pytest.approx(10.0)


def test_j8_medium_solver_stops_at_3000_with_the_hours_of_t_and_v_included():
    """30 s per tree: 3 603 trees = 30.025 h fit, 10 603 = 88.4 h do not: tier 3 000. The 402 trees of
    T are reserved (3.35 h) and the 201 of V counted: the retained tier's hours are `(3000 + 603) x
    30 / 3600`."""
    plan = _plan(_flat(30))
    assert plan["tier"] == 3000
    assert plan["reserved_t_hours"] == pytest.approx(402 * 30 / 3600)
    assert plan["tier_hours"][1000] == pytest.approx(1603 * 30 / 3600)
    assert plan["tier_hours"][3000] == pytest.approx(3603 * 30 / 3600)
    assert plan["tier_hours"][10000] == pytest.approx(10603 * 30 / 3600)
    assert plan["tier_hours"][plan["tier"]] <= 36.0


def test_j8_slow_solver_keeps_only_the_first_tier():
    """60 s per tree: 1 603 trees = 26.7 h fit, 3 603 do not: tier 1 000."""
    plan = _plan(_flat(60))
    assert plan["status"] == "ok" and plan["tier"] == 1000


def test_j8_stop_when_1000_plus_603_trees_exceed_the_ceiling():
    """85 s per tree: 1 603 trees = 37.8 h > 36 h: STOP, no tier, a reason. A rule that forgets the 201
    trees of V or the 402 of T (1 000 trees alone = 23.6 h, 1 402 = 33.1 h) wrongly accepts tier 1 000."""
    plan = _plan(_flat(85))
    assert plan["status"] == "stop" and plan["tier"] is None
    assert isinstance(plan["reason"], str) and plan["reason"]


def test_j8_the_projection_uses_the_p90_of_the_bench_not_the_median_mean_or_max():
    """Twenty trees: sixteen of 20 s and four of 40, 60, 100, 200 s. The linear p90 is 60 + 0.1 x 40 =
    64 s: 1 603 trees take 28.5 h, 3 603 take 64 h: tier 1 000. The median (20 s) would allow 3 000, the
    maximum (200 s) would stop."""
    bench = {"seconds_per_tree": [20.0] * 16 + [40.0, 60.0, 100.0, 200.0], "dump_gb": 0.5, "rss_gb": 0.5}
    plan = _plan(bench)
    assert plan["p90_seconds"] == pytest.approx(64.0)
    assert plan["tier"] == 1000
    assert plan["tier_hours"][1000] == pytest.approx(1603 * 64 / 3600)


def test_j8_ceiling_is_a_parameter_and_other_hours_are_deducted():
    """Constant 36 s per tree, 1 603 trees = 16.03 h: STOP under a ceiling of 16, tier 1 000 under 16.1.
    With `other_hours = 8` and 30 s per tree, 28 h are left: 3 603 trees (30.025 h) no longer fit and
    the plan falls back to 1 000; without the 8 h it is 3 000."""
    assert _plan(_flat(36), ceiling_hours=16.0)["status"] == "stop"
    assert _plan(_flat(36), ceiling_hours=16.1)["tier"] == 1000
    assert _plan(_flat(30))["tier"] == 3000
    assert _plan(_flat(30), other_hours=8.0)["tier"] == 1000


def test_j8_the_resource_rule_does_not_multiply_by_the_threads():
    """AMENDMENT-2: the solver is one multithreaded process, so the RSS and the disk of one tree are
    NOT multiplied by the threads. The measured bench (RSS 4.17 GB, dump 1.03 GB, 10 threads) keeps the 10
    threads; so do 14 threads. Mutation: reintroducing the threads multiplication (`rss x threads`,
    `dump x threads`, the old pre-registered rule) reduces 4.17 GB x 10 to 3 threads."""
    plan = _plan(_flat(10, dump_gb=1.03, rss_gb=4.17, peak_disk_gb=1.03), threads=10)
    assert plan["status"] == "ok" and plan["tier"] == 10000
    assert plan["threads"] == 10
    assert _plan(_flat(10, dump_gb=1.03, rss_gb=4.17), threads=14)["threads"] == 14
    assert _plan(_flat(10, dump_gb=2.0), threads=10)["threads"] == 10
    assert _plan(_flat(10, rss_gb=3.0), threads=10)["threads"] == 10


def test_j8_stop_when_the_peak_rss_exceeds_15_gb():
    """AMENDMENT-2: a peak RSS above 15 GB is a STOP (no tier, no threads, a reason naming the RSS), at
    any thread count, with no reduction of the threads. Mutation: keeping the old 'reduce the threads'
    branch (a run of 10 threads is not retried on fewer) or ignoring the RSS."""
    for threads in (1, 10):
        plan = _plan(_flat(10, rss_gb=15.5), threads=threads)
        assert plan["status"] == "stop" and plan["tier"] is None and plan["threads"] == 0
        assert "RSS" in plan["reason"]


def test_j8_stop_when_the_peak_disk_exceeds_15_gb():
    """AMENDMENT-2: a peak disk above 15 GB is a STOP, whether it is read from `peak_disk_gb` (the dump
    itself being small) or from `dump_gb` alone (a bench without `peak_disk_gb`). Mutation: reading
    only `dump_gb` (misses the first case), only `peak_disk_gb`, or no disk check."""
    plan = _plan(_flat(10, dump_gb=1.0, peak_disk_gb=16.0), threads=10)
    assert plan["status"] == "stop" and plan["tier"] is None and plan["threads"] == 0
    assert "disk" in plan["reason"]
    plan = _plan(_flat(10, dump_gb=20.0), threads=10)
    assert plan["status"] == "stop" and plan["tier"] is None and plan["threads"] == 0
    assert plan["reason"]


def test_j8_exactly_15_gb_of_rss_or_disk_passes():
    """AMENDMENT-2 states `<= 15 GB`: an RSS of exactly 15, a dump of exactly 15 and a peak disk of
    exactly 15 all pass with the 10 threads kept. Mutation: a strict inequality (`< 15`) stops."""
    for extra in ({"rss_gb": 15.0}, {"dump_gb": 15.0}, {"peak_disk_gb": 15.0}):
        plan = _plan(_flat(10, **extra), threads=10)
        assert plan["status"] == "ok" and plan["threads"] == 10 and plan["tier"] == 10000


def test_j8_plan_is_pure_and_does_not_mutate_the_bench():
    """The same literal bench gives the same plan twice, and the input is left as it was."""
    bench = {"seconds_per_tree": [20.0] * 16 + [40.0, 60.0, 100.0, 200.0], "dump_gb": 0.5, "rss_gb": 0.5,
             "exploitability": 0.004, "iterations": 187}
    before = copy.deepcopy(bench)
    assert _plan(bench) == _plan(bench)
    assert bench == before


def test_j8_a_projection_exactly_on_the_ceiling_fits():
    """The pre-registration says the projection must FIT under the ceiling: equality fits (`<=`).
    36 s per tree and a ceiling of exactly `1603 * 36 / 3600` h keep tier 1 000, and tier 3 000 for a
    ceiling of exactly `3603 * 10 / 3600` h at 10 s per tree; one millionth of an hour less stops (or
    falls back). Mutation M13m (strict inequality) stops on the first and falls back on the second."""
    on_the_edge = 1603 * 36.0 / 3600.0
    plan = _plan(_flat(36), ceiling_hours=on_the_edge)
    assert plan["status"] == "ok" and plan["tier"] == 1000
    assert plan["tier_hours"][1000] == on_the_edge
    assert _plan(_flat(36), ceiling_hours=on_the_edge - 1e-6)["status"] == "stop"
    assert _plan(_flat(10), ceiling_hours=3603 * 10.0 / 3600.0)["tier"] == 3000
    assert _plan(_flat(10), ceiling_hours=3603 * 10.0 / 3600.0 - 1e-6)["tier"] == 1000


def test_j8_plan_does_not_reorder_an_unsorted_bench():
    """The bench is read, never rewritten: `seconds_per_tree` keeps its order (the list is NOT sorted
    on input) and the p90 of the same twenty values is 64 s. Mutation M13n (the bench list sorted in
    place) leaves the caller with a sorted list."""
    seconds = [200.0, 20.0, 60.0, 20.0, 20.0, 100.0, 20.0, 20.0, 40.0, 20.0,
               20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0]
    bench = {"seconds_per_tree": list(seconds), "dump_gb": 0.5, "rss_gb": 0.5}
    plan = _plan(bench)
    assert bench["seconds_per_tree"] == seconds
    assert bench["seconds_per_tree"][0] == 200.0
    assert plan["p90_seconds"] == pytest.approx(64.0)
    assert plan["tier"] == 1000
