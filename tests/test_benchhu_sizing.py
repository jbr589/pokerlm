"""Judge BJ3 (sizing rule of the pilot, ceiling, floor, hour budget) of `pokerlm.benchhu.sizing`.

Contract BC4: `delta_util = 20` BB/100; `n_required = ceil(((z(1 - alpha/2) + z(0.80)) * 50 * sd_d / delta)^2)` with
`alpha = 0.025` (about `59.4 * sd_d^2`); `sd_d` is the standard deviation of the pair DIFFERENCES, per cell, and
the MAXIMUM over the proxy candidates (a proxy close to the reference underestimates it); `n = min(ceiling,
n_required)`, floor 500; above the ceiling the cell is declared under-powered with the MDE actually reached
`(z + z) * 50 * sd_d / sqrt(n)`, never a silent raise. For the primary cells of the FINAL candidates only the
ceiling is lifted to `n_required` (at most 130 000 pairs, and the hour ceiling). Contract BC11: the hour budget is
the sum of its components plus a 25 percent margin, rounded up to the hour; when it overflows, the cells declared
under-powered shrink first, down to a floor of 2 000 pairs, never the protocol.

API pinned by these judges (module `pokerlm.benchhu.sizing`):

- `DELTA_UTILE == 20.0`, `FOLLOW_CAP == 9000`, `TEST_CAP == 10000`, `FLOOR == 500`, `EXT_CAP == 130000`,
  `REDUCTION_FLOOR == 2000`;
- `n_required(sd_d) -> int`;
- `cell_size(sd_by_proxy, *, cap=FOLLOW_CAP, floor=FLOOR, primary_final=False, ext_cap=EXT_CAP, ceiling=None)`
  -> object with `n`, `sd_d` (the maximum), `binding_proxy` (the proxy that gives it), `n_required`,
  `underpowered` (bool: `n < n_required`) and `mde` (BB/100 reached at `n`); `ceiling` is an extra maximum of
  pairs that only applies when `primary_final` is true (the hour ceiling);
- `size_cells(table, **kwargs) -> dict`: `table` maps a cell to its `{proxy: sd_d}`; one `cell_size` per cell;
- `hours_budget(components, *, margin=0.25) -> int`;
- `reduce_to_budget(sizes, underpowered, *, hours_per_pair, budget_hours, floor=REDUCTION_FLOOR) -> dict` and
  `BudgetExceeded(RuntimeError)`.
"""

from __future__ import annotations

import pytest

from pokerlm.benchhu import sizing
from pokerlm.benchhu.sizing import BudgetExceeded, cell_size, hours_budget, n_required, reduce_to_budget, size_cells


def test_bj3_constants_are_the_contract_literals():
    """BJ3. Mutation caught: a changed useful difference, ceiling or floor."""
    assert sizing.DELTA_UTILE == 20.0
    assert (sizing.FOLLOW_CAP, sizing.TEST_CAP, sizing.FLOOR) == (9000, 10000, 500)
    assert (sizing.EXT_CAP, sizing.REDUCTION_FLOOR) == (130000, 2000)


def test_bj3_n_required_follows_the_written_formula():
    """BJ3. Mutation caught: alpha 0.05 instead of 0.025 (49.1 * sd^2 instead of 59.4 * sd^2), a power other
    than 0.80, a missing factor 50, a floor instead of a ceiling in the rounding. Literal values (computed from
    the formula): sd 2 -> 238, 5 -> 1486, 12.5 -> 9283, 30 -> 53466, 60 -> 213864."""
    assert [n_required(sd) for sd in (2, 5, 12.5, 30, 60)] == [238, 1486, 9283, 53466, 213864]


def test_bj3_sd_d_is_the_maximum_over_the_proxies():
    """BJ3. Mutation caught: the minimum or the mean over the proxies (a proxy close to the reference has a high
    pair correlation and underestimates the spread), or the maximum taken over cells instead of proxies."""
    size = cell_size({"null": 10.0, "t07": 12.0, "fold-more": 5.0})
    assert size.sd_d == 12.0
    assert size.binding_proxy == "t07"
    assert size.n_required == 8555
    assert size.n == 8555 and not size.underpowered


def test_bj3_a_ceiling_makes_the_cell_underpowered_and_reports_the_mde_reached():
    """BJ3. Mutation caught: a silent raise of the ceiling, an MDE computed at `n_required` instead of the `n`
    played, an under-powered cell not flagged. sd 30: n_required 53466 > 9000 -> n = 9000, MDE
    3.083 * 50 * 30 / sqrt(9000) = 48.7469 (1.625 * sd)."""
    size = cell_size({"null": 30.0})
    assert size.n_required == 53466
    assert size.n == 9000
    assert size.underpowered is True
    assert size.mde == pytest.approx(48.7469, abs=1e-3)
    capped = cell_size({"null": 30.0}, cap=10000)
    assert capped.n == 10000 and capped.underpowered is True
    assert capped.mde == pytest.approx(3.0830239611778607 * 50 * 30 / 100, rel=1e-9)


def test_bj3_a_cell_that_fits_the_ceiling_reaches_the_useful_difference():
    """BJ3. Mutation caught: an MDE of an adequately powered cell above the 20 BB/100 it was sized for.
    sd 5 -> n 1486, MDE 19.9944."""
    size = cell_size({"null": 5.0})
    assert size.n == 1486 and not size.underpowered
    assert 19.99 < size.mde <= 20.0


def test_bj3_the_floor_is_500_and_is_not_an_under_power():
    """BJ3. Mutation caught: no floor (a cell of 238 pairs), a floor treated as an under-power, a floor applied
    after the ceiling (it would exceed it). sd 2 -> n_required 238, played 500."""
    size = cell_size({"null": 2.0})
    assert size.n_required == 238
    assert size.n == 500
    assert not size.underpowered
    assert size.mde < 20.0


def test_bj3_a_huge_spread_stays_at_the_ceiling_and_never_raises_silently():
    """BJ3. Mutation caught: any relief of the ceiling for an ordinary cell, even a hopeless one. sd 100 ->
    n_required 594065, played 9000, flagged, n_required kept as measured."""
    size = cell_size({"null": 100.0})
    assert (size.n, size.n_required, size.underpowered) == (9000, 594065, True)
    flagged_primary_off = cell_size({"null": 100.0}, primary_final=False, ext_cap=500000)
    assert flagged_primary_off.n == 9000


def test_bj3_primary_cells_of_final_candidates_lift_the_ceiling_to_n_required():
    """BJ3. Mutation caught: the lift applied to every cell, the 130 000 maximum ignored, the hour ceiling
    ignored. sd 40 -> 95051 (<= 130000: n = n_required); sd 60 -> 213864 (> 130000: n = 130000, flagged,
    MDE 25.6523); an hour ceiling of 100000 binds at sd 60."""
    lifted = cell_size({"null": 40.0}, primary_final=True)
    assert lifted.n == 95051 and not lifted.underpowered
    too_big = cell_size({"null": 60.0}, primary_final=True)
    assert too_big.n == 130000 and too_big.underpowered is True
    assert too_big.mde == pytest.approx(25.6523, abs=1e-3)
    hours = cell_size({"null": 60.0}, primary_final=True, ceiling=100000)
    assert hours.n == 100000 and hours.underpowered is True
    not_final = cell_size({"null": 40.0}, ceiling=100000)
    assert not_final.n == 9000


def test_bj3_each_cell_has_its_own_maximum():
    """BJ3. Mutation caught: one `sd_d` shared by all the cells (the maximum taken over cells)."""
    table = {
        "tight-aggressive": {"null": 12.5, "t09": 9.0},
        "maniac": {"null": 30.0, "t09": 31.0},
        "bluff-lo": {"null": 5.0},
    }
    sizes = size_cells(table)
    assert {c: s.sd_d for c, s in sizes.items()} == {"tight-aggressive": 12.5, "maniac": 31.0, "bluff-lo": 5.0}
    assert {c: s.n for c, s in sizes.items()} == {"tight-aggressive": 9000, "maniac": 9000, "bluff-lo": 1486}
    assert {c: s.underpowered for c, s in sizes.items()} == {"tight-aggressive": True, "maniac": True, "bluff-lo": False}


def test_bj3_the_hour_budget_adds_the_components_and_a_quarter_rounded_up():
    """BJ3. Mutation caught: a margin forgotten or applied twice, a rounding to the nearest or down. 3 + 2 + 9 + 4
    + 2.5 + 0.5 = 21 h, +25 percent = 26.25, rounded up: 27."""
    parts = {"pilot": 3.0, "reference": 2.0, "follow": 9.0, "extended": 4.0, "roots": 2.5, "diagnostics": 0.5}
    assert hours_budget(parts) == 27
    assert hours_budget({"a": 8.0}) == 10
    assert hours_budget({"a": 8.0}, margin=0.0) == 8


def test_bj3_the_reduction_shrinks_the_underpowered_cells_first_down_to_the_floor():
    """BJ3. Mutation caught: a powered cell shrunk while an under-powered one could still give; a reduction
    below the 2 000 floor; a silent overflow. Sizes a = 9000 (under-powered), c = 3000 (powered), 0.001 h per
    pair: 12 h; budget 10.5 h -> a = 7500, c untouched; budget 5 h -> a = 2000 then c = 3000 -> 3000 is kept
    until a is at the floor; budget 4 h -> a = 2000, c = 2000; budget 3 h -> `BudgetExceeded`."""
    sizes = {"a": 9000, "c": 3000}
    kwargs = {"hours_per_pair": 0.001}
    assert reduce_to_budget(sizes, {"a"}, budget_hours=12.0, **kwargs) == {"a": 9000, "c": 3000}
    assert reduce_to_budget(sizes, {"a"}, budget_hours=10.5, **kwargs) == {"a": 7500, "c": 3000}
    assert reduce_to_budget(sizes, {"a"}, budget_hours=5.0, **kwargs) == {"a": 2000, "c": 3000}
    assert reduce_to_budget(sizes, {"a"}, budget_hours=4.0, **kwargs) == {"a": 2000, "c": 2000}
    with pytest.raises(BudgetExceeded):
        reduce_to_budget(sizes, {"a"}, budget_hours=3.0, **kwargs)
    assert sizes == {"a": 9000, "c": 3000}


def test_bj3_the_reduction_never_touches_a_cell_already_under_the_floor():
    """BJ3. Mutation caught: a cell below 2 000 raised to the floor by the reduction, or reduced a second
    time. b = 800 stays 800."""
    out = reduce_to_budget({"a": 9000, "b": 800}, {"a"}, hours_per_pair=0.001, budget_hours=5.0)
    assert out == {"a": 4200, "b": 800}
