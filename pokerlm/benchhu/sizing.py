"""Sizing rule of the pilot, ceilings, floor and the hour budget (contracts BC4 and BC11). Pure.

`n_required = ceil(((z(1 - alpha/2) + z(0.80)) * 50 * sd_d / DELTA_UTILE)^2)` with `alpha = 0.025` (about
`59.4 * sd_d^2`). `sd_d` is the standard deviation of the pair DIFFERENCES per cell, and the MAXIMUM over the proxy
candidates (a proxy close to the reference has a high pair correlation and underestimates it). `n = min(cap,
n_required)` with a floor of 500; above the cap the cell is declared under-powered with the MDE actually reached, never
raised silently. For the primary cells of the FINAL candidates only, the cap is lifted to `n_required`, within
`EXT_CAP` pairs and the hour ceiling.

The hour budget (BC11) is the sum of its components plus a margin, rounded up to the hour. When it overflows, the cells
declared under-powered shrink first, then the others, down to `REDUCTION_FLOOR` pairs; below that, `BudgetExceeded`:
the benchmark stops, the protocol is never weakened.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Dict, Iterable, Mapping, Optional

from pokerlm.league.report import MDE_POWER

DELTA_UTILE = 20.0
SIZING_ALPHA = 0.025
FOLLOW_CAP = 9000
TEST_CAP = 10000
FLOOR = 500
EXT_CAP = 130000
REDUCTION_FLOOR = 2000

_Z = NormalDist().inv_cdf(1.0 - SIZING_ALPHA / 2.0) + NormalDist().inv_cdf(MDE_POWER)


class BudgetExceeded(RuntimeError):
    """The hour budget cannot be met without going below the floor of the reduction."""


@dataclass(frozen=True)
class CellSize:
    n: int
    sd_d: float
    binding_proxy: str
    n_required: int
    underpowered: bool
    mde: float


def n_required(sd_d: float) -> int:
    """Pairs needed to detect `DELTA_UTILE` BB/100 at the written power."""
    if not isinstance(sd_d, (int, float)) or isinstance(sd_d, bool) or not math.isfinite(sd_d) or sd_d < 0:
        raise ValueError(f"sd_d must be a finite non-negative number (got {sd_d!r})")
    return math.ceil((_Z * 50.0 * sd_d / DELTA_UTILE) ** 2)


def mde_at(sd_d: float, n: int) -> float:
    """BB/100 detectable at `n` pairs, at the sizing alpha and power."""
    return _Z * 50.0 * sd_d / math.sqrt(n)


def cell_size(
    sd_by_proxy: Mapping[str, float],
    *,
    cap: int = FOLLOW_CAP,
    floor: int = FLOOR,
    primary_final: bool = False,
    ext_cap: int = EXT_CAP,
    ceiling: Optional[int] = None,
) -> CellSize:
    """The size of one cell from the `sd_d` of each proxy candidate. `ceiling` (the hour ceiling) only binds a
    primary cell of a final candidate, the one case where the cap is lifted."""
    if not sd_by_proxy:
        raise ValueError("a cell needs at least one proxy standard deviation")
    for proxy, sd in sd_by_proxy.items():
        n_required(sd)  # validates
    binding = max(sd_by_proxy, key=lambda proxy: (sd_by_proxy[proxy], -list(sd_by_proxy).index(proxy)))
    sd_d = float(sd_by_proxy[binding])
    needed = n_required(sd_d)
    if primary_final:
        limit = ext_cap if ceiling is None else min(ext_cap, ceiling)
    else:
        limit = cap
    n = max(floor, min(limit, needed))
    return CellSize(n=n, sd_d=sd_d, binding_proxy=binding, n_required=needed, underpowered=n < needed, mde=mde_at(sd_d, n))


def size_cells(table: Mapping[str, Mapping[str, float]], **kwargs) -> Dict[str, CellSize]:
    """One `cell_size` per cell; each cell has its own maximum over the proxies."""
    return {cell: cell_size(by_proxy, **kwargs) for cell, by_proxy in table.items()}


def hours_budget(components: Mapping[str, float], *, margin: float = 0.25) -> int:
    """Sum of the components plus the margin, rounded UP to the hour."""
    total = sum(float(v) for v in components.values()) * (1.0 + margin)
    return math.ceil(round(total, 9))


def reduce_to_budget(
    sizes: Mapping[str, int],
    underpowered: Iterable[str],
    *,
    hours_per_pair: float,
    budget_hours: float,
    floor: int = REDUCTION_FLOOR,
) -> Dict[str, int]:
    """Shrinks the sizes to fit the budget: the under-powered cells first (the largest first), then the others, never
    below `floor` and never raising a cell already below it. Raises `BudgetExceeded` when that is not enough. The input
    is not modified."""
    out = {cell: int(n) for cell, n in sizes.items()}
    allowed = math.floor(budget_hours / hours_per_pair + 1e-9)
    excess = sum(out.values()) - allowed
    flagged = set(underpowered)
    order = sorted((c for c in out if c in flagged), key=lambda c: (-out[c], c))
    order += sorted((c for c in out if c not in flagged), key=lambda c: (-out[c], c))
    for cell in order:
        if excess <= 0:
            break
        give = min(excess, max(0, out[cell] - floor))
        out[cell] -= give
        excess -= give
    if excess > 0:
        raise BudgetExceeded(
            f"the budget of {budget_hours} h cannot be met: {excess} pair(s) too many with every cell at {floor}"
        )
    return out


__all__ = [
    "BudgetExceeded", "CellSize", "DELTA_UTILE", "EXT_CAP", "FLOOR", "FOLLOW_CAP", "REDUCTION_FLOOR", "TEST_CAP",
    "cell_size", "hours_budget", "mde_at", "n_required", "reduce_to_budget", "size_cells",
]
