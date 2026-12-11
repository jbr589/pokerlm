"""Lexicographic selection of the configuration on V (pre-registration `[selection]`): a pure function.

1. keep the rows that pass every veto (degradation STRICTLY below the margin; NaN or `diverged` never passes);
2. keep those whose V KL is within 5 % (relative, bound included) of the lowest V KL AMONG THE SURVIVORS;
3. take the lowest G2; ties: smallest layer, then smallest learning rate (then beta, for determinism);
4. no survivor -> `NoConfigPasses` (a stop: no configuration is frozen).
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Sequence

VETOES = ("G0", "G0b", "G1", "G2", "G9")
BAND = 0.05


class NoConfigPasses(RuntimeError):
    """No grid configuration passes the vetoes on V."""


def _passes(row: Mapping, margins: Mapping) -> bool:
    if row.get("diverged"):
        return False
    if not math.isfinite(row["kl_v"]):
        return False
    return all(math.isfinite(row[g]) and row[g] < margins[g] for g in VETOES)


def select_config(rows: Sequence[Mapping], margins: Mapping) -> Dict:
    survivors = [r for r in rows if _passes(r, margins)]
    if not survivors:
        raise NoConfigPasses("no configuration passes the vetoes on V: nothing is frozen")
    best = min(r["kl_v"] for r in survivors)
    band = [r for r in survivors if r["kl_v"] <= (1.0 + BAND) * best]
    return dict(min(band, key=lambda r: (r["G2"], r["layer"], r["lr"], r["beta"])))
