"""D5 pure verdict (contract DC8): `decide_d5`, no I/O, no clock.

Order: (1) a missing precondition gives `indeterminate` with its causes in the FIXED order `ALL_CAUSES`; (2) `go` when the LOWER bound of
the 95 % interval of `K_floor` is `>= tau`; (3) `no-go` when the UPPER bound is `< tau`, `scope` is `turn+river` and the witnesses
conform; (4) otherwise `indeterminate`. `K_cross` NEVER changes the verdict. A `go` on one street keeps its scope; a `no-go` on one
street is `indeterminate` (the floor measured on one street bounds that street only).

FAIL-CLOSED (I6). Every numeric precondition is written `not (x <= bound)`, so a NaN never passes; a numeric input that is `None`,
NaN or infinite is a `missing-input` and an interval that is not made of two finite numbers `low <= high` is an `invalid-interval`.
The hours of the descriptive extreme run are NOT in the `hours` handed here (the caller excludes the role `extreme`).
`mde_stop` is the stop of the sizing (`sizes.toml` says `stop`: no candidate has `MDE <= tau / 2` under the cap): the cause `mde` with no
number to compare; `k_floor=None` (no main read) is the `missing-input` cause, so a run that stopped before its main read ends here, not in an exception.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

from pokerlm.betenc.d5.constants import (  # noqa: F401
    DISCARDED_MAX_SHARE, FAILED_MAX_SHARE, HOURS_CAP, MDE_FRACTION_OF_TAU, SCOPES, UNCONVERGED_MAX_SHARE,
)

#: The ten causes of the instrument and of the interval, in their fixed order.
CAUSE_ORDER = (
    "missing-input", "evaluator-not-validated", "unconverged-share", "pilot-noise", "mde", "null-nonconforming", "strong-mute",
    "monotonicity", "hours-cap", "invalid-interval",
)
#: The causes of the RUN (I5): trees that failed, pairs the engine refused. They sit right after `unconverged-share`.
RUN_CAUSES = ("failed-trees", "discarded-share")
#: The whole fixed order, `CAUSE_ORDER` with `RUN_CAUSES` inserted after `unconverged-share`.
ALL_CAUSES = CAUSE_ORDER[:3] + RUN_CAUSES + CAUSE_ORDER[3:]

Interval = Optional[Tuple[float, float]]


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _invalid(interval) -> bool:
    try:
        low, high = interval
    except (TypeError, ValueError):
        return True
    return not (_finite(low) and _finite(high)) or low > high


def decide_d5(
    *, k_floor: Interval, k_cross: Interval = None, scope: str, tau: float, evaluator_validated: bool, unconverged_share: float,
    pilot_noise: bool, mde: float, null_ok: bool, strong_alive: bool, monotone: bool, hours: float,
    failed_share: float = 0.0, discarded_share: float = 0.0, mde_stop: bool = False,
) -> Dict:
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r} (expected among {list(SCOPES)})")
    numeric = (tau, unconverged_share, hours, failed_share, discarded_share) + (() if mde_stop else (mde,))
    present = {
        "missing-input": k_floor is None or not all(_finite(v) for v in numeric),
        "evaluator-not-validated": not evaluator_validated,
        "unconverged-share": _finite(unconverged_share) and not (unconverged_share <= UNCONVERGED_MAX_SHARE),
        "failed-trees": _finite(failed_share) and not (failed_share <= FAILED_MAX_SHARE),
        "discarded-share": _finite(discarded_share) and not (discarded_share <= DISCARDED_MAX_SHARE),
        "pilot-noise": bool(pilot_noise),
        "mde": bool(mde_stop) or (_finite(mde) and _finite(tau) and not (mde <= MDE_FRACTION_OF_TAU * tau)),
        "null-nonconforming": not null_ok,
        "strong-mute": not strong_alive,
        "monotonicity": not monotone,
        "hours-cap": _finite(hours) and not (hours < HOURS_CAP),
        "invalid-interval": k_floor is not None and _invalid(k_floor),
    }
    causes = [c for c in ALL_CAUSES if present[c]]
    if causes:
        return {"verdict": "indeterminate", "scope": scope, "causes": causes}
    low, high = k_floor
    if low >= tau:
        verdict = "go"
    elif high < tau and scope == "turn+river":
        verdict = "no-go"
    else:
        verdict = "indeterminate"
    return {"verdict": verdict, "scope": scope, "causes": []}
