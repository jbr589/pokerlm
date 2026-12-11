"""The choice of the training tier from the solver bench.

Pure: a `bench.json` content in, a plan out; no file, no clock. The rule is pre-registered
(`[generation]`): stop at the highest COMPLETE tier whose projection fits under the wall-hour ceiling
after reserving the hours of the trees of the test set T, the projection being `trees x p90 of the
bench seconds per tree`. It stops when 1 000 training trees plus the 603 evaluation trees do not fit,
and on a resource limit, as amended by `AMENDMENT-2`: the solver is ONE multithreaded process (its threads share
the memory, one dump per tree), so the rule bears on the process, with NO multiplication by the threads and no
automatic reduction of them. STOP when the peak RSS, or the peak disk (`max(dump_gb, peak_disk_gb)`, the latter
when present), exceeds 15 GB (`<=` passes); otherwise the requested threads are kept as they are.
The projected hours are never rescaled by the threads: the bench is measured at the thread count of the run.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

TIER_SIZES = (1000, 3000, 10000)
T_TREES = 402
V_TREES = 201
EVAL_TREES = T_TREES + V_TREES  # 603
CEILING_HOURS = 36.0
RESOURCE_CAP_GB = 15.0
P90 = 90


def plan_tiers(bench: dict, *, threads: int, ceiling_hours: float = CEILING_HOURS, other_hours: float = 0.0) -> Dict:
    """`{status, tier, threads, p90_seconds, reserved_t_hours, tier_hours, reason}` (see the module docstring)."""
    seconds = [float(s) for s in bench["seconds_per_tree"]]
    if not seconds:
        raise ValueError("the bench holds no tree")
    p90 = float(np.percentile(seconds, P90))
    tier_hours = {n: (n + EVAL_TREES) * p90 / 3600.0 for n in TIER_SIZES}
    plan: Dict = {
        "status": "stop",
        "tier": None,
        "threads": 0,
        "p90_seconds": p90,
        "reserved_t_hours": T_TREES * p90 / 3600.0,
        "tier_hours": tier_hours,
        "reason": "",
    }
    rss_gb = float(bench["rss_gb"])
    disk_gb = max(float(bench["dump_gb"]), float(bench.get("peak_disk_gb", 0.0)))
    if rss_gb > RESOURCE_CAP_GB:
        plan["reason"] = f"resource stop: peak RSS {rss_gb} GB exceeds {RESOURCE_CAP_GB} GB"
        return plan
    if disk_gb > RESOURCE_CAP_GB:
        plan["reason"] = f"resource stop: peak disk {disk_gb} GB exceeds {RESOURCE_CAP_GB} GB"
        return plan
    plan["threads"] = threads
    available = ceiling_hours - other_hours
    fitting: Optional[int] = None
    for n in TIER_SIZES:
        if tier_hours[n] <= available + 1e-12:
            fitting = n
    if fitting is None:
        plan["reason"] = (
            f"stop: {TIER_SIZES[0]} training + {EVAL_TREES} evaluation trees need {tier_hours[TIER_SIZES[0]]:.1f} h, "
            f"above the {available:.1f} h left under the {ceiling_hours:.1f} h ceiling"
        )
        return plan
    plan["status"] = "ok"
    plan["tier"] = fitting
    return plan
