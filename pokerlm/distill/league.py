"""The secondary league, reported as a PAIRED difference with the reference (`AMENDMENT-3`, point 3).

Never a success criterion. The journals of the rule bots hold the ADVERSARY's net result, so PokerLM's pair score
is the opposite. Per deal seed: `50 x (direct.net_bb_llm_seat0 + mirror.net_bb_llm_seat1)` in BB/100; the arm
score of a deal is the mean over the training seeds; the statistic is `arm - reference` from PokerLM's side
(positive = the distilled model is ahead of the reference). A deal aborted or missing in ANY journal is excluded
and counted. The interval is the 95 % percentile bootstrap over the deals, 2 000 resamples,
`default_rng(BOOT_SEED + 2)`. The KL is measured at T = 1 and the league is played at T = 0.8 (a written limit).
"""

from __future__ import annotations

from statistics import NormalDist
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

BOOT_SEED = 20270103
N_BOOT = 2000
ADVERSARIES = ("tight-passive", "tight-aggressive", "maniac", "always-fold", "random-legal")
TARGETS = ("tight-aggressive", "maniac")
SEED_MIN, SEED_MAX = 20000, 21999


def pair_scores(records: Sequence[Mapping]) -> Dict[int, float]:
    """Deal seed -> the ADVERSARY's pair score (not yet in BB/100), only for complete deals."""
    by: Dict[int, dict] = {}
    for r in records:
        by.setdefault(r["seed"], {})[r["orientation"]] = r
    out: Dict[int, float] = {}
    for seed, o in by.items():
        d, m = o.get("direct"), o.get("mirror")
        if not d or not m or d.get("status") != "ok" or m.get("status") != "ok":
            continue
        a, b = d.get("net_bb_llm_seat0"), m.get("net_bb_llm_seat1")
        if a is None or b is None:
            continue
        out[seed] = float(a) + float(b)
    return out


def paired_difference(arm_runs: Sequence[Sequence[Mapping]], ref_records: Sequence[Mapping]) -> Dict:
    arms = [pair_scores(run) for run in arm_runs]
    ref = pair_scores(ref_records)
    universe = set(ref)
    for run, scores in zip(arm_runs, arms):
        universe |= {r["seed"] for r in run}
    universe |= {r["seed"] for r in ref_records}
    kept = sorted(s for s in universe if s in ref and all(s in a for a in arms))
    excluded = sorted(universe - set(kept))
    if not kept:
        raise ValueError("no deal is complete in every journal")
    diffs = [50.0 * (ref[s] - sum(a[s] for a in arms) / len(arms)) for s in kept]
    n = len(diffs)
    pick = np.random.default_rng(BOOT_SEED + 2).integers(0, n, size=(N_BOOT, n))
    means = np.asarray(diffs, dtype=np.float64)[pick].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"n_deals": n, "excluded_seeds": excluded, "n_excluded": len(excluded), "diffs_bb100": diffs,
            "delta_bb100": float(np.mean(diffs)), "ci95": [float(low), float(high)]}


def mde_bb100(sd_pair: float, n_pairs: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Conservative: sd of the reference pair score, correlation 0 between arm and reference (`sqrt(2)`)."""
    z = NormalDist().inv_cdf
    return (z(1 - alpha / 2) + z(power)) * 50.0 * sd_pair * (2.0 ** 0.5) / (n_pairs ** 0.5)


def escalation(intervals: Mapping[str, Tuple[float, float]]) -> Dict:
    """Binding rule: more trees only if the paired interval lies ENTIRELY above 0 against `tight-aggressive` or
    `maniac` and NO adversary has an interval entirely below 0."""
    unknown = sorted(set(intervals) - set(ADVERSARIES))
    if unknown:
        raise ValueError(f"unknown adversary name(s): {unknown}")
    reasons: List[str] = []
    if not any(a in intervals and intervals[a][0] > 0 for a in TARGETS):
        reasons.append("no paired interval is entirely above 0 against tight-aggressive or maniac: study the bet abstraction and the state coverage, not more trees")
    for a in ADVERSARIES:
        if a in intervals and intervals[a][1] < 0:
            reasons.append(f"the paired interval against {a} is entirely below 0")
    return {"allowed": not reasons, "reasons": reasons}
