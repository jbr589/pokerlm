"""The decision table of the benchmark (contract BC8): a pure function, and the ex-ante proof of liveness.

STAGE 0 (reference only, before the second campaign), thresholds relative to a measured base:

- branch `d` (encoding of the bet sizes): on at least one stratum among S1, S2, S3 the excess `>= tau_d` AND the lower
  bound of its interval is `> 0`;
- branch `c` (solver / engine correspondence): the coverage is `< tau_c`, or the excess of the p90 rounding error over
  the p90 of a log-uniform grid is `>= tau_r` (the criterion "p90 > 0.10" is RETIRED: it fires by construction);
- branch `obj` (learning signal): the hero's share of the loss (D2) on at least one street is `< tau_obj`;
- otherwise `proceed`. A missing input is `indeterminate`, never a default value, unless a branch of higher priority
  already fires. Priority `d > c > obj`.

STAGE 1 (after the follow-up reads of the second campaign): see `decide_stage1`; the bigger model `b` is LOCKED until
D3 is executed AND D1, D2, D4 are done; the key of the lock is an argument.

LIVENESS (`branch_liveness`): a branch is `alive` when at least one stratum of the development data triggers it and at
least one does not. Otherwise the a priori threshold is recalibrated, before the tag, to the round value (1, 2 or 5
times a power of ten) nearest to it in `(min, max]` of the strata, unless that value is below the noise floor, in which
case the recalibration is refused and the branch is declared `saturated` (all strata trigger) or `mute` (none).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional

TABLE = {"tau_d": 0.05, "tau_c": 0.30, "tau_r": 0.03, "tau_obj": 0.15}
NOISE_FLOOR = 0.01
STRATA_D = ("S1", "S2", "S3")
STREETS = ("preflop", "flop", "turn", "river")
PRIORITY = ("d", "c", "obj")
_PRECISION = 12  # decimals kept when two measured values are subtracted (no spurious flip at a threshold)


@dataclass
class Decision:
    branch: str
    triggered: List[str] = field(default_factory=list)


def _num(value) -> Optional[float]:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        return None
    return float(value)


def _tri(flags: List[Optional[bool]]) -> Optional[bool]:
    """True when one is true, None when one is unknown, False when all are false."""
    if any(f is True for f in flags):
        return True
    if any(f is None for f in flags):
        return None
    return False


def _eval_d(inputs: Mapping, table: Mapping) -> Optional[bool]:
    section = inputs.get("d")
    section = section if isinstance(section, Mapping) else {}
    flags: List[Optional[bool]] = []
    for name in STRATA_D:
        entry = section.get(name)
        entry = entry if isinstance(entry, Mapping) else {}
        excess, low = _num(entry.get("excess")), _num(entry.get("ci_low"))
        if excess is None or low is None:
            flags.append(None)
        else:
            flags.append(excess >= table["tau_d"] and low > 0.0)
    return _tri(flags)


def _eval_c(inputs: Mapping, table: Mapping) -> Optional[bool]:
    section = inputs.get("c")
    section = section if isinstance(section, Mapping) else {}
    coverage = _num(section.get("coverage"))
    p90, grid = _num(section.get("rounding_p90")), _num(section.get("grid_p90"))
    low_coverage = None if coverage is None else coverage < table["tau_c"]
    rounding = None if p90 is None or grid is None else round(p90 - grid, _PRECISION) >= table["tau_r"]
    return _tri([low_coverage, rounding])


def _eval_obj(inputs: Mapping, table: Mapping) -> Optional[bool]:
    section = inputs.get("obj")
    section = section if isinstance(section, Mapping) else {}
    flags = []
    for street in STREETS:
        share = _num(section.get(street))
        flags.append(None if share is None else share < table["tau_obj"])
    return _tri(flags)


_EVALUATORS = {"d": _eval_d, "c": _eval_c, "obj": _eval_obj}


def decide(inputs: Mapping, table: Mapping = TABLE) -> Decision:
    """The stage-0 decision. `inputs` is never modified."""
    states = {branch: _EVALUATORS[branch](inputs, table) for branch in PRIORITY}
    triggered = [branch for branch in PRIORITY if states[branch] is True]
    for branch in PRIORITY:
        if states[branch] is True:
            return Decision(branch=branch, triggered=triggered)
        if states[branch] is None:
            return Decision(branch="indeterminate", triggered=triggered)
    return Decision(branch="proceed", triggered=[])


def load_table(path) -> Dict[str, float]:
    """The thresholds of `[table]` in a `decision-table.toml` (the a priori values, or the ones recalibrated before the
    tag by `branch_liveness`); a missing or unknown key raises."""
    doc = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    table = doc.get("table")
    if not isinstance(table, dict) or set(table) != set(TABLE):
        raise ValueError(f"{path}: [table] must hold exactly {sorted(TABLE)}")
    return {key: float(table[key]) for key in TABLE}


# ── stage 1 ──────────────────────────────────────────────────────────────────

LOCK_KEYS = ("D1", "D2", "D3", "D4")


@dataclass
class Stage1:
    branch: str
    steps: List[str]
    verdict: str
    locked: Optional[str]
    escalation_required: bool


def _lock_reason(lock: Mapping) -> Optional[str]:
    if not lock.get("D3"):
        return "D3 not executed"
    for key in ("D1", "D2", "D4"):
        if not lock.get(key):
            return f"{key} not done"
    return None


def decide_stage1(state: Mapping, *, lock: Mapping) -> Stage1:
    """Stage 1: the step order after the follow-up reads. A capped fit verifies targets, mask and optimisation, then the
    bigger model `b` (locked until D3 is executed and D1, D2, D4 are done); a good fit that is weak on the reserved
    roots asks for more trees (`a`); a good reserved fit with a null duel gain tries `c`, then `d`, before `a`. `a` and
    `b` never go without the escalation rule of the amendment."""
    train, reserved = state["train_fit"], state["reserved_fit"]
    if train not in ("capped", "good") or reserved not in ("weak", "good"):
        raise ValueError(f"state outside the vocabulary: {dict(state)!r}")
    if train == "capped":
        reason = _lock_reason(lock)
        return Stage1(
            branch="b", steps=["verify-targets-mask-optimisation", "b"],
            verdict=f"locked: {reason}" if reason else "b", locked=reason, escalation_required=True,
        )
    if reserved == "weak":
        return Stage1(branch="a", steps=["a"], verdict="a", locked=None, escalation_required=True)
    if state["duel_gain_null"]:
        return Stage1(branch="c", steps=["c", "d", "a"], verdict="c", locked=None, escalation_required=False)
    return Stage1(branch="proceed", steps=[], verdict="proceed", locked=None, escalation_required=False)


# ── liveness ─────────────────────────────────────────────────────────────────

@dataclass
class Liveness:
    status: str
    threshold: float
    original: float
    recalibrated: bool
    triggered: Dict[str, bool]


def _fires(value: float, threshold: float, direction: str) -> bool:
    return value >= threshold if direction == "ge" else value < threshold


def round_values(low: float, high: float) -> List[float]:
    """The round values (1, 2 or 5 times a power of ten) in `(low, high]`, ascending."""
    found = [float(f"{m}e{k}") for k in range(-9, 10) for m in (1, 2, 5)]
    return [v for v in sorted(found) if low < v <= high]


def branch_liveness(branch: Mapping, strata: Mapping[str, float]) -> Liveness:
    threshold, direction = float(branch["threshold"]), branch["direction"]
    if direction not in ("ge", "lt"):
        raise ValueError(f"direction outside the vocabulary: {direction!r}")
    if not strata:
        raise ValueError("no stratum")
    triggered = {name: _fires(float(v), threshold, direction) for name, v in strata.items()}
    if any(triggered.values()) and not all(triggered.values()):
        return Liveness("alive", threshold, threshold, False, triggered)
    status = "saturated" if all(triggered.values()) else "mute"
    values = [float(v) for v in strata.values()]
    candidates = round_values(min(values), max(values))
    if candidates:
        nearest = min(candidates, key=lambda v: (abs(v - threshold), v))
        if nearest >= NOISE_FLOOR:
            moved = {name: _fires(float(v), nearest, direction) for name, v in strata.items()}
            return Liveness("alive", nearest, threshold, True, moved)
    return Liveness(status, threshold, threshold, False, triggered)


__all__ = [
    "Decision", "Liveness", "NOISE_FLOOR", "PRIORITY", "STRATA_D", "STREETS", "Stage1", "TABLE", "branch_liveness",
    "decide", "decide_stage1", "load_table", "round_values",
]
