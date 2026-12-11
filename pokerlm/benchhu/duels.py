"""Duels between versions of the model (contract BC10) and the control of the harness.

The instrument is `pokerlm.weightedit.duel.duel_agents` (duplicate pairs, direct + mirror), reused as is; this module
applies `compute_stat` (the very function of BC3) to its `pair_scores`: the gain of version n+1 against version n in
BB/100, paired by deal.

- control (a): two identical agents given the SAME draw stream on both seats replay the same game in both
  orientations, so every pair is exactly `0.0` and the action logs of the two orientations are identical. It is a
  control of the harness, not a statistic: it must be able to FAIL (a shifted seed, a stream not reset between deals).
- control (b): a different draw stream, judged by the AGGREGATED acceptance rule of BC12 (`accept_null`): a Bonferroni
  family at the 1 percent level on the cells, and a pooled effect compatible with 0 at 1 percent. Amendment 1
  (2026-12-10) redefines the pooled effect (`accept_null_paired`): the cells share their seeds, so it is the z of the
  per-seed mean of the cells; `accept_null`, the rule as tagged, is kept unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import List, Mapping, Optional, Sequence, Tuple

from pokerlm.league.match import STATUS_OK, duplicate_pair_net_bb, play_duplicate
from pokerlm.league.report import Stat, compute_stat

DUEL_ALPHA = 0.025
NULL_FAMILY_LEVEL = 0.01


@dataclass
class DuelPairs:
    pair_scores: List[float]
    n_pairs: int
    gain: Optional[float]
    stat: Stat


def duel_pairs(agent_a, agent_b, seeds: Sequence[int], *, alpha: float = DUEL_ALPHA) -> DuelPairs:
    """Gain of `agent_a` against `agent_b` (BB/100), by the existing duplicate instrument then `compute_stat`."""
    from pokerlm.weightedit import duel as duel_module

    out = duel_module.duel_agents(agent_a, agent_b, list(seeds))
    scores = list(out["pair_scores"])
    stat = compute_stat(scores, alpha=alpha)
    return DuelPairs(pair_scores=scores, n_pairs=len(scores), gain=stat.bb_per_100, stat=stat)


def duel(
    ckpt_a, ckpt_b, seeds: Sequence[int], *, expect_sha256_a: str, expect_sha256_b: str,
    temperature_a: Optional[float] = None, temperature_b: Optional[float] = None,
    offset_a: int = 0, offset_b: int = 0, device: str = "cpu", alpha: float = DUEL_ALPHA,
) -> DuelPairs:
    """Two explicit checkpoints, both digests mandatory: a wrong digest is `SystemExit(2)` BEFORE anything is loaded
    (`weightedit.measure.verify_checkpoint`). The seat of each version draws with `seed ^ offset`."""
    from pokerlm.weightedit import measure

    measure.verify_checkpoint(ckpt_a, expect_sha256_a)
    measure.verify_checkpoint(ckpt_b, expect_sha256_b)
    from pokerlm.benchhu.witness import DrawOffsetAgent
    from pokerlm.model import load_model

    agent_a = DrawOffsetAgent(load_model(str(ckpt_a)), offset=offset_a, device=device, temperature=temperature_a)
    agent_b = DrawOffsetAgent(load_model(str(ckpt_b)), offset=offset_b, device=device, temperature=temperature_b)
    return duel_pairs(agent_a, agent_b, seeds, alpha=alpha)


# ── control (a) ──────────────────────────────────────────────────────────────

@dataclass
class ControlA:
    logs_identical: bool
    pair_scores: List[float]
    exact_zero: bool
    aborted: int
    ok: bool
    gain: Optional[float]
    stat: Stat = field(repr=False)


def control_a(agent_a, agent_b, seeds: Sequence[int]) -> ControlA:
    """Plays the duplicate pairs and checks that, deal by deal, the `(seat, token)` log of the direct orientation
    equals the one of the mirror orientation and that every pair is exactly `0.0`."""
    identical, scores, aborted = True, [], 0
    for seed in seeds:
        first, second = play_duplicate(int(seed), agent_a, agent_b)
        aborted += (first.status != STATUS_OK) + (second.status != STATUS_OK)
        log_first = [(e.seat, e.token) for e in first.action_log]
        log_second = [(e.seat, e.token) for e in second.action_log]
        identical = identical and log_first == log_second
        scores.append(duplicate_pair_net_bb(first, second))
    exact_zero = bool(scores) and all(score == 0.0 for score in scores)
    stat = compute_stat(scores, alpha=DUEL_ALPHA)
    return ControlA(
        logs_identical=identical, pair_scores=scores, exact_zero=exact_zero, aborted=aborted,
        ok=identical and exact_zero and aborted == 0, gain=stat.bb_per_100, stat=stat,
    )


# ── control (b): the aggregated acceptance rule ──────────────────────────────

def null_threshold(k: int) -> float:
    """`z(1 - 0.01 / (2k))`: the two-sided Bonferroni quantile of a family of `k` cells at the 1 percent level."""
    if k < 1:
        raise ValueError("a family has at least one cell")
    return NormalDist().inv_cdf(1.0 - NULL_FAMILY_LEVEL / (2.0 * k))


@dataclass
class NullVerdict:
    accepted: bool
    threshold: float
    z_values: List[float]
    pooled_z: float
    cells_ok: bool
    pooled_ok: bool


def _z(gain: float, se: float) -> float:
    if se > 0:
        return gain / se
    return 0.0 if gain == 0 else math.copysign(math.inf, gain)


def accept_null(cells: Sequence[Tuple[float, float]]) -> NullVerdict:
    """`cells` is a list of `(gain, se)`. Accepted iff every `|gain_i| <= threshold * se_i` and the pooled mean
    (`mean(gain)`, standard error `sqrt(sum(se^2)) / k`) satisfies `|z| <= z(0.995)`."""
    cells = list(cells)
    if not cells:
        raise ValueError("the null witness needs at least one cell")
    k = len(cells)
    threshold = null_threshold(k)
    z_values = [_z(gain, se) for gain, se in cells]
    cells_ok = all(abs(z) <= threshold for z in z_values)
    mean = sum(gain for gain, _ in cells) / k
    pooled_se = math.sqrt(sum(se * se for _, se in cells)) / k
    pooled_z = _z(mean, pooled_se)
    pooled_ok = abs(pooled_z) <= NormalDist().inv_cdf(1.0 - NULL_FAMILY_LEVEL / 2.0)
    return NullVerdict(
        accepted=cells_ok and pooled_ok, threshold=threshold, z_values=z_values, pooled_z=pooled_z,
        cells_ok=cells_ok, pooled_ok=pooled_ok,
    )


# ── Amendment 1 (2026-12-10): the pooled effect accounts for the seeds the cells share ─────────────────────────────

@dataclass
class PairedNullVerdict:
    """Verdict of `accept_null_paired`. `cells` holds, per cell, `(name, gain, se, z)` on the pairs of the cell itself;
    `pooled_*` are the `compute_stat` of the per-seed mean over the seeds present in EVERY cell."""
    accepted: bool
    threshold: float
    pooled_threshold: float
    cells: List[Tuple[str, Optional[float], Optional[float], float]]
    cells_ok: bool
    pooled_gain: Optional[float]
    pooled_se: Optional[float]
    pooled_z: float
    pooled_ok: bool
    n_seeds: int
    n_excluded: int


def accept_null_paired(
    cell_pairs: Mapping[str, Mapping[int, float]], alpha: float = NULL_FAMILY_LEVEL,
) -> PairedNullVerdict:
    """Amendment 1 to BC12. `cell_pairs[cell][seed]` is the pair score (candidate minus reference for an opponent
    cell, the duel pair score for duel (b)). The cells of the null witness play the SAME seeds, so they are not
    independent samples. Per cell: the condition of `accept_null` unchanged, `|gain_i| <= z(1 - alpha / (2k)) * SE_i`
    with `gain_i` and `SE_i` from `compute_stat` on the pairs of the cell. Pooled: the per-seed mean over the `k`
    cells, on the seeds present in every cell (a seed missing from a cell is excluded and counted, never read as 0),
    through `compute_stat`; accepted iff `|z| <= z(1 - alpha / 2)`."""
    names = list(cell_pairs)
    if not names:
        raise ValueError("the null witness needs at least one cell")
    k = len(names)
    threshold = NormalDist().inv_cdf(1.0 - alpha / (2.0 * k))
    pooled_threshold = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    cells = []
    for name in names:
        stat = compute_stat(list(cell_pairs[name].values()), alpha=alpha)
        z = _z(stat.bb_per_100, stat.se) if stat.se is not None and stat.bb_per_100 is not None else math.inf
        cells.append((name, stat.bb_per_100, stat.se, z))
    cells_ok = all(abs(z) <= threshold for _, _, _, z in cells)
    common = sorted(set.intersection(*(set(cell_pairs[name]) for name in names)))
    n_excluded = len(set.union(*(set(cell_pairs[name]) for name in names))) - len(common)
    per_seed = [sum(cell_pairs[name][seed] for name in names) / k for seed in common]
    stat = compute_stat(per_seed, alpha=alpha)
    if stat.se is None or stat.bb_per_100 is None:
        pooled_z, pooled_ok = math.inf, False
    else:
        pooled_z = _z(stat.bb_per_100, stat.se)
        pooled_ok = abs(pooled_z) <= pooled_threshold
    return PairedNullVerdict(
        accepted=cells_ok and pooled_ok, threshold=threshold, pooled_threshold=pooled_threshold, cells=cells,
        cells_ok=cells_ok, pooled_gain=stat.bb_per_100, pooled_se=stat.se, pooled_z=pooled_z, pooled_ok=pooled_ok,
        n_seeds=len(common), n_excluded=n_excluded,
    )


__all__ = [
    "ControlA", "DUEL_ALPHA", "DuelPairs", "NULL_FAMILY_LEVEL", "NullVerdict", "PairedNullVerdict", "accept_null",
    "accept_null_paired", "control_a", "duel", "duel_pairs", "null_threshold",
]
