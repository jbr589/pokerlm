"""Paired gain of a candidate against the reference, and the primary family (contract BC3).

For a candidate `c`, the reference `r`, one opponent and a seed `s`: `d(s) = pair_c(s) - pair_r(s)` where `pair` is the
league's duplicate pair (`direct.net_bb_llm_seat0 + mirror.net_bb_llm_seat1`, summed by
`pokerlm.league.report.pair_scores_for_model`, which this module calls and does not copy). The gain is
`50 * mean(d)` BB/100; the interval, p, SE and MDE are `compute_stat(d, alpha=...)` called as is. The primary family
is two comparisons (`tight-aggressive`, `maniac`) under Holm-2 at `alpha = 0.05`, the MDE being computed at
`alpha = 0.025` (the first Holm step); every other cell is descriptive and carries no p-value.

A seed without both orientations on one side, or absent from the other side, is excluded from BOTH sides and counted.

The seat of the candidate in a journal line. The league writes its subject on the llm seats (`model` is the subject). The
benchmark's `run.play_cell` journals the OPPONENT bot as `model` (its seats are the llm seats) and the candidate under
`opponent`, so the candidate holds the other seats: its pair score is `direct.net_bb_llm_seat1 +
mirror.net_bb_llm_seat0`, the number `pairs.tsv` carries. `pair_map` recognises those lines by their `model`, a rule-based opponent (`OPPONENT_MODELS`: the
names `bots.make_opponent` accepts and the league's free controls), swaps the two seats and only then calls the
league's function, so the same seed gives the same score from the journal and from `pairs.tsv`. That is also the
convention of `league --report --vs-pokerlm`, whose adversary is `model` and whose subject is the other side. A line
whose `model` is the subject itself (any other name, or none) is read as before. Lines of more than one `model` in one
call are refused (a cell has one opponent, and its `model` decides the seats).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

from pokerlm.benchhu.bots import BOT_PARAMS
from pokerlm.league.report import WITNESSES, Stat, compute_stat, holm_adjust, pair_scores_for_model
from pokerlm.league.rulebots import PROFILES

PRIMARY_CELLS = ("tight-aggressive", "maniac")
PRIMARY_ALPHA = 0.05
MDE_ALPHA = 0.025

_DIRECT, _MIRROR = "direct", "mirror"

#: A `model` that names a rule-based opponent (every name `bots.make_opponent` accepts, and the league's free controls):
#: the subject of such a line is on the other seats.
OPPONENT_MODELS = frozenset((*PROFILES, *BOT_PARAMS, *WITNESSES))


@dataclass
class PairedResult:
    d: List[float]
    n_pairs: int
    excluded: int
    gain: Optional[float]
    stat: Stat
    seeds: List[int]


def complete_seeds(rows: Iterable[Mapping]) -> set:
    """The seeds whose two orientations are both present in `rows`."""
    seen: Dict[int, set] = {}
    for row in rows:
        seed, orientation = row.get("seed"), row.get("orientation")
        if isinstance(seed, int) and not isinstance(seed, bool) and orientation in (_DIRECT, _MIRROR):
            seen.setdefault(seed, set()).add(orientation)
    return {seed for seed, got in seen.items() if got == {_DIRECT, _MIRROR}}


def _seen_seeds(rows: Iterable[Mapping]) -> set:
    return {r["seed"] for r in rows if isinstance(r.get("seed"), int) and not isinstance(r.get("seed"), bool)}


def candidate_seats(rows: Sequence[Mapping]) -> List[Mapping]:
    """`rows` with the candidate on the llm seats: a benchmark line (its `model` is the opponent bot) has its two seats
    swapped; a line whose `model` is the subject (any other name, or none) is returned as is. Lines of two `model` values raise `ValueError`."""
    rows = list(rows)
    models = {row.get("model") for row in rows}
    if len(models) > 1:
        raise ValueError(f"the lines of one cell have one model (got {sorted(map(str, models))})")
    if not models or next(iter(models)) not in OPPONENT_MODELS:
        return rows
    return [
        {**row, "net_bb_llm_seat0": row.get("net_bb_llm_seat1"), "net_bb_llm_seat1": row.get("net_bb_llm_seat0")}
        for row in rows
    ]


def pair_map(rows: Sequence[Mapping], seeds: Iterable[int]) -> Dict[int, float]:
    """`{seed: the candidate's pair score}` for the given complete seeds, by the league's own function, on the lines
    with the candidate on the llm seats (`candidate_seats`)."""
    ordered = sorted(seeds)
    keep = set(ordered)
    scores = pair_scores_for_model(candidate_seats([row for row in rows if row.get("seed") in keep]))[0]
    if len(scores) != len(ordered):
        raise ValueError("the pair scores of the league do not line up with the complete seeds")
    return dict(zip(ordered, scores))


def paired_from_maps(
    candidate: Mapping[int, float], reference: Mapping[int, float], *, alpha: float = MDE_ALPHA, excluded: int = 0
) -> PairedResult:
    """`d` on the seeds both maps hold; the seeds held by one map only are counted as excluded."""
    common = sorted(set(candidate) & set(reference))
    excluded += len(set(candidate) ^ set(reference))
    d = [float(candidate[s]) - float(reference[s]) for s in common]
    stat = compute_stat(d, alpha=alpha)
    return PairedResult(d=d, n_pairs=len(d), excluded=excluded, gain=stat.bb_per_100, stat=stat, seeds=common)


def paired_gain(candidate_rows: Sequence[Mapping], reference_rows: Sequence[Mapping], *, alpha: float = MDE_ALPHA) -> PairedResult:
    """Gain of the candidate minus the reference (BB/100), paired by seed, from journal lines of the league format."""
    candidate_rows, reference_rows = list(candidate_rows), list(reference_rows)
    both = complete_seeds(candidate_rows) & complete_seeds(reference_rows)
    union = _seen_seeds(candidate_rows) | _seen_seeds(reference_rows)
    result = paired_from_maps(
        pair_map(candidate_rows, both), pair_map(reference_rows, both), alpha=alpha, excluded=len(union - both)
    )
    return result


def primary_family(p_values: Mapping[str, Optional[float]]) -> dict:
    """Holm-2 over exactly the two primary cells: `{cell: {"p", "holm_p", "reject"}}`."""
    if set(p_values) != set(PRIMARY_CELLS):
        raise ValueError(f"the primary family is exactly {list(PRIMARY_CELLS)} (got {sorted(p_values)})")
    adjusted = holm_adjust([p_values[cell] for cell in PRIMARY_CELLS])
    return {
        cell: {"p": p_values[cell], "holm_p": holm, "reject": holm is not None and holm < PRIMARY_ALPHA}
        for cell, holm in zip(PRIMARY_CELLS, adjusted)
    }


def cell_row(cell: str, result: PairedResult) -> dict:
    """One row of a report: only the primary cells carry a p-value."""
    primary = cell in PRIMARY_CELLS
    stat = result.stat
    return {
        "cell": cell, "primary": primary, "gain": result.gain, "ci_low": stat.ci_low, "ci_high": stat.ci_high,
        "n_pairs": result.n_pairs, "se": stat.se, "mde": stat.mde, "p": stat.p if primary else None,
    }


# ── compact pair files (`pairs.tsv`) ─────────────────────────────────────────

def write_pairs_tsv(path, scores: Mapping[int, float]) -> None:
    """`seed<TAB>score`, by increasing seed, `repr` of the float (exact round trip)."""
    lines = ["seed\tpair_bb"] + [f"{seed}\t{float(scores[seed])!r}" for seed in sorted(scores)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_pairs_tsv(path) -> Dict[int, float]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "seed\tpair_bb":
        raise ValueError(f"{path}: not a pairs file")
    out: Dict[int, float] = {}
    for line in lines[1:]:
        seed, score = line.split("\t")
        out[int(seed)] = float(score)
    return out


__all__ = [
    "MDE_ALPHA", "OPPONENT_MODELS", "PRIMARY_ALPHA", "PRIMARY_CELLS", "PairedResult", "candidate_seats", "cell_row",
    "complete_seeds", "pair_map",
    "paired_from_maps", "paired_gain", "primary_family", "read_pairs_tsv", "write_pairs_tsv",
]
