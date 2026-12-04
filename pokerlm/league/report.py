"""`pokerlm.league.report` — the league's ranking
(token-maxing experiment). **PURE** mode: only reads `*.jsonl` /
`*.status.json` files already committed under a directory (typically
`data/token-maxing/league/`) — no network, no `torch`, no model
loaded. This is what makes it replayable to the byte, years after the
run that produced the logs.

# Statistical unit: the duplicate pair, never the isolated hand

This is the whole point of the `pokerlm.league.match` protocol: the SAME deal
played in both orientations (`direct`/`mirror`) cancels the variance of the
cards within the pair. `BB/100` and the confidence interval are therefore
computed on the list of PAIR scores (`duplicate_pair_net_bb`-like,
recomputed here from the log lines), never on isolated hands.

The pair score for a model, from the two log lines
`direct`/`mirror` of the same `seed`: `direct.net_bb_llm_seat0 +
mirror.net_bb_llm_seat1` — these are the model's two positions (seat 0 in
`direct`, seat 1 in `mirror`, see `pokerlm.league.run`/`_run_witnesses`).
An `aborted` orientation (`net_bb_llm_seat*` is `null` in the log)
contributes `0.0`, never a fabricated value.

# Where the cost comes from — never from the JSONL

Every line of the league log carries `cost_usd: 0.0` (the network cost is tracked
outside `pokerlm.league.match`, see the docstring of `pokerlm.league.run`): the
real spend per model is read from `<run_id>.status.json`
(`cost_usd_by_key`), never from the JSONL. The local controls
(`always-fold`, `random-legal`) cost `0.0` by construction.

# Bootstrap — fixed seed, never re-evaluated on every call

The 95% confidence interval is a **non-parametric** bootstrap over
the pair scores (resampling with replacement, `BOOTSTRAP_RESAMPLES`
draws). The seed (`BOOTSTRAP_SEED`) is a CONSTANT of this module —
this is what guarantees that a repeated `--report` call on the same
logs returns a byte-identical output (requirement of the PURE mode).

# Honesty of the ranking — overlapping CIs ⇒ "inconclusive"

`compare_ranked` compares each model with its immediate neighbour in the
ranking (sorted by descending `BB/100`): if the two confidence
intervals overlap, the verdict is **"inconclusive gap"** — the
report never ranks two models on the point estimate alone when their
CIs overlap.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .match import ORIENTATION_DIRECT, ORIENTATION_MIRROR, STATUS_ABORTED

#: Number of bootstrap draws — ">= 10,000" required for a stable CI.
BOOTSTRAP_RESAMPLES = 10_000

#: Fixed bootstrap seed — NEVER derive it from the clock or the OS:
#: it is the only way for `--report` to return a byte-identical output from
#: one call to the next (see the module docstring §).
BOOTSTRAP_SEED = 20261008

#: Bounds of the 95% confidence interval.
_CI_LOW_PCT = 2.5
_CI_HIGH_PCT = 97.5


@dataclass(frozen=True)
class ModelReport:
    """One line of the ranking — all the mandatory fields of the ranking:
    model, N pairs, N hands, BB/100, 95% CI, off-format rate, fallback
    rate, `aborted` deals, real cost, cost per 100 hands."""

    model: str
    n_pairs: int
    n_hands: int
    bb_per_100: Optional[float]
    ci_low: Optional[float]
    ci_high: Optional[float]
    off_format_rate: Optional[float]
    fallback_rate: Optional[float]
    aborted: int
    cost_usd: Optional[float]
    cost_per_100_hands: Optional[float]


# ── Reading the logs (PURE) ──────────────────────────────────────────────────


def _iter_jsonl_records(path: Path):
    """Re-reads `path` line by line. An empty line is ignored; an invalid
    JSON line (cut in the middle of a `write`, see `pokerlm.llm.runlog`) is
    ignored too — the log of an interrupted run remains readable."""
    with open(path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except ValueError:
                continue


def load_records_by_model(directory: Path) -> Dict[str, List[dict]]:
    """All the lines of all the `*.jsonl` files under `directory`, grouped by
    the `model` field of EACH line — never by file name (a model
    like `google/gemini-3-flash-preview` carries a `/` that the file name
    replaces with `_`, see `pokerlm.league.run.run`). A line without a valid
    `model` (e.g. a future aggregated summary) is ignored."""
    by_model: Dict[str, List[dict]] = {}
    for jsonl_path in sorted(directory.glob("*.jsonl")):
        for entry in _iter_jsonl_records(jsonl_path):
            model = entry.get("model")
            if not isinstance(model, str) or not model:
                continue
            by_model.setdefault(model, []).append(entry)
    return by_model


def load_costs_by_model(directory: Path) -> Dict[str, float]:
    """Merges `cost_usd_by_key` of all the `*.status.json` files under
    `directory` — the only source of real cost (module docstring §). A
    malformed status file is ignored rather than fatal (same discipline
    as `pokerlm.llm.runlog.RunLog.already_done`)."""
    costs: Dict[str, float] = {}
    for status_path in sorted(directory.glob("*.status.json")):
        try:
            data = json.loads(status_path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        cost_by_key = data.get("cost_usd_by_key")
        if not isinstance(cost_by_key, dict):
            continue
        for model, cost in cost_by_key.items():
            if isinstance(model, str) and isinstance(cost, (int, float)):
                costs[model] = costs.get(model, 0.0) + float(cost)
    return costs


# ── Aggregation per model ─────────────────────────────────────────────────────


def _net_bb_or_zero(entry: dict, field: str) -> float:
    """`entry[field]` if a number — `0.0` if missing OR `None` (`aborted`,
    see the module docstring §: an aborted orientation contributes `0.0`
    to the pair, never a fabricated value)."""
    value = entry.get(field)
    return float(value) if isinstance(value, (int, float)) else 0.0


def pair_scores_for_model(records: List[dict]) -> Tuple[List[float], int, int, int, int]:
    """Returns `(pair_scores, n_hands, off_format_records, fallback_records,
    aborted_records)` for `records` (already filtered on a single `model`).

    `pair_scores`: one score per SEED whose two orientations
    (`direct`/`mirror`) are both present in `records` — a
    seed with only one orientation logged (run interrupted in the middle
    of a pair) is excluded from the ranking, never counted by half.

    `n_hands`: the total number of log lines (individual hands),
    including those of an incomplete pair (they remain real) —
    denominator of `BB/100` and of the cost per 100 hands.
    """
    by_seed: Dict[int, Dict[str, dict]] = {}
    for entry in records:
        seed = entry.get("seed")
        orientation = entry.get("orientation")
        if not isinstance(seed, int) or orientation not in (ORIENTATION_DIRECT, ORIENTATION_MIRROR):
            continue
        by_seed.setdefault(seed, {})[orientation] = entry

    pair_scores: List[float] = []
    n_hands = 0
    off_format_records = 0
    fallback_records = 0
    aborted_records = 0

    for seed in sorted(by_seed):
        orientations = by_seed[seed]
        for entry in orientations.values():
            n_hands += 1
            if int(entry.get("illegal_response_count") or 0) > 0:
                off_format_records += 1
            if int(entry.get("fallback_count") or 0) > 0:
                fallback_records += 1
            if entry.get("status") == STATUS_ABORTED:
                aborted_records += 1

        if ORIENTATION_DIRECT in orientations and ORIENTATION_MIRROR in orientations:
            direct = orientations[ORIENTATION_DIRECT]
            mirror = orientations[ORIENTATION_MIRROR]
            score = _net_bb_or_zero(direct, "net_bb_llm_seat0") + _net_bb_or_zero(
                mirror, "net_bb_llm_seat1"
            )
            pair_scores.append(score)

    return pair_scores, n_hands, off_format_records, fallback_records, aborted_records


def bb_per_100(pair_scores: List[float], n_hands: int) -> Optional[float]:
    """`100 * sum(net_bb of the pairs) / n_hands` — `None` if `n_hands == 0`
    (never a division by zero)."""
    if n_hands == 0:
        return None
    return 100.0 * sum(pair_scores) / n_hands


def bootstrap_ci_95(
    pair_scores: List[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Tuple[Optional[float], Optional[float]]:
    """95% confidence interval by non-parametric bootstrap over the
    PAIR scores — `(None, None)` if fewer than 2 pairs (a CI on a single
    point makes no sense). Fixed seed (module docstring §): two
    calls on the same list return the SAME interval, byte for byte once
    formatted."""
    n_pairs = len(pair_scores)
    if n_pairs < 2:
        return None, None

    pairs_array = np.asarray(pair_scores, dtype=np.float64)
    n_hands = 2 * n_pairs  # a pair = 2 hands, see the module docstring §
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_pairs, size=(resamples, n_pairs))
    resampled_sums = pairs_array[indices].sum(axis=1)
    bb100_samples = 100.0 * resampled_sums / n_hands
    ci_low = float(np.percentile(bb100_samples, _CI_LOW_PCT))
    ci_high = float(np.percentile(bb100_samples, _CI_HIGH_PCT))
    return ci_low, ci_high


def build_model_report(model: str, records: List[dict], cost_usd: Optional[float]) -> ModelReport:
    pair_scores, n_hands, off_format_records, fallback_records, aborted_records = (
        pair_scores_for_model(records)
    )
    n_pairs = len(pair_scores)
    ci_low, ci_high = bootstrap_ci_95(pair_scores)
    cost_per_100 = 100.0 * cost_usd / n_hands if (cost_usd is not None and n_hands > 0) else None

    return ModelReport(
        model=model,
        n_pairs=n_pairs,
        n_hands=n_hands,
        bb_per_100=bb_per_100(pair_scores, n_hands),
        ci_low=ci_low,
        ci_high=ci_high,
        off_format_rate=(off_format_records / n_hands) if n_hands > 0 else None,
        fallback_rate=(fallback_records / n_hands) if n_hands > 0 else None,
        aborted=aborted_records,
        cost_usd=cost_usd,
        cost_per_100_hands=cost_per_100,
    )


def _sort_key(report: ModelReport):
    """Sorts by descending `BB/100` — a model with no computable `BB/100`
    (`N == 0`) falls last, never first through a sorting artefact."""
    return (report.bb_per_100 is None, -(report.bb_per_100 or 0.0), report.model)


def build_report(directory: Path) -> List[ModelReport]:
    """The complete ranking, sorted by descending `BB/100` — the PURE
    function that `pokerlm.league.run._run_report` calls. `directory` must
    contain the `*.jsonl`/`*.status.json` files already committed (docstring §)."""
    directory = Path(directory)
    records_by_model = load_records_by_model(directory)
    costs_by_model = load_costs_by_model(directory)

    reports = [
        build_model_report(model, records, costs_by_model.get(model))
        for model, records in sorted(records_by_model.items())
    ]
    reports.sort(key=_sort_key)
    return reports


# ── Neighbour comparisons — honesty of the ranking ──────────────────────────


def _ci_overlaps(a: ModelReport, b: ModelReport) -> Optional[bool]:
    """`None` if either CI is unavailable (not enough pairs) —
    in that case the report cannot assert anything anyway."""
    if None in (a.ci_low, a.ci_high, b.ci_low, b.ci_high):
        return None
    return not (a.ci_high < b.ci_low or b.ci_high < a.ci_low)


def compare_ranked(reports: List[ModelReport]) -> List[str]:
    """One verdict line per pair of CONSECUTIVE neighbours in
    `reports` (already sorted by descending `BB/100`, see `build_report`):
    "inconclusive gap" if the CIs overlap, otherwise the sentence that
    names the leading model. Never a ranking on the point estimate alone
    when the CIs overlap (module docstring §)."""
    lines: List[str] = []
    for higher, lower in zip(reports, reports[1:]):
        overlap = _ci_overlaps(higher, lower)
        if overlap is None:
            lines.append(
                f"{higher.model} vs {lower.model}: CI not computable (fewer than 2 pairs "
                "on one side) — comparison not attempted."
            )
        elif overlap:
            lines.append(f"{higher.model} vs {lower.model}: inconclusive gap (overlapping 95% CIs).")
        else:
            lines.append(
                f"{higher.model} beats {lower.model} conclusively "
                "(disjoint 95% CIs)."
            )
    return lines


# ── Formatting (the text printed by `--report`) ─────────────────────────────


def _fmt_float(value: Optional[float], *, digits: int = 2, suffix: str = "") -> str:
    return f"{value:.{digits}f}{suffix}" if value is not None else "n/a"


def _fmt_pct(value: Optional[float]) -> str:
    return f"{100.0 * value:.1f}%" if value is not None else "n/a"


def _fmt_ci(report: ModelReport) -> str:
    if report.ci_low is None or report.ci_high is None:
        return "n/a"
    return f"[{report.ci_low:+.2f}, {report.ci_high:+.2f}]"


def format_report_table(reports: List[ModelReport]) -> str:
    """The text printed by `python -m pokerlm league --report <dir>`:
    a Markdown table (mandatory columns of the ranking) followed by the
    honest neighbour comparisons (§ `compare_ranked`). Byte-for-byte
    deterministic for a given `reports` (no clock, no unsorted dict
    order) — it is `build_report` that guarantees the stable order."""
    header = (
        "| Model | N pairs | N hands | BB/100 | 95% CI | Off-format | Fallback | Aborted "
        "| Actual cost | Cost/100 hands |"
    )
    separator = "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"
    rows = [header, separator]
    for report in reports:
        rows.append(
            "| {model} | {n_pairs} | {n_hands} | {bb100} | {ci} | {off_fmt} | {fallback} "
            "| {aborted} | {cost} | {cost100} |".format(
                model=report.model,
                n_pairs=report.n_pairs,
                n_hands=report.n_hands,
                bb100=_fmt_float(report.bb_per_100, suffix=""),
                ci=_fmt_ci(report),
                off_fmt=_fmt_pct(report.off_format_rate),
                fallback=_fmt_pct(report.fallback_rate),
                aborted=report.aborted,
                cost=_fmt_float(report.cost_usd, digits=4, suffix=" $"),
                cost100=_fmt_float(report.cost_per_100_hands, digits=4, suffix=" $"),
            )
        )

    lines = ["\n".join(rows), "", "Neighbour comparisons (ranking by descending BB/100):"]
    lines.extend(f"- {line}" for line in compare_ranked(reports))
    return "\n".join(lines)


__all__ = [
    "BOOTSTRAP_RESAMPLES",
    "BOOTSTRAP_SEED",
    "ModelReport",
    "load_records_by_model",
    "load_costs_by_model",
    "pair_scores_for_model",
    "bb_per_100",
    "bootstrap_ci_95",
    "build_model_report",
    "build_report",
    "compare_ranked",
    "format_report_table",
]
