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

# The Claude bench matrix (`--report <dir> --matrix`)

The second half of this module (from "Claude bench: matrix report") reads the
journals of the Claude bench campaign and prints the player x opponent matrix
with the pre-registered paired comparisons; its conventions are written there.
The whole module — and the `pokerlm.league.run` import chain behind `--report` —
stays free of `torch` and of any network client.

# The rule-based opponents (`--report <dir> --vs-pokerlm`)

The last section of this module reads the journals written by `--play-witnesses --witnesses <list>`
and prints one line per adversary (the three rule-based profiles, then the two free controls),
from PokerLM's side: the adversary is `agent_a` of every pair, so PokerLM's pair score is the
opposite of the journal's. Same PURE contract as `--report`: byte-identical from one call to the
next, no `torch`, no network.

# Honesty of the ranking — overlapping CIs ⇒ "inconclusive"

`compare_ranked` compares each model with its immediate neighbour in the
ranking (sorted by descending `BB/100`): if the two confidence
intervals overlap, the verdict is **"inconclusive gap"** — the
report never ranks two models on the point estimate alone when their
CIs overlap.
"""

from __future__ import annotations

import json
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .bench import journal_files, read_journal
from .campaign import OPPONENTS, PRIMARY_COMPARISONS, SIZES, ConfigError
from .match import ORIENTATION_DIRECT, ORIENTATION_MIRROR, STATUS_ABORTED
from .rulebots import PROFILES

#: Number of bootstrap draws — ">= 10,000" required for a stable CI.
BOOTSTRAP_RESAMPLES = 10_000

#: Fixed bootstrap seed — NEVER derive it from the clock or the OS:
#: it is the only way for `--report` to return a byte-identical output from
#: one call to the next (see the module docstring §).
BOOTSTRAP_SEED = 20261008

#: Number of drawn indices held at once by `bootstrap_bb100_samples` (2**22: about 32 MiB of indices plus 32 MiB of
#: gathered scores); a batch is never less than one whole resample, i.e. `n_pairs` indices.
BOOTSTRAP_BATCH_ELEMENTS = 1 << 22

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


def bootstrap_bb100_samples(
    pair_scores: List[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> Optional[np.ndarray]:
    """The `resamples` bootstrap draws of the BB/100 of `pair_scores` (resampling
    PAIRS with replacement, fixed seed) — `None` if fewer than 2 pairs.

    The draws are made by batches of whole resamples (rows), at most
    `max(BOOTSTRAP_BATCH_ELEMENTS, n_pairs)` indices at a time (one row when a
    row alone is larger than the bound), from ONE generator: the
    generator's stream does not depend on how the `(resamples, n_pairs)` draw is
    cut into rows, and every row is summed on its own, so the samples are the
    ones of a single `(resamples, n_pairs)` draw, to the bit, in bounded memory."""
    n_pairs = len(pair_scores)
    if n_pairs < 2:
        return None
    pairs_array = np.asarray(pair_scores, dtype=np.float64)
    n_hands = 2 * n_pairs  # a pair = 2 hands, see the module docstring §
    rng = np.random.default_rng(seed)
    rows = max(1, BOOTSTRAP_BATCH_ELEMENTS // n_pairs)
    resampled_sums = np.empty(resamples, dtype=np.float64)
    for start in range(0, resamples, rows):
        stop = min(start + rows, resamples)
        indices = rng.integers(0, n_pairs, size=(stop - start, n_pairs))
        resampled_sums[start:stop] = pairs_array[indices].sum(axis=1)
    return 100.0 * resampled_sums / n_hands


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
    bb100_samples = bootstrap_bb100_samples(pair_scores, resamples=resamples, seed=seed)
    if bb100_samples is None:
        return None, None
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


# ── Claude bench: matrix report and pre-registered statistics (`--report --matrix`) ──
#
# PURE like the rest of this module: only reads the journals, imports neither
# `torch` nor a network client. The conventions, all of them deterministic:
#
# - Layout: the journals of `bench.journal_files` (directly under the directory
#   and under its `vs-<opponent>/` sub-directories), every fragment of a cell
#   read. A row's opponent is its `opponent` field, else the `vs-<opponent>`
#   directory, else `pokerlm` (the free controls played by `--play-witnesses`
#   log neither). A row's player is its `model`.
# - The LAST line of an idempotency key is its state (a resumed `aborted` key is
#   superseded by its replay), except that an `ok` line is never replaced by an
#   `aborted` one — two fragments of a cell need no particular file order.
# - A seed is SCORED for a player when both orientations are `ok`; the pair score
#   is `direct.net_bb_llm_seat0 + mirror.net_bb_llm_seat1`. A seed with an
#   `aborted` last line is EXCLUDED (never kept as a fabricated zero, unlike the
#   legacy ranking above) and counted; so is a seed with a missing orientation.
# - The pokerlm row is the exact opposite of the free-control rows: the game is
#   zero-sum, so its pair scores are those of `always-fold` / `random-legal`
#   against pokerlm, negated.
# - Paired comparisons use the seeds scored in BOTH cells, i.e. exclude every seed
#   that has an `aborted` line in either; the exclusion count is published.
# - Two-sided bootstrap p: `2 * (min(draws <= 0, draws >= 0) + 1) / (B + 1)`,
#   capped at 1, over the same fixed-seed bootstrap draws as the CI.
# - Holm over the primary comparisons of `[analysis]`; one that cannot be
#   computed counts as p = 1 (the family size stays the number registered).
# - Minimum detectable difference = (z(1 - alpha / 2) + z(power)) * SE of the
#   comparison's BB/100, with the SE observed on its pair differences.

#: Players that are not Claude models: the free controls, and pokerlm.
POKERLM = "pokerlm"
WITNESSES: Tuple[str, ...] = ("always-fold", "random-legal")

#: Power assumed by the minimum detectable difference.
MDE_POWER = 0.80

VERDICT_CONCLUSIVE = "conclusive"
VERDICT_INCONCLUSIVE = "inconclusive gap"
VERDICT_NA = "n/a"

_SIZE_RANK = {size: rank for rank, size in enumerate(SIZES)}


@dataclass(frozen=True)
class AnalysisConfig:
    """The part of the campaign configuration the report needs: `models` as
    `(id, size)` in configuration order, the registered primary comparisons and
    alpha. Validated against the closed vocabularies; anything else in the file
    is not this module's business."""

    models: Tuple[Tuple[str, str], ...]
    primary: Tuple[str, ...]
    alpha: float

    def model_of_size(self, size: str) -> Optional[str]:
        for model_id, model_size in self.models:
            if model_size == size:
                return model_id
        return None


def load_analysis_config(text: str) -> AnalysisConfig:
    """Parses the campaign TOML leniently (only `[[models]]` id/size and
    `[analysis]`); a value outside its closed vocabulary raises `ConfigError`."""
    try:
        cfg = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"config: not valid TOML: {exc}") from exc
    models = cfg.get("models")
    if not isinstance(models, list) or not models:
        raise ConfigError("config: at least one [[models]] table is required")
    parsed: List[Tuple[str, str]] = []
    for index, model in enumerate(models):
        model_id = model.get("id") if isinstance(model, dict) else None
        size = model.get("size") if isinstance(model, dict) else None
        if not isinstance(model_id, str) or not model_id:
            raise ConfigError(f"config: [[models]] #{index}: `id` must be a non-empty string (got {model_id!r})")
        if size not in SIZES:
            raise ConfigError(f"config: model {model_id!r}: unknown size {size!r} (expected among {list(SIZES)})")
        parsed.append((model_id, size))
    analysis = cfg.get("analysis")
    if not isinstance(analysis, dict):
        raise ConfigError("config: missing [analysis] table")
    primary = analysis.get("primary")
    if not isinstance(primary, list) or not primary:
        raise ConfigError("config: [analysis].primary must be a non-empty list")
    for item in primary:
        if item not in PRIMARY_COMPARISONS:
            raise ConfigError(
                f"config: [analysis].primary: unknown comparison {item!r} (expected among {list(PRIMARY_COMPARISONS)})"
            )
    alpha = analysis.get("alpha")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise ConfigError(f"config: [analysis].alpha must be in (0, 1) (got {alpha!r})")
    return AnalysisConfig(models=tuple(parsed), primary=tuple(primary), alpha=float(alpha))


@dataclass
class Cell:
    """One (player, opponent) cell of the matrix."""

    player: str
    opponent: str
    scores: Dict[int, float] = field(default_factory=dict)  # seed -> pair score of the player (SCORED seeds)
    aborted_seeds: Set[int] = field(default_factory=set)
    seen_seeds: Set[int] = field(default_factory=set)
    aborted_lines: int = 0  # last-state lines with status `aborted`
    answered_calls: int = 0
    off_format_calls: int = 0  # answers that were not a legal token (`off_format` or `fallback`)
    fallback_calls: int = 0
    n_calls: int = 0
    cost_usd: float = 0.0  # every line, superseded `aborted` ones included: it was really spent
    latency_total_s: float = 0.0

    def pair_scores(self) -> List[float]:
        return [self.scores[seed] for seed in sorted(self.scores)]

    @property
    def unscored(self) -> int:
        """Seeds seen but neither scored nor `aborted` (a missing orientation)."""
        return len(self.seen_seeds - set(self.scores) - self.aborted_seeds)


def _num(value: object) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def load_cells(directory: Path) -> Tuple[Dict[Tuple[str, str], Cell], Dict[str, int]]:
    """Reads every journal of a campaign directory into cells keyed by
    `(player, opponent)`. Returns the cells and the counts of lines set aside
    (`{reason: count}`): an unknown `opponent` is set aside, never cast."""
    rows_by_cell: Dict[Tuple[str, str], List[dict]] = {}
    skipped: Dict[str, int] = {}
    for path in journal_files(directory):
        hint = path.parent.name[len("vs-"):] if path.parent.name.startswith("vs-") else None
        for _number, row in read_journal(path):
            if row is None:
                continue
            key, model, seed, orientation = (
                row.get("idempotency_key"), row.get("model"), row.get("seed"), row.get("orientation"),
            )
            if not (isinstance(key, str) and isinstance(model, str) and model
                    and isinstance(seed, int) and not isinstance(seed, bool)
                    and orientation in (ORIENTATION_DIRECT, ORIENTATION_MIRROR)):
                continue  # not a deal line (ledger, summary, ...)
            opponent = row.get("opponent", hint if hint is not None else POKERLM)
            if opponent not in OPPONENTS:
                reason = f"unknown opponent {opponent!r}"
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            rows_by_cell.setdefault((model, opponent), []).append(row)

    cells: Dict[Tuple[str, str], Cell] = {}
    for (model, opponent), rows in sorted(rows_by_cell.items()):
        cell = Cell(player=model, opponent=opponent)
        last: Dict[str, dict] = {}
        for row in rows:
            cell.cost_usd += _num(row.get("cost_usd")) or 0.0
            for call in row.get("calls") or []:
                if not isinstance(call, dict):
                    continue
                cell.n_calls += 1
                cell.latency_total_s += _num(call.get("latency_s")) or 0.0
                outcome = call.get("outcome")
                if outcome != "error":
                    cell.answered_calls += 1
                if outcome in ("off_format", "fallback"):
                    cell.off_format_calls += 1
                if outcome == "fallback":
                    cell.fallback_calls += 1
            previous = last.get(row["idempotency_key"])
            if previous is not None and previous.get("status") == "ok" and row.get("status") == STATUS_ABORTED:
                continue  # an `ok` line is never replaced by an `aborted` one
            last[row["idempotency_key"]] = row
        by_seed: Dict[int, Dict[str, dict]] = {}
        for row in last.values():
            by_seed.setdefault(row["seed"], {})[row["orientation"]] = row
            if row.get("status") == STATUS_ABORTED:
                cell.aborted_lines += 1
        for seed in sorted(by_seed):
            orientations = by_seed[seed]
            cell.seen_seeds.add(seed)
            if any(r.get("status") == STATUS_ABORTED for r in orientations.values()):
                cell.aborted_seeds.add(seed)
                continue
            direct, mirror = orientations.get(ORIENTATION_DIRECT), orientations.get(ORIENTATION_MIRROR)
            if direct is None or mirror is None or direct.get("status") != "ok" or mirror.get("status") != "ok":
                continue
            first, second = _num(direct.get("net_bb_llm_seat0")), _num(mirror.get("net_bb_llm_seat1"))
            if first is None or second is None:
                continue
            cell.scores[seed] = first + second
        cells[(model, opponent)] = cell
    return cells, skipped


def derive_pokerlm_cells(cells: Dict[Tuple[str, str], Cell]) -> Dict[Tuple[str, str], Cell]:
    """The pokerlm row: `(pokerlm, witness)` is the exact opposite of
    `(witness, pokerlm)` (zero-sum game), same seeds, same aborted seeds."""
    derived: Dict[Tuple[str, str], Cell] = {}
    for witness in WITNESSES:
        source = cells.get((witness, POKERLM))
        if source is None:
            continue
        derived[(POKERLM, witness)] = Cell(
            player=POKERLM,
            opponent=witness,
            scores={seed: -score for seed, score in source.scores.items()},
            aborted_seeds=set(source.aborted_seeds),
            seen_seeds=set(source.seen_seeds),
            aborted_lines=source.aborted_lines,
        )
    return derived


# ── Statistics ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Stat:
    """BB/100 of a list of pair scores (or of pair differences) with its
    bootstrap CI, two-sided p, observed standard error and minimum detectable
    difference. Everything past `bb_per_100` is `None` below 2 pairs."""

    n_pairs: int
    bb_per_100: Optional[float]
    ci_low: Optional[float]
    ci_high: Optional[float]
    p: Optional[float]
    se: Optional[float]
    mde: Optional[float]

    @property
    def verdict(self) -> str:
        if self.ci_low is None or self.ci_high is None:
            return VERDICT_NA
        return VERDICT_CONCLUSIVE if (self.ci_low > 0 or self.ci_high < 0) else VERDICT_INCONCLUSIVE


_EMPTY_STAT = Stat(0, None, None, None, None, None, None)


def _sample_sd(values: Sequence[float]) -> float:
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def compute_stat(scores: List[float], *, alpha: float) -> Stat:
    n = len(scores)
    if n == 0:
        return _EMPTY_STAT
    value = bb_per_100(scores, 2 * n)
    samples = bootstrap_bb100_samples(scores)
    if samples is None:
        return Stat(n, value, None, None, None, None, None)
    ci_low = float(np.percentile(samples, _CI_LOW_PCT))
    ci_high = float(np.percentile(samples, _CI_HIGH_PCT))
    below = int((samples <= 0.0).sum())
    above = int((samples >= 0.0).sum())
    p = min(1.0, 2.0 * (min(below, above) + 1) / (len(samples) + 1))
    # BB/100 = 50 * mean pair score (a pair is 2 hands).
    se = 50.0 * _sample_sd(scores) / math.sqrt(n)
    normal = NormalDist()
    mde = (normal.inv_cdf(1.0 - alpha / 2.0) + normal.inv_cdf(MDE_POWER)) * se
    return Stat(n, value, ci_low, ci_high, p, se, mde)


def holm_adjust(p_values: Sequence[Optional[float]]) -> List[Optional[float]]:
    """Holm step-down adjusted p-values. A `None` (comparison that could not be
    computed) ranks as p = 1 and stays `None`; the family size stays `len(p_values)`."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: (p_values[i] is None, p_values[i] if p_values[i] is not None else 0.0, i))
    adjusted: List[Optional[float]] = [None] * m
    running = 0.0
    for rank, index in enumerate(order):
        p = p_values[index]
        if p is None:
            break
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[index] = running
    return adjusted


@dataclass(frozen=True)
class Comparison:
    id: str
    description: str
    primary: bool
    stat: Stat
    excluded_aborted: int
    not_common: int
    holm_p: Optional[float] = None
    holm_reject: Optional[bool] = None


def _single(description: str, cell: Optional[Cell], alpha: float) -> Comparison:
    """One cell against 0."""
    if cell is None:
        return Comparison("", description, False, _EMPTY_STAT, 0, 0)
    return Comparison("", description, False, compute_stat(cell.pair_scores(), alpha=alpha),
                      len(cell.aborted_seeds), cell.unscored)


def _paired(description: str, a: Optional[Cell], b: Optional[Cell], alpha: float) -> Comparison:
    """`a - b` per pair on the seeds scored in both cells (so never a seed that
    has an `aborted` line in either)."""
    if a is None or b is None:
        return Comparison("", description, False, _EMPTY_STAT, 0, 0)
    common = sorted(set(a.scores) & set(b.scores))
    excluded = a.aborted_seeds | b.aborted_seeds
    not_common = (a.seen_seeds | b.seen_seeds) - excluded - set(common)
    diffs = [a.scores[seed] - b.scores[seed] for seed in common]
    return Comparison("", description, False, compute_stat(diffs, alpha=alpha), len(excluded), len(not_common))


def _labelled(comparison: Comparison, comp_id: str, primary: bool, holm_p: Optional[float] = None,
              alpha: float = 0.0) -> Comparison:
    return Comparison(comp_id, comparison.description, primary, comparison.stat, comparison.excluded_aborted,
                      comparison.not_common, holm_p=holm_p,
                      holm_reject=None if (holm_p is None or not primary) else holm_p < alpha)


def build_comparisons(cells: Dict[Tuple[str, str], Cell], config: AnalysisConfig) -> List[Comparison]:
    """The registered primary comparisons (Holm-adjusted together) then the
    exploratory ones (no correction)."""
    alpha = config.alpha
    small, medium, large = (config.model_of_size(s) for s in ("small", "medium", "large"))

    def cell(player: Optional[str], opponent: str) -> Optional[Cell]:
        return None if player is None else cells.get((player, opponent))

    primary_defs = {
        "C1": lambda: _single(f"{large} vs pokerlm, net BB/100 different from 0", cell(large, POKERLM), alpha),
        "C2": lambda: _paired(f"{large} minus {small}, each vs pokerlm", cell(large, POKERLM), cell(small, POKERLM), alpha),
        "C3": lambda: _paired(f"{large} vs pokerlm minus {large} vs always-fold",
                              cell(large, POKERLM), cell(large, "always-fold"), alpha),
        "C4": lambda: _single("pokerlm minus always-fold, head to head (read on the free control)",
                              cells.get((POKERLM, "always-fold")), alpha),
    }
    primary = [(comp_id, primary_defs[comp_id]()) for comp_id in config.primary]
    adjusted = holm_adjust([c.stat.p for _id, c in primary])
    results = [_labelled(c, comp_id, True, holm_p, alpha) for (comp_id, c), holm_p in zip(primary, adjusted)]

    # Exploratory: every size gap against each opponent (the C2 gap excepted),
    # the "vs pokerlm minus vs always-fold" gap of the sizes C3 does not cover,
    # and pokerlm against random-legal.
    sized = sorted((m for m in config.models if m[1] in ("small", "medium", "large")),
                   key=lambda m: (_SIZE_RANK[m[1]], m[0]))
    exploratory: List[Comparison] = []
    for opponent in OPPONENTS:
        for i, (low_id, _low_size) in enumerate(sized):
            for high_id, _high_size in sized[i + 1:]:
                if opponent == POKERLM and high_id == large and low_id == small:
                    continue  # that one is C2
                exploratory.append(_paired(f"{high_id} minus {low_id}, each vs {opponent}",
                                           cells.get((high_id, opponent)), cells.get((low_id, opponent)), alpha))
    for model_id, _size in sized:
        if model_id == large:
            continue  # that one is C3
        exploratory.append(_paired(f"{model_id} vs pokerlm minus {model_id} vs always-fold",
                                   cells.get((model_id, POKERLM)), cells.get((model_id, "always-fold")), alpha))
    exploratory.append(_single("pokerlm vs random-legal, net BB/100 different from 0",
                               cells.get((POKERLM, "random-legal")), alpha))
    shown = [c for c in exploratory if c.stat.n_pairs > 0]  # silent when there is no data at all
    results.extend(_labelled(c, f"E{i}", False) for i, c in enumerate(shown, start=1))
    return results


# ── Formatting ────────────────────────────────────────────────────────────────


def _num_text(value: Optional[float], digits: int = 2, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    if float(text) == 0.0:  # never a negative zero
        text = f"{0.0:+.{digits}f}" if signed else f"{0.0:.{digits}f}"
    return text


def _ci_text(stat: Stat) -> str:
    if stat.ci_low is None or stat.ci_high is None:
        return "n/a"
    return f"[{_num_text(stat.ci_low, signed=True)}, {_num_text(stat.ci_high, signed=True)}]"


def _rate(numerator: int, denominator: int) -> str:
    return f"{100.0 * numerator / denominator:.1f}%" if denominator else "n/a"


def _row(cells_text: Sequence[str]) -> str:
    return "| " + " | ".join(cells_text) + " |"


def _players(cells: Dict[Tuple[str, str], Cell], config: AnalysisConfig) -> List[Tuple[str, str]]:
    """Row order, as `(label, player)`: the configured models, the other models
    of the journals, the free controls, pokerlm."""
    configured = [model_id for model_id, _size in config.models]
    sizes = dict(config.models)
    extra = sorted({player for (player, _o) in cells} - set(configured) - set(WITNESSES) - {POKERLM})
    players = [(f"{m} ({sizes[m]})" if m in sizes else m, m) for m in configured + extra]
    players += [(w, w) for w in WITNESSES] + [(POKERLM, POKERLM)]
    return players


def format_matrix_report(directory: Path, config: AnalysisConfig) -> str:
    """The text printed by `--report <dir> --matrix` (module section above).
    Byte-for-byte deterministic: no clock, no unsorted dict order, fixed bootstrap seed."""
    cells, skipped = load_cells(Path(directory))
    cells.update(derive_pokerlm_cells(cells))
    alpha = config.alpha
    stats = {key: compute_stat(cell.pair_scores(), alpha=alpha) for key, cell in sorted(cells.items())}
    players = _players(cells, config)

    out: List[str] = [
        "Claude bench report - matrix",
        "",
        "Unit: the duplicate pair (2 hands). BB/100 = 100 * sum of pair scores / (2 * pairs). 95% CI: bootstrap "
        f"over pairs ({BOOTSTRAP_RESAMPLES} resamples, fixed seed {BOOTSTRAP_SEED}).",
        "The pokerlm row is the opposite of the free-control rows (zero-sum game).",
        "",
        "## Net BB/100 of the row player against the column opponent",
        "",
        _row(["Player"] + [f"vs {o}" for o in OPPONENTS]),
        "|---|" + "---|" * len(OPPONENTS),
    ]
    for label, player in players:
        texts = []
        for opponent in OPPONENTS:
            stat = stats.get((player, opponent))
            texts.append("n/a" if stat is None else f"{_num_text(stat.bb_per_100)} {_ci_text(stat)}")
        out.append(_row([label] + texts))

    out += [
        "",
        "## Cells",
        "",
        _row(["Player", "Opponent", "Pairs", "Hands", "BB/100", "95% CI", "Verdict vs 0", "Off-format", "Fallback",
              "Aborted lines", "Aborted seeds", "Unscored seeds", "Cost USD", "Duration min"]),
        "|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _label, player in players:
        for opponent in OPPONENTS:
            cell, stat = cells.get((player, opponent)), stats.get((player, opponent))
            if cell is None or stat is None:
                continue
            out.append(_row([
                player, opponent, str(stat.n_pairs), str(2 * stat.n_pairs), _num_text(stat.bb_per_100), _ci_text(stat),
                stat.verdict, _rate(cell.off_format_calls, cell.answered_calls),
                _rate(cell.fallback_calls, cell.answered_calls), str(cell.aborted_lines), str(len(cell.aborted_seeds)),
                str(cell.unscored), f"{cell.cost_usd:.4f}",
                f"{cell.latency_total_s / 60.0:.1f}" if cell.n_calls else "n/a",
            ]))

    comparisons = build_comparisons(cells, config)

    def comparison_row(c: Comparison) -> str:
        cols = [c.id, c.description, str(c.stat.n_pairs), str(c.excluded_aborted), str(c.not_common),
                _num_text(c.stat.bb_per_100, signed=True), _ci_text(c.stat), _num_text(c.stat.p, 4)]
        if c.primary:
            cols += [_num_text(c.holm_p, 4), "n/a" if c.holm_reject is None else ("yes" if c.holm_reject else "no")]
        cols += [_num_text(c.stat.se), _num_text(c.stat.mde), c.stat.verdict]
        return _row(cols)

    out += [
        "",
        "## Primary comparisons (pre-registered, Holm-corrected together)",
        "",
        "Paired differences on the seeds scored in both cells; every seed with an aborted line in a compared cell is "
        "excluded and counted. MDE: minimum detectable difference at the registered alpha with "
        f"{MDE_POWER:.0%} power, from the observed standard error. A gap is conclusive only if its 95% CI excludes 0.",
        "",
        _row(["Id", "Comparison", "Pairs", "Excluded (aborted)", "Not common", "Diff BB/100", "95% CI", "p", "Holm p",
              f"Holm at alpha {config.alpha:g}", "SE", "MDE", "Verdict"]),
        "|---|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---|",
    ]
    out += [comparison_row(c) for c in comparisons if c.primary]
    exploratory_rows = [c for c in comparisons if not c.primary]
    out += ["", "## Exploratory comparisons (no multiplicity correction)", ""]
    if exploratory_rows:
        out += [
            _row(["Id", "Comparison", "Pairs", "Excluded (aborted)", "Not common", "Diff BB/100", "95% CI", "p", "SE",
                  "MDE", "Verdict"]),
            "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|",
        ]
        out += [comparison_row(c) for c in exploratory_rows]
    else:
        out.append("(none: no cell to compare)")
    if skipped:
        out += ["", "## Lines set aside", ""]
        out += [f"- {reason}: {count}" for reason, count in sorted(skipped.items())]
    return "\n".join(out)


# ── The rule-based opponents against PokerLM ──────────────────────────────────

#: Alpha of the Holm family of the three profiles (and, divided by 3, of the MDE that sizes it).
VS_ALPHA = 0.05
#: A control whose PokerLM BB/100 against `always-fold` lies in this range is a working chain.
CHAIN_RANGE = (65.6, 75.6)
#: Share of excluded seeds above which a sensitivity line is printed.
SENSITIVITY_THRESHOLD = 0.005


class VsPokerLMError(ValueError):
    """A journal directory that `--report --vs-pokerlm` refuses to read (usage error, exit 2)."""


def _read_adversary_journals(directory: Path) -> None:
    """Checks the vocabulary and the uniqueness of the deal lines of a directory: a `model` outside the
    adversaries, an `opponent` other than pokerlm, or two lines of the same (model, seed, orientation)
    (two run ids in one report) is an error, never silently merged."""
    seen: Set[Tuple[str, int, str]] = set()
    for path in journal_files(directory):
        for _number, row in read_journal(path):
            if row is None:
                continue
            model, seed, orientation = row.get("model"), row.get("seed"), row.get("orientation")
            if not (isinstance(model, str) and model and isinstance(seed, int) and not isinstance(seed, bool)
                    and orientation in (ORIENTATION_DIRECT, ORIENTATION_MIRROR)):
                continue  # not a deal line
            if model not in PROFILES + WITNESSES:
                raise VsPokerLMError(
                    f"{path.name}: model {model!r} is not an adversary (expected among {list(PROFILES + WITNESSES)})"
                )
            if row.get("opponent", POKERLM) != POKERLM:
                raise VsPokerLMError(f"{path.name}: line of {model!r} played against {row.get('opponent')!r}, not {POKERLM}")
            key = (model, seed, orientation)
            if key in seen:
                raise VsPokerLMError(
                    f"duplicate line for {model} seed {seed} {orientation} ({path.name}): "
                    "a report reads one run id only"
                )
            seen.add(key)


def format_vs_pokerlm_report(directory: Path) -> str:
    """The text printed by `--report <dir> --vs-pokerlm`: per adversary, the statistics of PokerLM against it.
    Raises `VsPokerLMError` for a directory it refuses. Byte-for-byte deterministic."""
    directory = Path(directory)
    _read_adversary_journals(directory)
    cells, _skipped = load_cells(directory)
    present = [name for name in PROFILES + WITNESSES if (name, POKERLM) in cells]
    if not present:
        raise VsPokerLMError(f"no adversary journal found under {directory}")
    # PokerLM's pair score against an adversary is the opposite of the adversary's.
    scores = {name: [-score for score in cells[(name, POKERLM)].pair_scores()] for name in present}
    stats = {name: compute_stat(scores[name], alpha=VS_ALPHA) for name in present}
    profiles = [name for name in present if name in PROFILES]
    holm = dict(zip(profiles, holm_adjust([stats[name].p for name in profiles])))

    def label(name: str) -> str:
        if name not in holm:
            return "descriptive"
        p = holm[name]
        if p is None or p >= VS_ALPHA:
            return VERDICT_INCONCLUSIVE
        return "PokerLM wins" if stats[name].bb_per_100 > 0 else "PokerLM loses"

    out: List[str] = [
        "Rule-based opponents against PokerLM",
        "",
        "Unit: the duplicate pair (2 hands). Figures are PokerLM's: positive BB/100 means PokerLM is ahead. "
        f"95% CI: bootstrap over pairs ({BOOTSTRAP_RESAMPLES} resamples, fixed seed {BOOTSTRAP_SEED}); p two-sided.",
        f"The three profiles share one Holm family (alpha {VS_ALPHA:g}); the free controls are descriptive. "
        "An excluded seed has an aborted orientation: it is dropped and counted, never scored as 0.",
        "A gap is called only when its Holm p is below alpha; otherwise it is an inconclusive gap, never an equality.",
        "",
        _row(["Adversary", "Pairs", "Excluded seeds", "BB/100", "95% CI", "p", "SE", "MDE", "MDE at alpha/3", "Holm p",
              "Reading"]),
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for name in present:
        stat, cell = stats[name], cells[(name, POKERLM)]
        third = compute_stat(scores[name], alpha=VS_ALPHA / 3.0).mde if name in PROFILES else None
        out.append(_row([
            name, str(stat.n_pairs), str(len(cell.aborted_seeds)), _num_text(stat.bb_per_100, signed=True),
            _ci_text(stat), _num_text(stat.p, 3), _num_text(stat.se), _num_text(stat.mde),
            "n/a" if third is None else _num_text(third), _num_text(holm.get(name), 3), label(name),
        ]))

    incomplete = [(name, cells[(name, POKERLM)].unscored) for name in present if cells[(name, POKERLM)].unscored]
    out += ["", *(f"Incomplete pairs, {name}: {count} seed(s) without both orientations, not scored." for name, count in incomplete)]

    if "always-fold" in stats and stats["always-fold"].bb_per_100 is not None:
        value = stats["always-fold"].bb_per_100
        inside = CHAIN_RANGE[0] <= value <= CHAIN_RANGE[1]
        out += [
            f"Chain control: PokerLM against always-fold {_num_text(value, signed=True)} BB/100, "
            f"expected between {CHAIN_RANGE[0]} and {CHAIN_RANGE[1]}: {'inside' if inside else 'outside'}",
        ]
        if not inside:
            out.append("No verdict is read before this gap is diagnosed.")
    else:
        out.append("Chain control: no always-fold journal to check the measurement chain.")

    for name in present:
        cell = cells[(name, POKERLM)]
        excluded, seen = len(cell.aborted_seeds), len(cell.seen_seeds)
        if not scores[name] or seen == 0 or excluded / seen <= SENSITIVITY_THRESHOLD:
            continue
        worst = min(scores[name])
        stressed_scores = scores[name] + [worst] * excluded
        stressed = compute_stat(stressed_scores, alpha=VS_ALPHA)
        stressed_holm = None
        if name in holm:
            family = [stressed.p if other == name else stats[other].p for other in profiles]
            stressed_holm = dict(zip(profiles, holm_adjust(family)))[name]
        out.append(
            f"Sensitivity, {name}: {excluded} of {seen} seeds excluded ({100.0 * excluded / seen:.1f}%); "
            f"counted at PokerLM's worst pair score {_num_text(worst, signed=True)}: "
            f"BB/100 {_num_text(stressed.bb_per_100, signed=True)} {_ci_text(stressed)}, "
            f"Holm p {_num_text(stressed_holm, 3)}"
        )
    return "\n".join(out)


__all__ = [
    "BOOTSTRAP_BATCH_ELEMENTS",
    "BOOTSTRAP_RESAMPLES",
    "BOOTSTRAP_SEED",
    "ModelReport",
    "load_records_by_model",
    "load_costs_by_model",
    "pair_scores_for_model",
    "bb_per_100",
    "bootstrap_bb100_samples",
    "bootstrap_ci_95",
    "build_model_report",
    "build_report",
    "compare_ranked",
    "format_report_table",
    "AnalysisConfig",
    "Cell",
    "Comparison",
    "Stat",
    "build_comparisons",
    "compute_stat",
    "derive_pokerlm_cells",
    "format_matrix_report",
    "format_vs_pokerlm_report",
    "VsPokerLMError",
    "holm_adjust",
    "load_analysis_config",
    "load_cells",
]
