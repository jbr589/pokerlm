"""`python -m pokerlm paired-report <dir> --reference <dir_ref>`: the paired difference between two runs.

The league report (`league --report <dir> --vs-pokerlm`) gives, per adversary, the statistics of ONE run of
PokerLM. When two runs face the same adversaries on the same seeds (a new checkpoint against a reference one),
the question is the difference, and the right unit is still the duplicate pair: the same seed, the same deal,
two PokerLM versions. This subcommand prints, per adversary, `score(new) - score(reference)` paired on the
seeds both runs scored, with the bootstrap CI of that difference, its two-sided p, its Holm p over the three
profiles and its MDE (nominal at alpha/3), next to the individual figures of each run.

It lives OUTSIDE the hashed code (`pokerlm/league/`, `pokerlm/llm/`: `league.campaign.code_sha256`;
`pokerlm/exploit/`: `exploit_code_sha256`) and IMPORTS the statistics from `pokerlm/league/report.py` without
changing them: `compute_stat`, `holm_adjust`, `_paired` (the seed-to-seed subtraction of two cells) and
`_read_adversary_journals` (the vocabulary and uniqueness check of the deal lines). The individual reports of the
two runs are `format_vs_pokerlm_report` verbatim, so the Holm family and the MDE at alpha/3 are exactly those of
`league --report ... --vs-pokerlm`.

The figures are PokerLM's, as in that report: a positive difference means the new run does better. A run that
cannot be paired is refused (exit 2), never merged silently: an adversary present in one directory only, a seed
seen in one run only, two run ids in one directory, a missing directory.

The module is PURE like the report: it reads journals, prints text, loads no `torch`, and is byte-for-byte
deterministic (fixed bootstrap seed). Non-inferiority is not tested: an inconclusive gap is not an equality.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .league.report import (
    POKERLM,
    VERDICT_INCONCLUSIVE,
    VS_ALPHA,
    WITNESSES,
    Cell,
    Stat,
    VsPokerLMError,
    _ci_text,
    _num_text,
    _paired,
    _read_adversary_journals,
    _row,
    compute_stat,
    format_vs_pokerlm_report,
    holm_adjust,
    load_cells,
)
from .league.rulebots import PROFILES

__all__ = [
    "PairedReportError",
    "PairedRow",
    "add_paired_report_arguments",
    "format_paired_report",
    "paired_rows",
    "run",
]

SECTION_TITLE = "Paired difference against the reference run"


class PairedReportError(ValueError):
    """Two directories that `paired-report` refuses to pair (usage error, exit 2)."""


@dataclass(frozen=True)
class PairedRow:
    """One adversary: PokerLM's statistics in each run and the paired difference `new - reference`."""

    adversary: str
    new: Stat
    reference: Stat
    diff: Stat
    excluded: int  # seeds with an aborted orientation in either run (dropped, never scored as 0)
    not_common: int  # seeds seen and not aborted, but not scored in both runs
    new_mde_third: Optional[float]
    reference_mde_third: Optional[float]
    diff_mde_third: Optional[float]
    diff_holm_p: Optional[float]


def _pokerlm_cells(directory: Path, label: str) -> Dict[str, Cell]:
    """PokerLM-side cell per adversary of a directory (the adversary's pair score, negated)."""
    if not directory.is_dir():
        raise PairedReportError(f"{label}: directory missing: {directory}")
    try:
        _read_adversary_journals(directory)
    except VsPokerLMError as exc:
        raise PairedReportError(f"{label}: {exc}") from exc
    cells, _skipped = load_cells(directory)
    out: Dict[str, Cell] = {}
    for name in PROFILES + WITNESSES:
        source = cells.get((name, POKERLM))
        if source is None:
            continue
        out[name] = Cell(
            player=POKERLM,
            opponent=name,
            scores={seed: -score for seed, score in source.scores.items()},
            aborted_seeds=set(source.aborted_seeds),
            seen_seeds=set(source.seen_seeds),
        )
    if not out:
        raise PairedReportError(f"{label}: no adversary journal found under {directory}")
    return out


def paired_rows(new_dir: Path, reference_dir: Path) -> List[PairedRow]:
    """The rows of the report, in the order of the adversaries (profiles, then the free controls).
    Raises `PairedReportError` when the two runs cannot be paired."""
    new_cells = _pokerlm_cells(Path(new_dir), "new run")
    ref_cells = _pokerlm_cells(Path(reference_dir), "reference run")
    only_new, only_ref = sorted(set(new_cells) - set(ref_cells)), sorted(set(ref_cells) - set(new_cells))
    if only_new or only_ref:
        raise PairedReportError(
            f"adversaries differ: only in the new run {only_new}, only in the reference run {only_ref}"
        )
    for name in new_cells:
        new_seen, ref_seen = new_cells[name].seen_seeds, ref_cells[name].seen_seeds
        if new_seen != ref_seen:
            raise PairedReportError(
                f"{name}: the two runs do not share their seeds "
                f"({len(new_seen - ref_seen)} only in the new run, {len(ref_seen - new_seen)} only in the reference run)"
            )

    names = list(new_cells)
    diffs = {name: _paired(name, new_cells[name], ref_cells[name], VS_ALPHA) for name in names}
    profiles = [name for name in names if name in PROFILES]
    holm = dict(zip(profiles, holm_adjust([diffs[name].stat.p for name in profiles])))

    def third(cell: Cell) -> Optional[float]:
        return compute_stat(cell.pair_scores(), alpha=VS_ALPHA / 3.0).mde

    rows: List[PairedRow] = []
    for name in names:
        comparison = diffs[name]
        in_family = name in PROFILES
        rows.append(PairedRow(
            adversary=name,
            new=compute_stat(new_cells[name].pair_scores(), alpha=VS_ALPHA),
            reference=compute_stat(ref_cells[name].pair_scores(), alpha=VS_ALPHA),
            diff=comparison.stat,
            excluded=comparison.excluded_aborted,
            not_common=comparison.not_common,
            new_mde_third=third(new_cells[name]) if in_family else None,
            reference_mde_third=third(ref_cells[name]) if in_family else None,
            diff_mde_third=(
                _paired(name, new_cells[name], ref_cells[name], VS_ALPHA / 3.0).stat.mde if in_family else None
            ),
            diff_holm_p=holm.get(name),
        ))
    return rows


def _reading(row: PairedRow) -> str:
    if row.adversary not in PROFILES:
        return "descriptive"
    p = row.diff_holm_p
    if p is None or p >= VS_ALPHA:
        return VERDICT_INCONCLUSIVE
    return "new run ahead" if row.diff.bb_per_100 > 0 else "new run behind"


def _with_ci(stat: Stat) -> str:
    return f"{_num_text(stat.bb_per_100, signed=True)} {_ci_text(stat)}"


def format_paired_report(new_dir: Path, reference_dir: Path) -> str:
    """The text printed by `paired-report`. Byte-for-byte deterministic; raises `PairedReportError`."""
    new_dir, reference_dir = Path(new_dir), Path(reference_dir)
    rows = paired_rows(new_dir, reference_dir)
    out: List[str] = [
        SECTION_TITLE,
        "",
        "Unit: the duplicate pair (2 hands), paired on the seed: difference = PokerLM's pair score in the new run "
        "minus its pair score in the reference run, on the seeds both runs scored. Figures are PokerLM's: a positive "
        "difference means the new run does better. 95% CI: bootstrap over pairs; p two-sided.",
        f"The three profiles share one Holm family (alpha {VS_ALPHA:g}) for the difference; the free controls are "
        "descriptive. MDE: nominal, 80% power, at alpha/3 for the profiles. A seed with an aborted orientation in "
        "either run is dropped and counted, never scored as 0.",
        "A difference is called only when its Holm p is below alpha; otherwise it is an inconclusive gap, never an "
        "equality: non-inferiority is not tested here.",
        "",
        _row(["Adversary", "Pairs", "Excluded seeds", "New BB/100 and 95% CI", "Reference BB/100 and 95% CI",
              "Difference BB/100", "95% CI of the difference", "p", "Holm p", "SE", "MDE", "MDE at alpha/3",
              "Reading"]),
        "|---|---:|---:|---|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        diff = row.diff
        out.append(_row([
            row.adversary, str(diff.n_pairs), str(row.excluded), _with_ci(row.new), _with_ci(row.reference),
            _num_text(diff.bb_per_100, signed=True), _ci_text(diff), _num_text(diff.p, 3), _num_text(row.diff_holm_p, 3),
            _num_text(diff.se), _num_text(diff.mde),
            "n/a" if row.diff_mde_third is None else _num_text(row.diff_mde_third), _reading(row),
        ]))
    notes = [f"Unpaired seeds, {row.adversary}: {row.not_common} seed(s) not scored in both runs, left out."
             for row in rows if row.not_common]
    if notes:
        out += ["", *notes]
    out += ["", "New run", "", format_vs_pokerlm_report(new_dir), "", "Reference run", "",
            format_vs_pokerlm_report(reference_dir)]
    return "\n".join(out)


def add_paired_report_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("directory", help="journal directory of the new run (the one read by `league --report <dir> --vs-pokerlm`)")
    parser.add_argument(
        "--reference", required=True, metavar="DIR",
        help="journal directory of the reference run: same adversaries, same seeds",
    )


def run(args: argparse.Namespace) -> int:
    try:
        text = format_paired_report(Path(args.directory), Path(args.reference))
    except PairedReportError as exc:
        print(f"pokerlm paired-report: {exc}", file=sys.stderr)
        return 2
    print(text)
    return 0
