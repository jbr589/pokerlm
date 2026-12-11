"""Judges of `python -m pokerlm paired-report <dir> --reference <dir_ref>` (`pokerlm/paired.py`).

The subcommand reads two directories of adversary journals (the ones `league --report <dir> --vs-pokerlm`
reads), pairs them seed by seed and prints, per adversary, the difference of PokerLM's pair score
(`new - reference`) with its bootstrap CI, p, Holm p and MDE, next to the individual figures of each run.
The statistics are the ones of `pokerlm/league/report.py`, imported, never copied: those modules are hashed
(`code_sha256`), so they stay frozen and so does `league --report ... --vs-pokerlm`.

Journals are fabricated: PokerLM's pair score per seed is a known number, so the expected difference is
a plain subtraction computed here.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Dict, Iterable, Mapping

import pytest

from pokerlm.league.report import compute_stat, format_vs_pokerlm_report, holm_adjust

REPO_ROOT = Path(__file__).resolve().parents[1]

#: `python -m pokerlm league --report data/rule-bots --vs-pokerlm`, captured before `pokerlm/paired.py` existed.
GOLDEN_VS_POKERLM = """\
Rule-based opponents against PokerLM

Unit: the duplicate pair (2 hands). Figures are PokerLM's: positive BB/100 means PokerLM is ahead. 95% CI: bootstrap over pairs (10000 resamples, fixed seed 20261008); p two-sided.
The three profiles share one Holm family (alpha 0.05); the free controls are descriptive. An excluded seed has an aborted orientation: it is dropped and counted, never scored as 0.
A gap is called only when its Holm p is below alpha; otherwise it is an inconclusive gap, never an equality.

| Adversary | Pairs | Excluded seeds | BB/100 | 95% CI | p | SE | MDE | MDE at alpha/3 | Holm p | Reading |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| tight-passive | 2000 | 0 | -16.61 | [-44.24, +11.28] | 0.241 | 13.97 | 39.13 | 45.19 | 0.241 | inconclusive gap |
| tight-aggressive | 2000 | 0 | -95.90 | [-141.86, -51.12] | 0.000 | 23.23 | 65.08 | 75.16 | 0.001 | PokerLM loses |
| maniac | 2000 | 0 | -266.86 | [-363.73, -166.59] | 0.000 | 49.69 | 139.20 | 160.77 | 0.001 | PokerLM loses |
| always-fold | 2000 | 0 | +71.78 | [+71.10, +72.45] | 0.000 | 0.34 | 0.95 | n/a | n/a | descriptive |
| random-legal | 2000 | 0 | -237.84 | [-383.31, -91.97] | 0.002 | 75.30 | 210.97 | n/a | n/a | descriptive |

Chain control: PokerLM against always-fold +71.78 BB/100, expected between 65.6 and 75.6: inside
"""

ALPHA = 0.05
SEEDS = list(range(30000, 30060))
PROFILES = ("tight-passive", "tight-aggressive", "maniac")


def _pattern(period: Iterable[float], seeds=SEEDS) -> Dict[int, float]:
    values = list(period)
    return {seed: values[i % len(values)] for i, seed in enumerate(seeds)}


def _write(directory: Path, model: str, pokerlm_scores: Mapping[int, float], *, aborted: Iterable[int] = (),
           run_id: str = "run") -> Path:
    """`<run_id>-witness-<model>.jsonl`: the adversary is agent_a, so its pair score is minus PokerLM's.
    Each seed of `aborted` carries an `aborted` mirror line (nets `None`)."""
    directory.mkdir(parents=True, exist_ok=True)
    aborted = set(aborted)
    lines = []
    for seed in sorted(set(pokerlm_scores) | aborted):
        half = -pokerlm_scores.get(seed, 0.0) / 2.0
        for orientation, seat0, seat1 in (("direct", half, -half), ("mirror", -half, half)):
            is_aborted = seed in aborted and orientation == "mirror"
            lines.append({
                "idempotency_key": f"{model}|{seed}|{orientation}", "model": model, "opponent": "pokerlm",
                "seed": seed, "orientation": orientation, "status": "aborted" if is_aborted else "ok",
                "abort_reason": "fabricated" if is_aborted else None, "cost_usd": 0.0,
                "net_bb_llm_seat0": None if is_aborted else seat0,
                "net_bb_llm_seat1": None if is_aborted else seat1,
            })
    path = directory / f"{run_id}-witness-{model}.jsonl"
    path.write_text("".join(json.dumps(line, sort_keys=True) + "\n" for line in lines), encoding="utf-8")
    return path


#: PokerLM's pair score per profile in the reference run, and the per-seed gain of the new run.
REF = {
    "tight-passive": _pattern([1.0, -2.0, 3.0, 0.5, -1.5, 2.5]),
    "tight-aggressive": _pattern([-1.0, 2.0, -3.0, 0.5, 4.0]),
    "maniac": _pattern([2.0, 2.0, -4.0, 1.0, 0.0, 3.0, -1.0]),
    "always-fold": _pattern([1.0, 2.0]),
}
GAIN = {
    "tight-passive": _pattern([2.0, 1.0, 0.0, 3.0]),  # mean 1.5 -> +75.00 BB/100
    "tight-aggressive": _pattern([0.0, 0.0, 1.0, -1.0]),  # mean 0
    "maniac": _pattern([-1.0, 1.0, -2.0, 2.0, 0.5]),
    "always-fold": _pattern([0.0]),
}


def _scenario(tmp_path: Path, *, new_aborted: Mapping[str, Iterable[int]] = (), ref_aborted=()) -> tuple[Path, Path]:
    new_aborted = dict(new_aborted)
    ref_dir, new_dir = tmp_path / "ref", tmp_path / "new"
    for model, scores in REF.items():
        _write(ref_dir, model, scores, aborted=dict(ref_aborted).get(model, ()), run_id="ref")
        new = {seed: score + GAIN[model][seed] for seed, score in scores.items()}
        _write(new_dir, model, new, aborted=new_aborted.get(model, ()), run_id="new")
    return new_dir, ref_dir


def _paired():
    import pokerlm.paired as paired

    return paired


# ── The existing report and the code attestations stay as they are ───────────


@pytest.mark.skipif(
    not (REPO_ROOT / "data" / "rule-bots").is_dir(),
    reason="data/rule-bots is not in the source distribution (a clone always has it)",
)
def test_the_vs_pokerlm_report_of_the_rule_bots_is_unchanged(capsys):
    import pokerlm.league.run as run_module

    parser = argparse.ArgumentParser(prog="pokerlm league")
    run_module.add_league_arguments(parser)
    code = run_module.run(parser.parse_args(["--report", str(REPO_ROOT / "data/rule-bots"), "--vs-pokerlm"]))
    assert code == 0
    assert capsys.readouterr().out == GOLDEN_VS_POKERLM


@pytest.mark.skipif(
    importlib.util.find_spec("pokerlm.exploit") is None,
    reason="pokerlm.exploit is not in the source distribution (a clone always has it)",
)
def test_the_hashed_code_keeps_its_attestations():
    from pokerlm.exploit.measure import exploit_code_sha256
    from pokerlm.league.campaign import code_sha256

    assert exploit_code_sha256() == "fbaa337e267670e04448e806aa17447ac89bb3dac293816bd33344ca3be5f0b1"
    assert code_sha256() == "a7695756d4b648dbcf5c7365ae5f782c500a33c589f10c1208ebfc11266f5f1b"


def test_the_statistics_are_the_ones_of_the_league_report_not_copies():
    import pokerlm.league.report as report

    paired = _paired()
    assert paired.compute_stat is report.compute_stat
    assert paired.holm_adjust is report.holm_adjust
    assert paired._paired is report._paired
    assert paired._read_adversary_journals is report._read_adversary_journals
    assert paired.format_vs_pokerlm_report is report.format_vs_pokerlm_report


# ── The difference is a seed-to-seed subtraction ─────────────────────────────


def test_the_difference_is_new_minus_reference_seed_by_seed(tmp_path):
    new_dir, ref_dir = _scenario(tmp_path)
    rows = {row.adversary: row for row in _paired().paired_rows(new_dir, ref_dir)}
    assert set(rows) == {*PROFILES, "always-fold"}
    for name, row in rows.items():
        diffs = [GAIN[name][seed] for seed in SEEDS]
        expected = compute_stat(diffs, alpha=ALPHA)
        assert row.diff == expected
        assert row.diff.n_pairs == len(SEEDS)
    assert rows["tight-passive"].diff.bb_per_100 == pytest.approx(75.0)
    assert rows["tight-aggressive"].diff.bb_per_100 == pytest.approx(0.0)
    assert rows["always-fold"].diff.bb_per_100 == pytest.approx(0.0)
    # the individual figures are the ones of each run alone
    assert rows["maniac"].reference == compute_stat([REF["maniac"][s] for s in SEEDS], alpha=ALPHA)
    assert rows["maniac"].new == compute_stat([REF["maniac"][s] + GAIN["maniac"][s] for s in SEEDS], alpha=ALPHA)


def test_a_seed_aborted_in_one_run_only_is_left_out_of_the_difference_and_counted(tmp_path):
    aborted = SEEDS[3]
    new_dir, ref_dir = _scenario(tmp_path, new_aborted={"maniac": [aborted]})
    new_scores = {s: REF["maniac"][s] + GAIN["maniac"][s] for s in SEEDS if s != aborted}
    _write(new_dir, "maniac", new_scores, aborted=[aborted], run_id="new")  # rewrite that journal
    row = {r.adversary: r for r in _paired().paired_rows(new_dir, ref_dir)}["maniac"]
    kept = [s for s in SEEDS if s != aborted]
    assert row.diff == compute_stat([GAIN["maniac"][s] for s in kept], alpha=ALPHA)
    assert row.excluded == 1


def test_holm_and_the_mde_at_alpha_over_three_are_the_ones_of_the_individual_reports(tmp_path):
    new_dir, ref_dir = _scenario(tmp_path)
    rows = {r.adversary: r for r in _paired().paired_rows(new_dir, ref_dir)}
    for name in PROFILES:
        diffs = [GAIN[name][s] for s in SEEDS]
        assert rows[name].diff_mde_third == compute_stat(diffs, alpha=ALPHA / 3.0).mde
        new_scores = [REF[name][s] + GAIN[name][s] for s in SEEDS]
        assert rows[name].new_mde_third == compute_stat(new_scores, alpha=ALPHA / 3.0).mde
        assert rows[name].reference_mde_third == compute_stat([REF[name][s] for s in SEEDS], alpha=ALPHA / 3.0).mde
    assert rows["always-fold"].diff_mde_third is None  # a free control: descriptive, outside the family
    expected = holm_adjust([rows[name].diff.p for name in PROFILES])
    assert [rows[name].diff_holm_p for name in PROFILES] == expected
    assert rows["always-fold"].diff_holm_p is None


def test_the_report_carries_the_two_individual_reports_unchanged_and_the_paired_section(tmp_path):
    new_dir, ref_dir = _scenario(tmp_path)
    text = _paired().format_paired_report(new_dir, ref_dir)
    assert format_vs_pokerlm_report(new_dir) in text
    assert format_vs_pokerlm_report(ref_dir) in text
    assert "Paired difference against the reference run" in text
    assert str(tmp_path) not in text  # no path in the printed report
    assert text == _paired().format_paired_report(new_dir, ref_dir)  # byte for byte deterministic


def test_the_cli_prints_the_report_and_exits_0(tmp_path, capsys):
    from pokerlm.__main__ import SUBCOMMANDS, main

    assert "paired-report" in SUBCOMMANDS
    new_dir, ref_dir = _scenario(tmp_path)
    assert main(["paired-report", str(new_dir), "--reference", str(ref_dir)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Paired difference against the reference run")
    assert "| tight-passive |" in out and "+75.00" in out


# ── Refusals: exit 2, never a silent merge ───────────────────────────────────


def _refused(new_dir, ref_dir, capsys, fragment):
    from pokerlm.__main__ import main

    assert main(["paired-report", str(new_dir), "--reference", str(ref_dir)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert fragment in captured.err


def test_an_adversary_missing_from_the_reference_is_refused(tmp_path, capsys):
    new_dir, ref_dir = _scenario(tmp_path)
    (ref_dir / "ref-witness-maniac.jsonl").unlink()
    _refused(new_dir, ref_dir, capsys, "maniac")


def test_an_adversary_missing_from_the_new_run_is_refused(tmp_path, capsys):
    new_dir, ref_dir = _scenario(tmp_path)
    (new_dir / "new-witness-tight-passive.jsonl").unlink()
    _refused(new_dir, ref_dir, capsys, "tight-passive")


def test_a_seed_missing_from_one_run_is_refused(tmp_path, capsys):
    new_dir, ref_dir = _scenario(tmp_path)
    short = {s: REF["maniac"][s] + GAIN["maniac"][s] for s in SEEDS[:-1]}
    _write(new_dir, "maniac", short, run_id="new")
    _refused(new_dir, ref_dir, capsys, "maniac")


def test_two_run_ids_in_one_directory_are_refused(tmp_path, capsys):
    new_dir, ref_dir = _scenario(tmp_path)
    _write(new_dir, "maniac", {s: 0.0 for s in SEEDS}, run_id="again")
    _refused(new_dir, ref_dir, capsys, "duplicate")


def test_two_run_ids_in_the_reference_are_refused_too(tmp_path, capsys):
    new_dir, ref_dir = _scenario(tmp_path)
    _write(ref_dir, "maniac", {s: 0.0 for s in SEEDS}, run_id="again")
    _refused(new_dir, ref_dir, capsys, "duplicate")


def test_a_missing_directory_is_refused(tmp_path, capsys):
    new_dir, ref_dir = _scenario(tmp_path)
    _refused(new_dir, tmp_path / "nowhere", capsys, "missing")
    _refused(tmp_path / "nowhere", ref_dir, capsys, "missing")


def test_the_reference_is_required():
    from pokerlm.__main__ import build_parser

    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["paired-report", "somewhere"])
    assert exc.value.code == 2
