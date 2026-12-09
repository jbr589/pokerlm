"""Tests of `pokerlm.league.report` — no network, no `torch`: a log
FABRICATED by hand (whose answer is known in advance), never a real run.

Four properties, those required of the ranking:

  1. exact `BB/100` and a 95% CI that contains the true value, on a log
     whose result can be computed by hand;
  2. a witness with an inverted sign flips the ranking;
  3. a model with N=0 pairs never divides by zero;
  4. determinism: two calls on the same directory return a byte-identical
     output (fixed-seed bootstrap).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

from pokerlm.league.match import ORIENTATION_DIRECT, ORIENTATION_MIRROR, STATUS_ABORTED, STATUS_OK
from pokerlm.league.report import (
    bb_per_100,
    bootstrap_ci_95,
    build_report,
    compare_ranked,
    format_report_table,
    load_costs_by_model,
    pair_scores_for_model,
)


def _write_model_journal(
    directory: Path,
    run_id: str,
    model: str,
    pair_scores: List[Tuple[float, float]],
    *,
    seed_base: int = 1000,
    cost_usd: float = 0.0,
    abort_seeds: Tuple[int, ...] = (),
) -> None:
    """Writes `<run_id>.jsonl` + `.status.json` for `model`, one
    `direct`/`mirror` line per pair of `pair_scores` (`net_bb_seat0_direct,
    net_bb_seat1_mirror`) — the REAL format of `pokerlm.league.run`."""
    jsonl_path = directory / f"{run_id}.jsonl"
    with open(jsonl_path, "a", encoding="utf-8") as fh:
        for i, (seat0_direct, seat1_mirror) in enumerate(pair_scores):
            seed = seed_base + i
            aborted = seed in abort_seeds
            for orientation, net_seat0, net_seat1 in (
                (ORIENTATION_DIRECT, seat0_direct, -seat0_direct),
                (ORIENTATION_MIRROR, -seat1_mirror, seat1_mirror),
            ):
                entry = {
                    "idempotency_key": f"{model}|{seed}|{orientation}",
                    "model": model,
                    "seed": seed,
                    "orientation": orientation,
                    "status": STATUS_ABORTED if aborted else STATUS_OK,
                    "abort_reason": "fabricated" if aborted else None,
                    "net_bb_llm_seat0": None if aborted else net_seat0,
                    "net_bb_llm_seat1": None if aborted else net_seat1,
                    "illegal_response_count": 0,
                    "retry_count": 0,
                    "fallback_count": 0,
                    "prompt_sha256": "0" * 64,
                    "response_excerpt": "ok",
                    "usage": {},
                    "cost_usd": 0.0,
                }
                fh.write(json.dumps(entry, sort_keys=True) + "\n")

    status_path = directory / f"{run_id}.status.json"
    status_path.write_text(
        json.dumps({"cost_usd_by_key": {model: cost_usd}, "done": len(pair_scores)}), encoding="utf-8"
    )


# ── 1. Exact BB/100 + CI contains the true value ────────────────────────────


def test_bb_per_100_is_exact_on_a_hand_computed_journal(tmp_path):
    """4 pairs, pair score alternating between +6.0 and -2.0 (`direct.seat0 +
    mirror.seat1`): sum = 4*2 = 8.0, N hands = 8 -> BB/100 = 100*8/8 = 100."""
    pair_scores = [(6.0, 0.0), (0.0, -2.0), (6.0, 0.0), (0.0, -2.0)]
    _write_model_journal(tmp_path, "run-a", "model-a", pair_scores)

    reports = build_report(tmp_path)
    assert len(reports) == 1
    report = reports[0]

    assert report.model == "model-a"
    assert report.n_pairs == 4
    assert report.n_hands == 8
    assert report.bb_per_100 == 100.0  # hand computation above


def test_bootstrap_ci_contains_the_true_point_estimate():
    """On non-degenerate pair scores (not all identical), the 95% CI
    must contain the point estimate computed on the full sample —
    a basic property of a bootstrap centred on its observed statistic."""
    pair_scores = [10.0, -4.0, 6.0, 2.0, -8.0, 12.0, 0.0, 4.0, -2.0, 6.0] * 5  # 50 pairs
    point_estimate = bb_per_100(pair_scores, n_hands=2 * len(pair_scores))
    ci_low, ci_high = bootstrap_ci_95(pair_scores)

    assert ci_low is not None and ci_high is not None
    assert ci_low <= point_estimate <= ci_high
    assert ci_low < ci_high  # non-degenerate CI (the scores are not all identical)


def test_bootstrap_ci_is_a_single_point_when_all_pair_scores_are_identical():
    """Degenerate case: if all the pairs return the same score, every
    bootstrap draw returns the same statistic — the CI is a single point,
    which trivially contains the true value."""
    pair_scores = [3.0] * 20
    point_estimate = bb_per_100(pair_scores, n_hands=2 * len(pair_scores))
    ci_low, ci_high = bootstrap_ci_95(pair_scores)

    assert ci_low == ci_high == point_estimate


# ── 2. Inverted sign ⇒ inverted ranking ─────────────────────────────────────


def test_flipping_a_witness_sign_flips_the_ranking(tmp_path):
    """`model-x` wins by a wide margin (positive pairs). A witness whose
    scores are the exact NEGATIVE of `model-x` must rank strictly
    below; by inverting the witness's sign (it then wins as much as
    `model-x` loses the inverse), the ranking must flip."""
    winning_pairs = [(4.0, 0.0)] * 10  # +4.0 per pair for model-x

    losing_dir = tmp_path / "losing"
    losing_dir.mkdir()
    _write_model_journal(losing_dir, "run-x", "model-x", winning_pairs)
    _write_model_journal(losing_dir, "run-witness", "witness-y", [(-4.0, 0.0)] * 10)

    losing_reports = {r.model: r for r in build_report(losing_dir)}
    assert losing_reports["model-x"].bb_per_100 > losing_reports["witness-y"].bb_per_100
    losing_order = [r.model for r in build_report(losing_dir)]
    assert losing_order == ["model-x", "witness-y"]

    winning_dir = tmp_path / "winning"
    winning_dir.mkdir()
    _write_model_journal(winning_dir, "run-x", "model-x", winning_pairs)
    _write_model_journal(winning_dir, "run-witness", "witness-y", [(8.0, 0.0)] * 10)  # inverted sign, stronger

    winning_reports = {r.model: r for r in build_report(winning_dir)}
    assert winning_reports["witness-y"].bb_per_100 > winning_reports["model-x"].bb_per_100
    winning_order = [r.model for r in build_report(winning_dir)]
    assert winning_order == ["witness-y", "model-x"]  # the ranking has indeed flipped


# ── 3. N=0 never divides by zero ────────────────────────────────────────────


def test_zero_pairs_never_raises_and_reports_none(tmp_path):
    """A model with NO line that has a usable `seed`/`orientation`
    (e.g. a future malformed aggregated summary) must return `n_pairs == 0`,
    `bb_per_100 is None`, without ever raising `ZeroDivisionError`."""
    jsonl_path = tmp_path / "run-empty.jsonl"
    jsonl_path.write_text(
        json.dumps({"idempotency_key": "model-empty|?|?", "model": "model-empty"}) + "\n",
        encoding="utf-8",
    )

    reports = build_report(tmp_path)
    assert len(reports) == 1
    report = reports[0]
    assert report.model == "model-empty"
    assert report.n_pairs == 0
    assert report.n_hands == 0
    assert report.bb_per_100 is None
    assert report.ci_low is None and report.ci_high is None
    assert report.cost_per_100_hands is None


def test_pair_scores_for_model_ignores_an_incomplete_pair():
    """A `seed` of which only one orientation is logged (run interrupted
    in the middle of a pair) is never counted by half in the pair
    scores, but is still counted in `n_hands`."""
    records = [
        {
            "seed": 1000,
            "orientation": ORIENTATION_DIRECT,
            "net_bb_llm_seat0": 5.0,
            "net_bb_llm_seat1": -5.0,
            "status": STATUS_OK,
        }
    ]
    pair_scores, n_hands, off_format, fallback, aborted = pair_scores_for_model(records)
    assert pair_scores == []  # seed 1000 incomplete — excluded from the ranking
    assert n_hands == 1  # but still counted as a real hand


def test_aborted_orientation_contributes_zero_to_the_pair_score(tmp_path):
    """An `aborted` orientation (`net_bb_llm_seat*` is `null` in the real
    log) contributes `0.0` to the pair — never a fabricated value —
    and does count in `aborted`, not silently absorbed."""
    _write_model_journal(
        tmp_path,
        "run-abort",
        "model-abort",
        [(6.0, 0.0), (6.0, 0.0)],
        abort_seeds=(1000,),  # the 1st pair (seed 1000) is aborted
    )

    reports = build_report(tmp_path)
    assert len(reports) == 1
    report = reports[0]
    # 1st pair aborted -> contributes 0.0; 2nd pair -> 6.0. N hands = 4.
    assert report.n_pairs == 2
    assert report.n_hands == 4
    assert report.bb_per_100 == 100.0 * 6.0 / 4  # (0.0 + 6.0) / 4 hands
    assert report.aborted == 2  # BOTH orientations of seed 1000 are aborted


def test_load_costs_by_model_tolerates_a_malformed_status_file(tmp_path):
    (tmp_path / "run-bad.status.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "run-ok.status.json").write_text(
        json.dumps({"cost_usd_by_key": {"model-ok": 1.5}}), encoding="utf-8"
    )
    costs = load_costs_by_model(tmp_path)
    assert costs == {"model-ok": 1.5}


# ── 4. Byte-for-byte determinism ────────────────────────────────────────────


def test_report_output_is_byte_identical_across_two_calls(tmp_path):
    _write_model_journal(tmp_path, "run-a", "model-a", [(4.0, -1.0), (2.0, 3.0), (-5.0, 6.0)] * 7)
    _write_model_journal(tmp_path, "run-b", "model-b", [(-1.0, 2.0), (3.0, -4.0)] * 9, cost_usd=0.42)

    first = format_report_table(build_report(tmp_path))
    second = format_report_table(build_report(tmp_path))

    assert first == second  # byte-identical, see the module docstring §


def test_compare_ranked_reports_inconclusive_on_overlapping_confidence_intervals(tmp_path):
    """Two models with near-identical scores (same distribution) must
    see their CIs overlap — the report must say "inconclusive",
    never decide on the point estimate alone."""
    same_pairs = [(1.0, 0.0), (-1.0, 2.0), (0.0, 1.0), (2.0, -1.0)] * 5
    _write_model_journal(tmp_path, "run-a", "model-a", same_pairs)
    _write_model_journal(tmp_path, "run-b", "model-b", same_pairs)

    reports = build_report(tmp_path)
    verdicts = compare_ranked(reports)
    assert len(verdicts) == 1
    assert "inconclusive" in verdicts[0]


# ── Rule-based seats against PokerLM: `--report DIR --vs-pokerlm` (J9) ────────
#
# PURE like `--report`: reads the journals written by `--play-witnesses --witnesses <list>`
# (`bench.journal_files`), prints one block per adversary and never loads `torch`.
#
# Journals are fabricated: the pair scores of PokerLM are known vectors, so every number
# expected below is computed here from `compute_stat` / `holm_adjust` (the existing,
# separately tested statistics) on the NEGATED pair scores of the adversary rows: the game
# is zero-sum, the report speaks for PokerLM. The conventions this judge pins:
#
#   - one line per adversary, BEGINNING with its name (table pipes and bullets allowed),
#     carrying on that same line: the scored pairs, the excluded seeds, BB/100 of PokerLM,
#     its 95% CI bounds as signed numbers, the two-sided p, SE, MDE (alpha 0.05), for the
#     three profiles also the MDE at alpha/3 and the Holm-adjusted p, and the label
#     ("PokerLM wins" / "PokerLM loses" only when the Holm p is below 0.05, else
#     "inconclusive gap" — never "equal"); the free controls are descriptive: no label,
#     no alpha/3 MDE, and they do not enter the Holm family;
#   - a "chain control" line says `inside` when PokerLM against `always-fold` lies in
#     [65.6, 75.6] BB/100, `outside` otherwise;
#   - a "sensitivity" line names an adversary whose excluded seeds exceed 0.5% of its seeds,
#     with BB/100 and CI when the excluded seed is counted at PokerLM's worst observed pair
#     score against it; nothing for an adversary at or under 0.5%;
#   - numbers are printed with at least 2 decimals for p values, 1 for BB/100-scale values.

import argparse
import os
import re
import subprocess
import sys

import numpy as np
import pytest

from pokerlm.league.report import compute_stat, holm_adjust

J9_SEED_BASE = 20000
J9_REPO_ROOT = Path(__file__).resolve().parents[1]


def _j9_vec(seed: int, n: int, mu: float, sd: float) -> List[float]:
    rng = np.random.default_rng(seed)
    return [float(x) for x in np.round(rng.normal(mu, sd, n) * 2) / 2]


#: PokerLM-side pair scores of scenario A. tight-aggressive has a raw p of ~0.032: below 0.05
#: alone, above it once Holm has charged it for the stronger tight-passive result.
J9_A = {
    "tight-passive": _j9_vec(11, 249, 1.0, 3.0),
    "tight-aggressive": _j9_vec(2, 60, 0.6, 3.0),
    "maniac": _j9_vec(23, 60, 0.0, 3.0),
    "always-fold": [1.0, 2.0] * 20,
    "random-legal": _j9_vec(9, 40, 4.0, 20.0),
}
J9_A_ABORTED = {"tight-passive": 1, "tight-aggressive": 1}  # 1/250 = 0.4% (no sensitivity), 1/61 = 1.6%
J9_PROFILES = ("tight-passive", "tight-aggressive", "maniac")
J9_CONTROLS = ("always-fold", "random-legal")


def _j9_write(directory: Path, model: str, pokerlm_scores, *, aborted: int = 0, run_id: str = "j9") -> Path:
    """`<run_id>-witness-<model>.jsonl`: the adversary is agent_a, so its pair score is
    `direct.net_bb_llm_seat0 + mirror.net_bb_llm_seat1` = minus PokerLM's. `aborted` extra seeds
    carry an `aborted` mirror line (nets `None`)."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{run_id}-witness-{model}.jsonl"
    lines = []
    seeds = range(J9_SEED_BASE, J9_SEED_BASE + len(pokerlm_scores) + aborted)
    for index, seed in enumerate(seeds):
        scored = index < len(pokerlm_scores)
        half = -pokerlm_scores[index] / 2.0 if scored else 1.5
        for orientation, seat0, seat1 in (("direct", half, -half), ("mirror", -half, half)):
            is_aborted = (not scored) and orientation == "mirror"
            lines.append({
                "idempotency_key": f"{model}|{seed}|{orientation}", "model": model, "opponent": "pokerlm",
                "seed": seed, "orientation": orientation, "status": "aborted" if is_aborted else "ok",
                "abort_reason": "fabricated" if is_aborted else None, "cost_usd": 0.0,
                "net_bb_llm_seat0": None if is_aborted else seat0,
                "net_bb_llm_seat1": None if is_aborted else seat1,
            })
    path.write_text("".join(json.dumps(line, sort_keys=True) + "\n" for line in lines), encoding="utf-8")
    return path


def _j9_scenario_a(directory: Path) -> Path:
    for model, scores in J9_A.items():
        _j9_write(directory, model, scores, aborted=J9_A_ABORTED.get(model, 0))
    return directory


def _j9_run(argv, capsys):
    import pokerlm.league.run as run_module

    parser = argparse.ArgumentParser(prog="pokerlm league")
    run_module.add_league_arguments(parser)
    code = run_module.run(parser.parse_args(list(argv)))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _j9_row(out: str, name: str) -> str:
    pattern = re.compile(r"^[\s|*\-•]*" + re.escape(name) + r"(?![\w-])")
    for line in out.splitlines():
        if pattern.match(line) and not re.search(r"sensitiv|chain", line, re.IGNORECASE):
            return line
    raise AssertionError(f"no line beginning with {name!r} in:\n{out}")


def _j9_lines(out: str, word: str, name: str | None = None) -> List[str]:
    return [
        line for line in out.splitlines()
        if re.search(word, line, re.IGNORECASE) and (name is None or re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", line))
    ]


def _j9_numbers(line: str) -> List[float]:
    text = line.replace("−", "-")
    return [float(m) for m in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text)]


def _j9_has(line: str, expected: float, tol: float) -> bool:
    return any(abs(number - expected) <= tol for number in _j9_numbers(line))


def _j9_expected_holm(directory_scores):
    stats = {name: compute_stat(directory_scores[name], alpha=0.05) for name in J9_PROFILES if name in directory_scores}
    adjusted = holm_adjust([stats[name].p for name in stats])
    return dict(zip(stats, adjusted))


def test_j9_scenario_preconditions():
    """The fabricated data say what the judges below rely on (a drift of the generator fails here first)."""
    stats = {name: compute_stat(J9_A[name], alpha=0.05) for name in J9_PROFILES}
    assert 0.026 <= stats["tight-aggressive"].p <= 0.045
    assert stats["tight-passive"].p < 0.001 and stats["maniac"].p > 0.3
    holm = _j9_expected_holm(J9_A)
    assert holm["tight-passive"] < 0.05 <= holm["tight-aggressive"] < 0.1 and holm["maniac"] > 0.3
    assert stats["tight-passive"].bb_per_100 == pytest.approx(50.0 * sum(J9_A["tight-passive"]) / 249)
    assert stats["maniac"].bb_per_100 < 0 < stats["tight-passive"].bb_per_100


def test_j9_profile_rows_carry_the_statistics_of_pokerlm_with_holm_over_the_profiles_only(tmp_path, capsys):
    out_dir = _j9_scenario_a(tmp_path / "a")
    code, out, err = _j9_run(["--report", str(out_dir), "--vs-pokerlm"], capsys)
    assert code == 0, err
    holm = _j9_expected_holm(J9_A)
    for name in J9_PROFILES:
        row = _j9_row(out, name)
        scores = J9_A[name]
        stat, stat_third = compute_stat(scores, alpha=0.05), compute_stat(scores, alpha=0.05 / 3)
        assert _j9_has(row, len(scores), 0.0), (name, row)
        assert _j9_has(row, stat.bb_per_100, 0.051), (name, "BB/100 of PokerLM", row)
        assert not _j9_has(row, -stat.bb_per_100, 0.051), (name, "sign not negated", row)
        assert _j9_has(row, stat.ci_low, 0.051) and _j9_has(row, stat.ci_high, 0.051), (name, "CI", row)
        assert _j9_has(row, stat.p, 0.0051), (name, "p", row)
        assert _j9_has(row, stat.se, 0.051), (name, "SE", row)
        assert _j9_has(row, stat.mde, 0.051), (name, "MDE", row)
        assert _j9_has(row, stat_third.mde, 0.051), (name, "MDE at alpha/3", row)
        assert _j9_has(row, holm[name], 0.0051), (name, "Holm p", row)


def test_j9_labels_follow_the_holm_p_never_the_raw_p_and_never_equal(tmp_path, capsys):
    out_dir = _j9_scenario_a(tmp_path / "a")
    code, out, err = _j9_run(["--report", str(out_dir), "--vs-pokerlm"], capsys)
    assert code == 0, err
    assert "PokerLM wins" in _j9_row(out, "tight-passive")
    for name in ("tight-aggressive", "maniac"):  # raw p of tight-aggressive is 0.032, its Holm p is 0.064
        row = _j9_row(out, name)
        assert "inconclusive gap" in row and "PokerLM wins" not in row and "PokerLM loses" not in row, row
    for name in J9_PROFILES + J9_CONTROLS:
        assert "equal" not in _j9_row(out, name).lower()


def test_j9_the_loses_label_and_a_two_profile_holm_family(tmp_path, capsys):
    scores = {
        "tight-passive": _j9_vec(11, 100, 1.0, 3.0),
        "maniac": _j9_vec(12, 100, -1.0, 3.0),
        "always-fold": [1.0] * 40,
        "random-legal": _j9_vec(9, 40, 4.0, 20.0),
    }
    out_dir = tmp_path / "b"
    for model, vector in scores.items():
        _j9_write(out_dir, model, vector)
    code, out, err = _j9_run(["--report", str(out_dir), "--vs-pokerlm"], capsys)
    assert code == 0, err
    holm = _j9_expected_holm(scores)
    assert set(holm) == {"tight-passive", "maniac"}
    assert "PokerLM wins" in _j9_row(out, "tight-passive")
    assert "PokerLM loses" in _j9_row(out, "maniac")
    for name in holm:
        assert _j9_has(_j9_row(out, name), holm[name], 0.0051), name
    assert not any(name in out for name in ("tight-aggressive",)), "absent profiles are not listed"


def test_j9_controls_are_descriptive_and_stay_out_of_the_holm_family(tmp_path, capsys):
    out_dir = _j9_scenario_a(tmp_path / "a")
    code, out, err = _j9_run(["--report", str(out_dir), "--vs-pokerlm"], capsys)
    assert code == 0, err
    for name in J9_CONTROLS:
        row = _j9_row(out, name)
        scores = J9_A[name]
        stat, stat_third = compute_stat(scores, alpha=0.05), compute_stat(scores, alpha=0.05 / 3)
        assert _j9_has(row, len(scores), 0.0)
        assert _j9_has(row, stat.bb_per_100, 0.051), (name, row)
        assert _j9_has(row, stat.ci_low, 0.051) and _j9_has(row, stat.ci_high, 0.051), (name, row)
        assert _j9_has(row, stat.mde, 0.051), (name, row)
        assert "PokerLM wins" not in row and "PokerLM loses" not in row, row
        assert not _j9_has(row, stat_third.mde, 0.051), (name, "no alpha/3 MDE for a control", row)
    # Profiles listed before controls.
    positions = [out.index(_j9_row(out, name)) for name in J9_PROFILES + J9_CONTROLS]
    assert positions == sorted(positions)


def test_j9_aborted_seeds_are_excluded_counted_and_never_a_zero(tmp_path, capsys):
    out_dir = _j9_scenario_a(tmp_path / "a")
    code, out, err = _j9_run(["--report", str(out_dir), "--vs-pokerlm"], capsys)
    assert code == 0, err
    row = _j9_row(out, "tight-aggressive")
    assert _j9_has(row, 60, 0.0) and _j9_has(row, 1, 0.0), row  # 60 scored pairs, 1 excluded seed
    padded = compute_stat(J9_A["tight-aggressive"] + [0.0], alpha=0.05)
    assert not _j9_has(row, padded.bb_per_100, 0.051), "an aborted seed is not a 0.0 pair score"


def test_j9_sensitivity_only_above_half_a_percent_excluded(tmp_path, capsys):
    out_dir = _j9_scenario_a(tmp_path / "a")
    code, out, err = _j9_run(["--report", str(out_dir), "--vs-pokerlm"], capsys)
    assert code == 0, err
    scores = J9_A["tight-aggressive"]
    lines = _j9_lines(out, "sensitiv", "tight-aggressive")
    assert len(lines) >= 1, out
    worst = compute_stat(scores + [min(scores)], alpha=0.05)
    assert any(
        _j9_has(line, worst.bb_per_100, 0.051) and _j9_has(line, worst.ci_low, 0.051) and _j9_has(line, worst.ci_high, 0.051)
        for line in lines
    ), lines
    for name in ("tight-passive", "maniac", "always-fold", "random-legal"):
        assert not _j9_lines(out, "sensitiv", name), f"{name}: at most 0.5% excluded, no sensitivity line"


@pytest.mark.parametrize("pokerlm_mean, verdict", [(1.5, "inside"), (1.0, "outside")])
def test_j9_chain_control_against_always_fold(tmp_path, capsys, pokerlm_mean, verdict):
    out_dir = tmp_path / "c"
    _j9_write(out_dir, "always-fold", [pokerlm_mean - 0.5, pokerlm_mean + 0.5] * 20)  # BB/100 = 50 * mean
    _j9_write(out_dir, "tight-passive", _j9_vec(11, 60, 1.0, 3.0))
    code, out, err = _j9_run(["--report", str(out_dir), "--vs-pokerlm"], capsys)
    assert code == 0, err
    chain = " ".join(_j9_lines(out, "chain"))
    assert chain, out
    other = "outside" if verdict == "inside" else "inside"
    assert re.search(rf"\b{verdict}\b", chain) and not re.search(rf"\b{other}\b", chain), chain
    assert _j9_has(chain, 50.0 * pokerlm_mean, 0.051), chain


def test_j9_output_is_byte_identical_and_needs_no_torch(tmp_path, capsys):
    out_dir = _j9_scenario_a(tmp_path / "a")
    argv = ["--report", str(out_dir), "--vs-pokerlm"]
    first = _j9_run(argv, capsys)
    second = _j9_run(argv, capsys)
    assert first[0] == 0 and first == second
    script = (
        "import argparse, sys\n"
        "from pokerlm.league import run as league_run\n"
        "parser = argparse.ArgumentParser(prog='pokerlm league')\n"
        "league_run.add_league_arguments(parser)\n"
        "code = getattr(league_run, 'run')(parser.parse_args(['--report', sys.argv[1], '--vs-pokerlm']))\n"
        "assert 'torch' not in sys.modules, 'torch was loaded by the pure report'\n"
        "sys.exit(code)\n"
    )
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env["PYTHONPATH"] = str(J9_REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    done = subprocess.run(
        [sys.executable, "-c", script, str(out_dir)], cwd=J9_REPO_ROOT, env=env, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout == first[1]


def test_j9_the_plain_report_is_unchanged_without_the_flag(tmp_path, capsys):
    out_dir = _j9_scenario_a(tmp_path / "a")
    code, out, err = _j9_run(["--report", str(out_dir)], capsys)
    assert code == 0, err
    assert "chain control" not in out.lower() and "PokerLM wins" not in out


def test_j9_two_run_ids_in_one_report_are_refused(tmp_path, capsys):
    out_dir = _j9_scenario_a(tmp_path / "a")
    _j9_write(out_dir, "maniac", J9_A["maniac"], run_id="second")  # same (model, seed, orientation) as j9-witness-maniac
    code, out, err = _j9_run(["--report", str(out_dir), "--vs-pokerlm"], capsys)
    assert code == 2 and "duplicate" in err.lower(), (code, err)


def test_j9_a_model_outside_the_adversary_vocabulary_is_refused(tmp_path, capsys):
    out_dir = _j9_scenario_a(tmp_path / "a")
    _j9_write(out_dir, "claude-haiku-4-5", [1.0] * 10)
    code, out, err = _j9_run(["--report", str(out_dir), "--vs-pokerlm"], capsys)
    assert code == 2 and "claude-haiku-4-5" in err, (code, err)


def test_j9_vs_pokerlm_with_matrix_is_refused(tmp_path, capsys):
    out_dir = _j9_scenario_a(tmp_path / "a")
    code, out, err = _j9_run(["--report", str(out_dir), "--vs-pokerlm", "--matrix"], capsys)
    assert code == 2 and "--matrix" in err, (code, err)
