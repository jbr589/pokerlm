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
