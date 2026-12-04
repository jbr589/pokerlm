"""Tests of the anti-flush-blindness comparison harness
(`pokerlm/bench/measure_anti_flush_blindness.py`).

Same discipline as `tests/test_postflop.py`: **fabricated** `prob_fn`s go
through the harness exactly as a real model would — no model is ever loaded
here. Two planted distributions, whose answer is known in advance:

1. a **strongly wired** suited flush (the `_color_pairing` pattern of
   `tests/test_postflop.py`, with a planted value large enough to dominate
   the real equity gap) — must satisfy conditions (1) **and** (2);
2. a **constant** distribution — zero interaction, must satisfy **neither**
   (1) **nor** (2).

Two further, purely mechanical tests (no Monte Carlo, no `board_prompts`):
`check_condition_1` on hand-made grids, to cover the "inconsistent sign on the
4 diagonals" case that case 1 above cannot exercise (it always produces a
consistent sign by construction). And the mandatory `--checkpoint` guard,
which must never fall back on `eval.find_latest_checkpoint()`.
"""

from __future__ import annotations

import numpy as np
import pytest

from pokerlm.bench import measure_anti_flush_blindness as m
from pokerlm.lang.vocab import SUITS, TOKEN_TO_ID, VOCAB_SIZE

# Reduced parameters so the tests stay fast: same orders of magnitude as
# `tests/test_postflop.py::test_plan_equities_*` (n_samples 4,000-8,000,
# max_realizations 6-8), never the production values.
FAST_EQUITY = {"equity_samples": 2_000, "equity_realizations": 4}
FAST_PROMPTS = 200


def _color_pairing(hero_ranks, board_ranks, hero_suits, board_suits) -> bool:
    """The hero is suited and that suit is present on the board — same
    condition as `tests/test_postflop.py::_color_pairing`, duplicated here in
    miniature to keep this test file independent."""
    return hero_suits[0] == hero_suits[1] and hero_suits[0] in board_suits


def _prob_fn_from_condition(condition, value: float, baseline: float = 0.1, agg_token="r_3x"):
    agg_id = TOKEN_TO_ID[agg_token]
    fold_id = TOKEN_TO_ID["f"]

    def prob_fn(prompts):
        out = np.zeros((len(prompts), VOCAB_SIZE))
        for i, prompt in enumerate(prompts):
            toks = prompt.split()
            hero_suits = (toks[6][1], toks[7][1])
            board_suits = tuple(t[1] for t in toks[-3:])
            p = (
                baseline + value
                if condition((), (), hero_suits, board_suits)
                else baseline
            )
            out[i, agg_id] = p
            out[i, fold_id] = 1.0 - p
        return out

    return prob_fn


def _constant_prob_fn(baseline: float = 0.15, agg_token="r_3x"):
    agg_id = TOKEN_TO_ID[agg_token]
    fold_id = TOKEN_TO_ID["f"]

    def prob_fn(prompts):
        out = np.zeros((len(prompts), VOCAB_SIZE))
        out[:, agg_id] = baseline
        out[:, fold_id] = 1.0 - baseline
        return out

    return prob_fn


# ── Fabricated case that SATISFIES the criterion ────────────────────────────


def test_strongly_wired_flush_satisfies_conditions_1_and_2():
    """A flush interaction planted at +0.4: well above any real equity gap
    (≈ 0.6), so per equity point ≈ 0.67 >> the 0.0068 threshold — and the sign
    is consistent on the 4 diagonals by construction of `_color_pairing`
    (every diagonal cell is boosted, no off-diagonal one is). Must satisfy (1)
    and (2), on both contexts."""
    prob_fn = _prob_fn_from_condition(_color_pairing, value=0.4)
    report = m.compute_report(prob_fn, max_prompts=FAST_PROMPTS, **FAST_EQUITY)

    assert report["use_equity"] is True
    for label, ctx in report["per_context"].items():
        assert ctx["condition_1"]["same_sign"] is True, label
        assert ctx["condition_1"]["magnitude_ok"] is True, label
        assert ctx["condition_1"]["ok"] is True, label
        assert ctx["condition_2"]["ok"] is True, label
        assert ctx["verdict"] is True, label
    assert report["overall_verdict"] is True


# ── Fabricated case that does NOT SATISFY the criterion ─────────────────────


def test_constant_satisfies_neither_1_nor_2():
    """No wired relation: flush interaction exactly zero, so condition (1)
    fails on magnitude (0 is not > 0), and condition (2) fails (0 / gap <
    threshold). Overall verdict: not satisfied."""
    prob_fn = _constant_prob_fn()
    report = m.compute_report(prob_fn, max_prompts=FAST_PROMPTS, **FAST_EQUITY)

    for label, ctx in report["per_context"].items():
        assert ctx["condition_1"]["interaction"] == pytest.approx(0.0, abs=1e-9), label
        assert ctx["condition_1"]["ok"] is False, label
        assert ctx["condition_2"]["ok"] is False, label
        assert ctx["verdict"] is False, label
    assert report["overall_verdict"] is False


# ── Condition (1), purely mechanical — no Monte Carlo, no board_prompts ─────


def _fake_grid(diag_value: float, off_value: float, row_bias: float = 0.0):
    """A hand-made 4×4 grid: diagonal and off-diagonal at fixed values, plus
    an optional row bias on suit `c` (to exercise the case where the token bias
    exceeds the interaction)."""
    grid = {}
    for s1 in SUITS:
        for s2 in SUITS:
            base = diag_value if s1 == s2 else off_value
            grid[(s1, s2)] = base + (row_bias if s1 == "c" else 0.0)
    diag_mean = float(np.mean([grid[(s, s)] for s in SUITS]))
    off_mean = float(np.mean([grid[(s1, s2)] for s1 in SUITS for s2 in SUITS if s1 != s2]))
    row_means = {s1: float(np.mean([grid[(s1, s2)] for s2 in SUITS])) for s1 in SUITS}
    col_means = {s2: float(np.mean([grid[(s1, s2)] for s1 in SUITS])) for s2 in SUITS}
    return {
        "grid": grid,
        "diag_mean": diag_mean,
        "off_mean": off_mean,
        "interaction": diag_mean - off_mean,
        "row_means": row_means,
        "col_means": col_means,
    }


def test_condition_1_inconsistent_sign_fails_even_at_large_magnitude():
    """4 diagonal cells whose sign (relative to the off-diagonal mean) is NOT
    consistent — the exact case that `docs/8-…` §7 describes ("2 or 3 out of 4
    is called noise"), built by hand. Must fail on `same_sign`, whatever the
    magnitude."""
    grid = {}
    for s1 in SUITS:
        for s2 in SUITS:
            grid[(s1, s2)] = 0.19
    # 3 diagonals above the off-diagonal mean, 1 below — inconsistent sign,
    # exact pattern of §7.
    grid[("c", "c")] = 0.20
    grid[("d", "d")] = 0.21
    grid[("h", "h")] = 0.20
    grid[("s", "s")] = 0.15
    off_mean = float(np.mean([grid[(s1, s2)] for s1 in SUITS for s2 in SUITS if s1 != s2]))
    diag_mean = float(np.mean([grid[(s, s)] for s in SUITS]))
    row_means = {s1: float(np.mean([grid[(s1, s2)] for s2 in SUITS])) for s1 in SUITS}
    col_means = {s2: float(np.mean([grid[(s1, s2)] for s1 in SUITS])) for s2 in SUITS}
    grid_result = {
        "grid": grid,
        "diag_mean": diag_mean,
        "off_mean": off_mean,
        "interaction": diag_mean - off_mean,
        "row_means": row_means,
        "col_means": col_means,
    }
    result = m.check_condition_1(grid_result)
    assert result["same_sign"] is False
    assert result["ok"] is False


def test_condition_1_token_bias_larger_than_interaction_fails():
    """A row bias far larger than the diagonal − off-diagonal interaction —
    the exact pattern measured on the reference (`docs/8-…` §7: row gap ≈ 10×
    larger than the interaction). `magnitude_ok` must fail (and, consistently
    with §7, a bias of that size also breaks the sign consistency — the
    combined `ok` condition must fail in all cases)."""
    grid_result = _fake_grid(diag_value=0.20, off_value=0.19, row_bias=0.05)
    result = m.check_condition_1(grid_result)
    assert result["magnitude_ok"] is False
    assert result["ok"] is False


def test_condition_1_consistent_sign_and_dominant_magnitude_succeeds():
    grid_result = _fake_grid(diag_value=0.30, off_value=0.10)
    result = m.check_condition_1(grid_result)
    assert result["same_sign"] is True
    assert result["magnitude_ok"] is True
    assert result["ok"] is True


def test_condition_2_threshold():
    below = m.check_condition_2(interaction=0.0008, equity_gap_value=0.6167)
    assert below["ok"] is False
    above = m.check_condition_2(interaction=0.05, equity_gap_value=0.6167)
    assert above["ok"] is True


# ── The mandatory --checkpoint guard ─────────────────────────────────────────


def test_checkpoint_is_mandatory():
    """`--checkpoint` must be required by argparse: no default, never a silent
    fallback on `eval.find_latest_checkpoint()`."""
    parser = m.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_explicit_checkpoint_is_accepted_by_the_parser():
    parser = m.build_parser()
    args = parser.parse_args(["--checkpoint", "runs/some/best.pt"])
    assert args.checkpoint == "runs/some/best.pt"
