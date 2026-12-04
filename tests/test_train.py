"""Tests for `pokerlm/train.py`.

Two guarantees:

(a) the train/val no-leak assertion (`check_no_leak`) does fire when it is
    given two splits that overlap — structurally (same `src` file) or
    textually (same CPN line);
(b) a short run (`--fast`, 50 steps) does write a `metrics.csv` with two
    distinct columns (train_loss / val_loss) and a checkpoint that
    `pokerlm.model.load_model` can reload.

(b) runs on the real `data/{train,val}.jsonl` (bounded to a small subset by
`--fast`) rather than on synthetic fixtures: the whole point is that
`train.py` knows how to read these two files, not an abstraction over them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import torch

from pokerlm.model import load_model
from pokerlm.train import check_no_leak, run

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
TRAIN_PATH = DATA_DIR / "train.jsonl"
VAL_PATH = DATA_DIR / "val.jsonl"

pytestmark = pytest.mark.skipif(
    not (TRAIN_PATH.exists() and VAL_PATH.exists()),
    reason=f"{TRAIN_PATH} / {VAL_PATH} missing — run `make data` first.",
)


# ── (a) check_no_leak does fire on an overlap ───────────────────────────────


def test_check_no_leak_raises_nothing_without_overlap():
    """Control case: two genuinely disjoint splits must raise no exception —
    without it, a test that only checked the positive case could pass even if
    `check_no_leak` always raised."""
    check_no_leak(["hand a", "hand b"], {"file1.phhs"}, ["hand c"], {"file2.phhs"})


def test_check_no_leak_detects_structural_overlap():
    """A source file present in both train and val must trigger the
    assertion, even if no text line overlaps — this is the corpus's
    "split by file" guarantee."""
    with pytest.raises(AssertionError, match="structural leak"):
        check_no_leak(
            ["hand a"], {"file1.phhs", "file2.phhs"},
            ["hand b"], {"file2.phhs", "file3.phhs"},
        )


def test_check_no_leak_detects_textual_overlap():
    """A val line textually identical to a train line must trigger the
    assertion, even if the source files differ — this is the corpus's
    "textual dedup of val/test against train" guarantee."""
    duplicated_line = (
        "[NLH] [CASH] [200BB] [HU] [HERO] SB Ah Ad [PREFLOP] c c [SHOWDOWN] [WIN]"
    )
    with pytest.raises(AssertionError, match="textual leak"):
        check_no_leak(
            ["other hand", duplicated_line], {"file1.phhs"},
            [duplicated_line], {"file2.phhs"},
        )


# ── (b) run --fast: two-column metrics.csv + reloadable checkpoint ──────────


def _fast_args(out_dir: Path) -> argparse.Namespace:
    return argparse.Namespace(
        fast=True,
        train_path=str(TRAIN_PATH),
        val_path=str(VAL_PATH),
        out_dir=str(out_dir),
        device="cuda" if torch.cuda.is_available() else "cpu",
        seed=0,
        batch_size=8,
        target_tokens=60_000_000,
        steps=0,  # 0 + --fast -> 50 steps (resolved by run())
        max_train_lines=0,  # 0 + --fast -> 4000 (resolved by run())
        max_val_lines=0,  # 0 + --fast -> 1000 (resolved by run())
        eval_interval=None,  # None + --fast -> 10 (resolved by run())
        resume=None,
    )


def test_fast_run_writes_metrics_csv_and_reloadable_checkpoint(tmp_path):
    args = _fast_args(tmp_path)
    code = run(args)
    assert code == 0

    run_dirs = list(tmp_path.iterdir())
    assert len(run_dirs) == 1, f"a single runs/<timestamp> directory expected, found {run_dirs}"
    run_dir = run_dirs[0]

    metrics_path = run_dir / "metrics.csv"
    assert metrics_path.exists()
    lines = metrics_path.read_text(encoding="utf-8").splitlines()

    header = lines[0].split(",")
    assert "train_loss" in header, header
    assert "val_loss" in header, header
    assert header.index("train_loss") != header.index("val_loss"), (
        "train_loss and val_loss must be two distinct columns"
    )

    assert len(lines) == 1 + 50, f"expected 1 header + 50 steps, found {len(lines)} lines"

    # At least one line carries a non-empty val_loss (eval_interval=10 over
    # 50 steps triggers at least 5 evaluations, the last of which is forced).
    val_col = header.index("val_loss")
    val_values = [line.split(",")[val_col] for line in lines[1:]]
    assert any(v != "" for v in val_values), "no line has a logged val_loss"

    # Checkpoints present and reloadable by `pokerlm.model.load_model`.
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"
    assert best_path.exists()
    assert last_path.exists()

    reloaded = load_model(str(best_path))
    assert reloaded.num_params() == 2_737_536

    # `summary.json` carries the verdict and the numbers quoted by
    # `docs/5-training.md` — present even for a --fast run.
    summary_path = run_dir / "summary.json"
    assert summary_path.exists()
