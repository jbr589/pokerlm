"""Anti-flush-blindness comparison harness (pre-registered criterion).

A **single** entry point, `--checkpoint` **mandatory**: unlike
`python -m pokerlm postflop`, which falls back on
`eval.find_latest_checkpoint()` when `--checkpoint` is omitted, this harness
**refuses to guess**. Comparing the reference, the control and the treated
model requires knowing, on every call, exactly which checkpoint is being probed — a silent
default on "the latest `runs/*/best.pt`" would break this guarantee without
warning anyone.

For a given `--checkpoint`, it returns:

* the **FLUSH** probe (4×4 grid, monotone — flush made — and
  two-tone — flush draw) on the two preflop contexts `limp` and
  `raise`;
* the **STRAIGHT** probe (10 "made" designs) on the same two contexts,
  for comparison at scale;
* the **"per equity point"** table (same columns as `docs/8-…` §5);
* the **mechanical** verdict of conditions (1) and (2) of the pre-registered
  criterion (`data/anti-flush-blindness/PRE-REGISTERED-CRITERION.md`), per
  context and combined over both.

Reuses `pokerlm.postflop` (`suit_grid`, `straight_interactions`,
`suit_grid_equity_gap`, `equity_gap`) — reimplements none of them. Condition (3) of the
criterion (the control does not satisfy (1) and (2)) is not
evaluated here: it is read by comparing two calls of this same harness, one
per checkpoint (the measurement before, then the one after retraining) — a single call only sees one
checkpoint.

**Do not modify this file after seeing a result**: a harness
touched up after the fact would invalidate the pre-registration (see
`PRE-REGISTERED-CRITERION.md`).

Usage:

    python -m pokerlm.bench.measure_anti_flush_blindness --checkpoint checkpoints/pokerlm-reference.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from pokerlm.lang.vocab import SUITS
from pokerlm.postflop import (
    CONTEXTS,
    DEFAULT_CELL_EQUITY_REALIZATIONS,
    DEFAULT_CELL_EQUITY_SAMPLES,
    DEFAULT_MAX_PROMPTS,
    STRAIGHT_MADE_PLANS,
    check_bb_acts_first,
    equity_gap,
    format_orientation,
    format_straight_interactions,
    format_suit_grid,
    keep_rainbow_offsuit,
    plan_cells,
    straight_interactions,
    suit_grid,
    suit_grid_equity_gap,
)

# Condition (2) of the pre-registered criterion: an order of magnitude above the
# +0.0008 measured on the reference checkpoint (`docs/8-…` §5) — see
# `data/anti-flush-blindness/PRE-REGISTERED-CRITERION.md`.
EQUITY_POINT_THRESHOLD = 0.0068

EquityCell = Tuple[Tuple[str, str], Tuple[str, ...], Callable]


# ── The STRAIGHT made equity gap, via the same generic path as FLUSH ──────────


def straight_made_equity_gap(**kwargs) -> float:
    """Diagonal − off-diagonal equity gap of the 10 designs
    `STRAIGHT_MADE_PLANS` (straight made), via `equity_gap` — the same
    generic instrument as `suit_grid_equity_gap`, applied to the cells
    of a straight design rather than to a suit grid. Mathematically
    identical to the average, design by design, of `plan_equities(p)["gap"]`
    (computation used by `python -m pokerlm postflop`): an average of
    equal-weight averages commutes."""
    diag_cells: List[EquityCell] = []
    off_cells: List[EquityCell] = []
    for layout in STRAIGHT_MADE_PLANS:
        for label, hero, board in plan_cells(layout):
            cell: EquityCell = (hero, board, keep_rainbow_offsuit)
            (diag_cells if label.startswith("diag") else off_cells).append(cell)
    return equity_gap(diag_cells, off_cells, **kwargs)


# ── The mechanical verdict of conditions (1) and (2) ────────────────────────


def check_condition_1(grid_result: Dict[str, object]) -> Dict[str, object]:
    """Condition (1): on the monotone FLUSH grid, the 4 diagonal cells
    are **on the same side** of the off-diagonal mean (same
    sign of gap — the criterion that `docs/8-…` §7 applies to disqualify
    the current measurement: "2 to 3 out of 4 is called noise"), **and** the
    magnitude of the interaction exceeds the largest gap between row or
    column effects (the per-suit token bias, measured ~10× larger
    than the interaction itself on the reference)."""
    # Floating-point noise tolerance: a strictly constant grid (e.g. a control
    # `prob_fn`) produces gaps of the order of 1e-17 through the
    # accumulation of floating-point averages, never a real signal.
    # `EPS` is 6 to 8 orders of magnitude below the smallest real signal
    # ever measured here (+0.0001, see `docs/8-…` §6): it absorbs the noise
    # without ever being able to mask a real measurement.
    EPS = 1e-9

    grid = grid_result["grid"]
    off_mean = float(grid_result["off_mean"])
    diag_deltas = [float(grid[(s, s)]) - off_mean for s in SUITS]
    same_sign = all(d > EPS for d in diag_deltas) or all(d < -EPS for d in diag_deltas)

    row_means = grid_result["row_means"]
    col_means = grid_result["col_means"]
    row_gap = max(row_means.values()) - min(row_means.values())
    col_gap = max(col_means.values()) - min(col_means.values())
    token_bias = max(row_gap, col_gap)

    interaction = float(grid_result["interaction"])
    magnitude_ok = abs(interaction) - token_bias > EPS

    return {
        "diag_deltas": diag_deltas,
        "same_sign": same_sign,
        "row_gap": row_gap,
        "col_gap": col_gap,
        "token_bias": token_bias,
        "interaction": interaction,
        "magnitude_ok": magnitude_ok,
        "ok": same_sign and magnitude_ok,
    }


def check_condition_2(interaction: float, equity_gap_value: float) -> Dict[str, object]:
    """Condition (2): flush-made interaction per equity point ≥
    `EQUITY_POINT_THRESHOLD` (0.0068)."""
    per_point = (
        interaction / equity_gap_value if equity_gap_value not in (0.0, None) else float("nan")
    )
    ok = per_point >= EQUITY_POINT_THRESHOLD
    return {
        "interaction": interaction,
        "equity_gap": equity_gap_value,
        "per_point": per_point,
        "threshold": EQUITY_POINT_THRESHOLD,
        "ok": ok,
    }


# ── The complete report ──────────────────────────────────────────────────────


def compute_report(
    prob_fn: Callable[[Sequence[str]], np.ndarray],
    *,
    max_prompts: int = DEFAULT_MAX_PROMPTS,
    equity_samples: int = DEFAULT_CELL_EQUITY_SAMPLES,
    equity_realizations: int = DEFAULT_CELL_EQUITY_REALIZATIONS,
) -> Dict[str, object]:
    """Computes the whole report from a `prob_fn` — never a model
    directly, exactly the injection point of `pokerlm.postflop` and
    of `eval.py`. This is what lets `tests/test_measure_anti_flush_blindness.py`
    exercise the harness on fabricated distributions, without a GPU."""
    equity_kwargs = {"n_samples": equity_samples, "max_realizations": equity_realizations}
    use_equity = equity_samples > 0

    flush_made_gap = suit_grid_equity_gap(True, **equity_kwargs) if use_equity else None
    flush_draw_gap = suit_grid_equity_gap(False, **equity_kwargs) if use_equity else None
    straight_made_gap = straight_made_equity_gap(**equity_kwargs) if use_equity else None

    per_context: Dict[str, Dict[str, object]] = {}
    for label, context in CONTEXTS.items():
        flush_made = suit_grid(prob_fn, context, True, max_prompts=max_prompts)
        flush_draw = suit_grid(prob_fn, context, False, max_prompts=max_prompts)
        straight_made = straight_interactions(
            prob_fn, STRAIGHT_MADE_PLANS, context, max_prompts=max_prompts
        )
        straight_made_interaction = float(
            np.mean([r["interaction"] for r in straight_made])
        )

        cond1 = check_condition_1(flush_made)
        cond2 = (
            check_condition_2(flush_made["interaction"], flush_made_gap)
            if use_equity
            else None
        )

        table_rows: List[Tuple[str, float, object, object]] = [
            (
                "FLUSH made — flop",
                flush_made["interaction"],
                flush_made_gap,
                (flush_made["interaction"] / flush_made_gap) if use_equity else None,
            ),
            (
                "FLUSH draw — flop",
                flush_draw["interaction"],
                flush_draw_gap,
                (flush_draw["interaction"] / flush_draw_gap) if use_equity else None,
            ),
            (
                "STRAIGHT made — flop",
                straight_made_interaction,
                straight_made_gap,
                (straight_made_interaction / straight_made_gap) if use_equity else None,
            ),
        ]

        per_context[label] = {
            "context": context,
            "flush_made": flush_made,
            "flush_draw": flush_draw,
            "straight_made": straight_made,
            "straight_made_interaction": straight_made_interaction,
            "condition_1": cond1,
            "condition_2": cond2,
            "table_rows": table_rows,
            "verdict": bool(cond1["ok"] and (cond2["ok"] if cond2 else False)),
        }

    overall_ok = all(v["verdict"] for v in per_context.values())

    return {
        "use_equity": use_equity,
        "gaps": {
            "flush_made": flush_made_gap,
            "flush_draw": flush_draw_gap,
            "straight_made": straight_made_gap,
        },
        "per_context": per_context,
        "overall_verdict": overall_ok,
    }


def format_report(report: Dict[str, object], checkpoint_label: str) -> List[str]:
    lines: List[str] = [f"Checkpoint  : {checkpoint_label}"]
    lines.append("")
    for label, ctx_report in report["per_context"].items():
        lines.append(f"═══ Context {label} ({ctx_report['context']}) ═══")
        lines.append("")
        lines.extend(
            format_suit_grid(ctx_report["flush_made"], f"context {label}, monotone board — flush made")
        )
        lines.append("")
        lines.extend(
            format_suit_grid(ctx_report["flush_draw"], f"context {label}, two-tone board — flush draw")
        )
        lines.append("")
        lines.extend(
            format_straight_interactions(ctx_report["straight_made"], f"context {label}, made")
        )
        lines.append("")

        lines.append(f"Table \"per equity point\" — context {label}")
        lines.append("  design                        interaction   equity gap       per equity point")
        for name, interaction, gap, per_point in ctx_report["table_rows"]:
            gap_txt = f"{gap:+.4f}" if gap is not None else "n/a"
            per_point_txt = f"{per_point:+.4f}" if per_point is not None else "n/a"
            lines.append(f"  {name:29s} {interaction:+.4f}        {gap_txt:>8s}         {per_point_txt:>8s}")
        lines.append("")

        c1 = ctx_report["condition_1"]
        lines.append(f"Condition (1) — context {label}:")
        lines.append(
            f"  diagonal − off-diagonal gaps per suit: "
            + ", ".join(f"{s}={d:+.4f}" for s, d in zip(SUITS, c1["diag_deltas"]))
        )
        lines.append(f"  same sign on the 4 cells: {'YES' if c1['same_sign'] else 'NO'}")
        lines.append(
            f"  |interaction| ({abs(c1['interaction']):.4f}) > token bias "
            f"(max(row gap={c1['row_gap']:.4f}, column gap={c1['col_gap']:.4f}) = "
            f"{c1['token_bias']:.4f}): {'YES' if c1['magnitude_ok'] else 'NO'}"
        )
        lines.append(f"  condition (1): {'SATISFIED' if c1['ok'] else 'NOT SATISFIED'}")

        c2 = ctx_report["condition_2"]
        if c2 is None:
            lines.append("Condition (2) — equity disabled (--equity-samples 0): NOT EVALUABLE")
        else:
            lines.append(f"Condition (2) — context {label}:")
            lines.append(
                f"  flush-made interaction / equity point = {c2['per_point']:+.4f} "
                f"(threshold {c2['threshold']:+.4f}): {'YES' if c2['ok'] else 'NO'}"
            )
            lines.append(f"  condition (2): {'SATISFIED' if c2['ok'] else 'NOT SATISFIED'}")

        lines.append(
            f"VERDICT context {label} (conditions 1 and 2 together): "
            + ("SATISFIED" if ctx_report["verdict"] else "NOT SATISFIED")
        )
        lines.append("")

    lines.append(
        "OVERALL VERDICT (conditions 1 and 2, over both the limp AND raise contexts): "
        + ("SATISFIED" if report["overall_verdict"] else "NOT SATISFIED")
    )
    lines.append(
        "(condition (3) — the control does not satisfy (1) and (2) — is read by comparing "
        "two calls of this harness, one per checkpoint; not evaluated by a single call)"
    )
    return lines


# ── CLI ──────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Anti-flush-blindness comparison harness — FLUSH + STRAIGHT probe on a "
            "given checkpoint, per-equity-point table, mechanical verdict of "
            "conditions (1) and (2) of the pre-registered criterion."
        )
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help=(
            "model to probe — MANDATORY, never a default: comparing an unknown "
            "checkpoint to the frozen reference would invalidate the comparison"
        ),
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="corpus for the orientation guard (default: data/val.jsonl, if present)",
    )
    parser.add_argument("--max-prompts", type=int, default=DEFAULT_MAX_PROMPTS)
    parser.add_argument("--equity-samples", type=int, default=DEFAULT_CELL_EQUITY_SAMPLES)
    parser.add_argument(
        "--equity-realizations", type=int, default=DEFAULT_CELL_EQUITY_REALIZATIONS
    )
    return parser


def main(argv: List[str] | None = None) -> int:
    from pokerlm.eval import encode_prompt, model_prob_fn
    from pokerlm.lang.vocab import ID_TO_TOKEN
    from pokerlm.model import load_model
    from pokerlm.postflop import DEFAULT_VAL_PATH, POSTFLOP_PREFIX, LIMP_CONTEXT

    args = build_parser().parse_args(argv)

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        print(f"Checkpoint not found: {checkpoint}")
        return 1

    model = load_model(str(checkpoint), device=args.device)
    prob_fn = model_prob_fn(model, device=args.device)

    print(f"Model       : {checkpoint}")
    sample = f"{POSTFLOP_PREFIX} Kh 9c {LIMP_CONTEXT} [FLOP] 7d 4s 2c"
    ids = encode_prompt(sample)
    print(f"Sample prompt: \"{sample}\"")
    print(
        f"              first id = {ids[0]} ({ID_TO_TOKEN[ids[0]]}), "
        f"last = {ids[-1]} ({ID_TO_TOKEN[ids[-1]]}) — verified, not assumed"
    )
    print()

    data_path = Path(args.data_path) if args.data_path else DEFAULT_VAL_PATH
    if not data_path.exists():
        print(f"(corpus missing: {data_path} — orientation guard not measured)")
    else:
        for line in format_orientation(check_bb_acts_first(data_path), "flop"):
            print(line)
    print()

    report = compute_report(
        prob_fn,
        max_prompts=args.max_prompts,
        equity_samples=args.equity_samples,
        equity_realizations=args.equity_realizations,
    )
    for line in format_report(report, str(checkpoint)):
        print(line)

    return 0


if __name__ == "__main__":
    sys.exit(main())
