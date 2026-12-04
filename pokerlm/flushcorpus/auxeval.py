"""`python -m pokerlm aux-eval` — diagnostic instrument **outside the criterion**
(anti-flush-blindness study, `data/anti-flush-blindness/DECISION-conversion.md`
§ 7.5). It does NOT measure the study's success — that remains exclusively
`data/anti-flush-blindness/PRE-REGISTERED-CRITERION.md` (behavioural).

What `aux-eval` does: build, for each situation of the flush corpus
(`data/token-maxing/flush-corpus.jsonl` — requalified as an evaluation set of
**perception** (anti-flush-blindness study), never fed back into training), the
CPN prefix following the conventions of chapter 8
(`pokerlm.postflop.POSTFLOP_PREFIX`: hero **BB**, limp context), read
the argmax of the **auxiliary head** at the end-of-street position, and compare it
to the truth (`taxonomy`, already set by
`pokerlm.flushcorpus.label.color_taxonomy` — never recomputed here, never
an LLM). Reports the overall accuracy, per class, and the confusion
matrix.

**Role**: to tell apart, after a negative behavioural verdict, the two possible failure modes of a
negative behavioural verdict — "perception never installed" (low aux-eval)
vs "perception installed but not wired to behaviour" (high aux-eval
despite a negative verdict). A checkpoint without a head (`aux_classes=0`,
e.g. the reference `checkpoints/pokerlm-reference.pt`) makes the command
**refuse** with a clear message — never an invented result."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from ..lang.tokenizer import get_default_tokenizer
from ..model import PokerGPT, load_model
from .auxsignal import AUX_CLASSES, AUX_CLASS_TO_ID, analyze_cpn

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_PATH = REPO_ROOT / "data" / "token-maxing" / "flush-corpus.jsonl"

# Conventions of chapter 8 (`pokerlm.postflop.POSTFLOP_PREFIX` /
# `LIMP_CONTEXT`) copied literally rather than imported: these two
# constants are the stable, already frozen definition of "the project's
# postflop probe" — not an internal detail of `postflop.py` liable to change
# under our feet.
PROBE_PREFIX = "[NLH] [CASH] [200BB] [HU] [HERO] BB"
PROBE_PREFLOP_CONTEXT = "[PREFLOP] c c"


def build_probe_prompt(hero: Sequence[str], board: Sequence[str], street: str) -> str:
    """`[NLH] [CASH] [200BB] [HU] [HERO] BB <h1> <h2> [PREFLOP] c c [FLOP] b1
    b2 b3`, extended with `x x [TURN] b4` then `x x [RIVER] b5` depending on `street`
    — exactly the § 7.5 specification. `board` carries 3, 4 or 5 cards
    (flop/turn/river); `street` must be consistent with its length."""
    if len(hero) != 2:
        raise ValueError(f"hero must carry 2 cards, got {hero!r}")
    if street not in ("FLOP", "TURN", "RIVER"):
        raise ValueError(f"unknown street: {street!r}")
    min_len = {"FLOP": 3, "TURN": 4, "RIVER": 5}[street]
    if len(board) < min_len:
        raise ValueError(f"street {street} requires {min_len} board card(s), got {len(board)}")

    h1, h2 = hero
    prompt = (
        f"{PROBE_PREFIX} {h1} {h2} {PROBE_PREFLOP_CONTEXT} "
        f"[FLOP] {board[0]} {board[1]} {board[2]}"
    )
    if street in ("TURN", "RIVER"):
        prompt += f" x x [TURN] {board[3]}"
    if street == "RIVER":
        prompt += f" x x [RIVER] {board[4]}"
    return prompt


def load_corpus_situations(path: Path) -> List[dict]:
    """Reads `path` (format of `pokerlm/flushcorpus/generate.py`), discards the
    final `_summary` line. No writing, no network."""
    rows: List[dict] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("_summary"):
                continue
            rows.append(row)
    return rows


@dataclass
class AuxEvalReport:
    total: int = 0
    skipped: int = 0
    correct: int = 0
    confusion: Counter = field(default_factory=Counter)  # (truth, predicted) -> count
    per_class_total: Counter = field(default_factory=Counter)
    per_class_correct: Counter = field(default_factory=Counter)

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else float("nan")

    def per_class_accuracy(self, klass: str) -> float:
        total = self.per_class_total.get(klass, 0)
        return self.per_class_correct.get(klass, 0) / total if total else float("nan")


def evaluate(
    model: PokerGPT,
    situations: Sequence[Mapping[str, object]],
    tokenizer=None,
) -> AuxEvalReport:
    """Evaluates `model` (already loaded, auxiliary head present — checked by
    the caller) on `situations` (raw lines of the flush corpus). Raises
    `ValueError` **before** any prediction if `model.aux_head` is missing —
    never a silently empty result."""
    if model.aux_head is None:
        raise ValueError(
            f"aux_classes={model.config.aux_classes}: this checkpoint has no auxiliary "
            "head — `aux-eval` refuses to run rather than return a "
            "result that would measure nothing."
        )
    tokenizer = tokenizer or get_default_tokenizer()
    report = AuxEvalReport()

    for row in situations:
        hero = tuple(str(c) for c in row.get("hero", ()))
        board = tuple(str(c) for c in row.get("board", ()))
        street = str(row.get("street", ""))
        truth = str(row.get("taxonomy", ""))
        if not hero or not board or street not in ("FLOP", "TURN", "RIVER") or truth not in AUX_CLASS_TO_ID:
            report.skipped += 1
            continue

        try:
            prompt = build_probe_prompt(hero, board, street)
        except ValueError:
            report.skipped += 1
            continue

        analysis, errors = analyze_cpn(prompt)
        if analysis is None or street not in analysis.positions:
            report.skipped += 1
            continue
        pos = analysis.positions[street]

        encoded = tokenizer.encode(prompt, add_special_tokens=True)
        n_real = sum(encoded.attention_mask)
        if pos >= n_real:
            report.skipped += 1
            continue

        ids = torch.tensor([encoded.ids], dtype=torch.long)
        logits = model.aux_logits(ids)  # (1, T, aux_classes)
        pred_id = int(logits[0, pos].argmax())
        pred = AUX_CLASSES[pred_id]

        report.total += 1
        report.per_class_total[truth] += 1
        report.confusion[(truth, pred)] += 1
        if pred == truth:
            report.correct += 1
            report.per_class_correct[truth] += 1

    return report


def format_report(report: AuxEvalReport) -> str:
    lines = [
        f"situations evaluated: {report.total} (skipped: {report.skipped})",
        f"overall accuracy:     {report.accuracy:.4f}" if report.total else "overall accuracy:     n/a (0 situations)",
        "",
        "accuracy per truth class:",
    ]
    for klass in AUX_CLASSES:
        total = report.per_class_total.get(klass, 0)
        if total == 0:
            lines.append(f"  {klass:<12} n/a (0 situations)")
        else:
            lines.append(f"  {klass:<12} {report.per_class_accuracy(klass):.4f} ({total} situations)")
    lines.append("")
    lines.append("confusion matrix (truth -> predicted: count):")
    for truth in AUX_CLASSES:
        for pred in AUX_CLASSES:
            count = report.confusion.get((truth, pred), 0)
            if count:
                lines.append(f"  {truth:<12} -> {pred:<12} : {count}")
    return "\n".join(lines)


# ── CLI ───────────────────────────────────────────────────────────────────


def add_aux_eval_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", type=str, required=True, help=".pt checkpoint to evaluate")
    parser.add_argument("--corpus", type=str, default=str(DEFAULT_CORPUS_PATH))
    parser.add_argument("--device", type=str, default="cpu")


def run(args: argparse.Namespace) -> int:
    checkpoint = Path(args.checkpoint)
    corpus = Path(args.corpus)
    if not checkpoint.exists():
        print(f"checkpoint not found: {checkpoint}", file=sys.stderr)
        return 1
    if not corpus.exists():
        print(f"corpus not found: {corpus}", file=sys.stderr)
        return 1

    model = load_model(str(checkpoint), device=args.device)
    if model.aux_head is None:
        print(
            f"aux-eval refuses: {checkpoint} has no auxiliary head "
            f"(aux_classes={model.config.aux_classes}) — train with "
            "--train-path data/anti-flush-blindness/train-aux.jsonl to get one.",
            file=sys.stderr,
        )
        return 1

    situations = load_corpus_situations(corpus)
    report = evaluate(model, situations)
    print(format_report(report))
    return 0


__all__ = [
    "PROBE_PREFIX",
    "PROBE_PREFLOP_CONTEXT",
    "DEFAULT_CORPUS_PATH",
    "build_probe_prompt",
    "load_corpus_situations",
    "AuxEvalReport",
    "evaluate",
    "format_report",
    "add_aux_eval_arguments",
    "run",
]
