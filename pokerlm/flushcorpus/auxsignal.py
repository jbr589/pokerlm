"""Local pre-test of the route chosen by `data/anti-flush-blindness/
DECISION-conversion.md` (anti-flush-blindness study): the **auxiliary
suit-taxonomy signal** computed mechanically on the **real** CPN lines of
`data/train.jsonl` — never an invented line, never an LLM.

This module is **pure and local**: no network, no GPU, no writing outside the
`--out` path explicitly requested. It carries the core that the converter of the
full corpus reuses as is:

- `analyze_cpn()` — parses a CPN line (hero, board accumulated per street) and
  computes the **position** of the last board token of each street in the
  *tokenised* sequence (`[BOS]` offset included). The positions are computed
  **after** `preprocess()` (merging of the sizings `b 2.5 x` → `b_2.5x`): the
  raw word indices would be shifted by each sizing — a trap verified by
  `tests/test_flushcorpus_auxsignal.py`.
- `street_taxonomies()` — the per-street label via
  `pokerlm.flushcorpus.label.color_taxonomy` (pure suit counting, the
  same ground-truth function as the flush corpus — never an LLM).
- `build_aux_row()` — the augmented line: the original line **intact**
  (text byte for byte, fields preserved) plus an `aux` field
  `{street: class}`. A line without a board has `aux = {}` without a warning;
  a **malformed** line has `aux = {}` with an explicit warning —
  "WARN + discard", never a silent cast.
- `validate_aux_row()` — the mechanical validator: tokenisation without `[UNK]`,
  closed vocabulary of the classes, prefix-closed streets, **monotonic
  severity** (the max number of cards of one suit can only grow from one
  street to the next), real token alignment (`encoded.tokens[pos]` is indeed the
  last board card of the street), position usable in the training layout
  (`pos <= len - 2`), and independent re-derivation of the
  labels from the text.
- `run_pretest()` / CLI — produces ≥ 200 augmented lines from
  `data/train.jsonl` (**read-only**) and validates them all.

The **full conversion** (`data/anti-flush-blindness/DECISION-conversion.md` § 7.2-7.3) adds the
converter of the **full** corpus — same core (`build_aux_row`,
`validate_aux_row`), scaled up to the 5,760,000 lines:

- `convert_full()` — reads `data/train.jsonl` **line by line** (never all in
  memory), writes `data/anti-flush-blindness/train-aux.jsonl` line by line.
  Deterministic (no timestamp, no randomness) → idempotent (invariant I5).
  Computes along the way, **without re-reading**, the sha256 of the concatenation of the
  `text` fields read as input and written as output — comparing the two
  proves the stream identity (invariant I1) without depending on what
  `build_aux_row` did to the other fields.
- `validate_sample()` — re-reads the output and calls `validate_aux_row()` on
  a systematic sample (1 line in `stride`, default 1000 — invariant
  I3), still streaming.
- `sha256_file()` — sha256 of a whole file, streaming, to compare
  two outputs **byte for byte** (invariant I5).

Usage:
    python -m pokerlm.flushcorpus.auxsignal --sample 300
    python -m pokerlm.flushcorpus.auxsignal --sample 300 --out data/anti-flush-blindness/pretest-aux-sample.jsonl
    python -m pokerlm.flushcorpus.auxsignal --full
    python -m pokerlm.flushcorpus.auxsignal --full --train-path data/train.jsonl --out data/anti-flush-blindness/train-aux.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

from ..lang.tokenizer import PokerTokenizer, get_default_tokenizer, preprocess
from ..lang.vocab import CARDS, POSITIONS
from .label import color_taxonomy

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_PATH = REPO_ROOT / "data" / "train.jsonl"
DEFAULT_SAMPLE_OUT = REPO_ROOT / "data" / "anti-flush-blindness" / "pretest-aux-sample.jsonl"
DEFAULT_TRAIN_AUX_PATH = REPO_ROOT / "data" / "anti-flush-blindness" / "train-aux.jsonl"

# Reference counts measured by the local pre-test on the full file
# (`DECISION-conversion.md` § 1 and § 7.3, invariant I4) — repeated here
# only so that the tests can cite them without copying them by
# hand from the doc.
EXPECTED_POSITION_COUNTS: Dict[str, int] = {"FLOP": 3472192, "TURN": 2360874, "RIVER": 1694460}
EXPECTED_POSITIONS_TOTAL = sum(EXPECTED_POSITION_COUNTS.values())  # 7,527,526
EXPECTED_TRAIN_LINES = 5_760_000

CARD_SET = frozenset(CARDS)
POSITION_SET = frozenset(POSITIONS)

# Streets that carry a board, in game order, and the number of NEW
# cards each adds to the board.
AUX_STREETS: Tuple[str, ...] = ("FLOP", "TURN", "RIVER")
STREET_NEW_CARDS: Dict[str, int] = {"FLOP": 3, "TURN": 1, "RIVER": 1}
_STREET_TAGS: Dict[str, str] = {s: f"[{s}]" for s in AUX_STREETS}

# Closed vocabulary of the auxiliary-signal classes, ordered by INCREASING
# severity: the max number of cards of the same suit among the cards
# seen (hero + board) can only grow from one street to the next, so
# the class can never go back along a hand — this is the monotonicity
# invariant checked by `validate_aux_row()`.
AUX_CLASSES: Tuple[str, ...] = ("none", "backdoor", "flush_draw", "flush_made")
AUX_CLASS_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(AUX_CLASSES)}


@dataclass(frozen=True)
class CPNAnalysis:
    """Result of `analyze_cpn()` on a well-formed CPN line.

    `positions` gives, for each street present, the index of the **last
    board token of the street** in the sequence tokenised with
    `add_special_tokens=True` (so `[BOS]` at position 0: pre-processed word
    index + 1). It is the position whose hidden state has "seen" the whole
    board of the street — the one where the full conversion attaches the auxiliary target.
    """

    hero: Tuple[str, str]
    board: Tuple[str, ...]
    streets: Tuple[str, ...]
    positions: Dict[str, int]


def analyze_cpn(text: str) -> Tuple[Optional[CPNAnalysis], List[str]]:
    """Parses a CPN line (hero, board per street, tokenised positions).

    Operates on `preprocess(text).split()` — the same pre-processing as
    the real encoding — so that the word indices coincide with the token
    indices (apart from the `[BOS]` offset). Accumulates the errors rather than
    stopping at the first one (the `schema.validate_situation` pattern). A
    line without any board street is **valid** (hands folded
    preflop): `streets` is then empty.
    """
    errors: List[str] = []
    words = preprocess(text).split()

    # ── Hero: "[HERO] <position> <c1> <c2>" ────────────────────────────────
    hero: Tuple[str, str] = ("", "")
    try:
        hero_idx = words.index("[HERO]")
    except ValueError:
        errors.append("[HERO] tag missing")
        hero_idx = -1
    if hero_idx >= 0:
        if hero_idx + 3 >= len(words):
            errors.append("line truncated after [HERO]")
        elif words[hero_idx + 1] not in POSITION_SET:
            errors.append(f"unknown hero position: {words[hero_idx + 1]!r}")
        else:
            c1, c2 = words[hero_idx + 2], words[hero_idx + 3]
            bad = [c for c in (c1, c2) if c not in CARD_SET]
            if bad:
                errors.append(f"malformed hero card(s): {bad!r}")
            else:
                hero = (c1, c2)

    # ── Streets: each tag is followed by its new board cards ───────────────
    board: List[str] = []
    streets: List[str] = []
    positions: Dict[str, int] = {}
    for street in AUX_STREETS:
        tag = _STREET_TAGS[street]
        if tag not in words:
            continue
        tag_idx = words.index(tag)
        expected = STREET_NEW_CARDS[street]
        new_cards = words[tag_idx + 1 : tag_idx + 1 + expected]
        bad = [c for c in new_cards if c not in CARD_SET]
        if len(new_cards) < expected or bad:
            errors.append(
                f"street {street}: {expected} board card(s) expected "
                f"immediately after {tag}, got {new_cards!r}"
            )
            continue
        board.extend(new_cards)
        streets.append(street)
        # +1: the real encoding (`add_special_tokens=True`) prefixes [BOS].
        positions[street] = (tag_idx + expected) + 1

    # Prefix-closed: a RIVER without TURN (or a TURN without FLOP) is a
    # structural anomaly, never a legitimate case of the corpus.
    present = [s for s in AUX_STREETS if s in streets]
    expected_prefix = list(AUX_STREETS[: len(present)])
    if present != expected_prefix:
        errors.append(f"non-prefix-closed streets: {present!r}")

    # Hero/board duplicate — impossible on a real deal, hence an error.
    all_cards = [c for c in hero if c] + board
    if len(set(all_cards)) != len(all_cards):
        errors.append("duplicate card between the hand and the board")

    if errors:
        return None, errors
    return (
        CPNAnalysis(hero=hero, board=tuple(board), streets=tuple(streets), positions=positions),
        [],
    )


def street_taxonomies(analysis: CPNAnalysis) -> Dict[str, str]:
    """The suit-taxonomy label per street: `color_taxonomy` (the
    ground-truth function of the flush corpus, pure suit counting — no LLM,
    no ctypes) applied to the board prefix seen at that street."""
    prefix_len = {"FLOP": 3, "TURN": 4, "RIVER": 5}
    return {
        street: color_taxonomy(analysis.hero, analysis.board[: prefix_len[street]])
        for street in analysis.streets
    }


def build_aux_row(row: Mapping[str, object]) -> Tuple[dict, List[str]]:
    """The augmented line: all the original fields **intact** (the text
    byte for byte — this is what makes train/val leakage impossible by
    construction: no new text exists) + an `aux` field
    `{street: class}`.

    Returns `(augmented_line, warnings)`: a line without a board has
    `aux = {}` and zero warnings (legitimate case, mostly preflop
    folds); a malformed line has `aux = {}` and explicit
    warnings — "WARN + discard", never a silent cast, and never a
    deleted line (the order and count of the lines must stay those of
    `data/train.jsonl`, identically, for treated/control comparability).
    """
    out = dict(row)
    text = row.get("text")
    if not isinstance(text, str) or not text.strip():
        out["aux"] = {}
        return out, [f"'text' field missing or empty: {text!r}"]

    analysis, errors = analyze_cpn(text)
    if analysis is None:
        out["aux"] = {}
        return out, errors

    out["aux"] = street_taxonomies(analysis)
    return out, []


def validate_aux_row(
    row: Mapping[str, object], tokenizer: Optional[PokerTokenizer] = None
) -> List[str]:
    """The mechanical validator of an augmented line — accumulates the defects.

    Checks what the full conversion must guarantee over the 5,760,000 lines:
    tokenisation without `[UNK]`, classes in the closed vocabulary, prefix-closed
    streets, **monotonic** severity, alignment of the real token at each
    position (`encoded.tokens[pos]` is the last board card of the
    street), position usable in the training layout
    (`pos <= len(hand) - 2`: the auxiliary target attaches to a hidden state
    that exists in `inputs = hand[:-1]`), and independent re-derivation of the
    labels from the text.
    """
    errors: List[str] = []
    tokenizer = tokenizer or get_default_tokenizer()

    text = row.get("text")
    if not isinstance(text, str) or not text.strip():
        return [f"'text' field missing or empty: {text!r}"]
    aux = row.get("aux")
    if not isinstance(aux, Mapping):
        return [f"'aux' field missing or of the wrong type: {aux!r}"]

    if tokenizer.unk_count(text) != 0:
        errors.append(f"[UNK] in the tokenisation of: {text!r}")

    # Closed vocabulary + prefix-closed streets, in game order.
    aux_streets = [s for s in AUX_STREETS if s in aux]
    if set(aux) - set(AUX_STREETS):
        errors.append(f"unknown street(s) in aux: {sorted(set(aux) - set(AUX_STREETS))!r}")
    if aux_streets != list(AUX_STREETS[: len(aux_streets)]):
        errors.append(f"non-prefix-closed streets in aux: {aux_streets!r}")
    bad_classes = {s: aux[s] for s in aux_streets if aux[s] not in AUX_CLASS_TO_ID}
    if bad_classes:
        errors.append(f"class(es) outside the closed vocabulary: {bad_classes!r}")
        return errors

    # Monotonic severity: the class can never go back along the streets.
    severities = [AUX_CLASS_TO_ID[aux[s]] for s in aux_streets]
    if any(b < a for a, b in zip(severities, severities[1:])):
        errors.append(f"non-monotonic severity along the streets: {dict(aux)!r}")

    # Independent re-derivation from the text + alignment of the positions.
    analysis, parse_errors = analyze_cpn(text)
    if analysis is None:
        if aux:
            errors.append(f"non-empty aux on an unparsable line ({parse_errors!r})")
        return errors
    expected = street_taxonomies(analysis)
    if dict(aux) != expected:
        errors.append(f"aux {dict(aux)!r} != re-derivation {expected!r}")

    encoded = tokenizer.encode(text, add_special_tokens=True)
    n_real = sum(encoded.attention_mask)
    for street in analysis.streets:
        pos = analysis.positions[street]
        last_card = analysis.board[{"FLOP": 3, "TURN": 4, "RIVER": 5}[street] - 1]
        if pos >= n_real or encoded.tokens[pos] != last_card:
            got = encoded.tokens[pos] if pos < n_real else "<outside the sequence>"
            errors.append(
                f"position {street}={pos} misaligned: token {got!r}, expected {last_card!r}"
            )
        if pos > n_real - 2:
            errors.append(
                f"position {street}={pos} unusable: no successor in "
                f"inputs = hand[:-1] (actual length {n_real})"
            )

    return errors


# ── Pre-test: ≥ 200 real lines, all validated ──────────────────────────────


@dataclass
class PretestStats:
    rows: int = 0
    rows_with_aux: int = 0
    positions_by_street: Counter = field(default_factory=Counter)
    classes_by_street: Counter = field(default_factory=Counter)
    warnings: List[str] = field(default_factory=list)
    validation_errors: List[str] = field(default_factory=list)
    sample_rows: List[dict] = field(default_factory=list)

    @property
    def all_valid(self) -> bool:
        return not self.validation_errors


def run_pretest(
    train_path: Path = DEFAULT_TRAIN_PATH,
    n: int = 300,
    out_path: Optional[Path] = None,
    n_samples: int = 5,
) -> PretestStats:
    """Builds and validates the first `n` augmented lines from
    `train_path` (**read-only** — the source file is never written).
    `n >= 200` required: this is the threshold of the local pre-test. Writes the
    augmented lines to `out_path` if given (path caught by the `*.jsonl`
    rule of `.gitignore` — never versioned)."""
    if n < 200:
        raise ValueError(f"the pre-test requires at least 200 lines, requested: {n}")

    tokenizer = get_default_tokenizer()
    stats = PretestStats()
    out_fh = None
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_fh = out_path.open("w", encoding="utf-8")

    try:
        with Path(train_path).open(encoding="utf-8") as fh:
            for raw_line in islice(fh, n):
                row = json.loads(raw_line)
                aux_row, warnings = build_aux_row(row)
                stats.rows += 1
                stats.warnings.extend(warnings)

                row_errors = validate_aux_row(aux_row, tokenizer)
                stats.validation_errors.extend(
                    f"line {stats.rows}: {e}" for e in row_errors
                )

                aux = aux_row["aux"]
                if aux:
                    stats.rows_with_aux += 1
                    for street, klass in aux.items():
                        stats.positions_by_street[street] += 1
                        stats.classes_by_street[f"{street}/{klass}"] += 1
                    if len(stats.sample_rows) < n_samples:
                        stats.sample_rows.append(aux_row)

                if out_fh is not None:
                    out_fh.write(json.dumps(aux_row, ensure_ascii=False) + "\n")
    finally:
        if out_fh is not None:
            out_fh.close()

    return stats


def format_pretest(stats: PretestStats) -> str:
    lines = [
        f"lines read (train.jsonl, read-only)   : {stats.rows}",
        f"lines with at least one aux label     : {stats.rows_with_aux}",
        f"lines without board (empty aux, legit): {stats.rows - stats.rows_with_aux}",
        f"construction warnings (malformed)     : {len(stats.warnings)}",
        f"mechanical validation errors          : {len(stats.validation_errors)}",
        "",
        "positions labelled per street:",
    ]
    for street in AUX_STREETS:
        lines.append(f"  {street:<6} {stats.positions_by_street.get(street, 0)}")
    lines.append("")
    lines.append("breakdown street/class:")
    for cell, count in sorted(stats.classes_by_street.items()):
        lines.append(f"  {cell:<22} {count}")
    for err in stats.validation_errors[:20]:
        lines.append(f"ERROR: {err}")
    lines.append("")
    lines.append("verdict: " + ("ALL LINES ARE WELL FORMED" if stats.all_valid else "FAILED"))
    return "\n".join(lines)


# ── Full conversion ─────────────────────────────────────────────────────────


@dataclass
class ConversionStats:
    rows: int = 0
    rows_with_aux: int = 0
    positions_by_street: Counter = field(default_factory=Counter)
    warning_count: int = 0
    warning_samples: List[str] = field(default_factory=list)
    text_sha256_in: str = ""
    text_sha256_out: str = ""

    @property
    def positions_total(self) -> int:
        return sum(self.positions_by_street.values())


def convert_full(
    train_path: Path = DEFAULT_TRAIN_PATH,
    out_path: Path = DEFAULT_TRAIN_AUX_PATH,
    max_warning_samples: int = 20,
) -> ConversionStats:
    """Converts **all** of `train_path` into an augmented corpus at `out_path`.

    Strict streaming (one line read, one line written, nothing accumulated in
    memory beyond the counters): this is what makes the conversion possible
    on 5,760,000 lines / ~1.6 GB without ever loading the whole file.
    Deterministic (no timestamp, no randomness) → two runs produce
    byte-identical files (invariant I5).

    `train_path` is **never opened for writing**; `out_path` is created
    (parents included) then written in full from scratch (no
    append). A malformed line is **never eliminated**: it is
    written with `aux: {}` and counts in `warning_count` ("WARN + discard",
    never a silent cast, never a lost line — the order and
    count of the output lines must stay those of the input).
    """
    train_path = Path(train_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stats = ConversionStats()
    in_hash = hashlib.sha256()
    out_hash = hashlib.sha256()

    with train_path.open(encoding="utf-8") as in_fh, out_path.open("w", encoding="utf-8") as out_fh:
        for line_no, raw_line in enumerate(in_fh, start=1):
            row = json.loads(raw_line)
            in_text = row.get("text")
            in_hash.update(in_text.encode("utf-8") if isinstance(in_text, str) else b"")

            aux_row, warnings = build_aux_row(row)
            stats.rows += 1
            if warnings:
                stats.warning_count += len(warnings)
                if len(stats.warning_samples) < max_warning_samples:
                    stats.warning_samples.append(f"line {line_no}: {'; '.join(warnings)}")

            aux = aux_row["aux"]
            if aux:
                stats.rows_with_aux += 1
                for street in aux:
                    stats.positions_by_street[street] += 1

            out_text = aux_row.get("text")
            out_hash.update(out_text.encode("utf-8") if isinstance(out_text, str) else b"")
            out_fh.write(json.dumps(aux_row, ensure_ascii=False) + "\n")

    stats.text_sha256_in = in_hash.hexdigest()
    stats.text_sha256_out = out_hash.hexdigest()
    return stats


def validate_sample(
    path: Path, stride: int = 1000, tokenizer: Optional[PokerTokenizer] = None
) -> Tuple[int, List[str]]:
    """Re-reads `path` streaming and validates 1 line in `stride` with
    `validate_aux_row()` (invariant I3: **systematic** sample, not
    a random draw — reproducible and exhaustive down to the stride)."""
    tokenizer = tokenizer or get_default_tokenizer()
    checked = 0
    errors: List[str] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            if (line_no - 1) % stride != 0:
                continue
            row = json.loads(raw_line)
            checked += 1
            row_errors = validate_aux_row(row, tokenizer)
            errors.extend(f"line {line_no}: {e}" for e in row_errors)
    return checked, errors


def sha256_file(path: Path) -> str:
    """sha256 of a whole file, streaming (byte-for-byte comparison of
    two outputs — invariant I5, idempotence)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def format_conversion(stats: ConversionStats, out_path: Path) -> str:
    lines = [
        f"lines read (train.jsonl, read-only)   : {stats.rows}",
        f"lines with at least one aux label     : {stats.rows_with_aux}",
        f"lines without board (empty aux, legit): {stats.rows - stats.rows_with_aux}",
        f"warnings (malformed lines, kept)      : {stats.warning_count}",
        "",
        "positions labelled per street:",
    ]
    for street in AUX_STREETS:
        lines.append(f"  {street:<6} {stats.positions_by_street.get(street, 0)}")
    lines.append(f"  TOTAL  {stats.positions_total}")
    lines.append("")
    lines.append(f"sha256(text) input  : {stats.text_sha256_in}")
    lines.append(f"sha256(text) output : {stats.text_sha256_out}")
    lines.append(f"stream identity (I1): {'OK' if stats.text_sha256_in == stats.text_sha256_out else 'FAILED'}")
    lines.append(f"output written to   : {out_path}")
    if stats.warning_samples:
        lines.append("")
        lines.append("sample of warnings:")
        for w in stats.warning_samples:
            lines.append(f"  {w}")
    return "\n".join(lines)


# ── Subcommand `python -m pokerlm aux-data` (pokerlm/__main__.py) ──────────


def add_aux_data_arguments(parser: argparse.ArgumentParser) -> None:
    """Options of `aux-data`, factored out to be shared by
    `pokerlm/__main__.py` and by the direct CLI of this module (`--full`
    below, kept for compatibility with the command already documented
    in `data/anti-flush-blindness/REPORT-augmented-corpus.md`)."""
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_TRAIN_AUX_PATH)
    parser.add_argument(
        "--validate-stride",
        type=int,
        default=1000,
        help="validates 1 line in N of the output (default 1000)",
    )


def run_aux_data(args: argparse.Namespace) -> int:
    """Converts `--train-path` (5,760,000 lines expected) into an augmented
    corpus at `--out`, then validates a systematic sample. Used by
    both `python -m pokerlm aux-data` and `--full` of this module."""
    out_path = args.out if args.out is not None else DEFAULT_TRAIN_AUX_PATH
    stats = convert_full(train_path=args.train_path, out_path=out_path)
    print(format_conversion(stats, out_path))
    print()
    checked, errors = validate_sample(out_path, stride=args.validate_stride)
    print(f"mechanical validation: {checked} lines checked (1/{args.validate_stride}), {len(errors)} error(s)")
    for e in errors[:20]:
        print(f"ERROR: {e}")
    ok = stats.text_sha256_in == stats.text_sha256_out and not errors
    print()
    print("verdict: " + ("OK" if ok else "FAILED"))
    return 0 if ok else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pokerlm.flushcorpus.auxsignal",
        description="Local pre-test, or full conversion (--full), of the \"auxiliary suit signal\" route.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="converts all of --train-path (5,760,000 lines expected) to --out",
    )
    parser.add_argument("--sample", type=int, default=300, help="number of lines (>= 200, default: 300) — ignored if --full")
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "output JSONL path: sample (default none) in pre-test mode, "
            f"augmented corpus (default {DEFAULT_TRAIN_AUX_PATH}) in --full mode"
        ),
    )
    parser.add_argument(
        "--validate-stride",
        type=int,
        default=1000,
        help="in --full mode: validates 1 line in N of the output (default 1000)",
    )
    args = parser.parse_args(argv)

    if args.full:
        return run_aux_data(args)

    stats = run_pretest(train_path=args.train_path, n=args.sample, out_path=args.out)
    print(format_pretest(stats))
    print()
    print(f"excerpt ({len(stats.sample_rows)} augmented, labelled lines):")
    for row in stats.sample_rows:
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
    return 0 if stats.all_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "AUX_STREETS",
    "STREET_NEW_CARDS",
    "AUX_CLASSES",
    "AUX_CLASS_TO_ID",
    "DEFAULT_TRAIN_AUX_PATH",
    "EXPECTED_POSITION_COUNTS",
    "EXPECTED_POSITIONS_TOTAL",
    "EXPECTED_TRAIN_LINES",
    "CPNAnalysis",
    "analyze_cpn",
    "street_taxonomies",
    "build_aux_row",
    "validate_aux_row",
    "PretestStats",
    "run_pretest",
    "format_pretest",
    "ConversionStats",
    "convert_full",
    "validate_sample",
    "sha256_file",
    "format_conversion",
    "add_aux_data_arguments",
    "run_aux_data",
]
