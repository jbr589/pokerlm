"""Mechanical verifier of a generated hand — with no human judge or
LLM: only fixed rules on the form and the sequencing of the tokens.

Four failure categories, exactly those of
`FAILURE_CATEGORIES` below:

(a) `grammar`          — the order metadata → hero → preflop →
                          [flop → [turn → [river]]] → showdown, tokens
                          recognised in each slot, correct
                          [BOS]/[EOS] envelope.
(b) `card_uniqueness`  — no card (hero's or board) reappears in
                          the hand.
(c) `board_size`       — 3 cards on the flop, 1 more on the turn, 1 more on
                          the river, never any other count.
(d) `illegal_action`   — no check facing an open bet, no action
                          after a street closes or after a fold,
                          the street closes cleanly before the next one.

Each invalid `ValidationResult` carries a `category` (one of the four
above, for the coarse-grained breakdown) and a finer
`reason` (e.g. `check_after_bet`, `flop_size`) for a
detailed report — see `validate_many()` / `format_report()`.

This module knows NOTHING of the tokenizer or the model: it consumes a list
of already decoded tokens (`validate_hand`) or of ids (`validate_ids`), produced
by `pokerlm/sample.py`. No dependency on torch.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .lang.tokenizer import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, UNK_TOKEN
from .lang.vocab import (
    CARDS,
    FORMAT_TAGS,
    ID_TO_TOKEN,
    POSITIONS,
    RESULT_TAGS,
    STACK_DEPTH_TAGS,
    TABLE_SIZE_TAGS,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_PATH = REPO_ROOT / "data" / "train.jsonl"

# ── Sub-categorisation of FORMAT_TAGS ───────────────────────────────────────
# `vocab.py` puts two orthogonal families in a single list (game type
# and game format); we separate them again here to check the exact ORDER
# emitted by `pokerlm/data/phh.py` (always "[NLH] [CASH] ..."). The safeguard
# below detects a mismatch if `vocab.py` one day changes this list
# without this module being resynchronised.
GAME_TYPE_TAGS = ("[NLH]", "[PLO]")
GAME_FORMAT_TAGS = ("[CASH]", "[MTT]", "[SNG]")
assert set(GAME_TYPE_TAGS) | set(GAME_FORMAT_TAGS) == set(FORMAT_TAGS), (
    "GAME_TYPE_TAGS + GAME_FORMAT_TAGS must exactly repartition FORMAT_TAGS "
    "(pokerlm/lang/vocab.py) — to be resynchronised after a vocabulary change."
)

_CARD_SET = frozenset(CARDS)
_POSITION_SET = frozenset(POSITIONS)
_STACK_DEPTH_SET = frozenset(STACK_DEPTH_TAGS)
_TABLE_SIZE_SET = frozenset(TABLE_SIZE_TAGS)
_RESULT_SET = frozenset(RESULT_TAGS)

STREET_TAGS = ("[FLOP]", "[TURN]", "[RIVER]")
SHOWDOWN_TAG = "[SHOWDOWN]"
PREFLOP_TAG = "[PREFLOP]"
HERO_TAG = "[HERO]"

FAILURE_CATEGORIES = ("grammar", "card_uniqueness", "board_size", "illegal_action")


@dataclass(frozen=True)
class ValidationResult:
    """Verdict on a hand. `valid=True` -> `category`/`reason` are `None`.
    `valid=False` -> `category` is ALWAYS one of `FAILURE_CATEGORIES`."""

    valid: bool
    category: Optional[str] = None
    reason: Optional[str] = None
    detail: str = ""

    def __post_init__(self) -> None:
        if self.valid:
            assert self.category is None and self.reason is None, (
                "a valid ValidationResult carries neither category nor reason"
            )
        else:
            assert self.category in FAILURE_CATEGORIES, f"unknown category: {self.category!r}"
            assert self.reason, "a failure must always carry a precise reason"


def _fail(category: str, reason: str, detail: str) -> ValidationResult:
    return ValidationResult(valid=False, category=category, reason=reason, detail=detail)


_OK = ValidationResult(valid=True)


# ── [BOS] ... [EOS] envelope ─────────────────────────────────────────────────


def _strip_wrapper(tokens: Sequence[str]) -> Tuple[Optional[ValidationResult], List[str]]:
    """Strips `[BOS]` at the head and `[EOS]` (+ everything after it) at the end.

    Returns `(None, body)` if the form is correct, or `(failure, [])` otherwise.
    A sequence without `[EOS]` never finished generating before the context
    was cut — it is a distinct grammar failure (`eos_missing`), not a
    special case to ignore."""
    toks = list(tokens)
    if not toks or toks[0] != BOS_TOKEN:
        return _fail("grammar", "bos_missing", f"the hand does not start with {BOS_TOKEN}"), []
    toks = toks[1:]
    if EOS_TOKEN not in toks:
        return (
            _fail("grammar", "eos_missing", "no [EOS] — generation truncated by the context"),
            [],
        )
    eos_pos = toks.index(EOS_TOKEN)
    if eos_pos != len(toks) - 1:
        return (
            _fail("grammar", "content_after_eos", f"{len(toks) - 1 - eos_pos} token(s) after [EOS]"),
            [],
        )
    return None, toks[:eos_pos]


# ── Action legality (simulation of a betting round closing) ────────────────


def _classify_action(tok: str) -> Optional[str]:
    if tok == "f":
        return "fold"
    if tok == "x":
        return "check"
    if tok == "c":
        return "call"
    if tok == "a":
        # allin — bet OR raise depending on the context (ambiguous by construction,
        # see CORE_ACTIONS in vocab.py): always legal as a bet.
        return "aggressive"
    if tok.startswith("b_"):
        return "bet"
    if tok.startswith("r_"):
        return "raise"
    return None


def _check_betting_round(
    actions: Sequence[str], is_preflop: bool
) -> Tuple[Optional[ValidationResult], bool]:
    """Simulates the closing of a heads-up betting round. Returns
    `(failure_or_None, the_hand_has_folded)`.

    `facing_bet`: must the next player to act answer an open bet
    (call/raise/fold) or can they check? Preflop, TRUE from the start —
    the big blind IS a bet — which forbids any `x` (check) preflop:
    measured on 300,002 real hands (`docs/6-generation.md`),
    zero occurrences, this rule is not an assumption.

    `bb_option_pending`: the "big blind option" — even when the small
    blind merely matches (a simple `c`), the big blind keeps one
    turn before the preflop can close. Only applies to the very
    first answer; any voluntary bet voids it at once.

    A street with NO action at all is legitimate postflop (all-in already
    settled earlier in the hand — a "run-out": verified, 2,532 hands out of
    a sample of 500,000 in `data/train.jsonl` have a flop without a single
    action) — but never preflop, which always requires at least one
    decision before the flop is revealed.
    """
    if not actions:
        if is_preflop:
            return _fail("illegal_action", "empty_preflop", "no action preflop"), False
        return None, False

    facing_bet = is_preflop
    bb_option_pending = is_preflop
    checked_once = False
    closed = False
    folded = False

    for tok in actions:
        if closed:
            return (
                _fail("illegal_action", "action_after_close", f"action {tok!r} after the close"),
                folded,
            )
        kind = _classify_action(tok)
        if kind is None:
            return _fail("grammar", "invalid_action_token", f"unknown action token: {tok!r}"), folded

        if kind == "fold":
            folded = True
            closed = True
        elif kind == "check":
            if facing_bet:
                return (
                    _fail("illegal_action", "check_after_bet", "check while a bet is open"),
                    folded,
                )
            if checked_once:
                closed = True
            else:
                checked_once = True
        elif kind == "call":
            if not facing_bet:
                return (
                    _fail("illegal_action", "call_without_bet", "call with no bet to follow"),
                    folded,
                )
            if bb_option_pending:
                bb_option_pending = False
            else:
                closed = True
        elif kind == "bet":
            if facing_bet:
                return (
                    _fail(
                        "illegal_action", "bet_while_bet_open",
                        "bet (b_*) while a bet is already open — a raise (r_*) was expected",
                    ),
                    folded,
                )
            facing_bet = True
            checked_once = False
            bb_option_pending = False
        elif kind == "raise":
            if not facing_bet:
                return (
                    _fail(
                        "illegal_action", "raise_without_bet",
                        "raise (r_*) with no prior bet — a bet (b_*) was expected",
                    ),
                    folded,
                )
            facing_bet = True
            checked_once = False
            bb_option_pending = False
        else:  # "aggressive" (token 'a')
            facing_bet = True
            checked_once = False
            bb_option_pending = False

    if not closed:
        return (
            _fail("illegal_action", "street_not_closed", "bet/raise never followed by an answer"),
            False,
        )
    return None, folded


# ── Full grammar of a hand ──────────────────────────────────────────────────


def validate_hand(tokens: Sequence[str]) -> ValidationResult:
    """Mechanically checks that a sequence of tokens (`[BOS] ... [EOS]`,
    as produced by generation) respects the CPN grammar. No
    call to a model or to human judgement — only fixed rules
    on the form and sequencing of the tokens (see the module docstring)."""
    wrapper_error, body = _strip_wrapper(tokens)
    if wrapper_error is not None:
        return wrapper_error

    if UNK_TOKEN in body:
        return _fail("grammar", "token_out_of_vocabulary", "[UNK] present in the generated hand")
    if PAD_TOKEN in body:
        return _fail("grammar", "pad_in_body", "[PAD] present before [EOS]")

    pos = 0
    n = len(body)
    seen_cards: set = set()

    def peek() -> Optional[str]:
        return body[pos] if pos < n else None

    def take_single_card(slot: str) -> Optional[ValidationResult]:
        nonlocal pos
        tok = peek()
        if tok is None or tok not in _CARD_SET:
            return _fail("grammar", f"{slot}_missing", f"card expected ({slot}), found {tok!r}")
        if tok in seen_cards:
            return _fail("card_uniqueness", "duplicate_card", f"card {tok} already seen in the hand")
        seen_cards.add(tok)
        pos += 1
        return None

    def take_board_cards(count: int, slot: str) -> Optional[ValidationResult]:
        """GREEDILY consumes all the consecutive card tokens, then
        compares their number with `count` — and not the other way round (stopping as soon as
        `count` is reached): this is what allows a 6-card board to be detected
        as a genuine `board_size` error, rather than letting
        the extra cards pollute the action stream that follows."""
        nonlocal pos
        collected: List[str] = []
        while peek() is not None and peek() in _CARD_SET:
            tok = peek()
            if tok in seen_cards:
                return _fail("card_uniqueness", "duplicate_card", f"card {tok} already seen in the hand")
            seen_cards.add(tok)
            collected.append(tok)
            pos += 1
        if len(collected) != count:
            return _fail(
                "board_size", f"{slot}_size",
                f"{slot}: {len(collected)} card(s), {count} expected",
            )
        return None

    def take_actions() -> List[str]:
        nonlocal pos
        out: List[str] = []
        while True:
            tok = peek()
            if tok is None or tok == SHOWDOWN_TAG or tok in STREET_TAGS:
                return out
            out.append(tok)
            pos += 1

    # 1. Metadata: game type, format, stack depth, table size.
    tok = peek()
    if tok not in GAME_TYPE_TAGS:
        return _fail("grammar", "invalid_game_type", f"expected {GAME_TYPE_TAGS}, found {tok!r}")
    pos += 1
    tok = peek()
    if tok not in GAME_FORMAT_TAGS:
        return _fail("grammar", "invalid_format", f"expected {GAME_FORMAT_TAGS}, found {tok!r}")
    pos += 1
    tok = peek()
    if tok not in _STACK_DEPTH_SET:
        return _fail("grammar", "invalid_depth", f"stack depth expected, found {tok!r}")
    pos += 1
    tok = peek()
    if tok not in _TABLE_SIZE_SET:
        return _fail("grammar", "invalid_table_size", f"table size expected, found {tok!r}")
    pos += 1

    # 2. Hero: [HERO] <position> <card> <card>.
    if peek() != HERO_TAG:
        return _fail("grammar", "hero_missing", f"expected {HERO_TAG!r}, found {peek()!r}")
    pos += 1
    tok = peek()
    if tok not in _POSITION_SET:
        return _fail("grammar", "invalid_position", f"position expected, found {tok!r}")
    pos += 1
    for slot in ("hero_card_1", "hero_card_2"):
        err = take_single_card(slot)
        if err is not None:
            return err

    # 3. Preflop is mandatory.
    if peek() != PREFLOP_TAG:
        return _fail("grammar", "preflop_missing", f"expected {PREFLOP_TAG!r}, found {peek()!r}")
    pos += 1

    preflop_actions = take_actions()
    error, folded = _check_betting_round(preflop_actions, is_preflop=True)
    if error is not None:
        return error

    # 4. Postflop streets, optional but strictly ordered — unless
    # the hand has folded: then we jump straight to [SHOWDOWN].
    if not folded:
        for street_tag, board_count, slot in (
            ("[FLOP]", 3, "flop"),
            ("[TURN]", 1, "turn"),
            ("[RIVER]", 1, "river"),
        ):
            if peek() != street_tag:
                break
            pos += 1
            err = take_board_cards(board_count, slot)
            if err is not None:
                return err
            actions = take_actions()
            error, folded = _check_betting_round(actions, is_preflop=False)
            if error is not None:
                return error
            if folded:
                break

    if peek() in STREET_TAGS:
        reason = "street_after_fold" if folded else "street_out_of_order"
        return _fail("grammar", reason, f"unexpected street {peek()!r}")

    # 5. Showdown + result.
    if peek() != SHOWDOWN_TAG:
        return _fail("grammar", "showdown_missing", f"expected {SHOWDOWN_TAG!r}, found {peek()!r}")
    pos += 1
    tok = peek()
    if tok not in _RESULT_SET:
        return _fail("grammar", "invalid_result", f"result expected, found {tok!r}")
    pos += 1

    if pos != n:
        return _fail("grammar", "extra_tokens", f"{n - pos} extra token(s) after the result")

    return _OK


def validate_ids(ids: Sequence[int]) -> ValidationResult:
    """Like `validate_hand`, but from token ids (what
    `pokerlm/sample.py` generates directly)."""
    tokens = [ID_TO_TOKEN.get(i, UNK_TOKEN) for i in ids]
    return validate_hand(tokens)


# ── Aggregate report on a batch of hands ────────────────────────────────────


@dataclass
class ValidityReport:
    total: int
    valid: int
    by_category: Counter
    by_reason: Counter

    @property
    def invalid(self) -> int:
        return self.total - self.valid

    @property
    def rate(self) -> float:
        return self.valid / self.total if self.total else 0.0


def validate_many(hands: Iterable[Sequence[str]]) -> Tuple[ValidityReport, List[ValidationResult]]:
    """Validates a batch of hands (each a list of `[BOS]...[EOS]` tokens)
    and aggregates the failures by category then by precise reason."""
    results = [validate_hand(h) for h in hands]
    total = len(results)
    valid = sum(1 for r in results if r.valid)
    by_category: Counter = Counter(r.category for r in results if not r.valid)
    by_reason: Counter = Counter((r.category, r.reason) for r in results if not r.valid)
    return ValidityReport(total=total, valid=valid, by_category=by_category, by_reason=by_reason), results


def format_report(report: ValidityReport, title: str = "") -> str:
    """Renders a validity report readable in the console (used by
    `python -m pokerlm sample --validate` and by `docs/6-generation.md`)."""
    lines: List[str] = []
    if title:
        lines.append(title)
    lines.append(f"Valid: {report.valid} / {report.total} ({report.rate:.2%})")
    if report.invalid:
        lines.append("")
        lines.append(f"Breakdown of failures ({report.invalid} in total):")
        by_reason_per_category: Dict[str, List[Tuple[Tuple[str, str], int]]] = {}
        for (category, reason), count in report.by_reason.items():
            by_reason_per_category.setdefault(category, []).append(((category, reason), count))
        for category in FAILURE_CATEGORIES:
            cat_count = report.by_category.get(category, 0)
            if not cat_count:
                continue
            lines.append(f"  {category:<18}: {cat_count:>5}  ({cat_count / report.invalid:.1%})")
            reasons = sorted(by_reason_per_category.get(category, []), key=lambda kv: -kv[1])
            for (_, reason), count in reasons:
                lines.append(f"    - {reason:<28}: {count:>5}")
    return "\n".join(lines)


# ── Correctness of the corpus showdowns (postflop probe) ───────────────────
#
# `validate_hand` above checks the GRAMMAR of a generated hand — never
# whether the declared `[WIN]`/`[LOSE]`/`[SPLIT]` matches the real strength of
# the hands. This second verifier, turned towards the CORPUS (not the generation),
# compares the declared result with what two independent evaluators return.
#
# The mechanism that makes the check possible: each hand of the ACPC corpus
# almost always appears twice in `data/*.jsonl`, one line per
# seat (`seat: 0` and `seat: 1`, same `src`/`hand_id`), each showing
# only its own hole cards. Pairing the two lines by
# `(src, hand_id)` reconstitutes the four hole cards; the board is already
# in each line. Measured on the legacy split's `data/legacy/val.jsonl`: 2,027 hands out of 184,986
# (1.10%) are orphans (the complementary seat exists nowhere in the
# corpus — neither train, val nor test) — an artefact of the ACPC source, not
# a bug of this module. Every group of size != 2 is therefore discarded
# explicitly, never paired by position: a positional access that
# assumes the pair is present would silently pair the next line,
# fabricating wrong hole cards and hence a "corpus that gets the
# winner wrong" entirely fabricated by this verifier.
#
# Only the hands that go to showdown with all FIVE board cards and
# WITHOUT a final fold are verifiable: a `[WIN]` on a fold says nothing about the
# strength of the hands (`is_verifiable_showdown`).


@dataclass(frozen=True)
class ShowdownLine:
    """A line of the corpus (one seat of a hand), reduced to the fields useful
    for showdown correctness. Extracted from the RAW `text` field of a
    `data/*.jsonl` line — NOT the `[BOS]...[EOS]` form that
    `validate_hand` consumes: the corpus stores the source text as it is, without
    an envelope, and with unbucketed bet sizes (`r 3`, not
    `r_3x`) — this module needs to know neither, it only reads
    the fixed tags (HERO, the streets, SHOWDOWN, the result) and the
    card tokens."""

    position: str
    hero_cards: Tuple[str, str]
    board: Tuple[str, ...]
    folded: bool
    result: Optional[str]


def parse_showdown_line(text: str) -> Optional[ShowdownLine]:
    """Extracts a `ShowdownLine` from the `text` field of a `data/*.jsonl` line.
    Returns `None` if the line does not have the minimal expected form (HERO and
    SHOWDOWN present, hero cards recognised) — never an exception:
    this module must be able to sweep millions of lines without a malformed
    line interrupting the sweep."""
    tokens = text.split()
    if HERO_TAG not in tokens or SHOWDOWN_TAG not in tokens:
        return None
    hero_idx = tokens.index(HERO_TAG)
    if hero_idx + 3 >= len(tokens):
        return None
    position = tokens[hero_idx + 1]
    hero_cards = (tokens[hero_idx + 2], tokens[hero_idx + 3])
    if hero_cards[0] not in _CARD_SET or hero_cards[1] not in _CARD_SET:
        return None

    board: List[str] = []
    for street_tag in STREET_TAGS:
        if street_tag not in tokens:
            continue
        i = tokens.index(street_tag)
        j = i + 1
        while j < len(tokens) and tokens[j] in _CARD_SET:
            board.append(tokens[j])
            j += 1

    sd_idx = tokens.index(SHOWDOWN_TAG)
    folded = sd_idx > 0 and tokens[sd_idx - 1] == "f"
    result = tokens[sd_idx + 1] if sd_idx + 1 < len(tokens) else None
    if result not in _RESULT_SET:
        result = None

    return ShowdownLine(
        position=position,
        hero_cards=hero_cards,
        board=tuple(board),
        folded=folded,
        result=result,
    )


def is_verifiable_showdown(line: ShowdownLine) -> bool:
    """A hand is verifiable only if it goes to showdown with all FIVE
    board cards and WITHOUT a final fold: a hand won on a fold declares
    a `[WIN]` that says nothing about the strength of the hands — including it would produce
    a massive and false error rate."""
    return not line.folded and len(line.board) == 5 and line.result in _RESULT_SET


def _strip_hero_and_result(text: str) -> Optional[List[str]]:
    """The tokens of a line, EXCLUDING the `[HERO] <pos> <c1> <c2>` segment and the
    final result — what must be identical between the two seats of the
    same hand (same actions, same board cards). Used to check
    the pairing before trusting it, never to assume it."""
    tokens = text.split()
    if HERO_TAG not in tokens:
        return None
    hero_idx = tokens.index(HERO_TAG)
    if hero_idx + 3 >= len(tokens):
        return None
    stripped = tokens[:hero_idx] + tokens[hero_idx + 4 :]
    if stripped and stripped[-1] in _RESULT_SET:
        stripped = stripped[:-1]
    return stripped


def _results_complementary(result_a: Optional[str], result_b: Optional[str]) -> bool:
    if result_a is None or result_b is None:
        return False
    if result_a == "[SPLIT]" and result_b == "[SPLIT]":
        return True
    return {result_a, result_b} == {"[WIN]", "[LOSE]"}


def _pairing_is_consistent(
    text_a: str, text_b: str, line_a: ShowdownLine, line_b: ShowdownLine
) -> bool:
    """Checks the pairing of two lines already grouped by `(src,
    hand_id)` — same actions, same board cards, complementary
    results — before trusting them to reconstitute the
    four hole cards. See the section docstring above: a false
    pairing would fabricate wrong hole cards."""
    stripped_a = _strip_hero_and_result(text_a)
    stripped_b = _strip_hero_and_result(text_b)
    if stripped_a is None or stripped_b is None or stripped_a != stripped_b:
        return False
    if line_a.board != line_b.board:
        return False
    return _results_complementary(line_a.result, line_b.result)


@dataclass
class ShowdownDiscardCounts:
    """Count of discarded hands, by precise reason — never a silent
    loss (see the repository rule on closed vocabulary: each value
    off the nominal path is counted, never absorbed)."""

    total_lines: int = 0
    orphan_lines: int = 0
    parse_failed_pairs: int = 0
    inconsistent_pairs: int = 0
    fold_or_incomplete_board: int = 0


@dataclass
class ShowdownDivergence:
    """A hand where the two evaluators — or the corpus against the
    evaluators — do not agree. Enough information to settle it
    by hand, by the rules of poker."""

    src: str
    hand_id: str
    hero_a: Tuple[str, str]
    hero_b: Tuple[str, str]
    board: Tuple[str, ...]
    corpus_result_a: str
    py_winner: str
    c_winner: Optional[str]


@dataclass
class ShowdownCheckReport:
    discards: ShowdownDiscardCounts
    examined: int = 0
    evaluator_divergences: int = 0
    corpus_divergences: int = 0
    corpus_splits_total: int = 0
    corpus_splits_confirmed: int = 0
    evaluator_divergence_examples: List[ShowdownDivergence] = field(default_factory=list)
    corpus_divergence_examples: List[ShowdownDivergence] = field(default_factory=list)
    c_evaluator_used: bool = False


def _winner_label(code: int) -> str:
    return {0: "a", 1: "b", -1: "split"}[code]


def verify_corpus_showdowns(
    path: Path,
    max_lines: int = 0,
    require_c_evaluator: bool = True,
    max_examples: int = 20,
) -> ShowdownCheckReport:
    """The showdown-correctness verifier. Walks through `path`
    (a `data/*.jsonl` file), reconstitutes each verifiable hand by
    `(src, hand_id)` pairing, and has TWO independent evaluators
    rule — `pokerlm.equity.eval7` (Python, the benchmark already proven
    against `eval7_reference`) and `pokerlm.eval7_c` (C) — on each
    showdown. Three figures come out of it:

    1. divergences BETWEEN the two evaluators — must be 0, it is the
       instrument check: if the two independent evaluators do not
       agree with each other, no conclusion about the corpus is
       reliable;
    2. corpus vs evaluators divergences — this is the measurement itself;
    3. `[SPLIT]` declared by the corpus and confirmed by the evaluators —
       the case where an approximate evaluator would give itself away.

    `require_c_evaluator=True` (the default) RAISES if `pokerlm.eval7_c` is
    not available: a tool that is going to accuse the corpus of declaring a
    wrong winner must not certify itself with a single evaluator.
    `require_c_evaluator=False` allows a degraded check, but
    explicitly — never silently."""
    from . import eval7_c as _eval7_c_module
    from .equity import card_index, eval7 as eval7_py

    c_available = _eval7_c_module.is_available()
    if require_c_evaluator and not c_available:
        raise RuntimeError(
            f"{_eval7_c_module.library_path()} missing or not loadable — "
            "run `make -C eval libpokereval.so` (or set POKER_EVAL_DIR) "
            "(or pass require_c_evaluator=False for a degraded check, "
            "explicitly: a single evaluator is not enough to certify itself)."
        )

    groups: Dict[Tuple[str, str], List[dict]] = {}
    total_lines = 0
    with path.open(encoding="utf-8") as fh:
        for raw_line in fh:
            total_lines += 1
            record = json.loads(raw_line)
            key = (record["src"], record["hand_id"])
            groups.setdefault(key, []).append(record)
            if max_lines and total_lines >= max_lines:
                break

    discards = ShowdownDiscardCounts(total_lines=total_lines)

    keys: List[Tuple[str, str]] = []
    hero_a_ranks: List[List[int]] = []
    hero_b_ranks: List[List[int]] = []
    corpus_winner_list: List[int] = []
    hero_a_cards_list: List[Tuple[str, str]] = []
    hero_b_cards_list: List[Tuple[str, str]] = []
    board_list: List[Tuple[str, ...]] = []
    corpus_result_a_list: List[str] = []

    for key, records in groups.items():
        if len(records) != 2:
            discards.orphan_lines += len(records)
            continue
        text_a, text_b = records[0]["text"], records[1]["text"]
        line_a = parse_showdown_line(text_a)
        line_b = parse_showdown_line(text_b)
        if line_a is None or line_b is None:
            discards.parse_failed_pairs += 1
            continue
        if not _pairing_is_consistent(text_a, text_b, line_a, line_b):
            discards.inconsistent_pairs += 1
            continue
        if not (is_verifiable_showdown(line_a) and is_verifiable_showdown(line_b)):
            discards.fold_or_incomplete_board += 1
            continue

        board = line_a.board  # == line_b.board, checked by _pairing_is_consistent
        hero_a_ranks.append([card_index(c) for c in line_a.hero_cards] + [card_index(c) for c in board])
        hero_b_ranks.append([card_index(c) for c in line_b.hero_cards] + [card_index(c) for c in board])
        corpus_winner_list.append(
            0 if line_a.result == "[WIN]" else (1 if line_a.result == "[LOSE]" else -1)
        )
        keys.append(key)
        hero_a_cards_list.append(line_a.hero_cards)
        hero_b_cards_list.append(line_b.hero_cards)
        board_list.append(board)
        corpus_result_a_list.append(line_a.result)  # type: ignore[arg-type]

    examined = len(hero_a_ranks)
    report = ShowdownCheckReport(discards=discards, examined=examined, c_evaluator_used=c_available)

    if examined:
        hero_a_arr = np.asarray(hero_a_ranks, dtype=np.int64)
        hero_b_arr = np.asarray(hero_b_ranks, dtype=np.int64)
        score_a_py = eval7_py(hero_a_arr)
        score_b_py = eval7_py(hero_b_arr)
        py_winner = np.where(score_a_py > score_b_py, 0, np.where(score_a_py < score_b_py, 1, -1))

        c_winner: Optional[np.ndarray] = None
        if c_available:
            combined = np.concatenate([hero_a_arr, hero_b_arr], axis=0).astype(np.uint8)
            classes = _eval7_c_module.eval7_c(combined)
            class_a_c = classes[:examined]
            class_b_c = classes[examined:]
            # INVERTED sense on the C side: SMALLER = better hand (see eval7_c.py).
            c_winner = np.where(class_a_c < class_b_c, 0, np.where(class_a_c > class_b_c, 1, -1))
            mismatch = py_winner != c_winner
            report.evaluator_divergences = int(np.count_nonzero(mismatch))
            for idx in np.nonzero(mismatch)[0][:max_examples]:
                idx = int(idx)
                report.evaluator_divergence_examples.append(
                    ShowdownDivergence(
                        src=keys[idx][0],
                        hand_id=keys[idx][1],
                        hero_a=hero_a_cards_list[idx],
                        hero_b=hero_b_cards_list[idx],
                        board=board_list[idx],
                        corpus_result_a=corpus_result_a_list[idx],
                        py_winner=_winner_label(int(py_winner[idx])),
                        c_winner=_winner_label(int(c_winner[idx])),
                    )
                )

        corpus_winner_arr = np.asarray(corpus_winner_list, dtype=np.int64)
        corpus_mismatch = corpus_winner_arr != py_winner
        report.corpus_divergences = int(np.count_nonzero(corpus_mismatch))
        for idx in np.nonzero(corpus_mismatch)[0][:max_examples]:
            idx = int(idx)
            report.corpus_divergence_examples.append(
                ShowdownDivergence(
                    src=keys[idx][0],
                    hand_id=keys[idx][1],
                    hero_a=hero_a_cards_list[idx],
                    hero_b=hero_b_cards_list[idx],
                    board=board_list[idx],
                    corpus_result_a=corpus_result_a_list[idx],
                    py_winner=_winner_label(int(py_winner[idx])),
                    c_winner=_winner_label(int(c_winner[idx])) if c_winner is not None else None,
                )
            )

        report.corpus_splits_total = int(np.count_nonzero(corpus_winner_arr == -1))
        report.corpus_splits_confirmed = int(
            np.count_nonzero((corpus_winner_arr == -1) & (py_winner == -1))
        )

    return report


def format_showdown_report(report: ShowdownCheckReport, title: str = "") -> str:
    """Renders the showdown-correctness report readable in the console (used
    by `python -m pokerlm showdowns`)."""
    d = report.discards
    lines: List[str] = []
    if title:
        lines.append(title)
    lines.append(f"Lines read                                         : {d.total_lines}")
    lines.append(f"  orphans (group (src, hand_id) != 2 lines)        : {d.orphan_lines}")
    if d.parse_failed_pairs:
        lines.append(f"  unreadable pairs (parse failed)                  : {d.parse_failed_pairs}")
    if d.inconsistent_pairs:
        lines.append(f"  pairs with inconsistent pairing                  : {d.inconsistent_pairs}")
    lines.append(f"  pairs discarded (final fold or board != 5 cards) : {d.fold_or_incomplete_board}")
    lines.append(f"Hands examined (verifiable showdown)               : {report.examined}")
    lines.append("")
    lines.append(
        "1. Divergences BETWEEN evaluators (Python vs C)    : "
        f"{report.evaluator_divergences}"
        + ("" if report.c_evaluator_used else "  (C evaluator unavailable — degraded check)")
    )
    rate = report.corpus_divergences / report.examined * 100 if report.examined else 0.0
    lines.append(
        f"2. Divergences corpus vs evaluators                : "
        f"{report.corpus_divergences} / {report.examined} ({rate:.4f}%)"
    )
    lines.append(
        f"3. [SPLIT] declared by the corpus                  : {report.corpus_splits_total}, "
        f"confirmed by the evaluators: {report.corpus_splits_confirmed}"
    )
    if report.corpus_divergence_examples:
        lines.append("")
        lines.append(
            f"Examples of corpus/evaluators divergence "
            f"({len(report.corpus_divergence_examples)} shown):"
        )
        for ex in report.corpus_divergence_examples:
            lines.append(
                f"  {ex.src} #{ex.hand_id}: hero_a={''.join(ex.hero_a)} "
                f"hero_b={''.join(ex.hero_b)} board={' '.join(ex.board)} "
                f"corpus(a)={ex.corpus_result_a}  evaluators -> py={ex.py_winner} c={ex.c_winner}"
            )
    if report.evaluator_divergence_examples:
        lines.append("")
        lines.append(
            f"Examples of divergence BETWEEN evaluators "
            f"({len(report.evaluator_divergence_examples)} shown):"
        )
        for ex in report.evaluator_divergence_examples:
            lines.append(
                f"  {ex.src} #{ex.hand_id}: hero_a={''.join(ex.hero_a)} "
                f"hero_b={''.join(ex.hero_b)} board={' '.join(ex.board)} "
                f"py={ex.py_winner} c={ex.c_winner}"
            )
    return "\n".join(lines)


def add_showdowns_arguments(parser) -> None:
    """Options of `python -m pokerlm showdowns` (declared here, as for
    the other subcommands, to keep `__main__.py` thin)."""
    parser.add_argument(
        "--data-path",
        type=str,
        default=str(DEFAULT_TRAIN_PATH),
        help="corpus to verify (default: data/train.jsonl — NOT val.jsonl, "
        "which only provides 55,240 qualifying showdowns, below any threshold of "
        "100,000 hands)",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=0,
        help="caps the number of lines read (0 = the whole file)",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=20,
        help="number of divergent examples detailed in the report",
    )
    parser.add_argument(
        "--no-c-evaluator",
        dest="require_c_evaluator",
        action="store_false",
        help="allows a degraded check without the C evaluator (not recommended "
        "— a verifier with a single evaluator does not certify itself)",
    )


def run_showdowns(args) -> int:
    """`python -m pokerlm showdowns` subcommand."""
    path = Path(args.data_path)
    if not path.exists():
        print(f"corpus missing: {path}", file=sys.stderr)
        return 1
    try:
        report = verify_corpus_showdowns(
            path,
            max_lines=args.max_lines,
            require_c_evaluator=args.require_c_evaluator,
            max_examples=args.max_examples,
        )
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    try:
        shown = path.resolve().relative_to(REPO_ROOT)  # output replayable from one clone to another
    except ValueError:
        shown = path
    print(format_showdown_report(report, title=f"Showdown correctness — {shown}"))
    return 0


__all__ = [
    "FAILURE_CATEGORIES",
    "ValidationResult",
    "ValidityReport",
    "validate_hand",
    "validate_ids",
    "validate_many",
    "format_report",
    "ShowdownLine",
    "parse_showdown_line",
    "is_verifiable_showdown",
    "ShowdownDiscardCounts",
    "ShowdownDivergence",
    "ShowdownCheckReport",
    "verify_corpus_showdowns",
    "format_showdown_report",
    "add_showdowns_arguments",
    "run_showdowns",
]
