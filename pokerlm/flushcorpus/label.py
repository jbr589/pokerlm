"""The **ground-truth** labelling of the "flush" corpus — pure except for the
`ctypes` call to the C evaluator (`pokerlm.eval7_c`).

Non-negotiable principle of this module: **the model that proposes never
writes its own judge; ground truth comes from the independent C evaluator.**
DeepSeek proposes cards (`generate.py`); it is this module, and
only this module, that decides the truth:

- `compute_class_7462()` — the class 1..7462 (1 = best) returned by the
  independent C evaluator, completing the board by enumeration when
  the street is earlier than the river;
- `category_from_class()` — the category (flush / straight / three of a kind / …),
  derived by **computation** (cumulative sum of a count table per
  category) rather than hard-coded;
- `color_taxonomy()` — the suit taxonomy of the flush corpus
  (`flush_made`/`flush_draw`/`backdoor`/`none`), computed in Python by
  simply counting suits over the cards seen — **no ctypes here**,
  it is a property of the cards, not of the 7462 ranking;
- `label_situation()` — assembles the three, and **refuses to run** if
  `pokerlm.eval7_c.is_available()` is false rather than silently falling back
  on `pokerlm.equity.eval7` (the corpus would lose its second
  independent evaluator — see `pokerlm/eval7_c.py`).
"""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .. import eval7_c
from ..equity import card_index
from .schema import Situation, validate_situation

# EXACT error message — a caller (or a test) that greps this message must
# find it word for word.
UNAVAILABLE_MESSAGE = "run `make -C eval libpokereval.so`"


def require_eval7_c_available() -> None:
    """Raises `RuntimeError(UNAVAILABLE_MESSAGE)` if the C evaluator is not
    available. Never a silent fallback on `pokerlm.equity.eval7`: that
    would lose the second independent evaluator that gives the corpus its
    value."""
    if not eval7_c.is_available():
        raise RuntimeError(UNAVAILABLE_MESSAGE)


# ── Category, derived by computation ────────────────────────────────────────
#
# Number of equivalence classes per category, in the official
# Cactus Kev order (best to worst) — a published table, mechanically re-checked
# by `pokereval census` (in `eval/`, see its README, table
# "category | hands | classes", total 7,462). The class bounds are NOT
# hard-coded: `_category_boundaries()` derives them by cumulative sum of THIS
# table, and `tests/test_flushcorpus_label.py` checks the total and known
# tipping points — should the table below ever be miscopied, a total other
# than 7,462 would give it away. The names below stay in French, verbatim: recorded values.
_CATEGORY_CLASS_COUNTS: Tuple[Tuple[str, int], ...] = (
    ("quinte flush", 10),
    ("carré", 156),
    ("full", 156),
    ("couleur", 1277),
    ("quinte", 10),
    ("brelan", 858),
    ("deux paires", 858),
    ("paire", 2860),
    ("hauteur", 1277),
)

TOTAL_CLASSES: int = sum(count for _, count in _CATEGORY_CLASS_COUNTS)


def _category_boundaries() -> Tuple[Tuple[str, int, int], ...]:
    """`(name, min_bound, max_bound)` inclusive, in classes 1..7462, derived
    by cumulative sum of `_CATEGORY_CLASS_COUNTS` — never hard-coded."""
    boundaries: List[Tuple[str, int, int]] = []
    lo = 1
    for name, count in _CATEGORY_CLASS_COUNTS:
        hi = lo + count - 1
        boundaries.append((name, lo, hi))
        lo = hi + 1
    return tuple(boundaries)


CATEGORY_BOUNDARIES: Tuple[Tuple[str, int, int], ...] = _category_boundaries()


def category_from_class(class_value: int) -> str:
    """Category name for a class 1..7462 (1 = best). Raises
    `ValueError` out of bounds — never an invented category (closed
    vocabulary, see `CATEGORY_BOUNDARIES`)."""
    for name, lo, hi in CATEGORY_BOUNDARIES:
        if lo <= class_value <= hi:
            return name
    raise ValueError(f"class out of bounds 1..{TOTAL_CLASSES}: {class_value!r}")


# ── Suit taxonomy, computed in Python from the cards ────────────────────────


def color_taxonomy(hero: Sequence[str], board: Sequence[str]) -> str:
    """`flush_made` (5+ cards of the same suit in play) / `flush_draw` (4)
    / `backdoor` (3) / `none` (≤ 2) — simple suit counting over the
    cards SEEN (hero + board as is, without completion). No ctypes here:
    it is a direct property of the suit characters of the cards."""
    suits = [card[1] for card in list(hero) + list(board) if isinstance(card, str) and len(card) == 2]
    counts = Counter(suits)
    best = max(counts.values(), default=0)
    if best >= 5:
        return "flush_made"
    if best == 4:
        return "flush_draw"
    if best == 3:
        return "backdoor"
    return "none"


def intent_matches_taxonomy(intent: str, taxonomy: str) -> bool:
    """The disagreement (generator vs suit truth) — pure, a comparison.
    Separate from `label_situation()` to stay testable and usable WITHOUT
    the C evaluator: the suit taxonomy never depends on `ctypes`."""
    return intent == taxonomy


# ── Class 7462, with board completion if needed ─────────────────────────────

# Beyond this number of possible completions, we would sample rather than
# enumerate exhaustively — never reached in this corpus (flop: 990
# completions at most), kept as a safety net for a future use with more
# missing cards.
_MAX_EXHAUSTIVE_COMPLETIONS = 2000


def _remaining_deck(used_indices: Sequence[int]) -> List[int]:
    used = set(int(i) for i in used_indices)
    return [c for c in range(52) if c not in used]


def compute_class_7462(
    hero: Sequence[str],
    board: Sequence[str],
    *,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Class 1..7462 (1 = best) returned by the C evaluator on `hero` +
    `board`.

    - **river** (5 board cards, 7 known cards): direct call, no
      completion.
    - **turn** (4 cards, 6 known): the 46 cards left in the deck
      are enumerated **exhaustively** as the candidate river; the
      **best reachable class** is returned (the minimum — 1 is the best).
    - **flop** (3 cards, 5 known): the C(45,2) = 990 remaining
      turn+river completions are enumerated **exhaustively** (documented:
      beyond `_MAX_EXHAUSTIVE_COMPLETIONS`, never the case here, a random
      sample of that size would be drawn via `rng` rather than
      getting stuck on an enumeration that would explode).

    Returning the BEST reachable class (never an average) is what
    makes it possible to check that a `flush_draw` CAN become a flush (or
    better) and that a `none` structurally cannot do better than what
    its cards already allow.

    Raises `RuntimeError` (message `UNAVAILABLE_MESSAGE`) if the C evaluator
    is not available — never a fallback on `pokerlm.equity.eval7`.
    """
    require_eval7_c_available()

    known = [card_index(c) for c in list(hero) + list(board)]
    n_missing = 7 - len(known)
    if n_missing < 0:
        raise ValueError(f"too many known cards ({len(known)}), 7 at most expected")
    if n_missing == 0:
        cards = np.array([known], dtype=np.uint8)
        return int(eval7_c.eval7_c(cards)[0])

    deck = _remaining_deck(known)
    combos = list(itertools.combinations(deck, n_missing))
    if len(combos) > _MAX_EXHAUSTIVE_COMPLETIONS:
        rng = rng or np.random.default_rng(0)
        chosen = rng.choice(len(combos), size=_MAX_EXHAUSTIVE_COMPLETIONS, replace=False)
        combos = [combos[i] for i in chosen.tolist()]

    rows = np.array([known + list(combo) for combo in combos], dtype=np.uint8)
    classes = eval7_c.eval7_c(rows)
    return int(classes.min())


# ── Assembly ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class LabeledSituation:
    """A situation, labelled by the truth — never by the LLM."""

    situation: Situation
    class_7462: int
    category: str
    taxonomy: str
    intent_matches_truth: bool


def label_situation(situation: Situation) -> LabeledSituation:
    """Labels `situation` with the truth (C evaluator + suit
    counting). Raises `RuntimeError` if the C evaluator is unavailable, and
    `ValueError` if `situation` does not pass `validate_situation()` — an
    invalid situation has no truth to compute."""
    require_eval7_c_available()

    errors = validate_situation(situation)
    if errors:
        raise ValueError(f"invalid situation, rejected: {'; '.join(errors)}")

    class_value = compute_class_7462(situation.hero, situation.board)
    category = category_from_class(class_value)
    taxonomy = color_taxonomy(situation.hero, situation.board)

    return LabeledSituation(
        situation=situation,
        class_7462=class_value,
        category=category,
        taxonomy=taxonomy,
        intent_matches_truth=intent_matches_taxonomy(situation.intent, taxonomy),
    )


__all__ = [
    "UNAVAILABLE_MESSAGE",
    "require_eval7_c_available",
    "TOTAL_CLASSES",
    "CATEGORY_BOUNDARIES",
    "category_from_class",
    "color_taxonomy",
    "intent_matches_taxonomy",
    "compute_class_7462",
    "LabeledSituation",
    "label_situation",
]
