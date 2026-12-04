"""The **benchmark**: the real strength of a preflop hand, computed from the
rules of poker — which the model itself has never been given.

This module is **never** used by the model: neither for training nor for
inference. It exists only to measure what the model has learned (`pokerlm.eval`), where an
external reference is needed against which to compare the learned behaviour. This is the rule of the game
for an honest bench: the measuring instrument must owe nothing to the object
measured.

Choice of the reference — **raw equity against a random hand**
----------------------------------------------------------------
Two references were possible:

* a published ranking (Sklansky-Chubukov, "hand rankings" tables) —
  rejected: it would be a **memorised** table, unverifiable in the repository, and
  calibrated for a specific decision (all-in/fold at shallow depth) which is
  not the corpus's;
* the hand's **equity** against an opposing hand drawn uniformly, full
  5-card board — chosen: it is **computed** here, from the rules,
  and it is the right notion for the situation probed. The corpus is
  200 BB heads-up where the SB opens in ~56% of cases and the BB defends wide:
  the opposing range there is close to random, so "hand strength" and
  "equity against random" are indeed the same quantity in this spot.

The equity is estimated by seeded Monte Carlo (`hand_equities()`), over the 169
distinct preflop hands (13 pairs, 78 suited, 78 offsuit).

Contents
--------
* `eval7()` — vectorised 7-card evaluator (numpy), returns a comparable
  integer: larger = better hand.
* `eval7_reference()` — slow, obvious evaluator, enumerating the 21
  5-card subsets. It has a single role: to **prove** the fast one
  (`tests/test_eval.py` compares the two on thousands of randomly drawn
  hands). A wrong evaluator would make a wrong benchmark, hence a wrong verdict.
* `hand_equities()` — equity of the 169 hands against a random hand.
* `equity_vs_board()` — the same equity **with a partially fixed board** (flop,
  or flop + turn, given). It is the benchmark for *postflop* experimental designs:
  it alone can tell, without invoking poker intuition, which of the
  four cells of a 2×2 design is the strong cell.
* `straight_structure()` — a hand's straight structure (made / outs),
  computed from the rules. It *mechanically* validates that one cell carries a
  straight draw and that the crossed cell has nothing.
"""

from __future__ import annotations

import itertools
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

# ── Card encoding ───────────────────────────────────────────────────────────
# A card = rank * 4 + suit, with rank 0 = '2' … 12 = 'A'. The order of the
# suits does not matter (no suit beats another in poker);
# it only has to be stable.

RANK_CHARS = "23456789TJQKA"
SUIT_CHARS = "cdhs"

RANK_TO_INDEX = {c: i for i, c in enumerate(RANK_CHARS)}
SUIT_TO_INDEX = {c: i for i, c in enumerate(SUIT_CHARS)}

# Unused list (it only appears in `__all__`). The live table of the
# recorded `category` field is `label.py::_CATEGORY_CLASS_COUNTS`, which is
# frozen verbatim (its French keys appear in the recorded data) — do not
# derive anything from this list.
CATEGORY_NAMES = [
    "high card",
    "pair",
    "two pair",
    "three of a kind",
    "straight",
    "flush",
    "full house",
    "four of a kind",
    "straight flush",
]


def card_index(card: str) -> int:
    """'Ah' -> index 0..51. The format is that of the vocabulary (`vocab.CARDS`)."""
    if len(card) != 2 or card[0] not in RANK_TO_INDEX or card[1] not in SUIT_TO_INDEX:
        raise ValueError(f"invalid card: {card!r} (expected e.g. 'Ah', 'Td')")
    return RANK_TO_INDEX[card[0]] * 4 + SUIT_TO_INDEX[card[1]]


def card_name(index: int) -> str:
    return f"{RANK_CHARS[index // 4]}{SUIT_CHARS[index % 4]}"


# ── Vectorised 7-card evaluator ─────────────────────────────────────────────

# Number of "pattern" then "kicker" components kept per category.
# Zero-padding beyond that: two hands of the same category have the same number
# of significant components, so the comparison is never distorted by the
# padding (this is the classic trap: two identical full houses wrongly
# separated by a card that does not count).
_N_PRIMARY = np.array([0, 1, 2, 1, 0, 0, 2, 1, 0], dtype=np.int64)
_N_KICKER = np.array([5, 3, 1, 2, 0, 0, 0, 1, 0], dtype=np.int64)

_RANK_RANGE = np.arange(13, dtype=np.int64)


def _counts(values: np.ndarray, n_values: int) -> np.ndarray:
    """Counts the occurrences of each value, row by row. `values` is
    `(N, k)` integers in `[0, n_values)`; returns `(N, n_values)`."""
    n_rows = values.shape[0]
    flat = (np.arange(n_rows, dtype=np.int64)[:, None] * n_values + values).ravel()
    return np.bincount(flat, minlength=n_rows * n_values).reshape(n_rows, n_values)


def _best_straight(presence: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """From a boolean rank presence `(N, 13)`, returns
    `(exists, highest_rank)` of the best straight. The Ace counts as a
    low card for the wheel (A-2-3-4-5), returned with a high rank of 5."""
    # Column 0 = low Ace, columns 1..13 = ranks '2'..'A'.
    padded = np.concatenate([presence[:, 12:13], presence], axis=1)
    exists = np.zeros(presence.shape[0], dtype=bool)
    high = np.zeros(presence.shape[0], dtype=np.int64)
    for i in range(4, 14):  # sliding window of 5, from the lowest to the highest
        window = padded[:, i - 4 : i + 1].all(axis=1)
        exists |= window
        high = np.where(window, i - 1, high)  # i-1 = rank index (0='2')
    return exists, high


def _top_ranks(key: np.ndarray) -> np.ndarray:
    """Rank indices sorted by decreasing `key`, ties broken by highest
    rank first. `key` is `(N, 13)`."""
    return np.argsort(-(key.astype(np.int64) * 16 + _RANK_RANGE), axis=1, kind="stable")


def eval7(cards: np.ndarray) -> np.ndarray:
    """Evaluates 7-card hands. `cards` is `(N, 7)` of indices 0..51.

    Returns `(N,)` integers: `score_a > score_b` <=> hand a beats hand b,
    equality <=> split pot. The value has no absolute meaning, only the order
    matters (it encodes `category` then up to 5 ranks in base 13).
    """
    cards = np.asarray(cards, dtype=np.int64)
    if cards.ndim != 2 or cards.shape[1] != 7:
        raise ValueError(f"expected (N, 7), got {cards.shape}")
    n_rows = cards.shape[0]

    ranks = cards // 4
    suits = cards % 4

    rank_count = _counts(ranks, 13)                       # (N, 13)
    suit_count = _counts(suits, 4)                        # (N, 4)
    presence = rank_count > 0

    # Ranks present in each suit: (N, 4, 13).
    by_suit = _counts(suits * 13 + ranks, 52).reshape(n_rows, 4, 13) > 0

    flush_suit = suit_count.argmax(axis=1)
    has_flush = suit_count.max(axis=1) >= 5
    flush_presence = by_suit[np.arange(n_rows), flush_suit]      # (N, 13)

    straight_exists, straight_high = _best_straight(presence)
    sf_exists, sf_high = _best_straight(flush_presence)
    sf_exists = sf_exists & has_flush

    count_sorted = np.sort(rank_count, axis=1)[:, ::-1]
    c1, c2 = count_sorted[:, 0], count_sorted[:, 1]

    category = np.zeros(n_rows, dtype=np.int64)
    category = np.where(c1 == 2, 1, category)
    category = np.where((c1 == 2) & (c2 == 2), 2, category)
    category = np.where(c1 == 3, 3, category)
    category = np.where(straight_exists, 4, category)
    category = np.where(has_flush, 5, category)
    category = np.where((c1 == 3) & (c2 >= 2), 6, category)
    category = np.where(c1 == 4, 7, category)
    category = np.where(sf_exists, 8, category)

    n_primary = _N_PRIMARY[category]
    n_kicker = _N_KICKER[category]

    # "Pattern" order: by decreasing number of occurrences, then rank.
    primary_order = _top_ranks(rank_count)

    # Kickers: ranks present *outside* the pattern ranks, by decreasing rank.
    remaining = presence.copy()
    for i in range(int(_N_PRIMARY.max())):
        rows = np.nonzero(i < n_primary)[0]
        remaining[rows, primary_order[rows, i]] = False
    kicker_order = _top_ranks(remaining.astype(np.int64))

    value = np.zeros((n_rows, 5), dtype=np.int64)
    n_total = n_primary + n_kicker
    for i in range(5):
        primary_value = primary_order[:, i] if i < primary_order.shape[1] else 0
        kicker_index = np.clip(i - n_primary, 0, 12)
        kicker_value = np.take_along_axis(kicker_order, kicker_index[:, None], axis=1)[:, 0]
        value[:, i] = np.where(
            i < n_primary, primary_value, np.where(i < n_total, kicker_value, 0)
        )

    # Straight / flush / straight flush: the value does not come from the counts.
    flush_top = _top_ranks(flush_presence.astype(np.int64))[:, :5]
    is_flush = category == 5
    value = np.where(is_flush[:, None], flush_top, value)

    straight_like = (category == 4) | (category == 8)
    straight_value = np.zeros((n_rows, 5), dtype=np.int64)
    straight_value[:, 0] = np.where(category == 8, sf_high, straight_high)
    value = np.where(straight_like[:, None], straight_value, value)

    score = category
    for i in range(5):
        score = score * 13 + value[:, i]
    return score


# ── Reference evaluator (slow, obvious) ─────────────────────────────────────


def _score5_reference(cards: Sequence[int]) -> tuple:
    """Score of a 5-card hand, written to be read and believed, not to be fast.
    Returns a comparable tuple `(category, ranks…)`."""
    ranks = sorted((c // 4 for c in cards), reverse=True)
    suits = [c % 4 for c in cards]
    flush = len(set(suits)) == 1

    distinct = sorted(set(ranks), reverse=True)
    straight_high = None
    if len(distinct) == 5:
        if distinct[0] - distinct[4] == 4:
            straight_high = distinct[0]
        elif distinct == [12, 3, 2, 1, 0]:  # A-5-4-3-2 (the wheel)
            straight_high = 3

    counts: Dict[int, int] = {}
    for r in ranks:
        counts[r] = counts.get(r, 0) + 1
    # Groups sorted by decreasing (occurrences, rank).
    groups = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    shape = [n for _, n in groups]
    figures = [r for r, _ in groups]

    if flush and straight_high is not None:
        return (8, straight_high)
    if shape[0] == 4:
        return (7, figures[0], figures[1])
    if shape[0] == 3 and shape[1] == 2:
        return (6, figures[0], figures[1])
    if flush:
        return (5, *ranks)
    if straight_high is not None:
        return (4, straight_high)
    if shape[0] == 3:
        return (3, figures[0], *sorted(figures[1:], reverse=True))
    if shape[0] == 2 and shape[1] == 2:
        return (2, figures[0], figures[1], figures[2])
    if shape[0] == 2:
        return (1, figures[0], *sorted(figures[1:], reverse=True))
    return (0, *ranks)


def eval7_reference(cards: Sequence[int]) -> tuple:
    """Best 5-card hand among the 21 subsets of the 7."""
    return max(_score5_reference(combo) for combo in itertools.combinations(cards, 5))


# ── The 169 preflop hands ───────────────────────────────────────────────────


def canonical_hands() -> List[str]:
    """The 169 distinct preflop hands, written 'AA', 'AKs', 'AKo' — highest
    rank first. 13 pairs + 78 suited + 78 offsuit."""
    hands: List[str] = []
    for i in range(12, -1, -1):
        for j in range(12, -1, -1):
            hi, lo = max(i, j), min(i, j)
            if i == j:
                hand = f"{RANK_CHARS[i]}{RANK_CHARS[i]}"
            elif i > j:
                hand = f"{RANK_CHARS[hi]}{RANK_CHARS[lo]}s"
            else:
                hand = f"{RANK_CHARS[hi]}{RANK_CHARS[lo]}o"
            if hand not in hands:
                hands.append(hand)
    return hands


def hand_combos(hand: str) -> List[Tuple[int, int]]:
    """All the concrete card combinations of a canonical hand.
    Pair -> 6 combinations, suited -> 4, offsuit -> 12."""
    hi = RANK_TO_INDEX[hand[0]]
    lo = RANK_TO_INDEX[hand[1]]
    combos: List[Tuple[int, int]] = []
    if hi == lo:
        for s1, s2 in itertools.combinations(range(4), 2):
            combos.append((hi * 4 + s1, lo * 4 + s2))
    elif hand.endswith("s"):
        for s in range(4):
            combos.append((hi * 4 + s, lo * 4 + s))
    else:
        for s1 in range(4):
            for s2 in range(4):
                if s1 != s2:
                    combos.append((hi * 4 + s1, lo * 4 + s2))
    return combos


def canonical_hand_of(card_a: str, card_b: str) -> str:
    """'Ah', '5d' -> 'A5o'. Inverse of `hand_combos`, independent of the order."""
    ra, sa = RANK_TO_INDEX[card_a[0]], card_a[1]
    rb, sb = RANK_TO_INDEX[card_b[0]], card_b[1]
    hi, lo = max(ra, rb), min(ra, rb)
    if ra == rb:
        return f"{RANK_CHARS[hi]}{RANK_CHARS[lo]}"
    return f"{RANK_CHARS[hi]}{RANK_CHARS[lo]}{'s' if sa == sb else 'o'}"


# ── Monte Carlo equity ──────────────────────────────────────────────────────


def equity_vs_random(
    hero: Tuple[int, int], n_samples: int, rng: np.random.Generator
) -> float:
    """Equity of `hero` (2 card indices) against a uniformly drawn
    hand, 5-card board. Split pots count as 1/2."""
    deck = np.array([c for c in range(52) if c not in hero], dtype=np.int64)
    # 7 cards drawn without replacement from the 50 remaining: 2 for the villain,
    # 5 for the board. `argpartition` of a random matrix = partial
    # shuffle, with no Python loop.
    draws = rng.random((n_samples, deck.size))
    picked = deck[np.argpartition(draws, 7, axis=1)[:, :7]]

    board = picked[:, 2:]
    hero7 = np.concatenate(
        [np.repeat(np.array(hero, dtype=np.int64)[None, :], n_samples, axis=0), board],
        axis=1,
    )
    villain7 = np.concatenate([picked[:, :2], board], axis=1)

    hero_score = eval7(hero7)
    villain_score = eval7(villain7)
    wins = np.count_nonzero(hero_score > villain_score)
    ties = np.count_nonzero(hero_score == villain_score)
    return (wins + 0.5 * ties) / n_samples


def equity_vs_board(
    hero: Tuple[int, int],
    board: Sequence[int],
    n_samples: int,
    rng: np.random.Generator,
) -> float:
    """Equity of `hero` (2 card indices) against a uniformly drawn
    hand, with a **partially fixed board**: the `len(board)` cards already
    known stay in place, only the `5 - len(board)` missing ones are
    drawn — together with the villain's 2 cards — from the deck minus everything
    already visible. Split pots count as 1/2.

    This is the generalisation of `equity_vs_random()`, of which it is exactly
    the `board=()` case. It exists because a **postflop** experimental design
    cannot be validated any other way: saying which of the four corners of a
    2×2 design is the strong cell requires the equity of a hand *on a given flop*,
    not against a random board. Without it, one would decide "by poker
    intuition" — and a design whose diagonal was not the strong cell
    would measure something other than what is believed.
    """
    hero = tuple(int(c) for c in hero)
    board = [int(c) for c in board]
    if len(hero) != 2:
        raise ValueError(f"expected 2 cards for the hero, got {len(hero)}")
    if len(board) > 5:
        raise ValueError(f"board of {len(board)} cards (5 at most)")
    known = list(hero) + board
    if len(set(known)) != len(known):
        raise ValueError(f"duplicate cards between hero and board: {known}")

    deck = np.array([c for c in range(52) if c not in known], dtype=np.int64)
    n_needed = 2 + (5 - len(board))  # 2 for the villain + the missing board

    draws = rng.random((n_samples, deck.size))
    picked = deck[np.argpartition(draws, n_needed, axis=1)[:, :n_needed]]

    fixed = np.repeat(np.array(board, dtype=np.int64)[None, :], n_samples, axis=0)
    full_board = np.concatenate([fixed, picked[:, 2:]], axis=1)  # (N, 5)
    hero7 = np.concatenate(
        [np.repeat(np.array(hero, dtype=np.int64)[None, :], n_samples, axis=0), full_board],
        axis=1,
    )
    villain7 = np.concatenate([picked[:, :2], full_board], axis=1)

    hero_score = eval7(hero7)
    villain_score = eval7(villain7)
    wins = np.count_nonzero(hero_score > villain_score)
    ties = np.count_nonzero(hero_score == villain_score)
    return (wins + 0.5 * ties) / n_samples


# ── Straight structure, computed from the rules ──────────────────────────────
# Used to **mechanically validate** a postflop experimental design: which
# cell of a 2×2 design carries a straight draw, which has nothing. The rank
# alone is enough — no straight depends on the suits (the straight flush
# does, but the designs concerned are rainbow by construction).

# The 10 windows of 5 consecutive ranks. The last one is the wheel (A-2-3-4-5),
# where the Ace counts as a low card.
STRAIGHT_WINDOWS: Tuple[Tuple[int, ...], ...] = tuple(
    tuple(range(high - 4, high + 1)) for high in range(4, 13)
) + ((12, 0, 1, 2, 3),)


def has_straight(ranks: Iterable[str]) -> bool:
    """Is a straight already present in this set of ranks?"""
    present = {RANK_TO_INDEX[r] for r in ranks}
    return any(set(w) <= present for w in STRAIGHT_WINDOWS)


def straight_structure(
    hero_ranks: Sequence[str], board_ranks: Sequence[str]
) -> Tuple[bool, Tuple[str, ...]]:
    """Straight structure **of the hero**: returns `(made_straight, outs)`.

    * `made_straight` — a straight is already formed and **uses at least one
      of the hero's cards** (a straight lying entirely on the board says nothing
      about the hero's hand, so it does not count);
    * `outs` — the ranks that would complete such a straight, sorted from lowest
      to highest. Two ranks = **open-ended** draw (8 cards), a single one
      = gutshot (4 cards), none = no straight draw at all.

    Empty if the straight is already made. No suit comes into play: this is
    precisely what lets this function validate a "ranks
    only" design without ever ruling on the suits.
    """
    hero_idx = {RANK_TO_INDEX[r] for r in hero_ranks}
    present = hero_idx | {RANK_TO_INDEX[r] for r in board_ranks}
    made = any(set(w) <= present and set(w) & hero_idx for w in STRAIGHT_WINDOWS)
    if made:
        return True, ()
    outs = [
        r
        for r in range(13)
        if r not in present
        and any(
            set(w) <= (present | {r}) and set(w) & hero_idx for w in STRAIGHT_WINDOWS
        )
    ]
    return False, tuple(RANK_CHARS[r] for r in sorted(outs))


DEFAULT_EQUITY_SAMPLES = 25_000
DEFAULT_EQUITY_SEED = 20260730


def hand_equities(
    n_samples: int = DEFAULT_EQUITY_SAMPLES,
    seed: int = DEFAULT_EQUITY_SEED,
    hands: Iterable[str] | None = None,
) -> Dict[str, float]:
    """Equity against a random hand, for each of the 169 hands.

    A single concrete combination is drawn per hand: by suit symmetry,
    all the combinations of the same canonical hand have strictly
    the same equity (no suit beats another).
    """
    rng = np.random.default_rng(seed)
    out: Dict[str, float] = {}
    for hand in canonical_hands() if hands is None else hands:
        hero = hand_combos(hand)[0]
        out[hand] = equity_vs_random(hero, n_samples, rng)
    return out


__all__ = [
    "card_index",
    "card_name",
    "eval7",
    "eval7_reference",
    "canonical_hands",
    "canonical_hand_of",
    "hand_combos",
    "equity_vs_random",
    "equity_vs_board",
    "has_straight",
    "straight_structure",
    "STRAIGHT_WINDOWS",
    "hand_equities",
    "CATEGORY_NAMES",
]
