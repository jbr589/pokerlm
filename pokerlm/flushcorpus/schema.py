"""The shape of a postflop situation of the "flush" corpus (token-maxing
experiment, flush strand) — and its **pure** validator: no I/O,
no network, no call to the C evaluator (that is the role of `label.py`).

A `Situation` carries:

- `hero` — the hero's 2 cards;
- `board` — 3 (flop), 4 (turn) or 5 (river) cards;
- `street` — `"FLOP" | "TURN" | "RIVER"`, closed vocabulary;
- `intent` — the label **targeted by the generator** (`generate.py` enforces it,
  it is **never** a field the LLM is entitled to set):
  `"flush_made" | "flush_draw" | "backdoor" | "none"`;
- `note` — short, free text, never interpreted as a truth.

`validate_situation()` independently rejects 4 forms of invalid
situation: malformed card, duplicate between the hand and the board, wrong
number of cards for the street, street or intent outside the closed
vocabulary — and accumulates the errors rather than stopping at the first
one, so that a caller sees everything that is wrong at once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

from ..equity import card_index

# Closed vocabulary of the streets covered by this corpus (preflop has no
# board — out of scope here) and of the number of board cards they
# require.
STREET_BOARD_LEN: Dict[str, int] = {"FLOP": 3, "TURN": 4, "RIVER": 5}
STREETS: Tuple[str, ...] = tuple(STREET_BOARD_LEN.keys())

# Closed vocabulary of the target aimed at by the generator — never a label
# chosen or returned by the LLM (see `generate.py`: the LLM is not even given
# this field to fill in, only `hero`/`board`/`note` come from it).
INTENTS: Tuple[str, ...] = ("flush_made", "flush_draw", "backdoor", "none")


@dataclass(frozen=True)
class Situation:
    """A candidate postflop situation. Immutable: `hero`/`board` are tuples
    of 2-character strings in the `equity.card_index` format (e.g. `'Ah'`)."""

    hero: Tuple[str, ...]
    board: Tuple[str, ...]
    street: str
    intent: str
    note: str = ""


def validate_situation(situation: Situation) -> List[str]:
    """Returns the list of defects of `situation` (empty = valid). Accumulates
    all the checks independently — a situation can have several defects at
    once, all reported."""
    errors: List[str] = []

    if situation.street not in STREET_BOARD_LEN:
        errors.append(f"unknown street: {situation.street!r} — expected one of {STREETS}")

    if situation.intent not in INTENTS:
        errors.append(f"unknown intent: {situation.intent!r} — expected one of {INTENTS}")

    if len(situation.hero) != 2:
        errors.append(f"'hero' must carry exactly 2 cards, got {len(situation.hero)}")

    all_cards = list(situation.hero) + list(situation.board)
    malformed: List[str] = []
    valid_indices: List[int] = []
    for card in all_cards:
        try:
            valid_indices.append(card_index(card))
        except (ValueError, TypeError):
            malformed.append(card)
    if malformed:
        errors.append(f"malformed card(s): {malformed!r} (expected e.g. 'Ah', 'Td')")

    # The duplicate is only checked on the cards that could be decoded —
    # a malformed card cannot, on top of that, be accused of being a duplicate.
    if len(valid_indices) == len(all_cards) and len(set(valid_indices)) != len(valid_indices):
        errors.append("duplicate between the hand and the board")

    if situation.street in STREET_BOARD_LEN:
        expected = STREET_BOARD_LEN[situation.street]
        if len(situation.board) != expected:
            errors.append(
                f"street {situation.street!r} expects {expected} board card(s), "
                f"got {len(situation.board)}"
            )

    return errors


def is_valid_situation(situation: Situation) -> bool:
    return not validate_situation(situation)


def situation_from_dict(data: Mapping[str, object]) -> Tuple[Optional[Situation], List[str]]:
    """Builds a `Situation` from a raw JSON dict (coming from the LLM or
    from a file). Returns `(situation, errors)`: `situation` is `None` iff
    `errors` is non-empty. Tolerant of unexpected types (never an
    exception): a field of the wrong type is one more error, not a
    crash."""
    errors: List[str] = []

    hero_raw = data.get("hero")
    if isinstance(hero_raw, (list, tuple)) and all(isinstance(c, str) for c in hero_raw):
        hero: Tuple[str, ...] = tuple(hero_raw)
    else:
        errors.append(f"'hero' must be a list of strings, got {hero_raw!r}")
        hero = ()

    board_raw = data.get("board")
    if isinstance(board_raw, (list, tuple)) and all(isinstance(c, str) for c in board_raw):
        board: Tuple[str, ...] = tuple(board_raw)
    else:
        errors.append(f"'board' must be a list of strings, got {board_raw!r}")
        board = ()

    street_raw = data.get("street")
    street = street_raw if isinstance(street_raw, str) else ""
    if not isinstance(street_raw, str):
        errors.append(f"'street' must be a string, got {street_raw!r}")

    intent_raw = data.get("intent")
    intent = intent_raw if isinstance(intent_raw, str) else ""
    if not isinstance(intent_raw, str):
        errors.append(f"'intent' must be a string, got {intent_raw!r}")

    note_raw = data.get("note", "")
    note = note_raw if isinstance(note_raw, str) else ""

    if errors:
        return None, errors

    situation = Situation(hero=hero, board=board, street=street, intent=intent, note=note)
    validation_errors = validate_situation(situation)
    if validation_errors:
        return None, validation_errors
    return situation, []


def canonical_key(situation: Situation) -> str:
    """Deduplication key: all the cards (hand + board) sorted and
    joined — two situations carrying exactly the same cards
    (whatever the order, hand/board mixed) share the same key."""
    return ",".join(sorted(list(situation.hero) + list(situation.board)))


__all__ = [
    "STREETS",
    "STREET_BOARD_LEN",
    "INTENTS",
    "Situation",
    "validate_situation",
    "is_valid_situation",
    "situation_from_dict",
    "canonical_key",
]
