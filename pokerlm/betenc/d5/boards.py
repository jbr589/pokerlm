"""D5 boards (contract DC2): one board per pair, shared by A and B.

TURN: a four-card class eligible = every class of `splits.all_classes()` minus T, V and the reserved roots of the bench; the
instance is `splits.instance(class)`. `tier_trees(10000)` is NOT excluded (the tranche 2 trains on no solver target).
RIVER: a four-card eligible class plus a card whose five-card class is outside `splits.reachable_class5(T u V u roots)`.
"""

from __future__ import annotations

import hashlib
from typing import FrozenSet, Iterable, List, Sequence, Tuple

from pokerlm.betenc.d5.constants import D5_BOARD_SEED, D5_RIVER_SEED
from pokerlm.distill import splits


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _reserved(reserved_roots: Iterable[str]) -> set:
    sets = splits.split_classes()
    return set(sets["T"]) | set(sets["V"]) | set(reserved_roots)


def eligible_turn_classes(reserved_roots: Iterable[str]) -> Tuple[str, ...]:
    out = _reserved(reserved_roots)
    return tuple(c for c in splits.all_classes() if c not in out)


def forbidden_class5(reserved_roots: Iterable[str]) -> FrozenSet[str]:
    return splits.reachable_class5(sorted(_reserved(reserved_roots)))


def turn_board(pair_id: str, eligible: Sequence[str]) -> Tuple[str, List[str]]:
    cls = min(eligible, key=lambda c: _digest(f"{D5_BOARD_SEED}|{pair_id}|{c}"))
    flop, turn = splits.instance(cls)
    return cls, flop + [turn]


def _admissible_cards(cls: str, forbidden5: FrozenSet[str]) -> List[str]:
    base = splits.cards_of(cls)
    deck = [r + s for r in splits.RANKS for s in splits.SUITS]
    return [c for c in deck if c not in base and splits.class5(base + [c]) not in forbidden5]


def river_card(cls: str, pair_id: str, forbidden5: FrozenSet[str]) -> str:
    """Among the 48 cards outside the class those whose five-card class is not forbidden, the one minimising
    `sha256(f"{D5_RIVER_SEED}|{pair_id}|{class}|{card}")`."""
    cards = _admissible_cards(cls, forbidden5)
    if not cards:
        raise ValueError(f"class {cls}: every river card is forbidden")
    return _argmin_card(cards, cls, pair_id)


def _argmin_card(cards: Sequence[str], cls: str, pair_id: str) -> str:
    return min(cards, key=lambda c: _digest(f"{D5_RIVER_SEED}|{pair_id}|{cls}|{c}"))


def river_board(pair_id: str, eligible: Sequence[str], forbidden5: FrozenSet[str]) -> Tuple[str, List[str]]:
    """The class minimising `sha256(f"{D5_RIVER_SEED}|{pair_id}|{class}")` among those with at least one admissible card."""
    for cls in sorted(eligible, key=lambda c: _digest(f"{D5_RIVER_SEED}|{pair_id}|{c}")):
        cards = _admissible_cards(cls, forbidden5)
        if cards:
            flop, turn = splits.instance(cls)
            return cls, flop + [turn, _argmin_card(cards, cls, pair_id)]
    raise ValueError("no eligible class has an admissible river card")
