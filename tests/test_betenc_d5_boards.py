"""Judge DJ3 (D5, boards) of `pokerlm.betenc.d5.boards` (contract DC2).

One board per pair, the same for A and B. TURN: a four-card class eligible = `splits.all_classes()` minus T (134
classes), V (67) and the 29 reserved roots of `roots-manifest.json`; the instance is `splits.instance(class)`.
`tier_trees(10000)` is NOT excluded (A12: the tranche 2 trains on no solver target). RIVER: a four-card eligible class
plus a card `c` whose `class5(class + c)` is not in `splits.reachable_class5(T u V u roots)`.

API pinned by these judges (module `pokerlm.betenc.d5.boards`):

- `eligible_turn_classes(reserved_roots) -> tuple[str]` in `splits.all_classes()` order;
- `forbidden_class5(reserved_roots) -> frozenset` = `reachable_class5(T u V u reserved_roots)`;
- `turn_board(pair_id, eligible) -> (class, cards4)`: the class minimising `sha256(f"{D5_BOARD_SEED}|{pair_id}|{class}")`,
  `cards4 = flop + [turn]` of `splits.instance(class)`;
- `river_card(cls, pair_id, forbidden5) -> str`: among the 48 cards outside the class those with `class5` outside
  `forbidden5`, the one minimising `sha256(f"{D5_RIVER_SEED}|{pair_id}|{class}|{card}")`;
- `river_board(pair_id, eligible, forbidden5) -> (class, cards5)`: the class minimising
  `sha256(f"{D5_RIVER_SEED}|{pair_id}|{class}")` among those that have at least one admissible card, `cards5 =
  flop + [turn, river card]`.

Mutations these judges must catch: V forgotten, `tier_trees` excluded, a class treated as an ordered tuple (a
non-canonical spelling slips through), a river card whose five-card class leaks from T / V / a root.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pokerlm.betenc.d5 import boards as B
from pokerlm.distill import splits

ROOTS = json.loads((Path(__file__).resolve().parents[1] / "data" / "bench-hu-v1" / "roots-manifest.json").read_text())["classes"]


@pytest.fixture(scope="module")
def eligible():
    return B.eligible_turn_classes(ROOTS)


def test_eligible_excludes_exactly_t_v_and_the_roots(eligible):
    """16 432 - 134 - 67 - 29 = 16 202 classes; nothing of T, V or a root survives (mutation: V forgotten, or a root)."""
    assert len(ROOTS) == 29
    assert len(eligible) == 16202 == 16432 - 134 - 67 - 29
    sets = splits.split_classes()
    assert not set(eligible) & (set(sets["T"]) | set(sets["V"]) | set(ROOTS))
    assert set(eligible) | set(sets["T"]) | set(sets["V"]) | set(ROOTS) == set(splits.all_classes())


def test_eligible_literal_members(eligible):
    """Literal anchors: a T class, a V class and a root are out; a class of Tr and the first tier tree are in."""
    assert "2c7c8cQd" not in eligible       # first class of T
    assert "2c3dJcJh" not in eligible       # first class of V
    assert "2c9cTdQd" not in eligible       # first root
    assert "6c7d8hTc" in eligible           # class of the first tree of tier_trees(10000)
    assert "2c7d9hKs" in eligible


def test_tier_trees_are_not_excluded(eligible):
    """A12: every class of `tier_trees(10000)` (7 838 classes) stays eligible. Mutation: tier trees excluded."""
    tier = {c for c, _ in splits.tier_trees(10000)}
    assert len(tier) == 7838 and tier <= set(eligible)


def test_eligible_classes_are_canonical_strings(eligible):
    """Mutation: a class handled as an ordered tuple of cards. Every eligible class is its own canonical class, and a
    suit-relabelled spelling of a T class is found to be in T by `set_of`, never eligible."""
    assert all(splits.class4(splits.cards_of(c)) == c for c in eligible[:500])
    assert splits.set_of(["2d", "7d", "8d", "Qc"]) == "T"  # same class as "2c7c8cQd" with the suits relabelled
    assert splits.class4(["2d", "7d", "8d", "Qc"]) not in eligible


def test_turn_board_literal_and_four_cards(eligible):
    """Same pair id, same board; four cards (flop then turn card), the class is the literal argmin of the hash."""
    cls, cards = B.turn_board("3|main|0", eligible)
    assert cls == "2c9dJhKh"
    assert cards == ["2c", "Jh", "Kh", "9d"]
    assert B.turn_board("3|main|0", eligible) == (cls, cards)
    assert splits.class4(cards) == cls
    assert B.turn_board("3|main|1", eligible)[0] != cls


def test_forbidden_class5_is_reachable_from_t_v_and_roots():
    """`reachable_class5(T u V u roots)`: 9 055 five-card classes. Mutation: V or the roots left out."""
    sets = splits.split_classes()
    expected = splits.reachable_class5(sorted(set(sets["T"]) | set(sets["V"]) | set(ROOTS)))
    got = B.forbidden_class5(ROOTS)
    assert got == expected and len(got) == 9055
    assert splits.class5(["Ks", "7d", "2c", "9h", "Tc"]) not in got   # the smoke river board is clean


def test_river_card_literal_and_never_leaks():
    """Without constraint the argmin card is `3s`. Forbidding the five-card classes of `3s` then `7c` moves the choice to
    `8c`: a card whose class5 is forbidden is never returned (mutation: the forbidden set ignored)."""
    cls = "2c7d9hKs"
    assert B.river_card(cls, "smoke", frozenset()) == "3s"
    base = splits.cards_of(cls)
    forbidden = frozenset({splits.class5(base + ["3s"]), splits.class5(base + ["7c"])})
    assert B.river_card(cls, "smoke", forbidden) == "8c"


def test_river_board_literal_five_cards_clean(eligible):
    """Five cards, the four-card part is the instance of the class, the five-card class is outside the forbidden set,
    and the board is deterministic in the pair id alone (A and B share it)."""
    forbidden = B.forbidden_class5(ROOTS)
    cls, cards = B.river_board("3|main|0", eligible, forbidden)
    assert cls == "5cJcKdAc" and len(cards) == 5 and cards[-1] == "4s"
    assert splits.class4(cards[:4]) == cls
    assert splits.class5(cards) not in forbidden
    assert B.river_board("3|main|0", eligible, forbidden) == (cls, cards)


def test_river_board_skips_a_class_with_no_admissible_card(eligible):
    """If every river card of the best-ranked class is forbidden the next class is taken."""
    forbidden = B.forbidden_class5(ROOTS)
    cls, _ = B.river_board("3|main|0", eligible, forbidden)
    deck = [r + s for r in splits.RANKS for s in splits.SUITS]
    own = splits.cards_of(cls)
    everything = frozenset(forbidden | {splits.class5(own + [c]) for c in deck if c not in own})
    cls2, cards2 = B.river_board("3|main|0", eligible, everything)
    assert cls2 != cls and splits.class5(cards2) not in everything
