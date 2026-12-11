"""Board classes, the T / V / Tr split, the training tiers and the river anti-leak.

All functions are pure. A card is `"Ah"` (rank in `23456789TJQKA`, suit in `cdhs`). A board class is the
UNORDERED set of the cards, canonised up to the 24 suit permutations: for each permutation of the suit
letters the cards are sorted by (rank index, suit index), and the class is the lexicographically smallest
of the 24 sorted tuples, written as the concatenation of its card texts (`"2c2d3c4h"`).
"""

from __future__ import annotations

import hashlib
import itertools
from functools import lru_cache
from typing import Dict, Iterable, List, Sequence, Tuple, Union

RANKS = "23456789TJQKA"
SUITS = "cdhs"
LINES = ("L1", "L2", "L3")

SPLIT_SEED = 20270101
DRAW_SEED = 20270102
BOOT_SEED = 20270103
HAND_SEED = 20270104
REPLAY_SEED = 20270105

N_T = 134  # classes of the sealed test set T
N_V = 67  # classes of the validation set V
N_VAL_HALF = 1000  # hands of the selection half of val-hands (the other half is the veto half)

_PERMUTATIONS: Tuple[Tuple[int, ...], ...] = tuple(itertools.permutations(range(4)))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _code(card: str) -> int:
    """`rank index * 4 + suit index`; the order of the codes is the order (rank, suit)."""
    if len(card) != 2 or card[0] not in RANKS or card[1] not in SUITS:
        raise ValueError(f"not a card: {card!r} (expected a rank in {RANKS!r} then a suit in {SUITS!r})")
    return RANKS.index(card[0]) * 4 + SUITS.index(card[1])


def _text(code: int) -> str:
    return RANKS[code // 4] + SUITS[code % 4]


def _canon_codes(codes: Sequence[int]) -> Tuple[int, ...]:
    return min(tuple(sorted((c // 4) * 4 + p[c % 4] for c in codes)) for p in _PERMUTATIONS)


def _class_of(cards: Sequence[str], size: int) -> str:
    cards = list(cards)
    if len(cards) != size or len(set(cards)) != size:
        raise ValueError(f"a board class needs {size} distinct cards, got {cards!r}")
    return "".join(_text(c) for c in _canon_codes([_code(c) for c in cards]))


def class4(cards: Sequence[str]) -> str:
    """Class of FOUR distinct cards (the turn board)."""
    return _class_of(cards, 4)


def class5(cards: Sequence[str]) -> str:
    """Class of FIVE distinct cards (the river board)."""
    return _class_of(cards, 5)


def cards_of(class_string: str) -> List[str]:
    """The canonical cards of a class string."""
    if len(class_string) % 2:
        raise ValueError(f"not a class string: {class_string!r}")
    return [class_string[i : i + 2] for i in range(0, len(class_string), 2)]


@lru_cache(maxsize=None)
def _all_classes() -> Tuple[str, ...]:
    """The orbits of the 4-card sets under the suit permutations. Sets are visited in lexicographic order
    of their sorted codes, so the first set met of an orbit is its minimum, that is its canonical form."""
    seen = set()
    out: List[str] = []
    for combo in itertools.combinations(range(52), 4):
        if combo in seen:
            continue
        out.append("".join(_text(c) for c in combo))
        for p in _PERMUTATIONS:
            seen.add(tuple(sorted((c // 4) * 4 + p[c % 4] for c in combo)))
    return tuple(out)


def all_classes() -> Tuple[str, ...]:
    """The 16 432 class strings of four cards."""
    return _all_classes()


@lru_cache(maxsize=None)
def _split() -> Dict[str, Tuple[str, ...]]:
    ranked = sorted(_all_classes(), key=lambda c: _digest(f"{SPLIT_SEED}|{c}"))
    return {
        "T": tuple(ranked[:N_T]),
        "V": tuple(ranked[N_T : N_T + N_V]),
        "Tr": tuple(ranked[N_T + N_V :]),
    }


def split_classes() -> Dict[str, List[str]]:
    """`{"T": [...], "V": [...], "Tr": [...]}`: classes by ascending hash rank, 134 / 67 / the rest."""
    return {name: list(classes) for name, classes in _split().items()}


@lru_cache(maxsize=None)
def _set_by_class() -> Dict[str, str]:
    return {c: name for name, classes in _split().items() for c in classes}


def set_of(cards_or_class: Union[str, Sequence[str]]) -> str:
    """The set (`T`, `V` or `Tr`) of a board, from its four cards (any order, any suits) or its class."""
    cls = cards_or_class if isinstance(cards_or_class, str) else class4(cards_or_class)
    try:
        return _set_by_class()[cls]
    except KeyError:
        raise ValueError(f"not a class of four cards: {cls!r}") from None


def trees(set_name: str) -> List[Tuple[str, str]]:
    """The trees `(class, line)` of T or V: three per class."""
    if set_name not in ("T", "V"):
        raise ValueError(f"evaluation trees exist for 'T' and 'V' only, got {set_name!r}")
    return [(c, line) for c in _split()[set_name] for line in LINES]


@lru_cache(maxsize=None)
def _tr_trees() -> Tuple[Tuple[str, str], ...]:
    pairs = [(c, line) for c in _split()["Tr"] for line in LINES]
    pairs.sort(key=lambda t: _digest(f"{SPLIT_SEED}|{t[0]}|{t[1]}"))
    return tuple(pairs)


def ranked_trees(n: int) -> List[Tuple[str, str]]:
    """The first `n` trees of Tr by ascending `sha256("<SPLIT_SEED>|<class>|<line>")`, UNFILTERED.

    The historical ranks: the bench trees (`bench.json`) are the ranks 10000-10019 taken here. They are
    disjoint from the filtered tiers of 1,000 and 3,000 trees; the filtered tier of 10,000 trees (outside the
    36 h ceiling) would contain 19 of them, and they served resource measurement only. The training tiers
    are `tier_trees`, which drops the trees whose flop is a flop of T or V (AMENDMENT-3)."""
    if not 0 <= n <= len(_tr_trees()):
        raise ValueError(f"tier of {n} trees outside 0..{len(_tr_trees())}")
    return list(_tr_trees()[:n])


def flop_class(class_string: str) -> str:
    """The flop of the instance of a class (the three cards other than the turn card), as an unordered
    three-card set canonised up to the 24 suit permutations, written like a class (`"2c3c4d"`)."""
    flop, _turn = instance(class_string)
    return _class_of(flop, 3)


def sub_boards(class_string: str) -> frozenset:
    """The four three-card sub-boards of a class, each canonised up to the suit permutations."""
    cards = cards_of(class_string)
    if len(cards) != 4:
        raise ValueError(f"not a class of four cards: {class_string!r}")
    return frozenset(_class_of(three, 3) for three in itertools.combinations(cards, 3))


@lru_cache(maxsize=None)
def _flops_of_t_and_v() -> frozenset:
    sets = _split()
    return frozenset(flop_class(c) for name in ("T", "V") for c in sets[name])


def tr_flop_excluded(class_string: str) -> bool:
    """True when the flop class of a class equals the flop class of a class of T or of V (AMENDMENT-3)."""
    return flop_class(class_string) in _flops_of_t_and_v()


@lru_cache(maxsize=None)
def _filtered_tr_trees() -> Tuple[Tuple[str, str], ...]:
    excluded = {c: tr_flop_excluded(c) for c in _split()["Tr"]}
    return tuple(t for t in _tr_trees() if not excluded[t[0]])


def tier_trees(n: int) -> List[Tuple[str, str]]:
    """The first `n` trees of Tr by the unchanged rank, once the trees whose class shares its flop with a
    class of T or V are dropped (AMENDMENT-3): tiers are nested."""
    if not 0 <= n <= len(_filtered_tr_trees()):
        raise ValueError(f"tier of {n} trees outside 0..{len(_filtered_tr_trees())}")
    return list(_filtered_tr_trees()[:n])


def instance(class_string: str) -> Tuple[List[str], str]:
    """`(flop, turn)` of a class: the turn card is picked in the canonical cards by the draw seed."""
    canon = cards_of(class_string)
    if len(canon) != 4:
        raise ValueError(f"not a class of four cards: {class_string!r}")
    k = int(_digest(f"{DRAW_SEED}|{class_string}")[:8], 16) % 4
    turn = canon[k]
    return [c for c in canon if c != turn], turn


def val_hands_halves(keys: Iterable[str]) -> Tuple[List[str], List[str]]:
    """`(selection, veto)`: the hand keys ranked by `sha256("<HAND_SEED>|<key>")`, the smaller half first."""
    ranked = sorted(keys, key=lambda k: _digest(f"{HAND_SEED}|{k}"))
    half = len(ranked) // 2
    return ranked[:half], ranked[half:]


def reachable_class5(classes: Iterable[str]) -> frozenset:
    """The `class5` of every root (four canonical cards) plus one of the 48 other cards."""
    deck = [_text(c) for c in range(52)]
    out = set()
    for cls in classes:
        root = cards_of(cls)
        for card in deck:
            if card not in root:
                out.add(class5(root + [card]))
    return frozenset(out)


@lru_cache(maxsize=None)
def _reachable_cached(classes: Tuple[str, ...]) -> frozenset:
    return reachable_class5(classes)


def filter_river_items(items: Sequence[dict], *, set_name: str, roots: Dict[str, Sequence[str]]) -> Tuple[List[dict], int]:
    """Drops the river items whose five-card class is reachable from a root of an earlier set.

    A river item of V is discarded when reachable from a root of T, a river item of Tr when reachable from a
    root of T or V; T and the turn items are never filtered. Returns `(kept, number discarded)`."""
    if set_name not in ("T", "V", "Tr"):
        raise ValueError(f"unknown set {set_name!r} (expected 'T', 'V' or 'Tr')")
    forbidden: frozenset = frozenset()
    if set_name == "V":
        forbidden = _reachable_cached(tuple(roots["T"]))
    elif set_name == "Tr":
        forbidden = _reachable_cached(tuple(roots["T"])) | _reachable_cached(tuple(roots["V"]))
    kept: List[dict] = []
    discarded = 0
    for item in items:
        if item["street"] == "river" and forbidden and class5(item["board"]) in forbidden:
            discarded += 1
        else:
            kept.append(item)
    return kept, discarded
