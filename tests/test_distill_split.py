"""Judge J3 of the solver-distillation experiment: board classes, the T / V / Tr split, the
training tiers, the two halves of `val-hands` and the river anti-leak.

Written BEFORE the implementation: RED until `pokerlm.distill.splits` exists (each test imports it
inside its body, so a missing module is an ImportError in the test, never a collection error).
A red on a missing symbol proves no law: the mutation each test must catch is named in its
docstring (M3, M4, M5 are the ids of the plan).

Interfaces chosen by this judge (the contract of phase 3, `splits` part), all pure:

* constants `SPLIT_SEED`, `DRAW_SEED`, `HAND_SEED` (the values of the pre-registration, `[seeds]`);
* `class4(cards) -> str`: the board class of FOUR distinct cards, an UNORDERED set canonised up to the
  24 suit permutations (`[splits].canon_rule`, `class_string`), e.g. `"2c2d3c4h"`; `class5(cards)` the
  same for FIVE cards. A card is `"Ah"` (rank in `23456789TJQKA`, suit in `cdhs`);
* `cards_of(class_string) -> list[str]` the canonical cards;
* `all_classes() -> sequence of the 16 432 class strings` (`[splits].class_count`);
* `split_classes() -> {"T": [...], "V": [...], "Tr": [...]}`: classes ordered by ascending
  `sha256(f"{SPLIT_SEED}|{class}")` (hex digest), the first 134 are T, the next 67 V, the rest Tr;
* `set_of(cards_or_class) -> "T" | "V" | "Tr"`: the set of a board, from its cards (any order, any
  suits) or from a class string;
* `trees(set_name) -> [(class, line)]` for T and V (`line` in `L1, L2, L3`): 3 trees per class;
* `tier_trees(n) -> [(class, line)]`: the first `n` trees of Tr by ascending
  `sha256(f"{SPLIT_SEED}|{class}|{line}")`, hence nested for increasing `n`;
* `instance(class_string) -> (flop, turn)`: `turn = canon[int(sha256(f"{DRAW_SEED}|{class}")[:8], 16) % 4]`
  (hex digest, first 8 hex digits), `flop` = the three other canonical cards;
* `val_hands_halves(keys) -> (selection, veto)`: ranked by `sha256(f"{HAND_SEED}|{key}")`, the 1 000
  smallest are the selection half, the other 1 000 the veto half;
* `reachable_class5(classes) -> frozenset`: the `class5` of every root (4 canonical cards) plus one of
  the 48 other cards, for every class of `classes`;
* `filter_river_items(items, *, set_name, roots) -> (kept, n_discarded)`: `items` are dicts with
  `street` (`"turn"` or `"river"`) and `board` (the cards at the node, 4 or 5); `roots` is
  `{"T": [classes], "V": [classes]}`. A RIVER item of V is discarded if its `class5` is reachable from
  a root of T; a river item of Tr if it is reachable from T or V; T and the turn items are never
  filtered.

Numeric literals were computed once from the rules of the pre-registration and are pinned here.
"""

from __future__ import annotations

import hashlib
import itertools
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VAL_HANDS = ROOT / "data" / "weight-edit" / "splits" / "val-hands.txt"

SPLIT_SEED = 20270101
HAND_SEED = 20270104
SUITS = "cdhs"
RANKS = "23456789TJQKA"
LINES = ("L1", "L2", "L3")


def _splits():
    from pokerlm.distill import splits

    return splits


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _permute_suits(cards, perm):
    return [c[0] + perm[SUITS.index(c[1])] for c in cards]


# ── class of a board ─────────────────────────────────────────────────────────


def test_j3_class_literals():
    """The canonical class strings on literal boards. M4 (an ORDERED class: cards kept in the order
    given, or suits canonised by order of first appearance) and a suit-blind class both fail."""
    s = _splits()
    assert s.class4(["Ah", "Kh", "Qh", "Jh"]) == "JcQcKcAc"  # four suited: all clubs, ascending ranks
    assert s.class4(["2c", "2d", "3c", "4h"]) == "2c2d3c4h"  # the example of the pre-registration
    assert s.class4(["Ah", "Kd", "Qs", "Jc"]) == "JcQdKhAs"  # four suits: the smallest tuple
    assert s.class4(["Ac", "Kc", "Qd", "2h"]) == "2cQdKhAh"
    assert s.class5(["Ah", "Kd", "Qs", "Jc", "2c"]) == "2cJcQdKhAs"
    assert s.cards_of("2c2d3c4h") == ["2c", "2d", "3c", "4h"]


@pytest.mark.parametrize(
    "cards",
    [
        ["Ah", "Kd", "Qs", "Jc"],
        ["2c", "2d", "3c", "4h"],
        ["9h", "9s", "9d", "9c"],
        ["As", "Ks", "Qs", "2d"],
        ["7d", "7h", "Td", "Th"],
        ["Ac", "3c", "8d", "8s"],
    ],
)
def test_j3_class_invariant_to_suit_permutations_and_card_order(cards):
    """The class is the same for the 24 suit permutations AND for the 24 orders of the four cards
    (an unordered set: flop and turn exchanged, any order of the flop). M4 (ordered class) makes
    the 24 orders give several classes; a canon over the suits only does the same."""
    s = _splits()
    expected = s.class4(cards)
    for perm in itertools.permutations(SUITS):
        assert s.class4(_permute_suits(cards, perm)) == expected
    for order in itertools.permutations(cards):
        assert s.class4(list(order)) == expected


def test_j3_distinct_boards_get_distinct_classes():
    """Different rank multisets and different suit patterns (4 suited, 3 + 1, 2 + 2, 2 + 1 + 1, 4
    different) are different classes: the canon merges nothing but suit renamings."""
    s = _splits()
    boards = [
        ["Ah", "Kh", "Qh", "Jh"],
        ["Ah", "Kh", "Qh", "Jd"],
        ["Ah", "Kh", "Qd", "Jd"],
        ["Ah", "Kh", "Qd", "Js"],
        ["Ah", "Kd", "Qs", "Jc"],
        ["Ah", "Kh", "Qh", "Td"],
    ]
    classes = {s.class4(b) for b in boards}
    assert len(classes) == len(boards)


def test_j3_class_rejects_malformed_boards():
    """Four DISTINCT cards, five for `class5`: anything else is a `ValueError`, never a silent class."""
    s = _splits()
    with pytest.raises(ValueError):
        s.class4(["Ah", "Ah", "Kd", "Qs"])
    with pytest.raises(ValueError):
        s.class4(["Ah", "Kd", "Qs"])
    with pytest.raises(ValueError):
        s.class5(["Ah", "Kd", "Qs", "Jc"])


def test_j3_class_universe_has_16432_classes():
    """16 432 distinct classes of four cards (counted at the drafting of the pre-registration):
    the canon merges exactly the suit-isomorphic sets, no more (a coarser canon gives fewer), no
    less (a canon over the cards as given gives more)."""
    s = _splits()
    classes = s.all_classes()
    assert len(classes) == 16432
    assert len(set(classes)) == 16432
    assert all(s.class4(s.cards_of(c)) == c for c in classes[:200])


# ── T / V / Tr ───────────────────────────────────────────────────────────────


def test_j3_sets_have_134_67_and_the_rest_and_are_disjoint():
    """134 / 67 / 16 231 classes, a partition of the universe. M3 (a split by TREE, i.e. by
    (class, line)) puts the lines of one class in several sets: the next test also catches it."""
    s = _splits()
    sc = s.split_classes()
    assert (len(sc["T"]), len(sc["V"]), len(sc["Tr"])) == (134, 67, 16231)
    assert not set(sc["T"]) & set(sc["V"])
    assert not set(sc["T"]) & set(sc["Tr"])
    assert not set(sc["V"]) & set(sc["Tr"])
    assert set(sc["T"]) | set(sc["V"]) | set(sc["Tr"]) == set(s.all_classes())


def test_j3_sets_follow_the_hash_rank():
    """T = the 134 classes of smallest `sha256("20270101|<class>")`, V the next 67; the three
    first and the last class of each set are pinned. An independent hashlib recomputation guards
    the order (a different seed, a hash of the cards instead of the class, a separator other
    than `|` all change the first class)."""
    s = _splits()
    sc = s.split_classes()
    assert sc["T"][:3] == ["2c7c8cQd", "7c9dJcJd", "2c5d7c7d"]
    assert sc["T"][-1] == "3c3dKcAh"
    assert sc["V"][0] == "2c3dJcJh" and sc["V"][-1] == "5c9dTdQd"
    assert sc["Tr"][0] == "2c6c8dKc"
    ranks = {c: _sha(f"{SPLIT_SEED}|{c}") for c in s.all_classes()}
    assert [ranks[c] for c in sc["T"]] == sorted(ranks[c] for c in sc["T"])
    assert max(ranks[c] for c in sc["T"]) < min(ranks[c] for c in sc["V"])
    assert max(ranks[c] for c in sc["V"]) < min(ranks[c] for c in sc["Tr"])
    assert s.SPLIT_SEED == SPLIT_SEED and s.DRAW_SEED == 20270102 and s.HAND_SEED == HAND_SEED


def test_j3_a_board_has_one_set_whatever_its_order_and_suits():
    """The quasi-duplicate law: the same four cards with flop and turn exchanged (any order, any
    suit naming) belong to the SAME set. M4 (ordered class) and M3 (split by tree) both fail it."""
    s = _splits()
    sc = s.split_classes()
    for name, cls in (("T", sc["T"][0]), ("T", sc["T"][50]), ("V", sc["V"][3]), ("Tr", sc["Tr"][7])):
        cards = s.cards_of(cls)
        for order in itertools.permutations(cards):
            assert s.set_of(list(order)) == name
        for perm in list(itertools.permutations(SUITS))[::5]:
            assert s.set_of(_permute_suits(cards, perm)) == name
        assert s.set_of(cls) == name


def test_j3_trees_are_class_by_line_and_never_split_a_class():
    """402 trees in T and 201 in V (3 lines per class): 603 evaluation trees, and each class has
    its three lines in the same set. M3 (a split by tree) leaves a class on two sides."""
    s = _splits()
    t, v = s.trees("T"), s.trees("V")
    assert (len(t), len(v)) == (402, 201)
    assert {line for _, line in t} == set(LINES)
    sc = s.split_classes()
    assert {c for c, _ in t} == set(sc["T"]) and {c for c, _ in v} == set(sc["V"])
    for cls in sc["T"][:20]:
        assert sorted(line for c, line in t if c == cls) == list(LINES)
    train_classes = {c for c, _ in s.tier_trees(10000)}
    assert not train_classes & {c for c, _ in t}
    assert not train_classes & {c for c, _ in v}


def test_j3_tiers_are_nested_ranked_and_taken_from_tr_only():
    """Tiers of 1 000 / 3 000 / 10 000 trees of Tr, NESTED (the 1 000 are the first 1 000 of the
    3 000), by ascending `sha256("20270101|<class>|<line>")` over the Tr trees that survive the flop
    filter of AMENDMENT-3 (no class whose flop is a flop of T or V). Pinned: the first tree and the last
    of each tier (the ranks of the FILTERED list)."""
    s = _splits()
    t1, t3, t10 = s.tier_trees(1000), s.tier_trees(3000), s.tier_trees(10000)
    assert (len(t1), len(t3), len(t10)) == (1000, 3000, 10000)
    assert t3[:1000] == t1 and t10[:3000] == t3
    assert t10[0] == ("6c7d8hTc", "L1")
    assert t10[999] == ("6c6d9cAc", "L1")
    assert t10[2999] == ("3c4c9dQc", "L3")
    assert t10[9999] == ("2c7cJdKd", "L3")
    keys = [_sha(f"{SPLIT_SEED}|{c}|{line}") for c, line in t10]
    assert keys == sorted(keys)
    tr = set(s.split_classes()["Tr"])
    assert {c for c, _ in t10} <= tr
    assert not [c for c, _ in t10 if s.tr_flop_excluded(c)]
    assert len(set(t10)) == 10000


def test_j3_tier_ranking_uses_the_line_not_only_the_class():
    """The rank of a tree includes its line: two lines of one class are not adjacent by
    construction (a rank on the class alone would list a class three times in a row)."""
    s = _splits()
    t = s.tier_trees(300)
    consecutive_same_class = sum(1 for a, b in zip(t, t[1:]) if a[0] == b[0])
    assert consecutive_same_class < 10


# ── instance of a class ───────────────────────────────────────────────────────


def test_j3_instance_of_a_class_is_pinned():
    """Canonical cards; turn = `canon[int(sha256("20270102|<class>")[:8], 16) % 4]`, flop = the
    other three. Pinned on three classes (a turn chosen at random, always last, or by another seed
    changes at least one of them)."""
    s = _splits()
    sc = s.split_classes()
    flop, turn = s.instance(sc["T"][0])
    assert (sorted(flop), turn) == (["2c", "7c", "Qd"], "8c")
    flop, turn = s.instance(sc["T"][2])
    assert (sorted(flop), turn) == (["5d", "7c", "7d"], "2c")
    flop, turn = s.instance(sc["V"][1])
    assert (sorted(flop), turn) == (["6c", "7d", "Jd"], "Kd")
    for cls in (sc["T"][5], sc["V"][9], sc["Tr"][11]):
        flop, turn = s.instance(cls)
        assert len(flop) == 3 and turn not in flop
        assert s.class4(flop + [turn]) == cls


# ── val-hands halves ──────────────────────────────────────────────────────────


def test_j3_val_hands_halves_are_1000_1000_ranked_and_deterministic():
    """`val-hands.txt` (2 000 keys) splits by `sha256("20270104|<key>")`: the 1 000 smallest are
    the selection half. Pinned: the sha256 of each sorted half, the first keys, and the rank order
    (a split by file order or by another seed changes the digests)."""
    s = _splits()
    keys = VAL_HANDS.read_text(encoding="utf-8").split()
    assert len(keys) == 2000 and len(set(keys)) == 2000
    sel, veto = s.val_hands_halves(keys)
    assert (len(sel), len(veto)) == (1000, 1000)
    assert not set(sel) & set(veto) and set(sel) | set(veto) == set(keys)
    assert sel[:3] == ["6249e34b80e7", "c3b21b7d53a4", "2ba5505819bc"]
    assert _sha("\n".join(sorted(sel))) == "30f968740fea19ceed28c1a44651b739631a617c25d386123c785d5c0bbe3489"
    assert _sha("\n".join(sorted(veto))) == "46fa658dc9ed46601deba95339ff8e689a016c6e9a48cd916b6cf15f877a1b36"
    assert max(_sha(f"{HAND_SEED}|{k}") for k in sel) < min(_sha(f"{HAND_SEED}|{k}") for k in veto)
    again_sel, again_veto = s.val_hands_halves(list(reversed(keys)))
    assert set(again_sel) == set(sel) and set(again_veto) == set(veto)


# ── river anti-leak ───────────────────────────────────────────────────────────


def _river(board):
    return {"id": "x", "street": "river", "board": list(board)}


def test_j3_reachable_class5_covers_the_48_rivers_of_a_root():
    """From a root (four canonical cards) there are 48 rivers: `reachable_class5` holds the class
    of each of them (at most 48 distinct, at least the one of a given river card)."""
    s = _splits()
    root = s.class4(["Ah", "Kd", "Qs", "2c"])
    reach = s.reachable_class5([root])
    assert 1 < len(reach) <= 48
    assert s.class5(["Ah", "Kd", "Qs", "2c", "Jc"]) in reach
    assert s.class5(["As", "Kd", "Qh", "2c", "Jc"]) in reach  # suit-renamed copy of the same river
    assert s.class5(["Ah", "Kd", "Qs", "2c", "2d"]) in reach
    assert s.class5(["Ah", "Kd", "Qs", "3c", "4c"]) not in reach  # two new cards: not a river of this root


def test_j3_river_item_of_v_reachable_from_t_is_discarded_and_counted():
    """A V river item whose five cards (up to suits) are a T root plus one river card is discarded
    and COUNTED; unreachable and turn items stay; T is never filtered. M5 (anti-leak removed) keeps
    the leaking item; a raw card comparison instead of the canonical `class5` keeps the suit-renamed
    copy."""
    s = _splits()
    roots = {"T": [s.class4(["Ah", "Kd", "Qs", "2c"])], "V": [s.class4(["Ah", "Kd", "Qs", "Jc"])]}
    leaking = _river(["Ah", "Kd", "Qs", "Jc", "2c"])  # = T root + Jc
    renamed = _river(["As", "Kd", "Qh", "Jc", "2c"])  # same five cards up to a suit swap
    fresh = _river(["Ah", "Kd", "Qs", "Jc", "9c"])
    turn = {"id": "t", "street": "turn", "board": ["Ah", "Kd", "Qs", "2c"]}
    kept, n = s.filter_river_items([leaking, renamed, fresh, turn], set_name="V", roots=roots)
    assert n == 2
    assert fresh in kept and turn in kept and leaking not in kept and renamed not in kept
    kept_t, n_t = s.filter_river_items([leaking, fresh], set_name="T", roots=roots)
    assert n_t == 0 and len(kept_t) == 2


def test_j3_river_item_of_tr_is_checked_against_t_and_v():
    """A Tr river item is discarded when reachable from a T root OR a V root, and kept otherwise;
    a V river item reachable from a V root (its own set) stays."""
    s = _splits()
    roots = {"T": [s.class4(["Ah", "Kd", "Qs", "2c"])], "V": [s.class4(["Ah", "Kd", "Qs", "Jc"])]}
    from_t = _river(["Ah", "Kd", "Qs", "2c", "7d"])
    from_v = _river(["Ah", "Kd", "Qs", "Jc", "9h"])
    clean = _river(["3h", "4d", "5s", "6c", "9h"])
    kept, n = s.filter_river_items([from_t, from_v, clean], set_name="Tr", roots=roots)
    assert n == 2 and kept == [clean]
    kept_v, n_v = s.filter_river_items([from_v], set_name="V", roots=roots)
    assert n_v == 0 and kept_v == [from_v]


def test_j3_no_class5_survives_in_two_sets_on_2000_spots():
    """Property on 2 000 spots: 400 five-card sets built on a root of T or V plus a river card,
    each read as 5 spots (one per card taken as the river). The spots go to the set of their
    four-card board, the river items are filtered, and no `class5` is left in two sets. The
    property is NOT vacuous: some spots are discarded (M5, the anti-leak removed, leaves
    classes shared by T / V / Tr and fails here)."""
    s = _splits()
    sc = s.split_classes()
    roots = {"T": sc["T"], "V": sc["V"]}
    rng = random.Random(20270)
    pool = list(sc["T"]) + list(sc["V"])
    deck = [r + u for r in RANKS for u in SUITS]
    by_set = {"T": [], "V": [], "Tr": []}
    for _ in range(400):
        base = s.cards_of(rng.choice(pool))
        river = rng.choice([c for c in deck if c not in base])
        five = base + [river]
        for river_card in five:
            turn_board = [c for c in five if c != river_card]
            by_set[s.set_of(turn_board)].append(_river(turn_board + [river_card]))
    assert sum(len(v) for v in by_set.values()) == 2000
    assert all(by_set[name] for name in by_set)
    survivors, discarded = {}, 0
    for name, items in by_set.items():
        kept, n = s.filter_river_items(items, set_name=name, roots=roots)
        survivors[name] = {s.class5(it["board"]) for it in kept}
        discarded += n
    assert discarded > 0
    assert not survivors["T"] & survivors["V"]
    assert not survivors["T"] & survivors["Tr"]
    assert not survivors["V"] & survivors["Tr"]


def test_j3_evaluation_trees_exist_for_t_and_v_only():
    """`[splits]` pins `trees_T = 402`, `trees_V = 201`, `trees_evaluation = 603`: Tr has no
    evaluation trees (its trees are the tiers, `tier_trees`) and any other name is unknown.
    Mutation M3l (`trees("Tr")` accepted) returns the 3 x 16 231 trees of the training pool."""
    s = _splits()
    for bad in ("Tr", "X", "t", ""):
        with pytest.raises(ValueError):
            s.trees(bad)
    assert len(s.tier_trees(10000)) == 10000
