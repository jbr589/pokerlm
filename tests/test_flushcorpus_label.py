"""Tests of `pokerlm.flushcorpus.label` — the ground-truth labelling of the
"flush" corpus (token-maxing experiment, flush strand).

Two families, like `tests/test_eval7_c.py`, whose pattern this module
follows:

1. **The suit taxonomy is pure** (`TestColorTaxonomyIsPure`,
   `TestInvertedWitness`) — no ctypes, always runs, binary present
   or not. This is where the **inverted** witness lives (a fabricated
   wrong label, which must be detected) and the "4-card draw" witness.
2. **`class_7462`/`category` require the C evaluator** (`TestKnownHands`,
   `TestUnavailableRaises`) — skips **loudly** if `libpokereval.so` is
   missing, with the message saying what to run (`test_eval7_c.py` pattern).
   Covers a made flush, a straight, the A-2-3-4-5 wheel, a board with no
   possible flush, and the `is_available()` guard that refuses to run
   without the library.
"""

from __future__ import annotations

import pytest

from pokerlm import eval7_c
from pokerlm.flushcorpus.label import (
    CATEGORY_BOUNDARIES,
    TOTAL_CLASSES,
    UNAVAILABLE_MESSAGE,
    category_from_class,
    color_taxonomy,
    compute_class_7462,
    intent_matches_taxonomy,
    label_situation,
    require_eval7_c_available,
)
from pokerlm.flushcorpus.schema import Situation


class TestCategoryBoundariesAreDerived:
    """The bounds are a cumulative sum, not hard-coded numbers —
    checked here against the published tipping points (Cactus Kev table,
    mechanically re-checked by `pokereval census` (in `eval/`))."""

    def test_total_is_7462(self):
        assert TOTAL_CLASSES == 7462
        assert sum(hi - lo + 1 for _, lo, hi in CATEGORY_BOUNDARIES) == 7462

    def test_known_boundaries(self):
        boundaries = {name: (lo, hi) for name, lo, hi in CATEGORY_BOUNDARIES}
        assert boundaries["quinte flush"] == (1, 10)
        assert boundaries["carré"] == (11, 166)
        assert boundaries["full"] == (167, 322)
        assert boundaries["couleur"] == (323, 1599)
        assert boundaries["quinte"] == (1600, 1609)
        assert boundaries["hauteur"] == (6186, 7462)

    def test_category_from_class_at_edges(self):
        assert category_from_class(1) == "quinte flush"
        assert category_from_class(10) == "quinte flush"
        assert category_from_class(11) == "carré"
        assert category_from_class(1599) == "couleur"
        assert category_from_class(1600) == "quinte"
        assert category_from_class(7462) == "hauteur"

    def test_category_from_class_out_of_bounds_raises(self):
        with pytest.raises(ValueError):
            category_from_class(0)
        with pytest.raises(ValueError):
            category_from_class(7463)


class TestColorTaxonomyIsPure:
    """`color_taxonomy` depends on no ctypes — these tests always run,
    `libpokereval.so` present or not."""

    def test_flush_made_five_of_a_suit(self):
        assert color_taxonomy(("Ah", "Kh"), ("Qh", "Jh", "Th", "2c", "3d")) == "flush_made"

    def test_flush_draw_four_of_a_suit(self):
        assert color_taxonomy(("2h", "4h"), ("7h", "9h", "2c")) == "flush_draw"

    def test_backdoor_three_of_a_suit(self):
        assert color_taxonomy(("2h", "4h"), ("7h", "2c")) == "backdoor"

    def test_none_when_no_suit_reaches_three(self):
        # three-suit board + hand: 2c/3c, 5d/4d, 9h/7h, Ks -- max 2 per suit.
        assert color_taxonomy(("2c", "5d"), ("9h", "Ks", "3c", "4d", "7h")) == "none"


class TestInvertedWitness:
    """The inverted witness: a **fabricated wrong** label must be
    detected — here, without even touching the C evaluator."""

    def test_wrong_intent_is_flagged_as_mismatch(self):
        # The cards carry only a draw (4 hearts), but the intent
        # claims "flush_made" -- that is wrong, and must be detected.
        hero, board = ("2h", "4h"), ("7h", "9h", "2c")
        truth = color_taxonomy(hero, board)
        assert truth == "flush_draw"
        assert intent_matches_taxonomy("flush_made", truth) is False

    def test_correct_intent_is_not_flagged(self):
        hero, board = ("2h", "4h"), ("7h", "9h", "2c")
        truth = color_taxonomy(hero, board)
        assert intent_matches_taxonomy(truth, truth) is True


class TestUnavailableRaises:
    """`is_available() == False` must make `label.py` raise, never fall
    back silently on `pokerlm.equity.eval7` — `TestAvailability` pattern
    of `tests/test_eval7_c.py`."""

    def test_require_eval7_c_available_raises_exact_message(self, monkeypatch, tmp_path):
        monkeypatch.setenv("POKER_EVAL_DIR", str(tmp_path / "does-not-exist"))
        with pytest.raises(RuntimeError, match="make"):
            require_eval7_c_available()

    def test_compute_class_7462_raises_when_unavailable(self, monkeypatch, tmp_path):
        monkeypatch.setenv("POKER_EVAL_DIR", str(tmp_path / "does-not-exist"))
        with pytest.raises(RuntimeError) as exc_info:
            compute_class_7462(("Ah", "Kh"), ("Qh", "Jh", "Th", "2c", "3d"))
        assert str(exc_info.value) == UNAVAILABLE_MESSAGE

    def test_label_situation_raises_when_unavailable(self, monkeypatch, tmp_path):
        monkeypatch.setenv("POKER_EVAL_DIR", str(tmp_path / "does-not-exist"))
        situation = Situation(
            hero=("Ah", "Kh"), board=("Qh", "Jh", "Th", "2c", "3d"), street="RIVER", intent="flush_made"
        )
        with pytest.raises(RuntimeError, match="make"):
            label_situation(situation)


AVAILABLE = eval7_c.is_available()

_skip_no_binary = pytest.mark.skipif(
    not AVAILABLE,
    reason=(
        f"{eval7_c.library_path()} missing — run `make -C eval libpokereval.so` "
        "(or set POKER_EVAL_DIR) before running this test."
    ),
)


@_skip_no_binary
class TestKnownHands:
    """Hands known by hand: the right category, the right taxonomy —
    covers a made flush, a straight, the A-2-3-4-5 wheel and a board with no
    possible flush (the royal flush witness is taken from
    `tests/test_eval7_c.py`)."""

    def test_royal_flush_river(self):
        situation = Situation(
            hero=("Ah", "Kh"), board=("Qh", "Jh", "Th", "2c", "3d"), street="RIVER", intent="flush_made"
        )
        labeled = label_situation(situation)
        assert labeled.class_7462 == 1
        assert labeled.category == "quinte flush"
        assert labeled.taxonomy == "flush_made"
        assert labeled.intent_matches_truth is True

    def test_flush_made_non_straight_river(self):
        situation = Situation(
            hero=("2h", "4h"), board=("7h", "9h", "Jh", "2c", "3d"), street="RIVER", intent="flush_made"
        )
        labeled = label_situation(situation)
        assert labeled.category == "couleur"
        assert labeled.taxonomy == "flush_made"
        assert labeled.intent_matches_truth is True

    def test_wheel_straight_a2345_rainbow(self):
        """The A-2-3-4-5 wheel: classic trap case (the Ace counts low) —
        rainbow board (no flush possible) to isolate the straight."""
        situation = Situation(
            hero=("Ac", "2d"), board=("3h", "4s", "5c", "9d", "Kh"), street="RIVER", intent="none"
        )
        labeled = label_situation(situation)
        assert labeled.category == "quinte"
        assert labeled.taxonomy == "none"
        assert labeled.intent_matches_truth is True

    def test_no_flush_possible_rainbow_board(self):
        situation = Situation(
            hero=("2c", "5d"), board=("9h", "Ks", "3c", "4d", "7h"), street="RIVER", intent="none"
        )
        labeled = label_situation(situation)
        assert labeled.category == "hauteur"
        assert labeled.taxonomy == "none"
        assert labeled.intent_matches_truth is True

    def test_wrong_intent_is_detected_by_label_situation(self):
        """The inverted witness, this time through the full `label_situation()`:
        a royal flush labelled `"none"` must be flagged as being in
        disagreement."""
        situation = Situation(
            hero=("Ah", "Kh"), board=("Qh", "Jh", "Th", "2c", "3d"), street="RIVER", intent="none"
        )
        labeled = label_situation(situation)
        assert labeled.intent_matches_truth is False

    def test_flush_draw_at_flop_can_reach_flush_or_better(self):
        """4-heart draw on the flop, with no pair in hand or on the board
        (hence no straight/four of a kind/full house reachable with 2 cards): the
        best reachable class must fall within "flush" or better
        — proof that `compute_class_7462` really completes the board rather
        than limiting itself to the 5 known cards."""
        cls = compute_class_7462(("3h", "5h"), ("8h", "Th", "2c"))
        flush_or_better_upper = next(hi for name, lo, hi in CATEGORY_BOUNDARIES if name == "couleur")
        assert cls <= flush_or_better_upper, (
            f"class {cls} ({category_from_class(cls)}) — a flush should be "
            "reachable with a 4-heart draw and one more card"
        )

    def test_river_needs_no_completion(self):
        """On the river (7 cards already known), `compute_class_7462` must
        evaluate only ONE hand — no completion possible or
        necessary."""
        cls = compute_class_7462(("Ah", "Kh"), ("Qh", "Jh", "Th", "2c", "3d"))
        assert cls == 1
