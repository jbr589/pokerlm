"""Tests of `pokerlm.flushcorpus.schema` — the shape of a situation and its
pure validator (token-maxing experiment, flush strand). No network,
no ctypes: this module depends only on `pokerlm.equity.card_index`.
"""

from __future__ import annotations

from pokerlm.flushcorpus.schema import (
    INTENTS,
    STREET_BOARD_LEN,
    STREETS,
    Situation,
    canonical_key,
    is_valid_situation,
    situation_from_dict,
    validate_situation,
)


def _valid_flop() -> Situation:
    return Situation(hero=("2h", "4h"), board=("7h", "9h", "2c"), street="FLOP", intent="flush_draw")


def _valid_river() -> Situation:
    return Situation(
        hero=("Ah", "Kh"), board=("Qh", "Jh", "Th", "2c", "3d"), street="RIVER", intent="flush_made"
    )


class TestValidSituations:
    def test_valid_flop_has_no_errors(self):
        assert validate_situation(_valid_flop()) == []
        assert is_valid_situation(_valid_flop()) is True

    def test_valid_turn_and_river_have_no_errors(self):
        turn = Situation(hero=("2h", "4h"), board=("7h", "9h", "2c", "5d"), street="TURN", intent="none")
        assert validate_situation(turn) == []
        assert validate_situation(_valid_river()) == []


class TestFourInvalidForms:
    """The validator independently rejects 4 forms of invalid situation
    (four distinct forms) — one test per form."""

    def test_malformed_card_is_rejected(self):
        situation = Situation(hero=("2h", "Zz"), board=("7h", "9h", "2c"), street="FLOP", intent="none")
        errors = validate_situation(situation)
        assert any("malformed" in e for e in errors)

    def test_duplicate_between_hero_and_board_is_rejected(self):
        situation = Situation(hero=("2h", "4h"), board=("2h", "9h", "3c"), street="FLOP", intent="none")
        errors = validate_situation(situation)
        assert any("duplicate" in e for e in errors)

    def test_wrong_board_length_for_street_is_rejected(self):
        # RIVER expects 5 board cards, gets 3.
        situation = Situation(hero=("2h", "4h"), board=("7h", "9h", "2c"), street="RIVER", intent="none")
        errors = validate_situation(situation)
        assert any("expects" in e and "RIVER" in e for e in errors)

    def test_unknown_street_is_rejected(self):
        situation = Situation(hero=("2h", "4h"), board=("7h", "9h", "2c"), street="PREFLOP", intent="none")
        errors = validate_situation(situation)
        assert any("unknown street" in e for e in errors)

    def test_unknown_intent_is_rejected(self):
        situation = Situation(
            hero=("2h", "4h"), board=("7h", "9h", "2c"), street="FLOP", intent="tres_probable"
        )
        errors = validate_situation(situation)
        assert any("unknown intent" in e for e in errors)

    def test_errors_accumulate_independently(self):
        """A situation with several defects reports them all — not only the
        first one found."""
        situation = Situation(hero=("Zz", "4h"), board=("4h", "9h"), street="RIVER", intent="?")
        errors = validate_situation(situation)
        assert len(errors) >= 3


class TestVocabulary:
    def test_streets_and_intents_are_closed(self):
        assert STREETS == ("FLOP", "TURN", "RIVER")
        assert set(INTENTS) == {"flush_made", "flush_draw", "backdoor", "none"}
        assert STREET_BOARD_LEN == {"FLOP": 3, "TURN": 4, "RIVER": 5}


class TestSituationFromDict:
    def test_well_formed_dict_parses(self):
        situation, errors = situation_from_dict(
            {"hero": ["2h", "4h"], "board": ["7h", "9h", "2c"], "street": "FLOP", "intent": "flush_draw"}
        )
        assert errors == []
        assert situation == _valid_flop()

    def test_missing_note_defaults_to_empty_string(self):
        situation, errors = situation_from_dict(
            {"hero": ["2h", "4h"], "board": ["7h", "9h", "2c"], "street": "FLOP", "intent": "flush_draw"}
        )
        assert errors == []
        assert situation is not None
        assert situation.note == ""

    def test_wrong_types_are_reported_without_raising(self):
        situation, errors = situation_from_dict({"hero": "2h4h", "board": None, "street": 3, "intent": []})
        assert situation is None
        assert len(errors) == 4  # hero, board, street, intent all faulty

    def test_invalid_situation_after_parsing_is_reported(self):
        # Well typed, but with a malformed card inside.
        situation, errors = situation_from_dict(
            {"hero": ["2h", "Zz"], "board": ["7h", "9h", "2c"], "street": "FLOP", "intent": "none"}
        )
        assert situation is None
        assert any("malformed" in e for e in errors)


class TestCanonicalKey:
    def test_same_cards_same_key_regardless_of_order(self):
        a = Situation(hero=("2h", "4h"), board=("7h", "9h", "2c"), street="FLOP", intent="none")
        b = Situation(hero=("4h", "2h"), board=("2c", "7h", "9h"), street="FLOP", intent="flush_draw")
        assert canonical_key(a) == canonical_key(b)

    def test_different_cards_different_key(self):
        a = _valid_flop()
        b = Situation(hero=("3h", "4h"), board=("7h", "9h", "2c"), street="FLOP", intent="none")
        assert canonical_key(a) != canonical_key(b)
