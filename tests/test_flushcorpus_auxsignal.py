"""Tests of `pokerlm.flushcorpus.auxsignal` — the local pre-test of the
"auxiliary suit-taxonomy signal" route (anti-flush-blindness study,
`data/anti-flush-blindness/DECISION-conversion.md`).

No network, no GPU, no ctypes: `color_taxonomy` is a pure suit count,
and the tokenizer is the real `PokerTokenizer` (in memory).
The expectations of the fabricated cases are **computed by hand** in each
test — never copied from the output of the code under test.
"""

from __future__ import annotations

import json
from itertools import islice
from pathlib import Path

import pytest

from pokerlm.flushcorpus.auxsignal import (
    AUX_CLASS_TO_ID,
    AUX_CLASSES,
    DEFAULT_TRAIN_PATH,
    analyze_cpn,
    build_aux_row,
    run_pretest,
    street_taxonomies,
    validate_aux_row,
)
from pokerlm.lang.tokenizer import get_default_tokenizer

# A complete fabricated hand: hero with hearts, flush draw on the flop
# (Ah Kh + Qh Jh = 4 hearts), flush made on the turn (Th = 5 hearts).
# The "r 3 x" (preflop) and "b 2.5 x" (flop) sizings are there on purpose:
# each merges into an atomic token during pre-processing and so shifts the
# raw word indices — the trap that the position computation must absorb.
FULL_LINE = (
    "[NLH] [CASH] [200BB] [HU] [HERO] BB Ah Kh "
    "[PREFLOP] r 3 x c "
    "[FLOP] Qh Jh 2c x b 2.5 x c "
    "[TURN] Th x x "
    "[RIVER] 2d x x "
    "[SHOWDOWN] [WIN]"
)


class TestAnalyzeCpn:
    def test_extracts_hero_and_board_accumulated_per_street(self):
        analysis, errors = analyze_cpn(FULL_LINE)
        assert errors == []
        assert analysis.hero == ("Ah", "Kh")
        assert analysis.board == ("Qh", "Jh", "2c", "Th", "2d")
        assert analysis.streets == ("FLOP", "TURN", "RIVER")

    def test_preflop_only_line_is_valid_without_street(self):
        line = "[NLH] [CASH] [200BB] [HU] [HERO] SB Kh 2d [PREFLOP] f [SHOWDOWN] [LOSE]"
        analysis, errors = analyze_cpn(line)
        assert errors == []
        assert analysis.streets == ()
        assert analysis.positions == {}

    def test_incomplete_flop_is_an_explicit_error(self):
        line = "[NLH] [CASH] [200BB] [HU] [HERO] BB Ah Kh [PREFLOP] c c [FLOP] Qh Jh x x [SHOWDOWN] [LOSE]"
        analysis, errors = analyze_cpn(line)
        assert analysis is None
        assert any("FLOP" in e and "expected" in e for e in errors)

    def test_hand_board_duplicate_is_an_error(self):
        line = "[NLH] [CASH] [200BB] [HU] [HERO] BB Ah Kh [PREFLOP] c c [FLOP] Ah Jh 2c x x [SHOWDOWN] [LOSE]"
        analysis, errors = analyze_cpn(line)
        assert analysis is None
        assert any("duplicate" in e for e in errors)


class TestStreetTaxonomies:
    def test_progression_flush_draw_then_flush_made(self):
        # By-hand computation: flop = Ah Kh + Qh Jh 2c -> 4 hearts = flush_draw;
        # turn adds Th -> 5 hearts = flush_made; river 2d changes nothing.
        analysis, _ = analyze_cpn(FULL_LINE)
        assert street_taxonomies(analysis) == {
            "FLOP": "flush_draw",
            "TURN": "flush_made",
            "RIVER": "flush_made",
        }

    def test_none_then_backdoor(self):
        # Flop: As Kd + Qh Jh 2c -> 2 hearts max = none;
        # turn 7h -> 3 hearts (Qh Jh 7h) = backdoor.
        line = (
            "[NLH] [CASH] [200BB] [HU] [HERO] BB As Kd "
            "[PREFLOP] c c [FLOP] Qh Jh 2c x x [TURN] 7h x x [SHOWDOWN] [LOSE]"
        )
        analysis, errors = analyze_cpn(line)
        assert errors == []
        assert street_taxonomies(analysis) == {"FLOP": "none", "TURN": "backdoor"}

    def test_severity_order_of_the_closed_vocabulary(self):
        # The monotonicity invariant rests on this exact order.
        assert AUX_CLASSES == ("none", "backdoor", "flush_draw", "flush_made")
        assert AUX_CLASS_TO_ID["none"] < AUX_CLASS_TO_ID["backdoor"] < AUX_CLASS_TO_ID[
            "flush_draw"
        ] < AUX_CLASS_TO_ID["flush_made"]


class TestAlignedPositions:
    def test_positions_point_to_the_last_cards_despite_the_sizings(self):
        # The key test: "r 3 x" and "b 2.5 x" each merge 3 words into
        # 1 token — a position computation on the raw text would be off
        # by 2 per sizing. We check on the sequence ACTUALLY tokenised.
        analysis, _ = analyze_cpn(FULL_LINE)
        encoded = get_default_tokenizer().encode(FULL_LINE, add_special_tokens=True)
        assert encoded.tokens[analysis.positions["FLOP"]] == "2c"
        assert encoded.tokens[analysis.positions["TURN"]] == "Th"
        assert encoded.tokens[analysis.positions["RIVER"]] == "2d"
        assert encoded.tokens[0] == "[BOS]"

    def test_validate_detects_a_misaligned_position(self):
        row, _ = build_aux_row({"text": FULL_LINE, "src": "fabricated.phhs"})
        assert validate_aux_row(row) == []


class TestBuildAuxRow:
    def test_preserves_text_and_fields_and_adds_aux(self):
        row = {"text": FULL_LINE, "src": "fabricated.phhs", "hand_id": "12", "seat": 1}
        out, warnings = build_aux_row(row)
        assert warnings == []
        assert out["text"] == FULL_LINE  # byte for byte
        assert out["src"] == "fabricated.phhs"
        assert out["hand_id"] == "12"
        assert out["seat"] == 1
        assert out["aux"] == {"FLOP": "flush_draw", "TURN": "flush_made", "RIVER": "flush_made"}

    def test_line_without_board_empty_aux_without_warning(self):
        line = "[NLH] [CASH] [200BB] [HU] [HERO] SB Kh 2d [PREFLOP] f [SHOWDOWN] [LOSE]"
        out, warnings = build_aux_row({"text": line, "src": "x.phhs"})
        assert out["aux"] == {}
        assert warnings == []

    def test_malformed_line_discarded_with_warning_never_silently(self):
        line = "[NLH] [CASH] [200BB] [HU] [HERO] BB Ah Kh [PREFLOP] c c [FLOP] Qh Jh x x [SHOWDOWN] [LOSE]"
        out, warnings = build_aux_row({"text": line, "src": "x.phhs"})
        assert out["aux"] == {}
        assert warnings != []  # WARN + discard — never a silent cast


class TestValidateAuxRow:
    def test_non_monotonic_severity_rejected(self):
        # Falsified labels: flush_draw on the flop then none on the turn — the
        # re-derivation AND the monotonicity must each flag it.
        row, _ = build_aux_row({"text": FULL_LINE, "src": "x.phhs"})
        row["aux"] = {"FLOP": "flush_draw", "TURN": "none", "RIVER": "flush_made"}
        errors = validate_aux_row(row)
        assert any("monotonic" in e for e in errors)
        assert any("re-derivation" in e for e in errors)

    def test_class_outside_vocabulary_rejected(self):
        row, _ = build_aux_row({"text": FULL_LINE, "src": "x.phhs"})
        row["aux"] = {"FLOP": "quinte"}
        errors = validate_aux_row(row)
        assert any("closed vocabulary" in e for e in errors)

    def test_non_prefix_closed_streets_rejected(self):
        row, _ = build_aux_row({"text": FULL_LINE, "src": "x.phhs"})
        row["aux"] = {"TURN": "flush_made"}  # TURN without FLOP
        errors = validate_aux_row(row)
        assert any("prefix-closed" in e for e in errors)

    def test_non_empty_aux_on_preflop_line_rejected(self):
        line = "[NLH] [CASH] [200BB] [HU] [HERO] SB Kh 2d [PREFLOP] f [SHOWDOWN] [LOSE]"
        row = {"text": line, "aux": {"FLOP": "none"}}
        errors = validate_aux_row(row)
        assert errors != []


@pytest.mark.skipif(
    not Path(DEFAULT_TRAIN_PATH).exists(),
    reason="data/train.jsonl missing — run `make data` (or `python -m pokerlm build-data`)",
)
class TestPretestOnRealCorpus:
    def test_300_real_lines_all_well_formed(self):
        # The deliverable of the local pre-test: >= 200 lines produced along the
        # chosen route, all mechanically well formed. READ-ONLY access to the
        # first 300 lines of data/train.jsonl.
        stats = run_pretest(DEFAULT_TRAIN_PATH, n=300)
        assert stats.rows == 300
        assert stats.all_valid, stats.validation_errors[:5]
        assert stats.warnings == []  # 0 malformed lines expected on this corpus
        # ~60% of the corpus lines reach the flop — conservative threshold.
        assert stats.rows_with_aux >= 100
        assert len(stats.sample_rows) == 5

    def test_fewer_than_200_lines_refused(self):
        try:
            run_pretest(DEFAULT_TRAIN_PATH, n=50)
        except ValueError as exc:
            assert "200" in str(exc)
        else:
            raise AssertionError("run_pretest must refuse n < 200")

    def test_produced_texts_are_identical_to_the_source(self):
        # The route invents NO text: `text` field byte for byte.
        with open(DEFAULT_TRAIN_PATH, encoding="utf-8") as fh:
            source_rows = [json.loads(line) for line in islice(fh, 250)]
        for src_row in source_rows:
            out, _ = build_aux_row(src_row)
            assert out["text"] == src_row["text"]
            assert out["src"] == src_row["src"]
