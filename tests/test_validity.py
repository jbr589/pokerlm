"""Tests of the mechanical verifier of generated hands (`pokerlm/validity.py`).

Before trusting `validate_hand` on the 10,000 generated hands
(`docs/6-generation.md`), we must prove that it **bites**: that it detects
every family of fault on examples fabricated for the purpose, with no human
judge and no LLM — three cases were required from the start (a duplicated
card, a 6-card board, a check after a bet), completed here by the other
branches of the grammar ([BOS]/[EOS] envelope, street order, closing of
betting rounds, end of hand after a fold, all-in with an empty board,
etc.) — without which a regression in an uncovered branch would stay
invisible.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pokerlm import eval7_c
from pokerlm.lang.vocab import CARDS
from pokerlm.model import build_model
from pokerlm.sample import generate_batch, ids_to_tokens, truncate_at_eos
from pokerlm.validity import (
    FAILURE_CATEGORIES,
    ShowdownLine,
    ValidationResult,
    format_showdown_report,
    is_verifiable_showdown,
    parse_showdown_line,
    validate_hand,
    validate_ids,
    validate_many,
    verify_corpus_showdowns,
)

# Reduced configuration for the generation tests — same convention as
# `tests/test_model.py::SMALL`: same code, smaller tensors. An UNTRAINED
# model (random, seeded weights) is enough here: the guarantee tested
# (`TestConstrainedDecoding` below) comes from the MASK of
# `generate_batch(constrained=True)`, not from what the model has learnt — so
# it must hold even with random weights, and never depends on the trained
# checkpoint under `runs/` (gitignored, absent from a fresh clone).
_SMALL = dict(context_len=48, dim=24, n_layers=2, n_heads=2)
_CARD_SET = frozenset(CARDS)


def toks(cpn: str) -> list[str]:
    """`[BOS] ... [EOS]` envelope around a hand written by hand in CPN —
    exactly the form that `pokerlm/sample.py` produces after truncation."""
    return ["[BOS]"] + cpn.split() + ["[EOS]"]


# A real hand, valid from end to end (4 streets, showdown) — the
# "positive witness": if THIS test fails, the verifier is too strict and
# would also reject real hands, which would invalidate every measurement of
# the validity rate.
VALID_FULL_HAND = (
    "[NLH] [CASH] [200BB] [HU] [HERO] BB Ah 5d [PREFLOP] c c "
    "[FLOP] 5h 2s 2c x b_2x c [TURN] 8d x x [RIVER] 8c x x [SHOWDOWN] [WIN]"
)

# A real hand measured in `data/train.jsonl` (first 500,000 lines):
# preflop all-in, board that "runs out" without a single action — legitimate,
# not a defect (see the docstring of `_check_betting_round`).
VALID_ALLIN_RUNOUT = (
    "[NLH] [CASH] [200BB] [HU] [HERO] BB Tc Td [PREFLOP] r_3x r_9x r_27x r_200x c "
    "[FLOP] 2c 3c 6c [TURN] 5c [RIVER] 7d [SHOWDOWN] [WIN]"
)

# A real hand that ends with a preflop fold, without playing any postflop
# street — the second "positive witness".
VALID_FOLD_HAND = "[NLH] [CASH] [200BB] [HU] [HERO] BB 7s 3s [PREFLOP] r_3x f [SHOWDOWN] [LOSE]"


class TestPositiveWitnesses:
    """The verifier must NEVER reject a correctly formed hand —
    without these witnesses, a verifier that rejects everything would be
    "exact" on the fabricated cases but unusable on real outputs."""

    def test_complete_hand_valid(self) -> None:
        result = validate_hand(toks(VALID_FULL_HAND))
        assert result == ValidationResult(valid=True)

    def test_all_in_with_empty_board_is_valid(self) -> None:
        assert validate_hand(toks(VALID_ALLIN_RUNOUT)).valid is True

    def test_preflop_fold_is_valid(self) -> None:
        assert validate_hand(toks(VALID_FOLD_HAND)).valid is True

    def test_validate_ids_matches_validate_hand(self) -> None:
        from pokerlm.lang.vocab import TOKEN_TO_ID

        ids = [TOKEN_TO_ID[t] for t in toks(VALID_FULL_HAND)]
        assert validate_ids(ids) == validate_hand(toks(VALID_FULL_HAND))


class TestDuplicateCard:
    """(b) card uniqueness — required from the start."""

    def test_duplicate_hero_card(self) -> None:
        bad = VALID_FULL_HAND.replace("Ah 5d", "Ah Ah")
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "card_uniqueness"
        assert result.reason == "duplicate_card"

    def test_card_repeated_between_flop_and_turn(self) -> None:
        # Ad on the flop, then Ad again on the turn — the real case measured
        # on the generation at T=0.8 (docs/6-generation.md).
        bad = (
            "[NLH] [CASH] [200BB] [HU] [HERO] BB Kh 5h [PREFLOP] c c "
            "[FLOP] Ad 3d 6h x b_2x c [TURN] Ad x x [RIVER] 8d b_2x f [SHOWDOWN] [WIN]"
        )
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "card_uniqueness"

    def test_duplicate_card_within_the_flop(self) -> None:
        bad = (
            "[NLH] [CASH] [200BB] [HU] [HERO] SB 6c 9c [PREFLOP] c c "
            "[FLOP] 8s Ac Ac x x [SHOWDOWN] [WIN]"
        )
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "card_uniqueness"


class TestBoardSize:
    """(c) board size — 3/4/5 cumulative cards, never any other count."""

    def test_six_card_board_on_the_flop(self) -> None:
        # A 6-card flop instead of 3 — the explicitly requested case.
        bad = VALID_FULL_HAND.replace(
            "[FLOP] 5h 2s 2c x", "[FLOP] 5h 2s 2c 9h 3c 4d x"
        )
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "board_size"
        assert result.reason == "flop_size"

    def test_two_card_flop_only(self) -> None:
        bad = VALID_FULL_HAND.replace("[FLOP] 5h 2s 2c x", "[FLOP] 5h 2s x")
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "board_size"
        assert result.reason == "flop_size"

    def test_two_card_turn(self) -> None:
        bad = VALID_FULL_HAND.replace("[TURN] 8d x x", "[TURN] 8d 9d x x")
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "board_size"
        assert result.reason == "turn_size"

    def test_river_without_card(self) -> None:
        bad = VALID_FULL_HAND.replace("[RIVER] 8c x x", "[RIVER] x x")
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "board_size"
        assert result.reason == "river_size"


class TestIllegalAction:
    """(d) legality of actions — the three requested sub-rules."""

    def test_check_after_a_bet(self) -> None:
        # The explicitly requested case: a check while a bet is open.
        bad = VALID_FULL_HAND.replace(
            "[FLOP] 5h 2s 2c x b_2x c", "[FLOP] 5h 2s 2c b_2x x"
        )
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "illegal_action"
        assert result.reason == "check_after_bet"

    def test_check_forbidden_preflop(self) -> None:
        # Measured on 300,002 real hands: zero `x` preflop — the big
        # blind already acts as an open bet from the first player on.
        bad = "[NLH] [CASH] [200BB] [HU] [HERO] BB 7s 3s [PREFLOP] x [SHOWDOWN] [LOSE]"
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "illegal_action"
        assert result.reason == "check_after_bet"

    def test_two_actions_after_a_fold(self) -> None:
        # After a fold, the hand is over: no other action can follow on the
        # same street ("two consecutive actions by the same player" only
        # makes sense once the fold is excluded as a legitimate ending).
        bad = VALID_FOLD_HAND.replace("[PREFLOP] r_3x f", "[PREFLOP] r_3x f c")
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "illegal_action"
        assert result.reason == "action_after_close"

    def test_street_not_closed(self) -> None:
        # A raise never followed by an answer before the flop arrives:
        # the hand "ends" without the betting round being resolved.
        bad = VALID_FULL_HAND.replace("[PREFLOP] c c", "[PREFLOP] r_3x")
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "illegal_action"
        assert result.reason == "street_not_closed"

    def test_call_without_open_bet(self) -> None:
        bad = VALID_FULL_HAND.replace(
            "[FLOP] 5h 2s 2c x b_2x c", "[FLOP] 5h 2s 2c x c"
        )
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "illegal_action"
        assert result.reason == "call_without_bet"

    def test_bet_when_a_bet_is_already_open(self) -> None:
        # A second bet should be a raise (r_*), not a new
        # bet (b_*).
        bad = VALID_FULL_HAND.replace(
            "[FLOP] 5h 2s 2c x b_2x c", "[FLOP] 5h 2s 2c b_2x b_2x"
        )
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "illegal_action"
        assert result.reason == "bet_while_bet_open"

    def test_raise_without_prior_bet(self) -> None:
        bad = VALID_FULL_HAND.replace(
            "[FLOP] 5h 2s 2c x b_2x c", "[FLOP] 5h 2s 2c r_2x"
        )
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "illegal_action"
        assert result.reason == "raise_without_bet"


class TestGrammar:
    """(a) grammar — order metadata → hero → preflop →
    [flop → [turn → [river]]] → showdown, and the [BOS]/[EOS] envelope."""

    def test_no_bos(self) -> None:
        result = validate_hand(VALID_FULL_HAND.split() + ["[EOS]"])
        assert result.valid is False
        assert result.category == "grammar"
        assert result.reason == "bos_missing"

    def test_no_eos_truncated_generation(self) -> None:
        result = validate_hand(["[BOS]"] + VALID_FULL_HAND.split())
        assert result.valid is False
        assert result.category == "grammar"
        assert result.reason == "eos_missing"

    def test_content_after_eos(self) -> None:
        result = validate_hand(toks(VALID_FULL_HAND) + ["f"])
        assert result.valid is False
        assert result.category == "grammar"
        assert result.reason == "content_after_eos"

    def test_turn_before_flop(self) -> None:
        bad = "[NLH] [CASH] [200BB] [HU] [HERO] BB Ah 5d [PREFLOP] c c [TURN] 8d x x [SHOWDOWN] [WIN]"
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "grammar"
        assert result.reason == "street_out_of_order"

    def test_street_after_a_fold(self) -> None:
        bad = "[NLH] [CASH] [200BB] [HU] [HERO] BB 7s 3s [PREFLOP] r_3x f [FLOP] 2h 3h 4h [SHOWDOWN] [LOSE]"
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "grammar"
        assert result.reason == "street_after_fold"

    def test_missing_showdown(self) -> None:
        bad = "[NLH] [CASH] [200BB] [HU] [HERO] BB Ah 5d [PREFLOP] c c"
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "grammar"
        assert result.reason == "showdown_missing"

    def test_invalid_result(self) -> None:
        bad = VALID_FOLD_HAND.replace("[LOSE]", "[HU]")
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "grammar"
        assert result.reason == "invalid_result"

    def test_token_out_of_vocabulary(self) -> None:
        bad = VALID_FOLD_HAND.replace("r_3x", "[UNK]")
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "grammar"
        assert result.reason == "token_out_of_vocabulary"

    def test_missing_hero(self) -> None:
        bad = "[NLH] [CASH] [200BB] [HU] BB Ah 5d [PREFLOP] c c [SHOWDOWN] [WIN]"
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "grammar"
        assert result.reason == "hero_missing"

    def test_invalid_position(self) -> None:
        bad = "[NLH] [CASH] [200BB] [HU] [HERO] XX Ah 5d [PREFLOP] c c [SHOWDOWN] [WIN]"
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "grammar"
        assert result.reason == "invalid_position"

    def test_metadata_in_the_wrong_order(self) -> None:
        bad = "[CASH] [NLH] [200BB] [HU] [HERO] BB Ah 5d [PREFLOP] c c [SHOWDOWN] [WIN]"
        result = validate_hand(toks(bad))
        assert result.valid is False
        assert result.category == "grammar"
        assert result.reason == "invalid_game_type"

    def test_extra_tokens_after_the_result(self) -> None:
        result = validate_hand(toks(VALID_FOLD_HAND + " f"))
        assert result.valid is False
        assert result.category == "grammar"
        assert result.reason == "extra_tokens"


class TestValidationResultInvariants:
    def test_only_valid_categories(self) -> None:
        assert FAILURE_CATEGORIES == ("grammar", "card_uniqueness", "board_size", "illegal_action")

    def test_a_success_carries_neither_category_nor_reason(self) -> None:
        ok = validate_hand(toks(VALID_FULL_HAND))
        assert ok.category is None
        assert ok.reason is None

    def test_a_failure_always_carries_a_known_category(self) -> None:
        bad = validate_hand(toks(VALID_FULL_HAND.replace("Ah 5d", "Ah Ah")))
        assert bad.category in FAILURE_CATEGORIES
        assert bad.reason


class TestValidateMany:
    """The aggregated report — used by `python -m pokerlm sample --validate`
    and by the measurement on 10,000 hands in `docs/6-generation.md`."""

    def test_breakdown_on_a_small_fabricated_batch(self) -> None:
        hands = [
            toks(VALID_FULL_HAND),
            toks(VALID_FOLD_HAND),
            toks(VALID_FULL_HAND.replace("Ah 5d", "Ah Ah")),  # card_uniqueness
            toks(VALID_FULL_HAND.replace("[FLOP] 5h 2s 2c x", "[FLOP] 5h 2s 2c 9h 3c 4d x")),  # board_size
            toks(VALID_FULL_HAND.replace("[FLOP] 5h 2s 2c x b_2x c", "[FLOP] 5h 2s 2c b_2x x")),  # illegal_action
        ]
        report, results = validate_many(hands)
        assert report.total == 5
        assert report.valid == 2
        assert report.invalid == 3
        assert report.rate == 2 / 5
        assert report.by_category["card_uniqueness"] == 1
        assert report.by_category["board_size"] == 1
        assert report.by_category["illegal_action"] == 1
        assert len(results) == 5


class TestConstrainedDecoding:
    """`generate_batch(constrained=True)` (`pokerlm/sample.py`) masks to
    `-inf` the logit of every card already dealt in the sequence being
    generated. This test does NOT prove that the model has learnt that rule —
    it proves that the **mask** guarantees it structurally, even with
    random weights (untrained, hence independent of the checkpoint
    under `runs/`, gitignored and absent from a fresh clone) and a
    deliberately high temperature, to maximise the chances of repeating a
    card that a model left to itself would pick."""

    def _generate(self, constrained: bool, seed: int = 0, n: int = 200):
        model = build_model(seed=seed, **_SMALL)
        device = "cpu"
        generator = torch.Generator(device=device).manual_seed(seed)
        return generate_batch(
            model,
            n,
            max_new_tokens=model.config.context_len - 1,
            temperature=2.0,  # flattened distribution: maximum diversity, including the repeats we want to see blocked
            top_k=0,
            greedy=False,
            device=device,
            generator=generator,
            constrained=constrained,
        )

    def test_no_repeated_card_under_constraint(self) -> None:
        hands = self._generate(constrained=True)
        total_cards_seen = 0
        for hand_ids in hands:
            tokens = ids_to_tokens(truncate_at_eos(hand_ids))
            cards = [t for t in tokens if t in _CARD_SET]
            total_cards_seen += len(cards)
            assert len(cards) == len(set(cards)), (
                f"card repeated despite constrained decoding: {tokens!r}"
            )
        # Safeguard: without a significant number of generated cards, this test
        # would prove nothing (no chance of repeating a card to begin
        # with).
        assert total_cards_seen > 500

    def test_the_same_batch_without_constraint_does_repeat_cards(self) -> None:
        """Negative witness: without `constrained=True`, the same model and
        the same seed do produce repeats — otherwise the positive test
        above would prove nothing (a model that never repeats anything,
        constrained or not, would not be a valid test case for this
        guarantee)."""
        hands = self._generate(constrained=False)
        repeats = 0
        for hand_ids in hands:
            tokens = ids_to_tokens(truncate_at_eos(hand_ids))
            cards = [t for t in tokens if t in _CARD_SET]
            if len(cards) != len(set(cards)):
                repeats += 1
        assert repeats > 0, (
            "invalid negative witness: no repeat without constraint — "
            "the positive test proves nothing"
        )


# ── Correctness of the corpus showdowns ─────────────────────────────────────
#
# COMMITTED fixture (`tests/fixtures/corpus_showdown_sample.jsonl`), not the
# gitignored corpus (`data/*.jsonl`): a test that depends on a large file
# absent from a fresh clone would go silent. Seven
# hands fabricated by hand (13 lines, no external data), each covering a distinct pattern: correct
# showdown, correct pot split, orphan hand (no complementary seat),
# preflop fold (empty board), river fold (full board all the same),
# inconsistent pairing (different actions between the two seats), and the
# indispensable counter-example: a deliberately reversed declared result,
# which must be detected.

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "corpus_showdown_sample.jsonl"

_skip_no_c_evaluator = pytest.mark.skipif(
    not eval7_c.is_available(),
    reason=(
        f"{eval7_c.library_path()} missing — run `make -C eval "
        "libpokereval.so` to build the library before running this "
        "test (or point POKER_EVAL_DIR at a directory that contains it)."
    ),
)


class TestParseShowdownLine:
    """`parse_showdown_line` reads the RAW `text` field of the corpus (not the
    `[BOS]...[EOS]` form of `validate_hand`, and unbucketed bet sizes
    such as `r 3`) — never an exception on a malformed line."""

    def test_complete_hand_at_showdown(self) -> None:
        text = (
            "[NLH] [CASH] [200BB] [HU] [HERO] BB Ac Ad [PREFLOP] c c "
            "[FLOP] Kh Qd 2c x c [TURN] 9s x c [RIVER] 5h x x [SHOWDOWN] [WIN]"
        )
        line = parse_showdown_line(text)
        assert line == ShowdownLine(
            position="BB",
            hero_cards=("Ac", "Ad"),
            board=("Kh", "Qd", "2c", "9s", "5h"),
            folded=False,
            result="[WIN]",
        )
        assert is_verifiable_showdown(line) is True

    def test_preflop_fold_empty_board_unverifiable(self) -> None:
        text = "[NLH] [CASH] [200BB] [HU] [HERO] BB 8h 3c [PREFLOP] r 3 f [SHOWDOWN] [LOSE]"
        line = parse_showdown_line(text)
        assert line is not None
        assert line.folded is True
        assert line.board == ()
        assert is_verifiable_showdown(line) is False

    def test_fold_on_the_river_full_board_remains_unverifiable(self) -> None:
        # The board is full (5 cards) BUT the last action is a
        # fold: the declared [WIN]/[LOSE] still says nothing about the
        # strength of the hands — it is the fold, not the board size, that excludes.
        text = (
            "[NLH] [CASH] [200BB] [HU] [HERO] BB Ah 5d [PREFLOP] c c "
            "[FLOP] 5h 2s 2c x c [TURN] 8d x c [RIVER] 8c b 2 f [SHOWDOWN] [WIN]"
        )
        line = parse_showdown_line(text)
        assert line is not None
        assert len(line.board) == 5
        assert line.folded is True
        assert is_verifiable_showdown(line) is False

    def test_line_without_hero_returns_none(self) -> None:
        assert parse_showdown_line("[NLH] [CASH] [200BB] [HU] [PREFLOP] c c [SHOWDOWN] [WIN]") is None

    def test_line_without_showdown_returns_none(self) -> None:
        assert parse_showdown_line("[NLH] [CASH] [200BB] [HU] [HERO] BB Ac Ad [PREFLOP] c c") is None


@_skip_no_c_evaluator
class TestVerifyCorpusShowdowns:
    """The verifier end to end, on the committed fixture. Each
    number corresponds to a precise pattern fabricated in the fixture — see
    the comment at the top of this section."""

    def test_count_by_pattern(self) -> None:
        report = verify_corpus_showdowns(FIXTURE_PATH, require_c_evaluator=True)
        d = report.discards
        assert d.total_lines == 13
        assert d.orphan_lines == 1  # hand #3, no complementary seat
        assert d.parse_failed_pairs == 0
        assert d.inconsistent_pairs == 1  # hand #6, different actions between seats
        assert d.fold_or_incomplete_board == 2  # hands #4 (preflop) and #5 (river)
        assert report.examined == 3  # hands #1, #2, #7

    def test_zero_divergence_between_evaluators(self) -> None:
        # The instrument check: Python and C must agree on
        # ALL the examined hands, including the reversed counter-example
        # (the reversal concerns the result DECLARED by the corpus, not
        # what the evaluators compute).
        report = verify_corpus_showdowns(FIXTURE_PATH, require_c_evaluator=True)
        assert report.c_evaluator_used is True
        assert report.evaluator_divergences == 0
        assert report.evaluator_divergence_examples == []

    def test_the_pot_split_is_confirmed(self) -> None:
        # Hand #2: royal flush board for both seats — a real split.
        report = verify_corpus_showdowns(FIXTURE_PATH, require_c_evaluator=True)
        assert report.corpus_splits_total == 1
        assert report.corpus_splits_confirmed == 1

    def test_counterexample_reversed_result_is_detected(self) -> None:
        """Hand #7: KK beats 3-8 on this board beyond any dispute — but
        the fixture DECLARES the opposite (`[LOSE]` for KK, `[WIN]` for 3-8).
        This is the indispensable counter-example: the
        detector must bite on it, not let it through."""
        report = verify_corpus_showdowns(FIXTURE_PATH, require_c_evaluator=True)
        assert report.corpus_divergences == 1
        assert len(report.corpus_divergence_examples) == 1
        divergence = report.corpus_divergence_examples[0]
        assert divergence.hand_id == "7"
        assert divergence.hero_a == ("Kc", "Kd")
        assert divergence.hero_b == ("3h", "8s")
        assert divergence.corpus_result_a == "[LOSE]"
        assert divergence.py_winner == "a"  # KK really wins
        assert divergence.c_winner == "a"

    def test_format_report_contains_the_three_figures(self) -> None:
        report = verify_corpus_showdowns(FIXTURE_PATH, require_c_evaluator=True)
        text = format_showdown_report(report, title="test")
        assert "Divergences BETWEEN evaluators" in text
        assert "Divergences corpus vs evaluators" in text
        assert "[SPLIT] declared" in text
        assert "#7" in text  # the counter-example must appear in the report


class TestVerifyCorpusShowdownsWithoutCEvaluator:
    """`require_c_evaluator=True` (the default) never self-certifies with
    a single evaluator: this test does NOT depend on the presence of the C binary,
    it checks the opposite — that its absence is loud, never silent."""

    def test_raises_if_c_evaluator_missing(self, monkeypatch, tmp_path) -> None:
        monkeypatch.setenv("POKER_EVAL_DIR", str(tmp_path / "does-not-exist"))
        eval7_c._lib = None
        eval7_c._lib_path_loaded = None
        with pytest.raises(RuntimeError, match="make"):
            verify_corpus_showdowns(FIXTURE_PATH, require_c_evaluator=True)
