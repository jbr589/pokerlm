"""Judge J5 of the solver-distillation experiment: the ranges derived from the reference model.

Written BEFORE the implementation: RED until `pokerlm.distill.ranges` exists (each test imports it
inside its body). The range weight of a combo is the PRODUCT, over every decision of the player
(preflop, flop), of `P_ref(token played | prompt, combo)` where `P_ref` is the softmax at T = 1
MASKED to the legal tokens and renormalised; combos that share a card with the board weigh 0;
the weights are normalised to sum 1 and pruned below `RANGE_FLOOR = 1e-3` times the maximum.

The reference model is replaced by a DOUBLE with fixed tables (a function from prompts to full-vocab
probability rows): no checkpoint, no torch. The tables put mass on tokens that are illegal at the
decision, so that the mask and the renormalisation are visible in the weights.

Interfaces chosen by this judge (the contract of phase 3, `ranges` part):

* `RANGE_FLOOR`: `1e-3`;
* `all_combos() -> [str]`: the 1 326 two-card combos, each unordered pair once, as 4-character
  strings (`"AhKd"`);
* `range_weights(prob_fn, prompts_of, played, board, *, combos=None, floor=RANGE_FLOOR) -> {combo: w}`:
    - `prob_fn(texts) -> array (len(texts), VOCAB_SIZE)`: full-vocabulary probabilities at T = 1;
    - `prompts_of(combo, i) -> (text, legal)`: the prompt and legal tokens of the player's i-th
      decision when holding `combo`; `played[i]` is the token the player played there;
    - `board`: the cards that block combos; `combos` defaults to `all_combos()`;
    - the result holds only the combos of weight > 0 that survive the floor, the weights summing to
      1 up to the pruned mass (normalised first, then pruned).
"""

from __future__ import annotations

import numpy as np
import pytest

from pokerlm.lang.vocab import TOKEN_TO_ID, VOCAB_SIZE

LEGAL_PREFLOP = ["f", "c", "r_3x", "r_10x"]
LEGAL_FLOP = ["f", "x", "b_15x"]
PLAYED = ["r_3x", "x"]
BOARD = ["Ah", "9d", "4c", "Ts"]

# combo -> [decision 0 row, decision 1 row]; each row is an unnormalised table over tokens, with mass
# on tokens that are NOT legal (`a`, `c` at the flop) so that masking and renormalising matter.
TABLE = {
    "AhKd": [{"f": 0.0, "c": 0.0, "r_3x": 0.6, "r_10x": 0.1, "a": 0.3}, {"x": 0.6, "f": 0.1, "b_15x": 0.1, "c": 0.2}],
    "AcKs": [{"f": 0.02, "c": 0.10, "r_3x": 0.40, "r_10x": 0.08, "a": 0.40}, {"x": 0.6, "f": 0.1, "b_15x": 0.1, "c": 0.2}],
    "QsQc": [{"f": 0.1, "c": 0.2, "r_3x": 0.3, "r_10x": 0.1, "a": 0.3}, {"x": 0.5, "f": 0.2, "b_15x": 0.1, "a": 0.2}],
    "7h2d": [{"f": 0.5, "c": 0.2, "r_3x": 0.02, "r_10x": 0.0, "a": 0.28}, {"x": 0.036, "f": 0.2, "b_15x": 0.1, "c": 0.664}],
    "Jh3h": [{"f": 0.5, "c": 0.3, "r_3x": 0.0001, "r_10x": 0.1, "a": 0.0999}, {"x": 0.5, "f": 0.2, "b_15x": 0.2, "c": 0.1}],
}
COMBOS = list(TABLE)
# exact weights BEFORE normalisation: product of the masked probabilities of the two decisions
W_ACKS = (0.40 / 0.60) * (0.6 / 0.8)  # 0.5
W_QSQC = (0.3 / 0.7) * (0.5 / 0.8)  # 15/56
W_7H2D = (0.02 / 0.72) * (0.036 / 0.336)  # 3/1008, ratio 0.0059 to the maximum: above the floor
W_JH3H = (0.0001 / 0.9001) * (0.5 / 0.9)  # about 6.2e-5, ratio 1.2e-4: below the floor


def _ranges():
    from pokerlm.distill import ranges

    return ranges


def _fake_model(calls=None):
    def prob_fn(texts):
        if calls is not None:
            calls.append(list(texts))
        out = np.zeros((len(texts), VOCAB_SIZE))
        for i, text in enumerate(texts):
            combo, decision = text.split("|d")
            for token, p in TABLE[combo][int(decision)].items():
                out[i, TOKEN_TO_ID[token]] = p
        return out

    return prob_fn


def _prompts_of(combo, i):
    return f"{combo}|d{i}", (LEGAL_PREFLOP, LEGAL_FLOP)[i]


def test_j5_weights_are_the_product_of_masked_probabilities():
    """Ratios between combos are the products of the MASKED, renormalised T = 1 probabilities of the
    played tokens: AcKs 0.5, QsQc 15/56 (ratio 15/28), 7h2d 3/1008. M7b (no mask: the raw table
    entries, 0.4 x 0.6 against 0.3 x 0.5), a temperature of 0.8, and a product over one decision
    only each give another ratio."""
    r = _ranges()
    w = r.range_weights(_fake_model(), _prompts_of, PLAYED, BOARD, combos=COMBOS)
    assert w["QsQc"] / w["AcKs"] == pytest.approx(W_QSQC / W_ACKS, rel=1e-9)
    assert w["QsQc"] / w["AcKs"] == pytest.approx(15 / 28, rel=1e-9)
    assert w["7h2d"] / w["AcKs"] == pytest.approx(W_7H2D / W_ACKS, rel=1e-9)
    assert w["7h2d"] / w["AcKs"] == pytest.approx(3 / 504, rel=1e-9)


def test_j5_combos_sharing_a_card_with_the_board_get_weight_zero():
    """`AhKd` shares the ace of hearts with the board: it is absent (weight 0), although its table
    is the most favourable. M7 (a range without blocking) keeps it, and it would dominate. Without
    that card on the board it is the heaviest combo."""
    r = _ranges()
    blocked = r.range_weights(_fake_model(), _prompts_of, PLAYED, BOARD, combos=COMBOS)
    assert "AhKd" not in blocked
    open_board = r.range_weights(_fake_model(), _prompts_of, PLAYED, ["9d", "4c", "Ts", "2s"], combos=COMBOS)
    assert "AhKd" in open_board
    assert open_board["AhKd"] == max(open_board.values())
    assert open_board["AhKd"] / open_board["AcKs"] == pytest.approx((0.6 / 0.7 * 0.6 / 0.8) / W_ACKS, rel=1e-9)


def test_j5_pruning_below_range_floor_times_the_maximum():
    """`Jh3h` weighs 1.2e-4 of the maximum: pruned at the default floor 1e-3. `7h2d` weighs 5.95e-3
    of it: kept, and pruned by a floor of 1e-2. A missing pruning keeps `Jh3h`; a floor of 1e-2
    drops `7h2d`; a floor applied to the raw (not the maximum-relative) weight keeps `Jh3h`."""
    r = _ranges()
    assert r.RANGE_FLOOR == 1e-3
    w = r.range_weights(_fake_model(), _prompts_of, PLAYED, BOARD, combos=COMBOS)
    assert set(w) == {"AcKs", "QsQc", "7h2d"}
    stricter = r.range_weights(_fake_model(), _prompts_of, PLAYED, BOARD, combos=COMBOS, floor=1e-2)
    assert set(stricter) == {"AcKs", "QsQc"}
    none = r.range_weights(_fake_model(), _prompts_of, PLAYED, BOARD, combos=COMBOS, floor=0.0)
    assert set(none) == {"AcKs", "QsQc", "7h2d", "Jh3h"}
    assert none["Jh3h"] / none["AcKs"] == pytest.approx(W_JH3H / W_ACKS, rel=1e-6)


def test_j5_weights_sum_to_one_before_pruning():
    """Normalised to sum 1 per player: without pruning exactly 1; with the pruning of `Jh3h` the sum
    is 1 up to its mass (6e-5). The maximum weight is `AcKs`: 0.5 / (0.5 + 15/56 + 3/1008 + 6.2e-5)."""
    r = _ranges()
    full = r.range_weights(_fake_model(), _prompts_of, PLAYED, BOARD, combos=COMBOS, floor=0.0)
    assert sum(full.values()) == pytest.approx(1.0, abs=1e-12)
    assert full["AcKs"] == pytest.approx(W_ACKS / (W_ACKS + W_QSQC + W_7H2D + W_JH3H), rel=1e-9)
    pruned = r.range_weights(_fake_model(), _prompts_of, PLAYED, BOARD, combos=COMBOS)
    assert sum(pruned.values()) == pytest.approx(1.0, abs=2e-4)
    assert max(pruned, key=pruned.get) == "AcKs"


def test_j5_every_decision_of_the_player_counts():
    """Only the first decision: AcKs 2/3 against QsQc 3/7; only the second: 3/4 against 5/8; the two
    together 0.5 against 0.2679. A range built on the last decision alone, or on the first, fails."""
    r = _ranges()
    first = r.range_weights(_fake_model(), _prompts_of, PLAYED[:1], BOARD, combos=COMBOS, floor=0.0)
    assert first["QsQc"] / first["AcKs"] == pytest.approx((3 / 7) / (2 / 3), rel=1e-9)
    both = r.range_weights(_fake_model(), _prompts_of, PLAYED, BOARD, combos=COMBOS, floor=0.0)
    assert both["QsQc"] / both["AcKs"] == pytest.approx(15 / 28, rel=1e-9)
    assert first["QsQc"] / first["AcKs"] != pytest.approx(both["QsQc"] / both["AcKs"], rel=1e-3)


def test_j5_the_model_is_called_with_the_prompts_of_every_unblocked_combo():
    """The model double receives the prompts of the unblocked combos only (a blocked combo needs no
    forward pass), each decision's prompts are given as a list of strings (batched)."""
    r = _ranges()
    calls = []
    r.range_weights(_fake_model(calls), _prompts_of, PLAYED, BOARD, combos=COMBOS)
    seen = {text for batch in calls for text in batch}
    assert all(isinstance(batch, list) and all(isinstance(t, str) for t in batch) for batch in calls)
    assert {t.split("|")[0] for t in seen} == {"AcKs", "QsQc", "7h2d", "Jh3h"}
    assert {t.split("|")[1] for t in seen} == {"d0", "d1"}


def test_j5_all_combos_is_the_1326_unordered_pairs():
    """1 326 distinct unordered pairs of cards; on a 4-card board 1 128 combos stay unblocked, on a
    5-card board 1 081 (under a uniform model every unblocked combo has the same weight)."""
    r = _ranges()
    combos = r.all_combos()
    assert len(combos) == 1326 and len(set(combos)) == 1326
    assert len({frozenset((c[:2], c[2:])) for c in combos}) == 1326
    assert all(len(c) == 4 and c[:2] != c[2:] for c in combos)

    def uniform(texts):
        return np.full((len(texts), VOCAB_SIZE), 1.0 / VOCAB_SIZE)

    def prompts_of(combo, i):
        return combo, LEGAL_PREFLOP

    w4 = r.range_weights(uniform, prompts_of, ["c"], BOARD)
    assert len(w4) == 1128
    assert all(v == pytest.approx(1 / 1128) for v in w4.values())
    w5 = r.range_weights(uniform, prompts_of, ["c"], BOARD + ["2d"])
    assert len(w5) == 1081


def test_j5_a_played_token_that_is_illegal_for_the_combo_gives_weight_zero():
    """The masked probability of a token outside `legal` is 0, and so is the product: `QsQc` is
    shown a first decision whose legal list lacks the played `r_3x` (its table still puts 0.3 on it);
    it is absent while `AcKs` (whose weight is 0.5 before normalisation) takes the whole range.
    Mutation M7k (the zero kept at weight 1) leaves `QsQc` in with a positive weight."""
    r = _ranges()

    def prompts_of(combo, i):
        if combo == "QsQc" and i == 0:
            return f"{combo}|d{i}", ["f", "c", "r_10x"]
        return _prompts_of(combo, i)

    w = r.range_weights(_fake_model(), prompts_of, PLAYED, BOARD, combos=["AcKs", "QsQc", "7h2d"])
    assert "QsQc" not in w
    assert set(w) == {"AcKs", "7h2d"}
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-12)
    assert w["7h2d"] / w["AcKs"] == pytest.approx(3 / 504, rel=1e-9)


def test_j5_a_combo_with_no_mass_on_its_legal_tokens_gives_weight_zero():
    """Convention of the implementation (the pre-registration only says the weight is a product of
    masked probabilities): a row whose legal tokens all carry probability 0 cannot be renormalised and
    the combo weighs 0, with no NaN in the other weights. `QsQc` has legal = [`r_3x`, `c`] where its
    table puts 0.0 on both (the played `r_3x` is legal, with probability 0 too).
    Mutation M7k keeps it at weight 1."""
    r = _ranges()
    table = {"AcKs": {"r_3x": 0.5, "c": 0.5}, "QsQc": {"r_3x": 0.0, "a": 1.0}}

    def prob_fn(texts):
        out = np.zeros((len(texts), VOCAB_SIZE))
        for k, text in enumerate(texts):
            for token, p in table[text].items():
                out[k, TOKEN_TO_ID[token]] = p
        return out

    w = r.range_weights(prob_fn, lambda combo, i: (combo, ["r_3x", "c"]), ["r_3x"], BOARD, combos=["AcKs", "QsQc"])
    assert w == {"AcKs": pytest.approx(1.0)}
