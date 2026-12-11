"""Judge DJ5 (D5, ranges) of `pokerlm.betenc.d5.ranges` (contract DC3).

`prompts.script_decisions` accepts only the lines L1-L3 (the `prompts` module): D5 needs a script driven by TOKENS. The ranges of
both seats are the ranges the reference model believes along the TOKENISED line up to the decision, the check of the
bettor-second included (the responder acts, by a check, before the bettor bets). A and B share a token line (that is what
a collision is): their ranges are IDENTICAL BYTE FOR BYTE and never derived from the raw amounts. A token the engine
refuses discards the pair, which is counted.

API pinned by these judges (module `pokerlm.betenc.d5.ranges`):

- `token_script_decisions(tokens, position, hole, board) -> [(text, legal, played)]` (the same triples as
  `prompts.script_decisions`, for any legal token line);
- `line_tokens(decision) -> list[str]`: the tokens of `decision.context[1]` flattened, street after street;
- `line_ranges(prob_fn, tokens, board) -> {"SB": {combo: weight}, "BB": {...}}` through `ranges.range_weights`;
- `pair_ranges(prob_fn, tokens_a, tokens_b, board) -> (ranges_a, ranges_b)`: one computation, returned for both; unequal
  token lines raise `ValueError`;
- `legal_line(tokens, board) -> bool` and `discard_illegal(lines, board) -> (kept, n_discarded)`.

Mutations these judges must catch: ranges drawn from the raw amounts, the responder's check omitted, a refused token
not counted.
"""

from __future__ import annotations

import zlib

import numpy as np
import pytest

from pokerlm.benchhu import collide
from pokerlm.betenc.d5 import ranges as RG
from pokerlm.distill import prompts
from pokerlm.lang.vocab import TOKEN_TO_ID

BOARD = ["2c", "7d", "9h", "Ks"]
LINE = ("r_10x", "c", "x", "x", "x", "b_15x")
HOLE = ["Ah", "Kd"]


def _prob_fn(seen=None):
    """A stand-in for the reference model: a fixed distribution per prompt text (a function of the text only)."""
    def fn(texts):
        if seen is not None:
            seen.extend(texts)
        return np.stack([np.random.default_rng(zlib.crc32(t.encode())).dirichlet(np.ones(len(TOKEN_TO_ID))) for t in texts])
    return fn


@pytest.mark.parametrize("line", ["L1", "L2", "L3"])
@pytest.mark.parametrize("position", ["SB", "BB"])
def test_token_script_equals_script_decisions_on_l1_l2_l3(line, position):
    """For the frozen lines the token script returns EXACTLY the triples of `prompts.script_decisions`."""
    got = RG.token_script_decisions(prompts.SCRIPTS[line], position, HOLE, BOARD)
    assert got == prompts.script_decisions(line, position, HOLE, BOARD)


def test_token_script_literal_played_tokens_of_l1_l2_l3():
    """Literal triples' third element, so the equality above cannot hide a shared bug."""
    played = lambda line, pos: [t[2] for t in RG.token_script_decisions(prompts.SCRIPTS[line], pos, HOLE, BOARD)]
    assert played("L1", "SB") == ["r_3x", "c", "x"] and played("L1", "BB") == ["r_10x", "x"]
    assert played("L2", "BB") == ["r_10x", "b_7.5x"] and played("L3", "SB") == ["r_3x", "r_30x", "x"]


def test_token_script_on_a_line_outside_l1_l3_includes_the_check_of_the_responder():
    """Line `r_10x c x x x b_15x`: SB plays `r_10x`, `x`, `b_15x`; BB plays `c`, `x`, `x` (the last is the check that
    precedes the bet). Mutation: the responder's turn check omitted."""
    sb = RG.token_script_decisions(LINE, "SB", HOLE, BOARD)
    bb = RG.token_script_decisions(LINE, "BB", HOLE, BOARD)
    assert [t[2] for t in sb] == ["r_10x", "x", "b_15x"]
    assert [t[2] for t in bb] == ["c", "x", "x"]
    assert bb[2][0] == "[NLH] [CASH] [200BB] [HU] [HERO] BB Ah Kd [PREFLOP] r_10x c [FLOP] 2c 7d 9h x x [TURN] Ks"
    assert "x" in bb[2][1] and "b_15x" in bb[2][1]


def _decisions(bets):
    rows = []
    for i, bet in enumerate(bets):
        text = ("[NLH] [CASH] [200BB] [HU] [HERO] SB Ah Kd [PREFLOP] r 10 x c [FLOP] 2c 7d 9h x x [TURN] Ks x b "
                f"{bet:g} x f")
        rows.append({"text": text, "src": f"m{i}fwd.phhs", "hand_id": f"h{i}", "seat": 0})
    return list(collide.collect(rows).decisions["S2"].values())


def test_line_tokens_come_from_the_tokenised_context_not_the_raw_amounts():
    """Two decisions with different RAW bets (14.5 and 15.5 BB) share the token line. Mutation: the ranges built from the
    raw amounts (the two lines would differ)."""
    a, b = _decisions([14.5, 15.5])
    assert a.raw != b.raw
    assert RG.line_tokens(a) == RG.line_tokens(b) == list(LINE)


@pytest.fixture(scope="module")
def built():
    seen = []
    out = RG.line_ranges(_prob_fn(seen), LINE, BOARD)
    return out, seen


def test_line_ranges_are_normalised_blocked_and_pruned(built):
    out, _ = built
    for position in ("SB", "BB"):
        r = out[position]
        assert r and 0.9 < sum(r.values()) <= 1.0 + 1e-9   # normalised to 1, then pruned below 1e-3 x max
        assert all(c[:2] not in BOARD and c[2:] not in BOARD for c in r)
        assert min(r.values()) >= 1e-3 * max(r.values()) - 1e-12


def test_the_responders_turn_check_is_asked_of_the_model(built):
    """The prompt of the BB check on the turn (ending `[TURN] Ks`) is part of the BB range computation: that is how the
    range of the bettor-second's opponent reflects its own check."""
    _, seen = built
    assert any("[HERO] BB" in t and t.endswith("[TURN] Ks") for t in seen)


def test_pair_ranges_are_identical_to_the_byte():
    a, b = RG.pair_ranges(_prob_fn(), LINE, LINE, BOARD)
    assert repr(a) == repr(b) and a == b and a["SB"] and a["BB"]
    with pytest.raises(ValueError):
        RG.pair_ranges(_prob_fn(), LINE, LINE[:-1] + ("b_20x",), BOARD)


def test_a_refused_token_discards_the_pair_and_is_counted():
    """`zzz` is no token and `b_7.5x` after a call on the flop is not legal there: both lines are refused, counted."""
    assert RG.legal_line(LINE, BOARD) is True
    assert RG.legal_line(("r_10x", "zzz"), BOARD) is False
    kept, discarded = RG.discard_illegal([LINE, ("r_10x", "zzz"), LINE, ("r_10x", "c", "b_7.5x", "b_7.5x")], BOARD)
    assert kept == [LINE, LINE] and discarded == 2
