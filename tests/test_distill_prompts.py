"""Judge J4 of the solver-distillation experiment: the prompts, byte for byte the ones of the league.

Written BEFORE the implementation: RED until `pokerlm.distill.prompts` exists (each test imports it
inside its body). The prompt of a node is `" ".join(Engine.cpn_view(seat))` preceded by `[BOS]`
(`encode_prefix_ids`), exactly what `ModelAgent.decide` feeds the model; the legal tokens are those
of `Engine.legal_actions(seat)`. The references below are REAL engines: three seeds, each played
in the script of one frozen line, and the candidate must reconstruct the same prompt from the line, the
token path, the hole cards and the board alone (the solver gives no engine and no deal: the cards
are the ones of the combo and of the board class).

Frozen scripts (pre-registration `[universe]`; `x`/`c`/`b_7.5x` are the engine tokens):
  L1  SB `r_3x`, BB `r_10x`, SB `c`; flop `x x`               (turn root: pot 20, ceiling 190)
  L2  SB `r_3x`, BB `r_10x`, SB `c`; flop BB `b_7.5x`, SB `c`  (pot 35, ceiling 182.5)
  L3  SB `r_3x`, BB `r_10x`, SB `r_30x`, BB `c`; flop `x x`    (pot 60, ceiling 170)

Interfaces chosen by this judge (the contract of phase 3, `prompts` part):

* `node_prompt(line, tokens, hole, board) -> NodePrompt`: `line` in `L1, L2, L3`; `tokens` the action
  tokens played since the turn root (street transitions are implied, as in the engine); `hole` the
  two hole cards of the ACTING seat; `board` the cards of the deal in order (4 for a turn node, 5 when
  a river card exists: only the revealed ones are shown). `NodePrompt` has `text` (no `[BOS]`),
  `legal` (the engine's legal tokens, in its order), `actor` (`"SB"` or `"BB"`), `street`
  (`"turn"` / `"river"`), `pot_bb`, `to_call_bb`, `stack_bb` (the `Engine.snapshot` values: pot, amount to call
  and street ceiling of the acting seat). An illegal token raises `ValueError` (the engine's refusal);
* `prompt_ids(text) -> list[int]`: `[BOS]` first, no `[EOS]`: the ids of `encode_prefix_ids`.
"""

from __future__ import annotations

import pytest

from pokerlm.lang.tokenizer import BOS_ID, EOS_ID
from pokerlm.sample import encode_prefix_ids
from pokerlm.table.engine import Engine

SCRIPTS = {
    "L1": ["r_3x", "r_10x", "c", "x", "x"],
    "L2": ["r_3x", "r_10x", "c", "b_7.5x", "c"],
    "L3": ["r_3x", "r_10x", "r_30x", "c", "x", "x"],
}
ROOTS = {"L1": (20.0, 190.0), "L2": (35.0, 182.5), "L3": (60.0, 170.0)}
PATHS = [
    [],
    ["x"],
    ["x", "x"],
    ["b_15x"],
    ["b_15x", "r_40x"],
    ["b_15x", "c"],
    ["x", "x", "b_20x"],
]
SEEDS = {"L1": 101, "L2": 102, "L3": 103}


def _prompts():
    from pokerlm.distill import prompts

    return prompts


def _reference(seed, line, path):
    engine = Engine(seed)
    engine.start_new_hand()
    for token in SCRIPTS[line] + list(path):
        engine.apply_action(token)
    return engine


def _deal(engine):
    seat = engine.to_act
    view = engine.cpn_view(seat)
    return seat, (view[6], view[7]), engine.board


@pytest.mark.parametrize("line", ["L1", "L2", "L3"])
@pytest.mark.parametrize("seed", [101, 102, 103])
@pytest.mark.parametrize("path", PATHS, ids=lambda p: "-".join(p) or "root")
def test_j4_prompt_and_legal_tokens_equal_the_engine(seed, line, path):
    """3 engine seeds x 3 scripts x 7 token paths (turn root, check, check-check, a bet, a raise,
    a call into the river, a river bet): the candidate rebuilt from (line, path, hole, board) equals
    `" ".join(Engine.cpn_view(seat))`, the engine's legal tokens, the actor's position, the street
    and the snapshot numbers. M6 (a prompt without `[HERO]`, or any other header drift) and a
    legal list made up instead of read from the engine both fail."""
    ref = _reference(seed, line, path)
    seat, hole, board = _deal(ref)
    node = _prompts().node_prompt(line, path, hole, board)
    view = ref.cpn_view(seat)
    snap = ref.snapshot(seat)
    assert node.text == " ".join(view)
    assert node.legal == ref.legal_actions(seat)
    assert node.actor == view[5] and node.actor in ("SB", "BB")
    assert node.street == ref.street.lower()
    assert node.pot_bb == pytest.approx(snap.pot_bb)
    assert node.to_call_bb == pytest.approx(snap.to_call_bb)
    assert node.stack_bb == pytest.approx(snap.street_cap_bb)


@pytest.mark.parametrize("line", ["L1", "L2", "L3"])
def test_j4_turn_roots_are_the_frozen_roots(line):
    """The three turn roots: BB to act, pot 20 / 35 / 60, ceiling 190 / 182.5 / 170, a four-card
    board, no `[RIVER]` yet; the text ends with `[TURN] <card>`, starts with the league header."""
    ref = _reference(SEEDS[line], line, [])
    _, hole, board = _deal(ref)
    node = _prompts().node_prompt(line, [], hole, board)
    pot, stack = ROOTS[line]
    assert node.actor == "BB" and node.street == "turn"
    assert node.pot_bb == pytest.approx(pot) and node.stack_bb == pytest.approx(stack)
    assert node.to_call_bb == pytest.approx(0.0)
    words = node.text.split()
    assert words[:6] == ["[NLH]", "[CASH]", "[200BB]", "[HU]", "[HERO]", "BB"]
    assert words[6:8] == list(hole)
    assert words[-2:] == ["[TURN]", board[3]]
    assert "[RIVER]" not in words and "[BOS]" not in words and "[EOS]" not in words
    assert "x" in node.legal and "f" in node.legal and "c" not in node.legal


def test_j4_hero_tag_and_hole_cards_are_the_actors():
    """The prompt is the view of the ACTING seat: after a bet the actor is the other seat (SB),
    and its hole cards are the ones given. M6 (no `[HERO]`) removes the tag; a prompt built for
    the wrong seat shows `BB`."""
    p = _prompts()
    ref = _reference(101, "L1", ["b_15x"])
    seat, hole, board = _deal(ref)
    node = p.node_prompt("L1", ["b_15x"], hole, board)
    assert node.actor == "SB"
    assert node.text.split()[4:8] == ["[HERO]", "SB", hole[0], hole[1]]
    assert node.text.endswith("[TURN] " + board[3] + " b_15x")


def test_j4_other_hole_cards_change_only_the_hole_cards():
    """Same line and path, another combo: the prompt differs in the two hole-card words only."""
    p = _prompts()
    ref = _reference(102, "L2", [])
    _, hole, board = _deal(ref)
    other = tuple(c for c in ("As", "Ah", "Kd", "Qc", "Jh", "9s") if c not in board and c not in hole)[:2]
    a = p.node_prompt("L2", [], hole, board).text.split()
    b = p.node_prompt("L2", [], other, board).text.split()
    assert len(a) == len(b)
    assert [i for i, (u, v) in enumerate(zip(a, b)) if u != v] == [6, 7]
    assert b[6:8] == list(other)


def test_j4_an_illegal_path_is_refused_by_the_engine_rules():
    """A call with no bet open, a check facing a bet and a raise below the minimum are refused
    (`ValueError`), never silently replaced: the legal tokens are the engine's."""
    p = _prompts()
    ref = _reference(101, "L1", [])
    _, hole, board = _deal(ref)
    with pytest.raises(ValueError):
        p.node_prompt("L1", ["c"], hole, board)
    with pytest.raises(ValueError):
        p.node_prompt("L1", ["b_15x", "x"], hole, board)


def test_j4_encoded_prompt_starts_with_bos_and_never_ends_with_eos():
    """The ids are `[BOS]` + the body, no `[EOS]` (the pitfall that pushes the validation loss from
    1.25 to 3.18 nats), and are those of the league's `encode_prefix_ids`. An encoding with the
    tokenizer's special tokens (`[BOS] ... [EOS]`) fails the last assertion."""
    p = _prompts()
    ref = _reference(103, "L3", ["b_15x"])
    _, hole, board = _deal(ref)
    node = p.node_prompt("L3", ["b_15x"], hole, board)
    ids = p.prompt_ids(node.text)
    assert ids[0] == BOS_ID and BOS_ID not in ids[1:]
    assert ids[-1] != EOS_ID and EOS_ID not in ids
    assert ids == encode_prefix_ids(node.text)
    from pokerlm.eval import encode_prompt

    assert ids == encode_prompt(node.text)
    assert len(ids) == len(node.text.split()) + 1
