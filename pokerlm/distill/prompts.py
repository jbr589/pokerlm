"""The prompt of a node, byte for byte the one the league feeds the model.

A solved tree gives no engine and no deal: the prompt is rebuilt by replaying, in a real `Engine`, the
script of the frozen line and the tokens played since the turn root, with the board of the board class and
the hole cards of the combo. The text is `" ".join(Engine.cpn_view(seat))`, the legal tokens are those of
`Engine.legal_actions(seat)`, and the encoding is `sample.encode_prefix_ids` (`[BOS]` first, no `[EOS]`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from pokerlm.sample import encode_prefix_ids
from pokerlm.table.engine import Engine

# Tokens played from the start of the hand to the turn root, per frozen line.
SCRIPTS = {
    "L1": ("r_3x", "r_10x", "c", "x", "x"),
    "L2": ("r_3x", "r_10x", "c", "b_7.5x", "c"),
    "L3": ("r_3x", "r_10x", "r_30x", "c", "x", "x"),
}


@dataclass(frozen=True)
class NodePrompt:
    text: str
    legal: List[str]
    actor: str
    street: str
    pot_bb: float
    to_call_bb: float
    stack_bb: float


def node_prompt(line: str, tokens: Sequence[str], hole: Sequence[str], board: Sequence[str]) -> NodePrompt:
    """The prompt of the node reached from the turn root of `line` by `tokens`.

    `hole`: the two hole cards of the ACTING seat; `board`: the cards of the deal in order (flop, turn, then
    river if it exists). An illegal token raises `ValueError` (the refusal of the engine)."""
    if line not in SCRIPTS:
        raise ValueError(f"unknown line {line!r} (expected one of {sorted(SCRIPTS)})")
    hole = list(hole)
    board = list(board)
    if len(hole) != 2 or len(set(hole)) != 2 or len(board) not in (4, 5) or len(set(board + hole)) != len(board) + 2:
        raise ValueError(f"inconsistent deal: hole {hole!r}, board {board!r}")
    engine = Engine(0)
    engine.start_new_hand()
    hand = engine._hand  # the deal is replaced by the one of the board class; no other state is touched
    hand.deck_board = board + [c for c in ("2c", "2d", "2h", "2s", "3c") if c not in board + hole][: 5 - len(board)]
    for token in (*SCRIPTS[line], *tokens):
        engine.apply_action(token)
    seat = engine.to_act
    if seat is None:
        raise ValueError(f"the tokens {list(tokens)!r} end the hand: no node to act at")
    if len(engine.board) > len(board):
        raise ValueError(f"the path reaches a street whose card is not in the board {board!r}")
    hand.hole_cards[seat] = (hole[0], hole[1])
    view = engine.cpn_view(seat)
    snap = engine.snapshot(seat)
    return NodePrompt(
        text=" ".join(view),
        legal=engine.legal_actions(seat),
        actor=view[5],
        street=engine.street.lower(),
        pot_bb=snap.pot_bb,
        to_call_bb=snap.to_call_bb,
        stack_bb=snap.street_cap_bb,
    )


def script_decisions(line: str, position: str, hole: Sequence[str], board: Sequence[str]) -> List[Tuple[str, List[str], str]]:
    """The decisions of the player at `position` (`SB` or `BB`) along the frozen script of `line`.

    Returns `[(text, legal, token played)]`, one per decision, preflop then flop: the inputs of
    `ranges.range_weights` (`prompts_of(combo, i) = decisions[i][:2]`, `played[i] = decisions[i][2]`)."""
    if line not in SCRIPTS:
        raise ValueError(f"unknown line {line!r} (expected one of {sorted(SCRIPTS)})")
    if position not in ("SB", "BB"):
        raise ValueError(f"unknown position {position!r} (expected 'SB' or 'BB')")
    hole, board = list(hole), list(board)
    if len(hole) != 2 or len(set(board + hole)) != len(board) + 2:
        raise ValueError(f"inconsistent deal: hole {hole!r}, board {board!r}")
    engine = Engine(0)
    engine.start_new_hand()
    hand = engine._hand
    hand.deck_board = board + [c for c in ("2c", "2d", "2h", "2s", "3c") if c not in board + hole][: 5 - len(board)]
    decisions: List[Tuple[str, List[str], str]] = []
    for token in SCRIPTS[line]:
        seat = engine.to_act
        if (engine.cpn_view(seat)[5]) == position:
            hand.hole_cards[seat] = (hole[0], hole[1])
            decisions.append((" ".join(engine.cpn_view(seat)), engine.legal_actions(seat), token))
        engine.apply_action(token)
    return decisions


def prompt_ids(text: str) -> List[int]:
    """`[BOS]` + the body, no `[EOS]`: the ids of `encode_prefix_ids`, as the league encodes a prompt."""
    return encode_prefix_ids(text)
