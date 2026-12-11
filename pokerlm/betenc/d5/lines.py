"""Token-driven script of a line (contract DC3, ranges).

`distill.prompts.script_decisions` accepts the frozen lines L1-L3 only. D5 needs the same triples for ANY legal token line (the
tokenised history of a collision group), so the replay is rewritten here, token by token, in a real `Engine`. On L1-L3 it returns
exactly what `prompts.script_decisions` returns (a judge compares them).
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

from pokerlm.table.engine import Engine

#: Cards that fill the deck behind the given board (never shown: the prompt only holds the cards dealt so far).
_FILLER = ("2c", "2d", "2h", "2s", "3c")


def _engine(hole: Sequence[str], board: Sequence[str]) -> Tuple[Engine, object]:
    hole, board = list(hole), list(board)
    if len(hole) != 2 or len(set(board + hole)) != len(board) + 2:
        raise ValueError(f"inconsistent deal: hole {hole!r}, board {board!r}")
    engine = Engine(0)
    engine.start_new_hand()
    hand = engine._hand  # the deal is replaced by the one of the tree; no other state is touched
    hand.deck_board = board + [c for c in _FILLER if c not in board + hole][: max(0, 5 - len(board))]
    return engine, hand


def token_script_decisions(
    tokens: Sequence[str], position: str, hole: Sequence[str], board: Sequence[str],
) -> List[Tuple[str, List[str], str]]:
    """The decisions of the player at `position` (`SB` or `BB`) along the token line `tokens`: `[(text, legal, token played)]`,
    one per decision, the inputs of `ranges.range_weights`. A token the engine refuses raises `ValueError`."""
    if position not in ("SB", "BB"):
        raise ValueError(f"unknown position {position!r} (expected 'SB' or 'BB')")
    engine, hand = _engine(hole, board)
    decisions: List[Tuple[str, List[str], str]] = []
    for token in tokens:
        seat = engine.to_act
        if seat is None:
            raise ValueError(f"the token {token!r} follows the end of the hand")
        if engine.cpn_view(seat)[5] == position:
            hand.hole_cards[seat] = (hole[0], hole[1])
            decisions.append((" ".join(engine.cpn_view(seat)), engine.legal_actions(seat), token))
        engine.apply_action(token)
    if len(engine.board) > len(board):
        raise ValueError(f"the line reaches a street whose card is not in the board {list(board)!r}")
    return decisions


def legal_line(tokens: Sequence[str], board: Sequence[str]) -> bool:
    """True when the engine accepts every token of the line (and the line stays inside the cards of `board`)."""
    filler = [c for c in ("Ah", "Kd", "Qs", "Jc", "Th", "9d") if c not in board][:2]
    try:
        token_script_decisions(tokens, "SB", filler, board)
        return True
    except (ValueError, KeyError, IndexError, AssertionError):
        return False


def discard_illegal(lines: Sequence[Sequence[str]], board: Sequence[str]) -> Tuple[List[Sequence[str]], int]:
    """`(kept, number discarded)`: a line the engine refuses is dropped and counted, never repaired."""
    kept = [line for line in lines if legal_line(line, board)]
    return kept, len(lines) - len(kept)
