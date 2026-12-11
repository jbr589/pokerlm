"""D5 ranges (contract DC3): the ranges the reference model believes along the TOKENISED line up to the decision.

The ranges of both seats come from the token line (the check of a bettor-second's opponent included), never from the raw
amounts: A and B share a token line (that is what a collision is), so their ranges are identical BYTE FOR BYTE. A token the engine
refuses discards the pair, which is counted (`lines.discard_illegal`).
"""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from pokerlm.betenc.d5.lines import discard_illegal, legal_line, token_script_decisions  # noqa: F401  (public API of this module)
from pokerlm.distill import ranges as _ranges

Ranges = Dict[str, Dict[str, float]]


def load_reference(checkpoint) -> Callable[[List[str]], np.ndarray]:
    """`prob_fn` of the reference checkpoint: the reader of `distill.ranges`, imported for reading only (nothing is written there)."""
    return _ranges.load_reference(checkpoint)


def line_tokens(decision) -> List[str]:
    """The tokens of `decision.context[1]` (a tuple of tuples, street after street), flattened."""
    return [token for street in decision.context[1] for token in street]


def line_ranges(prob_fn: Callable[[List[str]], np.ndarray], tokens: Sequence[str], board: Sequence[str]) -> Ranges:
    """`{"SB": {combo: weight}, "BB": {...}}`, each through `distill.ranges.range_weights` over the decisions of the seat."""
    board = list(board)
    blocked = set(board)
    combos = [c for c in _ranges.all_combos() if c[:2] not in blocked and c[2:] not in blocked]
    out: Ranges = {}
    for position in ("SB", "BB"):
        table = {c: token_script_decisions(tokens, position, [c[:2], c[2:]], board) for c in combos}
        played = [token for _, _, token in table[combos[0]]]
        if any([t for _, _, t in d] != played for d in table.values()):
            raise ValueError("the played tokens of a line differ between combos")
        out[position] = _ranges.range_weights(
            prob_fn, lambda combo, i, table=table: (table[combo][i][0], table[combo][i][1]), played, board, combos=combos,
        )
    return out


def pair_ranges(
    prob_fn: Callable[[List[str]], np.ndarray], tokens_a: Sequence[str], tokens_b: Sequence[str], board: Sequence[str],
) -> Tuple[Ranges, Ranges]:
    """One computation, returned for both members of a pair; unequal token lines raise `ValueError`."""
    if tuple(tokens_a) != tuple(tokens_b):
        raise ValueError(f"a pair shares one token line, got {list(tokens_a)!r} and {list(tokens_b)!r}")
    once = line_ranges(prob_fn, tokens_a, board)
    return once, {position: dict(weights) for position, weights in once.items()}
