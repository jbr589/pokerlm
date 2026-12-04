"""Heads-up showdown: two independent evaluators, never a crash.

This module has a single job: say, for TWO 7-card hands (2 hole cards
+ 5 board cards), which one wins — or whether the pot is split. It knows
nothing of the table, the bets, or the CPN tokens: `pokerlm.table.engine` calls it
only at the very end of a hand that went to showdown.

# The fallback, never the crash

`pokerlm.eval7_c.eval7_c` (C, `eval/`) is used when
`is_available()` — 5 to 9x faster than the Python alternative. Otherwise,
**immediate and silent** fallback to `pokerlm.equity.eval7` (Python, already
proven against `eval7_reference` in `tests/test_eval.py`). Neither
branch may ever crash a hand: a showdown is the very last step of an
interactive game, and not the moment to blow up.

# The reversed-direction trap

The two evaluators rank in OPPOSITE directions:

- `eval7_c.eval7_c` returns a DAG class `1..7462` where **1 = the best
  hand** (smaller = better);
- `equity.eval7` returns an integer where **larger = better hand**.

Mixing the two up would simply invert the winner on every
hand where the categories differ — this module encapsulates the comparison so
that this trap only has to be solved once, here, never in
`engine.py`.

`from . import eval7_c as _eval7_c` (the MODULE, not a function imported
by name) is deliberate: `tests/test_table_engine.py` must be able to force the
fallback path via `monkeypatch.setattr(pokerlm.eval7_c, "is_available", ...)`
without this module having frozen a reference to the function as it was at
import time.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .. import eval7_c as _eval7_c
from ..equity import card_index, eval7 as _eval7_py


def determine_winner(
    hero_cards: Sequence[str], villain_cards: Sequence[str], board: Sequence[str]
) -> Optional[int]:
    """Compares the 7-card hands of the two seats (2 hole cards + the
    5 board cards, complete — never called before the river).

    Returns `0` if `hero_cards` wins, `1` if `villain_cards` wins, `None` on
    a split. "0"/"1" are NOT table seats — it is up to the caller
    (`engine.py`) to know which cards it passed in first and second
    position.
    """
    if len(hero_cards) != 2 or len(villain_cards) != 2:
        raise ValueError("2 hole cards expected per seat")
    if len(board) != 5:
        raise ValueError(f"board incomplete for a showdown: {len(board)} card(s), 5 expected")

    board_idx = [card_index(c) for c in board]
    hero7 = [card_index(c) for c in hero_cards] + board_idx
    villain7 = [card_index(c) for c in villain_cards] + board_idx

    if _eval7_c.is_available():
        combined = np.array([hero7, villain7], dtype=np.uint8)
        classes = _eval7_c.eval7_c(combined)
        # INVERTED direction here: SMALLER = better hand (see the module docstring).
        if classes[0] < classes[1]:
            return 0
        if classes[0] > classes[1]:
            return 1
        return None

    arr = np.array([hero7, villain7], dtype=np.int64)
    scores = _eval7_py(arr)
    if scores[0] > scores[1]:
        return 0
    if scores[0] < scores[1]:
        return 1
    return None


__all__ = ["determine_winner"]
