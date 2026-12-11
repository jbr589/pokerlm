"""The opponents of the benchmark (contract BC6): three bots OUTSIDE `rulebots.PROFILES`.

Instances of `pokerlm.exploit.bots.ExploitBotAgent(name, params=..., index=...)` with their parameters written here and
in `data/bench-hu-v1/protocol.toml`, their stream indices distinct from every existing stream (profiles 0-2, exploit
bots 3-5). The base is `tight-aggressive`:

- `bluff-lo`: the base with `bluff 0.00` (stream 6);
- `bluff-hi`: the base with `bluff 0.30` (stream 7): the diagnostic differs from `bluff-lo` by the bluff frequency alone;
- `overbet-polar`: the reserved profile of another family (very large sizings, polarised value and bluffs), stream 8,
  played once, at the test.

They are not added to `PROFILES` nor to `EXPLOIT_BOT_PARAMS`: that would change the hash of the league report and of
the exploit campaign. `bots_params_sha256()` reads the tables at call time.
"""

from __future__ import annotations

import hashlib
import json
from typing import Dict

from pokerlm.exploit.bots import ExploitBotAgent
from pokerlm.league import rulebots
from pokerlm.league.rulebots import PREFLOP_EQUITY, PROFILES, RuleBotAgent

_BASE: Dict[str, float] = {
    "open": 0.30, "continue": 0.15, "reraise": 0.08, "sb_raise": 0.30, "value": 0.62, "value_raise": 0.62,
    "call_margin": 0.00, "bet_pot_fraction": 0.66, "raise_multiple": 3.0, "mc_samples": 1000,
}

BOT_PARAMS: Dict[str, Dict[str, float]] = {
    "bluff-lo": {**_BASE, "bluff": 0.00},
    "bluff-hi": {**_BASE, "bluff": 0.30},
    "overbet-polar": {
        "open": 0.50, "continue": 0.28, "reraise": 0.12, "sb_raise": 0.50, "value": 0.58, "value_raise": 0.72,
        "call_margin": -0.03, "bluff": 0.18, "bet_pot_fraction": 1.50, "raise_multiple": 4.0, "mc_samples": 1000,
    },
}

BOT_INDEX: Dict[str, int] = {"bluff-lo": 6, "bluff-hi": 7, "overbet-polar": 8}

#: The opponents of the pilot and of the follow-up, in the order of the protocol; the reserved profile is the test's.
DEVELOPMENT_OPPONENTS = ("tight-aggressive", "maniac", "bluff-lo", "bluff-hi")
RESERVED_OPPONENT = "overbet-polar"


def bots_params_sha256() -> str:
    """SHA-256 of what decides what these bots play, read at call time: parameters, stream indices, the frozen
    preflop table and the two constants shared with the profiles."""
    payload = json.dumps(
        {
            "params": BOT_PARAMS,
            "index": BOT_INDEX,
            "preflop_equity": PREFLOP_EQUITY,
            "open_to_bb": rulebots.OPEN_TO_BB,
            "max_bot_raises": rulebots.MAX_BOT_RAISES,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_bot(name: str) -> ExploitBotAgent:
    """The seat of one of the three opponents of the benchmark."""
    if name not in BOT_PARAMS:
        raise ValueError(f"unknown benchmark bot: {name!r} (expected among {sorted(BOT_PARAMS)})")
    return ExploitBotAgent(name, params=BOT_PARAMS[name], index=BOT_INDEX[name])


def make_opponent(name: str):
    """A seat of the benchmark: a league profile (`tight-aggressive`, `maniac`, ...) or one of the three bots."""
    if name in PROFILES:
        return RuleBotAgent(name)
    return make_bot(name)


__all__ = [
    "BOT_INDEX", "BOT_PARAMS", "DEVELOPMENT_OPPONENTS", "RESERVED_OPPONENT", "bots_params_sha256", "make_bot",
    "make_opponent",
]
