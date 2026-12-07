"""Legal tokens at a preflop decision point, from a raw corpus prefix.

`legal_from_prefix(raw_prefix)` replays the preflop betting of a **raw**
heads-up prefix (`... [HERO] SB Ah Kd [PREFLOP] c r 4 x`, sizings as in the corpus:
`r <amount> x`, amount = raise-to in big blinds) with the same accounting as
`tests/test_table_sizing.py::_replay`, and returns the tokens
`pokerlm.table.engine.Engine.legal_actions` would offer to the seat whose turn
it is. The engine cannot be asked to *pose* a situation (its deck is random),
hence this adapter; `crosscheck_against_engine` proves the two agree on
engine-played hands.

Pure Python, no I/O. Preflop only: any other street is refused.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from typing import List, Sequence

from pokerlm.table.sizing import BB_BUCKETS, legal_sizing_tokens

STACK_BB = 200.0
SMALL_BLIND_BB = 0.5
BIG_BLIND_BB = 1.0
EPS = 1e-6

_STREET_TAGS = ("[FLOP]", "[TURN]", "[RIVER]", "[SHOWDOWN]")
_BUCKET_VALUE = {f"r_{label}": float(value) for value, label in BB_BUCKETS}


@dataclass(frozen=True)
class PreflopState:
    """State of the preflop betting after a sequence of actions."""

    actions: tuple  # normalised: ("f",) / ("c",) / ("r", amount) tuples
    street_in: tuple  # chips each seat has committed (index 0 = SB, 1 = BB)
    level: float  # current bet to match
    last_raise: float  # size of the last raise increment
    turn: int  # 0 = SB, 1 = BB: whose turn it is (meaningless if `closed`)
    option_pending: bool  # the big-blind option is still open
    closed: bool  # the betting is over (fold or closing call)
    folded: bool

    @property
    def to_call(self) -> float:
        return max(0.0, self.level - self.street_in[self.turn])

    @property
    def n_raises(self) -> int:
        return sum(1 for a in self.actions if a[0] == "r")


def split_prefix(raw_prefix: str) -> tuple:
    """Split a raw prefix into (header tokens, preflop action tokens).

    The prefix must end inside the `[PREFLOP]` street (no later street tag)."""
    toks = raw_prefix.split()
    if "[PREFLOP]" not in toks:
        raise ValueError("prefix has no [PREFLOP] tag")
    i = toks.index("[PREFLOP]")
    actions = toks[i + 1:]
    for t in actions:
        if t in _STREET_TAGS:
            raise ValueError(f"prefix goes past the preflop street: {t}")
    return toks[:i], actions


def parse_actions(tokens: Sequence[str]) -> List[tuple]:
    """Raw action tokens -> normalised actions.

    Accepts `f`, `c`, `r <amount> x`, the literal all-in `a`, and the bucketed
    form `r_<bucket>x` (so a model prompt can be given as well)."""
    out: List[tuple] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in ("f", "c"):
            out.append((t,))
            i += 1
        elif t == "r" and i + 2 < len(tokens) and tokens[i + 2] == "x":
            out.append(("r", float(tokens[i + 1])))
            i += 3
        elif t == "a":
            out.append(("r", STACK_BB))
            i += 1
        elif t in _BUCKET_VALUE:
            out.append(("r", _BUCKET_VALUE[t]))
            i += 1
        else:
            raise ValueError(f"unsupported preflop token: {t!r}")
    return out


def replay(actions: Sequence[tuple]) -> PreflopState:
    """Replay normalised actions with the engine's accounting."""
    street_in = [SMALL_BLIND_BB, BIG_BLIND_BB]
    level = last_raise = BIG_BLIND_BB
    seat_now = 0
    option = True
    closed = folded = False
    for act in actions:
        if closed:
            raise ValueError("action after the betting closed")
        if act[0] == "f":
            closed = folded = True
        elif act[0] == "c":
            street_in[seat_now] = min(level, STACK_BB)
            if option:
                option = False
                seat_now = 1 - seat_now
            else:
                closed = True
        else:
            new = min(act[1], STACK_BB)
            increment = new - level
            street_in[seat_now] = new
            level = new
            last_raise = max(increment, EPS)
            option = False
            seat_now = 1 - seat_now
    return PreflopState(tuple(actions), tuple(street_in), level, last_raise, seat_now,
                        option, closed, folded)


def legal_tokens(state: PreflopState) -> List[str]:
    """Tokens `Engine.legal_actions` offers to `state.turn` (preflop: never `x`)."""
    if state.closed:
        return []
    seat = state.turn
    remaining = STACK_BB - state.street_in[seat]
    opp_remaining = STACK_BB - state.street_in[1 - seat]
    to_call = state.level - state.street_in[seat]
    out = ["f", "c"]
    if remaining > to_call + EPS and opp_remaining > EPS:
        out.extend(legal_sizing_tokens(
            "raise", min_raise_to_bb=state.level + state.last_raise, bb_stack=remaining))
    return out


def legal_from_prefix(raw_prefix: str) -> List[str]:
    """Legal tokens at the decision point that ends `raw_prefix`."""
    _, actions = split_prefix(raw_prefix)
    return legal_tokens(replay(parse_actions(actions)))


def _fmt(amount: float) -> str:
    return format(amount, "g")


def crosscheck_against_engine(n_hands: int = 300, seed: int = 20261207) -> dict:
    """Play `n_hands` engine hands with random legal preflop actions and compare,
    at every decision point, `legal_from_prefix` (fed with the raw history built
    from the engine's *applied* amounts) with `Engine.legal_actions`."""
    from pokerlm.table.engine import Engine

    rng = random.Random(seed)
    eng = Engine(seed)
    decisions = mismatches = 0
    depth = {}
    examples = []
    for _ in range(n_hands):
        eng.start_new_hand()
        pos = {eng._hand.sb_seat: "SB", eng._hand.bb_seat: "BB"}
        history: List[str] = []
        while not eng.is_hand_over and eng.street == "PREFLOP":
            seat = eng.to_act
            if seat is None:
                break
            engine_legal = eng.legal_actions(seat)
            header = "[NLH] [CASH] [200BB] [HU] [HERO] %s Ah Kd [PREFLOP]" % pos[seat]
            mine = legal_from_prefix(" ".join([header] + history))
            decisions += 1
            n_r = sum(1 for h in history if h == "r")
            depth[n_r] = depth.get(n_r, 0) + 1
            if mine != engine_legal:
                mismatches += 1
                if len(examples) < 5:
                    examples.append({"history": " ".join(history), "mine": mine, "engine": engine_legal})
            # random walk biased towards raising so that deep histories occur
            raises = [t for t in engine_legal if t.startswith("r_") or t == "a"]
            if raises and rng.random() < 0.45:
                tok = rng.choice(raises)
            else:
                tok = rng.choice([t for t in engine_legal if t in ("f", "c")] or engine_legal)
            applied = eng.apply_action(tok)
            if applied.kind in ("raise", "allin"):
                history.extend(["r", _fmt(applied.amount_bb), "x"])
            elif applied.kind == "call":
                history.append("c")
            else:
                history.append("f")
    return {"hands": n_hands, "decisions": decisions, "mismatches": mismatches,
            "decisions_by_raise_count": {str(k): depth[k] for k in sorted(depth)},
            "examples": examples}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Cross-check legal_from_prefix against the engine.")
    p.add_argument("--hands", type=int, default=300)
    p.add_argument("--seed", type=int, default=20261207)
    args = p.parse_args(argv)
    res = crosscheck_against_engine(args.hands, args.seed)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res["mismatches"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
