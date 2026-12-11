"""Replay of a journal line on the PUBLIC API of `Engine`, and the accessor of the decisions it contains (BC5).

`pokerlm.league.bench.replay_deal` only returns `(net0, net1)`. The diagnostics need the state BEFORE each action, so
this module replays the logged actions itself: `Engine(seed)`, `start_new_hand()`, then for each logged
`[seat, token]` it reads `to_act`, `legal_actions`, `snapshot` and `cpn_view`, and applies the token. The league's
private helpers serve as a behaviour reference only and are never imported here.

- `iter_decisions(row)`: one dict per logged action, read BEFORE the action is applied: `seat`, `token`, `street`,
  `legal`, `pot_bb`, `to_call_bb` (of the acting seat) and `cpn_view`;
- `replay_row(row)`: the replayed nets and the decisions; an unfinished hand or a net that differs from the logged one
  is a `ReplayError`;
- `replay_bot_row(row, bot, seat)`: the same replay where the seat `seat` is played by `bot` (its decision must be the
  logged token), the check journals of the benchmark's own opponents use.

An illegal token, an out-of-turn seat or a malformed line raises `pokerlm.league.bench.ReplayError`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterator, List, Mapping, Optional, Tuple

from pokerlm.league.bench import ReplayError
from pokerlm.table.engine import Engine

NET_TOLERANCE = 1e-9


@dataclass
class Replayed:
    net_bb: Tuple[float, float]
    decisions: List[dict]


def _walk(row: Mapping[str, Any], bot: Optional[Tuple[Any, int]]) -> Tuple[Engine, List[dict]]:
    seed, actions = row.get("seed"), row.get("actions")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ReplayError(f"seed is not an integer: {seed!r}")
    if not isinstance(actions, list):
        raise ReplayError("the line has no `actions` list")
    engine = Engine(seed=seed)
    engine.start_new_hand()
    if bot is not None:
        bot[0].reset_for_deal(seed)
    decisions: List[dict] = []
    for index, entry in enumerate(actions):
        if not (isinstance(entry, (list, tuple)) and len(entry) == 2):
            raise ReplayError(f"action #{index} is not a [seat, token] pair: {entry!r}")
        seat, token = entry
        if isinstance(seat, bool) or not isinstance(seat, int) or not isinstance(token, str):
            raise ReplayError(f"action #{index} is not a [seat, token] pair: {entry!r}")
        if engine.to_act is None:
            raise ReplayError(f"action #{index} {token!r} comes after the end of the hand")
        if engine.to_act != seat:
            raise ReplayError(f"action #{index}: seat {seat} acts but it is seat {engine.to_act}'s turn")
        snap = engine.snapshot(seat)
        decisions.append({
            "seat": seat, "token": token, "street": engine.street, "legal": list(engine.legal_actions(seat)),
            "pot_bb": snap.pot_bb, "to_call_bb": snap.to_call_bb, "cpn_view": list(engine.cpn_view(seat)),
        })
        try:
            if bot is not None and seat == bot[1]:
                applied = bot[0].decide(engine, seat).applied
                if applied.token != token:
                    raise ReplayError(
                        f"action #{index}: bot decision mismatch - logged {token!r}, {bot[0].profile} plays "
                        f"{applied.token!r}"
                    )
            else:
                applied = engine.apply_action(token)
        except ReplayError:
            raise
        except Exception as exc:  # noqa: BLE001 - any refusal of the engine is a bad line
            raise ReplayError(f"action #{index} {token!r} is illegal: {exc}") from exc
        if applied.token != token:
            raise ReplayError(f"action #{index} {token!r} was not applied as logged (engine applied {applied.token!r})")
    return engine, decisions


def _check_nets(row: Mapping[str, Any], net: Tuple[float, float]) -> None:
    for seat in (0, 1):
        logged = row.get(f"net_bb_llm_seat{seat}")
        if logged is None:
            continue
        if isinstance(logged, bool) or not isinstance(logged, (int, float)) or not math.isclose(
            float(logged), net[seat], rel_tol=0.0, abs_tol=NET_TOLERANCE
        ):
            raise ReplayError(f"net BB of seat {seat}: logged {logged!r}, replayed {net[seat]!r}")


def _finish(row: Mapping[str, Any], engine: Engine, decisions: List[dict]) -> Replayed:
    if row.get("status") == "aborted":
        raise ReplayError("an aborted line has no finished hand to replay")
    if not engine.is_hand_over:
        raise ReplayError("the hand is not over after the last logged action")
    net = (float(engine.net_bb[0]), float(engine.net_bb[1]))
    _check_nets(row, net)
    return Replayed(net_bb=net, decisions=decisions)


def replay_row(row: Mapping[str, Any]) -> Replayed:
    engine, decisions = _walk(row, None)
    return _finish(row, engine, decisions)


def replay_bot_row(row: Mapping[str, Any], bot, seat: int) -> Replayed:
    """Replay of a line where `bot` plays `seat` (the agent_a of the pair: seat 0 when `direct`, 1 when `mirror`)."""
    engine, decisions = _walk(row, (bot, seat))
    return _finish(row, engine, decisions)


def iter_decisions(row: Mapping[str, Any]) -> Iterator[dict]:
    """One dict per logged action, with the state seen before the action. The whole line is checked as it is read."""
    engine, decisions = _walk(row, None)
    yield from decisions


__all__ = ["NET_TOLERANCE", "ReplayError", "Replayed", "iter_decisions", "replay_bot_row", "replay_row"]
