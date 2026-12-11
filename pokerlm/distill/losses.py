"""Breakdown of the BB lost by the reference against the rule bots (AMENDMENT-3, point 4).

Descriptive only: it is computed on a DEVELOPMENT range of deals (seeds 60000-61999), disjoint from the league
(20000-21999) and from the duel (40000-41999), and it changes no setting. Every journal hand is REPLAYED from
its seed, orientation and actions on the bare engine (never on the bot): the cells come from the replay, and
a line that does not replay, or whose logged net BB differs from the replayed one, is refused.

A hand is classified by the last street reached (`preflop`, `flop`, `turn`, `river`, `showdown`) and by the
token of the largest bet or raise faced by the reference (`"none"` if the adversary never bet or raised), and
is `in_slice` when it reached the turn with a pot at the start of the turn in `[20, 80]` BB.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List

from pokerlm.table.engine import Engine

SEED_MIN = 60000
SEED_MAX = 61999
SLICE_MIN_POT_BB = 20.0
SLICE_MAX_POT_BB = 80.0
NET_TOLERANCE = 1e-6

#: The reference (pokerlm) seat by orientation: seat 1 on a `direct` line, seat 0 on a `mirror` line.
REFERENCE_SEAT = {"direct": 1, "mirror": 0}
_AGGRESSIVE = ("bet", "raise", "allin")
_TURN_OR_LATER = ("TURN", "RIVER")


def _refuse(record: dict, why: str) -> ValueError:
    return ValueError(f"{record.get('idempotency_key', '?')}: {why}")


def _check_seed(record: dict) -> None:
    seed = record.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or not SEED_MIN <= seed <= SEED_MAX:
        raise ValueError(
            f"seed {seed!r} is outside the development range {SEED_MIN}-{SEED_MAX} "
            f"(line {record.get('idempotency_key', '?')}): the breakdown never uses the league or duel seeds"
        )


def replay(record: dict) -> dict:
    """Replays one journal line on the engine; returns the facts of the hand (see the module docstring)."""
    if record.get("status") != "ok":
        raise _refuse(record, f"status {record.get('status')!r}: only complete (ok) lines are replayed")
    orientation = record.get("orientation")
    if orientation not in REFERENCE_SEAT:
        raise _refuse(record, f"unknown orientation {orientation!r}")
    reference = REFERENCE_SEAT[orientation]
    engine = Engine(seed=record["seed"])
    engine.start_new_hand()
    largest_amount = -1.0
    largest_token = "none"
    turn_pot = None
    for step, (seat, token) in enumerate(record["actions"]):
        if engine.is_hand_over:
            raise _refuse(record, f"action {step} ({seat}, {token!r}) after the end of the hand")
        if engine.to_act != seat:
            raise _refuse(record, f"action {step} ({token!r}) played by seat {seat}, out of turn (seat {engine.to_act} to act)")
        street_before = engine.street
        try:
            applied = engine.apply_action(token)
        except (ValueError, RuntimeError) as exc:
            raise _refuse(record, f"action {step} ({seat}, {token!r}) does not replay: {exc}") from None
        if applied.token != token:
            raise _refuse(record, f"action {step}: {token!r} was applied as {applied.token!r}")
        if seat != reference and applied.kind in _AGGRESSIVE and applied.amount_bb > largest_amount:
            largest_amount, largest_token = applied.amount_bb, applied.token
        if turn_pot is None and street_before not in _TURN_OR_LATER and engine.street in _TURN_OR_LATER:
            turn_pot = engine.snapshot(0).pot_bb  # committed chips: street bets are zero on a new street
    if not engine.is_hand_over:
        raise _refuse(record, "the actions do not end the hand")
    net = engine.net_bb
    for seat in (0, 1):
        logged = record[f"net_bb_llm_seat{seat}"]
        if not math.isclose(logged, net[seat], abs_tol=NET_TOLERANCE):
            raise _refuse(record, f"logged net BB of seat {seat} is {logged}, the replay gives {net[seat]}")
    street = "showdown" if engine.went_to_showdown else engine.street.lower()
    return {
        "adversary": record["model"],
        "net_bb": net[reference],
        "street": street,
        "faced": largest_token,
        "in_slice": turn_pot is not None and SLICE_MIN_POT_BB <= turn_pot <= SLICE_MAX_POT_BB,
    }


def _share(part: float, total: float):
    return None if total == 0 else part / total


def _lost(nets: Iterable[float]) -> float:
    """The BB lost, as a non-negative amount: the sum of the negated net of the losing hands (no `-0.0`)."""
    return math.fsum(-x for x in nets if x < 0)


def breakdown(records: Iterable[dict]) -> Dict:
    """`{"adversaries": {model: {"n_hands", "total_net_bb", "cells", "in_slice"}}}` over journal lines.

    `share_of_total` is the share of the adversary's SIGNED net total (sum of the net BB of the cell over the
    sum of the net BB of all its hands, losses and gains netted); it is `None` (`null`) when that total is 0.
    `share_of_lost_bb` is the share of the BB LOST (AMENDMENT-3): the sum of the net of the hands of the cell
    whose net is negative, over the sum of the net of all the hands of the adversary whose net is negative;
    it is `None` (`null`) when the adversary has no losing hand. Any refusal refuses the batch."""
    records = list(records)
    for record in records:
        _check_seed(record)
    hands: Dict[str, List[dict]] = {}
    for record in records:
        fact = replay(record)
        hands.setdefault(fact["adversary"], []).append(fact)
    adversaries: Dict[str, dict] = {}
    for model in sorted(hands):
        facts = hands[model]
        n = len(facts)
        total = math.fsum(f["net_bb"] for f in facts)
        lost_total = _lost(f["net_bb"] for f in facts)
        grouped: Dict[str, List[float]] = {}
        for f in facts:
            grouped.setdefault(f"{f['street']}|{f['faced']}", []).append(f["net_bb"])
        cells = {}
        for key in sorted(grouped):
            nets = grouped[key]
            s = math.fsum(nets)
            cells[key] = {
                "n_hands": len(nets),
                "share_hands": len(nets) / n,
                "sum_net_bb": s,
                "mean_net_bb": s / len(nets),
                "share_of_total": _share(s, total),
                "share_of_lost_bb": _share(_lost(nets), lost_total),
            }
        slice_nets = [f["net_bb"] for f in facts if f["in_slice"]]
        s = math.fsum(slice_nets)
        adversaries[model] = {
            "n_hands": n,
            "total_net_bb": total,
            "cells": cells,
            "in_slice": {
                "n_hands": len(slice_nets),
                "share_hands": len(slice_nets) / n,
                "sum_net_bb": s,
                "share_of_total": _share(s, total),
                "share_of_lost_bb": _share(_lost(slice_nets), lost_total),
            },
        }
    return {"adversaries": adversaries}


def read_journals(directory: Path) -> List[dict]:
    """The lines of the `*.jsonl` directly under `directory` and under its `vs-*` sub-directories."""
    directory = Path(directory)
    files = sorted(directory.glob("*.jsonl")) + sorted(p for d in sorted(directory.glob("vs-*")) if d.is_dir() for p in sorted(d.glob("*.jsonl")))
    if not files:
        raise ValueError(f"no journal (*.jsonl) under {directory} or its vs-* sub-directories")
    records: List[dict] = []
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{number}: not JSON ({exc})") from None
    if not records:
        raise ValueError(f"the journals under {directory} hold no line")
    return records
