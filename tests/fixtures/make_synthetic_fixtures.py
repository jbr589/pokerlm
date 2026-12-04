"""Regenerates the **synthetic** fixtures in `tests/fixtures/`.

    python tests/fixtures/make_synthetic_fixtures.py          # writes both files
    python tests/fixtures/make_synthetic_fixtures.py --check  # checks they are up to date

No external data: the hands are drawn at random (fixed seed, hence identical
output on every run) and replayed with the rules of no-limit heads-up, in
**raw** CPN notation (`r 3 x`, never `r_3x`: bucketing is done in the
tokenizer).

* `synthetic_hu_hands.jsonl` — 100 heads-up hands at 200 BB, two lines per
  hand (one per seat, like the corpus built by `python -m pokerlm
  build-data`). Amounts are read as "TO": `r 3 x` brings the street bet to
  3 BB. Raises respect the legal minimum and the stack, and a few raises are
  all-ins (200 BB): this is what lets `tests/test_table_sizing.py` tell the
  "TO" reading apart from the "increment" reading. Showdowns are judged by
  `pokerlm.table.showdown`.
* `synthetic_6max_decisions.jsonl` — 1,000 6-max decision points at 100 BB,
  of variable length, **all** ending in `[SHOWDOWN] [UNK]` (a decision point
  has no result): they exercise the tokenizer's `[RESULT_UNKNOWN]` path and
  the `[6MAX]` / `[100BB]` / `BTN CO UTG` tags that the heads-up corpus does
  not have (`tests/test_lang.py`).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pokerlm.lang.vocab import RANKS, SUITS  # noqa: E402
from pokerlm.table.showdown import determine_winner  # noqa: E402

FIXTURES = Path(__file__).resolve().parent
HU_PATH = FIXTURES / "synthetic_hu_hands.jsonl"
SIX_MAX_PATH = FIXTURES / "synthetic_6max_decisions.jsonl"
SEED = 20261204
STACK = 200.0
HU_HANDS = 100
SIX_MAX_LINES = 1000

DECK = [f"{r}{s}" for r in RANKS for s in SUITS]


def _fmt(x: float) -> str:
    return f"{x:g}"


# ── heads-up ─────────────────────────────────────────────────────────────────


def _street(
    rng: random.Random, committed: List[float], pot_before: float, preflop: bool
):
    """One betting street. Returns `(actions, folder, all_in)`; `folder` is
    the index of the seat (0 = SB, 1 = BB) that folded, otherwise `None`."""
    street_in = [0.5, 1.0] if preflop else [0.0, 0.0]
    level = last_raise = 1.0 if preflop else 0.0
    actor = 0 if preflop else 1
    acted = [False, False]
    raises = 0
    actions: List[str] = []
    while True:
        left = STACK - committed[actor]
        to_call = level - street_in[actor]
        if left <= street_in[actor] + 1e-9 and to_call <= 1e-9 and acted[actor]:
            break
        opponent_all_in = committed[1 - actor] + street_in[1 - actor] >= STACK - 1e-9
        pot = pot_before + sum(street_in)
        roll = rng.random()
        if to_call > 1e-9:
            if roll < 0.28:
                actions.append("f")
                return actions, actor, False
            can_raise = raises < 4 and not opponent_all_in and left > level
            if can_raise and roll > 0.72:
                actions.append(_raise(rng, actor, street_in, committed, level, last_raise, pot, True))
                new = street_in[actor]
                level, last_raise, raises = new, new - level, raises + 1
                if abs(last_raise) < 1e-9:  # safeguard, should not happen
                    raise AssertionError("zero raise")
                acted[actor] = True
                actor = 1 - actor
                continue
            actions.append("c")
            street_in[actor] = min(level, left)
        else:
            can_bet = raises < 4 and not opponent_all_in and left > 0
            if can_bet and (roll < 0.45 or (preflop and roll < 0.7)):
                actions.append(_raise(rng, actor, street_in, committed, level, last_raise, pot, False, preflop))
                new = street_in[actor]
                level, last_raise, raises = new, new - level, raises + 1
                acted[actor] = True
                actor = 1 - actor
                continue
            actions.append("c" if preflop else "x")
            street_in[actor] = max(street_in[actor], level)
        acted[actor] = True
        if acted[0] and acted[1] and abs(street_in[0] - street_in[1]) < 1e-9:
            break
        if (
            acted[0]
            and acted[1]
            and min(committed[0] + street_in[0], committed[1] + street_in[1]) >= STACK - 1e-9
        ):
            break
        actor = 1 - actor
    committed[0] += street_in[0]
    committed[1] += street_in[1]
    all_in = max(committed) >= STACK - 1e-9
    return actions, None, all_in


def _raise(rng, actor, street_in, committed, level, last_raise, pot, facing, preflop=False) -> str:
    """Chooses and applies a bet/raise; returns the raw CPN text."""
    cap = STACK - committed[actor]  # maximum total on the street (all-in)
    min_to = level + max(last_raise, 1.0)
    if rng.random() < 0.05:
        target = cap  # all-in
    elif facing or preflop:
        base = max(level, 1.0)
        target = max(min_to, round(base * rng.choice((2.5, 3, 3, 3, 3.5, 4, 5)), 1))
    else:
        target = max(1.0, round(pot * rng.choice((0.33, 0.5, 0.75, 1.0)), 1))
    target = min(target, cap)
    if target < min_to and target < cap:
        target = min(min_to, cap)
    street_in[actor] = target
    verb = "r" if (facing or preflop) else "b"
    return f"{verb} {_fmt(target)} x"


def _hu_hand(rng: random.Random, hand_id: int) -> List[dict]:
    deck = DECK[:]
    rng.shuffle(deck)
    sb_cards, bb_cards, board = deck[0:2], deck[2:4], deck[4:9]
    committed = [0.0, 0.0]
    streets, folder = [], None
    segments: List[str] = []
    names = ["[PREFLOP]", "[FLOP]", "[TURN]", "[RIVER]"]
    dealt = [board[0:0], board[0:3], board[3:4], board[4:5]]  # cards revealed on each street
    pot = 0.0
    for k, name in enumerate(names):
        if folder is not None:
            break
        if k == 0:
            actions, folder, all_in = _street(rng, committed, 0.0, True)
        else:
            actions, folder, all_in = _street(rng, committed, pot, False)
        segments.append(" ".join(filter(None, [name, *dealt[k], *actions])))
        pot = sum(committed)
        if all_in and folder is None:
            for j in range(k + 1, 4):  # all-in: the board is revealed without betting
                segments.append(" ".join([names[j], *dealt[j]]))
            break
    if folder is not None:
        winner: Optional[int] = 1 - folder  # 0 = SB, 1 = BB
    else:
        r = determine_winner(sb_cards, bb_cards, board)
        winner = None if r is None else r  # 0 = SB wins, 1 = BB wins
    body = " ".join(segments)
    out = []
    for seat, (pos, cards, me) in enumerate((("BB", bb_cards, 1), ("SB", sb_cards, 0))):
        result = "[SPLIT]" if winner is None else ("[WIN]" if winner == me else "[LOSE]")
        text = f"[NLH] [CASH] [200BB] [HU] [HERO] {pos} {' '.join(cards)} {body} [SHOWDOWN] {result}"
        out.append(
            {"text": text, "src": "synthetic", "hand_id": str(hand_id), "seat": seat}
        )
    return out


def build_hu() -> str:
    rng = random.Random(SEED)
    rows: List[dict] = []
    for h in range(1, HU_HANDS + 1):
        rows.extend(_hu_hand(rng, h))
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


# ── 6-max, decision points ────────────────────────────────────────────────

POSITIONS = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]


def _amount(rng: random.Random) -> str:
    """An amount in BB, sometimes decimal (`2.0`, `31.2`), sometimes an integer."""
    if rng.random() < 0.5:
        return f"{rng.choice((2, 2.5, 3, 4, 5, 6, 8, 11, 14, 16, 25, 31.2, 40, 73)):.1f}"
    return f"{rng.randint(2, 80)}"


def _six_max_line(rng: random.Random) -> str:
    deck = DECK[:]
    rng.shuffle(deck)
    pos = rng.choice(POSITIONS)
    parts = ["[NLH] [CASH] [100BB] [6MAX] [HERO]", pos, deck[0], deck[1], "[PREFLOP]"]
    for _ in range(rng.randint(2, 8)):
        kind = rng.choice("fffccr")
        parts.append(f"r {_amount(rng)} x" if kind == "r" else kind)
    board = deck[2:7]
    for name, cards in (("[FLOP]", board[:3]), ("[TURN]", board[3:4]), ("[RIVER]", board[4:5])):
        if rng.random() < (0.6 if name == "[FLOP]" else 0.5):
            parts.append(name)
            parts.extend(cards)
            for _ in range(rng.randint(1, 4)):
                kind = rng.choice("xxbcrf")
                if kind in "br":
                    parts.append(f"{kind} {_amount(rng)} x")
                else:
                    parts.append(kind)
        else:
            break
    parts.append("[SHOWDOWN] [UNK]")
    return " ".join(parts)


def build_six_max() -> str:
    rng = random.Random(SEED + 1)
    return "".join(
        json.dumps({"text": _six_max_line(rng)}, ensure_ascii=False) + "\n"
        for _ in range(SIX_MAX_LINES)
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fails if a file is out of date")
    args = parser.parse_args(argv)
    targets = ((HU_PATH, build_hu()), (SIX_MAX_PATH, build_six_max()))
    if args.check:
        stale = [p.name for p, content in targets if not p.exists() or p.read_text(encoding="utf-8") != content]
        if stale:
            print(f"stale fixtures: {', '.join(stale)}", file=sys.stderr)
            return 1
        print("synthetic fixtures up to date")
        return 0
    for path, content in targets:
        path.write_text(content, encoding="utf-8")
        print(f"{path.relative_to(REPO_ROOT)}: {content.count(chr(10))} lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
