"""ACPC `.phhs` parser -> raw-text CPN lines, two perspectives per hand.

Source format: multi-hand TOML (sections `[1]`, `[2]`, ...), as produced
by the PHH Dataset's ACPC -> PHH conversion (see `docs/0-the-data.md`
for the exact origin of the corpus and the URL to fetch it from).

Deliberately independent of `pokerlm.lang`: this
module emits *raw* textual CPN, with no bucketing of the amounts. The
bucketing of sizings is the tokenizer's responsibility (`pokerlm.lang`),
not the parser's (a design decision) — the
parser stays faithful to the source and emits the real amounts normalised in BB.

Three pitfalls this parser avoids (see `docs/0-the-data.md`):

- tag `[HU]` instead of `[MTT] [6MAX]` — the ACPC files are 2-player
  heads-up (leaving `table_size` at its default `6` would give `[6MAX]`);
- **both perspectives** are emitted (hero = seat 0, then hero =
  seat 1), instead of always designating seat 0 (`p1`) as the hero;
- each seat's SB/BB role is determined by the **actual action order**
  (the seat that acts first preflop is the SB), and not by the index
  of the `blinds_or_straddles` array: in this corpus the two do not
  coincide — checked over hundreds of hands and several files (different
  bots, alternating hands): `p2` consistently acts first
  preflop (so `p2` = SB, whatever `blinds_or_straddles[0]` says) and `p1`
  consistently acts first on later streets (so `p1` = BB).
  Naively assigning `positions[0] = "SB"` to `p1` would silently swap
  SB and BB on 100% of the lines while still producing
  a 50/50 breakdown of the tags
  — a bug that a simple breakdown test cannot detect.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
import tomllib

# ── Stack buckets ───────────────────────────────────────────────────────────

STACK_BUCKETS = (20, 30, 50, 100, 150, 200)


def _closest_bucket(avg_bb: float) -> int:
    return min(STACK_BUCKETS, key=lambda b: abs(b - avg_bb))


def _split_cards(cards: str) -> list[str]:
    return [cards[i : i + 2] for i in range(0, len(cards), 2)]


@dataclass
class _Action:
    seat: int
    kind: str  # fold | check | call | bet | raise
    amount_bb: float | None = None


@dataclass
class _ParsedHand:
    hole_cards: dict          # seat(int) -> (card, card)
    board_cards: list         # 0..5 cards
    actions_by_street: dict   # street -> list[_Action]
    results_chips: dict       # seat(int) -> net in chips (sign = WIN/LOSE)
    sb_seat: int
    bb_seat: int
    stack_bucket: int


def _parse_one_hand(data: dict) -> "_ParsedHand | None":
    """Parses a `[N]` TOML section into a `_ParsedHand`, or `None` if the
    hand cannot be used (unexpected variant, not heads-up,
    a seat's cards missing)."""
    variant = data.get("variant", "NT")
    if variant not in ("NT", "NS"):
        return None

    starting_stacks = data.get("starting_stacks", [])
    if len(starting_stacks) != 2:
        return None  # heads-up only

    blinds = data.get("blinds_or_straddles", [])
    big_blind = max(blinds) if blinds else data.get("min_bet", 0)
    if not big_blind:
        return None

    actions_raw = data.get("actions", [])
    results = data.get("_results", [0, 0])

    hole_cards: dict[int, list[str]] = {}
    board_cards: list[str] = []
    actions_by_street: dict[str, list[_Action]] = {"PREFLOP": []}
    current_street = "PREFLOP"
    current_bet_level = float(big_blind)
    sb_seat: int | None = None

    for action_str in actions_raw:
        parts = action_str.split()
        if len(parts) < 2:
            continue
        actor, verb = parts[0], parts[1]

        if actor == "d" and verb == "dh":
            seat = int(parts[2][1:]) - 1
            cards = _split_cards(parts[3]) if len(parts) > 3 else []
            hole_cards[seat] = cards

        elif actor == "d" and verb == "db":
            new_cards = _split_cards(parts[2]) if len(parts) > 2 else []
            board_cards.extend(new_cards)
            current_street = {3: "FLOP", 4: "TURN", 5: "RIVER"}.get(
                len(board_cards), current_street
            )
            actions_by_street.setdefault(current_street, [])
            current_bet_level = 0.0

        elif actor.startswith("p"):
            seat = int(actor[1:]) - 1
            if sb_seat is None and current_street == "PREFLOP":
                # The first seat to act voluntarily preflop is
                # the SB (standard heads-up rule) — see the module docstring.
                sb_seat = seat

            if verb == "f":
                actions_by_street[current_street].append(_Action(seat, "fold"))
            elif verb == "cc":
                kind = "check" if current_bet_level == 0 else "call"
                actions_by_street[current_street].append(_Action(seat, kind))
            elif verb == "cbr":
                amount = float(parts[2]) if len(parts) > 2 else 0.0
                kind = "raise" if current_bet_level > 0 else "bet"
                amount_bb = round(amount / big_blind, 2)
                actions_by_street[current_street].append(
                    _Action(seat, kind, amount_bb)
                )
                current_bet_level = amount
            # 'sm' (showdown) ignored: the cards are already known via 'd dh'.

    if sb_seat is None or 0 not in hole_cards or 1 not in hole_cards:
        return None
    if len(hole_cards[0]) < 2 or len(hole_cards[1]) < 2:
        return None

    bb_seat = 1 - sb_seat
    avg_bb = sum(starting_stacks) / (2 * big_blind)

    return _ParsedHand(
        hole_cards={seat: (cards[0], cards[1]) for seat, cards in hole_cards.items()},
        board_cards=board_cards,
        actions_by_street=actions_by_street,
        results_chips={
            0: float(results[0]) if len(results) > 0 else 0.0,
            1: float(results[1]) if len(results) > 1 else 0.0,
        },
        sb_seat=sb_seat,
        bb_seat=bb_seat,
        stack_bucket=_closest_bucket(avg_bb),
    )


def _format_action(action: _Action) -> str:
    if action.kind == "fold":
        return "f"
    if action.kind == "check":
        return "x"
    if action.kind == "call":
        return "c"
    letter = "b" if action.kind == "bet" else "r"
    amount = action.amount_bb if action.amount_bb is not None else 0.0
    return f"{letter} {amount:g} x"


def _result_tag(net_chips: float) -> str:
    if net_chips > 0:
        return "WIN"
    if net_chips < 0:
        return "LOSE"
    return "SPLIT"


def hand_to_cpn_lines(hand: _ParsedHand) -> list[tuple[int, str]]:
    """Returns the hand's two CPN lines: `[(hero seat, CPN text), ...]`,
    one per seat (0 and 1) — this is what avoids the SB bias of a parser
    that would only generate seat 0's perspective."""
    positions = {hand.sb_seat: "SB", hand.bb_seat: "BB"}
    lines: list[tuple[int, str]] = []

    for hero_seat in (0, 1):
        tokens = ["[NLH]", "[CASH]", f"[{hand.stack_bucket}BB]", "[HU]"]
        tokens.append("[HERO]")
        tokens.append(positions[hero_seat])
        tokens.extend(hand.hole_cards[hero_seat])

        for street in ("PREFLOP", "FLOP", "TURN", "RIVER"):
            if street not in hand.actions_by_street:
                continue
            tokens.append(f"[{street}]")
            if street == "FLOP" and len(hand.board_cards) >= 3:
                tokens.extend(hand.board_cards[:3])
            elif street == "TURN" and len(hand.board_cards) >= 4:
                tokens.append(hand.board_cards[3])
            elif street == "RIVER" and len(hand.board_cards) >= 5:
                tokens.append(hand.board_cards[4])
            for action in hand.actions_by_street[street]:
                tokens.append(_format_action(action))

        tokens.append("[SHOWDOWN]")
        tokens.append(f"[{_result_tag(hand.results_chips[hero_seat])}]")

        lines.append((hero_seat, " ".join(tokens)))

    return lines


def parse_phhs_file(path: Path) -> Iterator[tuple[str, int, str]]:
    """Parses a `.phhs` file (multi-hand TOML) into a stream of
    `(hand_id, seat, cpn_text)` — two entries per hand (one per seat)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    data = tomllib.loads(text)
    keys = sorted((k for k in data if k.isdigit()), key=int)

    for key in keys:
        hand_data = data[key]
        if not isinstance(hand_data, dict) or "variant" not in hand_data:
            continue
        parsed = _parse_one_hand(hand_data)
        if parsed is None:
            continue
        for seat, text_cpn in hand_to_cpn_lines(parsed):
            yield key, seat, text_cpn
