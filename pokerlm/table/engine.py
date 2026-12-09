"""The state machine of a heads-up NLHE game, 200 BB cash.

This module knows of no server, no page, no model: only the rules
of the game, and **the proof** that what it produces is valid CPN in the sense of
`pokerlm.validity.validate_hand` — the judge of this engine, never rewritten here
(see `tests/test_table_engine.py`).

# The state of the game IS a CPN sequence

`Engine.cpn_view(seat) -> list[str]` is the structuring piece: it
reconstructs, at any instant, the CPN view of the given seat — same public
actions and same board as the other seat, but hole cards, position and
result tag specific to `seat` — exactly as
`pokerlm.data.phh::hand_to_cpn_lines` does for the corpus. A view **in
progress** stops just before someone has to speak; a **closed** view
ends with `[SHOWDOWN] <result> [EOS]`.

`cpn_view()` **never** carries `[BOS]` at the head (aligned with
`pokerlm.table.protocol.TableState.cpn_view`, which documents the same
convention: it is `pokerlm.sample.encode_prefix_ids` that adds it, once
only, on the prompt side). To judge a view with `validate_hand` (which REQUIRES
`[BOS]` at the head), it must therefore be prefixed explicitly — see the tests.

# Two tokens that exist only to close the grammar, never guessed

- **`c` and not `x` for the big blind option preflop.** `facing_bet`
  is TRUE from the start of preflop in `validity._check_betting_round`
  (the big blind IS a bet) and never goes back to FALSE on that
  street: an `x` is therefore **always** illegal there, including for a mere
  economic "check" of the big blind option. `legal_actions()` therefore
  never offers `x` preflop.
- **`a` reserved for bets/raises that use up the whole stack — never for a
  short call.** `token_to_amount_bb`/`amount_to_token`
  (`pokerlm.table.sizing`) only know the `bet`/`raise` kinds for
  this token (`_prefix_for` raises on any other value) — there is
  structurally no "call" kind. And for the grammar: an `a`
  token always classifies as "aggressive" in `_check_betting_round`, which
  NEVER closes a street on its own (only a fold, a second check or
  a call outside the big blind option do so). A short call that does not equalise
  the current bet therefore stays encoded `c`, with an applied amount
  capped at the seat's remaining stack — no dedicated token, and `validate_hand`
  never looks at the amounts anyway, only at the sequence of
  action kinds.

# Requested amount vs applied amount: never the same field

`apply_action()` computes the raw amount of the requested token
(`sizing.token_to_amount_bb`), clamps it (floor amount = minimum
raise, except for a short all-in; cap = the seat's stack on this street), then
**re-tokenises** this applied amount (`sizing.amount_to_token`) — it is this
second token, never the first, that is written in the public history and
hence in both CPN views. `AppliedAction` carries both so that the
tests can check that one may differ from the other without ever
diverging from the reality of the table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from pokerlm.equity import card_name

from .showdown import determine_winner
from .sizing import ALLIN_TOKEN, amount_to_token, legal_sizing_tokens, token_to_amount_bb

# ── Game constants ───────────────────────────────────────────────────────────

#: Cash game: the stack is reset to this value at the start of EVERY hand.
STARTING_STACK_BB: float = 200.0
SMALL_BLIND_BB: float = 0.5
BIG_BLIND_BB: float = 1.0

#: Comparison tolerance on amounts in BB (same orders of magnitude
#: as `pokerlm.table.sizing.EPS`, redefined here so as not to depend on a
#: private detail of another module).
EPS: float = 1e-6

STREET_ORDER = ("PREFLOP", "FLOP", "TURN", "RIVER")
STREET_TAG: Dict[str, str] = {s: f"[{s}]" for s in STREET_ORDER}
#: Number of board cards REVEALED on entering this street (the flop
#: reveals 3 at once, turn and river one each).
BOARD_COUNT: Dict[str, int] = {"PREFLOP": 0, "FLOP": 3, "TURN": 1, "RIVER": 1}


@dataclass(frozen=True)
class AppliedAction:
    """The result of `apply_action()`: what was requested, and what was
    actually written in the public history (hence in both CPN views).

    `bb_stack` is the seat's stack on THIS street (`None` for
    fold/check/call, which never go through `sizing.amount_to_token`) —
    it is the parameter that a test must pass back to `amount_to_token()` to
    check, independently, that `token` is indeed
    `amount_to_token(kind, amount_bb, bb_stack=bb_stack)`.
    """

    seat: int
    kind: str  # fold | check | call | bet | raise | allin
    requested_token: str
    token: str
    amount_bb: Optional[float]
    bb_stack: Optional[float]


@dataclass(frozen=True)
class PublicSnapshot:
    """Public numerical quantities derived from the internal state of a hand
    — see `Engine.snapshot()`, which is the only way to obtain them."""

    pot_bb: float
    stacks_bb: List[float]
    to_call_bb: float
    call_target_bb: float
    street_cap_bb: float
    #: What each seat has put in on the CURRENT street (blinds included
    #: preflop) — public information, the chips in front of each seat.
    street_bets_bb: List[float] = field(default_factory=lambda: [0.0, 0.0])


@dataclass
class _HandState:
    """Mutable state of ONE hand. Internal — never exposed as is outside this
    module; `Engine` exposes views and actions, not this structure."""

    hand_number: int
    button_seat: int
    sb_seat: int
    bb_seat: int
    hole_cards: Dict[int, tuple]
    deck_board: List[str]
    board: List[str] = field(default_factory=list)
    committed: List[float] = field(default_factory=lambda: [0.0, 0.0])
    street_in: List[float] = field(default_factory=lambda: [0.0, 0.0])
    level: float = 0.0
    last_raise: float = 0.0
    facing_bet: bool = False
    checked_once: bool = False
    bb_option_pending: bool = False
    street: str = "PREFLOP"
    actions: Dict[str, List[str]] = field(default_factory=dict)
    to_act: Optional[int] = None
    folded_seat: Optional[int] = None
    finished: bool = False
    went_to_showdown: bool = False
    winner_seat: Optional[int] = None
    net_bb: List[float] = field(default_factory=lambda: [0.0, 0.0])


class Engine:
    """A heads-up session: blinds 0.5/1 BB, stack reset to 200 BB at
    every hand, alternating button, session score accumulated in BB.

    Replayable from the seed: a single `random.Random(seed)` drives ALL
    the deck shuffles of the session, hand after hand, in the order in which
    `start_new_hand()` is called — two sessions built with the same
    seed and driven by the same sequence of actions produce exactly
    the same hands.
    """

    def __init__(self, seed: int) -> None:
        import random

        self._rng = random.Random(seed)
        self.hand_number: int = 0
        self.session_score_bb: List[float] = [0.0, 0.0]
        self._hand: Optional[_HandState] = None

    # ── Hand lifecycle ──────────────────────────────────────────────────────

    def start_new_hand(self) -> None:
        """New hand: stack reset to 200 BB, button (== SB in heads-up)
        alternated relative to the previous hand, freshly shuffled deck."""
        self.hand_number += 1
        button = 0 if self.hand_number % 2 == 1 else 1
        sb_seat, bb_seat = button, 1 - button

        deck = [card_name(i) for i in range(52)]
        self._rng.shuffle(deck)
        hole_cards = {sb_seat: (deck[0], deck[1]), bb_seat: (deck[2], deck[3])}
        deck_board = deck[4:9]  # flop [0:3], turn [3], river [4] — revealed progressively

        h = _HandState(
            hand_number=self.hand_number,
            button_seat=button,
            sb_seat=sb_seat,
            bb_seat=bb_seat,
            hole_cards=hole_cards,
            deck_board=deck_board,
        )
        # The blinds are already bets of the PREFLOP street (see the module
        # docstring and `tests/test_table_sizing.py::_replay`), not a
        # commitment "before" the street.
        h.street_in = [0.0, 0.0]
        h.street_in[sb_seat] = SMALL_BLIND_BB
        h.street_in[bb_seat] = BIG_BLIND_BB
        h.level = BIG_BLIND_BB
        h.last_raise = BIG_BLIND_BB
        h.facing_bet = True
        h.bb_option_pending = True
        h.actions = {"PREFLOP": []}
        h.to_act = sb_seat
        self._hand = h

    @property
    def to_act(self) -> Optional[int]:
        """The seat whose turn it is, or `None` (hand not started, hand
        finished, or automatic run-out in progress — see `_auto_run_out`)."""
        return None if self._hand is None else self._hand.to_act

    @property
    def street(self) -> str:
        if self._hand is None:
            raise RuntimeError("no hand in progress")
        return self._hand.street

    @property
    def board(self) -> List[str]:
        if self._hand is None:
            raise RuntimeError("no hand in progress")
        return list(self._hand.board)

    @property
    def is_hand_over(self) -> bool:
        return self._hand is not None and self._hand.finished

    @property
    def winner_seat(self) -> Optional[int]:
        if self._hand is None or not self._hand.finished:
            raise RuntimeError("hand not finished")
        return self._hand.winner_seat

    @property
    def net_bb(self) -> List[float]:
        if self._hand is None or not self._hand.finished:
            raise RuntimeError("hand not finished")
        return list(self._hand.net_bb)

    @property
    def button_seat(self) -> int:
        """The button seat for the current hand — in heads-up, it is
        ALWAYS also the SB seat (see `start_new_hand`). Consumed by
        `pokerlm.table.protocol.TableState.button_seat`."""
        if self._hand is None:
            raise RuntimeError("no hand in progress")
        return self._hand.button_seat

    @property
    def went_to_showdown(self) -> bool:
        """True if the finished hand was actually played through to
        the showdown (as opposed to a fold, which closes the hand without ever
        comparing hands). Consumed by
        `pokerlm.table.protocol.HandResult.went_to_showdown`."""
        if self._hand is None or not self._hand.finished:
            raise RuntimeError("hand not finished")
        return self._hand.went_to_showdown

    def snapshot(self, seat: int) -> "PublicSnapshot":
        """The numerical quantities derived from the internal state of a hand
        (pot, stacks of both seats, amount to call and street cap
        of `seat`) — needed by `pokerlm/ui/server.py` to build a
        `TableState` without ever exposing `_HandState` itself, which remains
        strictly internal to this module.

        `street_cap_bb` is exactly the `bb_stack` that `apply_action()`
        passes to `sizing.token_to_amount_bb()` internally: a caller who
        wants to preview the amount of a legal bucket (`legal_actions()`)
        BEFORE playing it must use this same value, otherwise it will
        display an amount that would not match the one actually
        applied."""
        h = self._hand
        if h is None:
            raise RuntimeError("no hand in progress")
        pot_bb = h.committed[0] + h.committed[1] + h.street_in[0] + h.street_in[1]
        stacks_bb = [STARTING_STACK_BB - h.committed[i] - h.street_in[i] for i in (0, 1)]
        return PublicSnapshot(
            pot_bb=pot_bb,
            stacks_bb=stacks_bb,
            to_call_bb=max(0.0, h.level - h.street_in[seat]),
            call_target_bb=h.level,
            street_cap_bb=STARTING_STACK_BB - h.committed[seat],
            street_bets_bb=[h.street_in[0], h.street_in[1]],
        )

    # ── Legal actions ────────────────────────────────────────────────────────

    def legal_actions(self, seat: int) -> List[str]:
        """Legal tokens for `seat` AT THIS INSTANT — empty list if it is not
        its turn or the hand is finished.

        `x` is **never** offered preflop (see the module docstring); a
        call that could not equalise the current bet (stack too short)
        does NOT open a separate `a` option — `c` remains the only token, capped
        at the remaining stack by `apply_action()`."""
        h = self._hand
        if h is None or h.finished or h.to_act != seat:
            return []

        street_cap = STARTING_STACK_BB - h.committed[seat]
        remaining = street_cap - h.street_in[seat]
        opp = 1 - seat
        opp_remaining = (STARTING_STACK_BB - h.committed[opp]) - h.street_in[opp]
        opponent_all_in = opp_remaining <= EPS
        to_call = h.level - h.street_in[seat]

        actions = ["f"]
        if not h.facing_bet:
            actions.append("x")
            if remaining > EPS and not opponent_all_in:
                actions.extend(
                    legal_sizing_tokens("bet", min_raise_to_bb=BIG_BLIND_BB, bb_stack=remaining)
                )
        else:
            actions.append("c")
            if remaining > to_call + EPS and not opponent_all_in:
                min_to = h.level + h.last_raise
                actions.extend(
                    legal_sizing_tokens("raise", min_raise_to_bb=min_to, bb_stack=remaining)
                )
        return actions

    # ── Applying an action ───────────────────────────────────────────────────

    def apply_action(self, token: str) -> AppliedAction:
        """Applies `token` for the seat whose turn it is.

        Two levels of checking, deliberately distinct:

        1. **The kind of action** (fold/check/call/bet/raise) must be
           consistent with `facing_bet` — exactly the same transitions as
           `pokerlm.validity._check_betting_round` (`x` refused if a bet
           is open, `c`/`r_*` refused otherwise, `b_*` refused if a bet is
           already open, no aggression if the opponent is already covered or
           the seat has nothing left): `ValueError` if it is not,
           **never** a silent correction.
        2. **The amount of a bet/raise whose kind is valid** is on the other
           hand never rejected on its amount alone — `legal_actions()`
           returns an already safe menu (bounds already respected), but a token
           outside that menu and yet of the right kind (e.g. an amount
           below the minimum raise, or above the stack) is
           **clamped then re-tokenised** here, never copied as is — this is
           precisely what the property test of the amount
           actually applied covers.
        """
        h = self._hand
        if h is None or h.finished:
            raise RuntimeError("no hand in progress, or hand already finished")
        seat = h.to_act
        if seat is None:
            raise RuntimeError("no seat to act at the moment (run-out or finished hand)")

        street_cap = STARTING_STACK_BB - h.committed[seat]
        remaining = street_cap - h.street_in[seat]
        to_call = h.level - h.street_in[seat]
        pot_bb = h.committed[0] + h.committed[1] + h.street_in[0] + h.street_in[1]

        if token == "f":
            self._record(h, "f")
            h.folded_seat = seat
            self._finish_after_fold(h)
            return AppliedAction(seat, "fold", token, "f", None, None)

        if token == "x":
            if h.facing_bet:
                raise ValueError(f"illegal check (seat {seat}): a bet is already open")
            self._record(h, "x")
            if h.checked_once:
                self._close_street(h)
            else:
                h.checked_once = True
                h.to_act = 1 - seat
            return AppliedAction(seat, "check", token, "x", None, None)

        if token == "c":
            if not h.facing_bet:
                raise ValueError(f"illegal call (seat {seat}): no bet to call")
            applied_amount = h.street_in[seat] + min(to_call, remaining)
            self._record(h, "c")
            h.street_in[seat] = applied_amount
            if h.bb_option_pending:
                # First preflop response: lifts the option, does not close
                # yet (see `pokerlm.validity._check_betting_round`).
                h.bb_option_pending = False
                h.to_act = 1 - seat
            else:
                self._close_street(h)
            return AppliedAction(seat, "call", token, "c", applied_amount, None)

        # ── Aggressive: b_*, r_*, or "a" requested literally ────────────────
        kind = "raise" if h.facing_bet else "bet"
        expected_prefix = "r_" if h.facing_bet else "b_"
        if token != ALLIN_TOKEN and not token.startswith(expected_prefix):
            raise ValueError(
                f"inconsistent action kind (seat {seat}): {token!r} — expected 'a' or a "
                f"token prefixed {expected_prefix!r} (facing_bet={h.facing_bet})"
            )
        opp = 1 - seat
        opp_remaining = (STARTING_STACK_BB - h.committed[opp]) - h.street_in[opp]
        if remaining <= EPS:
            raise ValueError(f"no aggression possible (seat {seat}): stack already exhausted")
        if opp_remaining <= EPS:
            raise ValueError(
                f"no aggression possible (seat {seat}): the opponent is already covered "
                "(heads-up rule: no more raising once the opponent is all-in)"
            )

        raw_amount = token_to_amount_bb(token, pot_bb=pot_bb, to_call_bb=to_call, bb_stack=street_cap)
        min_to = (h.level + h.last_raise) if h.facing_bet else BIG_BLIND_BB
        if token != ALLIN_TOKEN and raw_amount < min_to - EPS and raw_amount < street_cap - EPS:
            # Fall-back towards the legal minimum — never downwards: a
            # `token_to_amount_bb` clamps ONLY the stack (see its docstring),
            # it is here, and only here, that the min-raise floor
            # applies.
            amount = min_to
        else:
            amount = raw_amount
        amount = min(amount, street_cap)

        final_token = amount_to_token(kind, amount, pot_bb=pot_bb, bb_stack=street_cap)
        self._record(h, final_token)

        increment = amount - h.level
        h.street_in[seat] = amount
        h.level = amount
        h.last_raise = max(increment, EPS)
        h.facing_bet = True
        h.checked_once = False
        h.bb_option_pending = False
        h.to_act = 1 - seat

        kind_final = "allin" if final_token == ALLIN_TOKEN else kind
        return AppliedAction(seat, kind_final, token, final_token, amount, street_cap)

    # ── CPN view ──────────────────────────────────────────────────────────────

    def cpn_view(self, seat: int) -> List[str]:
        """The CPN sequence of `seat`, WITHOUT `[BOS]` (see the module docstring).
        In progress: stops at the last known token. Closed: ends with
        `[SHOWDOWN] <result> [EOS]`."""
        h = self._hand
        if h is None:
            raise RuntimeError("no hand in progress")

        position = "SB" if seat == h.sb_seat else "BB"
        tokens: List[str] = ["[NLH]", "[CASH]", "[200BB]", "[HU]", "[HERO]", position]
        tokens.extend(h.hole_cards[seat])

        board_idx = 0
        for street in STREET_ORDER:
            if street not in h.actions:
                break
            tokens.append(STREET_TAG[street])
            count = BOARD_COUNT[street]
            if count:
                tokens.extend(h.board[board_idx : board_idx + count])
                board_idx += count
            tokens.extend(h.actions[street])

        if h.finished:
            tokens.append("[SHOWDOWN]")
            tokens.append(f"[{self._result_word(h, seat)}]")
            tokens.append("[EOS]")
        return tokens

    def _result_word(self, h: _HandState, seat: int) -> str:
        if h.went_to_showdown and h.winner_seat is None:
            return "SPLIT"
        return "WIN" if seat == h.winner_seat else "LOSE"

    # ── Internal mechanics ───────────────────────────────────────────────────

    @staticmethod
    def _record(h: _HandState, token: str) -> None:
        h.actions[h.street].append(token)

    def _close_street(self, h: _HandState) -> None:
        h.committed[0] += h.street_in[0]
        h.committed[1] += h.street_in[1]
        if h.street == "RIVER":
            self._go_to_showdown(h)
            return
        self._advance_to_next_street(h)

    def _advance_to_next_street(self, h: _HandState) -> None:
        idx = STREET_ORDER.index(h.street) + 1
        self._reveal_street(h, STREET_ORDER[idx])
        h.street_in = [0.0, 0.0]
        h.level = 0.0
        h.last_raise = 0.0
        h.facing_bet = False
        h.checked_once = False
        h.bb_option_pending = False

        remaining0 = STARTING_STACK_BB - h.committed[0]
        remaining1 = STARTING_STACK_BB - h.committed[1]
        if remaining0 <= EPS or remaining1 <= EPS:
            # One of the two seats has nothing left behind: nobody
            # can decide anything on the remaining streets — they
            # play out without action, which `validate_hand` accepts (see the
            # docstring of `pokerlm.validity._check_betting_round`).
            self._auto_run_out(h)
        else:
            h.to_act = h.bb_seat  # the BB speaks first postflop

    def _reveal_street(self, h: _HandState, street: str) -> None:
        count = BOARD_COUNT[street]
        h.board.extend(h.deck_board[len(h.board) : len(h.board) + count])
        h.street = street
        h.actions[street] = []

    def _auto_run_out(self, h: _HandState) -> None:
        while h.street != "RIVER":
            idx = STREET_ORDER.index(h.street) + 1
            self._reveal_street(h, STREET_ORDER[idx])
        h.to_act = None
        self._go_to_showdown(h)

    def _finish_after_fold(self, h: _HandState) -> None:
        h.committed[0] += h.street_in[0]
        h.committed[1] += h.street_in[1]
        h.street_in = [0.0, 0.0]
        h.to_act = None
        self._go_to_showdown(h)

    def _go_to_showdown(self, h: _HandState) -> None:
        h.to_act = None
        pot = h.committed[0] + h.committed[1]

        if h.folded_seat is not None:
            winner = 1 - h.folded_seat
            h.went_to_showdown = False
        else:
            winner = determine_winner(h.hole_cards[0], h.hole_cards[1], h.board)
            h.went_to_showdown = True

        amount_won = [0.0, 0.0]
        if winner is None:
            amount_won = [pot / 2.0, pot / 2.0]
        else:
            amount_won[winner] = pot

        h.net_bb = [amount_won[i] - h.committed[i] for i in (0, 1)]
        h.winner_seat = winner
        h.finished = True

        self.session_score_bb[0] += h.net_bb[0]
        self.session_score_bb[1] += h.net_bb[1]


__all__ = [
    "Engine",
    "AppliedAction",
    "PublicSnapshot",
    "STARTING_STACK_BB",
    "SMALL_BLIND_BB",
    "BIG_BLIND_BB",
]
