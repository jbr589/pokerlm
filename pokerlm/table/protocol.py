"""The events that cross the wire between the engine, the server and the page.

This module contains **only** JSON-serialisable dataclasses and the
function that serialises them. No game logic, no I/O, no `torch` import:
it is the contract, and a contract must be readable by any
end of the chain without dragging its dependencies along.

# Three events, one discriminant

`TableState`, `BrainSnapshot` and `HandResult` each carry an `event` field
with a fixed value. Without this discriminant, the page would have to guess the nature of an
SSE message by sniffing its keys — each stage would invent its own
convention, and the first divergence would be silent.

# `to_json()` is compact and on a single line — this is deliberate

Two consumers require it:

1. **SSE**: the `data: <payload>\\n\\n` frame of the `text/event-stream` protocol
   splits on line breaks. Indented JSON would force the server to
   prefix each line with `data: `, or would break the frame silently.
2. **Inlined bootstrap**: the page renders its complete state from a single GET,
   the JSON being placed in `window.__BOOTSTRAP__` inside a
   `<script>`. A single line slots in there without any formatting.

Corollary for the inlining: if one day a string in these events could
contain `</script>`, it would have to be escaped on insertion. Today no
field is free text — all are tokens, cards or numbers.

The output is **deterministic** (`sort_keys=True`): this is what allows
`tests/fixtures/ui_state_sample.json` to be compared byte for byte.

# Duel mode: what a seat is allowed to see, and by which path

In duel mode (`--duel`), the two seats are driven from outside by two
distinct people, each on their own view. Anonymity is already
**structural in the engine** — `Engine.cpn_view(seat)` only copies
`hole_cards[seat]`, and even a hand that went to showdown only ends there with
`[SHOWDOWN] [WIN|LOSE|SPLIT] [EOS]`, never with the opposing cards. But it
is **not so in the transport**: a `HandResult` carries both hands, and
the SSE channel used to broadcast the same payload to all subscribers.

The four sections below are the **contract** that the whole duel mode
must respect. They are written here, in the module that has neither I/O nor game
rules, because it is the only place that both ends of the chain
(engine and page) already read.

## The sealed form: a dedicated dataclass, never an elided field

`SealedHandResult` (below) is the end of a hand **for one seat**: the public
part of the hand (`board`, `net_bb`, `winner_seat`, `went_to_showdown`,
`session_score_bb`, `hand_number`) plus **its** cards and **its** CPN line. The
cards and the line of the other seat are not in it — **even on a real
showdown**: they stay sealed until the end-of-game replay.

The other mechanism considered was a `sealed: bool` set on `HandResult`, with
`hole_cards`/`cpn_lines` elided (empty list, or replacement cards) on the
opposing side. It was ruled out for three reasons, in this order:

1. **It fails silently.** `hole_cards` is indexed by seat. A reader
   who writes `result.hole_cards[other]` — existing code, page code,
   test code — does not raise: it reads an empty list or phantom cards and
   returns them as if they were information. A distinct form, carrying a
   distinct `event`, makes the same reader **fail loudly**.
2. **It makes the field ambiguous.** `hole_cards` would then mean "both
   hands, except when `sealed`", that is, a meaning that depends on another
   field. The `event` discriminant exists precisely to carry this kind of
   distinction (see above) — doing it again, second, as a flag,
   is two vocabularies for a single question.
3. **Sealing must have a single point of passage.** `seal_hand_result()`
   is the only factory of a duel hand ending: nobody assembles the
   sealed form by hand, so nobody can get the seat wrong when filling
   it in. A flag on the complete form would have left each caller
   to decide what to elide — as many chances to forget.

The field names are deliberately **non-overlapping** with those of
`HandResult`: `hero_cards` (flat, two cards) versus `hole_cards` (indexed by
seat), `hero_cpn_line` (singular) versus `cpn_lines`. Two forms that do not
carry the same information must not be confused when reading, and
above all must not be indexed the same way.

The existing modes (play / spectator / self-check) keep emitting
`HandResult` **unchanged**: nothing in the above touches them.

## `PROTOCOL_VERSION` stays at 1 — and the chosen mechanism is what allows it

The rule for the field below is "increment as soon as a field changes meaning
or disappears". The question asked was: does conditionally eliding an
existing field change its meaning? **Yes** — and that is precisely why the
sealed form elides nothing. With the `sealed: bool` ruled out above,
`HandResult.hole_cards` would have changed meaning for **all** its existing
consumers, including those of the three existing modes: the bump would have
been mandatory.

With the dedicated dataclass, the change is strictly **additive**: a
new event type (`sealed_hand_result`) and a new dataclass,
no existing field modified, none removed. No consumer today
can come across this form anyway: it is only emitted by a mode that
did not exist, on a per-seat addressed channel that one must have subscribed to
with a token. `PROTOCOL_VERSION` describes what an existing consumer can
see; nothing it can see has moved — **no bump**.

Enforceable corollary: the first time a field of
`HandResult` or `TableState` is touched for the needs of the duel, a bump will be needed. That
it is not necessary today is the result of a design choice,
not luck.

## The routing rule, enforceable across the whole duel mode

> **No event built for seat N must reach a subscriber of another
> seat.**

What this imposes on the transport (`pokerlm.ui.server._EventBroker`, whose
`publish()` used to put the same payload in **all** the queues):

- A payload built for a seat is published **addressed** to that seat
  (`publish(payload, seat=N)`), never broadcast. In duel, a table state
  and a hand ending are **always** built for a seat: they carry
  `hero_cards`/`cpn_view` or `hero_cards`/`hero_cpn_line`. There is therefore, in
  duel, no event that can legitimately be broadcast to all.
- `seat=None` on publication remains the broadcast to all — the current
  behaviour, which the three existing modes keep **unchanged**.
- A subscriber without a seat (bare `subscribe()`: spectator, existing modes) **never**
  receives an addressed payload. Otherwise a tab opened on
  `/events` without a seat would receive both views at once: the exact leak that
  this mode exists to close.
- The rule covers **everything** a seat receives, not only the SSE.
  The response body of a `POST` is part of it: the response is the view of its
  **author**, and its possible rebroadcast is addressed to that same seat.

## The HTTP contract of the driven seat (`/seat/<n>`) — specified here, implemented by `pokerlm.ui.server`

- `GET /seat/<n>` → 200, JSON body = **exactly** the `TableState` of seat
  `n`, the one produced by `_build_table_state(engine, hero_seat=n)`. Nothing
  more: no dedicated form, no additional field. It is the
  reuse itself that is the guarantee — this function is already
  parameterised by seat and already exercised by the existing modes; a second
  construction "for the duel" would be a second place to go wrong.
- `POST /seat/<n>`, body `{"action": "<token>"}` → the action is applied
  only if `to_act == n`. Otherwise **400** carrying the explicit message raised by the
  game class — a driver cannot play in place of the other, and the
  refusal says so. The response is the new view of the **author**, never that of
  the other seat.
- `n` outside `{0, 1}`, malformed path, or duel mode inactive → **explicit
  400/404**, never an `AttributeError` bubbling up as a 500.
- Local authentication: **one token per seat**, drawn at start-up and
  printed to the console. A `/seat/<n>` request (or `/events?seat=<n>`) without the
  right token → **403**.

## This token is NOT a security boundary

This has to be written in black and white, because a token looks like security:
**it is not**. The server is dev-only, bound to `127.0.0.1` (see
`pokerlm.ui.server.LOCAL_HOSTS`, checked twice); there is no TLS, no
expiry, no rate limiting, and the token travels in clear over the local
loopback. Anyone with local access to the machine has access anyway to the
process that knows both hands.

What the token prevents is **accidental** leakage: the tab left
open on the wrong seat, the link copied into the wrong channel, the remote
driver who types `/seat/0` instead of `/seat/1`. It is a barrier against
error, not against an adversary — and experience has shown that error is indeed
the real failure mode (a hand voided because the hand had
been written in clear outside the channel). No mechanism in this module covers
the human talking next door: it covers the channel.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Final

#: Version of the contract. To be incremented as soon as a field changes meaning or
#: disappears — adding an optional field does not move it. Duel mode
#: does NOT move it, and the "`PROTOCOL_VERSION` stays at 1" section of the
#: module docstring says why: the sealed form is one dataclass and one more
#: `event`, no existing field touched.
PROTOCOL_VERSION: Final[int] = 1

# ── Closed vocabulary of the event types ───────────────────────────────────

EVENT_TABLE_STATE: Final[str] = "table_state"
EVENT_BRAIN_SNAPSHOT: Final[str] = "brain_snapshot"
EVENT_HAND_RESULT: Final[str] = "hand_result"
#: End of a hand **for a single seat** (duel mode) — see `SealedHandResult` and the
#: "The sealed form" section of the module docstring.
EVENT_SEALED_HAND_RESULT: Final[str] = "sealed_hand_result"

EVENT_TYPES: Final[frozenset[str]] = frozenset(
    {
        EVENT_TABLE_STATE,
        EVENT_BRAIN_SNAPSHOT,
        EVENT_HAND_RESULT,
        EVENT_SEALED_HAND_RESULT,
    }
)

#: The seats of a heads-up table — closed vocabulary of this contract. A
#: value outside the table is **rejected**, never cast nor folded back onto a default:
#: in duel, a guessed seat would be a seat to which the hand of the
#: other is sent.
SEATS: Final[tuple[int, ...]] = (0, 1)

# ── Closed vocabulary of the action kinds ──────────────────────────────────

ACTION_KINDS: Final[frozenset[str]] = frozenset(
    {"fold", "check", "call", "bet", "raise", "allin"}
)


@dataclass
class LegalAction:
    """An action offered to the human seat: its CPN token, its displayable
    label, and the **target total** amount in BB (`None` for `f`/`x`, which
    carry none; for `c`, the total amount to reach).

    `token` is exactly what will be written in the CPN view if the action is
    chosen — never a display form. This is what guarantees that the
    sequence shown on screen is the one the model read.
    """

    token: str
    label: str
    kind: str
    amount_bb: float | None = None


@dataclass
class BrainEntry:
    """An entry of the top-k of the model's raw distribution.

    `legal`: would the action pass the engine's legality mask?
    `out_of_domain`: is the token a `_*p` bucket, present in the vocabulary
    but **never seen in training** (100% of the corpus sizings are in the
    `x` unit)? The two flags are independent: a token can be
    perfectly in the domain and illegal here and now.
    """

    token: str
    prob: float
    legal: bool
    out_of_domain: bool


@dataclass
class BrainSnapshot:
    """What the model "thought" at a given instant, before any mask.

    This is the **raw** distribution: masking before showing would amount to
    hiding precisely what this instrument exists to make visible — the
    near-zero mass the model puts on the out-of-domain buckets.
    """

    seat: int
    entries: list[BrainEntry] = field(default_factory=list)
    event: str = EVENT_BRAIN_SNAPSHOT
    protocol_version: int = PROTOCOL_VERSION


@dataclass
class TableState:
    """The state of the table, **seen by the hero** — never an omniscient state:
    `hero_cards` only contains the two cards of the human seat, exactly
    as a line of the corpus only carries those of its hero.

    `cpn_view` is the CPN sequence in progress for this seat, as it will be
    submitted to the model (without `[BOS]`: `sample.encode_prefix_ids` adds it).
    It is the pedagogical heart of the interface — the state of the game **is** a
    sentence, and the page displays it as is.

    `brain` accompanies the state so that the page is complete from the first
    GET (the SSE then only pushes updates); it is `None` as long
    as the model has decided nothing.

    `spectator`/`spectator_seeds`/`spectator_speed`/`spectator_playing`:
    `spectator=True` in spectator mode
    (`pokerlm.ui.server.SpectatorGame`) — BOTH seats are then driven
    by `ModelAgent`, `hero_seat` above dynamically being the seat
    **whose turn it is** (never a fixed seat). `spectator_seeds` carries
    the two sampling seeds
    (`pokerlm.ui.mirror.make_mirror_agents`) —
    this is what the page displays in full so as never to let anyone
    believe that two different "players" are facing each other: it is the same
    policy, drawn twice. `spectator_speed`/`spectator_playing`
    reflect the REAL state of the play/pause/speed controls
    (`SpectatorGame.control`/`set_speed`) — the page mirrors them rather than
    holding a duplicated state on the client side, which could diverge from the server.

    `street_bets_bb`: what each seat has put in on the CURRENT street
    (blinds included preflop) — public information, the chips in front of
    each seat at a real table (`pokerlm.table.engine.PublicSnapshot`). The
    page draws them; `pot_bb` already includes them. `None` for a producer
    that does not know it (the page then draws no bets, only the pot).
    Adding optional fields does NOT move `PROTOCOL_VERSION` (see
    its docstring)."""

    hand_number: int
    street: str
    board: list[str]
    pot_bb: float
    stacks_bb: list[float]
    button_seat: int
    hero_seat: int
    hero_position: str
    hero_cards: list[str]
    to_act: int | None
    to_call_bb: float
    legal_actions: list[LegalAction]
    action_history: list[str]
    cpn_view: list[str]
    session_score_bb: float
    checkpoint: str
    brain: BrainSnapshot | None = None
    spectator: bool = False
    spectator_seeds: list[int] | None = None
    spectator_speed: str | None = None
    spectator_playing: bool | None = None
    street_bets_bb: list[float] | None = None
    event: str = EVENT_TABLE_STATE
    protocol_version: int = PROTOCOL_VERSION


@dataclass
class HandResult:
    """The hand is over. Everything is indexed by **seat** (0 and 1).

    `cpn_lines` carries the **two** complete CPN views, one per seat: it is
    the exact form that the corpus produces (`phh.py::hand_to_cpn_lines`) and the
    only one that `validity.validate_hand` agrees to judge.

    `winner_seat` is `None` on a split — not `-1`: an absence is said
    `null` in JSON, a sentinel code would end up being compared to a seat.
    """

    hand_number: int
    board: list[str]
    hole_cards: list[list[str]]
    net_bb: list[float]
    winner_seat: int | None
    went_to_showdown: bool
    cpn_lines: list[str]
    session_score_bb: float
    event: str = EVENT_HAND_RESULT
    protocol_version: int = PROTOCOL_VERSION


@dataclass
class SealedHandResult:
    """The same finished hand, but **seen by a single seat** (duel mode).

    What `hero_seat` is allowed to know: the public part of the hand — `board`,
    `net_bb` of both seats, `winner_seat`, `went_to_showdown`,
    `session_score_bb`, `hand_number` — plus **its** two cards
    (`hero_cards`) and **its** CPN line (`hero_cpn_line`). The cards and the
    line of the other seat exist nowhere in this object, **even
    when the hand went to showdown**: they stay sealed until the
    end-of-game replay.

    "Even at showdown" is the point that surprises, so it must be
    said: at a real table, a showdown shows both hands. Here it does not — and
    that is deliberate. A duel is played hand after hand over several sessions;
    showing the showdown would give each seat a read on the other that the
    honour protocol described above precisely refuses to grant before the end.
    The price is explicit: `went_to_showdown` says there was a showdown,
    `winner_seat` says who won it, and the replay ends up revealing everything
    (otherwise the cards would be lost and the game would not be auditable).

    Why a dedicated dataclass rather than a `HandResult` with a `sealed`
    flag and elided fields: "The sealed form" section of the module
    docstring — in short, an elided field fails silently with a reader who
    still indexes it, a distinct form fails loudly.

    The names deliberately do not overlap with those of `HandResult`:
    `hero_cards` is **flat** (two cards) where `hole_cards` is indexed by
    seat, and `hero_cpn_line` is singular where `cpn_lines` is a pair.
    `result.hole_cards[seat]` applied by mistake to this object raises, instead of
    returning a card for a hand.

    `hero_seat` carries the same meaning as in `TableState`: the seat **whose**
    view it is — hence the only legitimate recipient of this payload (routing
    rule section, module docstring).
    """

    hand_number: int
    hero_seat: int
    board: list[str]
    hero_cards: list[str]
    hero_cpn_line: str
    net_bb: list[float]
    winner_seat: int | None
    went_to_showdown: bool
    session_score_bb: float
    event: str = EVENT_SEALED_HAND_RESULT
    protocol_version: int = PROTOCOL_VERSION


def seal_hand_result(
    result: HandResult, *, seat: int, session_score_bb: float
) -> SealedHandResult:
    """Projects a complete hand ending onto what `seat` is allowed to
    see of it. **Single** factory of a `SealedHandResult`: nobody assembles
    this form by hand, so nobody can get the seat wrong when filling
    it in ("The sealed form" section, point 3, module docstring).

    **Pure** function — no I/O, no poker rule, no `torch`: a
    contract projection, in its right place in the module that defines the form
    it produces. The lists are **copied**, never shared with the
    original `HandResult`: a sealed object that aliased the complete list
    would let a later mutation reopen the channel.

    `seat` outside `SEATS` is **rejected** (`ValueError`), never folded back onto a
    default: a guessed seat, here, is the other's hand sent to the wrong
    recipient. Same discipline for a `result` that would not carry
    exactly two hands and two CPN lines — better to raise than to seal from
    a form that was not understood.

    # Why `session_score_bb` is an argument, and not taken from the `result`

    It is the only field of `HandResult` that is **not** symmetric: it is
    the score of the hero for whom that `HandResult` was built
    (`pokerlm.ui.server._build_hand_result(engine, hero_seat=…)`), and nothing
    in the object says which. A caller that builds **one** hand ending
    and seals it for **both** seats — the natural gesture, and the one a
    hasty reader would write — would therefore serve one seat the score of the other,
    without anything raising. Making it mandatory and named makes this error
    impossible to commit silently: the caller writes
    `engine.session_score_bb[seat]`, next to the `seat` it has just passed.
    """
    if seat not in SEATS:
        raise ValueError(
            f"seat must be one of {list(SEATS)}, got {seat!r} — a seat "
            "outside the table cannot receive a sealed hand ending"
        )
    if len(result.hole_cards) != len(SEATS) or len(result.cpn_lines) != len(SEATS):
        raise ValueError(
            "malformed HandResult: expected "
            f"{len(SEATS)} hands and {len(SEATS)} CPN lines, got "
            f"{len(result.hole_cards)} and {len(result.cpn_lines)}"
        )
    return SealedHandResult(
        hand_number=result.hand_number,
        hero_seat=seat,
        board=list(result.board),
        hero_cards=list(result.hole_cards[seat]),
        hero_cpn_line=result.cpn_lines[seat],
        net_bb=list(result.net_bb),
        winner_seat=result.winner_seat,
        went_to_showdown=result.went_to_showdown,
        session_score_bb=session_score_bb,
    )


def to_json(obj: Any) -> str:
    """**Deterministic** serialisation of an event: sorted keys, unescaped
    UTF-8, compact separators, a single line, **without** a trailing
    line break (see the module docstring for the why of each choice).

    Accepts a dataclass of the module, or any already-native JSON
    structure (dict, list, scalar).
    """
    payload = asdict(obj) if is_dataclass(obj) and not isinstance(obj, type) else obj
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
