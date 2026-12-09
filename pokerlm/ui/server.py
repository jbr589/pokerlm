"""The PokerLM UI server: stdlib `ThreadingHTTPServer`, SSE + JSON POST.

# Why `ThreadingHTTPServer`, never `HTTPServer` — pitfall no. 1 to avoid

`http.server.HTTPServer` handles requests **one at a time**, in a single
thread. `GET /events` opens an SSE stream that **never** ends as long as
the client does not close its connection: under `HTTPServer`, this stream
monopolises the single thread, and **every other client** — including a
`POST /action` on a different connection — stays blocked waiting to be
accepted for as long as the SSE stream runs. This is a deadlock, not a
slowdown. `ThreadingHTTPServer` gives one thread per connection: the SSE
stream and the `POST`s coexist without getting in each other's way.
`tests/test_ui_server.py` holds the dedicated non-regression test.

# This server is dev-only, by design

Bound to `127.0.0.1` (or another strictly local interface) and nothing
else — never exposed to the network. `LOCAL_HOSTS` is checked here in
addition to the check made by `pokerlm/ui/cli.py`: even if `UIServer` is
instantiated directly (in a test, or by a future caller that bypasses the
CLI), it cannot open a socket on a non-local interface.

# The stub game

This module knows **no poker rule**: the real engine is
`pokerlm/table/engine.py`, wired in via `LiveGame` (further down).
`StubGame` serves a small series of states derived from
`tests/fixtures/ui_state_sample.json`, just enough to exercise the transport
(SSE, `POST /action`, `POST /new-hand`) without asserting anything about a
real hand. A **global lock** (`threading.Lock`) serialises every state
mutation: one game per server, a deliberate choice documented here, not an
oversight.

# Broadcasting to N listeners — one queue per client

`_EventBroker` gives each `/events` stream its own `queue.Queue`:
publishing an event puts it in **all** the queues at once. A single shared
stream would freeze a second tab behind the first (an SSE stream can only
have one reader at a time) — which is precisely the bug that the
per-client queue avoids.

# `GET /` and `pokerlm.ui.page.render_page` — fallback if the import fails

`_render_page()` attempts the real import of `pokerlm/ui/page.py` and falls
back on a minimal HTML if `render_page` is unavailable — never a crash at
stub server startup.

# `LiveGame` — the real engine, wired onto this same transport

`StubGame` remains the default (no regression on
`tests/test_ui_server.py`, which builds `UIServer` without passing it a
model): `UIServer(..., model=None)` is its contract. As soon as a loaded
model is provided (`pokerlm/ui/cli.py::run_ui`, after `resolve_model`),
`UIServer` builds `LiveGame` instead — `Engine` x `ModelAgent`
(`pokerlm/ui/agent.py`), with the **same** HTTP/SSE host.

`LiveGame` itself publishes, via the `publish` callback (= `self.broker.publish`
of `UIServer`), the `BrainSnapshot` of each decision of the model seat, THEN —
except for the very last decision of the cascade — the intermediate
`TableState` that results from it: "what it was thinking" before "what it
did". The final state of a cascade (back to the human, or hand over) is NOT
published by `LiveGame` itself: `_handle_action`/`_handle_new_hand`
(below) already do so, generically, for any `game.apply_action()` /
`game.new_hand()` — publishing it in `LiveGame` as well would duplicate it
on the SSE stream. A `HandResult`, on the other hand, is always published by
`LiveGame` itself as soon as the hand ends (no other caller would do it) —
see `LiveGame._advance_locked()`.

# `SpectatorGame` — both seats driven by the model

No human seat: `pokerlm.ui.mirror.make_mirror_agents` builds two
`ModelAgent`s on the SAME loaded model, with two distinct seeds. Unlike
`LiveGame` (whose loop advances at the pace of the hero's `POST /action`s),
`SpectatorGame` advances ON ITS OWN, at the pace of a paced background
thread (`play`/`pause`/`step`/`speed`, `POST /spectator`) — this is the
structuring difference between the two classes. `UIServer(..., spectator=True)`
builds it instead of `LiveGame` when a model is provided.

# `DuelGame` — both seats driven from the outside, and the addressed transport

`UIServer(..., duel=True)` builds `DuelGame` **without a model** (neither
`ModelAgent` nor `torch`): both seats are driven by two distinct people,
each on their own view, and the game only advances at the pace of the
actions received. This is the only mode where the transport cannot stay
blind to the recipient: `_EventBroker` becomes **addressable** there
(`publish(payload, seat=N)` / `subscribe(seat=N)`), and each state as well
as each end of hand is built then published **per seat** — the end of hand
in its **sealed** form (`pokerlm.table.protocol.seal_hand_result`), which
never carries the cards across the table. The full contract (forms, routing,
`/seat/<n>` routes) is written in the docstring of `pokerlm.table.protocol`;
the three modes above, which never pass a seat, are unchanged.

# The end-of-game replay — the seal-then-reveal loop

Sealing a showdown only makes sense if the game ends up revealing
everything: otherwise the cards are lost and the duel is not auditable.
`GET /replay` (same token as the seat routes, identical for both seats)
closes this loop — but **refuses** as long as the game is not over (the
number of hands of `DuelGame` reached, last hand included). Once served, it
carries, hand by hand, the **two** complete CPN views and the net result of
both seats, plus the final score — never read off the live state, but
**replayed from the seed** in a fresh `Engine` from `DuelGame`'s append-only
journal: it is this replay that proves no hand could have been rewritten
after the fact. `DuelGame.replay()` itself checks, on every call, that this
replay reproduces the live state bit for bit (same views, same net
results, same score) — a divergence there raises an `AssertionError`, never
a silent tolerance.

Corollary for the page: `DuelGame` sets, on every `TableState` it serves or
publishes, two additive keys — `duel` (always `True`) and `duel_finished`
(has the number of hands whose outcome is known reached the bound of the
game?) — exactly the mechanism that `pokerlm/ui/page.py` already anticipated
for `duel` (see its docstring, `_render_body`): without it,
`GET /?seat=<n>&token=…` would render the right `TableState` but a page
that did not know it was in a duel (wrong seat label, "brain" panel shown
for nothing). `duel_finished` drives the appearance of the replay button in
the page.

# The seat routes, and the two standard routes closed in a duel

In a duel, and only in a duel, the routing is extended with four
parameterised or dedicated paths — `GET /seat/<n>`, `POST /seat/<n>`,
`POST /seat/<n>/new-hand`, `GET /replay` — and `GET /events` accepts
`?seat=<n>`. All of them require the **seat token** (`?token=…`, drawn at
startup, printed to the console by `pokerlm/ui/cli.py`).

Symmetrically, the two routes that serve a **seatless** state are closed
in this mode:

- `GET /` without a valid `?seat=&token=` answers **403** with a strictly
  neutral page (no card, no `cpn_view`, no bootstrap) — see
  `_handle_index()` for why this code rather than a 404 or a redirect.
  `GET /?seat=<n>&token=…` serves THIS seat's page, bootstrap included.
- `GET /events` without `?seat=` answers **400**: a seatless subscriber
  would never receive a single addressed event (see "The routing rule"),
  hence a mute stream rather than an error — explicit refusal.

Outside duel mode, `/` and `/events` are **strictly unchanged**, and the
`/seat/<n>` routes answer 400 ("duel mode not active") following the pattern
of `_handle_spectator` — never an `AttributeError` bubbling up as a 500.
"""

from __future__ import annotations

import json
import queue
import re
import secrets
import threading
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Final, List, Optional, Tuple
from urllib.parse import parse_qs, quote, urlsplit

from pokerlm.table.engine import AppliedAction, Engine
from pokerlm.table.protocol import (
    SEATS,
    BrainSnapshot,
    HandResult,
    LegalAction,
    SealedHandResult,
    TableState,
    seal_hand_result,
    to_json,
)
from pokerlm.table.sizing import ALLIN_TOKEN, token_to_amount_bb

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
FIXTURE_PATH: Final[Path] = REPO_ROOT / "tests" / "fixtures" / "ui_state_sample.json"

#: Default temperature of the model seat — repeated here as a constant rather
#: than imported from `pokerlm.ui.agent` (which itself imports `torch`):
#: `server.py` must stay loadable without `torch` as long as no model is
#: provided (StubGame alone, the case of `tests/test_ui_server.py`).
DEFAULT_MODEL_TEMPERATURE: Final[float] = 0.8

#: Accepted local interfaces — never an interface exposed to the network
#: (dev-only server by design). `pokerlm/ui/cli.py` reuses this same table
#: for its own refusal message.
LOCAL_HOSTS: Final[frozenset[str]] = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_HOST: Final[str] = "127.0.0.1"
DEFAULT_PORT: Final[int] = 8765

#: Frequency of the `: ping` comment on an `/events` stream with no event to
#: push — prevents an intermediary (proxy, browser) from considering the
#: connection dead for lack of traffic.
HEARTBEAT_INTERVAL_S: Final[float] = 15.0


# ── Seats: a closed vocabulary, never cast ──────────────────────────────────

#: Marker for the **absence** of a seat for `DuelGame`'s methods. It is not
#: a default value: a real default (`seat=0`) would make a mute call render
#: the state of an arbitrary seat — precisely the leak that duel mode exists
#: to close (see the docstring of `DuelGame`). Here, a mute call never
#: returns anything: it raises.
_SEAT_REQUIRED: Final[Any] = object()


def _is_seat(value: Any) -> bool:
    # `isinstance(True, int)` is True in Python and so is `True in (0, 1)`:
    # without this guard, `subscribe(seat=True)` would subscribe to seat 1.
    return isinstance(value, int) and not isinstance(value, bool) and value in SEATS


def _checked_seat_or_none(seat: Any, *, what: str) -> Optional[int]:
    """Validates an **optional** seat (`None` = no seat / broadcast).
    Refuses any other value rather than casting or ignoring it."""
    if seat is None:
        return None
    if not _is_seat(seat):
        raise ValueError(
            f"{what}: seat {seat!r} outside the table — expected one of {list(SEATS)} "
            "(or None for the absence of a seat)"
        )
    return int(seat)


def _required_seat(seat: Any) -> int:
    """Validates a **mandatory** seat — see `_SEAT_REQUIRED`."""
    if seat is _SEAT_REQUIRED:
        raise ValueError(
            "in a duel, a state is always that of a seat — pass `seat` "
            f"(one of {list(SEATS)}): a call without a seat returns no state"
        )
    if not _is_seat(seat):
        raise ValueError(
            f"seat {seat!r} outside the table — expected one of {list(SEATS)}"
        )
    return int(seat)


# ── The stub game ────────────────────────────────────────────────────────────


class StubGame:
    """A small series of states derived from the frozen fixture, **no** real
    poker rule. Only used to exercise the transport; the real engine
    (`LiveGame`) replaces it without changing the HTTP/SSE contract.

    `_lock` serialises every mutation: one game per server.
    """

    def __init__(self, *, seed: int = 0, fixture_path: Path = FIXTURE_PATH) -> None:
        self._seed = seed
        self._lock = threading.Lock()
        self._base_state: dict[str, Any] = json.loads(fixture_path.read_text(encoding="utf-8"))
        self._hand_number: int = int(self._base_state["hand_number"])
        self._action_log: list[str] = []

    def current_state(self) -> dict[str, Any]:
        with self._lock:
            return self._state_locked()

    def apply_action(self, token: str) -> dict[str, Any]:
        with self._lock:
            self._action_log.append(f"(stub) action applied: {token}")
            return self._state_locked()

    def new_hand(self) -> dict[str, Any]:
        with self._lock:
            self._hand_number += 1
            self._action_log.clear()
            return self._state_locked()

    def _state_locked(self) -> dict[str, Any]:
        """Caller must have acquired `_lock`."""
        state = dict(self._base_state)
        state["hand_number"] = self._hand_number
        state["action_history"] = [*self._base_state["action_history"], *self._action_log]
        return state


# ── The real engine, wired onto the protocol ─────────────────────────────────

#: Short verb of an action without an amount — sized actions (bet, raise,
#: allin) are formatted separately, see `_describe_action()`.
_ACTION_VERBS: Final[dict] = {"fold": "folds", "check": "checks", "call": "calls"}


def _describe_action(position: str, applied: AppliedAction) -> str:
    """A readable history line (English), in the style already set
    by the frozen fixture (`tests/fixtures/ui_state_sample.json`:
    "SB raises to 3 BB", "BB calls", "SB bets 60 BB", …)."""
    if applied.kind in _ACTION_VERBS:
        return f"{position} {_ACTION_VERBS[applied.kind]}"
    if applied.kind == "bet":
        return f"{position} bets {applied.amount_bb:g} BB"
    if applied.kind == "raise":
        return f"{position} raises to {applied.amount_bb:g} BB"
    if applied.kind == "allin":
        return f"{position} goes all-in ({applied.amount_bb:g} BB)"
    return f"{position} {applied.token}"  # defence in depth, never reached


def _legal_action_for_display(token: str, snap: Any) -> LegalAction:
    """Translates a legal engine token (`engine.legal_actions(seat)`) into a
    displayable `LegalAction`: English label, kind, total target amount.

    The amounts of the `b_*`/`r_*`/`a` tokens are recomputed with EXACTLY
    the same parameters (`pot_bb`, `to_call_bb`, `street_cap_bb` — via
    `Engine.snapshot()`) as the ones `apply_action()` uses internally: a
    bucket offered here and played as is can therefore never display an
    amount different from the one actually applied."""
    if token == "f":
        return LegalAction(token="f", label="Fold", kind="fold", amount_bb=None)
    if token == "x":
        return LegalAction(token="x", label="Check", kind="check", amount_bb=None)
    if token == "c":
        return LegalAction(
            token="c", label=f"Call {snap.call_target_bb:g} BB", kind="call",
            amount_bb=snap.call_target_bb,
        )

    amount = token_to_amount_bb(
        token, pot_bb=snap.pot_bb, to_call_bb=snap.to_call_bb, bb_stack=snap.street_cap_bb
    )
    if token == ALLIN_TOKEN:
        return LegalAction(token=token, label=f"All-in — {amount:g} BB", kind="allin", amount_bb=amount)
    if token.startswith("b_"):
        return LegalAction(token=token, label=f"Bet {amount:g} BB", kind="bet", amount_bb=amount)
    if token.startswith("r_"):
        return LegalAction(token=token, label=f"Raise to {amount:g} BB", kind="raise", amount_bb=amount)
    raise ValueError(f"unknown action token: {token!r}")  # closed vocabulary, never reached


def _build_table_state(
    engine: Engine,
    *,
    hero_seat: int,
    checkpoint: str,
    action_history: List[str],
    brain: Optional[BrainSnapshot],
    spectator: bool = False,
    spectator_seeds: Optional[List[int]] = None,
    spectator_speed: Optional[str] = None,
    spectator_playing: Optional[bool] = None,
) -> TableState:
    """The state of the table **as seen by `hero_seat`** — never an omniscient
    state (see the docstring of `pokerlm.table.protocol.TableState`).

    In spectator mode (`spectator=True`), `SpectatorGame` passes as
    `hero_seat` the seat **whose turn it is** (dynamic, never fixed) —
    which is why `hero_position`/`hero_cards`/`cpn_view` below, and the
    "brain" panel (`brain.seat`), always point at the seat that has just
    played or is about to speak, with no dedicated code on the page side."""
    snap = engine.snapshot(hero_seat)
    hero_view = engine.cpn_view(hero_seat)
    return TableState(
        hand_number=engine.hand_number,
        street=engine.street,
        board=engine.board,
        pot_bb=snap.pot_bb,
        stacks_bb=snap.stacks_bb,
        street_bets_bb=list(snap.street_bets_bb),
        button_seat=engine.button_seat,
        hero_seat=hero_seat,
        hero_position=hero_view[5],
        hero_cards=hero_view[6:8],
        to_act=engine.to_act,
        to_call_bb=snap.to_call_bb,
        legal_actions=[_legal_action_for_display(tok, snap) for tok in engine.legal_actions(hero_seat)],
        action_history=list(action_history),
        cpn_view=hero_view,
        session_score_bb=engine.session_score_bb[hero_seat],
        checkpoint=checkpoint,
        brain=brain,
        spectator=spectator,
        spectator_seeds=spectator_seeds,
        spectator_speed=spectator_speed,
        spectator_playing=spectator_playing,
    )


def _build_hand_result(engine: Engine, *, hero_seat: int) -> HandResult:
    """`cpn_lines` carries both complete CPN views, **without** `[BOS]` — the
    same convention as `Engine.cpn_view()` and `TableState.cpn_view`
    everywhere else in this package (`[BOS]` is only added when submitting
    a prefix to the model, `pokerlm.sample.encode_prefix_ids`). A consumer
    that wants to judge them with `pokerlm.validity.validate_hand`
    (which REQUIRES `[BOS]` first) must therefore prepend it itself —
    exactly as `tests/test_table_engine.py` already does for the views in
    progress."""
    return HandResult(
        hand_number=engine.hand_number,
        board=engine.board,
        hole_cards=[engine.cpn_view(seat)[6:8] for seat in (0, 1)],
        net_bb=engine.net_bb,
        winner_seat=engine.winner_seat,
        went_to_showdown=engine.went_to_showdown,
        cpn_lines=[" ".join(engine.cpn_view(seat)) for seat in (0, 1)],
        session_score_bb=engine.session_score_bb[hero_seat],
    )


#: `TableState.checkpoint` when the opponent is a rule bot: this prefix, then
#: the profile name. The page reads it to hide the "brain" panel and to name
#: the opponent (`pokerlm.ui.page.RULE_BOT_CHECKPOINT_PREFIX` is its copy,
#: kept in sync by a test). The protocol itself is unchanged.
RULE_BOT_CHECKPOINT_PREFIX: Final[str] = "rule bot: "

#: Multiplier of the deal seed of a rule bot: `seed * RULE_BOT_DEAL_SEED_STRIDE
#: + hand number`, so that two sessions seeded differently never share a deal
#: seed over any realistic number of hands.
RULE_BOT_DEAL_SEED_STRIDE: Final[int] = 1_000_003


def rule_bot_label(profile: str) -> str:
    """The `TableState.checkpoint` string of a session against `profile`."""
    return f"{RULE_BOT_CHECKPOINT_PREFIX}{profile}"


class LiveGame:
    """The real game: one session = one `Engine`, with a fixed human seat
    (`hero_seat`) and an opposing seat: the model (`ModelAgent`,
    `pokerlm/ui/agent.py`) or, with `deal_seed_base`, a rule bot
    (`pokerlm.league.rulebots.RuleBotAgent`). The button alternates every hand
    (`Engine.start_new_hand`); `hero_seat`, for its part, never moves within
    a session.

    Against a rule bot (`deal_seed_base` is not `None`): the bot is reseeded
    at the start of **every** hand with `deal_seed_base * 1_000_003 + hand
    number` (`reset_for_deal`), so a session replays exactly from its seeds;
    its decisions carry no `snapshot`, hence no `brain_snapshot` is ever
    published and `TableState.brain` stays `None`.

    `_lock` serialises every mutation (same contract as `StubGame`): one
    game per server, by design and documented.
    """

    def __init__(
        self,
        *,
        engine: Engine,
        agent: Any,  # pokerlm.ui.agent.ModelAgent — not imported here (torch)
        hero_seat: int,
        checkpoint: str,
        publish: Callable[[str], None],
        deal_seed_base: Optional[int] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._engine = engine
        self._agent = agent
        self._hero_seat = hero_seat
        self._checkpoint = checkpoint
        self._publish = publish
        self._deal_seed_base = deal_seed_base
        self._action_history: List[str] = []
        self._logged_board_len = 0
        self._brain: Optional[BrainSnapshot] = None
        with self._lock:
            self._start_hand_locked()
            self._advance_locked()

    def current_state(self) -> dict:
        with self._lock:
            return asdict(self._table_state_locked())

    def apply_action(self, token: str) -> dict:
        with self._lock:
            seat = self._engine.to_act
            if seat is None or seat != self._hero_seat:
                raise ValueError(
                    f"action refused: it is not the hero's turn (to_act={seat!r})"
                )
            applied = self._engine.apply_action(token)
            self._log_action(seat, applied)
            self._advance_locked()
            return asdict(self._table_state_locked())

    def new_hand(self) -> dict:
        with self._lock:
            self._action_history = []
            self._logged_board_len = 0
            self._brain = None
            self._start_hand_locked()
            self._advance_locked()
            return asdict(self._table_state_locked())

    def _start_hand_locked(self) -> None:
        """Deals the next hand; a rule bot is reseeded for it (after the deal,
        its seed depends on the hand number)."""
        self._engine.start_new_hand()
        if self._deal_seed_base is not None:
            self._agent.reset_for_deal(
                self._deal_seed_base * RULE_BOT_DEAL_SEED_STRIDE + self._engine.hand_number
            )

    # ── Opposing seat loop ────────────────────────────────────────────────

    def _advance_locked(self) -> None:
        """Caller must have acquired `_lock`. Makes the model play as long as
        it is its turn: publishes the `BrainSnapshot` first, THEN the state
        resulting from the chosen action — "what it was thinking" before
        "what it did" — for EVERY decision except the very last one. The
        final state (back to the human, or hand over) is NOT published here:
        the three public callers (`apply_action`/`new_hand`, via the HTTP
        handler, and the constructor, with no listener at startup) already
        return it as is — publishing it here too would duplicate it on the
        SSE stream."""
        while True:
            seat = self._engine.to_act
            if seat is None or seat == self._hero_seat:
                break
            decision = self._agent.decide(self._engine, seat)
            # A rule bot has no distribution to show: no `snapshot`, nothing
            # to publish before the state resulting from its action.
            snapshot = getattr(decision, "snapshot", None)
            self._brain = snapshot
            self._log_action(seat, decision.applied)
            if snapshot is not None:
                self._publish(to_json(snapshot))
            if self._engine.to_act is not None and self._engine.to_act != self._hero_seat:
                # The model speaks again immediately (street transition):
                # intermediate state, published before continuing the loop —
                # without which a spectator would never see this step.
                self._publish(to_json(self._table_state_locked()))

        if self._engine.is_hand_over:
            self._publish(to_json(self._hand_result_locked()))

    def _table_state_locked(self) -> TableState:
        return _build_table_state(
            self._engine,
            hero_seat=self._hero_seat,
            checkpoint=self._checkpoint,
            action_history=self._action_history,
            brain=self._brain,
        )

    def _hand_result_locked(self) -> HandResult:
        return _build_hand_result(self._engine, hero_seat=self._hero_seat)

    def _log_action(self, seat: int, applied: AppliedAction) -> None:
        position = self._engine.cpn_view(seat)[5]
        self._action_history.append(_describe_action(position, applied))
        board = self._engine.board
        if len(board) > self._logged_board_len:
            new_cards = board[self._logged_board_len :]
            self._action_history.append(f"[{self._engine.street}] {' '.join(new_cards)}")
            self._logged_board_len = len(board)


# ── Spectator mode — both seats driven by the model ─────────────────────────

#: Speeds offered by the page: seconds between two displayed actions.
#: `"instant"` -> 0.0, no pause at all. Closed vocabulary of THIS module —
#: `SpectatorGame.set_speed()` rejects any other value rather than casting
#: it silently.
SPEED_PRESETS: Final[Dict[str, float]] = {"0.5": 0.5, "1": 1.0, "2": 2.0, "instant": 0.0}
DEFAULT_SPECTATOR_SPEED: Final[str] = "1"

#: Polling frequency of the background thread while it is paused, waiting
#: for a `play` or a `step` — short enough that a `pause` decided on the page
#: side is felt without perceptible latency, long enough not to monopolise
#: a CPU core in a tight loop.
_PAUSE_POLL_INTERVAL_S: Final[float] = 0.05


class SpectatorGame:
    """BOTH seats driven by the model — same policy, two distinct seeds
    (`pokerlm.ui.mirror.make_mirror_agents`), NEVER two different "players"
    (see the page's honest banner, `pokerlm/ui/page.py`).

    A background thread (`_run_loop`) is the ONLY one to mutate the state: it
    executes a "tick" (one decision by the seat to act, or the start of a new
    hand if the previous one is over) then, when playing, waits
    `SPEED_PRESETS[speed]` seconds before the next one. `play()` /
    `pause()` / `step()` never mutate the state themselves: they
    (un)block this thread via two `threading.Event`s — same discipline as
    `LiveGame` (`_lock` serialises every read/write of the state), only the
    trigger differs (time, not an HTTP request).

    The published state's `hero_seat` is ALWAYS the seat whose turn it is
    (or, straddling two hands, the last one to have spoken) — see the
    docstring of `_build_table_state`."""

    def __init__(
        self,
        *,
        engine: Engine,
        agents: Tuple[Any, Any],  # (ModelAgent, ModelAgent) — not imported here (torch)
        checkpoint: str,
        publish: Callable[[str], None],
        spectator_seeds: List[int],
        speed: str = DEFAULT_SPECTATOR_SPEED,
        autoplay: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self._engine = engine
        self._agents = agents
        self._checkpoint = checkpoint
        self._publish = publish
        self._spectator_seeds = list(spectator_seeds)
        self._action_history: List[str] = []
        self._logged_board_len = 0
        self._brain: Optional[BrainSnapshot] = None
        self._speed_name = speed if speed in SPEED_PRESETS else DEFAULT_SPECTATOR_SPEED
        self._playing = threading.Event()
        self._step_requested = threading.Event()
        self._stop = threading.Event()

        with self._lock:
            self._engine.start_new_hand()
            self._display_seat = self._engine.to_act if self._engine.to_act is not None else 0

        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        if autoplay:
            self._playing.set()

    # ── The contract shared with StubGame/LiveGame (HTTP routing) ───────────

    def current_state(self) -> dict:
        with self._lock:
            return asdict(self._table_state_locked())

    def apply_action(self, token: str) -> dict:
        """No human seat in spectator mode: `POST /action` (the `LiveGame`
        contract) makes no sense here — explicit refusal rather than a
        silence that would suggest a click had an effect."""
        raise ValueError(
            "spectator mode: no human seat to drive — POST /action "
            "is meaningless here (use POST /spectator: play/pause/step/speed)"
        )

    def new_hand(self) -> dict:
        """The background thread chains hands itself (see `_tick`) —
        `POST /new-hand` therefore never mutates anything here, it returns
        the current state as is rather than stealing a hand from the thread."""
        with self._lock:
            return asdict(self._table_state_locked())

    # ── Controls specific to spectator mode ─────────────────────────────────

    def control(self, command: str) -> dict:
        """`play` / `pause` / `step` — see the class docstring. `step`
        pauses THEN triggers exactly one tick: a spectator who chains `step`s
        always stays paused in between, never surprised by a resumption of
        continuous play."""
        if command == "play":
            self._playing.set()
        elif command == "pause":
            self._playing.clear()
        elif command == "step":
            self._playing.clear()
            self._step_requested.set()
        else:
            raise ValueError(
                f"unknown spectator command: {command!r} — expected "
                "'play', 'pause' or 'step'"
            )
        with self._lock:
            return asdict(self._table_state_locked())

    def set_speed(self, speed: str) -> dict:
        if speed not in SPEED_PRESETS:
            raise ValueError(
                f"unknown spectator speed: {speed!r} — expected one of "
                f"{sorted(SPEED_PRESETS)}"
            )
        self._speed_name = speed
        with self._lock:
            return asdict(self._table_state_locked())

    def shutdown(self) -> None:
        """Stops the background thread — called by `UIServer.server_close()`
        (never left running after the server is closed, otherwise the daemon
        thread would keep publishing into an orphaned broker)."""
        self._stop.set()
        self._playing.set()  # wakes the thread if it was waiting while paused
        self._step_requested.set()
        self._thread.join(timeout=5)

    # ── The background thread ────────────────────────────────────────────────

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            if not self._playing.is_set():
                triggered = self._step_requested.wait(timeout=_PAUSE_POLL_INTERVAL_S)
                if self._stop.is_set():
                    return
                if not triggered:
                    continue
                self._step_requested.clear()
                self._tick()
                continue

            self._tick()
            delay = SPEED_PRESETS[self._speed_name]
            if delay > 0:
                # `Event.wait` rather than `time.sleep`: a `shutdown()` during
                # the wait wakes the thread immediately instead of leaving it
                # asleep until `delay` has elapsed.
                self._stop.wait(timeout=delay)

    def _tick(self) -> None:
        """One tick = one decision by the seat to act, OR (hand over) the
        start of the next one. The caller must NOT hold `_lock` (acquired
        here) — this is the only place that mutates the state.

        The `HandResult` of a hand that has just closed is published ONCE
        ONLY, in the branch below that applies the very last action (right
        after the `brain_snapshot` that produced it) — never here: on the NEXT
        tick, the previous hand is already over and this block merely starts a
        new one, without republishing its result (which would duplicate the
        event on the SSE stream)."""
        with self._lock:
            if self._engine.is_hand_over:
                self._action_history = []
                self._logged_board_len = 0
                self._brain = None
                self._engine.start_new_hand()
                if self._engine.to_act is not None:
                    self._display_seat = self._engine.to_act
                self._publish(to_json(self._table_state_locked()))
                return

            seat = self._engine.to_act
            if seat is None:
                return  # defence in depth, never reached (is_hand_over would have caught it)

            self._display_seat = seat
            decision = self._agents[seat].decide(self._engine, seat)
            self._brain = decision.snapshot
            self._log_action(seat, decision.applied)
            self._publish(to_json(decision.snapshot))

            if self._engine.is_hand_over:
                self._publish(to_json(self._hand_result_locked()))
            else:
                if self._engine.to_act is not None:
                    self._display_seat = self._engine.to_act
                self._publish(to_json(self._table_state_locked()))

    def _table_state_locked(self) -> TableState:
        return _build_table_state(
            self._engine,
            hero_seat=self._display_seat,
            checkpoint=self._checkpoint,
            action_history=self._action_history,
            brain=self._brain,
            spectator=True,
            spectator_seeds=self._spectator_seeds,
            spectator_speed=self._speed_name,
            spectator_playing=self._playing.is_set(),
        )

    def _hand_result_locked(self) -> HandResult:
        return _build_hand_result(self._engine, hero_seat=self._display_seat)

    def _log_action(self, seat: int, applied: AppliedAction) -> None:
        position = self._engine.cpn_view(seat)[5]
        self._action_history.append(_describe_action(position, applied))
        board = self._engine.board
        if len(board) > self._logged_board_len:
            new_cards = board[self._logged_board_len :]
            self._action_history.append(f"[{self._engine.street}] {' '.join(new_cards)}")
            self._logged_board_len = len(board)


# ── Duel mode — both seats driven from the outside ──────────────────────────

#: Default bound of a duel game, in hands. The CLI overrides it via
#: `--hands` (the same flag as `--self-check`: two modes bounded in hands,
#: no reason to invent a second name); this default exists so that a game
#: built without an explicit bound still has one — a duel is played in
#: bounded sessions (a reference session of 2026-08-06 played 11 of them),
#: and an endless game would never have a replay, hence never unseal the
#: hands.
DEFAULT_DUEL_HANDS: Final[int] = 20

#: `TableState.checkpoint` is a required field, and a duel loads no model:
#: rather than an empty string that would suggest a lost checkpoint, we say
#: explicitly that there is none.
DUEL_CHECKPOINT_LABEL: Final[str] = "no model — human vs remote driver duel"

#: The only journal verb that is not an action token: the start of a hand.
#: Same vocabulary as the replay format (`{"seed": N, "events": ["new",
#: "c", "x", …]}`) — a replay reads it as `Engine.start_new_hand()`.
DUEL_JOURNAL_NEW_HAND: Final[str] = "new"


class DuelGame:
    """A duel: BOTH seats are driven from the outside, by two distinct
    people, each on their own view.

    What this class does not have, and why:

    - **No `ModelAgent`, no `torch`.** There is nobody to make play here: so
      there is no `_advance_locked()` in the style of `LiveGame`. The game advances
      **only** at the pace of the actions received, one per driver and each
      in turn.
    - **No fixed `hero_seat`.** `LiveGame` has one (the human seat); here
      both seats are symmetrical, and it is the CALLER who says, on each
      call, which seat it is speaking for.

    # `seat` is mandatory everywhere, and a call without a seat returns nothing

    `current_state(seat)`, `apply_action(token, seat)` and `new_hand(seat)`
    require a seat. Called without one, they raise an explicit `ValueError`
    (`_SEAT_REQUIRED`) — they **never** return a default state.

    This is deliberately a **break of contract** with `StubGame` /
    `LiveGame` / `SpectatorGame`, whose `current_state()` is bare. The only
    bare caller today is `UIRequestHandler._handle_index()` (`GET /`), which
    inlines the full state in the HTML **with no token at all**: giving it a
    default seat would turn `GET /` into an unauthenticated leak that
    bypasses all the per-seat routing. That call therefore breaks, on
    purpose, and the HTTP handler turns it into a clean refusal — it breaks
    by raising, that is, without having returned a single card.

    # What is published, and to whom

    After each mutation (action or new hand), the state is published **once
    per seat**, each built by `_build_table_state(engine,
    hero_seat=<this seat>)` — the same function as the three other modes,
    already parameterised by seat — and **addressed** to that seat
    (`_EventBroker.publish(..., seat=…)`). At the end of a hand, each seat
    receives **its own** sealed end of hand
    (`pokerlm.table.protocol.seal_hand_result`), never the complete form:
    the cards across the table stay sealed until the replay, even on a real
    showdown.

    Corollary for the HTTP handlers: publication is done **here**, for both
    seats. A handler that additionally rebroadcast its response body
    (`_respond_state`, whose default behaviour this is) would double the
    event on its author's side — hence the `republish=False` provided on
    `_respond_state`.

    # Two additive keys on each `TableState`: `duel` and `duel_finished`

    `current_state()`, `apply_action()`, `new_hand()` and the per-seat
    publication never return the bare `TableState` (`asdict()` alone): they
    set `duel=True` and `duel_finished=<bool>` on it
    (`_duel_state_dict_locked`), exactly the additive key that
    `pokerlm/ui/page.py::_render_body` already anticipated (without this key,
    `GET /?seat=<n>&token=…` would render the right `TableState`, but a page
    that did not know it was in a duel). `duel_finished` is `True` as soon as
    the number of hands whose outcome is known reaches `max_hands` — it is
    what makes the replay button appear on the page.

    # The journal, written here and consumed by `replay()` below

    `journal` returns `{"seed": N, "events": ["new", "<token>", …]}` — the
    exact form of the append-only journal: `replay()` reconstructs the game by
    replaying this list in a fresh `Engine(seed=N)`. Nothing is ever removed
    or rewritten; this is what makes the game tamper-proof, and it is the
    only thing that will be able to unseal the hands at the end.

    The journalled token is the one **actually applied**
    (`AppliedAction.token`), not the one requested: `Engine.apply_action()`
    clamps then re-tokenises an out-of-bounds amount (see its docstring), and
    a journal that kept the request would replay a different game from the
    one that was played.

    `_lock` serialises every mutation — same contract as `StubGame` /
    `LiveGame`: one game per server.
    """

    def __init__(
        self,
        *,
        engine: Engine,
        checkpoint: str = DUEL_CHECKPOINT_LABEL,
        publish: Callable[..., None],
        seed: int,
        max_hands: int = DEFAULT_DUEL_HANDS,
    ) -> None:
        if max_hands < 1:
            raise ValueError(f"max_hands must be at least 1, got {max_hands!r}")
        self._lock = threading.Lock()
        self._engine = engine
        self._checkpoint = checkpoint
        self._publish = publish
        self._max_hands = int(max_hands)
        self._action_history: List[str] = []
        self._logged_board_len = 0
        #: `seed` is taken from the caller rather than read from `engine`: the
        #: engine does not expose it, and a journal that did not carry the
        #: seed of ITS session would not be replayable.
        self._journal_seed = int(seed)
        self._journal_events: List[str] = []
        with self._lock:
            self._start_hand_locked()

    # ── The shared contract (HTTP routing), parameterised by seat ───────────

    def current_state(self, seat: Any = _SEAT_REQUIRED) -> dict:
        checked = _required_seat(seat)
        with self._lock:
            return self._duel_state_dict_locked(checked)

    def apply_action(self, token: str, seat: Any = _SEAT_REQUIRED) -> dict:
        """Applies `token` **for `seat`**, and refuses if it is not its
        turn: a driver cannot play in the other's place (same refusal
        pattern as `LiveGame.apply_action`)."""
        checked = _required_seat(seat)
        with self._lock:
            to_act = self._engine.to_act
            if to_act is None or to_act != checked:
                raise ValueError(
                    f"action refused: it is not seat {checked}'s turn "
                    f"(to_act={to_act!r})"
                )
            applied = self._engine.apply_action(token)
            self._journal_events.append(applied.token)
            self._log_action(checked, applied)
            self._publish_per_seat_locked()
            return self._duel_state_dict_locked(checked)

    def new_hand(self, seat: Any = _SEAT_REQUIRED) -> dict:
        """Next hand, within the limit of `max_hands`, and only once the hand
        in progress is OVER. Two explicit refusals, in this order:

        - the game is bounded from its opening (beyond `max_hands`, no more
          hands), otherwise the replay that unseals the hands would never
          arrive;
        - the hand in progress is not finished. Without this guard, a
          perfectly legitimate seat (valid token) calling
          `POST /seat/<n>/new-hand` in the middle of a hand would get a 200
          and write a `"new"` to the journal on top of an open hand
          (`["new", "new"]`): the game would become unreplayable for good,
          `GET /replay` then refusing with "inconsistent journal" to BOTH
          players, with no possible repair (the journal is append-only, on
          purpose). The refusal therefore comes BEFORE the journal is
          touched — it is the only position that really protects the
          unsealing."""
        checked = _required_seat(seat)
        with self._lock:
            if self._engine.hand_number >= self._max_hands:
                raise ValueError(
                    f"game over: the {self._max_hands} hands of this duel "
                    "have been played — no more hands can be opened"
                )
            if not self._engine.is_hand_over:
                raise ValueError(
                    "new hand refused: the hand in progress is not "
                    "over — opening one now would make the journal "
                    "unreplayable, hence the game impossible to unseal"
                )
            self._start_hand_locked()
            self._publish_per_seat_locked()
            return self._duel_state_dict_locked(checked)

    # ── The append-only journal (consumed by `replay()` below) ──────────────

    @property
    def journal(self) -> dict:
        """Copy of the journal — `{"seed": N, "events": [...]}`. A copy, not
        the live list: a consumer that mutated it would rewrite a game that
        is supposed to be tamper-proof."""
        with self._lock:
            return {"seed": self._journal_seed, "events": list(self._journal_events)}

    @property
    def max_hands(self) -> int:
        return self._max_hands

    # ── The end-of-game replay ───────────────────────────────────────────────

    def replay(self) -> "Replay":
        """The complete replay — **refused** as long as the game is not
        over (see "The end-of-game replay", module docstring).

        Replays the journal **from the seed**, in a fresh `Engine`, never by
        reading `self._engine`: it is this replay that proves no hand could
        have been rewritten after the fact. Before returning it, checks that
        it reproduces the live state BIT FOR BIT (same CPN views, same net
        results, same session score) — a divergence raises an
        `AssertionError`, never a tolerance: it would be a bug in the replay
        or the journal, not an acceptable gap.
        """
        with self._lock:
            completed = self._completed_hands_locked()
            if completed < self._max_hands:
                raise ValueError(
                    f"replay refused: {completed}/{self._max_hands} hands played"
                )
            journal = {"seed": self._journal_seed, "events": list(self._journal_events)}
            live_hand_number = self._engine.hand_number
            live_board = list(self._engine.board)
            live_net_bb = list(self._engine.net_bb)
            live_session_score_bb = list(self._engine.session_score_bb)
            live_views = [list(self._engine.cpn_view(seat)) for seat in SEATS]

        reconstructed_engine, hands = _reconstruct_engine_from_journal(journal)
        reconstructed_views = [list(reconstructed_engine.cpn_view(seat)) for seat in SEATS]
        if (
            reconstructed_engine.hand_number != live_hand_number
            or list(reconstructed_engine.board) != live_board
            or list(reconstructed_engine.net_bb) != live_net_bb
            or list(reconstructed_engine.session_score_bb) != live_session_score_bb
            or reconstructed_views != live_views
        ):
            raise AssertionError(
                "the replay rebuilt from the seed diverges from the live state: "
                f"replay(hand_number={reconstructed_engine.hand_number!r}, "
                f"board={reconstructed_engine.board!r}, net_bb={reconstructed_engine.net_bb!r}, "
                f"session_score_bb={reconstructed_engine.session_score_bb!r}, "
                f"cpn_view={reconstructed_views!r}) != live(hand_number="
                f"{live_hand_number!r}, board={live_board!r}, net_bb={live_net_bb!r}, "
                f"session_score_bb={live_session_score_bb!r}, cpn_view={live_views!r}) "
                "— the journal does not reproduce the game played, this is a bug, "
                "not a tolerance"
            )

        return Replay(
            seed=journal["seed"],
            hands=hands,
            final_score_bb=list(reconstructed_engine.session_score_bb),
        )

    # ── Internals ───────────────────────────────────────────────────────────

    def _duel_state_dict_locked(self, seat: int) -> dict:
        """The caller must have acquired `_lock`. `asdict(TableState)` PLUS the
        two additive keys `duel`/`duel_finished` (see their docstring above)
        — never a field added to `TableState` itself (outside this module's
        scope: `pokerlm/table/protocol.py`)."""
        state = asdict(self._table_state_locked(seat))
        state["duel"] = True
        state["duel_finished"] = self._completed_hands_locked() >= self._max_hands
        return state

    def _completed_hands_locked(self) -> int:
        """The caller must have acquired `_lock`. Number of hands whose
        OUTCOME is known — the hand in progress, if it is not over, does not
        count: without this distinction, a replay requested one move too
        early would reveal a hand whose showdown has not yet taken place."""
        if self._engine.hand_number == 0:
            return 0
        return self._engine.hand_number if self._engine.is_hand_over else self._engine.hand_number - 1

    def _start_hand_locked(self) -> None:
        """The caller must have acquired `_lock`."""
        self._action_history = []
        self._logged_board_len = 0
        self._engine.start_new_hand()
        self._journal_events.append(DUEL_JOURNAL_NEW_HAND)

    def _publish_per_seat_locked(self) -> None:
        """The caller must have acquired `_lock`. One state per seat, addressed
        to that seat; then, if the hand is over, one **sealed** end of hand
        per seat.

        The complete end of hand is built **once** then projected twice:
        `seal_hand_result` requires `session_score_bb` as a keyword argument
        precisely because it is the only non-symmetric field of `HandResult` —
        so we pass it, next to the seat, `engine.session_score_bb[<this
        seat>]`, never the one lying around in the source `HandResult` (which
        is that of the seat it was built with)."""
        for seat in SEATS:
            self._publish(to_json(self._duel_state_dict_locked(seat)), seat=seat)
        if not self._engine.is_hand_over:
            return
        complete = _build_hand_result(self._engine, hero_seat=SEATS[0])
        for seat in SEATS:
            sealed: SealedHandResult = seal_hand_result(
                complete, seat=seat, session_score_bb=self._engine.session_score_bb[seat]
            )
            self._publish(to_json(sealed), seat=seat)

    def _table_state_locked(self, seat: int) -> TableState:
        return _build_table_state(
            self._engine,
            hero_seat=seat,
            checkpoint=self._checkpoint,
            action_history=self._action_history,
            brain=None,  # no model in a duel: nothing to show of a "brain"
        )

    def _log_action(self, seat: int, applied: AppliedAction) -> None:
        position = self._engine.cpn_view(seat)[5]
        self._action_history.append(_describe_action(position, applied))
        board = self._engine.board
        if len(board) > self._logged_board_len:
            new_cards = board[self._logged_board_len :]
            self._action_history.append(f"[{self._engine.street}] {' '.join(new_cards)}")
            self._logged_board_len = len(board)


# ── The end-of-game replay ───────────────────────────────────────────────────
#
# These two dataclasses live HERE, in `server.py`, never in
# `pokerlm/table/protocol.py` (outside the protocol's scope, and above all
# outside the SSE contract: a replay never crosses `/events`, only
# `GET /replay`, so it does not need an `event` discriminant from the closed
# vocabulary `pokerlm.table.protocol.EVENT_TYPES`). `to_json()` (imported
# from that same module) serialises them like any dataclass — nothing
# protocol-specific is required for that.


@dataclass
class ReplayHand:
    """A fully revealed hand — never before the end-of-game replay.
    `cpn_lines` carries the TWO complete CPN views (indexed by seat, same
    convention as `HandResult.cpn_lines`): it is the only place in duel mode
    where the cards of both seats appear together. `session_score_bb` is the
    cumulative score of both seats **after** this hand (hence, on the last
    one, identical to `Replay.final_score_bb`)."""

    hand_number: int
    board: list[str]
    cpn_lines: list[str]
    net_bb: list[float]
    winner_seat: Optional[int]
    went_to_showdown: bool
    session_score_bb: list[float]


@dataclass
class Replay:
    """The complete replay of a finished duel game — `DuelGame.replay()` is
    its only factory. `seed` is that of the replayed journal, not a
    coincidence: it is the proof that this replay does come from THIS game."""

    seed: int
    hands: list[ReplayHand]
    final_score_bb: list[float]


def _capture_replay_hand(engine: Engine) -> ReplayHand:
    """The caller must only call this once `engine.is_hand_over` — otherwise
    `cpn_view` would return a still-open view, never terminated by
    `[SHOWDOWN] [WIN|LOSE|SPLIT] [EOS]` (see `Engine.cpn_view`)."""
    return ReplayHand(
        hand_number=engine.hand_number,
        board=list(engine.board),
        cpn_lines=[" ".join(engine.cpn_view(seat)) for seat in SEATS],
        net_bb=list(engine.net_bb),
        winner_seat=engine.winner_seat,
        went_to_showdown=engine.went_to_showdown,
        session_score_bb=list(engine.session_score_bb),
    )


def _reconstruct_engine_from_journal(journal: dict) -> Tuple[Engine, List[ReplayHand]]:
    """Rebuilds the game **from the seed**, in a fresh `Engine`, never from
    the live state — it is this replay that proves no hand could have been
    rewritten after the fact (see "The end-of-game replay", module
    docstring). `journal` = `{"seed": N, "events": [...]}`, the exact form
    held by `DuelGame.journal`.

    An inconsistent journal (an action before any hand, a new hand before
    the previous one is over) raises an explicit `ValueError` rather than
    producing a silently wrong replay. It is the guard in
    `DuelGame.new_hand()` — which refuses to open a hand until the previous
    one is over — that makes this state UNREACHABLE for a journal actually
    held by `DuelGame`; what is checked here is therefore a defence in depth,
    for a hand-built journal (test, or future diagnostic tool) or for the day
    that upstream guard disappeared. It also documents the failure mode:
    without that guard, a single stray `POST /seat/<n>/new-hand` was enough to
    end up here, and thus to refuse the replay to both players until the end
    of the game."""
    engine = Engine(seed=journal["seed"])
    hands: List[ReplayHand] = []
    started = False
    for event in journal["events"]:
        if event == DUEL_JOURNAL_NEW_HAND:
            if started:
                if not engine.is_hand_over:
                    raise ValueError(
                        "inconsistent journal: a new hand starts "
                        "before the previous one is over"
                    )
                hands.append(_capture_replay_hand(engine))
            engine.start_new_hand()
            started = True
        else:
            if not started:
                raise ValueError(
                    f"inconsistent journal: action {event!r} before any hand"
                )
            engine.apply_action(event)
    if started and engine.is_hand_over:
        hands.append(_capture_replay_hand(engine))
    return engine, hands


# ── SSE broadcast to N listeners ────────────────────────────────────────────


class _EventBroker:
    """One queue per subscriber — never a shared stream, a second tab must
    not stay frozen behind the first — and **one recipient** per
    publication.

    Two regimes, a single mechanism:

    - `publish(payload)` (no seat) = **broadcast to everyone**, the standard
      behaviour. The three existing modes (stub / play / spectator) never
      pass a seat: they are strictly unchanged.
    - `publish(payload, seat=N)` = **addressed**: only the subscribers
      declared on seat `N` (`subscribe(seat=N)`) receive it. A subscriber
      **without** a seat — spectator, tab of an existing mode, bare
      `GET /events` — never receives a single one. This is the enforceable
      routing rule of the "The routing rule" section of
      `pokerlm.table.protocol`: without it, a bare tab on `/events` would
      receive BOTH views of a duel at once, which is exactly the leak this
      mode exists to close.

    The recipient is carried by the **subscription**, never inferred from the
    payload. A routing that sniffs `hero_seat` in the JSON works as long as
    all events carry one, and leaks silently the day one does not; here, a
    payload without an explicit recipient is broadcast — never addressed by
    default to a guessed seat.

    A `seat` outside `pokerlm.table.protocol.SEATS` is **refused** on both
    sides (subscription as well as publication) rather than cast or ignored:
    a subscriber on a non-existent seat would be a mute stream, and a
    publication to a non-existent seat, a lost event — two silent failures.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        #: subscriber queue -> declared seat (`None` = no seat).
        self._listeners: Dict["queue.Queue[str]", Optional[int]] = {}

    def subscribe(self, seat: Optional[int] = None) -> "queue.Queue[str]":
        checked = _checked_seat_or_none(seat, what="subscription")
        q: "queue.Queue[str]" = queue.Queue()
        with self._lock:
            self._listeners[q] = checked
        return q

    def unsubscribe(self, q: "queue.Queue[str]") -> None:
        with self._lock:
            self._listeners.pop(q, None)

    def publish(self, payload: str, seat: Optional[int] = None) -> None:
        checked = _checked_seat_or_none(seat, what="publication")
        with self._lock:
            if checked is None:
                targets = list(self._listeners)
            else:
                targets = [q for q, s in self._listeners.items() if s == checked]
        for q in targets:
            q.put(payload)


# ── Page rendering (fallback while pokerlm.ui.page does not exist) ─────────


def _fallback_render_page(state_json: str) -> str:
    """Minimal fallback, strictly sufficient to exercise the transport:
    inlined bootstrap, no external dependency. Only used if
    `pokerlm.ui.page.render_page` is not importable."""
    return (
        "<!doctype html>\n"
        "<html><head><meta charset=\"utf-8\">"
        "<title>PokerLM UI (stub)</title></head><body>"
        "<p>Temporary fallback: pokerlm.ui.page.render_page is not yet available.</p>"
        f"<script>window.__BOOTSTRAP__ = {state_json};</script>"
        "</body></html>"
    )


def _render_page(state_json: str) -> str:
    try:
        from pokerlm.ui.page import render_page
    except ImportError:
        # Minimal fallback if `pokerlm.ui.page` is unavailable — see the
        # module docstring.
        return _fallback_render_page(state_json)
    return render_page(state_json)


# ── The seat routes and their local token (duel mode) ───────────────────────
#
# # The token goes through the QUERY STRING, never a header — why
#
# Two clients must carry it: the human's browser, and the remote driver's
# script. The browser lets no header be set on a navigation (`GET /`, a URL
# typed or pasted in the address bar), nor on an SSE stream (the
# `EventSource` API exposes **no** way to add a header). A header token
# would therefore be impossible to carry on the two routes that need it
# most, and it would have to be paired with a cookie or a second mechanism:
# two places to go wrong, for a barrier that only exists against error. A
# URL, on the other hand, goes through an address bar, an `EventSource`, a
# `fetch` and a `curl` with nothing special — and it is also the only form
# that can be **pasted to someone** in a chat channel, which is literally
# what duel mode asks for (the URL of the driven seat is given to the remote
# driver).
#
# The accepted cost: a URL carrying a token is written to the browser history
# and to access logs. Here, there is no log (`UIRequestHandler.log_message`
# is deliberately mute) and the server is dev-only, bound to `127.0.0.1`.
# Above all, this token is **not** a security boundary — see the section
# "This token is NOT a security boundary" of `pokerlm.table.protocol`: it
# prevents a tab opened by mistake on the wrong seat from revealing the hand
# across the table, nothing more.

#: `/seat/0`, `/seat/1`, `/seat/<n>/new-hand` — a parameterised path, hence no
#: longer comparable to an exact string like the standard routes. The seat
#: segment is captured **raw**: it is checked against `_SEAT_PATH_LABELS`
#: (closed table) rather than passed to `int()`, which would accept `" 0"`,
#: `"+0"` or `"0_0"` and return 0 — a silent cast to a real seat.
_SEAT_ROUTE_RE: Final = re.compile(r"^/seat/([^/]+)(?:/(new-hand))?$")

#: The closed table of accepted seat segments (see above).
_SEAT_PATH_LABELS: Final[Dict[str, int]] = {str(seat): seat for seat in SEATS}
#: Name of the query parameter carrying the seat (`/?seat=<n>`, `/events?seat=<n>`).
SEAT_PARAM: Final[str] = "seat"

#: Name of the query parameter carrying the seat token.
SEAT_TOKEN_PARAM: Final[str] = "token"

#: Entropy of a seat token, in bytes before base64url encoding (so ~22
#: characters). Generous for what it guards — the sizing is not the subject,
#: see the block above.
SEAT_TOKEN_BYTES: Final[int] = 16

#: What `GET /` renders in a duel when there is neither a valid seat nor a
#: valid token. Strictly public: no card, no `cpn_view`, no bootstrap — the
#: dedicated test looks for it in the **entire** HTML.
_DUEL_INDEX_REFUSAL_HTML: Final[str] = (
    "<!doctype html>\n"
    '<html lang="en"><head><meta charset="utf-8">'
    "<title>PokerLM — duel in progress</title></head><body>"
    "<h1>This page serves no table</h1>"
    "<p>This server is running in <strong>duel mode</strong>: each seat has "
    "its own view, and its own URL carrying a token. Both URLs were "
    "printed to the console at startup — open yours, never the "
    "other's.</p>"
    "<p>Format: <code>/?seat=&lt;0|1&gt;&amp;token=&lt;token&gt;</code></p>"
    "</body></html>"
)

_DUEL_INACTIVE_MESSAGE: Final[str] = (
    "duel mode not active on this server — the /seat/<n> routes and the "
    f"{SEAT_PARAM!r} parameter have no purpose here"
)


def seat_url(host: str, port: int, seat: int, token: str) -> str:
    """The complete URL of seat `seat`, token included — the one
    `pokerlm/ui/cli.py` prints at startup, and that the remote driver
    receives as is. Built here rather than in the CLI: this module decides
    the names of the parameters, and two places to spell them would be two
    places to let them drift apart."""
    return (
        f"http://{host}:{port}/?{SEAT_PARAM}={seat}"
        f"&{SEAT_TOKEN_PARAM}={quote(token, safe='')}"
    )


class _SeatAccessRefused(Exception):
    """Explicit refusal of a request addressed to a seat: carries the HTTP
    code and the message returned as is to the client.

    An exception rather than a sentinel `None` as a return value: a caller
    that forgot to test the return would serve the view of an unauthenticated
    seat — exactly the leak this mode exists to close. Here, the omission
    cannot produce a response: it bubbles up to the routing, which turns it
    into a JSON error."""

    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


# ── The HTTP handler ─────────────────────────────────────────────────────────


class UIRequestHandler(BaseHTTPRequestHandler):
    server_version = "PokerLMUI/1"

    # The default format writes a line to stderr on EVERY request, including
    # every SSE heartbeat (one every 15 s as long as a tab stays open) — pure
    # noise for a dev-only local server. Deliberate silence, not an oversight.
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    # -- routing ---------------------------------------------------------

    def _split_path(self) -> Tuple[str, Dict[str, List[str]]]:
        """`self.path` can carry a query string (`/?seat=0&token=…`), which
        comparisons against exact strings could not get through. Split here
        once, for both verbs."""
        parsed = urlsplit(self.path)
        return parsed.path, parse_qs(parsed.query, keep_blank_values=True)

    def do_GET(self) -> None:
        path, params = self._split_path()
        try:
            if path == "/":
                self._handle_index(params)
                return
            if path == "/events":
                self._handle_events(params)
                return
            if path == "/replay":
                self._handle_replay(params)
                return
            match = _SEAT_ROUTE_RE.match(path)
            if match is not None and match.group(2) is None:
                self._handle_seat_state(match.group(1), params)
                return
            # `/seat/<n>/new-hand` as a GET falls through here: it is a POST
            # route, and arbitrary file serving does not exist (see `_send_404`).
            self._send_404()
        except _SeatAccessRefused as refused:
            self._send_json_error(refused.status, refused.message)

    def do_POST(self) -> None:
        path, params = self._split_path()
        try:
            if path == "/action":
                self._handle_action()
                return
            if path == "/new-hand":
                self._handle_new_hand()
                return
            if path == "/spectator":
                self._handle_spectator()
                return
            match = _SEAT_ROUTE_RE.match(path)
            if match is not None:
                if match.group(2) is None:
                    self._handle_seat_action(match.group(1), params)
                else:
                    self._handle_seat_new_hand(match.group(1), params)
                return
            self._send_404()
        except _SeatAccessRefused as refused:
            self._send_json_error(refused.status, refused.message)

    # -- the per-seat token --------------------------------------------------

    def _seat_tokens(self) -> Dict[int, str]:
        """`{}` outside duel mode — it is the only mode that draws any (see
        `UIServer.__init__`)."""
        return getattr(self.server, "seat_tokens", {}) or {}

    def _query_value(self, params: Dict[str, List[str]], name: str) -> Optional[str]:
        """At most one occurrence. A repeated parameter (`?seat=0&seat=1`) is
        **refused** rather than resolved by an implicit "first wins" / "last
        wins" rule: two clients that did not have the same rule would not be
        talking about the same seat."""
        values = params.get(name, [])
        if len(values) > 1:
            raise _SeatAccessRefused(
                HTTPStatus.BAD_REQUEST,
                f"parameter {name!r} repeated ({len(values)} times) — only one expected",
            )
        return values[0] if values else None

    def _parse_seat(self, raw: str) -> int:
        """Closed table, never `int()` — see `_SEAT_PATH_LABELS`."""
        if raw not in _SEAT_PATH_LABELS:
            raise _SeatAccessRefused(
                HTTPStatus.BAD_REQUEST,
                f"seat {raw!r} outside the table — expected one of "
                f"{sorted(_SEAT_PATH_LABELS)}",
            )
        return _SEAT_PATH_LABELS[raw]

    def _authorized_seat(self, raw_seat: str, params: Dict[str, List[str]]) -> int:
        """The requested seat, **if and only if** the supplied token is its
        own. Three distinct refusals, in this order: duel mode inactive (400),
        seat outside the table (400), token missing or wrong (403)."""
        tokens = self._seat_tokens()
        if not tokens:
            raise _SeatAccessRefused(HTTPStatus.BAD_REQUEST, _DUEL_INACTIVE_MESSAGE)
        seat = self._parse_seat(raw_seat)
        supplied = self._query_value(params, SEAT_TOKEN_PARAM)
        # `compare_digest` rather than `==`: the cost is nil and the intent
        # stays readable. It is NOT what would make this token a security
        # boundary (it is not one, see `pokerlm.table.protocol`).
        if supplied is None or not secrets.compare_digest(supplied, tokens[seat]):
            raise _SeatAccessRefused(
                HTTPStatus.FORBIDDEN,
                f"token missing or invalid for seat {seat} — each seat has "
                f"its own, printed to the console at startup "
                f"(?{SEAT_PARAM}={seat}&{SEAT_TOKEN_PARAM}=…)",
            )
        return seat

    # -- GET / -------------------------------------------------------------

    def _handle_index(self, params: Dict[str, List[str]]) -> None:
        """Outside a duel: strictly the standard behaviour (the game state,
        inlined in the page). In a duel: **never** a state without a seat and
        a token.

        # Why 403 + a neutral page, and not 404 nor a redirect

        - **Not 404**: the route exists, and it is deliberately closed. A
          404 would say "you got the wrong URL" to someone who typed the
          right one, and the only useful move — going to fetch the URL of
          one's seat — would be written nowhere.
        - **No redirect**: redirecting would require *choosing a seat* for
          the visitor, that is, reintroducing exactly the default
          (`seat=0`) that a bare `current_state()` raises on purpose and that
          it is formally forbidden to reopen. A server has no way of knowing
          which of the two players is behind a bare request.
        - **Not a neutral 200**: a route whose whole point is to serve
          nothing must not answer "all is well". A 200 invites the next
          contributor to "just put a little state back"; a 403 says that
          the refusal is the contract.

        The body remains **a page**, not a JSON error: the human arriving
        here is in a browser, out of the habit of typing the root — they must
        read what to do. This page contains nothing but public content
        (`_DUEL_INDEX_REFUSAL_HTML`)."""
        game: Any = self.server.game  # type: ignore[attr-defined]
        raw_seat = self._query_value(params, SEAT_PARAM)
        tokens = self._seat_tokens()

        if not tokens:
            if raw_seat is not None:
                raise _SeatAccessRefused(HTTPStatus.BAD_REQUEST, _DUEL_INACTIVE_MESSAGE)
            state = game.current_state()
        elif raw_seat is None:
            self._send_html(HTTPStatus.FORBIDDEN, _DUEL_INDEX_REFUSAL_HTML)
            return
        else:
            seat = self._authorized_seat(raw_seat, params)
            state = game.current_state(seat)

        self._send_html(HTTPStatus.OK, _render_page(to_json(state)))

    def _send_html(self, status: HTTPStatus, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # -- GET /seat/<n>, POST /seat/<n>, POST /seat/<n>/new-hand -------------

    def _handle_seat_state(self, raw_seat: str, params: Dict[str, List[str]]) -> None:
        """`GET /seat/<n>` -> the `TableState` of THIS seat, nothing more (see
        "The HTTP contract of the driven seat" in `pokerlm.table.protocol`).
        No rebroadcast: a read publishes nothing."""
        seat = self._authorized_seat(raw_seat, params)
        game: Any = self.server.game  # type: ignore[attr-defined]
        try:
            state = game.current_state(seat)
        except ValueError as exc:  # defence in depth: seat already validated
            self._send_json_error(HTTPStatus.BAD_REQUEST, str(exc))
            return
        self._respond_state(state, republish=False)

    def _handle_seat_action(self, raw_seat: str, params: Dict[str, List[str]]) -> None:
        """`POST /seat/<n>` `{"action": "<token>"}` — applied only if it is
        `n`'s turn; otherwise 400 carrying the message raised by
        `DuelGame.apply_action`. The response is the new view of **the
        author**.

        `republish=False`: `DuelGame` has already published one state **per
        seat** (see its docstring); additionally rebroadcasting the body of
        this response would double the event on its author's side."""
        seat = self._authorized_seat(raw_seat, params)
        try:
            payload = self._read_json_body()
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json_error(HTTPStatus.BAD_REQUEST, "invalid JSON body")
            return
        except ValueError as exc:  # non-integer `Content-Length`
            self._refuse_unreadable_body(exc)
            return
        token = payload.get("action")
        if not isinstance(token, str) or not token:
            self._send_json_error(HTTPStatus.BAD_REQUEST, "'action' field missing or empty")
            return
        game: Any = self.server.game  # type: ignore[attr-defined]
        try:
            state = game.apply_action(token, seat)
        except ValueError as exc:
            self._send_json_error(HTTPStatus.BAD_REQUEST, str(exc))
            return
        self._respond_state(state, republish=False)

    def _handle_seat_new_hand(self, raw_seat: str, params: Dict[str, List[str]]) -> None:
        """`POST /seat/<n>/new-hand` — next hand, within the limit of the
        game; beyond it, 400 carrying the explicit refusal of `DuelGame`."""
        seat = self._authorized_seat(raw_seat, params)
        try:
            self._drain_body()
        except ValueError as exc:  # non-integer `Content-Length`
            self._refuse_unreadable_body(exc)
            return
        game: Any = self.server.game  # type: ignore[attr-defined]
        try:
            state = game.new_hand(seat)
        except ValueError as exc:
            self._send_json_error(HTTPStatus.BAD_REQUEST, str(exc))
            return
        self._respond_state(state, republish=False)

    # -- GET /replay ---------------------------------------------------------

    def _handle_replay(self, params: Dict[str, List[str]]) -> None:
        """`GET /replay?seat=<n>&token=…`: the complete replay of the game —
        **identical for both seats**. The token of ONE seat is enough to
        access it (same authentication pattern as `/seat/<n>`): the replay
        has a single point of view, everyone's, once the game is over — so
        there is nothing to choose between the two seats, unlike
        `/seat/<n>`.

        Duel mode inactive, no seat/token, or wrong token -> same refusals as
        `/seat/<n>` (400/403, pattern of `_authorized_seat`/`_handle_index`).
        Game not over -> 400 carrying the explicit refusal of
        `DuelGame.replay()` ("replay refused: k/N hands played"), never a
        card: the body of this refusal is a plain JSON error."""
        tokens = self._seat_tokens()
        if not tokens:
            raise _SeatAccessRefused(HTTPStatus.BAD_REQUEST, _DUEL_INACTIVE_MESSAGE)
        raw_seat = self._query_value(params, SEAT_PARAM)
        if raw_seat is None:
            raise _SeatAccessRefused(
                HTTPStatus.BAD_REQUEST,
                f"GET /replay requires ?{SEAT_PARAM}=<n> and the token of that seat "
                "— either of the two, the replay is the same for everyone",
            )
        self._authorized_seat(raw_seat, params)  # raises 400/403; the seat itself is irrelevant here

        game: Any = self.server.game  # type: ignore[attr-defined]
        replay_method = getattr(game, "replay", None)
        if not callable(replay_method):
            # Defence in depth: `tokens` is only non-empty in a duel, where
            # `game` is always a `DuelGame` — never reached in practice.
            self._send_json_error(HTTPStatus.BAD_REQUEST, _DUEL_INACTIVE_MESSAGE)
            return
        try:
            replay = replay_method()
        except ValueError as exc:
            self._send_json_error(HTTPStatus.BAD_REQUEST, str(exc))
            return
        body = to_json(replay).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # -- GET /events (SSE) --------------------------------------------------

    def _subscription_seat(self, params: Dict[str, List[str]]) -> Optional[int]:
        """The seat to subscribe to: `None` outside a duel (broadcast, the
        standard behaviour), the authenticated seat in a duel.

        In a duel, `?seat=` is **mandatory**: a seatless subscriber would
        never receive a single addressed payload (see "The routing rule",
        `pokerlm.table.protocol`), that is, a stream opened for nothing. An
        explicit refusal is better than a silence that is never blamed on the
        right culprit."""
        raw_seat = self._query_value(params, SEAT_PARAM)
        tokens = self._seat_tokens()
        if not tokens:
            if raw_seat is not None:
                raise _SeatAccessRefused(HTTPStatus.BAD_REQUEST, _DUEL_INACTIVE_MESSAGE)
            return None
        if raw_seat is None:
            raise _SeatAccessRefused(
                HTTPStatus.BAD_REQUEST,
                f"in duel mode, /events requires ?{SEAT_PARAM}=<n> and the token of that "
                "seat — a seatless stream would never receive any event",
            )
        return self._authorized_seat(raw_seat, params)

    def _handle_events(self, params: Dict[str, List[str]]) -> None:
        # Resolved BEFORE writing any header: a refusal must be able to come
        # out as a 400/403, not in the middle of a stream already announced 200.
        seat = self._subscription_seat(params)

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        broker: _EventBroker = self.server.broker  # type: ignore[attr-defined]
        q = broker.subscribe(seat)
        try:
            while True:
                try:
                    payload = q.get(timeout=HEARTBEAT_INTERVAL_S)
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    continue
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            # The client closed its connection — clean termination, not an
            # error to bubble up.
            pass
        finally:
            broker.unsubscribe(q)

    # -- POST /action, POST /new-hand ---------------------------------------

    def _refuse_unreadable_body(self, exc: ValueError) -> None:
        """Explicit 400 for a body we cannot read (non-integer
        `Content-Length`) — and closing of the connection: we do not know where
        this body ends, so the next request read on the same persistent
        connection would start in the middle of it."""
        self.close_connection = True
        self._send_json_error(HTTPStatus.BAD_REQUEST, str(exc))

    def _content_length(self) -> int:
        """Announced size of the body, or 0. A `Content-Length` header that is
        not an integer (`abc`, `-1`) raises a `ValueError` that the handlers
        TURN INTO a 400: without this catch, the `int()` bubbled up bare to
        `BaseHTTPRequestHandler`, which closed the connection without any
        response while spitting a traceback on the console — the worst of
        both worlds for a remote driver, which cannot tell whether it was
        refused or the server died."""
        raw = self.headers.get("Content-Length", "0") or "0"
        try:
            length = int(raw)
        except ValueError:
            raise ValueError(f"invalid Content-Length header: {raw!r}") from None
        if length < 0:
            raise ValueError(f"negative Content-Length header: {raw!r}")
        return length

    def _read_json_body(self) -> dict[str, Any]:
        length = self._content_length()
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def _drain_body(self) -> None:
        """Consumes the body of a request whose content does not interest us
        (`/seat/<n>/new-hand`). Leaving it in the buffer would desynchronise
        the persistent connection: the next request would start reading it as
        if it were its own request line."""
        length = self._content_length()
        if length:
            self.rfile.read(length)

    def _handle_action(self) -> None:
        try:
            payload = self._read_json_body()
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json_error(HTTPStatus.BAD_REQUEST, "invalid JSON body")
            return
        except ValueError as exc:  # non-integer `Content-Length`
            self._refuse_unreadable_body(exc)
            return
        token = payload.get("action")
        if not isinstance(token, str) or not token:
            self._send_json_error(HTTPStatus.BAD_REQUEST, "'action' field missing or empty")
            return
        game: Any = self.server.game  # type: ignore[attr-defined]  # StubGame or LiveGame
        try:
            state = game.apply_action(token)
        except ValueError as exc:
            # `LiveGame`: not the hero's turn, or an action of inconsistent
            # kind (`Engine.apply_action` refuses without correcting, see its
            # docstring) — `StubGame` never raises here.
            self._send_json_error(HTTPStatus.BAD_REQUEST, str(exc))
            return
        self._respond_state(state)

    def _handle_new_hand(self) -> None:
        game: Any = self.server.game  # type: ignore[attr-defined]  # StubGame or LiveGame
        try:
            state = game.new_hand()
        except ValueError as exc:
            # None of the three standard modes raises here — `DuelGame` does:
            # called without a seat (which is what this standard route does),
            # it refuses to return a state. Explicit 400 rather than a
            # traceback that would close the connection without a response.
            self._send_json_error(HTTPStatus.BAD_REQUEST, str(exc))
            return
        self._respond_state(state)

    def _handle_spectator(self) -> None:
        """`POST /spectator`: the contract specific to spectator mode —
        `{"command": "play"|"pause"|"step"}` and/or `{"speed": "0.5"|"1"|"2"|
        "instant"}`, at least one of the two. Meaningless outside spectator
        mode (`StubGame`/`LiveGame` have neither `control()` nor
        `set_speed()`): explicit 400 rather than an `AttributeError` that
        would bubble up as a 500."""
        try:
            payload = self._read_json_body()
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json_error(HTTPStatus.BAD_REQUEST, "invalid JSON body")
            return
        except ValueError as exc:  # non-integer `Content-Length`
            self._refuse_unreadable_body(exc)
            return
        game: Any = self.server.game  # type: ignore[attr-defined]
        if not hasattr(game, "control") or not hasattr(game, "set_speed"):
            self._send_json_error(
                HTTPStatus.BAD_REQUEST, "spectator mode not active on this server"
            )
            return
        command = payload.get("command")
        speed = payload.get("speed")
        if command is None and speed is None:
            self._send_json_error(
                HTTPStatus.BAD_REQUEST, "JSON body expected: 'command' and/or 'speed'"
            )
            return
        try:
            state = game.current_state()
            if speed is not None:
                state = game.set_speed(speed)
            if command is not None:
                state = game.control(command)
        except ValueError as exc:
            self._send_json_error(HTTPStatus.BAD_REQUEST, str(exc))
            return
        self._respond_state(state)

    def _respond_state(
        self,
        state: dict[str, Any],
        *,
        seat: Optional[int] = None,
        republish: bool = True,
    ) -> None:
        """Returns `state` to the author of the POST, and rebroadcasts it.

        The rebroadcast is **addressable**: `seat=None` (default) broadcasts
        to everyone — the standard behaviour of the three existing modes,
        unchanged — and `seat=N` only serves it to the subscribers of that
        seat. The response to a POST is the view of its AUTHOR: rebroadcasting
        it to everyone in a duel would send one seat's view to the other's
        subscribers (see "The routing rule", `pokerlm.table.protocol`).

        `republish=False` suppresses the rebroadcast, for a caller whose game
        class already publishes itself (`DuelGame` publishes both views on
        each mutation): without this notch, the author of the POST would
        receive their own state twice on the SSE stream."""
        payload = to_json(state)
        body = payload.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        if not republish:
            return
        broker: _EventBroker = self.server.broker  # type: ignore[attr-defined]
        broker.publish(payload, seat=seat)

    # -- errors --------------------------------------------------------------

    def _send_json_error(self, status: HTTPStatus, message: str) -> None:
        body = json.dumps({"error": message}).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_404(self) -> None:
        # Never serve arbitrary files from disk: any route outside the
        # explicit list above returns 404, full stop.
        body = b"404 not found"
        self.send_response(HTTPStatus.NOT_FOUND)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class UIServer(ThreadingHTTPServer):
    """`ThreadingHTTPServer` — one thread per connection, a sine qua non
    for an open SSE stream not to block the `POST`s (see the module
    docstring). `daemon_threads = True`: an SSE stream left open must never
    prevent the process from terminating cleanly on Ctrl-C."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        seed: int = 0,
        fixture_path: Path = FIXTURE_PATH,
        model: Any = None,
        device: str = "cpu",
        checkpoint_origin: str = "",
        model_seed: Optional[int] = None,
        temperature: float = DEFAULT_MODEL_TEMPERATURE,
        hero_seat: int = 0,
        spectator: bool = False,
        spectator_speed: str = DEFAULT_SPECTATOR_SPEED,
        duel: bool = False,
        duel_hands: int = DEFAULT_DUEL_HANDS,
        rule_bot: Optional[str] = None,
    ) -> None:
        """`rule_bot=<profile>`: the opposing seat is a rule bot
        (`pokerlm.league.rulebots`, a name of `PROFILES`; any other value is a
        `ValueError`), played by a `LiveGame` with a fixed human seat — no
        model: `model` is ignored and `torch` is never imported; `model_seed` (default
        `seed`) seeds the bot's deals, `checkpoint_origin` defaults to
        `rule_bot_label(profile)`. Like `duel`, tested before `model is None`.

        `model=None` (default): stub game (`StubGame`), the standard
        behaviour — **unchanged**, it is what `tests/test_ui_server.py`
        exercises. `model=<loaded PokerGPT>`, `spectator=False` (default):
        real engine (`LiveGame`, `pokerlm.table.engine.Engine` x
        `pokerlm.ui.agent.ModelAgent`) — a fixed human seat (`hero_seat`).
        `model=<...>`, `spectator=True`: real engine, BOTH seats driven by the
        model (`SpectatorGame`, `pokerlm.ui.mirror.make_mirror_agents` —
        `hero_seat` is then ignored). It is `pokerlm/ui/cli.py::run_ui()` that
        resolves and provides this model, never this module (which would
        otherwise stay loadable without `torch`).

        `duel=True`: duel mode (`DuelGame`), BOTH seats driven from the
        outside. Tested **first**, even before `model is None`, because a duel
        needs no model: `model` is ignored there, no `ModelAgent` is built and
        `torch` is never imported. The three paths below are strictly
        unchanged."""
        host = server_address[0]
        if host not in LOCAL_HOSTS:
            # Defence in depth: even when built directly (outside
            # `pokerlm/ui/cli.py`, which already makes this check), this server
            # cannot open a socket on a non-local interface.
            raise ValueError(
                f"UIServer refuses interface {host!r} — expected one of "
                f"{sorted(LOCAL_HOSTS)} (dev-only server, never exposed to the network)"
            )
        if rule_bot is not None:
            from pokerlm.league.rulebots import PROFILES  # pure numpy: no torch

            if rule_bot not in PROFILES:
                # Closed vocabulary: refused before a socket is opened.
                raise ValueError(f"unknown rule bot profile {rule_bot!r} — expected one of {PROFILES}")
        super().__init__(server_address, UIRequestHandler)
        self.broker = _EventBroker()
        #: One token per seat, drawn at startup — **only** in a duel: it is
        #: the only mode where two distinct people share a server. Outside a
        #: duel, this dictionary is empty, and it is what the handler queries
        #: to know whether the seat routes have a purpose (rather than an
        #: `isinstance(game, DuelGame)`, which would tie the routing to a
        #: specific class where it is the presence of tokens that matters).
        self.seat_tokens: Dict[int, str] = (
            {seat: secrets.token_urlsafe(SEAT_TOKEN_BYTES) for seat in SEATS}
            if duel
            else {}
        )
        if duel:
            self.game = DuelGame(
                engine=Engine(seed=seed),
                checkpoint=checkpoint_origin or DUEL_CHECKPOINT_LABEL,
                publish=self.broker.publish,
                seed=seed,
                max_hands=duel_hands,
            )
        elif rule_bot is not None:
            from pokerlm.league.rulebots import RuleBotAgent  # pure numpy: no torch

            self.game = LiveGame(
                engine=Engine(seed=seed),
                agent=RuleBotAgent(rule_bot),
                hero_seat=hero_seat,
                checkpoint=checkpoint_origin or rule_bot_label(rule_bot),
                publish=self.broker.publish,
                deal_seed_base=model_seed if model_seed is not None else seed,
            )
        elif model is None:
            self.game = StubGame(seed=seed, fixture_path=fixture_path)
        elif spectator:
            from pokerlm.ui.mirror import make_mirror_agents  # lazy import: torch

            engine = Engine(seed=seed)
            agent_seed = model_seed if model_seed is not None else seed
            agents = make_mirror_agents(model, device=device, seed=agent_seed, temperature=temperature)
            self.game = SpectatorGame(
                engine=engine,
                agents=agents,
                checkpoint=checkpoint_origin,
                publish=self.broker.publish,
                spectator_seeds=[agent_seed, agent_seed + 1],
                speed=spectator_speed,
            )
        else:
            from pokerlm.ui.agent import ModelAgent  # lazy import: torch

            engine = Engine(seed=seed)
            agent = ModelAgent(
                model,
                device=device,
                seed=model_seed if model_seed is not None else seed,
                temperature=temperature,
            )
            self.game = LiveGame(
                engine=engine,
                agent=agent,
                hero_seat=hero_seat,
                checkpoint=checkpoint_origin,
                publish=self.broker.publish,
            )

    def server_close(self) -> None:
        """Also stops the background thread of `SpectatorGame` if there is
        one — otherwise it would keep publishing into an orphaned `broker`
        after the server is closed (the thread is `daemon=True`, it would not
        block the process from exiting, but would still run for nothing as
        long as the process is alive)."""
        game = getattr(self, "game", None)
        shutdown = getattr(game, "shutdown", None)
        if callable(shutdown):
            shutdown()
        super().server_close()
