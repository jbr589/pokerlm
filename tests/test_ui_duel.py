"""The duel-mode judge: **no card of the opposing seat, anywhere, until the
game is over**.

Written independently of the mode's implementation, as a judge: if a property
below is false, the test fails and the application code is not touched here.

# The central property, and why it is written as a string sweep

A complete game is played **by the test** (both seats driven over HTTP,
several hands, at least one taken to showdown and at least one ended on a
fold). Everything a seat receives is captured **as is** — the body of every
`GET /seat/<n>`, of every `POST /seat/<n>`, of every
`POST /seat/<n>/new-hand`, and **all** the lines of its SSE stream (`data:`
lines AND heartbeats). That raw text is then swept, hand by hand, looking for
the two cards of the other seat.

A **string** sweep over the concatenated text, never a field-by-field
inspection: a field added tomorrow by mistake (a `hole_cards` put back into a
payload, a complete `cpn_lines` republished, a card slipped into an error
message) must make this test fail **without** anyone having thought of
adding it to a list of watched fields. That is the whole point: the judge
does not have to know the shape of the payloads to catch the leak.

The sweep is scoped **per hand**: the deck is reshuffled every hand, and a
card held by seat 0 in hand 3 may perfectly well, and legitimately, reappear
on the board or in seat 1's hand in hand 4.

# A segment's window: opening to opening, not up to the seal

The segment of hand K runs from the **opening of hand K** to the **opening
of hand K+1**, excluded — not up to its sealed end of hand. The nuance is not
cosmetic: it is *after* the seal that a "showdown reflex" regression would
republish the complete hand (the unprojected `HandResult`, indexed by
seat). A segment closed on the `sealed_hand_result` line would let that
payload fall into the segment of the **next** hand — where other cards are
sought — and, for the last hand, into **no** segment: the judge would stay
green on a real leak, measurable on the wire.

The segments therefore **tile** the stream: the end of one is, to the index,
the start of the next, and the last one absorbs everything that arrives after
the last hand (see `_drain_segment`). `test_segments_tile_the_stream_without_gaps`
checks this explicitly — without it the central property could shrink
without anyone noticing.

Two safeguards against a test that would pass for the wrong reasons:

- the cards sought are **asserted** to be those of the other seat (four
  distinct cards, read on the test side from `Engine.cpn_view`);
- a **positive control** requires each seat to see its OWN cards in its own
  text — without that, "no card found" would prove nothing more than a mute
  transport.

# No browser

Same idioms as `tests/test_ui_e2e.py`: small throwaway `http.client`
clients, a real server on an ephemeral port, the SSE stream read by a
dedicated thread. Headless Chrome is banned here — `--virtual-time-budget`
never hands control back on a page that holds an `EventSource` open.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import pytest

from pokerlm.table.protocol import EVENT_SEALED_HAND_RESULT, SEATS
from pokerlm.ui.server import UIServer

#: Seed of the game played by this module — determinism is a requirement of
#: the judge: the cards sought must be the same on every run, otherwise a
#: failure would not be replayable.
DUEL_SEED = 7

#: Four hands: showdown / fold / showdown / fold (see `_POLICIES`). At least
#: one of each is needed — showdown is the case where sealing is the most
#: tempting to open, fold the one where the opposing hand is never shown even
#: at a real table.
DUEL_HANDS = 4

#: `showdown` = "always call / check": heads-up, this policy systematically
#: takes the hand to showdown. `fold` = the first to speak folds.
_POLICIES = ("showdown", "fold", "showdown", "fold")

MAX_ACTIONS_PER_HAND = 200
SSE_SOCKET_TIMEOUT_S = 30.0
SSE_WAIT_TIMEOUT_S = 15.0

#: Window of silence that closes a segment (see `_drain_segment`). We do not
#: close on a fixed `sleep`: too short, it misses the late payload we are
#: precisely trying to catch; too long, it is paid on every hand. We wait
#: until NEITHER stream has produced a line for `SSE_QUIET_S`, capped at
#: `SSE_DRAIN_MAX_S`. The heartbeat (`: ping`, one every 15 s) is an order of
#: magnitude slower than the window: it cannot hold it open.
SSE_QUIET_S = 0.25
SSE_DRAIN_MAX_S = 3.0


# ── Throwaway HTTP clients (idioms of tests/test_ui_e2e.py) ─────────────────


def _get(host: str, port: int, path: str) -> Tuple[int, str]:
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8")
    finally:
        conn.close()


def _post(host: str, port: int, path: str, payload: Optional[dict] = None) -> Tuple[int, str]:
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        body = b"" if payload is None else json.dumps(payload).encode("utf-8")
        conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8")
    finally:
        conn.close()


def _q(token: str) -> str:
    return quote(token, safe="")


def _bootstrap_state(body: str) -> Dict[str, Any]:
    """The state inlined in the page (`window.__BOOTSTRAP__`) — same
    extraction as `tests/test_ui_e2e.py`."""
    marker = "window.__BOOTSTRAP__ = "
    start = body.index(marker) + len(marker)
    end = body.index(";</script>", start)
    return json.loads(body[start:end])


# ── A seat's SSE stream, read by a dedicated thread ─────────────────────────


class _SeatTap:
    """A `GET /events?seat=<n>&token=…` kept open, whose **every** raw line
    is accumulated by a dedicated thread.

    A thread rather than a blocking read on demand: the test must be able
    to post an action and then see what has arrived, without ever risking
    being left hanging on a `readline()` that will not come. The lines are
    kept **raw** (`: ping` heartbeats included): the judge sweeps everything
    that crosses the socket, not only what it knows how to decode."""

    def __init__(self, host: str, port: int, seat: int, token: str) -> None:
        self._conn = http.client.HTTPConnection(host, port, timeout=SSE_SOCKET_TIMEOUT_S)
        self._conn.request("GET", f"/events?seat={seat}&token={_q(token)}")
        self.response = self._conn.getresponse()
        assert self.response.status == HTTPStatus.OK, (
            f"/events?seat={seat} with the right token -> {self.response.status}"
        )
        self._lines: List[str] = []
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        try:
            while True:
                line = self.response.readline()
                if not line:
                    return
                with self._lock:
                    self._lines.append(line.decode("utf-8", errors="replace"))
        except Exception:  # socket closed by close(), or timeout: normal end
            return

    def lines(self) -> List[str]:
        with self._lock:
            return list(self._lines)

    def wait_for_event(self, event: str, *, since: int, timeout: float = SSE_WAIT_TIMEOUT_S) -> int:
        """Index (in `lines()`) of the first `data:` line carrying `event`,
        sought from `since` onwards. Raises if the deadline expires — never
        an infinite loop."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for idx, line in enumerate(self.lines()[since:], start=since):
                if not line.startswith("data:"):
                    continue
                try:
                    payload = json.loads(line[len("data:") :].strip())
                except json.JSONDecodeError:
                    continue
                if payload.get("event") == event:
                    return idx
            time.sleep(0.02)
        raise AssertionError(f"no {event!r} event received within {timeout}s on this stream")

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass


# ── A seat's complete channel: HTTP + SSE, captured as is ───────────────────


@dataclass
class _SeatChannel:
    seat: int
    token: str
    #: `None` for the tests that do not read the SSE: the channel is then
    #: reduced to the HTTP bodies, and the marks count only those.
    tap: Optional[_SeatTap] = None
    http_bodies: List[str] = field(default_factory=list)

    def _sse(self) -> List[str]:
        return self.tap.lines() if self.tap is not None else []

    def mark(self) -> Tuple[int, int]:
        return (len(self.http_bodies), len(self._sse()))

    def text_since(self, mark: Tuple[int, int], until: Optional[Tuple[int, int]] = None) -> str:
        """Everything this seat received between two marks, concatenated: HTTP
        bodies and SSE lines, with no sorting or filtering."""
        http_end, sse_end = until if until is not None else self.mark()
        return "\n".join(self.http_bodies[mark[0] : http_end] + self._sse()[mark[1] : sse_end])


@dataclass
class _HandRecord:
    hand_number: int
    policy: str
    cards: List[List[str]]  # cards[seat] = the two cards of that seat
    board: List[str]
    segments: List[str]  # segments[seat] = everything that seat received for this hand
    sealed: List[dict]  # sealed[seat] = its sealed end of hand
    went_to_showdown: bool
    #: Bounds of the segment, per seat — kept so that the tiling of the stream
    #: is verifiable (`test_segments_tile_the_stream_without_gaps`) and not
    #: merely asserted in a comment.
    starts: List[Tuple[int, int]]
    ends: List[Tuple[int, int]]


@dataclass
class _PlayedGame:
    hands: List[_HandRecord]
    replay_status: int
    replay_body: str
    #: What crossed the socket AFTER the last segment was closed, per seat.
    #: Must be free of any `data:` — otherwise the drain is too short and a
    #: payload escapes every segment, exactly the defect this duel mode fixes.
    tails: List[str]


def _drain_segment(channels: List[_SeatChannel]) -> List[Tuple[int, int]]:
    """Lets the stream fall silent, then returns the closing mark per seat.

    The seal is not the last thing a hand can push: the server may still
    publish behind it (a table state, a complete `HandResult` republished by
    mistake…). Closing the segment on the `sealed_hand_result` line would
    amount to not looking where the most likely leak occurs. So we wait for
    quiescence — bounded on both sides, never an arbitrary `sleep`."""
    deadline = time.monotonic() + SSE_DRAIN_MAX_S
    snapshot = [channel.mark() for channel in channels]
    quiet_deadline = time.monotonic() + SSE_QUIET_S
    while time.monotonic() < deadline:
        time.sleep(0.02)
        current = [channel.mark() for channel in channels]
        if current != snapshot:
            snapshot = current
            quiet_deadline = time.monotonic() + SSE_QUIET_S
            continue
        if time.monotonic() >= quiet_deadline:
            break
    return [channel.mark() for channel in channels]


# ── Scripted driving of the two seats ───────────────────────────────────────


def _choose_token(legal: List[Dict[str, Any]], *, policy: str, first_action: bool) -> str:
    tokens = {a["token"] for a in legal}
    assert tokens, "no legal action offered to the seat whose turn it is"
    if policy == "fold" and first_action:
        assert "f" in tokens, f"no fold offered to the first to speak: {sorted(tokens)}"
        return "f"
    if "c" in tokens:
        return "c"
    if "x" in tokens:
        return "x"
    return "f"


def _seat_state(host: str, port: int, channel: _SeatChannel) -> dict:
    status, body = _get(host, port, f"/seat/{channel.seat}?token={_q(channel.token)}")
    channel.http_bodies.append(body)
    assert status == HTTPStatus.OK, f"GET /seat/{channel.seat} -> {status}: {body}"
    return json.loads(body)


def _seat_action(host: str, port: int, channel: _SeatChannel, token: str) -> dict:
    status, body = _post(
        host, port, f"/seat/{channel.seat}?token={_q(channel.token)}", {"action": token}
    )
    channel.http_bodies.append(body)
    assert status == HTTPStatus.OK, f"POST /seat/{channel.seat} {token!r} -> {status}: {body}"
    return json.loads(body)


def _seat_new_hand(host: str, port: int, channel: _SeatChannel) -> dict:
    status, body = _post(host, port, f"/seat/{channel.seat}/new-hand?token={_q(channel.token)}")
    channel.http_bodies.append(body)
    assert status == HTTPStatus.OK, f"POST /seat/{channel.seat}/new-hand -> {status}: {body}"
    return json.loads(body)


def _play_one_hand(host: str, port: int, channels: List[_SeatChannel], *, policy: str) -> None:
    """Plays the hand in progress to its end, both seats driven by this test.
    Every state read and every action response is captured in the channel of
    the seat concerned."""
    first_action = True
    for _ in range(MAX_ACTIONS_PER_HAND):
        probe = _seat_state(host, port, channels[0])
        to_act = probe["to_act"]
        if to_act is None:
            return
        state = probe if to_act == 0 else _seat_state(host, port, channels[to_act])
        token = _choose_token(state["legal_actions"], policy=policy, first_action=first_action)
        first_action = False
        _seat_action(host, port, channels[to_act], token)
    raise AssertionError("suspicious betting loop: the hand does not end")


def _engine_of(server: UIServer):
    """The server's live engine — read **on the test side** to learn the
    cards of both seats. It is the only legitimate source: by construction,
    no duel client can obtain both before the end, and a judge that deduced
    them from the payloads received would already be proving the leak."""
    engine = getattr(server.game, "_engine", None)
    assert engine is not None, "DuelGame no longer exposes its engine: judge to be rewritten"
    return engine


def _hole_cards(server: UIServer) -> List[List[str]]:
    engine = _engine_of(server)
    return [list(engine.cpn_view(seat)[6:8]) for seat in SEATS]


# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def duel_server():
    """A real `UIServer` in duel mode on an ephemeral port. No model, no
    `torch`: a duel loads none."""
    server = UIServer(("127.0.0.1", 0), seed=DUEL_SEED, duel=True, duel_hands=DUEL_HANDS)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield host, port, server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
        assert not thread.is_alive(), "the server thread did not finish — thread leak"


@pytest.fixture(scope="module")
def played_game():
    """A COMPLETE duel game, played only once for the whole module:
    `DUEL_HANDS` hands, both seats driven by the test, all the traffic of
    each seat captured hand by hand, then the final replay requested."""
    server = UIServer(("127.0.0.1", 0), seed=DUEL_SEED, duel=True, duel_hands=DUEL_HANDS)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    tokens = dict(server.seat_tokens)
    channels = [
        _SeatChannel(seat=seat, token=tokens[seat], tap=_SeatTap(host, port, seat, tokens[seat]))
        for seat in SEATS
    ]
    hands: List[_HandRecord] = []
    try:
        # The opening mark of hand K is also the CLOSING mark of hand K-1:
        # the segments touch, nothing falls between two.
        # It is taken BEFORE the POST that opens the hand, because it is that
        # response that already carries the cards of the new hand.
        marks = [channel.mark() for channel in channels]
        for index, policy in enumerate(_POLICIES):
            if index > 0:
                _seat_new_hand(host, port, channels[index % 2])

            cards = _hole_cards(server)
            _play_one_hand(host, port, channels, policy=policy)

            # The sealed end of hand of BOTH seats is awaited: it is kept as
            # is (`_HandRecord.sealed`) and serves as proof that the hand is
            # indeed finished on both sides.
            sealed: List[dict] = []
            for seat, channel in enumerate(channels):
                idx = channel.tap.wait_for_event(EVENT_SEALED_HAND_RESULT, since=marks[seat][1])
                line = channel.tap.lines()[idx]
                sealed.append(json.loads(line[len("data:") :].strip()))

            # …but the segment is NOT closed on that line: it is closed
            # once the stream has fallen silent, hence after everything the
            # server still pushes behind the seal. That is where a "showdown
            # reflex" regression would republish the complete hand.
            ends = _drain_segment(channels)

            engine = _engine_of(server)
            hands.append(
                _HandRecord(
                    hand_number=engine.hand_number,
                    policy=policy,
                    cards=cards,
                    board=list(engine.board),
                    segments=[
                        channels[seat].text_since(marks[seat], ends[seat]) for seat in SEATS
                    ],
                    sealed=sealed,
                    went_to_showdown=engine.went_to_showdown,
                    starts=list(marks),
                    ends=list(ends),
                )
            )
            marks = ends

        # The replay, for its part, legitimately reveals EVERYTHING: it is
        # requested after the last segment has been closed, and its body
        # enters none of them.
        replay_status, replay_body = _get(
            host, port, f"/replay?seat=0&token={_q(tokens[0])}"
        )
        tails = [channels[seat].text_since(marks[seat]) for seat in SEATS]
        yield _PlayedGame(
            hands=hands,
            replay_status=replay_status,
            replay_body=replay_body,
            tails=tails,
        )
    finally:
        for channel in channels:
            channel.tap.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


# ══════════════════════════════════════════════════════════════════════════
# The central property
# ══════════════════════════════════════════════════════════════════════════


def _assert_distinct_cards(cards: List[List[str]]) -> None:
    """Without this guard, searching for "the other's cards" could amount to
    searching for one's own (or an empty string) — a test green for nothing."""
    assert len(cards) == len(SEATS), f"cards expected for {len(SEATS)} seats: {cards!r}"
    for seat, pair in enumerate(cards):
        assert len(pair) == 2, f"seat {seat}: two cards expected, got {pair!r}"
        for code in pair:
            assert isinstance(code, str) and len(code) == 2, f"suspicious card: {code!r}"
    assert len(set(cards[0]) | set(cards[1])) == 4, (
        f"the four cards must be distinct — {cards!r}"
    )


def test_scripted_game_does_cover_a_showdown_and_a_fold(played_game):
    """The judge is only worth anything if the game it judges contains both
    cases: a showdown (the most tempting to unseal) and a fold."""
    assert len(played_game.hands) == DUEL_HANDS
    showdowns = [h.hand_number for h in played_game.hands if h.went_to_showdown]
    folds = [h.hand_number for h in played_game.hands if not h.went_to_showdown]
    assert showdowns, f"no hand taken to showdown: {[h.policy for h in played_game.hands]}"
    assert folds, f"no hand ended on a fold: {[h.policy for h in played_game.hands]}"
    for hand in played_game.hands:
        for seat in SEATS:
            assert hand.sealed[seat]["went_to_showdown"] == hand.went_to_showdown, (
                f"hand {hand.hand_number}, seat {seat}: the sealed end lies about the showdown"
            )


def test_segments_tile_the_stream_without_gaps(played_game):
    """The sweep's window, verified for itself.

    This test guards the judge against its own shrinking. As long as the
    segment of hand K closed on its `sealed_hand_result` line, any payload
    arriving behind it fell either into the segment of hand K+1 (where other
    cards are sought), or — on the last hand — into no segment at all:
    republishing the complete hand just after the seal left the judge green
    on a real leak. Three things are therefore required:

    1. the first segment starts from the channel's origin — nothing before it;
    2. the closing of one segment is, to the index, the opening of the next;
    3. after the last segment, no `data:` line any more — the drain did
       absorb the late events instead of letting them slip through."""
    hands = played_game.hands
    assert len(hands) == DUEL_HANDS
    for seat in SEATS:
        assert hands[0].starts[seat] == (0, 0), (
            f"seat {seat}: the first segment does not start from the channel's origin "
            f"({hands[0].starts[seat]}) — some traffic escapes the sweep"
        )
        for previous, following in zip(hands, hands[1:]):
            assert previous.ends[seat] == following.starts[seat], (
                f"seat {seat}: gap between hand {previous.hand_number} "
                f"(closed at {previous.ends[seat]}) and hand "
                f"{following.hand_number} (opened at {following.starts[seat]}) — "
                "a payload arriving in between is swept by nobody"
            )
        for previous, following in zip(hands, hands[1:]):
            assert following.ends[seat] >= following.starts[seat], (
                f"seat {seat}: segment of hand {following.hand_number} is back to front"
            )

        leftover = [
            line
            for line in played_game.tails[seat].splitlines()
            if line.startswith("data:")
        ]
        assert not leftover, (
            f"seat {seat}: {len(leftover)} SSE payload(s) arrived AFTER the "
            "last segment was closed — the drain is too short and these "
            f"lines are swept by no hand:\n" + "\n".join(leftover[:5])
        )


def test_no_opponent_card_in_anything_a_seat_receives(played_game):
    """THE test of this file: exhaustive string sweep, hand by hand, over the
    entirety of the text received by each seat."""
    for hand in played_game.hands:
        _assert_distinct_cards(hand.cards)
        for seat in SEATS:
            opponent = 1 - seat
            text = hand.segments[seat]
            assert text.strip(), (
                f"hand {hand.hand_number}, seat {seat}: no text captured — "
                "the sweep would prove nothing"
            )

            # Positive control: this seat MUST see its own cards.
            for code in hand.cards[seat]:
                assert code in text, (
                    f"hand {hand.hand_number}, seat {seat}: its own card {code!r} "
                    "is absent from everything it received — the sweep is searching in a vacuum"
                )

            # The property: neither of the two opposing cards, anywhere.
            for code in hand.cards[opponent]:
                if code in text:
                    position = text.index(code)
                    excerpt = text[max(0, position - 180) : position + 180]
                    raise AssertionError(
                        f"LEAK — hand {hand.hand_number} ({hand.policy}): card "
                        f"{code!r} of seat {opponent} appears in what seat "
                        f"{seat} receives.\nseat 0 cards = {hand.cards[0]}, "
                        f"seat 1 cards = {hand.cards[1]}, board = {hand.board}\n"
                        f"…{excerpt}…"
                    )


def test_sealed_hand_end_carries_only_its_recipients_view(played_game):
    """The readable complement of the sweep: the sealed form itself. A string
    sweep says "nothing leaks"; this says "and here is what is there
    instead"."""
    for hand in played_game.hands:
        for seat in SEATS:
            sealed = hand.sealed[seat]
            assert sealed["hero_seat"] == seat
            assert sealed["hero_cards"] == hand.cards[seat]
            assert "hole_cards" not in sealed, (
                "the complete form (indexed by seat) must never cross the SSE"
            )
            assert "cpn_lines" not in sealed, (
                "the two CPN views must never cross the SSE before the replay"
            )
            for code in hand.cards[1 - seat]:
                assert code not in json.dumps(sealed, ensure_ascii=False)


# ══════════════════════════════════════════════════════════════════════════
# The end-of-game replay
# ══════════════════════════════════════════════════════════════════════════


def test_final_replay_reveals_both_views_of_every_hand(played_game):
    """After the last hand, and only then, everything is revealed — including
    the hands sealed much earlier in the game."""
    assert played_game.replay_status == HTTPStatus.OK, (
        f"GET /replay after the last hand -> {played_game.replay_status}: "
        f"{played_game.replay_body}"
    )
    replay = json.loads(played_game.replay_body)
    assert replay["seed"] == DUEL_SEED, "the replay must carry the seed of THIS game"
    assert len(replay["hands"]) == DUEL_HANDS, (
        f"{len(replay['hands'])} hands revealed for {DUEL_HANDS} played"
    )
    for hand, revealed in zip(played_game.hands, replay["hands"]):
        assert revealed["hand_number"] == hand.hand_number
        assert revealed["board"] == hand.board
        assert len(revealed["cpn_lines"]) == len(SEATS)
        for seat in SEATS:
            for code in hand.cards[seat]:
                assert code in revealed["cpn_lines"][seat], (
                    f"hand {hand.hand_number}: card {code!r} of seat {seat} is missing "
                    f"from the revealed view — {revealed['cpn_lines'][seat]!r}"
                )
        # The revelation is indeed symmetrical: each view carries ITS cards,
        # and the replay carries both views.
        assert revealed["went_to_showdown"] == hand.went_to_showdown
    body = played_game.replay_body
    for hand in played_game.hands:
        for seat in SEATS:
            for code in hand.cards[seat]:
                assert code in body


# ══════════════════════════════════════════════════════════════════════════
# The refusals: token, turn to speak, premature replay
# ══════════════════════════════════════════════════════════════════════════


@pytest.fixture
def duel_in_progress(duel_server):
    """A duel **with a hand in play, postflop**: cards dealt, board open,
    `to_act` not null. It is the only state where a sweep of the inherited
    routes has anything to find — between two hands, there would be nothing
    to leak, and the test would pass for nothing."""
    host, port, server = duel_server
    tokens = dict(server.seat_tokens)
    channels = [
        _SeatChannel(seat=seat, token=tokens[seat]) for seat in SEATS
    ]
    for _ in range(MAX_ACTIONS_PER_HAND):
        state = _seat_state(host, port, channels[0])
        if state["to_act"] is None:
            raise AssertionError("the hand ended before reaching the flop")
        if state["board"]:
            break
        seat = state["to_act"]
        acting = state if seat == 0 else _seat_state(host, port, channels[seat])
        _seat_action(host, port, channels[seat], _choose_token(
            acting["legal_actions"], policy="showdown", first_action=False
        ))
    else:
        raise AssertionError("the flop never arrived")

    cards = _hole_cards(server)
    _assert_distinct_cards(cards)
    engine = _engine_of(server)
    assert engine.board, "no board: the hand is not postflop"
    assert engine.to_act is not None, "the hand is over: it is no longer \"in progress\""
    return host, port, server, tokens, cards


def _assert_no_card(body: str, cards: List[List[str]], *, what: str) -> None:
    for seat in SEATS:
        for code in cards[seat]:
            assert code not in body, (
                f"{what} contains card {code!r} of seat {seat} — seat "
                f"0 cards = {cards[0]}, seat 1 cards = {cards[1]}\n{body[:2000]}"
            )


def test_missing_wrong_or_other_seat_token_is_refused(duel_in_progress):
    host, port, _server, tokens, cards = duel_in_progress
    cases = [
        ("GET", "/seat/0"),
        ("GET", "/seat/0?token="),
        ("GET", "/seat/0?token=wrong"),
        ("GET", f"/seat/0?token={_q(tokens[1])}"),  # the OTHER seat's token
        ("GET", f"/seat/1?token={_q(tokens[0])}"),
        ("GET", "/events?seat=0"),
        ("GET", "/events?seat=1&token=wrong"),
        ("GET", f"/events?seat=1&token={_q(tokens[0])}"),
        ("POST", "/seat/0"),
        ("POST", f"/seat/1?token={_q(tokens[0])}"),
        ("POST", "/seat/0/new-hand?token=wrong"),
    ]
    for method, path in cases:
        if method == "GET":
            status, body = _get(host, port, path)
        else:
            status, body = _post(host, port, path, {"action": "c"})
        assert status == HTTPStatus.FORBIDDEN, (
            f"{method} {path} -> {status} (403 expected): {body}"
        )
        _assert_no_card(body, cards, what=f"the refusal of {method} {path}")


def test_out_of_turn_action_refused_and_table_unchanged(duel_in_progress):
    host, port, server, tokens, cards = duel_in_progress
    engine = _engine_of(server)
    out_of_turn = 1 - engine.to_act
    channels = [_SeatChannel(seat=seat, token=tokens[seat]) for seat in SEATS]
    before = [_seat_state(host, port, channels[seat]) for seat in SEATS]

    status, body = _post(
        host, port, f"/seat/{out_of_turn}?token={_q(tokens[out_of_turn])}", {"action": "c"}
    )
    assert status == HTTPStatus.BAD_REQUEST, f"POST out of turn -> {status}: {body}"
    assert "turn" in body, f"the refusal must say why: {body}"
    _assert_no_card(body, cards, what="the refusal of an out-of-turn action")

    after = [_seat_state(host, port, channels[seat]) for seat in SEATS]
    assert after == before, (
        "a refused action moved the table all the same:\n"
        f"before = {before}\nafter = {after}"
    )
    assert _hole_cards(server) == cards, "the cards changed after a refused action"


def test_replay_refused_before_the_end_and_without_any_card(duel_in_progress):
    host, port, _server, tokens, cards = duel_in_progress

    status, body = _get(host, port, f"/replay?seat=0&token={_q(tokens[0])}")
    assert status == HTTPStatus.BAD_REQUEST, f"GET /replay mid-game -> {status}: {body}"
    assert "replay" in body.lower(), f"the refusal must say what it is about: {body}"
    _assert_no_card(body, cards, what="the refusal of /replay before the end")

    # And the authentication refusal comes BEFORE everything else.
    for path in ("/replay", "/replay?seat=0", "/replay?seat=0&token=wrong"):
        status, body = _get(host, port, path)
        assert status in (HTTPStatus.BAD_REQUEST, HTTPStatus.FORBIDDEN), (
            f"GET {path} -> {status}: {body}"
        )
        _assert_no_card(body, cards, what=f"the refusal of GET {path}")


# ══════════════════════════════════════════════════════════════════════════
# The inherited routes: the vector we forget because it does not go through
# /seat/<n>
# ══════════════════════════════════════════════════════════════════════════


def test_index_without_token_leaks_no_card_with_a_hand_in_play(duel_in_progress):
    """`GET /` used to inline the COMPLETE state in `window.__BOOTSTRAP__`,
    without any token. Sweep of the **entire** HTML,
    mid-hand."""
    host, port, _server, _tokens, cards = duel_in_progress
    status, body = _get(host, port, "/")
    assert status == HTTPStatus.FORBIDDEN, f"GET / without a token -> {status}"
    _assert_no_card(body, cards, what="the page served by GET / without a token")
    assert "__BOOTSTRAP__" not in body, (
        "GET / without a token still inlines a bootstrap — even an empty one, it is the "
        f"door that duel mode closes:\n{body[:2000]}"
    )
    assert '"hero_cards"' not in body, "no table state must be inlined"
    for seat in SEATS:
        assert f"/seat/{seat}?token=" not in body, (
            "the public page must not hand out the seat URLs either"
        )


def _page_shell() -> str:
    """The STATIC shell of the page, rendered on an empty state.

    Why it is needed here, and only here: unlike the JSON payloads (swept
    raw, with no safety net, in the central test), the page's HTML embeds a
    constant template — CSS and `app.js` — which contains, by accident, runs
    of two characters identical to card codes: the colour `#2c3e50` carries
    `2c`, and the comment of `renderCard` literally quotes `6d` as an
    example. Searching for `6d` in the entire HTML would therefore find that
    comment, not a leak — a test red for the wrong reason, as harmful as a
    test green for the wrong reason.

    The remedy keeps the sweep exhaustive without weakening it: we compare
    the **number of occurrences** in the served page with that in this
    shell. One occurrence more than the constant = an occurrence coming from
    the inlined state, hence a leak. A field added tomorrow by mistake still
    makes the test fail, without anything needing to be declared."""
    from pokerlm.ui.page import render_page

    return render_page(json.dumps({}))


def test_index_with_token_serves_only_that_seats_cards(duel_in_progress):
    host, port, _server, tokens, cards = duel_in_progress
    shell = _page_shell()
    for seat in SEATS:
        status, body = _get(host, port, f"/?seat={seat}&token={_q(tokens[seat])}")
        assert status == HTTPStatus.OK, f"GET /?seat={seat} with its token -> {status}: {body[:400]}"
        for code in cards[seat]:
            assert body.count(code) > shell.count(code), (
                f"seat {seat}'s page does not show its own card {code!r} "
                f"({body.count(code)} occurrence(s), of which {shell.count(code)} in the "
                "static shell) — the following sweep would prove nothing"
            )
        for code in cards[1 - seat]:
            surplus = body.count(code) - shell.count(code)
            if surplus > 0:
                position = body.rindex(code)
                raise AssertionError(
                    f"LEAK — seat {seat}'s page contains {surplus} occurrence(s) "
                    f"too many of card {code!r} of seat {1 - seat}:\n"
                    f"…{body[max(0, position - 200) : position + 200]}…"
                )


def test_events_without_seat_is_refused_in_duel(duel_in_progress):
    host, port, _server, _tokens, cards = duel_in_progress
    status, body = _get(host, port, "/events")
    assert status == HTTPStatus.BAD_REQUEST, (
        f"bare GET /events in a duel -> {status} (400 expected: a stream without a seat would "
        f"never receive anything): {body[:400]}"
    )
    _assert_no_card(body, cards, what="the refusal of bare GET /events")


def test_legacy_posts_without_token_do_not_touch_the_table(duel_in_progress):
    """`POST /action` and `POST /new-hand` are the two other inherited
    routes that do not go through `/seat/<n>`: they have neither seat nor
    token. In a duel, they must be refused **without changing anything** — a
    third party without a token must not be able to play an action, nor burn
    a hand of the game (which, on the last hand, would open the replay and
    unseal all the cards)."""
    host, port, server, tokens, cards = duel_in_progress
    channels = [_SeatChannel(seat=seat, token=tokens[seat]) for seat in SEATS]
    before = [_seat_state(host, port, channels[seat]) for seat in SEATS]

    for path, payload in (("/action", {"action": "c"}), ("/new-hand", None)):
        status, body = _post(host, port, path, payload)
        assert status == HTTPStatus.BAD_REQUEST, (
            f"POST {path} in a duel, without a token -> {status}: {body[:300]}"
        )
        _assert_no_card(body, cards, what=f"the refusal of POST {path}")

    after = [_seat_state(host, port, channels[seat]) for seat in SEATS]
    assert after == before, (
        "an inherited route without a token moved the table:\n"
        f"before = {before}\nafter = {after}"
    )
    assert _hole_cards(server) == cards, (
        "the cards changed: an inherited route opened a new hand"
    )


def test_repeated_parameters_and_seats_outside_the_table_are_refused(duel_in_progress):
    host, port, _server, tokens, cards = duel_in_progress
    for path in (
        f"/seat/2?token={_q(tokens[0])}",
        f"/seat/+0?token={_q(tokens[0])}",
        f"/seat/%200?token={_q(tokens[0])}",
        f"/?seat=0&seat=1&token={_q(tokens[0])}",
        f"/?seat=0&token={_q(tokens[0])}&token={_q(tokens[1])}",
        f"/events?seat=0&seat=1&token={_q(tokens[0])}",
    ):
        status, body = _get(host, port, path)
        assert status in (HTTPStatus.BAD_REQUEST, HTTPStatus.FORBIDDEN, HTTPStatus.NOT_FOUND), (
            f"GET {path} -> {status}: {body[:300]}"
        )
        _assert_no_card(body, cards, what=f"the refusal of GET {path}")


# ══════════════════════════════════════════════════════════════════════════
# Non-regression: the three historical modes have not moved
# ══════════════════════════════════════════════════════════════════════════


def test_outside_duel_seat_routes_do_not_exist_and_index_is_unchanged():
    """Stub mode (`model=None`) is the witness of the historical modes:
    `GET /` still serves its bootstrap without a token, a bare `/events` is
    still accepted, and the seat routes answer 400 "duel mode not active"."""
    server = UIServer(("127.0.0.1", 0), seed=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        assert server.seat_tokens == {}, "no seat token must be drawn outside a duel"

        status, body = _get(host, port, "/")
        assert status == HTTPStatus.OK, f"GET / outside a duel -> {status}"
        assert "__BOOTSTRAP__" in body, "the historical bootstrap has disappeared outside a duel"

        status, body = _get(host, port, "/seat/0")
        assert status == HTTPStatus.BAD_REQUEST, f"GET /seat/0 outside a duel -> {status}: {body}"
        assert "duel" in body

        status, body = _get(host, port, "/?seat=0")
        assert status == HTTPStatus.BAD_REQUEST, f"GET /?seat=0 outside a duel -> {status}: {body}"

        status, body = _get(host, port, "/replay?seat=0&token=x")
        assert status == HTTPStatus.BAD_REQUEST, f"GET /replay outside a duel -> {status}: {body}"

        # A bare `/events` remains the historical behaviour: an open stream.
        conn = http.client.HTTPConnection(host, port, timeout=10)
        try:
            conn.request("GET", "/events")
            resp = conn.getresponse()
            assert resp.status == HTTPStatus.OK, f"bare GET /events outside a duel -> {resp.status}"
            assert resp.getheader("Content-Type") == "text/event-stream"
        finally:
            conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def test_self_check_20_hands_seed_0_still_yields_the_output_pasted_in_the_doc():
    """Duel-mode non-regression: `python -m pokerlm ui --self-check --hands
    20 --seed 0` must yield EXACTLY the output pasted in
    `docs/9-playing-against-the-model.md`. The judge is not rewritten here: it is
    `pokerlm.checkdocs` (that of `make check`) which compares, applied to this
    single command."""
    pytest.importorskip("torch")
    from pokerlm.checkdocs import (
        REPO_ROOT,
        check_command,
        extract_commands,
        format_divergence,
        missing_requirements,
    )

    doc = REPO_ROOT / "docs" / "9-playing-against-the-model.md"
    assert doc.exists(), f"chapter not found: {doc}"
    expected = "python -m pokerlm ui --self-check --hands 20 --seed 0"
    # The doc appends `--checkpoint <path>` at the end: we keep the prefix.
    commands = [cmd for cmd in extract_commands(doc) if cmd.command.strip().startswith(expected)]
    assert commands, (
        f"the command {expected!r} is no longer in {doc.name} — the reference output "
        "of the self-check is therefore guarded by nobody any more"
    )
    for cmd in commands:
        missing = missing_requirements(cmd)
        if missing:
            pytest.skip(f"missing prerequisite(s): {', '.join(missing)} (see the README, 'Reference checkpoint')")
        divergence = check_command(cmd)
        assert divergence is None, "\n".join(format_divergence(divergence))


def test_play_and_spectator_modes_still_start():
    """Duel mode touches `UIServer.__init__` and the routing: the two modes
    that load a model must still start and serve their page, without a token
    and without a seat."""
    pytest.importorskip("torch")
    from pokerlm.sample import resolve_device, resolve_model

    device = resolve_device("cpu")
    model, origin = resolve_model(None, seed=0, device=device)
    for spectator in (False, True):
        server = UIServer(
            ("127.0.0.1", 0),
            seed=3,
            model=model,
            device=device,
            checkpoint_origin=origin,
            model_seed=3,
            hero_seat=0,
            spectator=spectator,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        host, port = server.server_address[:2]
        try:
            assert server.seat_tokens == {}, (
                f"spectator={spectator}: no seat token outside a duel"
            )
            status, body = _get(host, port, "/")
            assert status == HTTPStatus.OK, f"spectator={spectator}: GET / -> {status}"
            state = _bootstrap_state(body)
            assert state["hero_seat"] in SEATS
            assert state["spectator"] is spectator, (
                f"spectator={spectator}: the bootstrap declares itself "
                f"spectator={state['spectator']!r}"
            )
            assert "duel" not in state, (
                "the duel-mode keys must appear in no other mode"
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=10)
