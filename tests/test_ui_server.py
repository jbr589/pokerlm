"""Tests of `pokerlm.ui.server` and `pokerlm.ui.cli` — the transport, not the game.

The server serves a **stub game** (`StubGame`, derived from
`tests/fixtures/ui_state_sample.json`): these tests prove no poker rule,
only the HTTP/SSE contract that `LiveGame` plugs into the real engine.

Five families:

  (a) the basic routes: `GET /`, `POST /action`, `POST /new-hand`, 404;
  (b) the SSE stream: content type, implicit heartbeat, broadcast to N
      simultaneous listeners;
  (c) **the regression test that matters**: an open SSE stream must never
      block a `POST /action` — that is the reason `ThreadingHTTPServer`
      exists rather than `HTTPServer`. It was verified red under
      `HTTPServer` before this file was written;
  (d) the CLI: a non-local `--host` is refused, before a socket is even
      opened;
  (e) spectator mode: `SpectatorGame` wired onto the HTTP transport —
      `POST /spectator` (play/pause/step/speed), `POST /action` refused
      (no human seat), the page carries the honest banner;
  (f) duel mode: the **seat-addressed** transport (`_EventBroker`) and
      `DuelGame` — what each seat receives, and above all what it never
      receives;
  (g) the `/seat/<n>` routes, the per-seat token and the CLI's `--duel`
      mode: two different views behind two distinct tokens, and the three
      doors closed (`GET /` without a token, `GET /events` without a seat,
      any seat route outside duel mode).
"""

from __future__ import annotations

import contextlib
import http.client
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

import pytest

from pokerlm.ui.cli import DEFAULT_SELF_CHECK_HANDS, run_ui
from pokerlm.ui.server import (
    DEFAULT_DUEL_HANDS,
    DUEL_CHECKPOINT_LABEL,
    LOCAL_HOSTS,
    SEAT_PARAM,
    SEAT_TOKEN_PARAM,
    UIServer,
    _EventBroker,
    seat_url,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "ui_state_sample.json"


# ── Fixture: a real server, on an ephemeral port, in a thread ───────────────


@pytest.fixture
def running_server():
    server = UIServer(("127.0.0.1", 0))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield host, port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive(), "the server thread did not finish — thread leak"


# ── Small throwaway HTTP clients ────────────────────────────────────────────


def _get(host: str, port: int, path: str) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
    conn = http.client.HTTPConnection(host, port, timeout=5)
    conn.request("GET", path)
    resp = conn.getresponse()
    return conn, resp


def _post(host: str, port: int, path: str, payload: dict | None = None) -> tuple[int, dict]:
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        body = json.dumps(payload if payload is not None else {}).encode("utf-8")
        conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read()
        data = json.loads(raw) if raw else {}
        return resp.status, data
    finally:
        conn.close()


def _post_with_raw_content_length(host: str, port: int, path: str, value: str) -> tuple[int, dict]:
    """POST whose `Content-Length` header is written AS IS (`abc`, `-1`) —
    which `_post` cannot do, since `http.client` computes a valid header
    itself. Returns `(status, JSON body)`, or `(0, {})` if the server closed
    the connection without answering — the regression we want to see red."""
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.putrequest("POST", path, skip_accept_encoding=True)
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", value)
        conn.endheaders()
        try:
            resp = conn.getresponse()
        except http.client.HTTPException:
            return 0, {}
        raw = resp.read()
        try:
            return resp.status, json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            return resp.status, {}
    finally:
        conn.close()


def _open_sse(host: str, port: int) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
    conn = http.client.HTTPConnection(host, port, timeout=5)
    conn.request("GET", "/events")
    resp = conn.getresponse()
    return conn, resp


def _read_next_data_line(resp: http.client.HTTPResponse) -> bytes:
    """Reads the SSE stream up to the next `data: ...` line (skips empty
    lines and `: ping` heartbeats)."""
    while True:
        line = resp.readline()
        assert line, "SSE stream closed before an event arrived"
        if line.startswith(b"data:"):
            return line


# ══════════════════════════════════════════════════════════════════════════
# (a) Basic routes
# ══════════════════════════════════════════════════════════════════════════


def test_index_renders_bootstrap_state(running_server):
    host, port = running_server
    conn, resp = _get(host, port, "/")
    try:
        body = resp.read().decode("utf-8")
        assert resp.status == 200
        assert resp.getheader("Content-Type", "").startswith("text/html")
        # It does not matter whether the page comes from the real
        # `pokerlm.ui.page.render_page` or from the local fallback
        # (`_fallback_render_page`): both inline the complete bootstrap.
        assert "__BOOTSTRAP__" in body
        assert "table_state" in body
        fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        assert fixture["checkpoint"] in body
    finally:
        conn.close()


def test_post_action_returns_and_evolves_state(running_server):
    host, port = running_server
    status1, state1 = _post(host, port, "/action", {"action": "x"})
    assert status1 == 200
    assert state1["event"] == "table_state"
    assert state1["action_history"][-1] == "(stub) action applied: x"

    status2, state2 = _post(host, port, "/action", {"action": "c"})
    assert status2 == 200
    assert len(state2["action_history"]) == len(state1["action_history"]) + 1
    assert state2["action_history"][-1] == "(stub) action applied: c"


def test_post_action_missing_field_is_bad_request(running_server):
    host, port = running_server
    status, data = _post(host, port, "/action", {})
    assert status == 400
    assert "error" in data


def test_post_new_hand_advances_hand_number(running_server):
    host, port = running_server
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    status, state = _post(host, port, "/new-hand", {})
    assert status == 200
    assert state["hand_number"] == fixture["hand_number"] + 1
    assert state["action_history"] == fixture["action_history"]


def test_unknown_path_returns_404(running_server):
    host, port = running_server
    conn, resp = _get(host, port, "/does-not-exist")
    resp.read()
    conn.close()
    assert resp.status == 404

    conn_post = http.client.HTTPConnection(host, port, timeout=5)
    conn_post.request("POST", "/nope", body=b"{}")
    r = conn_post.getresponse()
    r.read()
    conn_post.close()
    assert r.status == 404


# ══════════════════════════════════════════════════════════════════════════
# (b) The SSE stream
# ══════════════════════════════════════════════════════════════════════════


def test_events_stream_is_sse_and_receives_pushed_events(running_server):
    host, port = running_server
    conn, resp = _open_sse(host, port)
    try:
        assert resp.status == 200
        assert resp.getheader("Content-Type") == "text/event-stream"
        assert resp.getheader("Cache-Control") == "no-cache"
        assert resp.getheader("X-Accel-Buffering") == "no"

        _post(host, port, "/action", {"action": "x"})
        line1 = _read_next_data_line(resp)
        assert b"table_state" in line1

        _post(host, port, "/action", {"action": "c"})
        line2 = _read_next_data_line(resp)
        assert b"table_state" in line2

        assert line1 != line2
    finally:
        conn.close()


def test_events_broadcast_to_two_simultaneous_listeners(running_server):
    """One queue per client: a second tab must never stay frozen behind the
    first."""
    host, port = running_server
    conn_a, resp_a = _open_sse(host, port)
    conn_b, resp_b = _open_sse(host, port)
    try:
        assert resp_a.status == 200
        assert resp_b.status == 200

        _post(host, port, "/action", {"action": "x"})

        line_a = _read_next_data_line(resp_a)
        line_b = _read_next_data_line(resp_b)
        assert line_a == line_b
        assert b"table_state" in line_a
    finally:
        conn_a.close()
        conn_b.close()


# ══════════════════════════════════════════════════════════════════════════
# (c) The regression test that matters: ThreadingHTTPServer vs HTTPServer
# ══════════════════════════════════════════════════════════════════════════


def test_open_sse_stream_does_not_block_concurrent_post(running_server):
    """An SSE stream left open must NEVER stop a `POST /action` on ANOTHER
    connection from completing quickly.

    Under `http.server.HTTPServer` (not threaded), the `/events` handler —
    which never returns until the client closes — monopolises the single
    processing thread: every subsequent connection, this `POST` included,
    stays blocked waiting to be accepted. This test then fails by timeout
    (the POST's connect()/getresponse() exceeds the 2 s budget, or even
    raises `socket.timeout` depending on the client's margin). Under
    `ThreadingHTTPServer` (what `UIServer` really uses), each connection has
    its own thread: the POST completes independently of the SSE stream left
    open.

    Verified red by hand by substituting `HTTPServer` for
    `ThreadingHTTPServer` in `pokerlm/ui/server.py`, then put back — so this
    file continuously tests the corrected version.
    """
    host, port = running_server
    conn_sse, resp_sse = _open_sse(host, port)
    try:
        assert resp_sse.status == 200  # the stream is indeed established and open

        start = time.monotonic()
        status, state = _post(host, port, "/action", {"action": "x"})
        elapsed = time.monotonic() - start

        assert status == 200
        assert state["event"] == "table_state"
        assert elapsed < 2.0, (
            f"POST /action took {elapsed:.2f}s while an SSE stream stayed "
            "open — sign of a non-threaded server (HTTPServer) instead of "
            "ThreadingHTTPServer"
        )
    finally:
        conn_sse.close()


# ══════════════════════════════════════════════════════════════════════════
# (d) Non-local `--host`: refused before any socket is opened
# ══════════════════════════════════════════════════════════════════════════


def test_local_hosts_include_loopback():
    assert "127.0.0.1" in LOCAL_HOSTS


def test_run_ui_refuses_non_local_host(capsys):
    args = argparse_namespace(host="0.0.0.0", port=0, seed=0, no_open=True)
    code = run_ui(args)
    captured = capsys.readouterr()
    assert code == 1
    assert "0.0.0.0" in captured.err
    assert "refused" in captured.err


def test_uiserver_construction_refuses_non_local_host():
    with pytest.raises(ValueError):
        UIServer(("0.0.0.0", 0))


def argparse_namespace(**kwargs):
    import argparse

    return argparse.Namespace(**kwargs)


# ══════════════════════════════════════════════════════════════════════════
# `python -m pokerlm ui --help` — the subcommand is indeed registered
# ══════════════════════════════════════════════════════════════════════════


def test_ui_subcommand_help_lists_expected_options():
    result = subprocess.run(
        [sys.executable, "-m", "pokerlm", "ui", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0
    assert "--port" in result.stdout
    assert "--host" in result.stdout
    assert "--seed" in result.stdout
    assert "--no-open" in result.stdout
    assert "--spectator" in result.stdout
    assert "--self-check" in result.stdout
    assert "--hands" in result.stdout


def test_default_self_check_hands_matches_selfcheck_module():
    """`pokerlm.ui.cli.DEFAULT_SELF_CHECK_HANDS` is a deliberate DUPLICATE of
    `pokerlm.ui.selfcheck.DEFAULT_HANDS` (see the comment on the constant in
    `cli.py` — importing `selfcheck` from `cli.py` would break its laziness
    with respect to `torch`). This test is the safeguard that stops the two
    from silently diverging."""
    from pokerlm.ui.selfcheck import DEFAULT_HANDS

    assert DEFAULT_SELF_CHECK_HANDS == DEFAULT_HANDS


# ══════════════════════════════════════════════════════════════════════════
# (e) Spectator mode — both seats driven by the model
# ══════════════════════════════════════════════════════════════════════════


def _tiny_spectator_model():
    """Same pattern as `tests/test_ui_agent.py::_tiny_model` — tiny and
    untrained, enough to exercise the WIRING (HTTP transport,
    `SpectatorGame`), not the quality of the decisions."""
    torch = pytest.importorskip("torch")
    from pokerlm.model import build_model

    model = build_model(seed=0, context_len=64, dim=32, n_layers=2, n_heads=2)
    model.eval()
    return model, torch


@pytest.fixture
def spectator_server():
    model, _torch = _tiny_spectator_model()
    server = UIServer(
        ("127.0.0.1", 0),
        seed=3,
        model=model,
        device="cpu",
        checkpoint_origin="test-ckpt-spectator",
        model_seed=3,
        temperature=1.0,
        spectator=True,
        spectator_speed="instant",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield host, port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive(), "the server thread did not finish — thread leak"


def test_spectator_page_carries_the_honest_banner(spectator_server):
    host, port = spectator_server
    conn, resp = _get(host, port, "/")
    try:
        body = resp.read().decode("utf-8")
        assert resp.status == 200
        assert 'class="spectator-banner"' in body, "the honest banner must be rendered"
        assert "SAME model policy" in body
        # the two derived seeds (agent_seed, agent_seed + 1) — cf.
        # `pokerlm.ui.mirror.make_mirror_agents`.
        assert "seeds 3 and 4" in body
        # No human action button in spectator mode.
        assert 'class="actions-row"' not in body
        assert 'id="spectator-controls"' in body
    finally:
        conn.close()


def test_spectator_post_action_is_refused(spectator_server):
    """No human seat in spectator mode: `POST /action` (the `LiveGame`
    contract) must be refused with a clear message, never a 500."""
    host, port = spectator_server
    status, data = _post(host, port, "/action", {"action": "c"})
    assert status == 400
    assert "spectator" in data["error"]


def _bootstrap_state(body: str) -> dict:
    marker = "window.__BOOTSTRAP__ = "
    start = body.index(marker) + len(marker)
    end = body.index(";</script>", start)
    return json.loads(body[start:end])


def test_spectator_control_play_pause_step_and_speed(spectator_server):
    """`play`/`pause`/`step`/`speed` all return an up-to-date state, and
    `spectator_playing` does reflect the most recent command — a spectator
    who chains `step`s always stays paused in between."""
    host, port = spectator_server

    status, state = _post(host, port, "/spectator", {"command": "pause"})
    assert status == 200
    assert state["spectator_playing"] is False

    status, state = _post(host, port, "/spectator", {"command": "step"})
    assert status == 200
    time.sleep(0.2)  # lets the background thread run the requested tick

    conn, resp = _get(host, port, "/")
    try:
        state = _bootstrap_state(resp.read().decode("utf-8"))
    finally:
        conn.close()
    assert state["spectator_playing"] is False, (
        "still paused after a step — no surprise resumption into continuous play"
    )

    status, state = _post(host, port, "/spectator", {"speed": "2"})
    assert status == 200
    assert state["spectator_speed"] == "2"

    status, state = _post(host, port, "/spectator", {"command": "play"})
    assert status == 200
    assert state["spectator_playing"] is True


def test_spectator_set_speed_rejects_unknown_value(spectator_server):
    host, port = spectator_server
    status, data = _post(host, port, "/spectator", {"speed": "warp"})
    assert status == 400
    assert "speed" in data["error"]


def test_spectator_control_rejects_unknown_command(spectator_server):
    host, port = spectator_server
    status, data = _post(host, port, "/spectator", {"command": "fast-forward"})
    assert status == 400
    assert "command" in data["error"]


def test_spectator_route_rejects_empty_body(spectator_server):
    host, port = spectator_server
    status, data = _post(host, port, "/spectator", {})
    assert status == 400
    assert "error" in data


def test_spectator_route_404_outside_spectator_mode(running_server):
    """`running_server` serves `StubGame` (no spectator mode): `POST
    /spectator` must fail cleanly (400), never an `AttributeError`
    surfacing as a 500."""
    host, port = running_server
    status, data = _post(host, port, "/spectator", {"command": "play"})
    assert status == 400
    assert "spectator" in data["error"]


# ══════════════════════════════════════════════════════════════════════════
# (f) Duel mode — the seat-addressed transport, and `DuelGame`
# ══════════════════════════════════════════════════════════════════════════
#
# These tests cover what each seat receives and, above all, what it
# **never** receives: the routing rule of the "The routing rule" section of
# `pokerlm.table.protocol` ("no event built for seat N must reach a
# subscriber of another seat").
#
# The seat is declared at SUBSCRIPTION time (`broker.subscribe(seat=…)`), not
# in the URL: `GET /events?seat=<n>` and the `/seat/<n>` routes are covered
# further down. The tests that exercise the routing therefore go through the
# broker and through `DuelGame` directly — the HTTP transport itself is
# already covered by (a) to (c), and an HTTP test below checks that an SSE
# subscriber **without** a seat receives nothing addressed.

DUEL_SEED = 7


@contextlib.contextmanager
def _duel_server(**kwargs):
    """A duel-mode server on an ephemeral port, **without a model** — same
    pattern as `spectator_server`, except that no `torch` is required (a duel
    instantiates no `ModelAgent`)."""
    server = UIServer(("127.0.0.1", 0), seed=DUEL_SEED, duel=True, **kwargs)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield server, host, port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive(), "the server thread did not finish — thread leak"


@pytest.fixture
def duel_server():
    with _duel_server() as running:
        yield running


def _drain(q) -> list[dict]:
    """Everything waiting in a subscriber queue, deserialised."""
    out = []
    while not q.empty():
        out.append(json.loads(q.get_nowait()))
    return out


def _play_until_hand_over(game) -> None:
    """Passive line (`c`, otherwise `x`) until the hand ends: never folding
    nor going all-in, it always reaches SHOWDOWN — which is the case that
    matters, since the sealing must hold there too."""
    for _ in range(200):  # safety bound: never an infinite loop in a test
        seat = game.current_state(0)["to_act"]
        if seat is None:
            return
        tokens = [a["token"] for a in game.current_state(seat)["legal_actions"]]
        game.apply_action("c" if "c" in tokens else "x", seat)
    raise AssertionError("the hand did not finish within 200 passive actions")


# ── The addressable broker ──────────────────────────────────────────────────


def test_broker_addressed_payload_never_reaches_another_seat():
    """THE duel-mode test: a payload addressed to seat 0 reaches neither the
    seat 1 subscriber nor a seatless subscriber."""
    broker = _EventBroker()
    q0 = broker.subscribe(seat=0)
    q1 = broker.subscribe(seat=1)
    q_bare = broker.subscribe()

    broker.publish('{"for":0}', seat=0)

    assert q0.get_nowait() == '{"for":0}'
    assert q1.empty(), "seat 1 received an event built for seat 0"
    assert q_bare.empty(), "a seatless subscriber received an addressed event"

    broker.publish('{"for":1}', seat=1)
    assert q1.get_nowait() == '{"for":1}'
    assert q0.empty()
    assert q_bare.empty()


def test_broker_broadcast_still_reaches_every_subscriber():
    """`seat=None` on publication = broadcast to everyone, the historical
    behaviour that the three existing modes keep unchanged."""
    broker = _EventBroker()
    q0 = broker.subscribe(seat=0)
    q_bare = broker.subscribe()

    broker.publish('{"for":"all"}')

    assert q0.get_nowait() == '{"for":"all"}'
    assert q_bare.get_nowait() == '{"for":"all"}'


def test_broker_unsubscribe_stops_addressed_delivery():
    broker = _EventBroker()
    q0 = broker.subscribe(seat=0)
    broker.unsubscribe(q0)
    broker.publish('{"for":0}', seat=0)
    assert q0.empty()


def test_broker_refuses_a_seat_outside_the_table():
    """Closed vocabulary: a seat outside the table is refused on both sides,
    never cast (a phantom subscriber would be a mute stream, a phantom
    publication a lost event)."""
    broker = _EventBroker()
    with pytest.raises(ValueError, match="outside the table"):
        broker.subscribe(seat=2)
    with pytest.raises(ValueError, match="outside the table"):
        broker.publish("{}", seat=-1)
    with pytest.raises(ValueError, match="outside the table"):
        broker.subscribe(seat=True)  # `True in (0, 1)` is True in Python


# ── `DuelGame`: a mandatory seat, everywhere ────────────────────────────────


def test_duel_current_state_without_seat_raises_and_yields_nothing(duel_server):
    """A bare `current_state()` returns **no** state: it raises. That is what
    stops `GET /` (which calls it bare, and inlines the JSON without a token)
    from becoming an unauthenticated leak."""
    server, _host, _port = duel_server
    with pytest.raises(ValueError) as excinfo:
        server.game.current_state()
    assert "seat" in str(excinfo.value)
    assert "no state" in str(excinfo.value)


def test_duel_apply_action_without_seat_raises(duel_server):
    server, _host, _port = duel_server
    with pytest.raises(ValueError, match="no state"):
        server.game.apply_action("f")


def test_duel_state_is_per_seat_and_never_shows_the_other_hand(duel_server):
    server, _host, _port = duel_server
    state0 = server.game.current_state(0)
    state1 = server.game.current_state(1)

    assert state0["hero_seat"] == 0
    assert state1["hero_seat"] == 1
    assert state0["hero_cards"] != state1["hero_cards"]
    assert state0["checkpoint"] == DUEL_CHECKPOINT_LABEL
    # Nothing in one seat's view may contain a card of the other.
    for card in state1["hero_cards"]:
        assert card not in json.dumps(state0)
    for card in state0["hero_cards"]:
        assert card not in json.dumps(state1)


def test_duel_street_bets_are_public_and_identical_in_both_views(duel_server):
    """`street_bets_bb` (the chips in front of each seat) is public: both
    seats' views carry the SAME values, and they agree with the pot — the
    additive field reaches remote drivers too, so it must leak nothing
    seat-specific."""
    server, _host, _port = duel_server
    state0 = server.game.current_state(0)
    state1 = server.game.current_state(1)
    assert state0["street_bets_bb"] == state1["street_bets_bb"]
    assert sorted(state0["street_bets_bb"]) == [0.5, 1.0], "preflop: the two blinds"
    assert state0["pot_bb"] == pytest.approx(sum(state0["street_bets_bb"]))


def test_duel_apply_action_out_of_turn_is_refused(duel_server):
    """One driver cannot play in the other's place."""
    server, _host, _port = duel_server
    to_act = server.game.current_state(0)["to_act"]
    other = 1 - to_act
    with pytest.raises(ValueError, match="not seat"):
        server.game.apply_action("f", other)
    # …and the game has not moved either.
    assert server.game.journal["events"] == ["new"]


def test_duel_action_publishes_one_state_per_seat_addressed(duel_server):
    """Two subscribers declared on different seats receive DIFFERENT
    payloads — each its own, neither the other's."""
    server, _host, _port = duel_server
    q0 = server.broker.subscribe(seat=0)
    q1 = server.broker.subscribe(seat=1)
    q_bare = server.broker.subscribe()

    to_act = server.game.current_state(0)["to_act"]
    tokens = [a["token"] for a in server.game.current_state(to_act)["legal_actions"]]
    server.game.apply_action("c" if "c" in tokens else "x", to_act)

    events0 = _drain(q0)
    events1 = _drain(q1)
    assert [e["event"] for e in events0] == ["table_state"]
    assert [e["event"] for e in events1] == ["table_state"]
    assert events0[0]["hero_seat"] == 0
    assert events1[0]["hero_seat"] == 1
    assert events0[0] != events1[0]
    for card in events1[0]["hero_cards"]:
        assert card not in json.dumps(events0[0])
    assert _drain(q_bare) == [], "a seatless subscriber received a duel state"


def test_duel_hand_end_is_sealed_on_both_sides(duel_server):
    """End of hand: each seat receives **its** sealed form — never the
    complete form, even on a real showdown."""
    server, _host, _port = duel_server
    q0 = server.broker.subscribe(seat=0)
    q1 = server.broker.subscribe(seat=1)

    _play_until_hand_over(server.game)

    sealed0 = [e for e in _drain(q0) if e["event"] == "sealed_hand_result"]
    sealed1 = [e for e in _drain(q1) if e["event"] == "sealed_hand_result"]
    assert len(sealed0) == 1 and len(sealed1) == 1
    s0, s1 = sealed0[0], sealed1[0]

    assert s0["went_to_showdown"] is True, "the passive line must go to showdown"
    assert s0["hero_seat"] == 0 and s1["hero_seat"] == 1
    # The complete form was NEVER published: neither its keys, nor the
    # opposing cards, on either side.
    for sealed, other in ((s0, s1), (s1, s0)):
        assert "hole_cards" not in sealed
        assert "cpn_lines" not in sealed
        for card in other["hero_cards"]:
            assert card not in json.dumps(sealed)
    # `session_score_bb` is ITS seat's score, not the other's.
    assert s0["session_score_bb"] == s0["net_bb"][0]
    assert s1["session_score_bb"] == s1["net_bb"][1]


def test_duel_journal_is_append_only_and_exact(duel_server):
    """The journal's historical form: `{"seed": N, "events": ["new", …]}`."""
    server, _host, _port = duel_server
    game = server.game
    assert game.journal == {"seed": DUEL_SEED, "events": ["new"]}

    to_act = game.current_state(0)["to_act"]
    game.apply_action("f", to_act)
    assert game.journal == {"seed": DUEL_SEED, "events": ["new", "f"]}

    game.new_hand(0)
    assert game.journal == {"seed": DUEL_SEED, "events": ["new", "f", "new"]}

    # A copy, never the live list: a game is not rewritten.
    stolen = game.journal
    stolen["events"].append("x")
    assert game.journal["events"] == ["new", "f", "new"]


def test_duel_new_hand_refuses_beyond_the_hand_limit():
    """The game is bounded: beyond it, an explicit refusal (the replay that
    unseals the hands must eventually arrive)."""
    with _duel_server(duel_hands=2) as (server, _host, _port):
        game = server.game
        _play_until_hand_over(game)  # hand 1 closed: without that, the "hand in progress" guard refuses
        game.new_hand(0)  # hand 2: the last one allowed
        _play_until_hand_over(game)
        with pytest.raises(ValueError, match="game over"):
            game.new_hand(0)
        assert game.journal["events"].count("new") == 2
        assert game.journal["events"][-1] != "new", "no 'new' was written by the refusal"


def test_duel_new_hand_in_the_middle_of_a_hand_is_refused_and_leaves_the_journal_intact():
    """The guard that saves the unsealing. Without it, a perfectly legitimate
    seat that opens a hand mid-hand writes `["new", "new"]` to the journal —
    append-only, hence final — and `GET /replay` then refuses with
    "inconsistent journal" to BOTH players until the end of the game, with
    no possible repair. What is locked down here: the refusal, the journal
    UNCHANGED, and a game that remains playable afterwards."""
    with _duel_server(duel_hands=2) as (server, _host, _port):
        game = server.game
        to_act = game.current_state(0)["to_act"]
        assert to_act is not None, "the first hand must be in progress"
        before = game.journal

        with pytest.raises(ValueError, match="not over"):
            game.new_hand(to_act)
        assert game.journal == before

        # And the hand in progress carries on exactly as if nothing had happened.
        _play_until_hand_over(game)
        assert game.journal["events"].count("new") == 1
        game.new_hand(0)
        assert game.current_state(0)["hand_number"] == 2


def test_duel_index_route_never_serves_a_state(duel_server):
    """The duel-mode invariant, served cleanly: in a duel, `GET /`
    **without** a seat or token returns no state — 403 and a neutral page,
    never a bootstrap (see `UIRequestHandler._handle_index`). The test still
    accepts both forms (raw close or error code): it is the absence of state
    that is locked down, not the code chosen."""
    _server, host, port = duel_server
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.request("GET", "/")
        try:
            resp = conn.getresponse()
        except http.client.HTTPException:
            return  # the connection closed without a response: no state served
        body = resp.read().decode("utf-8", errors="replace")
        assert resp.status >= 400, "GET / served a page in duel mode"
        assert resp.status == 403
        assert "__BOOTSTRAP__" not in body
        assert "duel mode" in body
    finally:
        conn.close()


def test_duel_server_never_imports_torch():
    """A duel instantiates no `ModelAgent`: building the server must not
    load `torch`. Verified in a fresh subprocess — in THIS process, another
    suite may already have imported it."""
    code = (
        "import sys\n"
        "from pokerlm.ui.server import UIServer\n"
        "s = UIServer(('127.0.0.1', 0), seed=1, duel=True)\n"
        "assert 'torch' not in sys.modules, 'torch was loaded in duel mode'\n"
        "s.server_close()\n"
        "print('without torch')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "without torch" in result.stdout


# ══════════════════════════════════════════════════════════════════════════
# (g) The `/seat/<n>` routes, the per-seat token, and `--duel` mode
# ══════════════════════════════════════════════════════════════════════════
#
# What these tests lock down: two DIFFERENT views behind two distinct tokens,
# and the three doors closed — `GET /` without a token, `GET /events`
# without a seat, and any seat route outside duel mode.


def _query(seat: object = None, token: str | None = None) -> str:
    parts = []
    if seat is not None:
        parts.append(f"{SEAT_PARAM}={seat}")
    if token is not None:
        parts.append(f"{SEAT_TOKEN_PARAM}={quote(token, safe='')}")
    return ("?" + "&".join(parts)) if parts else ""


def _get_json(host: str, port: int, path: str) -> tuple[int, dict]:
    """`{}` if the body is not JSON — a 404 returns `text/plain`
    (`_send_404`), and it is its STATUS that matters, not its body."""
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        raw = resp.read()
        if not raw:
            return resp.status, {}
        try:
            return resp.status, json.loads(raw)
        except json.JSONDecodeError:
            return resp.status, {}
    finally:
        conn.close()


def _get_text(host: str, port: int, path: str) -> tuple[int, str]:
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()


def _seat_state(host: str, port: int, seat: int, token: str) -> dict:
    status, data = _get_json(host, port, f"/seat/{seat}{_query(token=token)}")
    assert status == 200, data
    return data


# ── `GET /seat/<n>`: two views, two tokens ──────────────────────────────────


def test_duel_seat_routes_serve_two_different_views(duel_server):
    """THE seat-routing test: each seat reads ITS view through its own route,
    and neither carries a card of the other."""
    server, host, port = duel_server
    tokens = server.seat_tokens

    state0 = _seat_state(host, port, 0, tokens[0])
    state1 = _seat_state(host, port, 1, tokens[1])

    assert state0["event"] == "table_state" and state1["event"] == "table_state"
    assert state0["hero_seat"] == 0 and state1["hero_seat"] == 1
    assert state0 != state1
    assert state0["hero_cards"] != state1["hero_cards"]
    for card in state1["hero_cards"]:
        assert card not in json.dumps(state0), "seat 0's view carries a card of seat 1"
    for card in state0["hero_cards"]:
        assert card not in json.dumps(state1), "seat 1's view carries a card of seat 0"
    # Nothing more than a `TableState`: no duel-specific form.
    assert set(state0) == set(json.loads(json.dumps(server.game.current_state(0))))


def test_duel_seat_tokens_are_two_distinct_secrets(duel_server):
    server, _host, _port = duel_server
    tokens = server.seat_tokens
    assert set(tokens) == {0, 1}
    assert tokens[0] != tokens[1]
    assert all(len(t) >= 16 for t in tokens.values())


def test_duel_seat_route_refuses_a_wrong_or_missing_token(duel_server):
    server, host, port = duel_server
    tokens = server.seat_tokens

    status, data = _get_json(host, port, "/seat/0")
    assert status == 403 and "token" in data["error"]

    status, data = _get_json(host, port, f"/seat/0{_query(token='not-the-right-one')}")
    assert status == 403 and "token" in data["error"]

    # The OTHER seat's token is no good either: that is the whole point of
    # drawing two.
    status, data = _get_json(host, port, f"/seat/0{_query(token=tokens[1])}")
    assert status == 403 and "token" in data["error"]


def test_duel_seat_route_refuses_a_seat_outside_the_table(duel_server):
    """`n` outside {0, 1}: explicit 400, never an `AttributeError` as a 500 —
    and never a silent cast (`" 0"`, `"+0"`, `"00"` would give 0 under
    `int()`)."""
    server, host, port = duel_server
    token = server.seat_tokens[0]
    for raw in ("2", "-1", "%2B0", "00", "abc", ""):
        status, data = _get_json(host, port, f"/seat/{raw}{_query(token=token)}")
        assert status in (400, 404), f"/seat/{raw} answered {status}"
        if status == 400:
            assert "outside the table" in data["error"]


def test_duel_malformed_seat_path_is_404(duel_server):
    server, host, port = duel_server
    token = server.seat_tokens[0]
    for path in ("/seat", "/seat/0/nope", "/seat/0/new-hand/x"):
        status, _data = _get_json(host, port, f"{path}{_query(token=token)}")
        assert status == 404, f"{path} answered {status}"
    # `/seat/<n>/new-hand` exists, but as POST only.
    status, _data = _get_json(host, port, f"/seat/0/new-hand{_query(token=token)}")
    assert status == 404


def test_duel_seat_state_route_publishes_nothing(duel_server):
    """A read publishes nothing: `GET /seat/<n>` answers without rebroadcasting."""
    server, host, port = duel_server
    q0 = server.broker.subscribe(seat=0)
    _seat_state(host, port, 0, server.seat_tokens[0])
    assert _drain(q0) == []


# ── `POST /seat/<n>`: the action, and the out-of-turn refusal ───────────────


def test_duel_seat_post_action_applies_and_returns_the_authors_view(duel_server):
    server, host, port = duel_server
    tokens = server.seat_tokens
    to_act = server.game.current_state(0)["to_act"]
    tokens_legal = [a["token"] for a in server.game.current_state(to_act)["legal_actions"]]
    action = "c" if "c" in tokens_legal else "x"

    status, state = _post(
        host, port, f"/seat/{to_act}{_query(token=tokens[to_act])}", {"action": action}
    )
    assert status == 200
    assert state["hero_seat"] == to_act, "the response must be the AUTHOR's view"
    assert server.game.journal["events"] == ["new", action]


def test_duel_seat_post_action_out_of_turn_is_refused(duel_server):
    """400 carrying the explicit message raised by `DuelGame`, and the game
    has not moved."""
    server, host, port = duel_server
    to_act = server.game.current_state(0)["to_act"]
    other = 1 - to_act
    status, data = _post(
        host, port, f"/seat/{other}{_query(token=server.seat_tokens[other])}", {"action": "f"}
    )
    assert status == 400
    assert "not seat" in data["error"]
    assert server.game.journal["events"] == ["new"]


def test_duel_seat_post_action_refuses_a_wrong_token_before_touching_the_game(duel_server):
    server, host, port = duel_server
    to_act = server.game.current_state(0)["to_act"]
    status, data = _post(
        host, port, f"/seat/{to_act}{_query(token='wrong')}", {"action": "f"}
    )
    assert status == 403 and "token" in data["error"]
    assert server.game.journal["events"] == ["new"], "an action was applied without a token"


def test_duel_seat_post_action_requires_the_action_field(duel_server):
    server, host, port = duel_server
    to_act = server.game.current_state(0)["to_act"]
    status, data = _post(
        host, port, f"/seat/{to_act}{_query(token=server.seat_tokens[to_act])}", {}
    )
    assert status == 400 and "action" in data["error"]


def test_duel_seat_post_action_publishes_exactly_one_state_per_seat(duel_server):
    """`republish=False`: `DuelGame` already publishes both views — the author
    must not receive its own twice."""
    server, host, port = duel_server
    q0 = server.broker.subscribe(seat=0)
    q1 = server.broker.subscribe(seat=1)
    to_act = server.game.current_state(0)["to_act"]
    legal = [a["token"] for a in server.game.current_state(to_act)["legal_actions"]]
    _post(
        host,
        port,
        f"/seat/{to_act}{_query(token=server.seat_tokens[to_act])}",
        {"action": "c" if "c" in legal else "x"},
    )
    assert [e["event"] for e in _drain(q0)] == ["table_state"]
    assert [e["event"] for e in _drain(q1)] == ["table_state"]


# ── `POST /seat/<n>/new-hand` ───────────────────────────────────────────────


def test_duel_seat_new_hand_route_advances_the_game(duel_server):
    server, host, port = duel_server
    _play_until_hand_over(server.game)  # the route only opens a hand after the previous one
    status, state = _post(
        host, port, f"/seat/1/new-hand{_query(token=server.seat_tokens[1])}", {}
    )
    assert status == 200
    assert state["hero_seat"] == 1
    assert state["hand_number"] == 2
    events = server.game.journal["events"]
    assert events[0] == "new" and events[-1] == "new"
    assert events.count("new") == 2


def test_duel_seat_new_hand_route_refuses_mid_hand_and_the_game_stays_playable(duel_server):
    """THE test that was missing: the `/seat/<n>/new-hand` route called by a
    LEGITIMATE seat (its own token) mid-hand. Before the guard in
    `DuelGame.new_hand()`, it returned 200 and wrote a second `"new"` to the
    append-only journal — the game became unreplayable for good, and
    `GET /replay` refused with "inconsistent journal" to both players to the
    very end, with no possible repair.

    Three things locked down: the explicit 400, the journal INTACT, and the
    game carrying on (the action of the seat to act still goes through) —
    then, the hand really finished, the same route going through."""
    server, host, port = duel_server
    game = server.game
    tokens = server.seat_tokens
    to_act = game.current_state(0)["to_act"]
    assert to_act is not None, "the first hand must be in progress"
    before = game.journal

    status, data = _post(
        host, port, f"/seat/{to_act}/new-hand{_query(token=tokens[to_act])}", {}
    )
    assert status == 400
    assert "not over" in data["error"]
    assert game.journal == before, "a refusal must write NOTHING to the journal"

    # The game stays playable: the seat to act plays its move normally.
    legal = [a["token"] for a in game.current_state(to_act)["legal_actions"]]
    token = "c" if "c" in legal else "x"
    status, state = _post(
        host, port, f"/seat/{to_act}{_query(token=tokens[to_act])}", {"action": token}
    )
    assert status == 200, state
    assert game.journal["events"] == before["events"] + [token]

    # And once the hand is really finished, the same route goes through.
    _play_until_hand_over(game)
    status, state = _post(host, port, f"/seat/0/new-hand{_query(token=tokens[0])}", {})
    assert status == 200, state
    assert state["hand_number"] == 2


def test_duel_seat_new_hand_route_refuses_a_malformed_content_length(duel_server):
    """`Content-Length: abc` on a duel route: explicit 400, never a
    connection closed without a response (the bare `int()` went all the way
    up to `http.server`'s handler, which abandoned the request while
    spewing a traceback)."""
    server, host, port = duel_server
    status, data = _post_with_raw_content_length(
        host, port, f"/seat/0/new-hand{_query(token=server.seat_tokens[0])}", "abc"
    )
    assert status == 400
    assert "Content-Length" in data["error"]


def test_duel_seat_action_route_refuses_a_malformed_content_length(duel_server):
    server, host, port = duel_server
    status, data = _post_with_raw_content_length(
        host, port, f"/seat/0{_query(token=server.seat_tokens[0])}", "abc"
    )
    assert status == 400
    assert "Content-Length" in data["error"]


def test_legacy_action_route_refuses_a_malformed_content_length(running_server):
    """The same, pre-existing defect on the historical `POST /action` route:
    the fix is the same helper, so it holds for both."""
    host, port = running_server
    status, data = _post_with_raw_content_length(host, port, "/action", "abc")
    assert status == 400
    assert "Content-Length" in data["error"]


def test_duel_seat_new_hand_route_refuses_beyond_the_hand_limit():
    """The game's bound is returned to the client, not merely raised
    internally."""
    with _duel_server(duel_hands=1) as (server, host, port):
        status, data = _post(
            host, port, f"/seat/0/new-hand{_query(token=server.seat_tokens[0])}", {}
        )
        assert status == 400
        assert "game over" in data["error"]


# ── `GET /events?seat=<n>`: the filtered stream, and the refusal of the bare stream ─


def test_duel_seatless_sse_is_refused_explicitly(duel_server):
    """Non-negotiable: `GET /events` **without** `?seat=` is refused — an open
    stream that would never receive anything is a silent failure, not a
    behaviour."""
    server, host, port = duel_server
    status, data = _get_json(host, port, "/events")
    assert status == 400
    assert SEAT_PARAM in data["error"]
    # …and nothing was subscribed: the game keeps publishing only to the
    # declared seats.
    q0 = server.broker.subscribe(seat=0)
    to_act = server.game.current_state(0)["to_act"]
    server.game.apply_action("f", to_act)
    assert [e["event"] for e in _drain(q0)][0] == "table_state"


def test_duel_sse_with_seat_receives_only_that_seats_events(duel_server):
    server, host, port = duel_server
    tokens = server.seat_tokens
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.request("GET", f"/events{_query(seat=0, token=tokens[0])}")
        resp = conn.getresponse()
        assert resp.status == 200
        assert resp.getheader("Content-Type") == "text/event-stream"

        state1 = _seat_state(host, port, 1, tokens[1])
        to_act = state1["to_act"]
        legal = [a["token"] for a in _seat_state(host, port, to_act, tokens[to_act])["legal_actions"]]
        _post(
            host,
            port,
            f"/seat/{to_act}{_query(token=tokens[to_act])}",
            {"action": "c" if "c" in legal else "x"},
        )

        received = json.loads(_read_next_data_line(resp)[len(b"data: ") :])
        assert received["event"] == "table_state"
        assert received["hero_seat"] == 0, "seat 0's stream received another seat's view"
        for card in state1["hero_cards"]:
            assert card not in json.dumps(received)
    finally:
        conn.close()


def test_duel_sse_refuses_a_wrong_token(duel_server):
    _server, host, port = duel_server
    status, data = _get_json(host, port, f"/events{_query(seat=0, token='wrong')}")
    assert status == 403 and "token" in data["error"]


# ── `GET /`: a seat's page, and nothing for whoever has no token ────────────


def test_duel_index_without_token_leaks_no_card_of_either_seat(duel_server):
    """Non-negotiable: the FOUR cards of the hand in progress are searched
    for in the **entire** HTML — inlined bootstrap included, not only in the
    rendered body. That is the exact leak `_handle_index()` inlined before
    the per-seat routing."""
    server, host, port = duel_server
    cards = [
        *server.game.current_state(0)["hero_cards"],
        *server.game.current_state(1)["hero_cards"],
    ]
    assert len(set(cards)) == 4, "the hand in progress must indeed carry four distinct cards"

    status, body = _get_text(host, port, "/")
    assert status == 403
    assert "__BOOTSTRAP__" not in body
    assert "table_state" not in body
    for card in cards:
        assert card not in body, f"GET / without a token returned the card {card}"


def test_duel_index_with_a_token_serves_that_seats_page(duel_server):
    """Occurrences are counted against the STATIC shell of the page
    (`render_page` on an empty state), not searched for as bare substrings:
    the inlined CSS and `app.js` contain, by accident, runs identical to
    card codes (`Th` in "The", `Ac` in "Actions", `5d` in a colour, `3s` in
    a duration). A bare `card not in body` would then be red or green
    depending on which cards the seed dealt — see
    `tests/test_ui_duel.py::_page_shell`, which settled the same problem
    the same way. One occurrence more than the shell = one coming from the
    served state."""
    from pokerlm.ui.page import render_page

    shell = render_page(json.dumps({}))
    server, host, port = duel_server
    tokens = server.seat_tokens
    status, body = _get_text(host, port, f"/{_query(seat=0, token=tokens[0])}")
    assert status == 200
    assert "__BOOTSTRAP__" in body
    for card in server.game.current_state(0)["hero_cards"]:
        assert body.count(card) > shell.count(card), f"seat 0's page does not show its card {card}"
    for card in server.game.current_state(1)["hero_cards"]:
        assert body.count(card) <= shell.count(card), "seat 0's page carries a card of seat 1"


def test_duel_index_with_a_wrong_token_serves_nothing(duel_server):
    _server, host, port = duel_server
    status, data = _get_json(host, port, f"/{_query(seat=1, token='wrong')}")
    assert status == 403 and "token" in data["error"]


def test_duel_legacy_action_route_is_refused_not_crashed(duel_server):
    """The two inherited seatless routes (`POST /action`, `POST /new-hand`)
    return an explicit 400 in a duel — never a traceback that would close
    the connection without a response."""
    _server, host, port = duel_server
    for path in ("/action", "/new-hand"):
        status, data = _post(host, port, path, {"action": "f"})
        assert status == 400, path
        assert "seat" in data["error"]


# ── Outside duel mode: none of this has any purpose ─────────────────────────


def test_seat_routes_are_refused_outside_duel_mode(running_server):
    """Pattern of `_handle_spectator`: explicit 400, never an
    `AttributeError` surfacing as a 500."""
    host, port = running_server

    status, data = _get_json(host, port, "/seat/0?token=x")
    assert status == 400 and "duel" in data["error"]

    status, data = _post(host, port, "/seat/0?token=x", {"action": "f"})
    assert status == 400 and "duel" in data["error"]

    status, data = _post(host, port, "/seat/0/new-hand?token=x", {})
    assert status == 400 and "duel" in data["error"]

    status, data = _get_json(host, port, "/events?seat=0")
    assert status == 400 and "duel" in data["error"]

    status, data = _get_json(host, port, "/?seat=0")
    assert status == 400 and "duel" in data["error"]


def test_existing_routes_are_untouched_outside_duel_mode(running_server):
    """Outside a duel, `GET /` and `GET /events` keep EXACTLY their
    behaviour — the rest of suite (a)-(c) already checks that in detail;
    this test merely locks down that no token is required."""
    host, port = running_server
    status, body = _get_text(host, port, "/")
    assert status == 200 and "__BOOTSTRAP__" in body

    conn, resp = _open_sse(host, port)
    try:
        assert resp.status == 200
    finally:
        conn.close()


def test_seat_tokens_are_empty_outside_duel_mode():
    server = UIServer(("127.0.0.1", 0))
    try:
        assert server.seat_tokens == {}
    finally:
        server.server_close()


def test_repeated_seat_parameter_is_refused(duel_server):
    """No implicit "last one wins" rule: two clients that did not share the
    same one would not be talking about the same seat."""
    server, host, port = duel_server
    token = server.seat_tokens[0]
    status, data = _get_json(host, port, f"/events?seat=0&seat=1&token={token}")
    assert status == 400 and "repeated" in data["error"]


def test_seat_url_carries_the_seat_and_its_token():
    url = seat_url("127.0.0.1", 8765, 1, "token-abc")
    assert url == "http://127.0.0.1:8765/?seat=1&token=token-abc"


# ── The CLI: `--duel` ───────────────────────────────────────────────────────


def test_duel_hands_default_matches_the_shared_hands_flag():
    """`--hands` serves BOTH bounded modes (`--self-check`, `--duel`): its
    default must not mean two different numbers depending on the mode."""
    assert DEFAULT_DUEL_HANDS == DEFAULT_SELF_CHECK_HANDS


def test_run_ui_refuses_duel_with_spectator(capsys):
    code = run_ui(
        argparse_namespace(
            host="127.0.0.1",
            port=0,
            self_check=False,
            duel=True,
            spectator=True,
        )
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "--duel" in err and "--spectator" in err


def test_run_ui_refuses_duel_with_zero_hands(capsys):
    code = run_ui(
        argparse_namespace(
            host="127.0.0.1",
            port=0,
            self_check=False,
            duel=True,
            spectator=False,
            hands=0,
        )
    )
    assert code == 2
    assert "--hands" in capsys.readouterr().err


def test_run_ui_duel_starts_without_any_checkpoint_and_prints_both_urls():
    """The `--duel` mode criterion, proven in a fresh subprocess:
    `--duel` starts with a `--checkpoint` that does not exist, imports
    neither `torch` nor `pokerlm.sample` (so never goes through
    `resolve_model()` nor its "RANDOM weights" safeguard), and prints BOTH
    URLs, each carrying its own token.

    `serve_forever` is replaced by a `KeyboardInterrupt`: `run_ui()` already
    treats it as a Ctrl-C and closes cleanly — that is what makes it possible
    to observe the start-up output without leaving a server running."""
    code = (
        "import argparse, sys\n"
        "import pokerlm.ui.server as srv\n"
        "def _boom(self, *a, **k):\n"
        "    raise KeyboardInterrupt\n"
        "srv.UIServer.serve_forever = _boom\n"
        "from pokerlm.ui.cli import run_ui\n"
        "args = argparse.Namespace(port=0, host='127.0.0.1', seed=5, model_seed=None,\n"
        "    temperature=0.8, checkpoint='/nonexistent/never/best.pt', device='auto',\n"
        "    hero_seat=1, allow_untrained=False, no_open=True, spectator=False,\n"
        "    self_check=False, duel=True, hands=3)\n"
        "rc = run_ui(args)\n"
        "assert rc == 0, rc\n"
        "assert 'torch' not in sys.modules, 'torch was loaded in duel mode'\n"
        "assert 'pokerlm.sample' not in sys.modules, 'resolve_model was called in a duel'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert DUEL_CHECKPOINT_LABEL in out
    assert "3 hands" in out
    urls = re.findall(r"http://127\.0\.0\.1:\d+/\?seat=(\d)&token=(\S+)", out)
    assert len(urls) == 2, out
    (seat_a, token_a), (seat_b, token_b) = urls
    assert seat_a == "1", "the first URL printed is that of --hero-seat"
    assert seat_b == "0"
    assert token_a != token_b, "the two seats must have DISTINCT tokens"
    assert "Honour protocol" in out


# ══════════════════════════════════════════════════════════════════════════
# (h) The end-of-game replay — the seal → reveal loop
# ══════════════════════════════════════════════════════════════════════════
#
# Sealing a showdown only makes sense if the game ends up revealing
# everything: `GET /replay` closes that loop. What is locked down here: the
# explicit refusal (carrying no card) before the end, the revelation of BOTH
# views of EACH hand after the last one, the strict equality between the
# replay from the seed and the live state, and the seat/token wiring of the
# page served by `GET /?seat=<n>&token=…`.


def _fold_to_end_hand(game) -> None:
    """Ends the hand in progress with an immediate fold by the seat to act —
    the other outcome than `_play_until_hand_over` (showdown), to cover both
    forms of `went_to_showdown` in the replay."""
    to_act = game.current_state(0)["to_act"]
    assert to_act is not None, "no hand in progress"
    game.apply_action("f", to_act)


def test_duel_replay_before_the_end_is_refused_explicitly_and_carries_no_card(duel_server):
    """Non-negotiable: the refusal carries NO card, neither seat 0's nor
    seat 1's — sealing the showdowns would be worth nothing if the refusal
    itself leaked one."""
    server, host, port = duel_server
    tokens = server.seat_tokens
    hero0 = server.game.current_state(0)["hero_cards"]
    hero1 = server.game.current_state(1)["hero_cards"]

    status, data = _get_json(host, port, f"/replay{_query(seat=0, token=tokens[0])}")
    assert status == 400
    assert "replay refused" in data["error"]
    assert f"0/{DEFAULT_DUEL_HANDS}" in data["error"]

    body_text = json.dumps(data)
    for card in hero0 + hero1:
        assert card not in body_text, f"the replay refusal carries the card {card}"


def test_duel_replay_route_requires_a_seat_and_its_own_token(duel_server):
    """Same authentication pattern as `/seat/<n>`: missing, wrong, or the
    OTHER seat's token — all refused."""
    server, host, port = duel_server
    tokens = server.seat_tokens

    status, data = _get_json(host, port, "/replay")
    assert status == 400
    assert SEAT_PARAM in data["error"]

    status, data = _get_json(host, port, f"/replay{_query(seat=0, token='wrong')}")
    assert status == 403 and "token" in data["error"]

    status, data = _get_json(host, port, f"/replay{_query(seat=0, token=tokens[1])}")
    assert status == 403 and "token" in data["error"]


def test_duel_replay_route_refuses_outside_duel_mode(running_server):
    host, port = running_server
    status, data = _get_json(host, port, "/replay?token=x")
    assert status == 400 and "duel" in data["error"]


def test_duel_new_hand_beyond_the_limit_is_refused_then_replay_succeeds_identically():
    """The game's bound (already tested on the `/seat/<n>/new-hand` side)
    closes the loop with the replay: once the (N+1)th hand is refused, the
    replay is served — and RIGOROUSLY identical whichever seat asks for it
    (it has a single point of view, everyone's)."""
    with _duel_server(duel_hands=1) as (server, host, port):
        tokens = server.seat_tokens
        _play_until_hand_over(server.game)

        status, data = _post(host, port, f"/seat/0/new-hand{_query(token=tokens[0])}", {})
        assert status == 400 and "game over" in data["error"]

        status0, replay0 = _get_json(host, port, f"/replay{_query(seat=0, token=tokens[0])}")
        status1, replay1 = _get_json(host, port, f"/replay{_query(seat=1, token=tokens[1])}")
        assert status0 == 200 and status1 == 200
        assert replay0 == replay1, "the replay must be identical for both seats"
        assert len(replay0["hands"]) == 1


def test_duel_replay_matches_the_live_state_when_the_game_ends():
    """THE proof of the replay, from the outside and through the public API
    alone: the replay from the seed (the replay) reproduces EXACTLY what the
    live engine produced — same CPN views, same nets, same score.
    `DuelGame.replay()` already checks that equality itself (a divergence
    there would raise an `AssertionError` before even answering); this test
    re-proves it without knowing anything of the internal implementation."""
    with _duel_server(duel_hands=1) as (server, host, port):
        game = server.game
        tokens = server.seat_tokens
        _play_until_hand_over(game)  # single hand -> showdown -> game over

        live0 = game.current_state(0)
        live1 = game.current_state(1)

        status, replay = _get_json(host, port, f"/replay{_query(seat=0, token=tokens[0])}")
        assert status == 200
        assert len(replay["hands"]) == 1
        last = replay["hands"][0]

        assert last["board"] == live0["board"] == live1["board"]
        assert last["cpn_lines"][0] == " ".join(live0["cpn_view"])
        assert last["cpn_lines"][1] == " ".join(live1["cpn_view"])
        assert last["session_score_bb"] == [
            live0["session_score_bb"],
            live1["session_score_bb"],
        ]
        assert replay["final_score_bb"] == last["session_score_bb"]


def test_duel_replay_after_the_last_hand_reveals_both_views_of_every_hand():
    """After the last hand: the two CPN views of EACH hand, including those
    sealed during the game — the line of a showdown hand AND that of an
    abandoned hand, to cover both outcomes."""
    with _duel_server(duel_hands=2) as (server, host, port):
        game = server.game
        tokens = server.seat_tokens

        _play_until_hand_over(game)  # hand 1: passive line -> showdown
        hero0_hand1 = game.current_state(0)["hero_cards"]
        hero1_hand1 = game.current_state(1)["hero_cards"]

        game.new_hand(0)
        _fold_to_end_hand(game)  # hand 2: immediate fold, no showdown

        status, replay = _get_json(host, port, f"/replay{_query(seat=0, token=tokens[0])}")
        assert status == 200
        assert len(replay["hands"]) == 2

        hand1, hand2 = replay["hands"]
        assert hand1["went_to_showdown"] is True
        assert hand2["went_to_showdown"] is False
        assert len(hand1["cpn_lines"]) == 2 and len(hand2["cpn_lines"]) == 2

        # The cards of BOTH seats in hand 1, never visible before the
        # replay (sealed at the end of the hand, cf. tests (f) above),
        # now appear in their owner's CPN line.
        for card in hero0_hand1:
            assert card in hand1["cpn_lines"][0]
        for card in hero1_hand1:
            assert card in hand1["cpn_lines"][1]

        # Identical for both seats.
        status1, replay1 = _get_json(host, port, f"/replay{_query(seat=1, token=tokens[1])}")
        assert status1 == 200
        assert replay1 == replay


# ── The hero's page is playable: the seat/token wiring ──────────────────────


def test_duel_index_page_ships_seat_and_token_wiring_for_actions_and_replay(duel_server):
    """The page's seat/token wiring: the page served by
    `GET /?seat=<n>&token=…` must now build its `/action`,
    `/new-hand`, `/events` and `/replay` calls with THAT seat and THAT
    token — never typed in, re-read from the page's own URL. Verified on
    the served HTML/JS (no browser): the actual POST of the seat routes is
    already covered by family (g) above."""
    server, host, port = duel_server
    tokens = server.seat_tokens
    status, body = _get_text(host, port, f"/{_query(seat=1, token=tokens[1])}")
    assert status == 200

    # The precise point: without the additive `duel`/`duel_finished` key set
    # by `DuelGame`, this page rendered a correct `TableState` but did not
    # know it was in a duel (wrong seat label, brain panel shown for
    # nothing — no model plays here).
    assert "Duel mode" in body
    assert "Remote driver" in body
    assert "Brain — the next token" not in body

    # The wiring mechanism itself, as inlined by `app.js`.
    assert 'return "/seat/" + DUEL_SEAT + seatQuery();' in body
    assert 'return "/seat/" + DUEL_SEAT + "/new-hand" + seatQuery();' in body
    assert 'new EventSource("/events" + seatQuery());' in body
    assert 'fetch("/replay" + seatQuery())' in body

    # Game not finished: the replay button exists but stays hidden.
    assert 'id="replay-button" class="replay-button" hidden>' in body


def test_duel_index_page_shows_the_replay_button_once_the_game_is_finished():
    with _duel_server(duel_hands=1) as (server, host, port):
        _play_until_hand_over(server.game)
        tokens = server.seat_tokens
        status, body = _get_text(host, port, f"/{_query(seat=0, token=tokens[0])}")
        assert status == 200
        assert 'id="replay-button" class="replay-button">' in body
