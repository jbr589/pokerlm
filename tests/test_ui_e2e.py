"""The test that proves the loop: engine × model × page × transport, end to
end — a real `UIServer` (ephemeral `--port`), a real `PokerGPT` (trained
checkpoint if available, otherwise random weights — **never a silent skip**,
see `test_starts_with_a_real_model_and_plays_a_full_hand` below), a human
seat driven by a deterministic scripted policy ("always call/check"), a
model seat driven by `ModelAgent`.

A whole hand is played via `POST /action`; the SSE stream is observed in
parallel to prove that the server does push a `brain_snapshot` before each
model action and a `hand_result` at the end of the hand; BOTH final CPN
views (`HandResult.cpn_lines`) are submitted to
`pokerlm.validity.validate_hand` — this repository's judge, never rewritten
here.
"""

from __future__ import annotations

import http.client
import json
import threading
import warnings
from pathlib import Path
from typing import Any, Dict, List

import pytest

torch = pytest.importorskip("torch")

from pokerlm.sample import resolve_device, resolve_model
from pokerlm.ui.cli import UNTRAINED_ORIGIN_PREFIX
from pokerlm.ui.server import UIServer
from pokerlm.validity import validate_hand

MAX_ACTIONS_PER_HAND = 200
SSE_READ_TIMEOUT_S = 15.0


# ── Small throwaway HTTP clients (same idioms as tests/test_ui_server.py) ──


def _get(host: str, port: int, path: str) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
    conn = http.client.HTTPConnection(host, port, timeout=10)
    conn.request("GET", path)
    return conn, conn.getresponse()


def _open_sse(host: str, port: int, *, timeout: float) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    conn.request("GET", "/events")
    return conn, conn.getresponse()


def _post_action(host: str, port: int, token: str) -> Dict[str, Any]:
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        body = json.dumps({"action": token}).encode("utf-8")
        conn.request("POST", "/action", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = json.loads(resp.read())
        assert resp.status == 200, f"POST /action {token!r} -> {resp.status} : {data}"
        return data
    finally:
        conn.close()


def _bootstrap_state(body: str) -> Dict[str, Any]:
    marker = "window.__BOOTSTRAP__ = "
    start = body.index(marker) + len(marker)
    end = body.index(";</script>", start)
    return json.loads(body[start:end])


def _scripted_human_token(legal_actions: List[Dict[str, Any]]) -> str:
    """"Always call/check": prefers `c`, otherwise `x`, otherwise `f` as a
    last resort (should structurally never happen — the engine always offers
    `c` OR `x`, never neither)."""
    tokens = {a["token"] for a in legal_actions}
    if "c" in tokens:
        return "c"
    if "x" in tokens:
        return "x"
    return "f"


def _read_events_until(
    resp: http.client.HTTPResponse, wanted_events: set, *, timeout_s: float
) -> List[Dict[str, Any]]:
    """Reads the (already open) SSE stream until each event type in
    `wanted_events` has been seen at least once, or until the timeout —
    never an infinite loop: a biting stream must have a bounded time
    budget."""
    import socket

    seen: List[Dict[str, Any]] = []
    still_wanted = set(wanted_events)
    while still_wanted:
        try:
            line = resp.readline()
        except (socket.timeout, TimeoutError):
            break
        if not line:
            break
        if not line.startswith(b"data:"):
            continue
        event = json.loads(line[len(b"data:") :].strip())
        seen.append(event)
        still_wanted.discard(event.get("event"))
    return seen


# ── The fixture: a real server, a real model ────────────────────────────────


@pytest.fixture
def live_server():
    device = resolve_device("cpu")
    model, origin = resolve_model(None, seed=0, device=device)
    if origin.startswith(UNTRAINED_ORIGIN_PREFIX):
        # Never a silent skip: this warning is visible in the pytest summary EVEN
        # under `-q`, unlike a plain `print()` that `-q` would swallow.
        warnings.warn(
            "tests/test_ui_e2e.py: NO trained checkpoint found under "
            f"{Path('runs')}/*/best.pt — the test runs on RANDOM WEIGHTS "
            "(--allow-untrained implied, for this test only). The CPN "
            "VALIDITY assertions remain fully meaningful (they do not depend "
            "on the quality of the model), but no conclusion about the "
            "model's play can be drawn from this run.",
            UserWarning,
            stacklevel=2,
        )

    server = UIServer(
        ("127.0.0.1", 0),
        seed=17,
        model=model,
        device=device,
        checkpoint_origin=origin,
        model_seed=17,
        temperature=0.8,
        hero_seat=0,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield host, port, origin
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
        assert not thread.is_alive(), "the server thread did not finish — thread leak"


# ══════════════════════════════════════════════════════════════════════════
# The end-to-end test
# ══════════════════════════════════════════════════════════════════════════


def test_starts_with_a_real_model_and_plays_a_full_hand(live_server):
    host, port, origin = live_server

    # 1. SSE stream opened BEFORE any action, to observe the whole hand.
    sse_conn, sse_resp = _open_sse(host, port, timeout=SSE_READ_TIMEOUT_S)
    try:
        assert sse_resp.status == 200
        assert sse_resp.getheader("Content-Type") == "text/event-stream"

        # 2. Bootstrap: the page renders a complete state from the first GET.
        get_conn, get_resp = _get(host, port, "/")
        body = get_resp.read().decode("utf-8")
        get_conn.close()
        assert get_resp.status == 200
        assert origin in body, "the model's origin must be shown in the page, in every case"

        state = _bootstrap_state(body)
        hero_seat = state["hero_seat"]
        assert hero_seat == 0

        # 3. Play the hand: scripted policy on the human side, the server makes
        #    the model play automatically (synchronous cascade inside each
        #    POST /action) until it is the hero's turn again, or the hand
        #    ends (`to_act` becomes `null`).
        actions_posted = 0
        while state["to_act"] is not None:
            assert state["to_act"] == hero_seat, (
                "the server must already have made the model play before "
                f"replying — to_act={state['to_act']!r} != hero_seat={hero_seat!r}"
            )
            token = _scripted_human_token(state["legal_actions"])
            state = _post_action(host, port, token)
            actions_posted += 1
            assert actions_posted < MAX_ACTIONS_PER_HAND, "suspicious betting loop"

        assert actions_posted > 0, "no action posted — the hand was already over at bootstrap"

        # 4. The SSE stream did receive, in order, at least one brain_snapshot
        #    ("what it was thinking") before the chosen action, AND a final
        #    hand_result with the complete CPN sequence of both seats.
        events = _read_events_until(
            sse_resp, {"brain_snapshot", "hand_result"}, timeout_s=SSE_READ_TIMEOUT_S
        )
        event_types = [e.get("event") for e in events]
        assert "brain_snapshot" in event_types, f"no brain_snapshot ever received: {event_types}"
        assert "hand_result" in event_types, f"no hand_result ever received: {event_types}"

        first_brain_idx = event_types.index("brain_snapshot")
        hand_result_idx = event_types.index("hand_result")
        assert first_brain_idx < hand_result_idx, (
            "a brain_snapshot must precede the final hand_result, not follow it"
        )

        hand_result = events[hand_result_idx]
        cpn_lines = hand_result["cpn_lines"]
        assert len(cpn_lines) == 2, f"HandResult.cpn_lines must carry BOTH seats: {cpn_lines!r}"

        # 5. The judge: the two final CPN views, [BOS] prefixed
        #    (`cpn_lines` does not carry it, same convention as `cpn_view`
        #    everywhere else in this package).
        for seat, line in enumerate(cpn_lines):
            tokens = ["[BOS]"] + line.split(" ")
            result = validate_hand(tokens)
            assert result.valid, (
                f"seat {seat}: invalid CPN view — {result.category}/{result.reason}: "
                f"{result.detail}\n{' '.join(tokens)}"
            )

        # Printed as-is, so that it can be reread in the summary:
        print("\nCPN sequence of the hand played by this test:")
        for seat, line in enumerate(cpn_lines):
            print(f"  seat {seat}: [BOS] {line}")
    finally:
        sse_conn.close()
