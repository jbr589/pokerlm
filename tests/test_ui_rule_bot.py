"""Playing against a rule-based opponent from `python -m pokerlm ui --opponent <profile>`.

Judges of the contract of that mode, written against the observable behaviour
(HTTP, SSE, command line), never against the internals of the game class:

- a whole game is played through `POST /action` against each of the three
  profiles, on both seats, with the SSE stream captured: no `brain_snapshot`
  ever (a rule bot has no distribution to show), a `hand_result` per hand, and
  both final CPN views accepted by `pokerlm.validity.validate_hand`;
- the table state says whom the human is facing (`checkpoint`) and carries no
  `brain`;
- the bot is reseeded **at every hand** from `--model-seed` x 1 000 003 + the
  hand number: a session replays exactly from its seeds;
- the mode loads no model and never imports `torch`;
- the options that mean "a model is involved" (or no bot at all) are refused
  with exit 2, the default opponent is still the model;
- the page: the "brain" panel is not rendered when the opponent has no brain,
  and is still rendered for the model.
"""

from __future__ import annotations

import argparse
import http.client
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

from pokerlm.league.rulebots import PROFILES, RuleBotAgent
from pokerlm.table.engine import Engine
from pokerlm.ui.cli import add_ui_arguments, run_ui
from pokerlm.ui.page import render_page
from pokerlm.ui.server import UIServer
from pokerlm.validity import validate_hand

REPO_ROOT = Path(__file__).resolve().parent.parent

HANDS = 4
MAX_ACTIONS_PER_HAND = 200
SEED = 11
MODEL_SEED = 5


# ── Throwaway HTTP clients ──────────────────────────────────────────────────


def _request(host: str, port: int, method: str, path: str, payload: Any = None) -> tuple[int, str]:
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        conn.request(method, path, body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8")
    finally:
        conn.close()


def _bootstrap_state(body: str) -> Dict[str, Any]:
    marker = "window.__BOOTSTRAP__ = "
    start = body.index(marker) + len(marker)
    end = body.index(";</script>", start)
    return json.loads(body[start:end])


def _passive_token(legal_actions: List[Dict[str, Any]]) -> str:
    tokens = {a["token"] for a in legal_actions}
    return "c" if "c" in tokens else ("x" if "x" in tokens else "f")


class _SseTap:
    """Collects every `data:` event of `/events` on a thread until closed."""

    def __init__(self, host: str, port: int) -> None:
        self.events: List[Dict[str, Any]] = []
        self._conn = http.client.HTTPConnection(host, port, timeout=30)
        self._conn.request("GET", "/events")
        self._resp = self._conn.getresponse()
        assert self._resp.status == 200
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        try:
            while True:
                line = self._resp.readline()
                if not line:
                    return
                if line.startswith(b"data:"):
                    self.events.append(json.loads(line[len(b"data:") :].strip()))
        except (OSError, ValueError):
            return

    def wait_for(self, event: str, count: int, timeout_s: float = 10.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if sum(1 for e in self.events if e.get("event") == event) >= count:
                return
            time.sleep(0.02)

    def close(self) -> None:
        # The reader thread is a daemon blocked on `readline`: it ends with the
        # server's socket (`server_close`) — joining it here would only wait.
        self._conn.close()


def _start_server(profile: str, *, hero_seat: int, seed: int = SEED, model_seed: int | None = MODEL_SEED):
    server = UIServer(
        ("127.0.0.1", 0),
        seed=seed,
        rule_bot=profile,
        model_seed=model_seed,
        hero_seat=hero_seat,
        checkpoint_origin=f"rule bot: {profile}",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _stop_server(server: UIServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=10)


def _play_session(host: str, port: int, *, hands: int) -> tuple[List[Dict[str, Any]], int]:
    """Plays `hands` hands, always call / check; returns the final state of each
    and the number of `hand_result` events a listener opened beforehand must
    see. When the bot speaks first and ends the very first hand by itself, that
    hand is over at bootstrap, before anybody listens: it has no event."""
    status, body = _request(host, port, "GET", "/")
    assert status == 200
    state = _bootstrap_state(body)
    expected_results = hands - (1 if state["to_act"] is None else 0)
    finals: List[Dict[str, Any]] = []
    for hand in range(hands):
        if hand > 0:
            status, raw = _request(host, port, "POST", "/new-hand", {})
            assert status == 200, raw
            state = json.loads(raw)
        actions = 0
        while state["to_act"] is not None:
            assert state["to_act"] == state["hero_seat"]
            status, raw = _request(
                host, port, "POST", "/action", {"action": _passive_token(state["legal_actions"])}
            )
            assert status == 200, raw
            state = json.loads(raw)
            actions += 1
            assert actions < MAX_ACTIONS_PER_HAND, "suspicious betting loop"
        finals.append(state)
    return finals, expected_results


# ── A whole game, against each profile, on both seats ───────────────────────


@pytest.mark.parametrize("hero_seat", [0, 1])
@pytest.mark.parametrize("profile", PROFILES)
def test_full_game_against_a_rule_bot_has_no_brain_and_valid_views(profile, hero_seat):
    server, thread = _start_server(profile, hero_seat=hero_seat)
    host, port = server.server_address[:2]
    tap = _SseTap(host, port)
    try:
        finals, expected_results = _play_session(host, port, hands=HANDS)
        tap.wait_for("hand_result", expected_results)
    finally:
        tap.close()
        _stop_server(server, thread)

    kinds = [e.get("event") for e in tap.events]
    assert "brain_snapshot" not in kinds, f"a rule bot published a brain: {kinds}"
    results = [e for e in tap.events if e.get("event") == "hand_result"]
    assert len(results) == expected_results, f"expected one hand_result per hand, got {kinds}"

    for state in finals:
        assert state["brain"] is None
        assert state["checkpoint"] == f"rule bot: {profile}"
        assert state["hero_seat"] == hero_seat
    for result in results:
        assert len(result["cpn_lines"]) == 2
        for seat, line in enumerate(result["cpn_lines"]):
            verdict = validate_hand(["[BOS]"] + line.split(" "))
            assert verdict.valid, f"seat {seat}: {verdict.category}/{verdict.reason}: {verdict.detail}"
    for event in tap.events:
        if event.get("event") == "table_state":
            assert event["brain"] is None


# ── Replay from the seeds, one reseed per hand ──────────────────────────────


def _reference_views(
    profile: str, *, hero_seat: int, hands: int, deal_seed: int = MODEL_SEED
) -> List[List[str]]:
    """The same session replayed without any server: engine seeded like the
    server's, bot reseeded each hand with `model_seed * 1_000_003 + hand_number`."""
    engine = Engine(seed=SEED)
    bot = RuleBotAgent(profile)
    views: List[List[str]] = []
    for _ in range(hands):
        engine.start_new_hand()
        bot.reset_for_deal(deal_seed * 1_000_003 + engine.hand_number)
        while engine.to_act is not None:
            seat = engine.to_act
            if seat == hero_seat:
                legal = engine.legal_actions(seat)
                engine.apply_action("c" if "c" in legal else ("x" if "x" in legal else "f"))
            else:
                bot.decide(engine, seat)
        views.append([" ".join(engine.cpn_view(seat)) for seat in (0, 1)])
    return views


@pytest.mark.parametrize("profile", PROFILES)
def test_session_replays_from_the_seeds_with_one_reseed_per_hand(profile):
    server, thread = _start_server(profile, hero_seat=0)
    host, port = server.server_address[:2]
    tap = _SseTap(host, port)
    try:
        _, expected_results = _play_session(host, port, hands=HANDS)
        tap.wait_for("hand_result", expected_results)
    finally:
        tap.close()
        _stop_server(server, thread)
    played = [e["cpn_lines"] for e in tap.events if e.get("event") == "hand_result"]
    reference = _reference_views(profile, hero_seat=0, hands=HANDS)
    assert played == reference[HANDS - len(played) :]


def test_model_seed_defaults_to_the_engine_seed():
    server, thread = _start_server("maniac", hero_seat=0, seed=SEED, model_seed=None)
    host, port = server.server_address[:2]
    tap = _SseTap(host, port)
    try:
        _, expected_results = _play_session(host, port, hands=2)
        tap.wait_for("hand_result", expected_results)
    finally:
        tap.close()
        _stop_server(server, thread)
    played = [e["cpn_lines"] for e in tap.events if e.get("event") == "hand_result"]
    reference = _reference_views("maniac", hero_seat=0, hands=2, deal_seed=SEED)
    assert played == reference[2 - len(played) :]


# ── No model, no torch ──────────────────────────────────────────────────────


def test_rule_bot_mode_never_imports_torch_through_the_command_line_path():
    """`run_ui` with `--opponent maniac` resolves no model: in a fresh process,
    `torch` stays out of `sys.modules` from parsing to the server's loop (made
    to return at once here)."""
    code = (
        "import argparse, sys\n"
        "from pokerlm.ui.cli import add_ui_arguments, run_ui\n"
        "from pokerlm.ui.server import UIServer\n"
        "UIServer.serve_forever = lambda self, *a, **k: (_ for _ in ()).throw(KeyboardInterrupt())\n"
        "parser = argparse.ArgumentParser()\n"
        "add_ui_arguments(parser)\n"
        "args = parser.parse_args(['--opponent', 'maniac', '--port', '0', '--no-open'])\n"
        "code = run_ui(args)\n"
        "assert 'torch' not in sys.modules, 'torch was loaded for a rule bot'\n"
        "print('without torch', code)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert "without torch 0" in result.stdout
    assert "rule bot: maniac" in result.stdout


# ── The command line ────────────────────────────────────────────────────────


def _parse(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="pokerlm ui")
    add_ui_arguments(parser)
    return parser.parse_args(argv)


def test_opponent_defaults_to_the_model_and_the_help_says_how_it_differs_from_the_league():
    assert _parse([]).opponent == "pokerlm"
    help_text = argparse.ArgumentParser()
    add_ui_arguments(help_text)
    text = " ".join(help_text.format_help().split())
    assert "--opponent" in text
    for profile in PROFILES:
        assert profile in text
    assert "league" in text


def test_opponent_outside_the_closed_vocabulary_is_refused_by_the_parser(capsys):
    with pytest.raises(SystemExit) as exc:
        _parse(["--opponent", "shark"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "invalid choice" in err and "shark" in err


@pytest.mark.parametrize(
    "extra, flag",
    [
        (["--duel"], "--duel"),
        (["--spectator"], "--spectator"),
        (["--self-check"], "--self-check"),
        (["--checkpoint", "somewhere/best.pt"], "--checkpoint"),
        (["--allow-untrained"], "--allow-untrained"),
    ],
)
def test_rule_bot_with_an_incompatible_option_exits_2_and_names_it(extra, flag, capsys):
    args = _parse(["--opponent", "tight-aggressive", "--port", "0", "--no-open", *extra])
    assert run_ui(args) == 2
    err = capsys.readouterr().err
    assert "--opponent" in err and flag in err


def test_duplicated_vocabularies_stay_in_sync():
    from pokerlm.ui import cli, page, server

    assert cli.RULE_BOT_OPPONENTS == PROFILES
    assert page.RULE_BOT_CHECKPOINT_PREFIX == server.RULE_BOT_CHECKPOINT_PREFIX


def test_unknown_profile_is_refused_before_a_socket_is_opened():
    with pytest.raises(ValueError, match="unknown rule bot profile"):
        UIServer(("127.0.0.1", 0), seed=1, rule_bot="shark")


# ── The page ────────────────────────────────────────────────────────────────


def _bootstrap_of(profile: str | None) -> Dict[str, Any]:
    if profile is None:
        from pokerlm.ui.server import StubGame

        return StubGame(seed=0).current_state()
    server, thread = _start_server(profile, hero_seat=0)
    host, port = server.server_address[:2]
    try:
        status, body = _request(host, port, "GET", "/")
        assert status == 200
        return _bootstrap_state(body)
    finally:
        _stop_server(server, thread)


def test_page_hides_the_brain_panel_when_the_opponent_has_no_brain():
    state = _bootstrap_of("maniac")
    assert state["brain"] is None
    page = render_page(json.dumps(state))
    assert '<div class="brain-panel">' not in page
    assert 'id="brain-entries"' not in page
    assert "Brain — the next token" not in page


def test_page_names_the_rule_bot_instead_of_the_model():
    page = render_page(json.dumps(_bootstrap_of("tight-passive")))
    assert "Rule bot — tight-passive" in page
    assert "rule bot: tight-passive" in page


def test_page_still_renders_the_brain_panel_for_the_model():
    state = _bootstrap_of(None)
    assert not str(state["checkpoint"]).startswith("rule bot:")
    page = render_page(json.dumps(state))
    assert '<div class="brain-panel">' in page
    assert 'id="brain-entries"' in page
    assert "Brain — the next token" in page


def _footer_of(page: str) -> str:
    start = page.index('<footer class="footbar">')
    return page[start : page.index("</footer>", start)]


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_footer_labels_a_rule_bot_as_the_opponent_not_as_a_model(profile):
    footer = _footer_of(render_page(json.dumps(_bootstrap_of(profile))))
    assert "Model" not in footer
    assert "Opponent" in footer
    assert f"rule bot: {profile}" in footer


def test_footer_still_labels_the_checkpoint_as_the_model():
    footer = _footer_of(render_page(json.dumps(_bootstrap_of(None))))
    assert ">Model <" in footer or ">Model<" in footer or "Model " in footer
    assert "Opponent" not in footer


@pytest.mark.parametrize("columns", ["60", "80", "100"])
def test_help_never_breaks_an_option_name_across_lines(columns):
    """argparse wraps help text with `textwrap`, which breaks on hyphens by
    default: `--self-check` came out as `--self-` / `check`."""
    import os
    import re

    result = subprocess.run(
        [sys.executable, "-m", "pokerlm", "ui", "--help"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "COLUMNS": columns},
    )
    assert result.returncode == 0
    assert not re.search(r"--[a-z]+(?:-[a-z]+)*-\n", result.stdout), result.stdout
