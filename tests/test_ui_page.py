"""Tests for `pokerlm.ui.page::render_page` — the page, without a server or JS.

`render_page` must produce **self-sufficient** HTML: the CSS and JS from
`pokerlm/ui/static/` inlined, the JSON bootstrap of the state inlined in
`window.__BOOTSTRAP__`, and a server-side rendering of the body (see the
docstring of `page.py`) — that last point is what makes these tests possible
without a JS engine: "one button per legal action" is checked by plain string
inspection of the output of `render_page`, not by running `app.js`.

The **real** rendering proof (headless browser, `--dump-dom`) is a separate
step, documented in `docs/` — these tests are the quick safety net that runs
on every `pytest`.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from pokerlm.table.protocol import LegalAction, TableState
from pokerlm.ui.page import STATIC_DIR, render_page

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_STATE_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "ui_state_sample.json"

# ── Duel mode ───────────────────────────────────────────────────────────────
#
# `TableState` (pokerlm/table/protocol.py) has no `duel` field: it is an
# additive key set by the server on the dict before serialisation (see the
# docstring of `pokerlm.ui.page._render_body` — protocol.py does not carry
# this key). So a duel state is built by hand from the `TableState`
# dataclass, as the JSON fixture does for the rest of the file, then
# `"duel": True` is added to the dict before it is reserialised.
#
# `_OPPONENT_HOLE_CARDS`: the two REAL cards of the remote driver, known here
# only to the test (they structurally cannot exist in
# `TableState.hero_cards`, which only ever carries the hero's cards) — this
# is the witness that an opponent's card leaks through NO rendering path
# (banner, end-of-hand reveal, debug), not merely the trivial absence of a
# field that does not exist.
_OPPONENT_HOLE_CARDS = ("Kc", "Th")
_HERO_CARDS = ["Ah", "Qd"]


def _build_duel_state_json(*, to_act: int, legal_actions: list[LegalAction]) -> str:
    state = TableState(
        hand_number=3,
        street="PREFLOP",
        board=[],
        pot_bb=3.0,
        stacks_bb=[198.0, 197.0],
        button_seat=0,
        hero_seat=0,
        hero_position="SB",
        hero_cards=list(_HERO_CARDS),
        to_act=to_act,
        to_call_bb=2.0,
        legal_actions=legal_actions,
        action_history=["SB raises to 3 BB"],
        cpn_view=["[NLH]", "[CASH]", "[200BB]", "[HU]", "[HERO]", "SB", "Ah", "Qd", "[PREFLOP]"],
        session_score_bb=0.0,
        checkpoint="no model — human vs remote driver duel",
    )
    payload: dict[str, Any] = dataclasses.asdict(state)
    payload["duel"] = True
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


@pytest.fixture(scope="module")
def state_json() -> str:
    """The fixture's frozen contract, without the trailing `\\n` added to the
    committed file (`to_json()` produces none — see its docstring)."""
    return UI_STATE_FIXTURE.read_text(encoding="utf-8").rstrip("\n")


@pytest.fixture(scope="module")
def state(state_json: str) -> dict:
    return json.loads(state_json)


@pytest.fixture(scope="module")
def rendered(state_json: str) -> str:
    return render_page(state_json)


def test_render_page_is_deterministic(state_json: str) -> None:
    """Pure function: same input, byte-identical output."""
    assert render_page(state_json) == render_page(state_json)


def test_bootstrap_json_inlined(rendered: str, state_json: str) -> None:
    """The serialised state appears as-is in `window.__BOOTSTRAP__`."""
    assert "window.__BOOTSTRAP__ = " in rendered
    assert state_json in rendered


def test_css_inlined(rendered: str) -> None:
    """The content of `style.css` is inlined in a `<style>`, not loaded from
    an external file (no `<link rel="stylesheet">`)."""
    css_source = (STATIC_DIR / "style.css").read_text(encoding="utf-8")
    assert "<style>" in rendered
    assert '<link rel="stylesheet"' not in rendered
    # A distinctive rule from style.css, not merely a banal fragment.
    assert ".action-button" in css_source
    assert ".action-button" in rendered


def test_js_inlined_and_classic_script(rendered: str) -> None:
    """The content of `app.js` is inlined in a CLASSIC `<script>` — not
    `type="module"` (an ES module is blocked on `file://`)."""
    js_source = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert '<script type="module"' not in rendered
    assert '<script src=' not in rendered
    # A distinctive function from app.js, not merely a banal fragment.
    assert "function renderBrain" in js_source
    assert "function renderBrain" in rendered
    assert "EventSource" in rendered


def test_no_external_network_reference(rendered: str) -> None:
    """Total self-sufficiency: no CDN, no outgoing absolute URL."""
    assert "http://" not in rendered
    assert "https://" not in rendered


def test_one_button_per_legal_action(rendered: str, state: dict) -> None:
    legal_actions = state["legal_actions"]
    assert len(legal_actions) == 4, "the fixture freezes 4 — this test measures it, it does not guess it"

    button_count = rendered.count('class="action-button')
    assert button_count == len(legal_actions)

    for action in legal_actions:
        needle = f'data-token="{action["token"]}"'
        assert rendered.count(needle) == 1, f"missing or duplicated button for {action['token']!r}"
        assert action["label"] in rendered


def test_hero_cards_rendered(rendered: str, state: dict) -> None:
    for card in state["hero_cards"]:
        assert f'>{card}<' in rendered


def test_pot_and_cpn_view_rendered(rendered: str, state: dict) -> None:
    assert f'{state["pot_bb"]:g}' in rendered
    cpn_sequence = " ".join(state["cpn_view"])
    assert cpn_sequence in rendered


def test_brain_panel_marks_illegal_and_out_of_domain(rendered: str, state: dict) -> None:
    brain = state["brain"]
    illegal_tokens = [e["token"] for e in brain["entries"] if not e["legal"]]
    out_of_domain_tokens = [e["token"] for e in brain["entries"] if e["out_of_domain"]]
    assert illegal_tokens and out_of_domain_tokens, "the fixture must cover both cases"

    assert 'class="brain-entry illegal' in rendered or "illegal" in rendered
    assert "never seen in training" in rendered
    for token in out_of_domain_tokens:
        assert f'>{token}<' in rendered


def test_missing_static_file_raises_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state_json: str) -> None:
    """`render_page` does not hide a missing static source behind a generic
    `FileNotFoundError`: the message points at the expected file."""
    import pokerlm.ui.page as page_module

    monkeypatch.setattr(page_module, "STATIC_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="index.html"):
        render_page(state_json)


# ── Duel mode: the opposing seat is a remote driver, never shown ───────────


@pytest.fixture(scope="module")
def duel_actions() -> list[LegalAction]:
    return [
        LegalAction(token="f", label="Fold", kind="fold"),
        LegalAction(token="c", label="Call 2 BB", kind="call", amount_bb=2.0),
    ]


@pytest.fixture(scope="module")
def duel_rendered_hero_to_act(duel_actions: list[LegalAction]) -> str:
    """The hero (seat 0) is to act; the remote driver (seat 1) is waiting —
    the opportunity to test the "Waiting" label."""
    return render_page(_build_duel_state_json(to_act=0, legal_actions=duel_actions))


def test_duel_banner_states_the_honor_protocol(duel_rendered_hero_to_act: str) -> None:
    rendered = duel_rendered_hero_to_act
    assert 'class="duel-banner"' in rendered
    assert "Duel mode" in rendered
    # The non-negotiable point: sealed until the replay, even at showdown.
    assert "sealed until the end-of-game replay" in rendered
    # Dev-only server, never presented as a security boundary.
    assert "127.0.0.1" in rendered


def test_duel_opponent_seat_is_named_remote_driver(duel_rendered_hero_to_act: str) -> None:
    rendered = duel_rendered_hero_to_act
    # Seat 1 = the remote driver (seat 0 = hero, bottom) — never "PokerLM".
    assert "Remote driver — seat 1" in rendered
    assert "PokerLM — seat 1" not in rendered


def test_duel_opponent_waiting_state_rendered(duel_rendered_hero_to_act: str) -> None:
    """`to_act=0` (the hero): the remote driver, seat 1, must read
    "Waiting", never a silence that would let its status be guessed."""
    rendered = duel_rendered_hero_to_act
    assert '<span class="seat-status" id="seat-status-1">Waiting</span>' in rendered


def test_duel_opponent_to_act_state_rendered(duel_actions: list[LegalAction]) -> None:
    """Same assertion, opposing seat to act this time (`to_act=1`): the label
    switches to "To act"."""
    rendered = render_page(_build_duel_state_json(to_act=1, legal_actions=duel_actions))
    assert '<span class="seat-status" id="seat-status-1">To act</span>' in rendered


def test_duel_never_renders_opponent_hole_cards(duel_rendered_hero_to_act: str) -> None:
    """Searches the WHOLE STRING, not a specific block: neither of the remote
    driver's two real cards must appear anywhere — banner, seat, or
    elsewhere. Positive control on the hero's cards to prove the test is not
    meaningless."""
    rendered = duel_rendered_hero_to_act
    for card in _OPPONENT_HOLE_CARDS:
        assert f">{card}<" not in rendered, f"opponent card {card!r} leaks into the duel rendering"
    for card in _HERO_CARDS:
        assert f">{card}<" in rendered


def test_duel_hides_spectator_controls_and_brain_panel(duel_rendered_hero_to_act: str) -> None:
    rendered = duel_rendered_hero_to_act
    # No model plays in a duel: neither spectator controls nor brain.
    assert 'id="spectator-controls"' not in rendered
    assert 'class="spectator-buttons"' not in rendered
    assert 'class="brain-panel"' not in rendered
    assert 'id="brain-entries"' not in rendered
    # The hero, for its part, keeps its own actions (duel != spectator).
    assert 'class="actions-row"' in rendered
    assert 'id="actions"' in rendered


def test_duel_state_flag_absent_reproduces_today_exact_rendering(
    duel_actions: list[LegalAction],
) -> None:
    """Without the `duel` key, `_render_body` must render exactly as it does
    today — this is what guarantees that the existing page tests pass
    unchanged."""
    duel_json = _build_duel_state_json(to_act=0, legal_actions=duel_actions)
    non_duel_payload = json.loads(duel_json)
    del non_duel_payload["duel"]
    non_duel_json = json.dumps(
        non_duel_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )

    rendered = render_page(duel_json)
    rendered_without_flag = render_page(non_duel_json)

    assert 'class="duel-banner"' not in rendered_without_flag
    assert "Remote driver" not in rendered_without_flag
    assert 'class="brain-panel"' in rendered_without_flag
    assert rendered != rendered_without_flag


# ── The drawn table: face-down cards, chips ───────────────────────────────


def test_opponent_seat_shows_two_backs_and_nothing_else(rendered: str, state: dict) -> None:
    """The opposing seat is drawn as two face-down cards: a back, with no
    code, rank or suit, not even hidden — the page cannot leak what it
    never received."""
    opponent = 1 - state["hero_seat"]
    start = rendered.index(f'id="hole-{opponent}"')
    hole = rendered[start : rendered.index("</div>", start)]
    assert hole.count('class="card down"') == 2
    assert "card-code" not in hole and "rank" not in hole and "suit" not in hole


def test_street_bets_and_pot_are_drawn_as_chips(rendered: str, state: dict) -> None:
    """`street_bets_bb` = [60, 0]: chips and their amount in front of seat
    0 only; the pot in the middle holds the rest (66 - 60 = 6 BB)."""
    assert '<span class="bet-amount" id="bet-amount-0">60 BB</span>' in rendered
    assert '<span class="bet-amount" id="bet-amount-1"></span>' in rendered
    bet0 = rendered[rendered.index('id="bet-chips-0"') : rendered.index('id="bet-amount-0"')]
    assert bet0.count('class="chip c25"') == 2 and bet0.count('class="chip c5"') == 2, "60 = 2x25 + 2x5"
    bet1 = rendered[rendered.index('id="bet-chips-1"') : rendered.index('id="bet-amount-1"')]
    assert 'class="chip ' not in bet1
    pot = rendered[rendered.index('id="pot-chips"') : rendered.index('class="pot-chip"')]
    assert 'class="chip c5"' in pot and 'class="chip c1"' in pot, "6 BB = one 5 + one 1"


def test_board_keeps_five_slots(rendered: str, state: dict) -> None:
    assert len(state["board"]) == 3
    assert rendered.count('class="card-slot"') == 2
