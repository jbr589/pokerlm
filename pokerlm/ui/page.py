"""The page: a self-contained HTML document built from a serialised state.

`render_page(state_json)` is a **pure** function: for equal input, a
byte-identical output, with no network side effect. It reads the **three**
files in `pokerlm/ui/static/` (the `index.html` template, `style.css`,
`app.js`) and assembles them with an HTML rendering of the state into a
single document — it is deliberately the only place in this package that
touches the disk (the server calls this function without ever reading the
static files itself).

# Why inline everything, and why render the body on the Python side

Settled design decision: the page must render a **complete** state from a
single GET, with no outgoing network request and no CDN — exactly the
requirement already set for `docs/atlas.html` (`pokerlm/atlas.py`). This is
what makes it verifiable over `file://`, cold, with a headless browser and
**no** server: this repository's proof of rendering ("a page RENDERS, it
does not just answer 200").

The body (`<main>`) is rendered here, on the Python side, from `state_json` —
not only built by `app.js` at load time. Two reasons:

1. the page stays readable with JavaScript disabled or failing (clean
   degradation rather than a blank page);
2. the rendering becomes verifiable by plain string inspection, without a JS
   engine — which is what `tests/test_ui_page.py` does (one button per legal
   action, the hero's two cards, the pot, ...).

`app.js` then reuses `window.__BOOTSTRAP__` to re-render the same
containers (idempotent, same ids) and keep them up to date as SSE events
arrive — the headless rendering proof (which gives the script time to run)
covers both paths.

# The four template markers

`index.html` carries four markers, replaced here by a plain string
substitution (no template engine):

  - `/*__STYLE__*/`     -> the content of `style.css`;
  - `<!--__BODY__-->`   -> the HTML rendering of the state (this function);
  - `/*__BOOTSTRAP__*/` -> `state_json`, as is;
  - `/*__SCRIPT__*/`    -> the content of `app.js`, in a **classic**
                          `<script>` (never `type="module"`).

`state_json` is escaped for the one dangerous sequence in a `<script>`
context (`</script`) — defence in depth documented in the docstring of
`pokerlm.table.protocol.to_json`, even though no current field of the
protocol is free text likely to produce it.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any, Final

STATIC_DIR: Final[Path] = Path(__file__).resolve().parent / "static"

_STYLE_MARKER: Final[str] = "/*__STYLE__*/"
_SCRIPT_MARKER: Final[str] = "/*__SCRIPT__*/"
_BOOTSTRAP_MARKER: Final[str] = "/*__BOOTSTRAP__*/"
_BODY_MARKER: Final[str] = "<!--__BODY__-->"

#: The only seats of a heads-up table — the body rendering depends on it.
_SEATS: Final[tuple[int, int]] = (0, 1)


def _read_static(name: str) -> str:
    path = STATIC_DIR / name
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(
            f"missing static file: {path} — "
            "pokerlm/ui/static/ must contain index.html, style.css and app.js"
        ) from None


def _esc(value: Any) -> str:
    """HTML escaping of a displayable value (never None: the caller makes sure)."""
    return html.escape(str(value), quote=True)


def _fmt_bb(value: float | None) -> str:
    """Same rounding rule as `app.js::fmtBB`: 2 decimals, trailing zeros dropped."""
    if value is None:
        return "—"
    return f"{round(float(value), 2):g}"


#: Suit glyphs — plain unicode, no image: the page stays `file://`.
_SUIT_GLYPHS: Final[dict[str, str]] = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}


def _render_card(code: str) -> str:
    """One card = one CPN code (`6d`) drawn as a real card, in pure CSS:
    two corner indices (rank over suit) and a central pip, on a face that
    carries a back (`.card-back`) for the flip animations of `app.js`.

    The raw code stays present in a visually hidden `<span class="card-code">`:
    it is what screen readers, copy-paste and
    `tests/test_ui_page.py::test_hero_cards_rendered` (`>6d<`) read. Same
    markup as `app.js::renderCard`, its JS mirror."""
    code_str = str(code)
    suit = code_str[-1:].lower()
    rank = code_str[:-1]
    rank_display = "10" if rank == "T" else rank
    glyph = _SUIT_GLYPHS.get(suit, suit)
    corner = (
        f'<span class="rank">{_esc(rank_display)}</span>'
        f'<span class="suit">{glyph}</span>'
    )
    return (
        f'<span class="card suit-{_esc(suit)}">'
        f'<span class="card-code">{_esc(code_str)}</span>'
        '<span class="card-face" aria-hidden="true">'
        f'<span class="corner corner-tl">{corner}</span>'
        f'<span class="pip">{glyph}</span>'
        f'<span class="corner corner-br">{corner}</span>'
        "</span>"
        '<span class="card-back" aria-hidden="true"></span>'
        "</span>"
    )


def _render_cards(codes: list[str]) -> str:
    return "".join(_render_card(code) for code in codes)


def _render_card_backs(count: int) -> str:
    """Face-down cards: a back, and nothing else — no code, no rank, no
    suit, not even hidden. This is what the opposing seat shows during a
    hand (and, in duel mode, until the end-of-game replay): the page cannot
    leak what it never received."""
    return "".join(
        '<span class="card down" aria-label="face-down card">'
        '<span class="card-back" aria-hidden="true"></span>'
        "</span>"
        for _ in range(count)
    )


def _render_board(codes: list[str]) -> str:
    """The five board slots: the dealt cards, then empty printed outlines
    for the streets to come — the felt shows where the flop, turn and river
    will land."""
    empty = max(0, 5 - len(codes))
    return _render_cards(codes) + '<span class="card-slot" aria-hidden="true"></span>' * empty


#: Chip denominations, in BB, largest first — same table as
#: `app.js::CHIP_DENOMS`. Colours follow the card-room convention (black
#: 100, green 25, red 5, white 1) plus a lilac half for the small blind.
_CHIP_DENOMS: Final[tuple[tuple[float, str], ...]] = (
    (100.0, "c100"),
    (25.0, "c25"),
    (5.0, "c5"),
    (1.0, "c1"),
    (0.5, "c05"),
)

#: A pile taller than this is drawn capped (the amount next to it stays
#: exact): a column of 40 white chips would only be noise.
_MAX_CHIPS_PER_PILE: Final[int] = 8


def _chip_breakdown(amount: float | None) -> list[tuple[str, int]]:
    """Greedy breakdown of `amount` (BB) into piles `(class, count)`. A
    remainder below the smallest chip is not drawn — the number written next
    to the chips is the truth, the chips are its picture."""
    if amount is None:
        return []
    # Half-up rounding to the half BB, like `Math.round` in `app.js` (the
    # built-in `round` rounds half to even: 1.25 would differ).
    remaining = math.floor(float(amount) * 2 + 0.5) / 2
    piles: list[tuple[str, int]] = []
    for value, cls in _CHIP_DENOMS:
        count = int(remaining // value)
        if count > 0:
            piles.append((cls, count))
            remaining = round(remaining - count * value, 4)
    return piles


def _render_chips(amount: float | None) -> str:
    parts: list[str] = []
    for cls, count in _chip_breakdown(amount):
        chip = f'<i class="chip {cls}"></i>'
        parts.append(f'<span class="pile">{chip * min(count, _MAX_CHIPS_PER_PILE)}</span>')
    return "".join(parts)


def _render_history(lines: list[str]) -> str:
    """Street lines (`[FLOP] 7d Qh Ac`) are set apart from action lines:
    the history reads as a sequence of streets, like the CPN itself."""
    parts: list[str] = []
    for line in lines:
        text = str(line)
        cls = ' class="street-line"' if text.startswith("[") else ""
        parts.append(f"<li{cls}>{_esc(text)}</li>")
    return "".join(parts)


def _render_cpn(tokens: list[str]) -> str:
    return _esc(" ".join(tokens))


#: Sizings are grouped under ONE heading (compact chips) instead of fifteen
#: buttons of equal visual weight — same logic in `app.js`.
_GROUPED_KINDS: Final[dict[str, str]] = {"bet": "Bet", "raise": "Raise to"}


def _render_action_button(action: dict[str, Any], *, in_group: bool) -> str:
    amount_bb = action.get("amount_bb")
    amount_html = (
        f'<span class="action-amount" aria-hidden="true">{_fmt_bb(amount_bb)} BB</span>'
        if amount_bb is not None
        else ""
    )
    # In a group, the full label stays in the DOM (screen readers, tests)
    # but only the amount chip is visible.
    label_attr = ' class="sr-only"' if in_group else ' class="action-label"'
    return (
        f'<button type="button" class="action-button kind-{_esc(action["kind"])}" '
        f'data-token="{_esc(action["token"])}">'
        f"<span{label_attr}>{_esc(action['label'])}</span>{amount_html}</button>"
    )


def _render_actions(legal_actions: list[dict[str, Any]]) -> str:
    primary = [
        a for a in legal_actions if a["kind"] not in _GROUPED_KINDS and a["kind"] != "allin"
    ]
    grouped = [a for a in legal_actions if a["kind"] in _GROUPED_KINDS]
    allin = [a for a in legal_actions if a["kind"] == "allin"]

    parts = [_render_action_button(a, in_group=False) for a in primary]
    if grouped:
        group_label = _GROUPED_KINDS[grouped[0]["kind"]]
        parts.append(
            '<div class="raise-group">'
            f'<span class="raise-label" aria-hidden="true">{_esc(group_label)}</span>'
            + "".join(_render_action_button(a, in_group=True) for a in grouped)
            + "</div>"
        )
    parts.extend(_render_action_button(a, in_group=False) for a in allin)
    return "".join(parts)


def _token_meaning(token: str) -> str:
    """Plain-English reading of a CPN action token, for the brain panel —
    same table as `app.js::tokenMeaning`. Amounts are street totals ("TO",
    never an increment: see `pokerlm/table/sizing.py`); `_*p` buckets are
    pot fractions. An unknown token is shown as is, never guessed."""
    simple = {"f": "fold", "x": "check", "c": "call", "a": "all-in"}
    if token in simple:
        return simple[token]
    verb = {"b": "bet", "r": "raise to"}.get(token[:1])
    if verb and token[1:2] == "_" and len(token) > 3:
        size, unit = token[2:-1], token[-1]
        if unit == "x":
            return f"{verb} {size} BB"
        if unit == "p":
            return f"{verb} {size} × pot"
    return token


#: Start of `TableState.checkpoint` when the opponent is a rule bot; the rest
#: of the string is the profile name. Duplicated from
#: `pokerlm.ui.server.RULE_BOT_CHECKPOINT_PREFIX` (this module never imports
#: the server); a test keeps the two in sync.
RULE_BOT_CHECKPOINT_PREFIX: Final[str] = "rule bot: "


def _rule_bot_profile(state: dict[str, Any]) -> str | None:
    """The profile name when the opponent is a rule bot, `None` otherwise."""
    checkpoint = state.get("checkpoint")
    if isinstance(checkpoint, str) and checkpoint.startswith(RULE_BOT_CHECKPOINT_PREFIX):
        return checkpoint[len(RULE_BOT_CHECKPOINT_PREFIX) :]
    return None


def _render_brain(brain: dict[str, Any] | None) -> str:
    if brain is None:
        return ""
    entries = sorted(brain.get("entries", []), key=lambda entry: entry["prob"], reverse=True)
    parts: list[str] = []
    for entry in entries:
        classes = "brain-entry"
        if not entry["legal"]:
            classes += " illegal"
        if entry["out_of_domain"]:
            classes += " out-of-domain"
        width = max(0.0, min(100.0, entry["prob"] * 100.0))
        pct = round(entry["prob"] * 1000) / 10
        tag_html = (
            '<span class="out-of-domain-tag">never seen in training</span>'
            if entry["out_of_domain"]
            else ""
        )
        illegal_html = (
            '<span class="illegal-tag">illegal here</span>' if not entry["legal"] else ""
        )
        parts.append(
            f'<div class="{classes}">'
            f'<span class="token">{_esc(entry["token"])}</span>'
            f'<span class="meaning">{_esc(_token_meaning(str(entry["token"])))}'
            f"{tag_html}{illegal_html}</span>"
            f'<span class="prob">{pct:g}%</span>'
            f'<span class="bar-track"><span class="bar-fill" '
            f'style="width:{width:g}%"></span></span>'
            f"</div>"
        )
    return "".join(parts)


#: Options of the speed selector — same closed vocabulary as
#: `pokerlm.ui.server.SPEED_PRESETS` (see its docstring), duplicated here
#: rather than imported: `page.py` depends on no module that loads `torch`.
_SPEED_OPTIONS: Final[tuple[tuple[str, str], ...]] = (
    ("0.5", "0.5 s / action"),
    ("1", "1 s / action"),
    ("2", "2 s / action"),
    ("instant", "Instant"),
)


def _render_duel_banner(state: dict[str, Any]) -> str:
    """Honest banner of duel mode — the exact counterpart of
    `_render_spectator_banner` below, but for a different protocol:
    here the two seats are two **separate** views, never the same policy
    sampled twice. It spells out what the honour protocol guarantees and
    what it does not:

    - two separate views, one per seat (never the same data for both);
    - showdowns stay **sealed until the end-of-game replay**, including on
      a real hand that went to showdown (see the docstring of
      `SealedHandResult` in `pokerlm/table/protocol.py`);
    - the server is **dev-only**, bound to `127.0.0.1` — it is not a
      security boundary, only a safeguard against accidental leaks (a tab
      left open on the wrong seat, etc.).
    """
    return (
        '<div class="duel-banner" role="note">'
        "<strong>Duel mode</strong> — you and the opposing seat each have "
        "your own view, never the same data: the other seat's cards and "
        "showdown stay <strong>sealed until the end-of-game replay</strong>, "
        "even if the hand went to showdown. Local development server "
        "(127.0.0.1) only — a remote driver plays over HTTP, and this honour "
        "protocol protects against accidental leaks, not against an "
        "opponent."
        "</div>"
    )


def _render_spectator_banner(state: dict[str, Any]) -> str:
    seeds = state.get("spectator_seeds") or []
    seeds_text = (
        f"seeds {_esc(seeds[0])} and {_esc(seeds[1])}" if len(seeds) == 2 else "two seeds"
    )
    return (
        '<div class="spectator-banner" role="note">'
        "<strong>Spectator mode</strong> — both seats are the "
        f"SAME model policy ({seeds_text}), never two different "
        "players: what you are watching is one policy sampled twice, "
        "not a contest between two distinct models."
        "</div>"
    )


def _render_spectator_controls(state: dict[str, Any]) -> str:
    playing = bool(state.get("spectator_playing"))
    speed = state.get("spectator_speed") or "1"
    status_text = "Playing" if playing else "Paused"
    options_html = "".join(
        f'<option value="{_esc(value)}"{" selected" if value == speed else ""}>{_esc(label)}</option>'
        for value, label in _SPEED_OPTIONS
    )
    return (
        '<div class="spectator-controls" id="spectator-controls">'
        '<span class="label">Controls</span>'
        '<div class="spectator-buttons">'
        '<button type="button" id="spectator-play" class="spectator-button">Play</button>'
        '<button type="button" id="spectator-pause" class="spectator-button">Pause</button>'
        '<button type="button" id="spectator-step" class="spectator-button">Step</button>'
        '<label class="spectator-speed-label">Speed '
        f'<select id="spectator-speed">{options_html}</select>'
        "</label>"
        "</div>"
        f'<span class="spectator-status" id="spectator-status">{_esc(status_text)}</span>'
        "</div>"
    )


def _render_duel_replay_section(state: dict[str, Any]) -> str:
    """The end-of-game replay (duel mode) — visible only in a duel
    (`state.get("duel")`), and its button only appears when
    `state.get("duel_finished")` is true (additive key set by
    `pokerlm.ui.server.DuelGame`, see its docstring — never a field of
    `TableState` itself).

    The content (hand by hand, both CPN views, the net results, the final
    score) is NOT rendered here: this function only knows the table state of
    the moment, never the journal or the engine (outside this module's
    scope). It is populated on the client side by `app.js` after a
    `GET /replay`, with the SAME card-rendering conventions as the rest of
    the page (`renderCard`, the JS mirror of `_render_cards` above) — it is
    the only place in duel mode where the cards of both seats appear
    together, and the page says so in so many words, not just by showing
    it."""
    hidden = "" if state.get("duel_finished") else " hidden"
    return (
        '<div class="replay-section" id="replay-section">'
        f'<button type="button" id="replay-button" class="replay-button"{hidden}>'
        "View the full replay of the game</button>"
        '<div class="replay-panel" id="replay-panel" hidden>'
        '<p class="replay-notice">End-of-game replay — the only place in '
        "duel mode where the cards of <strong>both</strong> seats appear "
        "together, finally revealed after the last sealed showdown.</p>"
        '<div id="replay-hands" class="replay-hands"></div>'
        '<p class="replay-final-score">Final score (both seats): '
        '<strong id="replay-final-score"></strong></p>'
        "</div>"
        "</div>"
    )


def _render_seat_zone(
    seat: int,
    *,
    place: str,
    name: str,
    state: dict[str, Any],
    hole_html: str,
    status_text: str | None = None,
    thinks: bool = False,
) -> str:
    """One seat of the felt: its plate (name, dealer button, stack), its
    stack drawn as chips, its two hole cards, and the chips it has bet on
    the current street (`street_bets_bb`, in front of it, towards the pot).

    `status_text` ("To act" / "Waiting") is only set in duel mode: the
    opposing seat is a remote driver there, and the page must honestly say
    whether it is playing — without ever showing its cards.

    `thinks`: the seat is driven by the model — its plate carries the
    "thinking" indicator that `app.js` lights while a decision is on its
    way (never in a duel, where no model plays)."""
    stacks = state.get("stacks_bb") or [None, None]
    stack_value = stacks[seat] if seat < len(stacks) else None
    bets = state.get("street_bets_bb")
    bet_value = bets[seat] if isinstance(bets, list) and seat < len(bets) else None
    to_act = state.get("to_act")
    seat_classes = "seat" + (" to-act" if to_act == seat else "")
    marker_hidden = "" if state.get("button_seat") == seat else " hidden"
    status_html = (
        f'<span class="seat-status" id="seat-status-{seat}">{_esc(status_text)}</span>'
        if status_text is not None
        else ""
    )
    thinking_html = (
        f'<span class="thinking" id="thinking-{seat}" hidden>'
        '<span class="dots" aria-hidden="true"><i></i><i></i><i></i></span>'
        "thinking</span>"
        if thinks
        else ""
    )
    bet_label = f"{_fmt_bb(bet_value)} BB" if bet_value else ""
    return (
        f'<div class="seat-zone {place}" id="zone-{seat}">'
        f'<div class="{seat_classes}" id="seat-{seat}">'
        '<div class="seat-head">'
        f'<span class="seat-name">{_esc(name)}</span>'
        f'<span class="button-marker" id="button-marker-{seat}" '
        f'title="Button — small blind"{marker_hidden}>D</span>'
        f"{status_html}"
        "</div>"
        f'<span class="stack">Stack <strong id="stack-{seat}">'
        f"{_fmt_bb(stack_value)}</strong> BB</span>"
        f"{thinking_html}"
        "</div>"
        f'<div class="chips stack-chips" id="stack-chips-{seat}" aria-hidden="true">'
        f"{_render_chips(stack_value)}</div>"
        f'<div class="cards hole" id="hole-{seat}">{hole_html}</div>'
        f'<div class="bet-spot" id="bet-{seat}">'
        f'<span class="chips" id="bet-chips-{seat}" aria-hidden="true">'
        f"{_render_chips(bet_value)}</span>"
        f'<span class="bet-amount" id="bet-amount-{seat}">{_esc(bet_label)}</span>'
        "</div>"
        "</div>"
    )


def _render_body(state: dict[str, Any]) -> str:
    """Renders `<header>` + `<main>` from an already decoded `TableState`.

    The ids set here are the ones `app.js` targets (`getElementById`) for its
    own re-renders: a change of id here must be mirrored there.

    Layout: a real table seen from above — the hero ("You") always sits AT
    THE BOTTOM of the felt, the model at the top — except in spectator
    mode, where both seats are the model and keep the order 0 (top) /
    1 (bottom). The opposing seat shows two face-down cards (`.card.down`,
    with no code at all) as long as a hand is dealt; they only turn over in
    `app.js`, on a `hand_result` — never in a duel, where the end of a hand
    is a `sealed_hand_result` that does not carry them.

    Duel mode (`state.get("duel")`): this field is **not** a field of the
    `TableState` dataclass (`pokerlm/table/protocol.py`, outside this
    module's scope) — it is an additive key that the caller (`DuelGame`,
    `pokerlm/ui/server.py`) sets on the dict before serialisation, exactly
    as it would for any optional field of the protocol. As long as this
    key is absent or false, `_render_body` produces exactly the standard
    rendering — which is what the existing page tests verify unchanged.
    `state.get("duel_finished")` (same mechanism) drives the appearance of
    the end-of-game replay button (`_render_duel_replay_section`) — absent
    or false, it stays hidden.
    """
    to_act = state.get("to_act")
    spectator = bool(state.get("spectator"))
    duel = bool(state.get("duel"))
    hero_seat = state.get("hero_seat")
    hero_cards = state.get("hero_cards") or []
    rule_bot = _rule_bot_profile(state)

    bottom_seat = 1 if spectator else (hero_seat if hero_seat in _SEATS else 0)
    top_seat = 1 - bottom_seat

    def seat_name(seat: int) -> str:
        if spectator:
            return f"PokerLM — seat {seat}"
        if duel and seat != bottom_seat:
            # The opposing seat is neither the human nor the model: a remote
            # driver playing over HTTP (duel mode). Naming it "PokerLM"
            # would lie about who is on the other side.
            return f"Remote driver — seat {seat}"
        if rule_bot is not None:
            return "You" if seat == bottom_seat else f"Rule bot — {rule_bot}"
        return "You" if seat == bottom_seat else "PokerLM"

    def seat_status(seat: int) -> str | None:
        # Reserved for the duel: outside a duel, no status is shown (the
        # standard rendering does not know this concept).
        if not duel:
            return None
        return "To act" if to_act == seat else "Waiting"

    def hole(seat: int) -> str:
        # The seat whose view this state is (`hero_seat`) shows its cards;
        # the other one shows backs, and only once a hand is dealt.
        if seat == hero_seat:
            return _render_cards(hero_cards)
        return _render_card_backs(2) if hero_cards else ""

    def model_seat(seat: int) -> bool:
        return not duel and (spectator or seat != bottom_seat)

    brain = state.get("brain")
    brain_seat_html = f" — seat {brain['seat']}" if brain is not None else ""

    score = state.get("session_score_bb")
    score_cls = ""
    if isinstance(score, (int, float)):
        score_cls = ' class="pos"' if score > 0 else (' class="neg"' if score < 0 else "")

    header = (
        '<header class="topbar">'
        '<div class="brand"><h1>PokerLM</h1>'
        '<span class="brand-sub">laboratory table</span></div>'
        '<div class="topbar-meta">'
        f'<span>Hand <strong id="hand-number">{_esc(state.get("hand_number"))}</strong></span>'
        f'<span>Street <strong id="street">{_esc(state.get("street"))}</strong></span>'
        "<span>Session score "
        f'<strong id="session-score"{score_cls}>{_fmt_bb(score)}</strong> BB</span>'
        "</div>"
        "</header>"
    )

    pot = state.get("pot_bb")
    bets = state.get("street_bets_bb")
    middle_pot = pot
    if isinstance(pot, (int, float)) and isinstance(bets, list):
        middle_pot = max(0.0, pot - sum(b for b in bets if isinstance(b, (int, float))))

    hero_tag = "To act" if spectator else "Your cards"
    center = (
        '<div class="table-center">'
        '<div class="deck" id="deck" aria-hidden="true">'
        '<span class="card down"><span class="card-back"></span></span>'
        '<span class="card down"><span class="card-back"></span></span>'
        "</div>"
        f'<div id="board" class="cards cards-board">{_render_board(state.get("board", []))}</div>'
        '<div class="pot-zone" id="pot-zone">'
        f'<span class="chips pot-chips" id="pot-chips" aria-hidden="true">{_render_chips(middle_pot)}</span>'
        f'<span class="pot-chip">Pot <strong id="pot">{_fmt_bb(pot)}</strong> BB</span>'
        "</div>"
        '<div class="turn-line">'
        f'<span class="hero-tag">{hero_tag} · '
        f'<strong id="hero-position">{_esc(state.get("hero_position"))}</strong></span>'
        '<span class="to-call">To call '
        f'<strong id="to-call">{_fmt_bb(state.get("to_call_bb"))}</strong> BB</span>'
        "</div>"
        '<div class="table-msg" id="table-msg" role="status" hidden></div>'
        "</div>"
    )

    felt = (
        '<div class="table-rail">'
        '<div class="felt" id="felt">'
        + _render_seat_zone(
            top_seat,
            place="seat-top",
            name=seat_name(top_seat),
            state=state,
            hole_html=hole(top_seat),
            status_text=seat_status(top_seat),
            thinks=model_seat(top_seat),
        )
        + center
        + _render_seat_zone(
            bottom_seat,
            place="seat-bottom",
            name=seat_name(bottom_seat),
            state=state,
            hole_html=hole(bottom_seat),
            status_text=seat_status(bottom_seat),
            thinks=model_seat(bottom_seat),
        )
        + "</div>"
        "</div>"
    )

    # Hand over (`to_act` null): without this button, the player has no way
    # to carry on — `POST /new-hand` is only reachable over HTTP.
    new_hand_html = (
        '<button type="button" id="new-hand" class="new-hand-button">'
        "Deal the next hand</button>"
        if not spectator and state.get("to_act") is None
        else ""
    )

    controls = (
        _render_spectator_controls(state)
        if spectator
        else '<div class="actions-row">'
        '<span class="label">Your actions</span>'
        f'<div id="actions" class="actions">{_render_actions(state.get("legal_actions", []))}'
        f"{new_hand_html}"
        "</div>"
        "</div>"
    )

    # The "brain" panel has no reason to exist in a duel (no model plays) nor
    # against a rule bot (it has no distribution over tokens): there is
    # nothing to instrument.
    brain_panel_html = (
        ""
        if duel or rule_bot is not None
        else (
            '<div class="brain-panel">'
            f'<h2>Brain — the next token<span id="brain-seat">{brain_seat_html}</span></h2>'
            '<p class="brain-sub">The model\'s raw distribution over its next '
            "action, before any legality mask — top entries only.</p>"
            f'<div id="brain-entries" class="brain-entries">{_render_brain(brain)}</div>'
            '<p class="brain-legend">'
            '<span class="key key-illegal"></span>Greyed out = illegal here. '
            '<span class="key key-ood"></span>Hatched = pot-fraction bucket, never seen '
            "in training (100% of the corpus sizings are multiples "
            "of BB)."
            "</p>"
            "</div>"
        )
    )

    # A rule bot is not a model: the footer names it as the opponent.
    footer_label = "Opponent" if rule_bot is not None else "Model"
    footer = (
        '<footer class="footbar">'
        f'<span class="ckpt" title="{_esc(state.get("checkpoint"))}">{footer_label} '
        f'<strong id="checkpoint">{_esc(state.get("checkpoint"))}</strong></span>'
        "</footer>"
    )

    return (
        header
        + (_render_spectator_banner(state) if spectator else "")
        + (_render_duel_banner(state) if duel else "")
        + '<main class="layout">'
        '<section class="table-panel" aria-label="Table">'
        + felt
        + controls
        + '<div class="hand-result-row" id="hand-result" hidden>'
        '<span class="label">Last hand</span>'
        '<p id="hand-result-text"></p>'
        '<div id="hand-result-reveal" class="hand-result-reveal"></div>'
        '<div id="hand-result-cpn" class="hand-result-cpn"></div>'
        "</div>"
        '<div class="cpn-row">'
        '<span class="label">The game is a sentence — what the model reads</span>'
        f'<code id="cpn-view">{_render_cpn(state.get("cpn_view", []))}</code>'
        "</div>"
        + (_render_duel_replay_section(state) if duel else "")
        + "</section>"
        '<aside class="instruments" aria-label="Instruments">'
        + brain_panel_html
        + '<div class="history-panel">'
        "<h2>Hand history</h2>"
        f'<ul id="action-history">{_render_history(state.get("action_history", []))}</ul>'
        "</div>"
        "</aside>"
        "</main>"
        + footer
    )


def render_page(state_json: str) -> str:
    """Renders the self-contained HTML page for the state `state_json`.

    `state_json` is an already serialised JSON string (typically
    `pokerlm.table.protocol.to_json(table_state)`) — a `TableState`. This
    function parses it for the server-side rendering of the body, but does
    not validate it: it is the contract of `pokerlm.table.protocol` that
    guarantees it is well formed.
    """
    template = _read_static("index.html")
    style = _read_static("style.css")
    script = _read_static("app.js")

    for marker in (_STYLE_MARKER, _BODY_MARKER, _SCRIPT_MARKER, _BOOTSTRAP_MARKER):
        if marker not in template:
            raise ValueError(
                f"index.html template without marker {marker!r} — "
                "render_page() cannot assemble the page"
            )

    state = json.loads(state_json)
    body = _render_body(state)
    safe_state_json = state_json.replace("</script", "<\\/script")

    html_out = template.replace(_STYLE_MARKER, style)
    html_out = html_out.replace(_BODY_MARKER, body)
    html_out = html_out.replace(_SCRIPT_MARKER, script)
    html_out = html_out.replace(_BOOTSTRAP_MARKER, safe_state_json)
    return html_out
