"""The duel-mode contract: the vocabulary, the sealed form, the transport.

This file tests **no** route and **no** game class — they live in
`pokerlm.ui.server`. It tests the frozen contract of the protocol, which
must hold independently of any feature:

  (a) the word "duel" is free — the former `make_…_agents` of spectator mode
      is now called `pokerlm.ui.mirror.make_mirror_agents`, and nothing
      in the tree references the old name any more;
  (b) the **sealed** form (`pokerlm.table.protocol.SealedHandResult`): a
      seat never receives the other's cards or CPN line, **including
      on a real showdown**;
  (c) the **unsealed** form (`HandResult`) is intact: the three existing
      modes (play / spectator / self-check) depend on it, and duel
      mode must not change anything for them;
  (d) `seal_hand_result` **refuses** rather than guess a seat;
  (e) `to_json` stays deterministic on the new form;
  (f) the written decisions (routing, the `/seat/<n>` contract, the token's
      status) are in the contract's docstring, and stay there.

# Why (b) sweeps the raw JSON string, and not the fields one by one

A field-by-field inspection only proves the absence of the fields we
thought to look at: it would let through a field added tomorrow that
copied the opposing hand. The string sweep, on the other hand, fails as soon as a
card appears **anywhere** in the payload. It is the same principle as the
end-to-end anonymity proof, on a smaller scale.

Corollary: the cards searched for must be **absent from the board**, otherwise the
sweep would fail for a reason that is not a leak. A real deck already
forbids it (a card is in one place only) — the states built by hand
below follow the same rule, and the real-engine test does not have the
problem.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from pokerlm.table.engine import Engine
from pokerlm.table.protocol import (
    EVENT_BRAIN_SNAPSHOT,
    EVENT_HAND_RESULT,
    EVENT_SEALED_HAND_RESULT,
    EVENT_TABLE_STATE,
    EVENT_TYPES,
    PROTOCOL_VERSION,
    SEATS,
    HandResult,
    SealedHandResult,
    seal_hand_result,
    to_json,
)
from pokerlm.ui.server import _build_hand_result

REPO_ROOT = Path(__file__).resolve().parent.parent

#: A finished hand, taken to SHOWDOWN — the case that surprises, hence the one
#: used by default: the honour-system protocol seals even there. The four hole cards
#: are absent from the board (cf. the module docstring).
HOLE_CARDS = [["Kc", "Kd"], ["Jh", "Ad"]]
BOARD = ["7d", "Qh", "As", "2s", "9c"]


def build_showdown_result() -> HandResult:
    """The full form that the three existing modes publish today."""
    return HandResult(
        hand_number=7,
        board=list(BOARD),
        hole_cards=[list(cards) for cards in HOLE_CARDS],
        net_bb=[63.0, -63.0],
        winner_seat=0,
        went_to_showdown=True,
        cpn_lines=[
            "[NLH] [CASH] [200BB] [HU] [HERO] SB Kc Kd [PREFLOP] r_3x c [SHOWDOWN] [WIN] [EOS]",
            "[NLH] [CASH] [200BB] [HU] [HERO] BB Jh Ad [PREFLOP] r_3x c [SHOWDOWN] [LOSE] [EOS]",
        ],
        session_score_bb=-75.5,
    )


# ══════════════════════════════════════════════════════════════════════════
# (a) The word "duel" is free
# ══════════════════════════════════════════════════════════════════════════


def test_the_mirror_module_has_replaced_the_old_name() -> None:
    """The old `duel.py` no longer exists; `mirror.py` carries the factory.

    Checked on **disk** rather than by an import: importing
    `pokerlm.ui.mirror` would pull in `pokerlm.ui.agent` -> `torch`, whereas this
    test file needs no model (the same laziness as
    `pokerlm/ui/cli.py`, cf. its constant `DEFAULT_SELF_CHECK_HANDS`).
    """
    ui = REPO_ROOT / "pokerlm" / "ui"
    assert not (ui / "duel.py").exists(), "the old module was not renamed"
    mirror = ui / "mirror.py"
    assert mirror.exists()
    source = mirror.read_text(encoding="utf-8")
    assert "def make_mirror_agents(" in source
    assert '__all__ = ["make_mirror_agents"]' in source
    # The rename is purely lexical: the `seed + 1` derivation (the
    # property the function exists to guarantee) has not moved.
    assert "seed=seed + 1" in source


def test_no_reference_to_the_old_name_remains_in_the_tree() -> None:
    """The rename's success criterion, made executable.

    The name searched for is **assembled at run time**: written out in full,
    it would make this test fail on this very file — a test that contradicts
    itself. The `mirror.py` module is allowed to cite `duel.py` in its
    docstring (it explains the rename), but not the full import path.
    """
    forbidden = ("make_" + "duel_agents", "ui" + ".duel", "ui" + "/duel")
    offenders: list[str] = []
    for root in ("pokerlm", "tests", "docs"):
        for path in sorted((REPO_ROOT / root).rglob("*")):
            if path.suffix not in {".py", ".md"} or "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            for pattern in forbidden:
                if pattern in text:
                    offenders.append(f"{path.relative_to(REPO_ROOT)}: {pattern!r}")
    assert not offenders, "residual references to the old name: " + ", ".join(offenders)


# ══════════════════════════════════════════════════════════════════════════
# (b) The sealed form: a seat never sees the opposing hand
# ══════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("seat", SEATS)
def test_the_sealed_end_of_hand_does_not_expose_the_other_seats_cards(seat: int) -> None:
    """An exhaustive sweep of the JSON string — not a field inspection.

    The showdown did take place (`went_to_showdown=True`): this is precisely where
    a real table would show both hands, and precisely where the
    honour-system protocol refuses to do so.
    """
    full = build_showdown_result()
    other = 1 - seat
    sealed = seal_hand_result(full, seat=seat, session_score_bb=12.5)
    payload = to_json(sealed)

    # Guard: the test must search for the OTHER seat's cards. Without this,
    # it would pass for the wrong reason the day the indexing slips.
    other_cards = HOLE_CARDS[other]
    assert other_cards != HOLE_CARDS[seat]
    assert all(card not in BOARD for card in other_cards), (
        "test cards present on the board: the sweep would fail without a leak"
    )

    for card in other_cards:
        assert card not in payload, (
            f"card {card} of seat {other} leaked into the sealed "
            f"end of hand of seat {seat}: {payload}"
        )
    assert full.cpn_lines[other] not in payload
    # And its own cards are indeed there — otherwise we would only prove an
    # empty payload.
    for card in HOLE_CARDS[seat]:
        assert card in payload
    assert sealed.hero_cards == HOLE_CARDS[seat]
    assert sealed.hero_cpn_line == full.cpn_lines[seat]
    assert sealed.hero_seat == seat


def test_the_sealed_form_keeps_everything_public_about_the_hand() -> None:
    """Sealing is not amputating: what is public remains so in full."""
    full = build_showdown_result()
    sealed = seal_hand_result(full, seat=0, session_score_bb=-75.5)
    assert sealed.hand_number == full.hand_number
    assert sealed.board == full.board
    assert sealed.net_bb == full.net_bb  # BOTH nets: zero sum, public
    assert sealed.winner_seat == full.winner_seat
    assert sealed.went_to_showdown is True
    assert sealed.session_score_bb == -75.5


def test_the_sealed_names_do_not_overlap_the_full_form() -> None:
    """`hole_cards[seat]` applied by mistake to the sealed form must raise,
    never return a card for a hand: the two forms share
    no ambiguous field name (§ "The sealed form", contract docstring).
    """
    sealed = seal_hand_result(build_showdown_result(), seat=1, session_score_bb=0.0)
    payload = json.loads(to_json(sealed))
    assert "hole_cards" not in payload, "seat-indexed name reused flat"
    assert "cpn_lines" not in payload, "plural name reused for a single line"
    assert isinstance(payload["hero_cards"], list)
    assert payload["hero_cards"] == ["Jh", "Ad"]  # flat, two cards
    assert isinstance(payload["hero_cpn_line"], str)  # singular
    with pytest.raises(AttributeError):
        sealed.hole_cards  # type: ignore[attr-defined]


def test_the_two_seals_of_the_same_hand_are_disjoint() -> None:
    """Each seat receives its own view, and the two do not overlap."""
    full = build_showdown_result()
    zero = to_json(seal_hand_result(full, seat=0, session_score_bb=1.0))
    one = to_json(seal_hand_result(full, seat=1, session_score_bb=-1.0))
    assert zero != one
    assert "Kc" in zero and "Kc" not in one
    assert "Jh" in one and "Jh" not in zero


def test_the_sealed_discriminator_joins_the_closed_vocabulary() -> None:
    sealed = seal_hand_result(build_showdown_result(), seat=0, session_score_bb=0.0)
    assert sealed.event == EVENT_SEALED_HAND_RESULT == "sealed_hand_result"
    assert EVENT_SEALED_HAND_RESULT in EVENT_TYPES
    # A distinct `event`, and not a flag on the full form: a
    # consumer that does not know this type ignores it, instead of reading
    # elided fields while believing it is reading cards.
    assert sealed.event != EVENT_HAND_RESULT


def test_sealing_also_holds_on_a_hand_ended_by_a_fold() -> None:
    """No showdown, no full board — the sealing does not change."""
    full = HandResult(
        hand_number=1,
        board=[],
        hole_cards=[["Kc", "Kd"], ["Jh", "Ad"]],
        net_bb=[1.0, -1.0],
        winner_seat=0,
        went_to_showdown=False,
        cpn_lines=["… SB Kc Kd [PREFLOP] r_3x [EOS]", "… BB Jh Ad [PREFLOP] f [EOS]"],
        session_score_bb=1.0,
    )
    payload = to_json(seal_hand_result(full, seat=1, session_score_bb=-1.0))
    assert "Kc" not in payload and "Kd" not in payload
    assert "Jh" in payload and "Ad" in payload


def test_sealing_holds_on_a_showdown_played_by_the_real_engine() -> None:
    """The same property, but on a hand actually played.

    The dataclasses above are built by hand: they prove the projection,
    not the chain. Here the engine deals, the hand goes all the way to
    the showdown, and it is `pokerlm.ui.server._build_hand_result` — the function
    that the existing modes use — that produces the full form. No
    model, no `torch`: both seats call/check.
    """
    engine = Engine(seed=11)
    engine.start_new_hand()
    while engine.to_act is not None:
        seat = engine.to_act
        legal = engine.legal_actions(seat)
        engine.apply_action("c" if "c" in legal else "x")

    assert engine.is_hand_over
    assert engine.went_to_showdown, (
        "this hand did not go to showdown: the test would not prove "
        "the case that matters — adjust the seed"
    )
    full = _build_hand_result(engine, hero_seat=0)
    for seat in SEATS:
        other = 1 - seat
        other_cards = engine.cpn_view(other)[6:8]
        assert len(other_cards) == 2 and all(c not in engine.board for c in other_cards)
        payload = to_json(
            seal_hand_result(
                full, seat=seat, session_score_bb=engine.session_score_bb[seat]
            )
        )
        for card in other_cards:
            assert card not in payload, (
                f"real showdown: card {card} of seat {other} leaked "
                f"to seat {seat} — {payload}"
            )
        # The public result of the showdown, for its part, is indeed transmitted.
        assert '"went_to_showdown":true' in payload


# ══════════════════════════════════════════════════════════════════════════
# (c) The UNSEALED form is intact — the three existing modes live on it
# ══════════════════════════════════════════════════════════════════════════


def test_the_unsealed_form_still_exposes_both_hands() -> None:
    """`HandResult` has not moved: it is what `LiveGame`,
    `SpectatorGame` and the self-check publish, and what `tests/test_ui_e2e.py` reads.
    """
    full = build_showdown_result()
    payload = to_json(full)
    for cards in HOLE_CARDS:
        for card in cards:
            assert card in payload
    rebuilt = json.loads(payload)
    assert rebuilt["event"] == EVENT_HAND_RESULT
    assert rebuilt["hole_cards"] == HOLE_CARDS  # still indexed by seat
    assert len(rebuilt["cpn_lines"]) == 2  # still BOTH views


def test_adding_the_sealed_type_did_not_touch_the_existing_vocabulary() -> None:
    assert EVENT_TABLE_STATE == "table_state"
    assert EVENT_BRAIN_SNAPSHOT == "brain_snapshot"
    assert EVENT_HAND_RESULT == "hand_result"
    assert EVENT_TYPES >= {EVENT_TABLE_STATE, EVENT_BRAIN_SNAPSHOT, EVENT_HAND_RESULT}


def test_protocol_version_does_not_move() -> None:
    """The decision on `PROTOCOL_VERSION`, guarded by a test.

    The sealing is **additive** — one more dataclass and one more `event`, no
    existing field changed or removed — so nothing that a consumer
    can see today has changed. The full rationale (and what would have
    forced a bump: the `sealed: bool` with elided fields, rejected) is in the §
    "`PROTOCOL_VERSION` stays at 1" of the contract's docstring.

    This test does not forbid a future bump: it forces it to be decided. The day
    it goes red, an existing field has changed — and that paragraph must then be
    re-read before the number is updated.
    """
    assert PROTOCOL_VERSION == 1
    sealed = seal_hand_result(build_showdown_result(), seat=0, session_score_bb=0.0)
    assert sealed.protocol_version == PROTOCOL_VERSION
    assert build_showdown_result().protocol_version == PROTOCOL_VERSION


# ══════════════════════════════════════════════════════════════════════════
# (d) `seal_hand_result` refuses rather than guess
# ══════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("seat", [2, -1, None, "0", 1.5])
def test_a_seat_outside_the_table_is_refused(seat: object) -> None:
    """Closed vocabulary: never a silent cast or fallback. A guessed seat, here,
    would be the other's hand sent to the wrong
    recipient."""
    with pytest.raises(ValueError, match="seat must be"):
        seal_hand_result(build_showdown_result(), seat=seat, session_score_bb=0.0)  # type: ignore[arg-type]


def test_a_malformed_full_form_is_refused() -> None:
    full = build_showdown_result()
    full.hole_cards = [["Kc", "Kd"]]  # a single hand: form not understood
    with pytest.raises(ValueError, match="malformed"):
        seal_hand_result(full, seat=0, session_score_bb=0.0)


def test_the_session_score_is_mandatory_and_named() -> None:
    """The only non-symmetric field of `HandResult`: taking it over as it is
    would serve seat 1 the score of seat 0 as soon as the same end of hand is
    sealed twice (the natural gesture on the server side). Made mandatory, it
    can no longer be inherited by mistake."""
    signature = inspect.signature(seal_hand_result)
    param = signature.parameters["session_score_bb"]
    assert param.default is inspect.Parameter.empty, "a default would reopen the trap"
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    with pytest.raises(TypeError):
        seal_hand_result(build_showdown_result(), seat=0)  # type: ignore[call-arg]

    # And it is not taken from the full form: here the value passed
    # (-9.0) wins over that of the `HandResult` (-75.5).
    sealed = seal_hand_result(build_showdown_result(), seat=1, session_score_bb=-9.0)
    assert sealed.session_score_bb == -9.0


def test_the_sealed_lists_are_copied_never_shared() -> None:
    """A sealed object that aliased the lists of the full form
    would let a later mutation reopen the channel."""
    full = build_showdown_result()
    sealed = seal_hand_result(full, seat=0, session_score_bb=0.0)
    full.board.append("Kh")
    full.net_bb.append(999.0)
    full.hole_cards[0].append("Qs")
    assert sealed.board == BOARD
    assert sealed.net_bb == [63.0, -63.0]
    assert sealed.hero_cards == ["Kc", "Kd"]


# ══════════════════════════════════════════════════════════════════════════
# (e) `to_json` stays deterministic on the new form
# ══════════════════════════════════════════════════════════════════════════


def test_to_json_stays_deterministic_on_the_sealed_form() -> None:
    sealed = seal_hand_result(build_showdown_result(), seat=1, session_score_bb=-9.0)
    rendered = to_json(sealed)
    assert rendered == to_json(sealed)
    # A single line: the SSE frame `data: <payload>\n\n` cuts at
    # newlines, and the bootstrap is inlined in a `<script>`.
    assert "\n" not in rendered
    payload = json.loads(rendered)
    assert list(payload) == sorted(payload), "sort_keys=True: sorted keys"
    # Two equal instances render the SAME string: this is what will let
    # a test compare a payload byte for byte.
    twin = seal_hand_result(build_showdown_result(), seat=1, session_score_bb=-9.0)
    assert to_json(twin) == rendered


def test_the_sealed_json_carries_exactly_the_declared_fields() -> None:
    """A field added tomorrow to `SealedHandResult` without thought makes
    this test go red — that is the point: every extension of the sealed form is a
    decision, and every new field is a potential leak to be investigated.
    """
    sealed = seal_hand_result(build_showdown_result(), seat=0, session_score_bb=0.0)
    expected = {
        "board",
        "event",
        "hand_number",
        "hero_cards",
        "hero_cpn_line",
        "hero_seat",
        "net_bb",
        "protocol_version",
        "session_score_bb",
        "went_to_showdown",
        "winner_seat",
    }
    assert set(json.loads(to_json(sealed))) == expected
    assert {f for f in SealedHandResult.__dataclass_fields__} == expected


# ══════════════════════════════════════════════════════════════════════════
# (f) The written decisions are in the contract, and stay there
# ══════════════════════════════════════════════════════════════════════════


def test_the_contract_carries_the_routing_rule_and_the_seat_contract() -> None:
    """This test guards **prose**, not a behaviour — and that is deliberate.

    The server and the page are explicitly referred to these paragraphs to
    know what to implement: erasing them by accident while refactoring the
    docstring would leave them without an enforceable contract, with no
    behavioural test noticing (the contract is prose).
    """
    import pokerlm.table.protocol as contract

    doc = contract.__doc__ or ""
    # The routing rule, word for word.
    assert (
        "No event built for seat N must reach a subscriber of another"
        in doc.replace("\n> ", " ").replace("\n", " ")
    )
    # The HTTP contract of the driven seat.
    assert "`GET /seat/<n>`" in doc and "`POST /seat/<n>`" in doc
    assert "one token per seat" in doc.lower()
    # The token's status, written in black and white.
    assert "is NOT a security boundary" in doc
    assert "accidental" in doc
    # The `PROTOCOL_VERSION` decision, with its rationale.
    assert "PROTOCOL_VERSION` stays at 1" in doc
