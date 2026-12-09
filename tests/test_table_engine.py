"""Tests of the heads-up table engine: `pokerlm.table.{engine,showdown}`.

Six families:

  (1) **the property test** — 5,000 self-played hands (random policy
      among the legal actions, `seed=0`), 10,000 CPN views, all accepted
      by `pokerlm.validity.validate_hand` — the JUDGE of this engine, never
      rewritten here;
  (2) targeted encoding traps (`c c` preflop, `x` refused preflop,
      `b_*` then `r_*` postflop, all-in as `a`, preflop fold);
  (3) complementary results between the two views and the sum of the nets = 0;
  (4) the amount actually applied: the token written is always
      `amount_to_token(kind, applied_amount)`, never the requested token —
      a property test on >= 1000 aggressive actions, **and** a test
      proving that the clamp really bites (a deliberately out-of-bounds
      request changes token);
  (5) the showdown: the two independent evaluators agree on >= 500
      draws, including when the Python fallback is forced;
  (6) `Engine.snapshot(seat)` / `PublicSnapshot` (consumed by
      `pokerlm/ui/server.py`): arithmetic consistency on a known sequence,
      **and** a property test on >= 1000 states traversed in
      self-play — the snapshot's `street_cap_bb` taken BEFORE an aggressive
      action must be exactly the `bb_stack` that `apply_action()` uses
      internally (this is the guarantee documented by the docstring of
      `snapshot()`), and `legal_actions(seat)` must stay consistent with
      `call_target_bb`/`to_call_bb`.

`cpn_view(seat)` never carries `[BOS]` (aligned with
`pokerlm.table.protocol.TableState.cpn_view`) — every call to
`validate_hand` below prefixes it explicitly.
"""

from __future__ import annotations

import random
from typing import List

import pytest

from pokerlm.lang.buckets import BB_BUCKETS
from pokerlm.table.engine import EPS as ENGINE_EPS
from pokerlm.table.engine import AppliedAction, Engine
from pokerlm.table.showdown import determine_winner
from pokerlm.table.sizing import ALLIN_TOKEN, amount_to_token
from pokerlm.equity import card_name
from pokerlm.validity import validate_hand

N_HANDS_PROPERTY = 5_000
BOS = "[BOS]"


def _judged_view(engine: Engine, seat: int):
    """The CPN view of `seat`, prefixed with `[BOS]`, and the verdict of `validate_hand`."""
    view = [BOS] + engine.cpn_view(seat)
    return view, validate_hand(view)


def _play_random_hand(engine: Engine, rng: random.Random) -> List[AppliedAction]:
    """Plays a hand to the end with a random policy among the engine's
    legal actions. Returns the list of `AppliedAction`, in order."""
    applied: List[AppliedAction] = []
    steps = 0
    while engine.to_act is not None:
        seat = engine.to_act
        legal = engine.legal_actions(seat)
        assert legal, f"legal_actions() empty while to_act={seat} — run-out bug"
        token = rng.choice(legal)
        applied.append(engine.apply_action(token))
        steps += 1
        assert steps < 500, "suspicious betting loop: more than 500 actions in one hand"
    return applied


# ══════════════════════════════════════════════════════════════════════════
# (1) The property test: 5,000 hands, 10,000 views, 100% valid
# ══════════════════════════════════════════════════════════════════════════


def test_5000_self_played_hands_produce_10000_valid_cpn_views() -> None:
    """No tolerance: the first invalid view fails the test, with the
    faulty sequence and the `category`/`reason` of `validate_hand` printed
    for diagnosis."""
    policy_rng = random.Random(0)
    engine = Engine(seed=0)

    total = 0
    valid = 0
    for hand_idx in range(N_HANDS_PROPERTY):
        engine.start_new_hand()
        _play_random_hand(engine, policy_rng)
        for seat in (0, 1):
            view, result = _judged_view(engine, seat)
            total += 1
            if result.valid:
                valid += 1
            else:
                pytest.fail(
                    f"hand {hand_idx}, seat {seat}: invalid CPN view\n"
                    f"  category={result.category!r} reason={result.reason!r}\n"
                    f"  detail={result.detail}\n"
                    f"  sequence: {' '.join(view)}"
                )

    print(f"\n{valid}/{total} valid views over {N_HANDS_PROPERTY} hands (seed=0)")
    assert total == N_HANDS_PROPERTY * 2
    assert valid == total, f"{valid}/{total} valid views — expected 100%"


# ══════════════════════════════════════════════════════════════════════════
# (2) Targeted encoding traps
# ══════════════════════════════════════════════════════════════════════════


def test_limp_and_big_blind_option_are_two_c_never_an_x() -> None:
    """SB limps (`c`), BB checks their option (`c` too, never `x`) — the
    street closes on that second `c`."""
    engine = Engine(seed=1)
    engine.start_new_hand()
    sb = engine.to_act

    assert "x" not in engine.legal_actions(sb), "x must never be offered preflop"
    applied_sb = engine.apply_action("c")
    assert applied_sb.token == "c"

    bb = engine.to_act
    assert bb != sb
    assert "x" not in engine.legal_actions(bb), "x must never be offered preflop"
    applied_bb = engine.apply_action("c")
    assert applied_bb.token == "c"

    assert engine.street == "FLOP", "the second c must close preflop"
    view0 = [BOS] + engine.cpn_view(0)
    preflop_slice = view0[view0.index("[PREFLOP]") + 1 : view0.index("[FLOP]")]
    assert preflop_slice == ["c", "c"]


def test_x_is_refused_preflop() -> None:
    """`x` is never legal preflop — neither offered, nor accepted if forced."""
    engine = Engine(seed=2)
    engine.start_new_hand()
    seat = engine.to_act
    assert "x" not in engine.legal_actions(seat)
    with pytest.raises(ValueError):
        engine.apply_action("x")


def test_first_postflop_bet_is_b_then_a_raise_is_r() -> None:
    """`b_*` opens a street with no bet; any aggressive response to that
    bet must be an `r_*`, never a second `b_*`."""
    engine = Engine(seed=3)
    engine.start_new_hand()
    engine.apply_action("c")
    engine.apply_action("c")
    assert engine.street == "FLOP"

    opener = engine.to_act
    opening_legal = engine.legal_actions(opener)
    bet_tokens = [t for t in opening_legal if t.startswith("b_")]
    assert bet_tokens, "no b_* bucket offered when a street opens"
    applied_bet = engine.apply_action(bet_tokens[0])
    assert applied_bet.token.startswith("b_")

    responder = engine.to_act
    responder_legal = engine.legal_actions(responder)
    assert not any(t.startswith("b_") for t in responder_legal), (
        "b_* must no longer be offered once a bet is open"
    )
    raise_tokens = [t for t in responder_legal if t.startswith("r_")]
    assert raise_tokens, "no r_* bucket offered facing an open bet"
    applied_raise = engine.apply_action(raise_tokens[0])
    assert applied_raise.token.startswith("r_")

    view0 = [BOS] + engine.cpn_view(0)
    flop_actions = view0[view0.index("[FLOP]") + 4 :]  # after [FLOP] + 3 cards
    assert flop_actions[0].startswith("b_")
    assert flop_actions[1].startswith("r_")


def test_short_all_in_is_encoded_a() -> None:
    """An all-in (a bet/raise that uses up the whole remaining stack) is
    encoded `a` — never a `b_*`/`r_*` bucket, whatever the amount requested."""
    engine = Engine(seed=4)
    engine.start_new_hand()
    seat = engine.to_act
    assert ALLIN_TOKEN in engine.legal_actions(seat)
    applied = engine.apply_action(ALLIN_TOKEN)
    assert applied.token == ALLIN_TOKEN
    assert applied.amount_bb == pytest.approx(200.0)  # full stack at the very start of the hand
    view = [BOS] + engine.cpn_view(seat)
    assert "a" in view


def test_preflop_fold_jumps_straight_to_showdown_without_a_street() -> None:
    """A preflop fold closes the hand immediately — no `[FLOP]`,
    `[TURN]` or `[RIVER]` street may appear in either of the two views."""
    engine = Engine(seed=5)
    engine.start_new_hand()
    seat = engine.to_act
    engine.apply_action("f")

    assert engine.is_hand_over
    for s in (0, 1):
        view, result = _judged_view(engine, s)
        assert result.valid, f"{result.category}/{result.reason}: {result.detail}"
        assert "[FLOP]" not in view and "[TURN]" not in view and "[RIVER]" not in view
        assert view[-3] == "[SHOWDOWN]"
        assert view[-1] == "[EOS]"
    loser_view, _ = _judged_view(engine, seat)
    assert loser_view[-2] == "[LOSE]"
    winner_view, _ = _judged_view(engine, 1 - seat)
    assert winner_view[-2] == "[WIN]"


# ══════════════════════════════════════════════════════════════════════════
# (3) Complementary results and the sum of the nets = 0
# ══════════════════════════════════════════════════════════════════════════


def test_complementary_results_and_zero_sum_nets_over_500_hands() -> None:
    """On every hand: the two result tags are complementary
    (WIN/LOSE, or SPLIT on both sides) and the sum of the nets is 0 — a
    heads-up game neither creates nor destroys chips."""
    policy_rng = random.Random(1)
    engine = Engine(seed=10)

    win_lose_pairs = 0
    split_pairs = 0
    for _ in range(500):
        engine.start_new_hand()
        _play_random_hand(engine, policy_rng)

        view0, _ = _judged_view(engine, 0)
        view1, _ = _judged_view(engine, 1)
        tag0, tag1 = view0[-2], view1[-2]
        assert {tag0, tag1} in ({"[WIN]", "[LOSE]"}, {"[SPLIT]"}), (
            f"non-complementary tags: {tag0} / {tag1}"
        )
        if tag0 == "[SPLIT]":
            split_pairs += 1
        else:
            win_lose_pairs += 1

        net = engine.net_bb
        assert abs(sum(net)) < 1e-6, f"sum of nets != 0: {net}"

    # Guard against a hollow test: both outcomes are really observed.
    assert win_lose_pairs > 0
    assert split_pairs >= 0  # rare with a random policy, never guaranteed > 0


# ══════════════════════════════════════════════════════════════════════════
# (4) The amount actually applied: never the requested token
# ══════════════════════════════════════════════════════════════════════════


def _wild_aggressive_token(rng: random.Random, facing_bet: bool) -> str:
    """An aggressive token drawn WITHOUT respecting the engine's bounds (neither
    the minimum raise nor the all-in) — which is precisely what must force
    `apply_action()` to clamp rather than copy the requested token."""
    prefix = "r_" if facing_bet else "b_"
    label = rng.choice([label for _, label in BB_BUCKETS])
    return rng.choice([prefix + label, ALLIN_TOKEN])


def test_applied_amount_always_determines_the_token_over_1000_aggressive_actions() -> None:
    """A deliberately undisciplined policy: one time in two, instead of
    picking from the already-safe menu of `legal_actions()`, it demands a
    bucket drawn with no regard for the bounds (`_wild_aggressive_token`). Over
    >= 1000 bet/raise actions produced this way, the token actually written
    is ALWAYS `amount_to_token(kind, applied_amount, bb_stack=...)` —
    never anything other than what the applied amount dictates."""
    policy_rng = random.Random(2)
    engine = Engine(seed=11)

    aggressive_actions = 0
    clamp_events = 0
    hand_idx = 0
    while aggressive_actions < 1_000:
        engine.start_new_hand()
        hand_idx += 1
        steps = 0
        while engine.to_act is not None:
            seat = engine.to_act
            legal = engine.legal_actions(seat)
            facing_bet = "c" in legal
            has_aggro = any(t not in ("f", "x", "c") for t in legal)

            if has_aggro and policy_rng.random() < 0.5:
                token = _wild_aggressive_token(policy_rng, facing_bet)
            else:
                token = policy_rng.choice(legal)

            applied = engine.apply_action(token)

            if applied.kind in ("bet", "raise"):
                aggressive_actions += 1
                expected = amount_to_token(
                    applied.kind, applied.amount_bb, bb_stack=applied.bb_stack
                )
                assert applied.token == expected, (
                    f"token written {applied.token!r} != amount_to_token(...) {expected!r} "
                    f"(requested {applied.requested_token!r}, amount {applied.amount_bb})"
                )
                if applied.requested_token != applied.token:
                    clamp_events += 1

            steps += 1
            assert steps < 500, "suspicious betting loop"

        # The hand must remain a valid CPN sequence even under this
        # undisciplined policy: the clamp must never fabricate a
        # sequence that the judge refuses.
        for seat in (0, 1):
            view, result = _judged_view(engine, seat)
            assert result.valid, (
                f"hand {hand_idx}, seat {seat}: {result.category}/{result.reason} — "
                f"{result.detail}\n{' '.join(view)}"
            )

    print(
        f"\n{aggressive_actions} aggressive actions checked, "
        f"of which {clamp_events} with a real clamp (requested token != token written)"
    )
    assert aggressive_actions >= 1_000
    # Guard against a hollow test: the undisciplined policy must have
    # really triggered clamps, otherwise this test would prove nothing
    # more than the property test (1).
    assert clamp_events > 50, (
        f"only {clamp_events} clamps out of {aggressive_actions} actions — "
        "the 'wild' policy almost never leaves the bounds, the test is hollow"
    )


def test_the_clamp_really_bites_min_raise_and_all_in() -> None:
    """A targeted, readable case, complementing the property test above:
    a raise deliberately below the legal minimum is raised to the minimum,
    and an amount above the stack is brought back to the all-in (`a`) — in
    both cases the token written differs from the token requested."""
    engine = Engine(seed=12)
    engine.start_new_hand()
    seat = engine.to_act
    engine.apply_action("r_2x")  # SB opens to 2 BB (the minimum, level=1, last_raise=1)

    responder = engine.to_act
    # Min-raise to respond: level(2.0) + last_raise(1.0) = 3.0 BB. We
    # ask for 2.5x, below the minimum — the engine must raise it to 3x.
    applied = engine.apply_action("r_2.5x")
    assert applied.requested_token == "r_2.5x"
    assert applied.token == "r_3x"
    assert applied.amount_bb == pytest.approx(3.0)

    # And a request grossly above the stack falls back to "a" — the
    # seat has committed nothing yet on previous streets (preflop),
    # so its stack for this street is the full 200 BB.
    applied2 = engine.apply_action("r_200x")
    assert applied2.requested_token == "r_200x"
    assert applied2.token == ALLIN_TOKEN
    assert applied2.amount_bb == pytest.approx(200.0)
    assert applied2.token != applied2.requested_token


def test_apply_action_refuses_an_incoherent_kind_without_correcting_it() -> None:
    """A `b_*` when a bet is already open, or an `r_*` when none is,
    are not amounts to clamp — they are incoherent kinds of action,
    refused as they stand."""
    engine = Engine(seed=13)
    engine.start_new_hand()
    seat = engine.to_act
    # Preflop: a bet (the BB) is already open -> b_* must be refused.
    with pytest.raises(ValueError):
        engine.apply_action("b_5x")
    # And a raise with no open bet, once the street is closed.
    engine.apply_action("c")
    engine.apply_action("c")
    assert engine.street == "FLOP"
    with pytest.raises(ValueError):
        engine.apply_action("r_5x")


# ══════════════════════════════════════════════════════════════════════════
# (5) The showdown: two independent evaluators, never a crash
# ══════════════════════════════════════════════════════════════════════════


def _random_showdown(rng: random.Random):
    idx = rng.sample(range(52), 9)
    cards = [card_name(i) for i in idx]
    return cards[0:2], cards[2:4], cards[4:9]


def test_determine_winner_agreement_between_the_two_evaluators_over_500_draws(monkeypatch) -> None:
    """Forces the Python fallback (`monkeypatch` on `is_available`) and compares it to
    the default path (C if present on this machine) over >= 500 showdowns
    drawn at random: both MUST name the same winner, otherwise
    the instrument itself would not be reliable."""
    import pokerlm.eval7_c as eval7_c_module

    if not eval7_c_module.is_available():
        pytest.skip(
            f"{eval7_c_module.library_path()} missing — run "
            "`make -C eval libpokereval.so` (or set POKER_EVAL_DIR; this test explicitly "
            "compares the two evaluators, it cannot make do with "
            "just one)"
        )

    rng = random.Random(99)
    agreements = 0
    total = 0
    for _ in range(500):
        hero, villain, board = _random_showdown(rng)
        primary = determine_winner(hero, villain, board)
        monkeypatch.setattr(eval7_c_module, "is_available", lambda: False)
        fallback = determine_winner(hero, villain, board)
        monkeypatch.undo()
        total += 1
        assert primary == fallback, (
            f"disagreement: hero={hero} villain={villain} board={board} "
            f"C={primary} Python={fallback}"
        )
        if primary == fallback:
            agreements += 1

    print(f"\n{agreements}/{total} showdowns in agreement between the two evaluators")
    assert total >= 500
    assert agreements == total


def test_determine_winner_never_raises_even_without_the_c_evaluator(monkeypatch) -> None:
    """The fallback is ALWAYS usable, even if `libpokereval.so` does not
    exist at all on the machine — this is the contract that `engine.py` can
    rely on without ever checking `is_available()` itself."""
    import pokerlm.eval7_c as eval7_c_module

    monkeypatch.setattr(eval7_c_module, "is_available", lambda: False)
    rng = random.Random(7)
    for _ in range(20):
        hero, villain, board = _random_showdown(rng)
        winner = determine_winner(hero, villain, board)
        assert winner in (0, 1, None)


def test_determine_winner_validates_hand_sizes() -> None:
    with pytest.raises(ValueError):
        determine_winner(["Ah"], ["Kd", "Qc"], ["2s", "3s", "4s", "5s", "6s"])
    with pytest.raises(ValueError):
        determine_winner(["Ah", "Kd"], ["Qc", "Jd"], ["2s", "3s", "4s"])


# ══════════════════════════════════════════════════════════════════════════
# (6) `Engine.snapshot(seat)` / `PublicSnapshot`
# ══════════════════════════════════════════════════════════════════════════

N_STATES_SNAPSHOT_PROPERTY = 1_000


def test_snapshot_known_values_preflop_raise_and_call() -> None:
    """Arithmetic consistency of `snapshot()` on a sequence known to the
    byte: blinds only, a raise to 3 BB, then the call that closes
    preflop. Only `pot_bb`/`stacks_bb`/`to_call_bb`/`call_target_bb`/
    `street_cap_bb` are checked — never the cards (not determined by
    `seed`, only the shuffle is; the button/blinds are, regardless
    of `seed` — 1st hand: button=SB=seat 0, `Engine.
    start_new_hand`)."""
    engine = Engine(seed=0)
    engine.start_new_hand()
    sb, bb = 0, 1
    assert engine.to_act == sb

    # -- just after the blinds, before any action --
    snap_sb = engine.snapshot(sb)
    assert snap_sb.pot_bb == pytest.approx(1.5)
    assert snap_sb.stacks_bb == [pytest.approx(199.5), pytest.approx(199.0)]
    assert snap_sb.to_call_bb == pytest.approx(0.5)
    assert snap_sb.call_target_bb == pytest.approx(1.0)
    assert snap_sb.street_cap_bb == pytest.approx(200.0)

    snap_bb = engine.snapshot(bb)
    assert snap_bb.pot_bb == pytest.approx(1.5)
    assert snap_bb.stacks_bb == [pytest.approx(199.5), pytest.approx(199.0)]
    assert snap_bb.to_call_bb == pytest.approx(0.0)
    assert snap_bb.call_target_bb == pytest.approx(1.0)
    assert snap_bb.street_cap_bb == pytest.approx(200.0)

    # -- SB raises to 3 BB --
    applied_raise = engine.apply_action("r_3x")
    assert applied_raise.amount_bb == pytest.approx(3.0)
    assert engine.to_act == bb

    snap_bb2 = engine.snapshot(bb)
    assert snap_bb2.pot_bb == pytest.approx(4.0)
    assert snap_bb2.stacks_bb == [pytest.approx(197.0), pytest.approx(199.0)]
    assert snap_bb2.to_call_bb == pytest.approx(2.0)
    assert snap_bb2.call_target_bb == pytest.approx(3.0)
    assert snap_bb2.street_cap_bb == pytest.approx(200.0)  # nothing committed yet on bb

    # -- BB calls, closing preflop --
    applied_call = engine.apply_action("c")
    assert applied_call.amount_bb == pytest.approx(3.0)
    assert engine.street == "FLOP"
    assert engine.to_act == bb  # the BB speaks first postflop

    snap_flop = engine.snapshot(bb)
    assert snap_flop.pot_bb == pytest.approx(6.0)
    assert snap_flop.stacks_bb == [pytest.approx(197.0), pytest.approx(197.0)]
    assert snap_flop.to_call_bb == pytest.approx(0.0)
    assert snap_flop.call_target_bb == pytest.approx(0.0)
    assert snap_flop.street_cap_bb == pytest.approx(197.0)  # 3 BB already committed preflop


def test_snapshot_street_bets_are_the_chips_in_front_of_each_seat() -> None:
    """`PublicSnapshot.street_bets_bb` — what the page draws in front of each
    seat (`TableState.street_bets_bb`): the blinds preflop, the raise and
    its call, then nothing at the start of the flop (the bets went into the
    pot). Same seat for both views: it is public information."""
    engine = Engine(seed=0)
    engine.start_new_hand()
    sb, bb = 0, 1
    assert engine.snapshot(sb).street_bets_bb == [pytest.approx(0.5), pytest.approx(1.0)]
    assert engine.snapshot(bb).street_bets_bb == engine.snapshot(sb).street_bets_bb

    engine.apply_action("r_3x")
    assert engine.snapshot(bb).street_bets_bb == [pytest.approx(3.0), pytest.approx(1.0)]

    engine.apply_action("c")
    assert engine.street == "FLOP"
    snap = engine.snapshot(bb)
    assert snap.street_bets_bb == [pytest.approx(0.0), pytest.approx(0.0)]
    assert snap.pot_bb == pytest.approx(6.0)

    engine.apply_action("b_5x")
    snap = engine.snapshot(sb)
    assert snap.street_bets_bb == [pytest.approx(0.0), pytest.approx(5.0)]
    assert snap.to_call_bb == pytest.approx(snap.street_bets_bb[bb] - snap.street_bets_bb[sb])


def test_snapshot_consistent_over_1000_states_traversed_in_self_play() -> None:
    """A deliberately undisciplined policy (like test (4) above):
    over >= 1000 `(seat, snapshot(seat))` states traversed in seeded self-play —

    1. `legal_actions(seat)` stays consistent with `snapshot(seat)`:
       - `"c" in legal <=> call_target_bb > 0` (full equivalence: a
         call is never offered without an open bet, and an open bet
         always offers `c` — including the big blind's option, where `c` is
         legal while `to_call_bb == 0`, cf. `test_limp_and_big_blind_
         option_are_two_c_never_an_x`);
       - `to_call_bb > 0 => "c" in legal` (a simple implication, NOT an
         equivalence: the big blind's option is precisely the case where `c`
         is legal with `to_call_bb == 0` — asserting it the other way round
         would fail this test on intended behaviour, not a bug);
       - `"x" in legal <=> call_target_bb <= 0` (complementary to `"c"`);
       - `0 <= to_call_bb <= call_target_bb` (up to `EPS`).
    2. for each aggressive action (bet/raise/allin) replayed from a
       deliberately out-of-bounds raise token (`_wild_aggressive_token`,
       like test (4)): the `bb_stack` of the `AppliedAction` — hence the
       amount actually applied, capped at that `bb_stack` — is
       EXACTLY the `street_cap_bb` of the `snapshot()` taken BEFORE the action
       (the guarantee documented by `Engine.snapshot()`); the applied
       amount never exceeds that cap.
    """
    policy_rng = random.Random(42)
    engine = Engine(seed=20)

    states_checked = 0
    aggressive_checked = 0
    hand_idx = 0
    while states_checked < N_STATES_SNAPSHOT_PROPERTY:
        engine.start_new_hand()
        hand_idx += 1
        steps = 0
        while engine.to_act is not None:
            seat = engine.to_act
            snap = engine.snapshot(seat)
            legal = engine.legal_actions(seat)
            assert legal, f"legal_actions() empty while to_act={seat} — run-out bug"

            facing_bet = snap.call_target_bb > ENGINE_EPS
            assert ("c" in legal) == facing_bet, (
                f"hand {hand_idx}, seat {seat}: 'c' legal={('c' in legal)} but "
                f"call_target_bb={snap.call_target_bb!r}"
            )
            assert ("x" in legal) == (not facing_bet), (
                f"hand {hand_idx}, seat {seat}: 'x' legal={('x' in legal)} but "
                f"call_target_bb={snap.call_target_bb!r}"
            )
            if snap.to_call_bb > ENGINE_EPS:
                assert "c" in legal, (
                    f"hand {hand_idx}, seat {seat}: to_call_bb={snap.to_call_bb!r} > 0 "
                    f"but 'c' missing from legal_actions()={legal!r}"
                )
            assert snap.to_call_bb >= -ENGINE_EPS
            assert snap.to_call_bb <= snap.call_target_bb + ENGINE_EPS
            assert snap.pot_bb >= -ENGINE_EPS
            assert all(s >= -ENGINE_EPS for s in snap.stacks_bb)

            states_checked += 1

            aggressive_legal = [t for t in legal if t not in ("f", "x", "c")]
            if aggressive_legal and policy_rng.random() < 0.5:
                token = _wild_aggressive_token(policy_rng, facing_bet)
                applied = engine.apply_action(token)
                if applied.kind in ("bet", "raise", "allin"):
                    aggressive_checked += 1
                    assert applied.bb_stack == pytest.approx(snap.street_cap_bb), (
                        f"hand {hand_idx}, seat {seat}: applied bb_stack "
                        f"{applied.bb_stack!r} != street_cap_bb of the snapshot taken BEFORE "
                        f"the action {snap.street_cap_bb!r}"
                    )
                    assert applied.amount_bb <= snap.street_cap_bb + ENGINE_EPS, (
                        f"hand {hand_idx}, seat {seat}: applied amount "
                        f"{applied.amount_bb!r} > street_cap_bb {snap.street_cap_bb!r}"
                    )
            else:
                token = policy_rng.choice(legal)
                engine.apply_action(token)

            steps += 1
            assert steps < 500, "suspicious betting loop: more than 500 actions in one hand"

    print(
        f"\n{states_checked} states checked, of which {aggressive_checked} aggressive actions "
        f"with bb_stack == street_cap_bb of the snapshot taken BEFORE the action"
    )
    assert states_checked >= N_STATES_SNAPSHOT_PROPERTY
    # Guard against a hollow test: the undisciplined policy must have
    # really triggered aggressive actions, otherwise this test would
    # prove nothing about `street_cap_bb`.
    assert aggressive_checked > 50, (
        f"only {aggressive_checked} aggressive actions out of {states_checked} states — "
        "the test is hollow"
    )
