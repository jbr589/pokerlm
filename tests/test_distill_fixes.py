"""Fix pass after the review of MR1: the share of the BB lost.

* `losses.breakdown` carries, next to `share_of_total` (share of the adversary's SIGNED net total), a
  `share_of_lost_bb` per cell and for `in_slice`: the BB lost by the cell (net < 0 hands only) over the BB lost
  by the adversary, `None` when the adversary has no losing hand (AMENDMENT-3: "share of the total BB lost").
"""

from __future__ import annotations

import pytest

from pokerlm.distill import losses


# ──────────────────────────────────────────────────────────────────────────────────────────────────
# share_of_lost_bb
# ──────────────────────────────────────────────────────────────────────────────────────────────────


def _row(model, seed, orientation, actions):
    """A journal line in the format of the league witnesses; the logged net BB come from the engine."""
    from pokerlm.table.engine import Engine

    engine = Engine(seed=seed)
    engine.start_new_hand()
    for seat, token in actions:
        assert engine.to_act == seat, (seat, token)
        assert engine.apply_action(token).token == token
    assert engine.is_hand_over
    net = engine.net_bb
    return {
        "abort_reason": None,
        "actions": [list(a) for a in actions],
        "idempotency_key": f"{model}|{seed}|{orientation}",
        "model": model,
        "net_bb_llm_seat0": net[0],
        "net_bb_llm_seat1": net[1],
        "opponent": "pokerlm",
        "orientation": orientation,
        "seed": seed,
        "status": "ok",
    }


# net BB of the reference worked out by hand (same hands as the AMENDMENT-3 judge)
def _a1():  # +0.5, preflop|none
    return _row("bot-a", 60001, "direct", [[0, "f"]])


def _a3():  # -33, showdown|r_30x
    return _row(
        "bot-a", 60000, "direct",
        [[0, "r_3x"], [1, "c"], [1, "x"], [0, "x"], [1, "x"], [0, "x"], [1, "b_10x"], [0, "r_30x"], [1, "c"]],
    )


def _a4():  # -9.5, turn|r_7.5x
    return _row(
        "bot-a", 60005, "direct", [[0, "r_7.5x"], [1, "c"], [1, "b_2x"], [0, "c"], [1, "x"], [0, "b_2x"], [1, "f"]]
    )


def _a5():  # -10, flop|r_10x
    return _row("bot-a", 60006, "direct", [[0, "r_10x"], [1, "c"], [1, "x"], [0, "b_5x"], [1, "f"]])


def _b1():  # +10, in the slice
    return _row("bot-b", 60002, "direct", [[0, "r_10x"], [1, "c"], [1, "x"], [0, "x"], [1, "b_5x"], [0, "f"]])


def _b2():  # -40, in the slice
    return _row("bot-b", 60003, "mirror", [[0, "r_40x"], [1, "c"], [1, "x"], [0, "x"], [1, "b_5x"], [0, "f"]])


def _b3():  # -42, pot 84: out of the slice
    return _row(
        "bot-b", 60004, "direct", [[0, "r_40x"], [1, "c"], [1, "b_2x"], [0, "c"], [1, "x"], [0, "b_5x"], [1, "f"]]
    )


def _b4():  # -200
    return _row("bot-b", 60007, "direct", [[0, "a"], [1, "c"]])


def test_share_of_lost_bb_on_hand_built_records():
    """bot-a: nets +0.5, -33, -9.5, -10 (signed total -52, lost -52.5); bot-b: +10, -40, -42, -200 (signed
    -272, lost -282, in-slice hands +10 and -40). The gain of a cell never enters its share of the lost BB.
    Mutation: the share taken over the signed net (`share_of_total`), the winning hands counted as lost,
    a denominator over all the adversaries."""
    out = losses.breakdown([_a1(), _a3(), _a4(), _a5(), _b1(), _b2(), _b3(), _b4()])["adversaries"]
    a, b = out["bot-a"], out["bot-b"]
    assert a["total_net_bb"] == pytest.approx(-52.0)
    lost_a = {"preflop|none": 0.0, "showdown|r_30x": 33.0 / 52.5, "turn|r_7.5x": 9.5 / 52.5, "flop|r_10x": 10.0 / 52.5}
    assert set(a["cells"]) == set(lost_a)
    for key, expected in lost_a.items():
        assert a["cells"][key]["share_of_lost_bb"] == pytest.approx(expected), key
        assert a["cells"][key]["share_of_total"] == pytest.approx(a["cells"][key]["sum_net_bb"] / -52.0), key
    assert sum(c["share_of_lost_bb"] for c in a["cells"].values()) == pytest.approx(1.0)
    assert a["in_slice"]["share_of_lost_bb"] == pytest.approx(0.0)  # no in-slice hand loses
    lost_b = {"turn|r_10x": 0.0, "turn|b_5x": 40.0 / 282.0, "turn|r_40x": 42.0 / 282.0, "showdown|a": 200.0 / 282.0}
    for key, expected in lost_b.items():
        assert b["cells"][key]["share_of_lost_bb"] == pytest.approx(expected), key
    assert sum(c["share_of_lost_bb"] for c in b["cells"].values()) == pytest.approx(1.0)
    # in slice: net +10 and -40 -> signed -30/-272, lost -40/-282 (the +10 does not offset the loss)
    assert b["in_slice"]["share_of_total"] == pytest.approx(-30.0 / -272.0)
    assert b["in_slice"]["share_of_lost_bb"] == pytest.approx(40.0 / 282.0)


def _facts(monkeypatch, facts):
    """Feeds `breakdown` with hand-built replay facts (no engine): isolates the arithmetic of the shares."""
    monkeypatch.setattr(losses, "_check_seed", lambda record: None)
    monkeypatch.setattr(losses, "replay", lambda record: record)
    return [
        {"adversary": m, "net_bb": net, "street": street, "faced": faced, "in_slice": in_slice}
        for m, street, faced, net, in_slice in facts
    ]


def test_a_mixed_cell_counts_only_its_losing_hands(monkeypatch):
    """One cell holds +30 and -10, another -20: signed total 0 (share_of_total null), lost total -30; the
    mixed cell has lost 10/30, not (30-10)/30. Mutation: cell share computed over its signed sum."""
    records = _facts(
        monkeypatch,
        [
            ("m", "flop", "r_5x", +30.0, True),
            ("m", "flop", "r_5x", -10.0, False),
            ("m", "river", "b_2x", -20.0, True),
        ],
    )
    adv = losses.breakdown(records)["adversaries"]["m"]
    assert adv["total_net_bb"] == pytest.approx(0.0)
    assert adv["cells"]["flop|r_5x"]["share_of_total"] is None
    assert adv["cells"]["flop|r_5x"]["share_of_lost_bb"] == pytest.approx(10.0 / 30.0)
    assert adv["cells"]["river|b_2x"]["share_of_lost_bb"] == pytest.approx(20.0 / 30.0)
    assert adv["in_slice"]["sum_net_bb"] == pytest.approx(10.0)
    assert adv["in_slice"]["share_of_lost_bb"] == pytest.approx(20.0 / 30.0)


def test_share_of_lost_bb_is_null_without_a_losing_hand(monkeypatch):
    """No hand with a negative net (wins and zeros only): null in every cell and in the slice, never 0/0."""
    records = _facts(
        monkeypatch,
        [("m", "flop", "r_5x", +3.0, True), ("m", "river", "none", 0.0, False)],
    )
    adv = losses.breakdown(records)["adversaries"]["m"]
    assert all(c["share_of_lost_bb"] is None for c in adv["cells"].values())
    assert adv["in_slice"]["share_of_lost_bb"] is None


def test_share_of_lost_bb_denominator_is_per_adversary(monkeypatch):
    records = _facts(
        monkeypatch,
        [("m1", "flop", "r_5x", -10.0, False), ("m2", "flop", "r_5x", -30.0, False)],
    )
    out = losses.breakdown(records)["adversaries"]
    assert out["m1"]["cells"]["flop|r_5x"]["share_of_lost_bb"] == pytest.approx(1.0)
    assert out["m2"]["cells"]["flop|r_5x"]["share_of_lost_bb"] == pytest.approx(1.0)
