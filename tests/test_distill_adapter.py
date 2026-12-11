"""Tests of the solver adapter (`pokerlm.distill.solver_io`) on a SYNTHETIC dump of the schema the console
solver writes: no solver is run, no real output is used.

The tiny tree below is the turn of line L3 (pot 60 BB, ceiling 170 BB, board Td 9d 8h 3s):

    OOP: check | bet 60       (check: IP: check | bet 60 ; bet 60 faced by IP: call | fold)
    after check, IP bets 60: OOP faces it (call | fold), a call closes the turn: two river cards are dealt
    ("Qc" blocks the combos that hold it, "2d" blocks none, "Td" is a board card the adapter must ignore).

Each test names the mutation of the implementation it must catch.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from pokerlm.distill import abstraction, prompts, solver_io
from pokerlm.distill.ranges import all_combos

BOARD = ["Td", "9d", "8h", "3s"]
IP_RANGE = {"AhKh": 1.0, "QcJc": 1.0}  # small blind, acts second
OOP_RANGE = {"AcKc": 1.0, "QcQd": 1.0}  # big blind, acts first


def _block(rows):
    return {"actions": None, "strategy": rows}


def _action_node(player, actions, strategy_rows, children):
    return {
        "actions": actions,
        "childrens": children,
        "node_type": "action_node",
        "player": player,
        "strategy": {"actions": actions, "strategy": strategy_rows},
    }


def _river_node(rows_oop):
    return _action_node(1, ["CHECK", "BET 6000.000000"], rows_oop, {})


def synthetic_tree():
    """The tiny tree as a Python object, in the key order of the solver (alphabetical)."""
    rows_river = {"AcKc": [0.5, 0.5], "QcQd": [0.5, 0.5]}
    chance = {
        "deal_number": 0,
        "node_type": "chance_node",
        "dealcards": {"Qc": _river_node(rows_river), "2d": _river_node(rows_river), "Td": _river_node(rows_river)},
    }
    facing = _action_node(
        1, ["CALL", "FOLD"], {"AcKc": [1.0, 0.0], "QcQd": [1.0, 0.0]}, {"CALL": chance}
    )
    ip = _action_node(
        0,
        ["CHECK", "BET 6000.000000"],
        {"AhKh": [0.5, 0.5], "QcJc": [0.5, 0.5]},
        {"BET 6000.000000": facing, "CHECK": {"deal_number": 0, "node_type": "chance_node"}},
    )
    return _action_node(
        1,
        ["CHECK", "BET 6000.000000"],
        {"AcKc": [1.0, 0.0], "QcQd": [1.0, 0.0]},
        {"CHECK": ip},
    )


def dump_text(tree) -> bytes:
    """Serialises with the solver's spelling: compact JSON, probabilities as arrays on one line."""
    return json.dumps(tree, separators=(",", ":")).encode("utf-8")


def adapted():
    root = solver_io.parse_dump_bytes(dump_text(synthetic_tree()))
    pair = solver_io.RangePair(IP_RANGE, OOP_RANGE)
    return solver_io.adapt(root, pot_bb=60.0, stack_bb=170.0, board=BOARD, pair=pair)


# ------------------------------------------------------------------------------------------ configuration


def test_config_text_scales_units_and_keeps_light_combos():
    """Mutation: a pot written in BB instead of hundredths, or a range not normalised to a maximum of 1, or
    a floor re-applied on the weights (a combo of weight 1e-3 x max must still be written)."""
    text = solver_io.config_text(
        pot_bb=60.0,
        stack_bb=170.0,
        board=BOARD,
        range_ip={"AhKh": 2.0, "QcJc": 0.002},
        range_oop={"AcKc": 0.5},
        accuracy_pct=0.5,
        max_iteration=200,
        threads=10,
        print_interval=10,
        dump_file="dump.json",
    )
    lines = text.splitlines()
    assert "set_pot 6000" in lines and "set_effective_stack 17000" in lines
    assert "set_board Td,9d,8h,3s" in lines
    assert "set_range_ip AhKh:1,QcJc:0.001" in lines
    assert "set_range_oop AcKc:1" in lines
    assert "set_accuracy 0.5" in lines and "set_max_iteration 200" in lines and "set_thread_num 10" in lines
    assert "set_use_isomorphism 0" in lines and lines[-1] == "dump_result dump.json" and "set_dump_rounds 2" in lines
    assert lines.index("build_tree") < lines.index("start_solve") < lines.index("set_dump_rounds 2")


def test_config_text_sizes_cover_both_players_streets_and_donk():
    """Mutation: a missing `donk` size (the big blind could not bet the river after a call on the turn), or a
    street or player left on the solver defaults."""
    text = solver_io.config_text(
        pot_bb=20.0, stack_bb=190.0, board=BOARD, range_ip={"AhKh": 1}, range_oop={"AcKc": 1},
        accuracy_pct=0.5, max_iteration=200, threads=1, print_interval=10, dump_file="d",
    )
    lines = set(text.splitlines())
    for player in ("oop", "ip"):
        for street in ("turn", "river"):
            assert f"set_bet_sizes {player},{street},bet,33,67,100" in lines
            assert f"set_bet_sizes {player},{street},raise,50,100" in lines
            assert f"set_bet_sizes {player},{street},donk,33,67,100" in lines
            assert f"set_bet_sizes {player},{street},allin" in lines


def test_config_text_refuses_a_flop_board():
    """Mutation: accepting a 3-card board would solve the flop, a different game."""
    with pytest.raises(ValueError, match="4 board cards"):
        solver_io.config_text(
            pot_bb=20.0, stack_bb=190.0, board=BOARD[:3], range_ip={"AhKh": 1}, range_oop={"AcKc": 1},
            accuracy_pct=0.5, max_iteration=200, threads=1, print_interval=10, dump_file="d",
        )


def test_read_progress_takes_the_last_checkpoint_and_the_solver_spelling():
    """Mutation: reading the first line, or the correctly spelled key (the solver writes `exploitibility`)."""
    log = '{"exploitibility":31.5,"iteration":10,"time_ms":135}\n{"exploitibility":0.8,"iteration":20,"time_ms":260}\n'
    assert solver_io.read_progress(log) == {"iteration": 20, "exploitability_pct": 0.8, "time_ms": 260.0}
    assert solver_io.read_progress("") is None
    with pytest.raises(solver_io.SolverFormatError):
        solver_io.read_progress('{"iteration":3}\n')


# ----------------------------------------------------------------------------------------- the reader


def test_canonical_combo_whatever_the_order_of_the_solver():
    """Mutation: keeping the solver's card order (`KhAh`), which would miss the keys of the ranges."""
    legal = set(all_combos())
    for raw in ("KhAh", "AhKh", "9h9c", "9c9h", "2c3d", "3d2c", "AsAc"):
        assert solver_io.canon_combo(raw) in legal
    assert solver_io.canon_combo("KhAh") == solver_io.canon_combo("AhKh") == "AhKh"
    with pytest.raises(solver_io.SolverFormatError):
        solver_io.canon_combo("AhAh")


def test_streaming_reader_agrees_with_json_and_builds_strategy_matrices(tmp_path):
    """Mutation: a reader that drops a child, mixes the rows of two combos or truncates a probability.
    The file is memory-mapped (the dump is never one Python object)."""
    tree = synthetic_tree()
    path = tmp_path / "dump.json"
    path.write_bytes(dump_text(tree))
    root = solver_io.read_dump(path)
    assert root["actions"] == ["CHECK", "BET 6000.000000"] and root["player"] == 1
    block = root["strategy"]["strategy"]
    assert isinstance(block, solver_io.StrategyBlock)
    assert block.combos == ["AcKc", "QdQc"]  # canonical order: higher card first
    np.testing.assert_allclose(block.probs, [[1.0, 0.0], [1.0, 0.0]])
    ip = root["childrens"]["CHECK"]
    np.testing.assert_allclose(ip["strategy"]["strategy"].probs, [[0.5, 0.5], [0.5, 0.5]])
    assert list(ip["childrens"]) == ["BET 6000.000000", "CHECK"]
    deals = ip["childrens"]["BET 6000.000000"]["childrens"]["CALL"]["dealcards"]
    assert list(deals) == ["Qc", "2d", "Td"]
    assert root == solver_io.parse_dump_bytes(path.read_bytes())


def test_reader_handles_whitespace_and_unordered_rows():
    """Mutation: a reader that only understands the compact form, or that trusts the order of the rows."""
    text = b'{ "actions" : ["A"] ,\n "strategy" : { "actions" : ["A"], "strategy" : { "KhAh" : [ 1.0 ],\n "QdQc":[0.25e0] } } }'
    root = solver_io.parse_dump_bytes(text)
    block = root["strategy"]["strategy"]
    assert block.combos == ["AhKh", "QdQc"]
    np.testing.assert_allclose(block.probs, [[1.0], [0.25]])


def test_reader_refuses_a_broken_dump():
    """Mutation: silently reading a truncated dump (a solver killed mid-write)."""
    good = dump_text(synthetic_tree())
    with pytest.raises(solver_io.SolverFormatError):
        solver_io.parse_dump_bytes(good[: len(good) // 2])
    with pytest.raises(solver_io.SolverFormatError):
        solver_io.parse_dump_bytes(b'{"strategy":{"AhKh":[0.5,0.5],"QcQd":[1.0]}}')


# ------------------------------------------------------------------------------------------- adaptation


def test_adapt_turn_nodes_pots_tokens_and_roles():
    """Mutation: a pot that forgets the faced bet, a stack that is not the street ceiling, a bet projected
    from the wrong pot, or a role computed from the wrong history."""
    nodes = adapted()
    turn = [n for n in nodes if n.street == "turn"]
    assert [" ".join(n.path) for n in turn] == ["", "x", "x b100"]
    root, ip, facing = turn
    assert (root.actor, root.role, root.pot_bb, root.to_call_bb, root.stack_bb) == ("BB", "opens", 60.0, 0.0, 170.0)
    assert [k for k, _ in root.actions] == ["check", "bet"]
    assert root.action_tokens == ["x", "b_60x"]
    assert (ip.actor, ip.role, ip.pot_bb) == ("SB", "opens", 60.0) and ip.tokens == ("x",)
    assert (facing.actor, facing.role, facing.pot_bb, facing.to_call_bb, facing.stack_bb) == ("BB", "facing_bet", 120.0, 60.0, 170.0)
    assert facing.tokens == ("x", "b_60x") and facing.action_tokens == ["c", "f"]
    assert [k for k, _ in facing.actions] == ["call", "fold"]


def test_adapt_river_nodes_follow_the_closed_turn_and_ignore_board_cards():
    """Mutation: a river pot that is not `pot + 2 x bet`, a stack that is not reduced by the call, a river
    card of the board (`Td`) treated as a dealt card, or the dealt card missing from the path."""
    nodes = adapted()
    rivers = [n for n in nodes if n.street == "river"]
    assert sorted(n.deals for n in rivers) == [("2d",), ("Qc",)]
    for n in rivers:
        assert (n.actor, n.role, n.pot_bb, n.to_call_bb, n.stack_bb) == ("BB", "opens", 180.0, 0.0, 110.0)
        assert n.tokens == ("x", "b_60x", "c") and n.path[-1] == "d" + n.deals[0]
        assert n.street_tokens == ()
        assert [k for k, _ in n.actions] == ["check", "bet"] and n.action_tokens == ["x", "b_60x"]
    assert not any(n.in_window for n in rivers)


def test_adapt_reach_is_exact_with_card_removal_and_the_river_card():
    """Mutation: a reach that ignores the removal of cards (`QcJc` and `QcQd` can never be dealt together:
    the facing node is reached with probability 0.5, not 0.5625), a reach that forgets 1/44 for the river
    card, or a river card that does not block the combos that hold it (`Qc`)."""
    nodes = adapted()
    root, ip, facing = [n for n in nodes if n.street == "turn"]
    assert root.reach == pytest.approx(1.0)
    assert ip.reach == pytest.approx(1.0)  # both OOP combos check (probability 1)
    assert facing.reach == pytest.approx((0.125 * 3) / 0.75)  # 3 compatible pairs of 4, weights 0.5 x 0.5 x 0.5
    by_card = {n.deals[0]: n for n in nodes if n.street == "river"}
    assert by_card["2d"].reach == pytest.approx(0.5 / 44)
    assert by_card["Qc"].reach == pytest.approx((0.125 / 0.75) / 44)
    # the actor's range at a node: normalised, and the combos blocked by the river card weigh 0
    assert sum(by_card["2d"].rw) == pytest.approx(1.0)
    assert by_card["Qc"].range_weights == {"AcKc": pytest.approx(1.0)}
    assert ip.range_weights == {"AhKh": pytest.approx(0.5), "QcJc": pytest.approx(0.5)}


def test_adapt_reach_follows_the_strategies_along_the_path():
    """Mutation: propagating the reach of the wrong player (the actor's strategy must scale the actor's range,
    not the opponent's)."""
    tree = synthetic_tree()
    tree["strategy"]["strategy"] = {"AcKc": [0.25, 0.75], "QcQd": [1.0, 0.0]}  # OOP checks 25 % with AcKc
    root = solver_io.parse_dump_bytes(dump_text(tree))
    nodes = solver_io.adapt(root, pot_bb=60.0, stack_bb=170.0, board=BOARD, pair=solver_io.RangePair(IP_RANGE, OOP_RANGE))
    ip = [n for n in nodes if n.path == ("x",)][0]
    # OOP's range at the IP node: AcKc 0.125, QcQd 0.5 (before normalisation); IP reach = joint / Z
    expected = (0.5 * 0.25 * 0.5 + 0.5 * 0.25 * 0.5 + 0.5 * 1.0 * 0.5) / 0.75  # AhKh/AcKc, QcJc/AcKc, AhKh/QcQd
    assert ip.reach == pytest.approx(expected)


def test_adapt_all_in_is_an_allin_and_a_clipped_raise_is_deduplicated_by_the_solver():
    """Mutation: an all-in read as a 170 BB bet (token `b_...` instead of `a`)."""
    tree = synthetic_tree()
    tree["actions"] = ["CHECK", "BET 6000.000000", "BET 17000.000000"]
    tree["strategy"] = {"actions": tree["actions"], "strategy": {"AcKc": [0.5, 0.25, 0.25], "QcQd": [1.0, 0.0, 0.0]}}
    root = solver_io.parse_dump_bytes(dump_text(tree))
    nodes = solver_io.adapt(root, pot_bb=60.0, stack_bb=170.0, board=BOARD, pair=solver_io.RangePair(IP_RANGE, OOP_RANGE))
    first = nodes[0]
    assert first.actions[-1] == ("allin", 170.0) and first.action_tokens == ["x", "b_60x", "a"]
    assert first.path[-1:] == () and len(first.actions) == 3


def test_adapt_refuses_what_the_schema_does_not_allow():
    """Mutation: swallowing an unknown action, a strategy that does not sum to 1, a ragged matrix or a combo
    outside the range (the numbers would be silently wrong)."""
    pair = solver_io.RangePair(IP_RANGE, OOP_RANGE)

    def run(mutate):
        tree = synthetic_tree()
        mutate(tree)
        root = solver_io.parse_dump_bytes(dump_text(tree))
        return solver_io.adapt(root, pot_bb=60.0, stack_bb=170.0, board=BOARD, pair=pair)

    with pytest.raises(solver_io.SolverFormatError, match="unknown action"):
        run(lambda t: t.update(actions=["CHECK", "MIN 100.000000"]))
    with pytest.raises(solver_io.SolverFormatError, match="sum to 1"):
        run(lambda t: t["strategy"].update(strategy={"AcKc": [0.5, 0.2], "QcQd": [1.0, 0.0]}))
    with pytest.raises(solver_io.SolverFormatError, match="outside the range"):
        run(lambda t: t["strategy"].update(strategy={"AcKc": [1.0, 0.0], "7c7d": [1.0, 0.0]}))
    with pytest.raises(solver_io.SolverFormatError, match="probabilities for"):
        run(lambda t: t["strategy"].update(strategy={"AcKc": [1.0], "QcQd": [1.0]}))


def test_solved_node_carries_the_strategy_of_one_combo():
    """Mutation: the strategy of another combo, or of the whole matrix, handed to the projection."""
    ip = [n for n in adapted() if n.path == ("x",)][0]
    solved = ip.solved("QcJc")
    assert solved.strategy == {"QcJc": [0.5, 0.5]} and solved.pot_bb == 60.0 and solved.actor == "SB"
    assert solved.actions == [("check", None), ("bet", 60.0)]


# --------------------------------------------------------------------------------------- the checks


def test_raise_gaps_measure_the_convention_on_real_amounts():
    """Mutation: a convention check that always passes. Facing 19.8 into a pot of 79.8 a raise to 69.6 is
    the convention (gap 0), a raise to 70.6 is one BB off."""
    facing = [n for n in adapted() if n.role == "facing_bet"][0]
    facing.pot_bb, facing.to_call_bb = 79.8, 19.8
    facing.actions = [("call", 19.8), ("raise", 69.6), ("raise", 119.4)]
    assert solver_io.raise_gaps([facing]) == [pytest.approx(0.0), pytest.approx(0.0)]
    facing.actions = [("call", 19.8), ("raise", 70.6)]
    assert solver_io.raise_gaps([facing]) == [pytest.approx(1.0)]


def test_compare_with_the_exact_tree_reports_missing_extra_and_wrong_amounts():
    """Mutation: a comparison that cannot fail. The exact tree of L3 is compared with a copy of itself seen
    through the solver vocabulary, then with a node removed, a pot shifted and a token changed."""
    exact = abstraction.enumerate_tree("L3")
    nodes = []
    for e in exact:
        nodes.append(
            solver_io.AdaptedNode(
                path=e.path, tokens=(), deals=(), street=e.street, role=e.role, actor=e.actor, player=1, pot_bb=e.pot_bb,
                to_call_bb=e.to_call_bb, stack_bb=e.stack_bb, actions=list(reversed(e.actions)),
                action_tokens=list(reversed(e.tokens)), reach=1.0, combos=[], probs=np.zeros((0, len(e.actions))),
                rw=np.zeros(0), range_combos=[], street_tokens=(),
            )
        )
    clean = solver_io.compare_with_exact(nodes, exact)
    assert clean["missing"] == [] and clean["mismatches"] == [] and clean["solver_window_nodes"] == len(exact)
    dropped = solver_io.compare_with_exact(nodes[1:], exact)
    assert len(dropped["missing"]) == 1
    nodes[2].pot_bb += 0.5
    nodes[3].action_tokens = ["x"] * len(nodes[3].action_tokens)
    broken = solver_io.compare_with_exact(nodes, exact)
    fields = {m["field"] for m in broken["mismatches"]}
    assert "pot_bb" in fields and "tokens" in fields
    assert broken["max_gap_bb"] >= 0.5
    # a rounding of the solver (a hundredth) is tolerated
    nodes[2].pot_bb -= 0.5
    nodes[3].action_tokens = list(reversed(exact[3].tokens))
    nodes[4].pot_bb += 0.01
    assert solver_io.compare_with_exact(nodes, exact)["mismatches"] == []


def test_collision_nodes_are_counted_in_the_comparison():
    """Mutation: a collision (two actions of one node on the same token) that the report does not count."""
    exact = abstraction.enumerate_tree("L3")
    nodes = []
    for e in exact:
        tokens = list(e.tokens)
        if len(nodes) == 0:
            tokens[1] = tokens[2]
        nodes.append(
            solver_io.AdaptedNode(
                path=e.path, tokens=(), deals=(), street=e.street, role=e.role, actor=e.actor, player=1, pot_bb=e.pot_bb,
                to_call_bb=e.to_call_bb, stack_bb=e.stack_bb, actions=list(e.actions), action_tokens=tokens, reach=1.0,
                combos=[], probs=np.zeros((0, len(e.actions))), rw=np.zeros(0), range_combos=[], street_tokens=(),
            )
        )
    assert solver_io.compare_with_exact(nodes, exact)["collision_nodes"] == 1


# --------------------------------------------------------------------------- scripted decisions (prompts)


@pytest.mark.parametrize(
    "line, position, played",
    [
        ("L1", "SB", ["r_3x", "c", "x"]),
        ("L1", "BB", ["r_10x", "x"]),
        ("L2", "SB", ["r_3x", "c", "c"]),
        ("L2", "BB", ["r_10x", "b_7.5x"]),
        ("L3", "SB", ["r_3x", "r_30x", "x"]),
        ("L3", "BB", ["r_10x", "c", "x"]),
    ],
)
def test_script_decisions_replay_each_frozen_line(line, position, played):
    """Mutation: a position that gets the other player's decisions, a decision dropped or reordered, or a
    played token that is not legal at its own prompt."""
    decisions = prompts.script_decisions(line, position, ["Ah", "Kh"], ["Td", "9d", "8h", "3s"])
    assert [token for _, _, token in decisions] == played
    for text, legal, token in decisions:
        assert token in legal
        assert text.split()[5] == position  # the seat of the actor is the sixth field of the view
        assert "Ah" in text or "AhKh" in text.replace(" ", "")


def test_script_decisions_see_the_flop_only_at_the_flop_decision():
    """Mutation: a preflop prompt that shows the board, or a flop prompt that hides it."""
    decisions = prompts.script_decisions("L1", "SB", ["Ah", "Kh"], ["Td", "9d", "8h", "3s"])
    assert "Td" not in decisions[0][0] and "Td" in decisions[-1][0] and "3s" not in decisions[-1][0]


def test_script_decisions_refuse_inconsistent_input():
    """Mutation: accepting a hole card that is also on the board, an unknown line or an unknown position."""
    with pytest.raises(ValueError):
        prompts.script_decisions("L1", "SB", ["Td", "Kh"], ["Td", "9d", "8h", "3s"])
    with pytest.raises(ValueError):
        prompts.script_decisions("L9", "SB", ["Ah", "Kh"], ["Td", "9d", "8h", "3s"])
    with pytest.raises(ValueError):
        prompts.script_decisions("L1", "BTN", ["Ah", "Kh"], ["Td", "9d", "8h", "3s"])
