"""Judge DJ4 (D5, solver config and smoke) of `pokerlm.betenc.d5.config` (contract DC3, A7).

The paired trees force the RAW bet: `set_bet_sizes <bettor>,<street>,bet,<p>` with `p = 100 x bet_centibb / pot_centibb`
as a FLOAT printed with `:.9g` (the solver reads it with `stof`), never a rounded percentage and never the bucket of the
grid. The responder has fold / call / raise {50 %, 100 %} / all-in, one raise per street, and NEVER the `allin` flag on the
decision street: its all-in is an explicit raise `100 x remaining / pot_after_call` (`remaining = stack - bet`,
`pot_after_call = pot + 2 x bet`, all in centi-BB), written once, and omitted when the 100 % raise already reaches the
stack (`pot_after_call >= remaining`). A bet at or above the stack leaves the bettor the all-in only and the responder no
raise line. Later streets of a turn tree keep the sizes of T1 (`donk` included). There is NO fallback variant: any
failure of the smoke other than a river root the solver refuses is a STOP.

API pinned by these judges (module `pokerlm.betenc.d5.config`):

- `config_text(*, street, board, pot_bb, stack_bb, bet_bb, bettor, range_ip, range_oop, threads, dump_file) -> str`
  (`street` in `turn` / `river`, `bettor` in `ip` / `oop`, `stack_bb` = the effective stack at the start of the street;
  solver constants `ACCURACY_PCT = 0.5`, `I_MAX = 200`, `PRINT_INTERVAL = 10`; `set_dump_rounds` 2 on a turn tree, 1 on a
  river tree; the range text is the one of T1: combos ascending, weights divided by the largest, `:.9g`);
- `AMOUNT_TOLERANCE_BB == 0.02`; `amount_gap_bb(dump, bet_bb)`: the gap, in BB, between the BET of the decision street found
  in the (parsed) dump and the raw bet;
- `smoke_config(street, *, threads, dump_file) -> str`: the synthetic S-turn / S-river config;
- `smoke_checks(dump, *, street, log_text) -> dict` with the booleans `amount_ok`, `root_readable`, `allin_once`,
  `bettor_second`, `exploitability_logged` and `ok` (their conjunction); it reads only `node_type`, `player`, `actions` and
  `childrens` of the dump nodes;
- `scope_from_smoke(turn_checks, river_checks) -> "turn+river" | "turn-only"`, raising `SmokeStop` for any other failure.

Mutations these judges must catch: the percentage rounded to an integer, the bucket amount of the grid instead of the raw
one, the `allin` flag left to the responder, a fallback variant accepted.
"""

from __future__ import annotations

import pytest

from pokerlm.betenc.d5 import config as CF
from pokerlm.distill import solver_io

RIP, ROOP = {"AdAc": 1.0, "KhQh": 0.5}, {"JhTh": 1.0}
BOARD4 = ["Ks", "7d", "2c", "9h"]
HEAD = ["set_pot 4000", "set_effective_stack 8000", "set_board Ks,7d,2c,9h", "set_range_ip AdAc:1,KhQh:0.5", "set_range_oop JhTh:1"]
RIVER_T1 = [
    "set_bet_sizes oop,river,bet,33,67,100", "set_bet_sizes oop,river,raise,50,100", "set_bet_sizes oop,river,donk,33,67,100",
    "set_bet_sizes oop,river,allin", "set_bet_sizes ip,river,bet,33,67,100", "set_bet_sizes ip,river,raise,50,100",
    "set_bet_sizes ip,river,donk,33,67,100", "set_bet_sizes ip,river,allin",
]


def _tail(rounds, threads=4):
    return ["set_allin_threshold 1.5", "build_tree", f"set_thread_num {threads}", "set_accuracy 0.5", "set_max_iteration 200",
            "set_print_interval 10", "set_use_isomorphism 0", "start_solve", f"set_dump_rounds {rounds}", "dump_result /w/d.json"]


def _cfg(**kw):
    base = dict(street="turn", board=BOARD4, pot_bb=40.0, stack_bb=80.0, bet_bb=13.37, bettor="ip", range_ip=RIP,
                range_oop=ROOP, threads=4, dump_file="/w/d.json")
    base.update(kw)
    return CF.config_text(**base).splitlines()


def test_turn_bettor_second_literal():
    """The bettor is IP (acts second): OOP only checks (raise line only), IP bets the RAW 13.37 BB = 33.425 % of the pot, as a
    float. The 100 % raise (6 674) already covers the 6 663 behind: no explicit all-in line. Mutations: `33` (rounded),
    `37.5` (the 15 BB of the grid), an `allin` line for the responder."""
    assert _cfg() == HEAD + ["set_bet_sizes oop,turn,raise,50,100", "set_bet_sizes ip,turn,bet,33.425"] + RIVER_T1 + _tail(2)


def test_turn_bettor_first_literal():
    """The bettor is OOP (acts first): the same sizes on the other seats."""
    expected = HEAD + ["set_bet_sizes oop,turn,bet,33.425", "set_bet_sizes ip,turn,raise,50,100"] + RIVER_T1 + _tail(2)
    assert _cfg(bettor="oop") == expected


def test_responder_explicit_allin_raise_written_once():
    """Stack 200 BB: 18 663 behind after the bet, 6 674 in the pot after the call, the 100 % raise does not reach the stack:
    the all-in is the explicit raise `100 x 18663 / 6674 = 279.637399`, one extra size on the same line."""
    lines = _cfg(stack_bb=200.0)
    assert "set_bet_sizes oop,turn,raise,50,100,279.637399" in lines
    assert sum(1 for line in lines if ",turn,raise," in line) == 1
    assert not any(line.endswith("allin") and ",turn," in line for line in lines)


def test_explicit_allin_omitted_when_the_100_percent_raise_reaches_it():
    """Remaining 6 663 <= pot after the call 6 674 (the literal above): nothing is added. Exactly equal is omitted too."""
    assert "set_bet_sizes oop,turn,raise,50,100" in _cfg()
    # pot 40, bet 20 -> pot after the call 80; stack 100 -> remaining 80: equal.
    assert "set_bet_sizes oop,turn,raise,50,100" in _cfg(pot_bb=40.0, bet_bb=20.0, stack_bb=100.0)


def test_bet_at_or_above_the_stack_is_all_in_only():
    """Bet 80 into a stack of 80: the bettor has only the all-in, the responder has no raise line."""
    lines = _cfg(bet_bb=80.0)
    assert lines == HEAD + ["set_bet_sizes ip,turn,allin"] + RIVER_T1 + _tail(2)
    over = _cfg(bet_bb=95.0)
    assert over == lines


def test_river_tree_literal():
    """A river root: five board cards, only the decision street is configured, one dump round."""
    board5 = BOARD4 + ["Tc"]
    expected = ["set_pot 4000", "set_effective_stack 8000", "set_board Ks,7d,2c,9h,Tc", "set_range_ip AdAc:1,KhQh:0.5",
                "set_range_oop JhTh:1", "set_bet_sizes oop,river,raise,50,100", "set_bet_sizes ip,river,bet,33.425"] + _tail(1)
    assert _cfg(street="river", board=board5) == expected


def test_board_length_must_match_the_street():
    with pytest.raises(ValueError):
        CF.config_text(street="turn", board=BOARD4 + ["Tc"], pot_bb=40.0, stack_bb=80.0, bet_bb=13.37, bettor="ip",
                       range_ip=RIP, range_oop=ROOP, threads=4, dump_file="x")
    with pytest.raises(ValueError):
        CF.config_text(street="river", board=BOARD4, pot_bb=40.0, stack_bb=80.0, bet_bb=13.37, bettor="ip",
                       range_ip=RIP, range_oop=ROOP, threads=4, dump_file="x")


def _node(player, actions, children=None):
    return {"node_type": "action_node", "player": player, "actions": actions, "childrens": children or {}}


def _dump(bet="BET 1337", responder=("FOLD", "CALL", "RAISE 4674", "RAISE 8000"), root_player=solver_io.OOP,
          root_actions=("CHECK",)):
    resp = _node(solver_io.OOP, list(responder))
    ip = _node(solver_io.IP, ["CHECK", bet], {bet: resp})
    return _node(root_player, list(root_actions), {"CHECK": ip})


def test_amount_gap_on_a_synthetic_dump():
    """Raw 13.37 BB: `BET 1337` is exact, `BET 1338` is 0.01 off (inside 0.02), `BET 1340` is 0.03 off (outside). Mutation:
    the gap measured against the grid bucket (15 BB) instead of the raw bet."""
    assert CF.AMOUNT_TOLERANCE_BB == 0.02
    assert CF.amount_gap_bb(_dump("BET 1337"), 13.37) == pytest.approx(0.0, abs=1e-9)
    assert CF.amount_gap_bb(_dump("BET 1338"), 13.37) == pytest.approx(0.01)
    assert CF.amount_gap_bb(_dump("BET 1340"), 13.37) == pytest.approx(0.03)
    assert CF.amount_gap_bb(_dump("BET 1337"), 15.0) == pytest.approx(1.63)


LOG_OK = '{"iteration": 40, "exploitibility": 0.31, "time_ms": 900}\n'


def _checks(dump, street="turn", log=LOG_OK):
    return CF.smoke_checks(dump, street=street, log_text=log)


def test_smoke_checks_pass_on_the_expected_tree():
    c = _checks(_dump())
    assert c["amount_ok"] and c["root_readable"] and c["allin_once"] and c["bettor_second"] and c["exploitability_logged"]
    assert c["ok"] is True


def test_smoke_checks_each_failure_is_isolated():
    """Each check fails alone on its own broken dump, `ok` follows. Mutation: a check dropped or merged."""
    bad_amount = _checks(_dump(bet="BET 1340"))
    assert bad_amount["amount_ok"] is False and bad_amount["allin_once"] and bad_amount["ok"] is False
    no_allin = _checks(_dump(responder=("FOLD", "CALL", "RAISE 4674")))
    assert no_allin["allin_once"] is False and no_allin["amount_ok"] and no_allin["ok"] is False
    twice = _checks(_dump(responder=("FOLD", "CALL", "RAISE 8000", "RAISE 8000")))
    assert twice["allin_once"] is False
    first = _checks(_dump(root_player=solver_io.IP, root_actions=("CHECK", "BET 1337")))
    assert first["bettor_second"] is False and first["ok"] is False
    silent = _checks(_dump(), log="")
    assert silent["exploitability_logged"] is False and silent["ok"] is False
    unreadable = _checks({"node_type": "chance_node"}, street="river")
    assert unreadable["root_readable"] is False and unreadable["ok"] is False


def test_smoke_turn_config_is_the_literal_synthetic_tree():
    """S-turn: board Ks 7d 2c 9h (class 2c7d9hKs, outside T, V and the roots), pot 40, stack 80, uniform ranges, the responder
    OOP checks, the bettor IP bets the raw 13.37 BB. Ranges: every unblocked combo, weight 1, the same text for both seats."""
    lines = CF.smoke_config("turn", threads=4, dump_file="/w/d.json").splitlines()
    ranges = [line for line in lines if line.startswith("set_range_")]
    assert [line for line in lines if not line.startswith("set_range_")] == [
        "set_pot 4000", "set_effective_stack 8000", "set_board Ks,7d,2c,9h", "set_bet_sizes oop,turn,raise,50,100",
        "set_bet_sizes ip,turn,bet,33.425", *RIVER_T1, *_tail(2),
    ]
    _check_uniform(ranges, BOARD4, 1128)


def test_smoke_river_config_is_the_literal_synthetic_tree():
    """S-river: the same tree plus `Tc` (class5 `2c7d9hTcKs`, outside the reachable set), a river root with 1 081 combos."""
    lines = CF.smoke_config("river", threads=4, dump_file="/w/d.json").splitlines()
    ranges = [line for line in lines if line.startswith("set_range_")]
    assert [line for line in lines if not line.startswith("set_range_")] == [
        "set_pot 4000", "set_effective_stack 8000", "set_board Ks,7d,2c,9h,Tc", "set_bet_sizes oop,river,raise,50,100",
        "set_bet_sizes ip,river,bet,33.425", *_tail(1),
    ]
    _check_uniform(ranges, BOARD4 + ["Tc"], 1081)


def _check_uniform(ranges, board, n):
    assert len(ranges) == 2 and ranges[0].split(" ", 1)[1] == ranges[1].split(" ", 1)[1]
    items = ranges[0].split(" ", 1)[1].split(",")
    assert len(items) == n and len(set(items)) == n
    for item in items:
        combo, weight = item.split(":")
        assert weight == "1" and len(combo) == 4
        assert combo[:2] not in board and combo[2:] not in board and combo[:2] != combo[2:]


def test_scope_from_smoke_turn_and_river_ok():
    ok = {"ok": True, "amount_ok": True, "root_readable": True, "allin_once": True, "bettor_second": True,
          "exploitability_logged": True}
    assert CF.scope_from_smoke(ok, ok) == "turn+river"


def test_scope_turn_only_when_only_the_river_root_is_refused():
    ok = {"ok": True, "amount_ok": True, "root_readable": True, "allin_once": True, "bettor_second": True,
          "exploitability_logged": True}
    refused = dict(ok, ok=False, root_readable=False)
    assert CF.scope_from_smoke(ok, refused) == "turn-only"


def test_every_other_failure_is_a_stop_never_a_fallback():
    """A river failure beside the root, or any turn failure, raises `SmokeStop`: no repair variant exists. Mutation: a
    fallback (a scripted-line root, a looser tolerance) accepted."""
    ok = {"ok": True, "amount_ok": True, "root_readable": True, "allin_once": True, "bettor_second": True,
          "exploitability_logged": True}
    with pytest.raises(CF.SmokeStop):
        CF.scope_from_smoke(ok, dict(ok, ok=False, amount_ok=False))
    with pytest.raises(CF.SmokeStop):
        CF.scope_from_smoke(ok, dict(ok, ok=False, root_readable=False, allin_once=False))
    with pytest.raises(CF.SmokeStop):
        CF.scope_from_smoke(dict(ok, ok=False, bettor_second=False), ok)
    with pytest.raises(CF.SmokeStop):
        CF.scope_from_smoke(dict(ok, ok=False, root_readable=False), ok)
