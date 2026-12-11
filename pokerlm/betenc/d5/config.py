"""D5 solver configuration, smoke configurations and smoke checks (contract DC3, A7).

The paired trees force the RAW bet: `set_bet_sizes <bettor>,<street>,bet,<p>` with `p = 100 x bet_centibb / pot_centibb` as a
float printed `:.9g` (the solver reads it with `stof`), never a rounded percentage and never the bucket of the grid. The
responder has fold / call / raise {50 %, 100 %} / all-in, one raise per street, and NEVER the `allin` flag on the decision street:
its all-in is an explicit raise `100 x remaining / pot_after_call` (centi-BB; `remaining = stack - bet`, `pot_after_call = pot +
2 x bet`), written once, omitted when the 100 % raise already reaches the stack. A bet at or above the stack leaves the bettor the
all-in only and the responder no raise line. Later streets of a turn tree keep the sizes of T1 (`donk` included).

There is NO fallback variant: a smoke failure other than a river root the solver refuses is a STOP (`SmokeStop`).
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence

from pokerlm.betenc.d5.constants import ACCURACY_PCT, AMOUNT_TOLERANCE_BB, I_MAX, PRINT_INTERVAL  # noqa: F401
from pokerlm.distill import ranges as _ranges
from pokerlm.distill import solver_io

SCALE = 100  # the solver reads amounts in hundredths of a big blind
STREETS = ("turn", "river")
SEATS = ("ip", "oop")
_BOARD_SIZE = {"turn": 4, "river": 5}
_DUMP_ROUNDS = {"turn": 2, "river": 1}

# The synthetic trees of the smoke (not a population tree: nothing of D5 is measured there).
SMOKE_BOARD_TURN = ("Ks", "7d", "2c", "9h")
SMOKE_RIVER_CARD = "Tc"
SMOKE_POT_BB = 40.0
SMOKE_STACK_BB = 80.0
#: The supplementary smoke (I2): a stack deep enough that the 100 % raise does NOT reach it, so the responder's explicit all-in line
#: (`100 x remaining / pot_after_call`) is written and exercised (pot 40, bet 13.37: pot after the call 66.74, remaining 106.63).
SMOKE_STACK_ALLIN_BB = 120.0
#: The fourth smoke: a stack that BOTH raises (50 % and 100 % of the pot after the call) reach (pot 40, bet 13.37: pot after the call 66.74,
#: remaining 30.63 < 0.5 x 66.74), a frequent regime (small stacks, strong witnesses). The solver then keeps ONE all-in RAISE line.
SMOKE_STACK_BELOW_BB = 44.0
SMOKE_BET_BB = 13.37
SMOKE_BETTOR = "ip"


class SmokeStop(RuntimeError):
    """A smoke failure that is not a refused river root: the instrument is not ready, no variant is tried."""


def range_text(weights: Mapping[str, float]) -> str:
    """`combo:weight`, ascending combos, weights divided by the largest, `:.9g` (the text of T1)."""
    top = max(weights.values())
    if top <= 0.0:
        raise ValueError("empty range")
    return ",".join(f"{c}:{weights[c] / top:.9g}" for c in sorted(weights) if weights[c] > 0.0)


def _centi(bb: float) -> int:
    return round(bb * SCALE)


def _pct(value: float) -> str:
    return f"{value:.9g}"


def config_text(
    *, street: str, board: Sequence[str], pot_bb: float, stack_bb: float, bet_bb: float, bettor: str,
    range_ip: Mapping[str, float], range_oop: Mapping[str, float], threads: int, dump_file: str,
) -> str:
    """The input file of the console solver for one paired tree rooted at the start of the decision street."""
    if street not in STREETS:
        raise ValueError(f"unknown street {street!r} (expected among {list(STREETS)})")
    if bettor not in SEATS:
        raise ValueError(f"unknown bettor {bettor!r} (expected 'ip' or 'oop')")
    if len(board) != _BOARD_SIZE[street]:
        raise ValueError(f"a {street} root needs {_BOARD_SIZE[street]} board cards, got {list(board)!r}")
    pot, stack, bet = _centi(pot_bb), _centi(stack_bb), _centi(bet_bb)
    responder = "oop" if bettor == "ip" else "ip"
    lines = [
        f"set_pot {pot}",
        f"set_effective_stack {stack}",
        f"set_board {','.join(board)}",
        f"set_range_ip {range_text(range_ip)}",
        f"set_range_oop {range_text(range_oop)}",
    ]
    per_seat: Dict[str, List[str]] = {"oop": [], "ip": []}
    if bet >= stack:
        per_seat[bettor].append(f"set_bet_sizes {bettor},{street},allin")
    else:
        per_seat[bettor].append(f"set_bet_sizes {bettor},{street},bet,{_pct(100.0 * bet / pot)}")
        remaining, after_call = stack - bet, pot + 2 * bet
        sizes = "50,100" if after_call >= remaining else f"50,100,{_pct(100.0 * remaining / after_call)}"
        per_seat[responder].append(f"set_bet_sizes {responder},{street},raise,{sizes}")
    for seat in ("oop", "ip"):
        lines.extend(per_seat[seat])
    if street == "turn":
        for seat in ("oop", "ip"):
            lines += [
                f"set_bet_sizes {seat},river,bet,33,67,100", f"set_bet_sizes {seat},river,raise,50,100",
                f"set_bet_sizes {seat},river,donk,33,67,100", f"set_bet_sizes {seat},river,allin",
            ]
    lines += [
        "set_allin_threshold 1.5",
        "build_tree",
        f"set_thread_num {int(threads)}",
        f"set_accuracy {ACCURACY_PCT:g}",
        f"set_max_iteration {int(I_MAX)}",
        f"set_print_interval {int(PRINT_INTERVAL)}",
        "set_use_isomorphism 0",
        "start_solve",
        f"set_dump_rounds {_DUMP_ROUNDS[street]}",
        f"dump_result {dump_file}",
    ]
    return "\n".join(lines) + "\n"


# ── the smoke ────────────────────────────────────────────────────────────────

def smoke_board(street: str) -> List[str]:
    board = list(SMOKE_BOARD_TURN)
    return board + [SMOKE_RIVER_CARD] if street == "river" else board


def smoke_config(street: str, *, threads: int, dump_file: str, stack_bb: float = SMOKE_STACK_BB) -> str:
    """S-turn / S-river: pot 40 BB, stack 80 BB, uniform ranges on the unblocked combos, the responder OOP checks, the bettor IP
    bets the raw 13.37 BB (33.425 % of the pot). `stack_bb` is 80 except for the supplementary explicit all-in smoke."""
    board = smoke_board(street) if street in STREETS else None
    if board is None:
        raise ValueError(f"unknown street {street!r} (expected among {list(STREETS)})")
    blocked = set(board)
    uniform = {c: 1.0 for c in _ranges.all_combos() if c[:2] not in blocked and c[2:] not in blocked}
    return config_text(
        street=street, board=board, pot_bb=SMOKE_POT_BB, stack_bb=stack_bb, bet_bb=SMOKE_BET_BB, bettor=SMOKE_BETTOR,
        range_ip=uniform, range_oop=uniform, threads=threads, dump_file=dump_file,
    )


def _amount(action: str) -> Optional[float]:
    head, _, rest = action.partition(" ")
    if head not in ("BET", "RAISE"):
        return None
    try:
        return float(rest)
    except ValueError:
        return None


def _bets_of(node: Mapping) -> List[str]:
    return [a for a in node.get("actions", ()) if isinstance(a, str) and a.startswith("BET ")]


def _decision_bet_node(dump: Mapping) -> Optional[Mapping]:
    """The node, from the root following `CHECK`, where a `BET` is offered (the decision street's bet)."""
    node: Optional[Mapping] = dump
    for _ in range(4):
        if not isinstance(node, Mapping) or node.get("node_type") != "action_node":
            return None
        if _bets_of(node):
            return node
        node = (node.get("childrens") or {}).get("CHECK")
    return None


def _nearest_bet(node: Mapping, bet_bb: float) -> Optional[str]:
    bets = [(abs(_amount(a) / SCALE - bet_bb), a) for a in _bets_of(node) if _amount(a) is not None]
    return min(bets)[1] if bets else None


def amount_gap_bb(dump: Mapping, bet_bb: float) -> float:
    """The gap, in BB, between the BET of the decision street found in the dump (the one nearest the raw bet: the solver also
    offers the all-in as a bet) and the raw bet. `inf` when no bet is found."""
    node = _decision_bet_node(dump)
    action = _nearest_bet(node, bet_bb) if node is not None else None
    return float("inf") if action is None else abs(_amount(action) / SCALE - bet_bb)


def _exploitability_logged(log_text: str) -> bool:
    try:
        return solver_io.read_progress(log_text) is not None
    except solver_io.SolverFormatError:
        return False


def responder_allin_count(dump: Mapping, bet_bb: float, stack_bb: float) -> int:
    """How many RAISE lines of the responder's node (the one that faces the BET nearest `bet_bb`) are equal to the whole stack. The
    run asserts it is exactly 1 on every tree whose bet is below the stack (I2): the explicit all-in of the responder is written
    once, or the 100 % raise already reaches the stack and the solver keeps ONE all-in line, never zero and never two."""
    node = _decision_bet_node(dump)
    action = _nearest_bet(node, bet_bb) if node is not None else None
    responder = (node.get("childrens") or {}).get(action) if action else None
    if not isinstance(responder, Mapping):
        return 0
    stack = _amount_units(stack_bb)
    return sum(1 for a in responder.get("actions", ()) if _is_raise_to(a, stack))


def smoke_checks(dump: Mapping, *, street: str, log_text: str, stack_bb: float = SMOKE_STACK_BB) -> dict:
    """The five checks of the smoke on a parsed dump (reads `node_type`, `player`, `actions`, `childrens` only):
    `amount_ok` (the raw bet within `AMOUNT_TOLERANCE_BB` on the real amounts), `root_readable`, `allin_once` (exactly one raise
    to the whole stack at the responder node), `bettor_second` (the root is the responder's check, the bettor acts after it),
    `exploitability_logged`; `ok` is their conjunction. When the root is unreadable the three checks that need the tree are `None`
    (not evaluable) and the log is judged only when the solver wrote one."""
    if street not in STREETS:
        raise ValueError(f"unknown street {street!r} (expected among {list(STREETS)})")
    readable = (
        isinstance(dump, Mapping) and dump.get("node_type") == "action_node" and isinstance(dump.get("actions"), list)
        and isinstance(dump.get("childrens"), Mapping)
    )
    logged = _exploitability_logged(log_text)
    if not readable:
        return {
            "amount_ok": None, "root_readable": False, "allin_once": None, "bettor_second": None,
            "exploitability_logged": logged if log_text.strip() else None, "ok": False, "street": street,
        }
    bet_node = _decision_bet_node(dump)
    amount_ok = bet_node is not None and amount_gap_bb(dump, SMOKE_BET_BB) <= AMOUNT_TOLERANCE_BB + 1e-9
    allin_once = bet_node is not None and responder_allin_count(dump, SMOKE_BET_BB, stack_bb) == 1
    bettor_second = (
        dump.get("player") == solver_io.OOP and not _bets_of(dump) and "CHECK" in dump["actions"]
        and bet_node is not None and bet_node is not dump and bet_node.get("player") == solver_io.IP
    )
    result = {
        "amount_ok": bool(amount_ok), "root_readable": True, "allin_once": bool(allin_once), "bettor_second": bool(bettor_second),
        "exploitability_logged": logged, "street": street,
    }
    result["ok"] = all(result[k] for k in ("amount_ok", "root_readable", "allin_once", "bettor_second", "exploitability_logged"))
    return result


def _amount_units(bb: float) -> float:
    return bb * SCALE


def _is_raise_to(action, stack_units: float) -> bool:
    amount = _amount(action) if isinstance(action, str) and action.startswith("RAISE ") else None
    return amount is not None and abs(amount - stack_units) < 0.5


_OTHER_CHECKS = ("amount_ok", "allin_once", "bettor_second", "exploitability_logged")


def scope_from_smoke(turn_checks: Mapping, river_checks: Mapping) -> str:
    """`turn+river` when both smokes pass; `turn-only` when the turn passes and the river fails by its unreadable ROOT alone (no
    other check evaluated to False); anything else raises `SmokeStop` (no fallback variant exists)."""
    if not turn_checks.get("ok"):
        raise SmokeStop(f"the turn smoke failed: {dict(turn_checks)}")
    if river_checks.get("ok"):
        return "turn+river"
    if river_checks.get("root_readable") is False and all(river_checks.get(k) is not False for k in _OTHER_CHECKS):
        return "turn-only"
    raise SmokeStop(f"the river smoke failed beside its root: {dict(river_checks)}")
