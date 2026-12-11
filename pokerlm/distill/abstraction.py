"""The betting abstraction of the experiment and the exact tree of the three frozen lines.

Bets are {33, 67, 100 %} of the node pot, raises {50, 100 %} of the pot after a call; one raise per street
(after it, fold or call only). The module re-enumerates the tree BY PATH so the collision law of the
pre-registration (`[abstraction]`) is a computation, not a claim, and phase 4 reuses `enumerate_tree`'s
rules on the real amounts of the solver.

Exact tree. The root is the turn of a frozen line. An OPEN node (first actor, or second after a check):
check | bet 33 %, 67 %, 100 % of the node pot | all-in; a bet that reaches the street ceiling IS the
all-in. Facing a bet `b` (node pot `N`, the bet included): fold | call | raise-to `b + f (N + b)` for f in
{0.5, 1.0} | all-in; no raise when the bettor is all-in; a raise that reaches the ceiling is the all-in.
Facing the raise: fold | call. A call that does not exhaust a stack closes the street; the river (open
node, same actors) is entered from a turn node that ends the street; the river is the last street. A node
exists only inside the window (`20 <= pot <= 80`, street bets included): a subtree above it is never entered.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from pokerlm.lang.buckets import BB_BUCKETS
from pokerlm.table.sizing import amount_to_token, legal_sizing_tokens

from .projection import token_of

BET_FRACTIONS: Tuple[float, ...] = (0.33, 0.67, 1.0)
RAISE_FRACTIONS: Tuple[float, ...] = (0.5, 1.0)
WINDOW: Tuple[float, float] = (20.0, 80.0)

# Roots of the three frozen lines: (pot of the turn root, street ceiling), in BB.
_ROOTS = {"L1": (20.0, 190.0), "L2": (35.0, 182.5), "L3": (60.0, 170.0)}
_EPS = 1e-9
_ENGINE_EPS = 1e-6
_CONVENTIONS = ("snapshot", "token_to_amount")

# The grid of the pre-registration: 241 node pots (20..80, step 0.25) x faced bet of 33 / 67 / 100 % of the
# pre-bet pot.
_GRID_POTS = [20.0 + 0.25 * i for i in range(241)]
_GRID_FACED = (0.33, 0.67, 1.0)


def line_root(line: str) -> Tuple[float, float]:
    """`(pot_bb, stack_bb)` of the turn root of `L1`, `L2` or `L3`."""
    try:
        return _ROOTS[line]
    except KeyError:
        raise ValueError(f"unknown line {line!r} (expected one of {sorted(_ROOTS)})") from None


def raise_to(pot_bb: float, faced_bb: float, fraction: float, convention: str = "snapshot") -> float:
    """The raise-to amount; `pot_bb` is the node pot, the faced bet included.

    `"snapshot"`: `faced + f (pot + faced)` (call, then bet `f` of the pot thus formed);
    `"token_to_amount"`: `faced + f (pot + 2 faced)` (the `p`-unit rule of `sizing.token_to_amount_bb`)."""
    if convention == "snapshot":
        return faced_bb + fraction * (pot_bb + faced_bb)
    if convention == "token_to_amount":
        return faced_bb + fraction * (pot_bb + 2.0 * faced_bb)
    raise ValueError(f"unknown convention {convention!r} (expected one of {_CONVENTIONS})")


def raise_tokens(pot_bb: float, faced_bb: float, fractions: Sequence[float] = RAISE_FRACTIONS, convention: str = "snapshot") -> List[str]:
    """The token of each raise, through `sizing.amount_to_token` (no ceiling known on the grid)."""
    return [
        amount_to_token("raise", raise_to(pot_bb, faced_bb, f, convention), pot_bb=pot_bb, bb_stack=None)
        for f in fractions
    ]


def _grid(fractions: Sequence[float], convention: str):
    for pot in _GRID_POTS:
        for faced_fraction in _GRID_FACED:
            faced = faced_fraction * pot / (1.0 + faced_fraction)
            yield pot, faced


def raise_grid_collisions(fractions: Sequence[float] = RAISE_FRACTIONS, convention: str = "snapshot") -> Tuple[int, int]:
    """`(points where two raises share a token, points)` on the 723-point grid."""
    collisions = points = 0
    for pot, faced in _grid(fractions, convention):
        tokens = raise_tokens(pot, faced, fractions, convention)
        points += 1
        collisions += len(set(tokens)) < len(tokens)
    return collisions, points


def min_raise_ratio(fractions: Sequence[float] = RAISE_FRACTIONS, convention: str = "snapshot") -> float:
    """The smallest ratio (larger raise / smaller raise) of the two raises over the grid."""
    smallest = float("inf")
    for pot, faced in _grid(fractions, convention):
        amounts = sorted(raise_to(pot, faced, f, convention) for f in fractions)
        smallest = min(smallest, amounts[-1] / amounts[0])
    return smallest


def max_cell_ratio() -> float:
    """The largest upper / lower ratio of a bucket cell in the reachable range.

    Between buckets `a < b` the cell boundary is `2ab / (a + b)` (relative distance); the first bucket has no
    lower neighbour and the last (200x) is unreachable under a 200 BB ceiling, so interior cells only:
    the widest is the cell of `120x`, [96, 150]."""
    values = [v for v, _ in BB_BUCKETS]
    best = 0.0
    for i in range(1, len(values) - 1):
        lower = 2 * values[i - 1] * values[i] / (values[i - 1] + values[i])
        upper = 2 * values[i] * values[i + 1] / (values[i] + values[i + 1])
        best = max(best, upper / lower)
    return best


@dataclass(frozen=True)
class TreeNode:
    """One decision node of the exact tree.

    `path`: the action labels from the root (`x`, `c`, `a`, `b33`, `r50`...; the street change is implied),
    unique per node; `role`: opens | facing_bet | facing_raise; `actor`: `BB` (first to act after the flop)
    or `SB`; `pot_bb`: the node pot, street bets included; `to_call_bb`; `stack_bb`: the street ceiling;
    `actions`: `[(kind, amount_bb | None)]`, the amount of a bet or raise being a street total; `tokens`:
    the token of each action; `legal`: the legal tokens of the engine at the node."""

    path: Tuple[str, ...]
    role: str
    street: str
    actor: str
    pot_bb: float
    to_call_bb: float
    stack_bb: float
    actions: List[Tuple[str, Optional[float]]]
    tokens: List[str]
    legal: List[str]


def _percent(fraction: float) -> str:
    return str(round(fraction * 100))


def enumerate_tree(
    line: str,
    raise_fractions: Sequence[float] = RAISE_FRACTIONS,
    bet_fractions: Sequence[float] = BET_FRACTIONS,
) -> List[TreeNode]:
    """Every decision node of the exact tree of `line` inside the window, depth first."""
    root_pot, root_stack = line_root(line)
    low, high = WINDOW
    out: List[TreeNode] = []

    def inside(pot: float) -> bool:
        return low - _EPS <= pot <= high + _EPS

    def emit(path, role, street, actor, pot, to_call, stack, legal, actions):
        tokens = [token_of(kind, amount, pot_bb=pot, stack_bb=stack) for kind, amount in actions]
        out.append(TreeNode(path, role, street, actor, pot, to_call, stack, actions, tokens, legal))

    def close_street(path, street, pot, stack):
        """A check-check or a call that leaves chips behind: the river opens after the turn."""
        if street == "turn" and stack > _ENGINE_EPS and inside(pot):
            open_node(path, "river", pot, stack, checked=False)

    def open_node(path, street, pot, stack, checked):
        actor, other = ("SB", "BB") if checked else ("BB", "SB")
        bets = [(f * pot, "b" + _percent(f)) for f in bet_fractions if f * pot < stack - _ENGINE_EPS]
        actions: List[Tuple[str, Optional[float]]] = [("check", None)]
        actions += [("bet", amount) for amount, _ in bets]
        actions.append(("allin", stack))
        legal = ["f", "x"] + legal_sizing_tokens("bet", min_raise_to_bb=1.0, bb_stack=stack)
        emit(path, "opens", street, actor, pot, 0.0, stack, legal, actions)
        if checked:
            close_street(path + ("x",), street, pot, stack)
        else:
            open_node(path + ("x",), street, pot, stack, checked=True)
        for amount, label in bets:
            facing_bet(path + (label,), street, pot, stack, amount, other)
        facing_bet(path + ("a",), street, pot, stack, stack, other)

    def facing_bet(path, street, pot_start, stack, bet, actor):
        pot = pot_start + bet
        if not inside(pot):
            return
        bettor_all_in = bet >= stack - _ENGINE_EPS
        actions: List[Tuple[str, Optional[float]]] = [("fold", None), ("call", bet)]
        raises: List[Tuple[float, str]] = []
        if bettor_all_in:
            legal = ["f", "c"]
        else:
            raises = [
                (raise_to(pot, bet, f), "r" + _percent(f))
                for f in raise_fractions
                if raise_to(pot, bet, f) < stack - _ENGINE_EPS
            ]
            actions += [("raise", amount) for amount, _ in raises]
            actions.append(("allin", stack))
            legal = ["f", "c"] + legal_sizing_tokens("raise", min_raise_to_bb=2.0 * bet, bb_stack=stack)
        emit(path, "facing_bet", street, actor, pot, bet, stack, legal, actions)
        if stack - bet > _ENGINE_EPS:
            close_street(path + ("c",), street, pot_start + 2.0 * bet, stack - bet)
        if not bettor_all_in:
            other = "SB" if actor == "BB" else "BB"
            for amount, label in raises:
                facing_raise(path + (label,), street, pot_start, stack, bet, amount, other)
            facing_raise(path + ("a",), street, pot_start, stack, bet, stack, other)

    def facing_raise(path, street, pot_start, stack, bet, raised, actor):
        pot = pot_start + bet + raised
        if not inside(pot):
            return
        to_call = raised - bet
        legal = ["f", "c"]
        if stack > raised + _ENGINE_EPS:
            legal += legal_sizing_tokens("raise", min_raise_to_bb=raised + to_call, bb_stack=stack)
        emit(path, "facing_raise", street, actor, pot, to_call, stack, legal, [("fold", None), ("call", to_call)])
        if stack - raised > _ENGINE_EPS:
            close_street(path + ("c",), street, pot_start + 2.0 * raised, stack - raised)

    open_node((), "turn", root_pot, root_stack, checked=False)
    return out


def _outside_legal(node: TreeNode) -> int:
    offered = set(getattr(node, "legal"))
    return sum(1 for token in node.tokens if token not in offered)


def tree_summary(line: str, raise_fractions: Sequence[float] = RAISE_FRACTIONS) -> Dict[str, int]:
    """Counts of the exact tree: nodes by role, actions, nodes with a token collision, tokens outside `legal`."""
    nodes = enumerate_tree(line, raise_fractions)
    return {
        "open_nodes": sum(1 for n in nodes if n.role == "opens"),
        "facing_bet_nodes": sum(1 for n in nodes if n.role == "facing_bet"),
        "facing_raise_nodes": sum(1 for n in nodes if n.role == "facing_raise"),
        "actions": sum(len(n.actions) for n in nodes),
        "collision_nodes": sum(1 for n in nodes if len(set(n.tokens)) < len(n.tokens)),
        "outside_legal": sum(_outside_legal(n) for n in nodes),
    }
