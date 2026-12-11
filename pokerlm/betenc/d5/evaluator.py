"""D5 evaluator (contract DC4): the values of the SOLVED profile, recomputed from the dump (no patch of the solver; the dump holds
no EV).

CONVENTION OF `Q` (A6). For a decision node `t` (the responder faces a bet): `R_t(h)` = OWN reach of the responder with hand `h`
(its range weight times the probability of its earlier actions, e.g. its check), `r_t(o)` = reach of the bettor with `o` (range
weight times the probability of the bet), `compat(h, o)` = no common card (board included), `Z_t = sum_h sum_o R_t(h) r_t(o)
compat(h, o)`, and

    `Q_t(a | h) = (1 / Z_t) sum_o r_t(o) compat(h, o) u_t(a, h, o)`,   `w_t(h) = R_t(h)`,   `Q_t(fold) = 0`,

`u` being the net gain, in BB, from the node under the PROFILE of the dump (the strategies of both players, not a best response),
counted from the fold: a call that wins gains `pot + bet`, a call that loses costs `bet`. `sum_h w_t(h) Q_t(a | h)` is then the
expected gain per REACHED decision of playing `a` with the whole range, whatever the scale of the ranges.

The values are computed by one backward pass per (node, player) that carries the OPPONENT's reach vector and returns a value
vector over the hands of the player (the counterfactual-value recursion); a showdown is evaluated by sorted ranking and cumulative
sums with card removal by inclusion-exclusion (`_Struct`), judged against brute force. Zero-sum accounting for the exploitability:
each player starts with HALF of the root pot committed, payoffs are net of that half.

CHANCE CONVENTION (I1). The river card of a turn node is dealt by a chance node. The GAME divides the sum over the cards by the number
of cards both hands leave in the deck, `52 - |board| - 4` (44 on a turn). The SOLVER divides by `possible_deals = 52 - |board| - 2`
(46 on a turn) whatever the hands (`PCfrSolver.cpp:229,328`, `BestResponse.cpp:118,170`, `GameTree.cpp:97,418`): the profile it resolves is
an equilibrium of THAT game, in which every river value is scaled by `44 / 46` against the values that end on the turn (a fold). Both
are available (`chance="game"` | `"solver"`, default `"game"`); the validity of the evaluator and the `Q` of the verdict are taken in the
SOLVER game (the one whose profile is the equilibrium), the `Q` of the real game are kept as a descriptive figure. A river root has no
chance node: both conventions agree there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pokerlm import equity as _equity
from pokerlm import eval7_c as _eval7_c
from pokerlm.distill import solver_io
from pokerlm.distill.solver_io import IP, OOP, SolverFormatError, StrategyBlock, canon_combo

SCALE = 100
CHANCE_CONVENTIONS = ("game", "solver")
DECK = tuple(r + s for r in solver_io.RANKS for s in solver_io.SUITS)
_CARD = {c: i for i, c in enumerate(DECK)}
_EPS = 1e-6


# ── cards and showdown ───────────────────────────────────────────────────────

def compatible(hand_a: Sequence[str], hand_b: Sequence[str], board: Sequence[str] = ()) -> bool:
    """No card is shared between the two hands and the board."""
    cards = list(hand_a) + list(hand_b) + list(board)
    return len(set(cards)) == len(cards)


def average_over_cards(per_card: Mapping[str, float], blocked) -> float:
    """Mean of the values over the cards NOT blocked (the river cards of a turn node)."""
    kept = [v for c, v in per_card.items() if c not in blocked]
    if not kept:
        raise ValueError("every card is blocked")
    return float(sum(kept) / len(kept))


def _scores(cards7: np.ndarray) -> np.ndarray:
    """A float score per row of 7 card indices, LARGER = better, whichever evaluator runs (`eval7_c`: class 1 is the best)."""
    if _eval7_c.is_available():
        return -_eval7_c.eval7_c(np.ascontiguousarray(cards7, dtype=np.uint8)).astype(np.float64)
    return _equity.eval7(np.ascontiguousarray(cards7, dtype=np.int64)).astype(np.float64)


def _hand_scores(board: Sequence[str], hands: Sequence[Sequence[str]]) -> np.ndarray:
    board_idx = [_equity.card_index(c) for c in board]
    rows = [[_equity.card_index(c) for c in h] + board_idx for h in hands]
    return _scores(np.array(rows, dtype=np.uint8).reshape(len(rows), 7))


def batch_showdown(board: Sequence[str], hands_a: Sequence[Sequence[str]], hands_b: Sequence[Sequence[str]]) -> np.ndarray:
    """`+1` when `a` wins, `0` on a split, `-1` when `b` wins, one per pair, for one board (5 cards)."""
    if len(board) != 5 or len(hands_a) != len(hands_b):
        raise ValueError("a showdown needs 5 board cards and as many hands on each side")
    return np.sign(_hand_scores(board, hands_a) - _hand_scores(board, hands_b)).astype(np.int8)


class _Struct:
    """Sorted ranking of the opponent's hands for one board and one side: `value(r)[h] = sum_{o compatible} r[o] sign(s_h - s_o)`
    by cumulative sums over the sorted strengths, the hands that share a card with `h` removed by inclusion-exclusion over the
    cards (the term of the identical combo has sign 0, so it needs no correction)."""

    def __init__(self, s_me, s_opp, cards_me, cards_opp):
        self.order = np.argsort(s_opp, kind="stable")
        ranked = s_opp[self.order]
        self.lo = np.searchsorted(ranked, s_me, "left")
        self.hi = np.searchsorted(ranked, s_me, "right")
        self.per_card = []
        for c in range(52):
            mine = np.flatnonzero((cards_me == c).any(axis=1))
            theirs = np.flatnonzero((cards_opp == c).any(axis=1))
            if not len(mine) or not len(theirs):
                continue
            theirs = theirs[np.argsort(s_opp[theirs], kind="stable")]
            ranked_c = s_opp[theirs]
            self.per_card.append((mine, theirs, np.searchsorted(ranked_c, s_me[mine], "left"), np.searchsorted(ranked_c, s_me[mine], "right")))

    def value(self, r: np.ndarray) -> np.ndarray:
        cs = np.concatenate(([0.0], np.cumsum(r[self.order])))
        v = cs[self.lo] - (cs[-1] - cs[self.hi])
        for mine, theirs, lo, hi in self.per_card:
            cc = np.concatenate(([0.0], np.cumsum(r[theirs])))
            v[mine] -= cc[lo] - (cc[-1] - cc[hi])
        return v


class _Hands:
    """The hands of a player: canonical combos with a positive weight and no card of the board."""

    def __init__(self, weights: Mapping[str, float], board: Sequence[str]):
        blocked = set(board)
        keyed: Dict[str, float] = {}
        for combo, w in weights.items():
            c = canon_combo(combo)
            if c in keyed:
                raise ValueError("duplicate combo in a range")
            if w > 0.0 and c[:2] not in blocked and c[2:] not in blocked:
                keyed[c] = float(w)
        if not keyed:
            raise ValueError("empty range")
        self.combos: List[str] = sorted(keyed)
        self.idx = {c: i for i, c in enumerate(self.combos)}
        self.weight = np.array([keyed[c] for c in self.combos])
        self.cards = np.array([[_CARD[c[:2]], _CARD[c[2:]]] for c in self.combos])
        self.inc = np.zeros((len(self.combos), 52))
        self.inc[np.arange(len(self.combos)), self.cards[:, 0]] = 1.0
        self.inc[np.arange(len(self.combos)), self.cards[:, 1]] = 1.0

    def __len__(self) -> int:
        return len(self.combos)


def _kind(action: str) -> str:
    return action.partition(" ")[0]


def _bb(action: str) -> float:
    return float(action.partition(" ")[2]) / SCALE


# ── the backward pass ────────────────────────────────────────────────────────

class _Eval:
    """One evaluation context: ranges, board, accounting; caches the strategy matrices and the showdown structures."""

    def __init__(self, board, pot_bb, stack_bb, range_ip, range_oop, chance: str = "game"):
        if chance not in CHANCE_CONVENTIONS:
            raise ValueError(f"unknown chance convention {chance!r} (expected among {list(CHANCE_CONVENTIONS)})")
        self.chance = chance
        self.board = list(board)
        if len(self.board) not in (4, 5):
            raise ValueError(f"a root needs 4 or 5 board cards, got {self.board!r}")
        self.pot = float(pot_bb)
        self.total_stack = self.pot / 2.0 + float(stack_bb)
        self.h = {IP: _Hands(range_ip, board), OOP: _Hands(range_oop, board)}
        self.same = {p: np.array([self.h[1 - p].idx.get(c, -1) for c in self.h[p].combos]) for p in (IP, OOP)}
        self._show: Dict[tuple, Tuple[_Struct, _Struct]] = {}
        self._sig: Dict[int, np.ndarray] = {}

    # strategy of the actor of `node` as a (hands x actions) matrix
    def sigma(self, node: Mapping, player: int) -> np.ndarray:
        block = node["strategy"]["strategy"]
        key = id(block)
        if key not in self._sig:
            if not isinstance(block, StrategyBlock):
                raise SolverFormatError("a strategy block is expected under 'strategy'")
            hands = self.h[player]
            rows = np.array([hands.idx.get(c, -1) for c in block.combos])
            if np.any(rows < 0):
                raise SolverFormatError("the strategy holds a combo outside the range of its player")
            if block.probs.shape[1] != len(node["actions"]):
                raise SolverFormatError("strategy width differs from the number of actions")
            sig = np.zeros((len(hands), block.probs.shape[1]))
            sig[rows] = block.probs
            self._sig[key] = sig
        return self._sig[key]

    def show(self, board5: Tuple[str, ...]) -> Tuple[_Struct, _Struct]:
        if board5 not in self._show:
            blocked = {_CARD[c] for c in board5}
            scores = []
            for p in (IP, OOP):
                hands = self.h[p]
                s = np.zeros(len(hands))
                ok = ~np.isin(hands.cards, list(blocked)).any(axis=1)
                if ok.any():
                    s[ok] = _hand_scores(board5, [[DECK[a], DECK[b]] for a, b in hands.cards[ok]])
                scores.append(s)
            self._show[board5] = (
                _Struct(scores[IP], scores[OOP], self.h[IP].cards, self.h[OOP].cards),
                _Struct(scores[OOP], scores[IP], self.h[OOP].cards, self.h[IP].cards),
            )
        return self._show[board5]

    def compat_sum(self, me: int, r: np.ndarray) -> np.ndarray:
        """`sum_o r[o] compat(h, o)` for every hand of `me`."""
        sums = self.h[1 - me].inc.T @ r
        cards = self.h[me].cards
        out = r.sum() - sums[cards[:, 0]] - sums[cards[:, 1]]
        same = self.same[me]
        return out + np.where(same >= 0, r[np.maximum(same, 0)], 0.0)

    # state: (board tuple, base, commit [ip, oop], checked); base = what each player has committed before the street
    def walk(self, node, st, r, me: int, br: bool) -> np.ndarray:
        if not r.any():
            return np.zeros(len(self.h[me]))
        if node.get("node_type") != "action_node":
            raise SolverFormatError(f"expected an action node, got {node.get('node_type')!r}")
        actor = int(node["player"])
        children = node.get("childrens") or {}
        sig = self.sigma(node, actor)
        if actor == me:
            vals = np.stack([self.act(a, children.get(a), st, r, me, br, actor) for a in node["actions"]], axis=1)
            return vals.max(axis=1) if br else (sig * vals).sum(axis=1)
        total = np.zeros(len(self.h[me]))
        for i, a in enumerate(node["actions"]):
            ri = r * sig[:, i]
            if ri.any():
                total += self.act(a, children.get(a), st, ri, me, br, actor)
        return total

    def act(self, action, child, st, r, me, br, actor) -> np.ndarray:
        board, base, commit, checked = st
        kind, commit = _kind(action), list(commit)
        if kind == "FOLD":
            amount = base + commit[actor]
            return self.compat_sum(me, r) * (-amount if actor == me else amount)
        if kind in ("BET", "RAISE"):
            commit[actor] = _bb(action)
            return self.walk(child, (board, base, commit, False), r, me, br)
        if kind == "CHECK" and not checked:
            return self.walk(child, (board, base, commit, True), r, me, br)
        if kind == "CALL":
            commit[actor] = max(commit)
        elif kind != "CHECK":
            raise SolverFormatError(f"unknown action {action!r}")
        return self.close(child, board, base + max(commit), r, me, br)

    def close(self, child, board: tuple, paid: float, r, me, br) -> np.ndarray:
        """The street is over: each player has put `paid` in. River: showdown. Turn: the river card is dealt (a decision follows
        unless a player is all-in)."""
        if len(board) == 5:
            return paid * self.show(board)[me].value(r)
        runout = paid >= self.total_stack - _EPS or child is None or child.get("node_type") != "chance_node"
        dealcards = {} if runout else (child.get("dealcards") or {})
        total = np.zeros(len(self.h[me]))
        n_cards = 0
        for card in DECK:
            if card in board:
                continue
            n_cards += 1
            c = _CARD[card]
            r_c = r * (self.h[1 - me].cards != c).all(axis=1)
            sub = dealcards.get(card)
            if sub is not None and sub.get("node_type") == "action_node":
                v = self.walk(sub, (board + (card,), paid, [0.0, 0.0], False), r_c, me, br)
            else:
                v = paid * self.show(board + (card,))[me].value(r_c)
            total += v * (self.h[me].cards != c).all(axis=1)
        return total / chance_divisor(len(board), self.chance)


def chance_divisor(board_size: int, chance: str) -> int:
    """Cards the sum over the river cards is divided by: `52 - board - 4` (the game) or `52 - board - 2` (the solver)."""
    if chance not in CHANCE_CONVENTIONS:
        raise ValueError(f"unknown chance convention {chance!r} (expected among {list(CHANCE_CONVENTIONS)})")
    return len(DECK) - board_size - (4 if chance == "game" else 2)


# ── nodes ────────────────────────────────────────────────────────────────────

@dataclass
class NodeRecord:
    """The compact record of one decision node (a responder facing a bet)."""

    actions: List[str]
    w: Dict[str, float]
    Q: Dict[str, Dict[str, float]]
    strategy: Dict[str, List[float]]
    bet_action: str = ""
    bet_bb: float = 0.0
    z: float = 0.0
    responder: int = OOP
    extra: dict = field(default_factory=dict)

    def value(self, action: str) -> float:
        """`sum_h w(h) Q(a | h)`: BB per reached decision."""
        return float(sum(self.w[h] * self.Q[action][h] for h in self.w))


def counterfactual_q(R: np.ndarray, r: np.ndarray, compat: np.ndarray, u: Mapping[str, np.ndarray]):
    """`(Q, Z)` of the convention above from explicit matrices: `R` (H,), `r` (O,), boolean `compat` (H, O), `u[a]` (H, O)."""
    weights = compat * r[None, :]
    z = float((R * weights.sum(axis=1)).sum())
    return {a: (weights * m).sum(axis=1) / z for a, m in u.items()}, z


def _decision_sites(dump: Mapping):
    """`(bettor, responder, node holding the bets, check-prefix?)`: the root holds the bets (the bettor is first), or the root is
    the responder's check and the bets are in its `CHECK` child (the bettor is second)."""
    root_player = int(dump["player"])
    if any(_kind(a) == "BET" for a in dump["actions"]):
        return root_player, 1 - root_player, dump, False
    child = (dump.get("childrens") or {}).get("CHECK")
    if child is None or not any(_kind(a) == "BET" for a in child["actions"]):
        raise SolverFormatError("no bet on the decision street")
    return int(child["player"]), root_player, child, True


def evaluate_nodes(
    dump: Mapping, *, board: Sequence[str], pot_bb: float, stack_bb: float, range_ip: Mapping[str, float],
    range_oop: Mapping[str, float], bet_bb: Optional[float] = None, tolerance_bb: float = 0.02, chance: str = "game",
) -> List[NodeRecord]:
    """One record per node where the responder faces a bet (the bet nearest `bet_bb` only, when it is given: the solver also
    offers the all-in as a bet). The root of `dump` is the start of the decision street."""
    ev = _Eval(board, pot_bb, stack_bb, range_ip, range_oop, chance)
    bettor, responder, holder, checked_first = _decision_sites(dump)
    base = ev.pot / 2.0
    R = ev.h[responder].weight.copy()
    if checked_first:
        R = R * ev.sigma(dump, responder)[:, dump["actions"].index("CHECK")]
    bet_actions = [a for a in holder["actions"] if _kind(a) == "BET"]
    if bet_bb is not None:
        bet_actions = [min(bet_actions, key=lambda a: abs(_bb(a) - bet_bb))]
        if abs(_bb(bet_actions[0]) - bet_bb) > tolerance_bb:
            raise SolverFormatError(f"no bet within {tolerance_bb} BB of {bet_bb}: {holder['actions']}")
    sig_b = ev.sigma(holder, bettor)
    out: List[NodeRecord] = []
    for bet in bet_actions:
        node = holder["childrens"][bet]
        r = ev.h[bettor].weight * sig_b[:, holder["actions"].index(bet)]
        commit = [0.0, 0.0]
        commit[bettor] = _bb(bet)
        st = (tuple(board), base, commit, False)
        z = float(R @ ev.compat_sum(responder, r))
        rc = ev.compat_sum(responder, r)
        sig = ev.sigma(node, responder)
        q: Dict[str, Dict[str, float]] = {}
        hands = ev.h[responder].combos
        live = [i for i in range(len(hands)) if R[i] > 0.0]
        for i_a, action in enumerate(node["actions"]):
            if _kind(action) == "FOLD":
                vec = np.zeros(len(hands))
            else:
                child = (node.get("childrens") or {}).get(action)
                vec = (ev.act(action, child, st, r, responder, False, responder) + (base + commit[responder]) * rc) / z
            q[action] = {hands[i]: float(vec[i]) for i in live}
        out.append(NodeRecord(
            actions=list(node["actions"]), w={hands[i]: float(R[i]) for i in live}, Q=q,
            strategy={hands[i]: [float(p) for p in sig[i]] for i in live}, bet_action=bet, bet_bb=_bb(bet), z=z,
            responder=responder,
        ))
    return out


def exploitability_pct(
    dump: Mapping, *, board: Sequence[str], pot_bb: float, stack_bb: float, range_ip: Mapping[str, float],
    range_oop: Mapping[str, float], chance: str = "game",
) -> float:
    """`(BR_0 + BR_1) / 2 / pot x 100`, zero-sum convention (each player starts with half of the pot committed)."""
    ev = _Eval(board, pot_bb, stack_bb, range_ip, range_oop, chance)
    st = (tuple(board), ev.pot / 2.0, [0.0, 0.0], False)
    total = 0.0
    for me in (IP, OOP):
        mine = ev.h[me].weight
        value = ev.walk(dump, st, ev.h[1 - me].weight, me, True)
        total += float(mine @ value) / float(mine @ ev.compat_sum(me, ev.h[1 - me].weight))
    return total / 2.0 / ev.pot * 100.0
