"""Adapter of the console solver: configuration writer and streaming reader of its JSON dump.

The solver is run as a separate local program (never linked, never redistributed); this module only writes
its input file and reads its output file. Nothing here starts a process or touches a path it was not given.

Units. The solver rounds every amount to an integer: the pot, the stack and the amounts are written in
hundredths of a big blind (`SCALE = 100`), and divided back when read; the residual rounding error is at
most 0.005 BB per amount.

Reading. The dump is large (hundreds of MB) and is never loaded as one Python object: it is memory-mapped and
walked token by token by a small recursive reader; a strategy block (`{combo: [p, ...]}`) is read straight
into a `numpy` matrix. Only the numeric content of the tree stays in memory.

Schema read (one action node)::

    {"actions": ["CHECK", "BET 1980.000000", ...], "childrens": {<action>: <node>}, "node_type": "action_node",
     "player": 0 | 1, "strategy": {"actions": [...], "strategy": {"AhKh": [p, ...]}}}

A chance node is `{"node_type": "chance_node", "deal_number": N, "dealcards": {"2c": <node>, ...}}` (the
cards of the board are listed too, and ignored); terminal nodes are absent. Player 1 is the first to act
after the flop (the big blind), player 0 the second (the small blind). The amount of a bet or raise is the
total committed by the actor on the street; an all-in is a bet or raise of exactly the street ceiling.
"""

from __future__ import annotations

import json
import mmap
import re
from functools import cached_property
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .items import AGGRESSIVE_PREFIXES, ROLES
from .projection import SolvedNode, token_of

SCALE = 100
WINDOW = (20.0, 80.0)
OOP, IP = 1, 0  # solver player indices
POSITION_OF = {OOP: "BB", IP: "SB"}
RANKS = "23456789TJQKA"
SUITS = "cdhs"
_EPS = 1e-6
# Amounts of the solver are rounded to 0.01 BB at every street step, so a node deep in the tree can sit a few
# hundredths away from the exact tree (computed without rounding): 0.005 BB per rounding, up to four roundings.
AMOUNT_TOLERANCE_BB = 0.02
_RIVER_CARDS_LEFT = 44  # river cards compatible with the two hands, for a given pair of disjoint combos


class SolverFormatError(ValueError):
    """The dump does not have the schema this adapter reads."""


# ------------------------------------------------------------------------------------------------ combos


def _code(card: str) -> int:
    if len(card) != 2 or card[0] not in RANKS or card[1] not in SUITS:
        raise SolverFormatError(f"not a card: {card!r}")
    return RANKS.index(card[0]) * 4 + SUITS.index(card[1])


_CANON: Dict[str, str] = {}


def canon_combo(raw: str) -> str:
    """The combo in the order of `ranges.all_combos` (higher card first), whatever the solver's order."""
    hit = _CANON.get(raw)
    if hit is None:
        a, b = raw[:2], raw[2:]
        if len(raw) != 4 or a == b:
            raise SolverFormatError(f"not a combo: {raw!r}")
        hit = a + b if _code(a) > _code(b) else b + a
        _CANON[raw] = hit
    return hit


# ------------------------------------------------------------------------------------------ configuration


def _range_text(weights: Dict[str, float]) -> str:
    """`combo:weight` pairs, weights normalised so that the largest is 1, in ascending combo order."""
    top = max(weights.values())
    if top <= 0.0:
        raise ValueError("empty range")
    return ",".join(f"{c}:{weights[c] / top:.9g}" for c in sorted(weights) if weights[c] > 0.0)


def config_text(
    *,
    pot_bb: float,
    stack_bb: float,
    board: Sequence[str],
    range_ip: Dict[str, float],
    range_oop: Dict[str, float],
    accuracy_pct: float,
    max_iteration: int,
    threads: int,
    print_interval: int,
    dump_file: str,
    dump_rounds: int = 2,
) -> str:
    """The input file of the console solver for one tree.

    `board`: flop then turn (4 cards, the root of the tree is the turn). Ranges: `{combo: weight}`, weights of
    any scale. Sizes: bet {33, 67, 100 %}, raise {50, 100 %} of the pot after the call, all-in, on both streets
    for both players, the `donk` sizes included (the first player to act on the river after a call on the turn)."""
    if len(board) != 4:
        raise ValueError(f"the root of a tree is a turn: 4 board cards expected, got {list(board)!r}")
    lines = [
        f"set_pot {round(pot_bb * SCALE)}",
        f"set_effective_stack {round(stack_bb * SCALE)}",
        f"set_board {','.join(board)}",
        f"set_range_ip {_range_text(range_ip)}",
        f"set_range_oop {_range_text(range_oop)}",
    ]
    for player in ("oop", "ip"):
        for street in ("turn", "river"):
            lines.append(f"set_bet_sizes {player},{street},bet,33,67,100")
            lines.append(f"set_bet_sizes {player},{street},raise,50,100")
            lines.append(f"set_bet_sizes {player},{street},donk,33,67,100")
            lines.append(f"set_bet_sizes {player},{street},allin")
    lines += [
        "set_allin_threshold 1.5",
        "build_tree",
        f"set_thread_num {int(threads)}",
        f"set_accuracy {accuracy_pct:g}",
        f"set_max_iteration {int(max_iteration)}",
        f"set_print_interval {int(print_interval)}",
        "set_use_isomorphism 0",
        "start_solve",
        f"set_dump_rounds {int(dump_rounds)}",
        f"dump_result {dump_file}",
    ]
    return "\n".join(lines) + "\n"


def read_progress(log_text: str) -> Optional[Dict[str, float]]:
    """The last checkpoint of `tmp_log.txt`: `{iteration, exploitability_pct, time_ms}` or `None` if empty.

    The solver spells the key `exploitibility`; it is a percentage of the pot."""
    last = None
    for line in log_text.splitlines():
        line = line.strip()
        if line:
            last = line
    if last is None:
        return None
    try:
        raw = json.loads(last)
        return {
            "iteration": int(raw["iteration"]),
            "exploitability_pct": float(raw["exploitibility"]),
            "time_ms": float(raw["time_ms"]),
        }
    except (ValueError, KeyError, TypeError) as exc:
        raise SolverFormatError(f"unreadable checkpoint line {last!r}: {exc}") from exc


# ------------------------------------------------------------------------------------------ streaming reader

_NUM = rb"-?[0-9][0-9eE.+\-]*"
_TOKEN = re.compile(
    rb'\s*(?:("(?:[^"\\]|\\.)*")|(\[\s*(?:' + _NUM + rb"\s*(?:,\s*" + _NUM + rb"\s*)*)?\])|(" + _NUM + rb")|(true|false|null)|([{}\[\],:]))"
)
_ROWS_START = re.compile(rb'\s*\{\s*"[2-9TJQKA][cdhs][2-9TJQKA][cdhs]"')
_ROW = re.compile(rb'\s*"([2-9TJQKA][cdhs][2-9TJQKA][cdhs])"\s*:\s*\[([^\]]*)\]\s*(,|\})')


class StrategyBlock:
    """`{combo: probabilities}` as a matrix: `combos[i]` (canonical) owns row `i` of `probs`."""

    __slots__ = ("combos", "probs")

    def __init__(self, combos: List[str], probs: np.ndarray):
        self.combos = combos
        self.probs = probs

    def __eq__(self, other) -> bool:
        return isinstance(other, StrategyBlock) and self.combos == other.combos and np.array_equal(self.probs, other.probs)

    __hash__ = None  # type: ignore[assignment]


class _Reader:
    def __init__(self, buf):
        self.buf = buf
        self.pos = 0

    def next(self) -> Tuple[str, object]:
        m = _TOKEN.match(self.buf, self.pos)
        if m is None:
            raise SolverFormatError(f"unreadable JSON at byte {self.pos}")
        self.pos = m.end()
        if m.group(1) is not None:
            return "s", json.loads(m.group(1))
        if m.group(2) is not None:
            return "a", json.loads(m.group(2))
        if m.group(3) is not None:
            number = m.group(3)
            return "n", int(number) if number.lstrip(b"-").isdigit() else float(number)
        if m.group(4) is not None:
            return "l", {b"true": True, b"false": False, b"null": None}[m.group(4)]
        return "p", m.group(5)

    def value(self):
        kind, tok = self.next()
        if kind == "p":
            if tok == b"{":
                return self.object()
            if tok == b"[":
                return self.array()
            raise SolverFormatError(f"unexpected {tok!r} at byte {self.pos}")
        return tok

    def array(self) -> list:
        out: list = []
        kind, tok = self.next()
        if (kind, tok) == ("p", b"]"):
            return out
        while True:
            if kind == "p" and tok == b"{":
                out.append(self.object())
            elif kind == "p" and tok == b"[":
                out.append(self.array())
            elif kind == "p":
                raise SolverFormatError(f"unexpected {tok!r} in an array at byte {self.pos}")
            else:
                out.append(tok)
            kind, tok = self.next()
            if (kind, tok) == ("p", b"]"):
                return out
            if (kind, tok) != ("p", b","):
                raise SolverFormatError(f"expected ',' or ']' at byte {self.pos}")
            kind, tok = self.next()

    def object(self) -> dict:
        out: dict = {}
        kind, tok = self.next()
        if (kind, tok) == ("p", b"}"):
            return out
        while True:
            if kind != "s":
                raise SolverFormatError(f"expected a key at byte {self.pos}")
            key = tok
            if self.next() != ("p", b":"):
                raise SolverFormatError(f"expected ':' at byte {self.pos}")
            if key == "strategy" and _ROWS_START.match(self.buf, self.pos):
                out[key] = self.rows()
            else:
                out[key] = self.value()
            kind, tok = self.next()
            if (kind, tok) == ("p", b"}"):
                return out
            if (kind, tok) != ("p", b","):
                raise SolverFormatError(f"expected ',' or '}}' at byte {self.pos}")
            kind, tok = self.next()

    def rows(self) -> StrategyBlock:
        """The block `{"AhKh": [p, ...], ...}` in one pass (the position is on its `{`)."""
        self.pos = self.buf.find(b"{", self.pos) + 1
        combos: List[str] = []
        flat: List[bytes] = []
        width = -1
        while True:
            m = _ROW.match(self.buf, self.pos)
            if m is None:
                raise SolverFormatError(f"unreadable strategy row at byte {self.pos}")
            self.pos = m.end()
            cells = m.group(2).split(b",")
            if width < 0:
                width = len(cells)
            elif len(cells) != width:
                raise SolverFormatError("strategy rows of different lengths")
            combos.append(canon_combo(m.group(1).decode("ascii")))
            flat.extend(cells)
            if m.group(3) == b"}":
                break
        probs = np.array(flat, dtype=np.float64).reshape(len(combos), width)
        return StrategyBlock(combos, probs)


def read_dump(path) -> dict:
    """The dump as nested dicts; strategy blocks are `StrategyBlock`. The file is memory-mapped, not read."""
    with open(path, "rb") as handle:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            reader = _Reader(buf)
            root = reader.value()
            tail = _TOKEN.match(buf, reader.pos)
            if tail is not None and tail.end() > reader.pos and tail.group(0).strip():
                raise SolverFormatError("data after the root of the dump")
    return root


def parse_dump_bytes(data: bytes) -> dict:
    """Same as `read_dump` for an in-memory text (tests)."""
    reader = _Reader(data)
    return reader.value()


# ------------------------------------------------------------------------------------------ adaptation


class RangePair:
    """The two initial ranges of a tree, and the card arithmetic that keeps the reach exact.

    `weights[player]` is `{combo: weight}` normalised to sum 1. `joint(a, b)` is the sum over the pairs of
    DISJOINT combos (the same two hands can never be dealt) of `a[c1] b[c2]`: by inclusion-exclusion over the
    cards, `Sa Sb - (sum_k A_k B_k - sum_c a_c b_c)`."""

    def __init__(self, range_ip: Dict[str, float], range_oop: Dict[str, float]):
        self.combos: Dict[int, List[str]] = {}
        self.index: Dict[int, Dict[str, int]] = {}
        self.w: Dict[int, np.ndarray] = {}
        self.inc: Dict[int, np.ndarray] = {}
        for player, rng in ((IP, range_ip), (OOP, range_oop)):
            keyed = {canon_combo(c): w for c, w in rng.items()}
            if len(keyed) != len(rng):
                raise ValueError("duplicate combo in a range")
            combos = sorted(keyed)
            if not combos:
                raise ValueError("empty range")
            raw = np.array([keyed[c] for c in combos], dtype=np.float64)
            self.combos[player] = combos
            self.index[player] = {c: i for i, c in enumerate(combos)}
            total = raw.sum()
            if total <= 0.0:
                raise ValueError("empty range")
            self.w[player] = raw / total
            inc = np.zeros((len(combos), 52))
            for i, c in enumerate(combos):
                inc[i, _code(c[:2])] = 1.0
                inc[i, _code(c[2:])] = 1.0
            self.inc[player] = inc
        both = [c for c in self.combos[IP] if c in self.index[OOP]]
        self._common_ip = np.array([self.index[IP][c] for c in both], dtype=np.int64)
        self._common_oop = np.array([self.index[OOP][c] for c in both], dtype=np.int64)
        self.z = self.joint(self.w[IP], self.w[OOP])

    def joint(self, a_ip: np.ndarray, a_oop: np.ndarray) -> float:
        shared_cards = float((self.inc[IP].T @ a_ip) @ (self.inc[OOP].T @ a_oop))
        same = float((a_ip[self._common_ip] * a_oop[self._common_oop]).sum())
        return float(a_ip.sum() * a_oop.sum() - (shared_cards - same))

    def blocked_by(self, player: int, card: str) -> np.ndarray:
        """Boolean mask of the combos of `player` that hold `card`."""
        return self.inc[player][:, _code(card)] > 0.0


class AdaptedNode:
    """One decision node of a solved tree, with everything the projection and the item draw need.

    `path`: labels from the turn root, unique per node (`x`, `c`, `a`, `b33`, `r50`, `d2c` for a river card);
    `tokens`: the tokens played from the root (without the dealt cards), to be replayed in an engine;
    `deals`: the river card, if any; `strategy_rows`: the matrix of the actor's strategy, `combos` its keys;
    `reach`: probability of reaching the node under the equilibrium (both hands drawn at random, the river
    card too); `rw`: the actor's range at the node, normalised to sum 1, aligned with `range_combos`."""

    def __init__(self, **fields):
        self.path: Tuple[str, ...] = fields["path"]
        self.tokens: Tuple[str, ...] = fields["tokens"]
        self.deals: Tuple[str, ...] = fields["deals"]
        self.street: str = fields["street"]
        self.role: str = fields["role"]
        self.actor: str = fields["actor"]
        self.player: int = fields["player"]
        self.pot_bb: float = fields["pot_bb"]
        self.to_call_bb: float = fields["to_call_bb"]
        self.stack_bb: float = fields["stack_bb"]
        self.actions: List[Tuple[str, Optional[float]]] = fields["actions"]
        self.action_tokens: List[str] = fields["action_tokens"]
        self.reach: float = fields["reach"]
        self.combos: List[str] = fields["combos"]
        self.probs: np.ndarray = fields["probs"]
        self.rw: np.ndarray = fields["rw"]
        self.range_combos: List[str] = fields["range_combos"]
        self.street_tokens: Tuple[str, ...] = fields["street_tokens"]

    @property
    def in_window(self) -> bool:
        return WINDOW[0] - _EPS <= self.pot_bb <= WINDOW[1] + _EPS

    @cached_property
    def range_weights(self) -> Dict[str, float]:
        """`{combo: weight}` of the actor's range at the node, positive weights only."""
        return {c: float(w) for c, w in zip(self.range_combos, self.rw) if w > 0.0}

    @cached_property
    def _row_of(self) -> Dict[str, int]:
        return {c: i for i, c in enumerate(self.combos)}

    def solved(self, combo: str) -> SolvedNode:
        """The node in the vocabulary of `projection.SolvedNode`, strategy of `combo` only."""
        row = self._row_of[combo]
        return SolvedNode(
            path=self.path,
            actor=self.actor,
            pot_bb=self.pot_bb,
            to_call_bb=self.to_call_bb,
            stack_bb=self.stack_bb,
            actions=list(self.actions),
            strategy={combo: [float(p) for p in self.probs[row]]},
            reach=self.reach,
            range_weights={combo: self.range_weights.get(combo, 0.0)},
        )


def _action(raw: str) -> Tuple[str, Optional[int]]:
    """`(kind, solver amount)` of an action string; a kind outside the closed table is an error."""
    head, _, rest = raw.partition(" ")
    table = {"CHECK": "check", "FOLD": "fold", "CALL": "call", "BET": "bet", "RAISE": "raise"}
    if head not in table:
        raise SolverFormatError(f"unknown action {raw!r} (expected one of {sorted(table)})")
    if head in ("BET", "RAISE"):
        try:
            amount = float(rest)
        except ValueError:
            raise SolverFormatError(f"action without an amount: {raw!r}") from None
        if abs(amount - round(amount)) > 1e-6:
            raise SolverFormatError(f"non-integer amount in {raw!r}: the solver is expected to round")
        return table[head], int(round(amount))
    if rest:
        raise SolverFormatError(f"unexpected amount in {raw!r}")
    return table[head], None


def _percent(x: float) -> str:
    return str(round(100.0 * x))


def adapt(root: dict, *, pot_bb: float, stack_bb: float, board: Sequence[str], pair: RangePair) -> List[AdaptedNode]:
    """Every decision node of a solved tree, depth first, with its pot, tokens, reach and ranges.

    `root`: the dump (`read_dump`); `pot_bb`, `stack_bb`: the turn root (pot and street ceiling in BB);
    `board`: the 4 turn cards; `pair`: the initial ranges. Raises `SolverFormatError` when the dump does not
    follow the schema (unknown action, strategy of a combo outside the range, probabilities not summing to 1)."""
    out: List[AdaptedNode] = []
    board_cards = set(board)
    pot0 = round(pot_bb * SCALE)
    stack0 = round(stack_bb * SCALE)

    def walk_action(node, street, start_pot, stack, commit, checked, path, tokens, street_tokens, deals, r, scale):
        if node.get("node_type") != "action_node":
            raise SolverFormatError(f"expected an action node, got {node.get('node_type')!r}")
        player = int(node["player"])
        other = 1 - player
        actions = [_action(a) for a in node["actions"]]
        block = node["strategy"]["strategy"]
        if not isinstance(block, StrategyBlock):
            raise SolverFormatError("a strategy block is expected under 'strategy'")
        if block.probs.shape[1] != len(actions):
            raise SolverFormatError(f"{block.probs.shape[1]} probabilities for {len(actions)} actions")
        sums = block.probs.sum(axis=1)
        if np.any(np.abs(sums - 1.0) > 1e-3):
            raise SolverFormatError(f"a strategy row does not sum to 1 (worst {float(np.abs(sums - 1.0).max()):.3g})")
        probs = block.probs / sums[:, None]
        idx = np.array([pair.index[player].get(c, -1) for c in block.combos], dtype=np.int64)
        if np.any(idx < 0):
            raise SolverFormatError("the strategy holds a combo outside the range of its player")
        pot_chips = start_pot + commit[0] + commit[1]
        to_call = max(commit) - commit[player]
        r_actor = r[player]
        total = float(r_actor.sum())
        reach = pair.joint(r[IP], r[OOP]) / pair.z * scale
        rw = r_actor / total if total > 0.0 else r_actor
        role = ROLES[min(sum(1 for t in street_tokens if t == "a" or t.startswith(AGGRESSIVE_PREFIXES)), 2)]
        pot_bb_node = pot_chips / SCALE
        stack_bb_node = stack / SCALE
        typed: List[Tuple[str, Optional[float]]] = []
        labels: List[str] = []
        for kind, amount in actions:
            if kind in ("bet", "raise"):
                if amount >= stack - 1e-9:
                    typed.append(("allin", stack / SCALE))
                    labels.append("a")
                elif kind == "bet":
                    typed.append(("bet", amount / SCALE))
                    labels.append("b" + _percent(amount / pot_chips))
                else:
                    f = (amount - to_call) / (pot_chips + to_call) if pot_chips + to_call > 0 else 0.0
                    typed.append(("raise", amount / SCALE))
                    labels.append("r" + _percent(f))
            elif kind == "call":
                typed.append(("call", to_call / SCALE))
                labels.append("c")
            elif kind == "check":
                typed.append(("check", None))
                labels.append("x")
            else:
                typed.append(("fold", None))
                labels.append("f")
        tokens_of = [token_of(k, a, pot_bb=pot_bb_node, stack_bb=stack_bb_node) for k, a in typed]
        out.append(
            AdaptedNode(
                path=path,
                tokens=tokens,
                deals=deals,
                street=street,
                role=role,
                actor=POSITION_OF[player],
                player=player,
                pot_bb=pot_bb_node,
                to_call_bb=to_call / SCALE,
                stack_bb=stack_bb_node,
                actions=typed,
                action_tokens=tokens_of,
                reach=reach,
                combos=block.combos,
                probs=probs,
                rw=rw,
                range_combos=pair.combos[player],
                street_tokens=street_tokens,
            )
        )
        for i, (raw, (kind, amount)) in enumerate(zip(node["actions"], actions)):
            if kind == "fold":
                continue
            child = node.get("childrens", {}).get(raw)
            if child is None:
                continue
            r_next = list(r)
            nxt = np.zeros_like(r_actor)
            nxt[idx] = r_actor[idx] * probs[:, i]
            r_next[player] = nxt
            token = tokens_of[i]
            new_path = path + (labels[i],)
            new_tokens = tokens + (token,)
            new_street_tokens = street_tokens + (token,)
            closes = False
            new_commit = list(commit)
            new_checked = checked
            if kind == "check":
                if checked:
                    closes = True
                new_checked = True
            elif kind == "call":
                new_commit[player] = max(commit)
                closes = True
            else:  # bet, raise
                new_commit[player] = amount
                new_checked = False
            if closes:
                walk_chance(child, street, start_pot, stack, new_commit, new_path, new_tokens, deals, r_next, scale)
            else:
                walk_action(
                    child, street, start_pot, stack, new_commit, new_checked, new_path, new_tokens, new_street_tokens, deals, r_next, scale
                )

    def walk_chance(node, street, start_pot, stack, commit, path, tokens, deals, r, scale):
        if street == "river":
            return  # the hand is over: showdown
        if node.get("node_type") != "chance_node":
            if node.get("node_type") == "action_node":
                raise SolverFormatError("an action node follows a closed turn: the tree is not the expected one")
            return
        dealcards = node.get("dealcards")
        if not dealcards:
            return
        new_start = start_pot + 2 * max(commit)
        new_stack = stack - max(commit)
        if new_stack <= 0:
            return  # all-in: the rest of the board is dealt without a decision
        for card, child in dealcards.items():
            if card in board_cards:
                continue
            r_next = [r[IP] * ~pair.blocked_by(IP, card), r[OOP] * ~pair.blocked_by(OOP, card)]
            if child.get("node_type") != "action_node":
                continue
            walk_action(
                child, "river", new_start, new_stack, [0, 0], False, path + ("d" + card,), tokens, (), deals + (card,), r_next,
                scale / _RIVER_CARDS_LEFT,
            )

    walk_action(root, "turn", pot0, stack0, [0, 0], False, (), (), (), (), [pair.w[IP], pair.w[OOP]], 1.0)
    return out


# ------------------------------------------------------------------------------------ checks on the tree


def raise_gaps(nodes: Sequence[AdaptedNode]) -> List[float]:
    """For every raise (all-in excluded): the gap in BB to the nearest of the two pre-registered amounts
    `bet + f (pot + bet)`, f in {0.5, 1.0}, `pot` being the node pot (the faced bet included)."""
    gaps: List[float] = []
    for n in nodes:
        for kind, amount in n.actions:
            if kind == "raise":
                faced = n.to_call_bb
                gaps.append(min(abs(amount - (faced + f * (n.pot_bb + faced))) for f in (0.5, 1.0)))
    return gaps


def window_nodes(nodes: Sequence[AdaptedNode]) -> List[AdaptedNode]:
    return [n for n in nodes if n.in_window]


def iter_actions(nodes: Sequence[AdaptedNode]) -> Iterator[Tuple[AdaptedNode, str, Tuple[str, Optional[float]]]]:
    for n in nodes:
        for token, action in zip(n.action_tokens, n.actions):
            yield n, token, action


def _action_key(entry) -> Tuple[str, float]:
    (kind, amount), _ = entry
    return kind, -1.0 if amount is None else round(amount, 1)


def compare_with_exact(nodes: Sequence[AdaptedNode], exact: Sequence) -> Dict:
    """Node by node comparison of a solved tree with `abstraction.enumerate_tree` (nodes inside the window).

    Nodes are matched by path, the river card being dropped from the solver path (every river card must give
    the same structure). Reports the nodes missing on either side, the nodes whose pot, call amount, ceiling,
    role, street, actor, actions, amounts or tokens differ (amounts within the rounding of the solver, 0.005 BB
    plus a margin), the largest amount gap, the raise-convention gap and the nodes that hold a token collision."""
    by_path = {tuple(n.path): n for n in exact}
    seen = set()
    mismatches: List[Dict] = []
    worst_gap = 0.0
    window = 0
    for n in nodes:
        if not n.in_window:
            continue
        window += 1
        key = tuple(label for label in n.path if not (label.startswith("d") and len(label) == 3))
        ref = by_path.get(key)
        if ref is None:
            mismatches.append({"path": " ".join(key), "field": "extra node"})
            continue
        seen.add(key)
        mine_actions = sorted(zip(n.actions, n.action_tokens), key=_action_key)
        exact_actions = sorted(zip(ref.actions, ref.tokens), key=_action_key)
        checks = {
            "role": (n.role, ref.role),
            "street": (n.street, ref.street),
            "actor": (n.actor, ref.actor),
            "kinds": ([a[0] for a, _ in mine_actions], [a[0] for a, _ in exact_actions]),
            "tokens": ([t for _, t in mine_actions], [t for _, t in exact_actions]),
        }
        for field, (mine, theirs) in checks.items():
            if mine != theirs:
                mismatches.append({"path": " ".join(key), "field": field, "solver": mine, "exact": theirs})
        for field, mine, theirs in (
            ("pot_bb", n.pot_bb, ref.pot_bb),
            ("to_call_bb", n.to_call_bb, ref.to_call_bb),
            ("stack_bb", n.stack_bb, ref.stack_bb),
        ):
            gap = abs(mine - theirs)
            worst_gap = max(worst_gap, gap)
            if gap > AMOUNT_TOLERANCE_BB:
                mismatches.append({"path": " ".join(key), "field": field, "solver": mine, "exact": theirs})
        for ((kind, a), _), ((_, b), _) in zip(mine_actions, exact_actions):
            if kind in ("bet", "raise", "allin") and a is not None and b is not None:
                gap = abs(a - b)
                worst_gap = max(worst_gap, gap)
                if gap > AMOUNT_TOLERANCE_BB:
                    mismatches.append({"path": " ".join(key), "field": "amount", "solver": a, "exact": b})
    missing = sorted(" ".join(k) for k in by_path if k not in seen)
    collisions = sum(1 for n in nodes if n.in_window and len(set(n.action_tokens)) < len(n.action_tokens))
    return {
        "solver_window_nodes": window,
        "exact_nodes": len(by_path),
        "missing": missing,
        "mismatches": mismatches,
        "max_gap_bb": worst_gap,
        "raise_convention_gap_bb": max(raise_gaps([n for n in nodes if n.in_window]), default=0.0),
        "collision_nodes": collisions,
    }
