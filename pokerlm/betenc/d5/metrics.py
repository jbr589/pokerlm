"""D5 metrics per pair (contract DC5).

A SIDE is one tree of the pair at its decision node, projected on tokens: `{"w": {hand: w}, "Q": {token: {hand: q}}, "pi":
{token: {hand: p}}}`: `w` = own reach of the responder, `Q` = counterfactual values in BB, `pi` = the equilibrium policy. Actions are
matched by projected TOKEN; a token present in one tree only is outside the common term (reported apart).

`C_floor` (PRIMARY, in the verdict): `sum_h [ 1/2 max_a w_A Q_A + 1/2 max_a w_B Q_B - max_a 1/2 (w_A Q_A + w_B Q_B) ]` over the
common tokens: what an encoding that separates A and B would gain at this node. Jouet 2 (w_A = (0.8, 0.2), w_B = (0.2, 0.8); Q_A:
h1 (1, 0), h2 (0, 1); Q_B: h1 (0, 1), h2 (1, 0)): h1 = 1/2 0.8 + 1/2 0.2 - max(1/2 0.8, 1/2 0.2) = 0.1, h2 = 0.1, so `C_floor = 0.2`.
`C_cross` (reported, never in the verdict): `1/2 [L_A(pi_B) + L_B(pi_A)]`, `L_t(pi) = sum_h w_t [max_a Q_t - sum_a pi Q_t]`, `pi`
restricted to the common tokens and renormalised: jouet 2 gives `L_A(pi_B) = 0.8 + 0.2 = 1.0`, `C_cross = 1.0`.
"""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Sequence, Tuple

from pokerlm.benchhu import collide
from pokerlm.betenc.d5.constants import E1_TABLE  # noqa: F401  (re-exported: the table of the contract)

Side = Mapping[str, Mapping]


def merge_tokens(tokens: Sequence[str], q_row: Sequence[float], pi_row: Sequence[float]) -> Tuple[List[str], List[float], List[float]]:
    """Actions that share a token merge: `Q(token)` = the mean of their `Q` weighted by `pi` (uniform when the weights sum to 0),
    `pi(token)` = the sum. The order is that of the first appearance."""
    groups: Dict[str, List[int]] = {}
    for i, t in enumerate(tokens):
        groups.setdefault(t, []).append(i)
    out_t, out_q, out_p = [], [], []
    for t, idx in groups.items():
        mass = sum(pi_row[i] for i in idx)
        q = sum(pi_row[i] * q_row[i] for i in idx) / mass if mass > 0.0 else sum(q_row[i] for i in idx) / len(idx)
        out_t.append(t)
        out_q.append(q)
        out_p.append(mass)
    return out_t, out_q, out_p


def _common(a: Side, b: Side) -> List[str]:
    return sorted(set(a["Q"]) & set(b["Q"]))


def _hands(a: Side, b: Side) -> List[str]:
    return sorted(set(a["w"]) | set(b["w"]))


def _wq(side: Side, token: str, hand: str) -> float:
    return side["w"].get(hand, 0.0) * side["Q"][token].get(hand, 0.0)


def c_floor(a: Side, b: Side) -> float:
    tokens = _common(a, b)
    if not tokens:
        return 0.0
    total = 0.0
    for h in _hands(a, b):
        va = [_wq(a, t, h) for t in tokens]
        vb = [_wq(b, t, h) for t in tokens]
        total += 0.5 * max(va) + 0.5 * max(vb) - max(0.5 * (x + y) for x, y in zip(va, vb))
    return total


def _policy(side: Side, tokens: Sequence[str], hand: str) -> List[float]:
    row = [side["pi"].get(t, {}).get(hand, 0.0) for t in tokens]
    mass = sum(row)
    return [p / mass for p in row] if mass > 0.0 else [1.0 / len(tokens)] * len(tokens)


def _loss(side: Side, other: Side, tokens: Sequence[str]) -> float:
    total = 0.0
    for h, w in side["w"].items():
        q = [side["Q"][t].get(h, 0.0) for t in tokens]
        pi = _policy(other, tokens, h)
        total += w * (max(q) - sum(p * v for p, v in zip(pi, q)))
    return total


def c_cross(a: Side, b: Side) -> float:
    tokens = _common(a, b)
    if not tokens:
        return 0.0
    return 0.5 * (_loss(a, b, tokens) + _loss(b, a, tokens))


def pair_metrics(a: Side, b: Side) -> dict:
    return {
        "c_floor": c_floor(a, b), "c_cross": c_cross(a, b),
        "only_a": sorted(set(a["Q"]) - set(b["Q"])), "only_b": sorted(set(b["Q"]) - set(a["Q"])),
    }


def cost_pct_of_pot(c_bb: float, pot_a: float, pot_b: float) -> float:
    return c_bb / ((pot_a + pot_b) / 2.0) * 100.0


# ── policy gap (descriptive, never a criterion) ─────────────────────────────

def jsd(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    """Jensen-Shannon divergence in nats between two distributions over tokens."""
    total = 0.0
    for t in sorted(set(p) | set(q)):  # sorted: the float sum must not depend on the string hash seed (report.json is byte-reproducible)
        x, y = p.get(t, 0.0), q.get(t, 0.0)
        m = 0.5 * (x + y)
        if x > 0.0:
            total += 0.5 * x * math.log(x / m)
        if y > 0.0:
            total += 0.5 * y * math.log(y / m)
    return total


def coarse_of(token: str) -> str:
    if token == "f":
        return "fold"
    if token in ("c", "x"):
        return "check-call"
    return "bet-raise"


def _frequencies(side: Side, grain: str) -> Dict[str, float]:
    mass = sum(side["w"].values())
    out: Dict[str, float] = {}
    for t, row in side["pi"].items():
        key = t if grain == "fine" else coarse_of(t)
        out[key] = out.get(key, 0.0) + sum(side["w"].get(h, 0.0) * p for h, p in row.items()) / mass
    return out


def policy_jsd(a: Side, b: Side, grain: str) -> float:
    if grain not in ("fine", "coarse"):
        raise ValueError(f"unknown grain {grain!r} (expected 'fine' or 'coarse')")
    return jsd(_frequencies(a, grain), _frequencies(b, grain))


# ── the table E1 and the refined context ─────────────────────────────────────

def _label(amount: float, table: Sequence[float]) -> str:
    """Relative distance, a tie goes to the lower level (the table is ascending), `a` from 1.5 x the largest."""
    if amount >= table[-1] * collide.ALLIN_RATIO:
        return collide.ALLIN_LABEL
    best = min(table, key=lambda value: abs(amount - value) / value)
    return f"{best:.6g}x"


def refined_context(decision, table: Sequence[float] = E1_TABLE) -> tuple:
    """The `context_refined` of a `collide.Decision` under `table`, rebuilt from its raw history."""
    streets: List[list] = []
    last = None
    for street, kind, amount in decision.raw:
        if street != last:
            streets.append([])
            last = street
        if kind in ("b", "r"):
            label = _label(amount, table)
            streets[-1].append("a" if label == collide.ALLIN_LABEL else f"{kind}_{label}")
        else:
            streets[-1].append(kind)
    return decision.actor, tuple(tuple(s) for s in streets)


def share_removed_by_x2(pairs: Sequence[tuple], table: Sequence[float] = E1_TABLE) -> float:
    """`pairs = [(decision_a, decision_b, contribution)]`: the share of the contribution carried by the pairs whose refined
    contexts differ under `table` (the table x2, E1: the non-rounded `collide.REFINED_TABLE` is NOT E1)."""
    total = sum(c for _, _, c in pairs)
    if total <= 0.0:
        return 0.0
    return sum(c for a, b, c in pairs if refined_context(a, table) != refined_context(b, table)) / total
