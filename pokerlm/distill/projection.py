"""Projection of a solved node onto the token vocabulary of the model.

The solver speaks in amounts; the model speaks in tokens. `project` maps every action of a node to its token
(`token_of`), SUMS the probabilities of the actions that share a token, and reports the mass that lands on a
token the engine does not offer (`outside`): such an item is discarded and counted, never renormalised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from pokerlm.table.sizing import amount_to_token

DIRECT_TOKENS = {"fold": "f", "check": "x", "call": "c", "allin": "a"}
AGGRESSIVE_KINDS = ("bet", "raise")


@dataclass
class SolvedNode:
    """One decision node of a solved tree, in the vocabulary of amounts.

    * `pot_bb`: the node pot (`Engine.snapshot` convention: street bets included);
    * `to_call_bb`: what the actor must add to call;
    * `stack_bb`: the street ceiling of the actor (the `bb_stack` handed to `sizing.amount_to_token`);
    * `actions`: `[(kind, amount_bb | None)]`, kind in fold, check, call, bet, raise, allin; the amount of a
      bet or raise is a street total ("raise to");
    * `strategy`: `{combo: [probability of each action, aligned with actions]}`;
    * `reach`: probability of reaching the node under the equilibrium;
    * `range_weights`: `{combo: weight}`, the normalised range of the actor at the node (item draw only).
    """

    path: Tuple[str, ...]
    actor: str
    pot_bb: float
    to_call_bb: float
    stack_bb: float
    actions: List[Tuple[str, Optional[float]]]
    strategy: Dict[str, List[float]]
    reach: float
    range_weights: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Projection:
    """`P`: one key per legal token; `outside`: the mass projected on tokens that are not legal."""

    P: Dict[str, float]
    outside: Dict[str, float]

    @property
    def discarded(self) -> bool:
        return bool(self.outside)


def token_of(kind: str, amount_bb: Optional[float], *, pot_bb: float, stack_bb: float) -> str:
    """The token of one action. A kind outside the closed table is a `ValueError`."""
    if kind in DIRECT_TOKENS:
        return DIRECT_TOKENS[kind]
    if kind in AGGRESSIVE_KINDS:
        if amount_bb is None:
            raise ValueError(f"a {kind} needs an amount")
        return amount_to_token(kind, amount_bb, pot_bb=pot_bb, bb_stack=stack_bb)
    raise ValueError(f"unknown action kind {kind!r} (expected one of {sorted([*DIRECT_TOKENS, *AGGRESSIVE_KINDS])})")


def project(node: SolvedNode, combo: str, legal: Sequence[str]) -> Projection:
    """The distribution of `combo` at `node` over the legal tokens, probabilities of one token summed."""
    probabilities = node.strategy[combo]
    if len(probabilities) != len(node.actions):
        raise ValueError(
            f"strategy of {combo!r} has {len(probabilities)} probabilities for {len(node.actions)} actions"
        )
    legal_set = set(legal)
    P: Dict[str, float] = {token: 0.0 for token in legal}
    outside: Dict[str, float] = {}
    for (kind, amount), p in zip(node.actions, probabilities):
        token = token_of(kind, amount, pot_bb=node.pot_bb, stack_bb=node.stack_bb)
        if token in legal_set:
            P[token] += float(p)
        elif p > 0:
            outside[token] = outside.get(token, 0.0) + float(p)
    return Projection(P=P, outside=outside)


def count_discarded(projections: Sequence[Projection]) -> Tuple[int, int]:
    """`(total, discarded)`."""
    return len(projections), sum(1 for p in projections if p.discarded)


def merge_by_prompt(entries: Sequence[Tuple[str, Dict[str, float], float]]) -> Tuple[List[Tuple[str, Dict[str, float], float]], int]:
    """Entries of the same prompt are merged: `P` is the weighted mean, the weight is the sum.

    Returns the merged entries (first-seen order) and the number of prompts that were seen more than once."""
    groups: Dict[str, List[Tuple[Dict[str, float], float]]] = {}
    for prompt, P, weight in entries:
        groups.setdefault(prompt, []).append((P, weight))
    merged: List[Tuple[str, Dict[str, float], float]] = []
    colliding = 0
    for prompt, group in groups.items():
        if len(group) == 1:
            merged.append((prompt, group[0][0], group[0][1]))
            continue
        colliding += 1
        total = sum(w for _, w in group)
        tokens: List[str] = []
        for P, _ in group:
            tokens.extend(t for t in P if t not in tokens)
        if total > 0:
            mean = {t: sum(P.get(t, 0.0) * w for P, w in group) / total for t in tokens}
        else:
            mean = {t: sum(P.get(t, 0.0) for P, _ in group) / len(group) for t in tokens}
        merged.append((prompt, mean, total))
    return merged, colliding
