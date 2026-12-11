"""D5 pairs (contract DC2): the PRIMARY pair of a group is random; the most-spread pair is descriptive only.

For the pair `k` of the salvo `salt` (`main`, `pilot`) of group `g`, the decisions of the group are ranked by
`sha256(f"{D5_PAIR_SEED}|{salt}|{g}|{k}|{key}")` ascending (`key` = the decision key tuple formatted by the f-string) and A, B are
the first two: a draw without replacement, A before B. When `repr(A.raw) == repr(B.raw)` the pair costs 0 with NO tree and still
counts in the mean. The extreme pair (argmax of `extreme_score`) never enters the estimator.
"""

from __future__ import annotations

import hashlib
from itertools import combinations
from typing import Callable, FrozenSet, Iterable, List, Sequence, Tuple

from pokerlm.benchhu import collide
from pokerlm.betenc.d5.constants import D5_PAIR_SEED

#: The draw index explored by `draw_pairs` before it gives up (a group with fewer couples than requested returns fewer pairs).
MAX_TRIES = 2000


def rank_of(salt: str, group: int, k: int, key: tuple) -> str:
    return hashlib.sha256(f"{D5_PAIR_SEED}|{salt}|{group}|{k}|{key}".encode("utf-8")).hexdigest()


def draw_pair(keys: Iterable[tuple], *, salt: str, group: int, k: int) -> Tuple[tuple, tuple]:
    ranked = sorted(keys, key=lambda key: rank_of(salt, group, k, key))
    if len(ranked) < 2:
        raise ValueError(f"group {group}: a pair needs two decisions, got {len(ranked)}")
    return ranked[0], ranked[1]


def draw_pairs(
    keys: Sequence[tuple], *, salt: str, group: int, n: int, exclude: FrozenSet[frozenset] = frozenset(),
) -> List[Tuple[int, tuple, tuple]]:
    """`k = 0, 1, ...` in order; a draw whose UNORDERED couple is in `exclude` is skipped; the first `n` are kept."""
    out: List[Tuple[int, tuple, tuple]] = []
    for k in range(MAX_TRIES):
        if len(out) >= n:
            break
        a, b = draw_pair(keys, salt=salt, group=group, k=k)
        if frozenset((a, b)) in exclude:
            continue
        out.append((k, a, b))
    return out


def cost_of_pair(a: collide.Decision, b: collide.Decision, solve: Callable[[collide.Decision, collide.Decision], float]) -> Tuple[float, bool]:
    """`(cost, identical)`. Identical raw histories: `(0.0, True)` and `solve` is never called."""
    if repr(a.raw) == repr(b.raw):
        return 0.0, True
    return float(solve(a, b)), False


def extreme_score(a: collide.Decision, b: collide.Decision) -> float:
    """`max(|d cote| / 0.02, |d tapis| / 20 BB, 1 if the masks differ)`."""
    return max(
        abs(a.cote - b.cote) / collide.COTE_THRESHOLD,
        abs(a.tapis - b.tapis) / collide.STACK_THRESHOLD,
        1.0 if a.can_raise != b.can_raise else 0.0,
    )


def _order(d: collide.Decision) -> tuple:
    return (d.amount, repr(d.raw), d.key)


def extreme_pair(members: Sequence[collide.Decision]) -> Tuple[collide.Decision, collide.Decision]:
    """The unordered pair of maximal score; ties by the smallest `(A.amount, repr(A.raw), A.key, B.amount, repr(B.raw), B.key)`,
    `A` being the member with the smaller `(amount, repr(raw), key)`."""
    best = None
    best_rank = None
    for x, y in combinations(members, 2):
        a, b = (x, y) if _order(x) <= _order(y) else (y, x)
        score = extreme_score(a, b)
        rank = (-score, *_order(a), *_order(b))
        if best_rank is None or rank < best_rank:
            best, best_rank = (a, b), rank
    if best is None:
        raise ValueError("an extreme pair needs two members")
    return best


def estimator_inputs(results: Iterable) -> list:
    """Only the results of role `main` feed the estimator (never `pilot`, never `extreme`)."""
    return [r for r in results if r.role == "main"]
