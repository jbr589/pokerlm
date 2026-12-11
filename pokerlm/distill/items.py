"""The draw of the items of a tree, their category and their fields.

Per tree, `K = 48` (node, combo) pairs are drawn WITHOUT replacement in proportion to their play
probability (probability of reaching the node under the equilibrium times the normalised range weight of
the actor), with a seed derived from the tree.
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Sequence, Tuple

import numpy as np

K = 48
STREETS = ("turn", "river")
ROLES = ("opens", "facing_bet", "facing_raise")
BANDS = ("20-35", "35-55", "55-80")
CATEGORIES = tuple(f"{s}|{r}|{b}" for s in STREETS for r in ROLES for b in BANDS)
AGGRESSIVE_PREFIXES = ("b_", "r_")


def draw_seed(draw_seed: int, tree_id: str) -> int:
    """First 8 hex digits of `sha256("<draw_seed>|<tree_id>")`, read in base 16."""
    return int(hashlib.sha256(f"{draw_seed}|{tree_id}".encode("utf-8")).hexdigest()[:8], 16)


def play_weight(node, combo: str) -> float:
    """`reach x range weight`; 0 for a combo outside the range."""
    return node.reach * node.range_weights.get(combo, 0.0)


def candidates(nodes: Sequence) -> List[Tuple[str, str, float]]:
    """`(path text, combo, play weight)` of every combo of positive weight."""
    out: List[Tuple[str, str, float]] = []
    for node in nodes:
        path_text = " ".join(node.path)
        for combo in node.range_weights:
            weight = play_weight(node, combo)
            if weight > 0.0:
                out.append((path_text, combo, weight))
    return out


def draw_pairs(cands: Sequence[Tuple[str, str, float]], k: int, seed: int) -> List[Tuple[str, str]]:
    """`k` pairs without replacement, proportional to the weights.

    The candidates are sorted ascending by `(path text, combo)`, zero weights are dropped, and the indices
    are `numpy.random.default_rng(seed).choice(n, size=k, replace=False, p=weights / weights.sum())`. When at
    most `k` candidates have a positive weight, all of them are returned in ascending order."""
    ordered = sorted((c for c in cands if c[2] > 0.0), key=lambda c: (c[0], c[1]))
    if len(ordered) <= k:
        return [(path, combo) for path, combo, _ in ordered]
    weights = np.array([c[2] for c in ordered], dtype=np.float64)
    picked = np.random.default_rng(seed).choice(len(ordered), size=k, replace=False, p=weights / weights.sum())
    return [(ordered[i][0], ordered[i][1]) for i in picked]


def draw_tree_items(nodes: Sequence, tree_id: str, seed: int, k: int = K) -> List[Tuple[str, str]]:
    """The `k` pairs of a tree, with the seed of that tree."""
    return draw_pairs(candidates(nodes), k, draw_seed(seed, tree_id))


def pot_band(pot_bb: float) -> str:
    """`20-35`, `35-55` or `55-80`: lower bound included, upper excluded, the last band closed at 80."""
    if not 20.0 <= pot_bb <= 80.0:
        raise ValueError(f"pot {pot_bb} outside the window [20, 80]")
    if pot_bb < 35.0:
        return BANDS[0]
    if pot_bb < 55.0:
        return BANDS[1]
    return BANDS[2]


def role_of(street_tokens: Sequence[str]) -> str:
    """By the number of aggressive tokens (`b_*`, `r_*`, `a`) played on the street so far."""
    n = sum(1 for t in street_tokens if t == "a" or t.startswith(AGGRESSIVE_PREFIXES))
    return ROLES[min(n, 2)]


def category(street: str, role: str, pot_bb: float) -> str:
    """`"<street>|<role>|<band>"`; a value outside the closed vocabularies is a `ValueError`."""
    if street not in STREETS:
        raise ValueError(f"unknown street {street!r} (expected one of {STREETS})")
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r} (expected one of {ROLES})")
    return f"{street}|{role}|{pot_band(pot_bb)}"


def build_item(*, tree: str, cluster: str, path_text: str, combo: str, prompt: str, legal: Sequence[str], P: Sequence[float], pot_bb: float, street: str, role: str) -> Dict:
    """An item: `{id, cluster, tree, prompt, legal, P, category, pot_bb}`; the id is stable per (tree, path, combo)."""
    return {
        "id": hashlib.sha256(f"{tree}|{path_text}|{combo}".encode("utf-8")).hexdigest()[:16],
        "cluster": cluster,
        "tree": tree,
        "prompt": prompt,
        "legal": list(legal),
        "P": list(P),
        "category": category(street, role, pot_bb),
        "pot_bb": pot_bb,
    }
