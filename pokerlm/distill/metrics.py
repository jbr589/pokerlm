"""KL, TV, coarse KL, the marginal base and the reduction ratios.

All measures are taken at T = 1. `Q` is the softmax of the model restricted to the legal tokens of the item
and renormalised; `P` is the solver target projected on the same tokens. Arrays are aligned token by token.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

Q_FLOOR = 1e-12
COARSE = ("fold", "check/call", "bet/raise")


def q_from_logits(logits: Sequence[float], legal_mask: Sequence[bool]) -> np.ndarray:
    """Softmax at T = 1 over the legal tokens, zero elsewhere, summing to 1."""
    z = np.asarray(logits, dtype=np.float64)
    mask = np.asarray(legal_mask, dtype=bool)
    if not mask.any():
        raise ValueError("no legal token")
    shifted = np.where(mask, z, -np.inf)
    shifted = shifted - shifted.max()
    e = np.where(mask, np.exp(shifted), 0.0)
    return e / e.sum()


def kl(P: Sequence[float], Q: Sequence[float]) -> float:
    """`sum over P > 0 of P (ln P - ln max(Q, Q_FLOOR))`."""
    p = np.asarray(P, dtype=np.float64)
    q = np.maximum(np.asarray(Q, dtype=np.float64), Q_FLOOR)
    pos = p > 0
    return float(np.sum(p[pos] * (np.log(p[pos]) - np.log(q[pos]))))


def tv(P: Sequence[float], Q: Sequence[float]) -> float:
    """`0.5 sum |P - Q|`."""
    return float(0.5 * np.abs(np.asarray(P, dtype=np.float64) - np.asarray(Q, dtype=np.float64)).sum())


def mass_outside_support(P: Sequence[float], Q: Sequence[float]) -> float:
    """The mass `Q` puts where `P` is zero."""
    p = np.asarray(P, dtype=np.float64)
    q = np.asarray(Q, dtype=np.float64)
    return float(q[p == 0].sum())


def item_kl(P: Sequence[float], logits: Sequence[float], legal_mask: Sequence[bool]) -> float:
    """KL of a target against the masked softmax of the logits."""
    return kl(P, q_from_logits(logits, legal_mask))


def _coarse_class(token: str) -> int:
    if token == "f":
        return 0
    if token in ("x", "c"):
        return 1
    if token == "a" or token.startswith(("b_", "r_")):
        return 2
    raise ValueError(f"unknown token {token!r}: not fold, check/call, bet/raise")


def coarse_probs(P: Sequence[float], tokens: Sequence[str]) -> List[float]:
    """`[fold, check/call, bet/raise]`: `f`; `x`, `c`; `b_*`, `r_*` and the all-in `a`."""
    out = [0.0, 0.0, 0.0]
    for p, token in zip(P, tokens):
        out[_coarse_class(token)] += float(p)
    return out


def coarse_kl(P: Sequence[float], Q: Sequence[float], tokens: Sequence[str]) -> float:
    """KL on the three coarse classes."""
    return kl(coarse_probs(P, tokens), coarse_probs(Q, tokens))


def reduction(kl_theta: float, kl_ref: float) -> float:
    """`R = 1 - KL_theta / KL_ref`."""
    return 1.0 - kl_theta / kl_ref


def reduction_marginal(kl_theta: float, kl_m: float) -> float:
    """`R_marg`: the same formula against the marginal base."""
    return 1.0 - kl_theta / kl_m


class Marginal:
    """Mean target by (category x signature of the legal tokens), with two documented fallbacks: the mean of
    the category (a token absent from an item counting 0), then the uniform distribution on the legal tokens."""

    def __init__(self, cells: Dict[Tuple[str, Tuple[str, ...]], List[float]], categories: Dict[str, Dict[str, float]]):
        self._cells = cells
        self._categories = categories

    def predict(self, item: dict) -> List[float]:
        legal = list(item["legal"])
        cell = self._cells.get((item["category"], tuple(legal)))
        if cell is not None:
            return list(cell)
        mean = self._categories.get(item["category"])
        if mean is not None:
            raw = [mean.get(t, 0.0) for t in legal]
            total = sum(raw)
            if total > 0.0:
                return [x / total for x in raw]
        return [1.0 / len(legal)] * len(legal)


def fit_marginal(items: Sequence[dict]) -> Marginal:
    """The marginal base of the training items `{"category", "legal", "P"}`."""
    sums: Dict[Tuple[str, Tuple[str, ...]], np.ndarray] = {}
    counts: Dict[Tuple[str, Tuple[str, ...]], int] = {}
    cat_sums: Dict[str, Dict[str, float]] = {}
    cat_counts: Dict[str, int] = {}
    for item in items:
        legal = tuple(item["legal"])
        P = np.asarray(item["P"], dtype=np.float64)
        key = (item["category"], legal)
        sums[key] = sums.get(key, 0.0) + P
        counts[key] = counts.get(key, 0) + 1
        bucket = cat_sums.setdefault(item["category"], {})
        for token, p in zip(legal, P):
            bucket[token] = bucket.get(token, 0.0) + float(p)
        cat_counts[item["category"]] = cat_counts.get(item["category"], 0) + 1
    cells = {key: (sums[key] / counts[key]).tolist() for key in sums}
    categories = {c: {t: v / cat_counts[c] for t, v in bucket.items()} for c, bucket in cat_sums.items()}
    return Marginal(cells, categories)
