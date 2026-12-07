"""Target metric, contrast and cluster bootstrap (pure numpy, no torch).

* item score `s_i = P_T(class of the oracle label | legal mask)`: the probabilities of the
  legal tokens are raised to `1/T` and renormalised (T = 0.8 is the policy actually played,
  T = 1 is secondary); class `fold` = {`f`}, class `continue` = {`c`, `a`, `r_*`};
* `target_score` = mean of the item scores; `role_scores` splits the items into the target
  class and the contrast (the opposite class), so that a bias towards one answer is visible;
* the bootstrap is **hierarchical**: clusters are drawn with replacement, then the items
  inside each drawn cluster; the unit of analysis is the cluster, never the isolated item.
  `cluster_counts` returns, per replicate, how many times each item was drawn, so that one
  resampling can be applied to several value vectors (the reference, both arms, three seeds).
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np

from .power import class_mask, class_of_token, class_prob, legal_mask  # noqa: F401  (re-exported)


def item_scores(prob_fn: Callable[[Sequence[str]], np.ndarray], items: Sequence[dict],
                temperature: float = 0.8) -> np.ndarray:
    """Score of every item: probability of its oracle class, masked to the legal tokens."""
    if not len(items):
        return np.zeros(0)
    P = prob_fn([it["prompt"] for it in items])
    masks = legal_mask(items)
    labels = np.stack([class_mask(it["oracle"]) for it in items])
    return class_prob(P, masks, labels, temperature)


def target_score(prob_fn: Callable[[Sequence[str]], np.ndarray], items: Sequence[dict],
                 temperature: float = 0.8) -> float:
    return float(item_scores(prob_fn, items, temperature).mean())


def role_scores(prob_fn: Callable[[Sequence[str]], np.ndarray], items: Sequence[dict],
                target_class: str, temperature: float = 0.8) -> Dict[str, float]:
    """Mean score of the items of `target_class` (target) and of the others (contrast)."""
    scores = item_scores(prob_fn, items, temperature)
    is_target = np.array([it["oracle"] == target_class for it in items])
    return {
        "target": float(scores[is_target].mean()) if is_target.any() else float("nan"),
        "contrast": float(scores[~is_target].mean()) if (~is_target).any() else float("nan"),
    }


# ── hierarchical bootstrap ───────────────────────────────────────────────────


def _groups(clusters: Sequence[str]):
    """Item indexes of each cluster, clusters in sorted order, items in input order."""
    index: Dict[str, list] = {}
    for i, c in enumerate(clusters):
        index.setdefault(c, []).append(i)
    return [np.array(index[c], dtype=np.int64) for c in sorted(index)]


def cluster_counts(clusters: Sequence[str], n_boot: int, seed: int) -> np.ndarray:
    """`(n_boot, n_items)` draw counts of a hierarchical resampling: clusters with
    replacement, then, inside each drawn cluster, as many items as it holds with replacement."""
    groups = _groups(clusters)
    n = sum(len(g) for g in groups)
    k = len(groups)
    sizes = np.array([len(g) for g in groups], dtype=np.int64)
    flat = np.concatenate(groups)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    rng = np.random.default_rng(seed)
    out = np.zeros((n_boot, n), dtype=np.int32)
    for b in range(n_boot):
        pick = rng.integers(0, k, size=k)
        drawn_sizes = sizes[pick]
        total = int(drawn_sizes.sum())
        within = np.floor(rng.random(total) * np.repeat(drawn_sizes, drawn_sizes)).astype(np.int64)
        positions = np.repeat(starts[pick], drawn_sizes) + within
        out[b] = np.bincount(flat[positions], minlength=n)
    return out


def counts_mean(counts: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Resampled pooled means: one per replicate, `sum(count * value) / sum(count)`."""
    return (counts @ np.asarray(values, dtype=np.float64)) / counts.sum(axis=1)


def cluster_bootstrap_samples(values: Sequence[float], clusters: Sequence[str], n_boot: int,
                              seed: int) -> np.ndarray:
    """Hierarchical bootstrap of the mean of `values`: one resampled mean per replicate."""
    return counts_mean(cluster_counts(clusters, n_boot, seed), np.asarray(values, dtype=np.float64))


def cluster_ratio_samples(values: Sequence[float], weights: Sequence[float], n_boot: int,
                          seed: int) -> np.ndarray:
    """Bootstrap of a weighted mean over **cluster aggregates** (one row per cluster): the
    clusters are drawn with replacement, the statistic is `sum(w v) / sum(w)`. Used for the
    guards, whose rows are already one per cluster (a ratio estimator when the weight is a
    count of tokens or items)."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    k = len(v)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, k, size=(n_boot, k))
    return (v[pick] * w[pick]).sum(axis=1) / w[pick].sum(axis=1)


def standard_error(samples: np.ndarray) -> float:
    return float(np.std(samples, ddof=1)) if len(samples) > 1 else 0.0
