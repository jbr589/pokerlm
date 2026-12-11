"""The minimum detectable effect and the cluster bootstrap.

The bootstrap has ONE level: the clusters (board classes) are redrawn, the items inside a cluster are
never resampled, so a resample only sees the per-cluster aggregates `(sum, count)`.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

Z_ALPHA = 1.645  # one-sided 5 %
Z_POWER = 0.842  # power 80 %
N_T = 134  # board classes of the sealed test set
R_MIN = 0.30  # smallest reduction worth reporting
N_BOOT = 2000
BOOT_SEED = 20270103


def cv(values: Sequence[float]) -> float:
    """Sample standard deviation (ddof = 1) over the mean."""
    v = np.asarray(values, dtype=np.float64)
    return float(v.std(ddof=1) / v.mean())


def mde(cv_v: float, n_t: int = N_T, r_min: float = R_MIN) -> float:
    """`(z_alpha + z_power) (1 - r_min) CV_V sqrt(2) / sqrt(n_T)`."""
    return (Z_ALPHA + Z_POWER) * (1.0 - r_min) * cv_v * math.sqrt(2.0) / math.sqrt(n_t)


def is_indeterminate(mde_value: float, r_min: float = R_MIN) -> bool:
    """The experiment cannot conclude when the MDE exceeds half of `r_min`."""
    return mde_value > r_min / 2.0


def cluster_rows(values: Sequence[float], clusters: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(keys, sums, counts)`: one row per cluster, keys in ascending text order."""
    if len(values) != len(clusters):
        raise ValueError(f"{len(values)} values for {len(clusters)} clusters")
    totals: dict = {}
    for value, key in zip(values, clusters):
        s, n = totals.get(key, (0.0, 0))
        totals[key] = (s + float(value), n + 1)
    keys = sorted(totals)
    return (
        np.array(keys),
        np.array([totals[k][0] for k in keys], dtype=np.float64),
        np.array([totals[k][1] for k in keys], dtype=np.int64),
    )


def _pick(k: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, k, size=(n_boot, k))


def bootstrap_ratio(sums: Sequence[float], counts: Sequence[float], n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    """The weighted mean `sum(sums[pick]) / sum(counts[pick])` of `n_boot` cluster resamples."""
    s = np.asarray(sums, dtype=np.float64)
    c = np.asarray(counts, dtype=np.float64)
    pick = _pick(len(s), n_boot, seed)
    return s[pick].sum(axis=1) / c[pick].sum(axis=1)


def bootstrap_R(
    sums_ref: Sequence[float],
    sums_thetas: Sequence[Sequence[float]],
    counts: Sequence[float],
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> np.ndarray:
    """`R*` per resample: the mean over the training seeds of `1 - KL*_theta / KL*_ref`, on ONE shared draw."""
    c = np.asarray(counts, dtype=np.float64)
    ref = np.asarray(sums_ref, dtype=np.float64)
    pick = _pick(len(ref), n_boot, seed)
    n = c[pick].sum(axis=1)
    kl_ref = ref[pick].sum(axis=1) / n
    per_seed = [1.0 - (np.asarray(t, dtype=np.float64)[pick].sum(axis=1) / n) / kl_ref for t in sums_thetas]
    return np.mean(per_seed, axis=0)
