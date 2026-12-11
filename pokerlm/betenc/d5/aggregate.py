"""D5 stratified estimator, bootstrap and sizing statistics (contract DC7).

A STRATUM of a street is `{"certainty": [(n_g, [pair costs])], "sampled": [(n_g, c_g)], "N_S": int, "T_r": int}`. Per street
`C_r = (1 / T_r) [ sum_{g in certainty} n_g cbar_g + (N_S / n_S) sum_{g in sampled} n_g c_g ]` (`cbar_g` = mean of the `m_g` pair costs of
a census group, an identical pair being a 0 in that mean; `n_g` = weight of the group; `T_r` known exactly) and `K = sum_r f_rue[r] C_r`
in BB/100 PER PLAYER. The interval is a stratified bootstrap: inside a certainty (census) group the PAIRS are resampled, inside the
sampled stratum the GROUPS are, the certainty groups never.

INSIDE A CENSUS GROUP of `m` pairs the bootstrap draws `m - 1` pairs (at least one), not `m`: the variance of the mean of `m` draws from the
empirical law is `(m - 1) / m` of the unbiased `s^2 / m` (and nothing at all for `m = 1`), whereas `m - 1` draws give `s^2 / m` exactly,
the standard error the sizing assumes. It is the variance-restoring correction `sqrt(m / (m - 1))` of the resampled deviations, obtained
without leaving the range of the pair costs (a rescaled deviation of a two-pair group would go beyond its two values).

A census group left with EXACTLY ONE usable pair (the others refused or failed) would have no bootstrap variance at all: its variance is
IMPUTED (rule of the pre-registration, `[estimator].single_pair_imputation`). In each replicate its cost is the observed cost of its pair
plus one deviation drawn with replacement from the POOL of the within-group deviations of the census groups of the same street that
have at least two usable pairs (each deviation `c - cbar` of a group of `m` pairs scaled by `sqrt(m / (m - 1))`, so that the pool carries
the unbiased within-group variance). The result is NOT clipped (no `[0, c_max]` clip): the deviations have mean zero, so the mean of the
replicates is the observed cost; a clip would bias that mean upward whenever the observed cost is near 0 (frequent), toward `go`. A
replicate may therefore be negative. No such group on the street: the pool of both streets; none at all: nothing to borrow, the interval is
unavailable (`unimputable`), never silently a zero variance.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from pokerlm.benchhu.lots import percentile_interval
from pokerlm.betenc.d5.constants import D5_BOOT_SEED, MDE_FRACTION_OF_TAU, N_BOOT

Stratum = Mapping


def rue_estimate(stratum: Stratum) -> float:
    cert = sum(n * float(np.mean(costs)) for n, costs in stratum["certainty"])
    sampled = stratum["sampled"]
    samp = (stratum["N_S"] / len(sampled)) * sum(n * c for n, c in sampled) if sampled else 0.0
    return (cert + samp) / stratum["T_r"]


def combine(c_by_street: Mapping[str, float], f_rue: Mapping[str, float]) -> float:
    return float(sum(f_rue[s] * c for s, c in c_by_street.items()))


def point_estimate(strata: Mapping[str, Stratum], f_rue: Mapping[str, float]) -> float:
    return combine({s: rue_estimate(v) for s, v in strata.items()}, f_rue)


def pooled_deviations(certainty: Sequence[Tuple[int, Sequence[float]]]) -> np.ndarray:
    """The within-group deviations of the census groups with at least two usable pairs, each scaled by `sqrt(m / (m - 1))`."""
    out = []
    for _, costs in certainty:
        c = np.asarray(costs, dtype=float)
        if len(c) >= 2:
            out.extend((c - c.mean()) * math.sqrt(len(c) / (len(c) - 1)))
    return np.asarray(out, dtype=float)


def _pools(strata: Mapping[str, Stratum]) -> Dict[str, Optional[np.ndarray]]:
    """Per street the pool of deviations of the imputation of a single-pair census group, or `None` when there is nothing to borrow."""
    own = {s: pooled_deviations(st["certainty"]) for s, st in strata.items()}
    every = np.concatenate([own[s] for s in sorted(own)]) if own else np.asarray([])
    out: Dict[str, Optional[np.ndarray]] = {}
    for s in strata:
        pool = own[s] if len(own[s]) else every
        out[s] = pool if len(pool) else None
    return out


def unimputable(strata: Mapping[str, Stratum]) -> bool:
    """True when a census group has a single usable pair and no census group of either street has two (nothing to borrow its variance from)."""
    pools = _pools(strata)
    return any(len(c) == 1 and pools[s] is None for s, st in strata.items() for _, c in st["certainty"])


def bootstrap_K(strata: Mapping[str, Stratum], f_rue: Mapping[str, float], n_boot: int = N_BOOT) -> np.ndarray:
    """`n_boot` replicates of `K`; deterministic (seed `D5_BOOT_SEED`)."""
    rng = np.random.default_rng(D5_BOOT_SEED)
    total = np.zeros(n_boot)
    pools = _pools(strata)
    for street in sorted(strata):
        st = strata[street]
        street_sum = np.zeros(n_boot)
        for n_g, costs in st["certainty"]:
            costs = np.asarray(costs, dtype=float)
            if len(costs) == 1 and pools[street] is not None:
                pool = pools[street]
                street_sum += n_g * (costs[0] + pool[rng.integers(0, len(pool), size=n_boot)])
                continue
            draws = max(1, len(costs) - 1)
            street_sum += n_g * costs[rng.integers(0, len(costs), size=(n_boot, draws))].mean(axis=1)
        sampled = st["sampled"]
        if sampled:
            weights = np.array([n for n, _ in sampled], dtype=float)
            values = np.array([c for _, c in sampled], dtype=float)
            pick = rng.integers(0, len(sampled), size=(n_boot, len(sampled)))
            street_sum += (st["N_S"] / len(sampled)) * (weights[pick] * values[pick]).sum(axis=1)
        total += f_rue[street] * street_sum / st["T_r"]
    return total


def ci_K(strata: Mapping[str, Stratum], f_rue: Mapping[str, float], n_boot: int = N_BOOT) -> Tuple[float, float]:
    return percentile_interval(bootstrap_K(strata, f_rue, n_boot))


# ── sizing statistics (no scipy) ─────────────────────────────────────────────

def _gamma_p(a: float, x: float) -> float:
    """Regularised lower incomplete gamma function `P(a, x)` (series below `a + 1`, continued fraction above)."""
    if x <= 0.0:
        return 0.0
    log_front = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1.0:
        term = total = 1.0 / a
        n = a
        while abs(term) > abs(total) * 1e-15:
            n += 1.0
            term *= x / n
            total += term
        return total * math.exp(log_front)
    tiny = 1e-300
    b = x + 1.0 - a
    c, d = 1.0 / tiny, 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return 1.0 - math.exp(log_front) * h


def chi2_quantile(p: float, df: float) -> float:
    """The `p` quantile of the chi-square law with `df` degrees of freedom (the gamma law inverted by bisection)."""
    lo, hi = 0.0, max(10.0, 10.0 * df)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _gamma_p(df / 2.0, mid / 2.0) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def sd_upper(sd: float, df: int) -> float:
    """Upper bound of the 95 % chi-square interval of a standard deviation estimated on `df` degrees of freedom."""
    return sd * math.sqrt(df / chi2_quantile(0.025, df))


def mde(se: float) -> float:
    """`(z(0.975) + z(0.80)) x SE`: the smallest effect detected with 80 % power at the 5 % two-sided level."""
    z = NormalDist().inv_cdf
    return (z(0.975) + z(0.80)) * se


def choose_sizes(
    candidates: Sequence, se_of: Callable, pairs_of: Callable, tau: float, cap: float,
) -> Optional[object]:
    """The candidate of fewest pairs with `pairs_of <= cap` and `mde(se_of) <= tau / 2`; `None` when none qualifies (the run stops
    `indeterminate`: the cap is never raised)."""
    ok = [c for c in candidates if pairs_of(c) <= cap and mde(se_of(c)) <= MDE_FRACTION_OF_TAU * tau]
    return min(ok, key=pairs_of) if ok else None
