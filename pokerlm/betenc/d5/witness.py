"""D5 witnesses (contract DC6; lesson of the bench F7): three DOSES on group roots.

NULL = A against A+ (the same tree with the bet +1 %, at least +0.01 BB: same tokens, token index gap 0), INTERMEDIATE = bets at 33 %
and 50 % of the pot (gap 1), STRONG = 33 % and 100 % (gap >= 2). `nu` is the MEAN of `C_floor` on the nulls (the bias of the max on an
estimator that is itself a mean); the interval is a percentile bootstrap over the pairs of the witness (`N_BOOT` resamples, seed
`D5_WITNESS_SEED`). A null CONFORMS when `nu_high x f_joueur <= tau / 4`; the strong witness is ALIVE when the lower bound of the interval
of its MEDIAN is at least `W_FORT` (fixed, independent of `tau`); the medians must increase STRICTLY; the pilot STOPS the run when
`nu_pilot x f_joueur > tau / 4`. `K` is never corrected by `nu`.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from pokerlm.benchhu import collide
from pokerlm.benchhu.lots import percentile_interval
from pokerlm.betenc.d5.constants import D5_WITNESS_SEED, N_BOOT, NULL_FRACTION_OF_TAU, W_FORT, WITNESS_PER_DOSE  # noqa: F401

DOSES = ("null", "intermediate", "strong")
NULL_RELATIVE = 0.01
NULL_FLOOR_BB = 0.01


def null_partner(amount_bb: float) -> float:
    """`A+`: the bet +1 %, and at least +0.01 BB."""
    return max(amount_bb * (1.0 + NULL_RELATIVE), amount_bb + NULL_FLOOR_BB)


def _index(amount_bb: float) -> int:
    labels = [label for _, label in collide.BB_BUCKETS] + [collide.ALLIN_LABEL]
    return labels.index(collide.bucket_id(amount_bb))


def token_index_gap(a_bb: float, b_bb: float) -> int:
    """Distance, in steps of the token table, between the buckets of two raw amounts."""
    return abs(_index(a_bb) - _index(b_bb))


def dose_of(a_bb: float, b_bb: float) -> str:
    gap = token_index_gap(a_bb, b_bb)
    return "null" if gap == 0 else "intermediate" if gap == 1 else "strong"


def null_mean(values: Sequence[float]) -> float:
    """The mean; NaN on no value (fail-closed: a dose with no witness proves nothing)."""
    return float(np.mean(values)) if len(values) else float("nan")


def _median(values: Sequence[float]) -> float:
    return float(np.median(values)) if len(values) else float("nan")


def bootstrap_ci(values: Sequence[float], stat: str = "mean") -> Tuple[float, float]:
    if stat not in ("mean", "median"):
        raise ValueError(f"unknown statistic {stat!r} (expected 'mean' or 'median')")
    data = np.asarray(values, dtype=float)
    if not len(data):
        return float("nan"), float("nan")
    rng = np.random.default_rng(D5_WITNESS_SEED)
    draws = data[rng.integers(0, len(data), size=(N_BOOT, len(data)))]
    return percentile_interval(draws.mean(axis=1) if stat == "mean" else np.median(draws, axis=1))


def null_conforming(nu_high: float, f_joueur: float, tau: float) -> bool:
    """`False` on a NaN (fail-closed: the comparison is the one that must be TRUE)."""
    return bool(nu_high * f_joueur <= NULL_FRACTION_OF_TAU * tau)


def strong_alive(low_of_median: float) -> bool:
    """`False` on a NaN: an instrument that reads nothing is mute."""
    return bool(low_of_median >= W_FORT)


def monotone(m_null: float, m_mid: float, m_strong: float) -> bool:
    """Strict; `False` on a NaN."""
    return bool(m_null < m_mid < m_strong)


def pilot_stop(nu_pilot: float, f_joueur: float, tau: float) -> bool:
    """Fail-closed (I6): the run STOPS unless `nu_pilot x f_joueur <= tau / 4` is TRUE; a NaN or a missing `nu_pilot` stops it."""
    try:
        return not (nu_pilot * f_joueur <= NULL_FRACTION_OF_TAU * tau)
    except TypeError:
        return True


def check_witnesses(null: Sequence[float], mid: Sequence[float], strong: Sequence[float], f_joueur: float, tau: float) -> Dict:
    nu_ci = bootstrap_ci(null, "mean")
    strong_ci = bootstrap_ci(strong, "median")
    medians = [_median(v) for v in (null, mid, strong)]
    return {
        "nu": null_mean(null), "nu_ci": list(nu_ci), "null_ok": null_conforming(nu_ci[1], f_joueur, tau),
        "strong_median_ci": list(strong_ci), "strong_alive": strong_alive(strong_ci[0]),
        "medians": medians, "monotone": monotone(*medians),
    }
