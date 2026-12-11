"""D5 sizing (contract DC7): a PURE rule that turns the pilot into the sizes of the main read.

The standard deviation of each stratum measured at the pilot is MAJORED (`aggregate.sd_upper`, upper bound of the 95 % chi-square
interval), then `M_cert` (pairs of the census, shared out by `m_g = max(1, round(M_cert n_g / sum n_g))`) and `n_S` per street (groups
of the sampled stratum, one pair each) are the smallest candidate whose `MDE = (z(0.975) + z(0.80)) SE(K) <= tau / 2` under the cap of
trees; none qualifies: `None`, and the run stops `indeterminate` (the cap is NEVER raised).

`SE(K)^2 = sum_r f_r^2 [ sum_{g census} n_g^2 sd_c^2 / m_g + N_S^2 sd_s^2 / n_S ] / T_r^2` with `sd_c` the majored sd of the pair costs of a
census group of the street and `sd_s` the majored sd of `n_g c_g` over the sampled groups (the finite-population correction is left out:
conservative).

A census group has at least `M_G_MIN = 2` pairs (`census_counts`): the bootstrap of a group of one pair has no variance at all, which would
make the interval narrower than the standard error above. A sampled `n_S` is capped at `N_S` (a stratum cannot hold more groups than it has).
The cap of the trees counts the EXPECTED NON-IDENTICAL pairs (the ones that cost two trees) when a street carries `p_cert` (the probability that
two members drawn from each census group have the same raw history, in the order of `n_g_cert`) and `p_samp` (the mean of it over the groups
of the sampled stratum): the share of identical pairs is then the one of the survey plan itself, computed exactly, not the one of the pilot.
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from pokerlm.betenc.d5 import aggregate
from pokerlm.betenc.d5.constants import M_G_MIN, TAU

STREETS = ("turn", "river")


def census_pairs(n_g: Sequence[int], m_cert: int) -> List[int]:
    """`m_g = max(1, round(M_cert n_g / sum n_g))` for every census group (Python `round`: half to even)."""
    total = sum(n_g)
    return [max(1, round(m_cert * n / total)) for n in n_g]


def census_counts(n_g: Sequence[int], m_cert: int) -> List[int]:
    """`m_g = max(M_G_MIN, max(1, round(M_cert n_g / sum n_g)))`: the pairs of every census group, never fewer than two."""
    return [max(M_G_MIN, m) for m in census_pairs(n_g, m_cert)]


def standard_error(street: Mapping[str, Mapping], f_rue: Mapping[str, float], m_cert: Mapping[str, int], n_s: Mapping[str, int]) -> float:
    """`SE(K)` for the sizes `(M_cert per street, n_S per street)`; `street[r]` holds `n_g_cert`, `sd_cert`, `N_S`, `sd_samp`, `T_r`."""
    var = 0.0
    for r in STREETS:
        s = street[r]
        m_g = census_counts(s["n_g_cert"], m_cert[r]) if s["n_g_cert"] else []
        v = sum(n * n * s["sd_cert"] ** 2 / m for n, m in zip(s["n_g_cert"], m_g))
        if s["N_S"] and n_s[r]:
            v += s["N_S"] ** 2 * s["sd_samp"] ** 2 / min(n_s[r], s["N_S"])
        var += (f_rue[r] / s["T_r"]) ** 2 * v
    return math.sqrt(var)


def candidates(m_grid: Sequence[int], n_grid: Sequence[int]) -> List[Tuple[int, int, int]]:
    return list(itertools.product(m_grid, n_grid, n_grid))


def choose(
    street: Mapping[str, Mapping], f_rue: Mapping[str, float], *, cap_pairs: int, tau: float = TAU,
    m_grid: Sequence[int] = tuple(range(40, 401, 20)), n_grid: Sequence[int] = tuple(range(10, 161, 10)),
) -> Optional[Dict]:
    """`{"M_cert": {...}, "n_S": {...}, "se": ..., "mde": ..., "pairs": ...}` or `None`. A candidate is `(M_cert per street, n_S turn,
    n_S river)`; its pairs are `sum m_g + n_S` over both streets (the expected non-identical ones when the streets carry `p_cert` / `p_samp`)."""
    def split(c):
        return {"turn": c[0], "river": c[0]}, {"turn": c[1], "river": c[2]}

    def pairs_of(c):
        m, n = split(c)
        total = 0.0
        for r in STREETS:
            counts = census_counts(street[r]["n_g_cert"], m[r])
            n_s = min(n[r], street[r]["N_S"])
            if "p_cert" in street[r]:
                total += sum(k * (1.0 - p) for k, p in zip(counts, street[r]["p_cert"])) + n_s * (1.0 - street[r]["p_samp"])
            else:
                total += sum(counts) + n_s
        return total

    def se_of(c):
        m, n = split(c)
        return standard_error(street, f_rue, m, n)

    best = aggregate.choose_sizes(candidates(m_grid, n_grid), se_of, pairs_of, tau, cap_pairs)
    if best is None:
        return None
    m, n = split(best)
    n = {r: min(n[r], street[r]["N_S"]) for r in STREETS}
    return {"M_cert": m, "n_S": n, "se": se_of(best), "mde": aggregate.mde(se_of(best)), "pairs": pairs_of(best)}
