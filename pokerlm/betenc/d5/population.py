"""D5 population (contract DC1): the touched collision groups of stratum S2, recomputed from corpus rows.

The population is NOT read from `D1-acpc.json` (an aggregate with three examples per stratum, no group list): it is recomputed
from the rows of `val.jsonl` by `benchhu.collide.collect(rows)` then `summarize(collected, "S2")` (read-only imports).

- the DENOMINATOR is the number of distinct deals `(match without fwd/rev, hand_id)` over ALL the rows, parsed or not;
- each deal appears twice in the corpus (one seat per line), D1 deduplicates decisions on (match, deal, index): the table counts
  `f_tot` touched decisions per 100 deals, and the unit of D5 is PER PLAYER, `f_joueur = f_tot / 2`;
- `f_rue[street] = touched decisions of the street / (2 x deals) x 100`; `t_r[street]` = sum of `n_g` of the touched groups;
- the survey plan has four strata, {certainty, sampled} x {turn, river}: the `CERTAINTY_GROUPS` biggest touched groups (ties by
  increasing group id) are the certainty cell, whatever their street.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from pokerlm.benchhu import collide
from pokerlm.betenc.d5 import pairs as _pairs
from pokerlm.betenc.d5.constants import CERTAINTY_GROUPS, TAU, W_FORT

STREETS = ("turn", "river")
CELLS = ("certainty", "sampled")
#: Pots at which the resolution of the solver is tabulated (BB): the window of S2 is 20-80 BB.
RESOLUTION_POTS = (20.0, 35.0, 50.0, 80.0)
ACCURACY_FRACTION = 0.005  # 0.5 % of the pot


@dataclass(frozen=True)
class Group:
    """A touched collision group: `gid` = rank in `Measure.groups`, `keys` = `(match, hand_id, index)` of the members."""

    gid: int
    street: str
    n_g: int
    keys: Tuple[tuple, ...]


@dataclass
class Population:
    n_deals: int
    lines: int
    unsupported: int
    decisions_total: int
    groups_total: int
    groups: List[Group]
    touched: int
    masks: int
    f_tot: float
    f_joueur: float
    f_rue: Dict[str, float]
    t_r: Dict[str, int]
    decisions: Dict[tuple, collide.Decision] = field(default_factory=dict, repr=False)

    def kish(self) -> float:
        """`(sum n_g)^2 / sum n_g^2` over the touched groups: the effective number of groups under the weights `n_g`."""
        total = sum(g.n_g for g in self.groups)
        squares = sum(g.n_g * g.n_g for g in self.groups)
        return total * total / squares if squares else 0.0


def _street_of(decision: collide.Decision) -> str:
    return decision.street.lower()


def build_population(rows: Iterable[Mapping]) -> Population:
    rows = list(rows)
    n_deals = len({(collide.match_of(r["src"]), str(r["hand_id"])) for r in rows})
    collected = collide.collect(rows)
    measure = collide.summarize(collected, "S2", n_boot=2)  # the bootstrap of the excess is not used here
    decisions = collected.decisions["S2"]
    groups: List[Group] = []
    for gid, g in enumerate(measure.groups):
        if not g.touched:
            continue
        street = _street_of(decisions[g.members[0]])
        groups.append(Group(gid=gid, street=street, n_g=len(g.members), keys=tuple(g.members)))
    touched = sum(g.n_g for g in groups)
    f_tot = touched / n_deals * 100.0 if n_deals else 0.0
    f_rue = {s: 0.0 for s in STREETS}
    t_r = {s: 0 for s in STREETS}
    for g in groups:
        t_r[g.street] += g.n_g
    for s in STREETS:
        f_rue[s] = t_r[s] / (2 * n_deals) * 100.0 if n_deals else 0.0
    return Population(
        n_deals=n_deals, lines=collected.rows, unsupported=collected.unsupported, decisions_total=measure.decisions,
        groups_total=len(measure.groups), groups=groups, touched=touched, masks=sum(1 for g in measure.groups if g.d_masque),
        f_tot=f_tot, f_joueur=f_tot / 2.0, f_rue=f_rue, t_r=t_r, decisions=dict(decisions),
    )


def strata(groups: Sequence[Group], n_certainty: int = CERTAINTY_GROUPS) -> Dict[Tuple[str, str], List[int]]:
    """`{(cell, street): [gid]}`: the `n_certainty` biggest groups (ties by increasing `gid`) are `certainty`, the others
    `sampled`; the ids of a cell are in increasing order and the four cells are always present."""
    ranked = sorted(groups, key=lambda g: (-g.n_g, g.gid))
    certainty = {g.gid for g in ranked[:n_certainty]}
    out: Dict[Tuple[str, str], List[int]] = {(c, s): [] for c in CELLS for s in STREETS}
    for g in sorted(groups, key=lambda g: g.gid):
        out[("certainty" if g.gid in certainty else "sampled", g.street)].append(g.gid)
    return out


# ── descriptive figures (no solver) ──────────────────────────────────────────

def identical_probability(members: Sequence[collide.Decision]) -> float:
    """Probability that two distinct members drawn without replacement have the same raw history (`repr(raw)`)."""
    n = len(members)
    if n < 2:
        return 0.0
    counts: Dict[str, int] = {}
    for m in members:
        counts[repr(m.raw)] = counts.get(repr(m.raw), 0) + 1
    return sum(c * (c - 1) for c in counts.values()) / (n * (n - 1))


def _weighted_share(parts: Sequence[Tuple[int, float]]) -> float:
    total = sum(w for w, _ in parts)
    return sum(w * v for w, v in parts) / total if total else 0.0


def describe(pop: Population) -> dict:
    """Everything `d5 population` prints and `population.json` records: counts, frequencies, strata, Kish, share of identical
    pairs (weights `n_g`), score of the extreme pair against a random pair, and the resolution of the solver."""
    cells = strata(pop.groups)
    cert_ids = {gid for (cell, _), ids in cells.items() if cell == "certainty" for gid in ids}
    by_id = {g.gid: g for g in pop.groups}
    identical: List[Tuple[int, float, bool]] = []
    extreme: List[Tuple[int, float]] = []
    randoms: List[Tuple[int, float]] = []
    for g in pop.groups:
        members = [pop.decisions[k] for k in g.keys]
        identical.append((g.n_g, identical_probability(members), g.gid in cert_ids))
        a, b = _pairs.extreme_pair(members)
        extreme.append((g.n_g, _pairs.extreme_score(a, b)))
        scores = [_pairs.extreme_score(x, y) for x, y in combinations(members, 2)]
        randoms.append((g.n_g, sum(scores) / len(scores)))
    sizes = sorted((g.n_g for g in pop.groups), reverse=True)
    total = sum(sizes)
    ext_mean, rnd_mean = _weighted_share(extreme), _weighted_share(randoms)
    below2 = [g for (g, (_, score)) in zip(pop.groups, extreme) if score < 2.0]
    return {
        "version": 1,
        "command": "python -m pokerlm.betenc d5 population",
        "corpus": {"lines": pop.lines, "unsupported_lines": pop.unsupported, "deals": pop.n_deals},
        "s2": {
            "decisions": pop.decisions_total, "groups": pop.groups_total, "groups_touched": len(pop.groups),
            "groups_with_mask_difference": pop.masks, "coll_info": pop.touched,
        },
        "frequency_per_100_deals": {"f_tot": pop.f_tot, "f_joueur": pop.f_joueur, "f_rue": pop.f_rue},
        "t_r": pop.t_r,
        "groups_by_street": {s: sum(1 for g in pop.groups if g.street == s) for s in STREETS},
        "weights": {
            "kish": pop.kish(), "max_n_g": sizes[0] if sizes else 0,
            "top20_share": sum(sizes[:20]) / total if total else 0.0, "top40_share": sum(sizes[:40]) / total if total else 0.0,
            "others_after_40": {"decisions": sum(sizes[40:]), "max_n_g": sizes[40] if len(sizes) > 40 else 0},
        },
        "strata": {
            f"{cell}-{street}": {
                "groups": len(ids), "decisions": sum(by_id[i].n_g for i in ids),
            }
            for (cell, street), ids in cells.items()
        },
        "identical_pair_share": {
            "all": _weighted_share([(w, p) for w, p, _ in identical]),
            "certainty": _weighted_share([(w, p) for w, p, c in identical if c]),
            "sampled": _weighted_share([(w, p) for w, p, c in identical if not c]),
        },
        "extreme_vs_random": {
            "extreme_score": ext_mean, "random_pair_score": rnd_mean,
            "ratio": ext_mean / rnd_mean if rnd_mean else None,
            "groups_with_extreme_score_below_2": len(below2),
            "decisions_in_those_groups_share": sum(g.n_g for g in below2) / total if total else 0.0,
        },
        "resolution_bb_per_100": {
            f"pot_{pot:g}": ACCURACY_FRACTION * pot * pop.f_joueur for pot in RESOLUTION_POTS
        },
        "thresholds": thresholds(pop.f_joueur, TAU, W_FORT),
    }


def thresholds(f_joueur: float, tau: float, w_fort: float) -> dict:
    """Consequences of `tau` on the per-decision scale: the mean floor cost a `go` needs, the strong-witness floor, the
    conforming null noise."""
    return {
        "go_requires_mean_floor_cost_bb": tau / f_joueur,
        "w_fort_bb": w_fort,
        "null_conforming_nu_max_bb": (tau / 4.0) / f_joueur,
    }
