"""The lots of the benchmark (contract BC5): clusters, bootstrap by cluster, enumeration of `D`, reading rule of `D`,
and the reserved roots (pure functions).

- `R` (representative): the unit is the DEAL, both orientations in the same cluster (`grappe_r`);
- `D` (diagnostic, enumerated, deterministic): the unit is the ROOT (history x hand); the suit permutations of a root
  share a cluster (`grappe_d`); strata `premium` (34 combos: AA, KK, QQ, AKs, AKo), `weak` (the classes strictly below
  the median of the equity table against a random hand), `middle` (the rest): they partition the 1 326 combos;
- `S` (solver): the unit is the board class, the three lines of a tree share a cluster (`grappe_s`);
- `G` (regression): never aggregated, never selecting.

The bootstrap is by cluster, never by item, through `pokerlm.weightedit.metrics.cluster_ratio_samples`. Aggregating
two lots raises (`LotMixError`).

Reading rule of `D` (decision of 2026-12-09): hard non-inferiority on `premium` ALONE (`delta_continue` per root,
bootstrap CI by root, flag `premium_regression` when the lower bound is below `PREMIUM_MARGIN`); `middle` and `weak`
are descriptive: reported, never flagged (their labels come from the equity against a random hand, which is not the
truth of the game).

The reserved roots (`flop_class`, `select_roots`, `check_no_overlap`) are pure: the link with `pokerlm.distill` is
made by the caller, never here.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pokerlm.benchhu import inventory
from pokerlm.equity import canonical_hand_of, canonical_hands, card_name, hand_combos
from pokerlm.weightedit import oracle
from pokerlm.weightedit.metrics import cluster_ratio_samples

LOTS = ("R", "D", "S", "G")
PREMIUM_CLASSES = ("AA", "KK", "QQ", "AKs", "AKo")
PREMIUM_MARGIN = -0.05
MAX_ROOTS = 60
RANKS = "23456789TJQKA"
#: Above this many (replicates x clusters) the bootstrap is drawn in chunks (memory), each chunk with its own derived seed.
_BOOT_CELLS_MAX = 20_000_000


class LotMixError(ValueError):
    """Two lots were aggregated into one number."""


class OverlapError(ValueError):
    """A selected reserved root overlaps a tier or a forbidden flop."""


def aggregate(results: Mapping[str, object]):
    """The result of ONE lot, as is. Two or more lots raise; an unknown lot name raises."""
    for name in results:
        if name not in LOTS:
            raise ValueError(f"unknown lot {name!r} (expected among {list(LOTS)})")
    if len(results) > 1:
        raise LotMixError(f"lots are never aggregated: got {sorted(results)}")
    if not results:
        raise ValueError("no lot to aggregate")
    return next(iter(results.values()))


# ── clusters ─────────────────────────────────────────────────────────────────

def grappe_r(row: Mapping) -> int:
    """Cluster of a journal line: the deal (the seed), shared by the two orientations."""
    return row["seed"]


def grappe_d(cards: Sequence[str]) -> Tuple[Tuple[int, int], ...]:
    """Cluster of a list of cards: the suits are renamed by order of first appearance, so every permutation of the
    four suits applied to the whole list gives the same cluster. The order of the list is significant (hand first)."""
    renamed: Dict[str, int] = {}
    out = []
    for card in cards:
        if len(card) != 2 or card[0] not in RANKS:
            raise ValueError(f"not a card: {card!r}")
        suit = card[1]
        if suit not in renamed:
            renamed[suit] = len(renamed)
        out.append((RANKS.index(card[0]), renamed[suit]))
    return tuple(out)


def grappe_s(item: Tuple[str, str]) -> str:
    """Cluster of a solver line `(board_class, line)`: the board class."""
    return item[0]


# ── bootstrap by cluster ─────────────────────────────────────────────────────

def _sorted_clusters(clusters: Iterable) -> list:
    unique = set(clusters)
    try:
        return sorted(unique)
    except TypeError:
        return sorted(unique, key=repr)


def cluster_bootstrap(values: Sequence[float], clusters: Sequence, *, n_boot: int = 2000, seed: int = inventory.BENCH_BOOT):
    """Bootstrap samples of the mean of `values`, clusters resampled with replacement and weighted by their sizes:
    the cluster means (clusters in sorted order) go through `cluster_ratio_samples(means, sizes, n_boot, seed)`."""
    if len(values) != len(clusters):
        raise ValueError("values and clusters differ in length")
    if not len(values):
        raise ValueError("no value to bootstrap")
    order = _sorted_clusters(clusters)
    index = {c: i for i, c in enumerate(order)}
    sums = np.zeros(len(order))
    sizes = np.zeros(len(order))
    for value, cluster in zip(values, clusters):
        i = index[cluster]
        sums[i] += value
        sizes[i] += 1.0
    means = sums / sizes
    if n_boot * len(order) <= _BOOT_CELLS_MAX:
        return cluster_ratio_samples(means, sizes, n_boot, seed)
    rows_per_chunk = max(1, _BOOT_CELLS_MAX // len(order))
    parts, done, chunk = [], 0, 0
    while done < n_boot:
        rows = min(rows_per_chunk, n_boot - done)
        parts.append(cluster_ratio_samples(means, sizes, rows, seed + chunk))
        done += rows
        chunk += 1
    return np.concatenate(parts)


def percentile_interval(samples, level: float = 0.95) -> Tuple[float, float]:
    tail = (1.0 - level) / 2.0 * 100.0
    low, high = np.percentile(samples, [tail, 100.0 - tail])
    return float(low), float(high)


# ── enumeration of D ─────────────────────────────────────────────────────────

def enumerate_strata(equity: Optional[Mapping[str, float]] = None) -> Dict[str, List[Tuple[str, str]]]:
    """The 1 326 combos in three strata, deterministic order (the classes in `canonical_hands()` order, the combos in
    `hand_combos` order). `weak` = the classes whose equity is strictly below the median class equity."""
    table = oracle.load_table() if equity is None else equity
    values = sorted(table.values())
    median = values[len(values) // 2]
    out: Dict[str, List[Tuple[str, str]]] = {"premium": [], "middle": [], "weak": []}
    for hand in canonical_hands():
        if hand in PREMIUM_CLASSES:
            stratum = "premium"
        elif table[hand] < median:
            stratum = "weak"
        else:
            stratum = "middle"
        out[stratum].extend((card_name(a), card_name(b)) for a, b in hand_combos(hand))
    return out


#: Raise sizes (BB, in total) facing which the preflop roots of `D` are built: the follow-up histories and the test
#: histories are different (the tokens `r_*` differ), all above the 30 BB of the lot.
D_HISTORIES = {"follow": (40.0, 60.0, 120.0), "test": (31.0, 80.0, 200.0)}


def preflop_roots(histories: Sequence[float], equity: Optional[Mapping[str, float]] = None) -> List[dict]:
    """The preflop roots of `D`: the big blind facing a small-blind raise to `R` BB, for every `R` of `histories` and
    every combo. Each root: `stratum`, `cluster` (the history and the hand class: the 12 offsuit / 6 pair / 4 suited
    suit assignments of a class share it), `raise_to`, `cards`, `prompt` (the raw prefix as in the corpus)."""
    roots: List[dict] = []
    strata = enumerate_strata(equity)
    for raise_to in histories:
        if not raise_to > 30.0:
            raise ValueError(f"a root of D faces a raise above 30 BB in total: {raise_to}")
        for stratum, combos in strata.items():
            for a, b in combos:
                text = f"{raise_to:g}"
                roots.append({
                    "stratum": stratum,
                    "cluster": (raise_to, canonical_hand_of(a, b)),
                    "raise_to": raise_to,
                    "cards": (a, b),
                    "prompt": f"[NLH] [CASH] [200BB] [HU] [HERO] BB {a} {b} [PREFLOP] r {text} x",
                })
    return roots


# ── the reading rule of D ────────────────────────────────────────────────────

@dataclass
class DiagVerdict:
    global_ref: float
    global_cand: float
    strata: Dict[str, dict] = field(default_factory=dict)
    flags: List[str] = field(default_factory=list)


def diag_verdict(roots: Sequence[Mapping], *, n_boot: int = 2000) -> DiagVerdict:
    """The reading of `D`. `roots` carry `stratum`, `cluster`, `oracle` (`fold` | `continue`), `p_fold_ref`,
    `p_fold_cand`. The mixed score (mean over ALL roots of the probability of the oracle class) is reported, never
    read as a verdict; `premium` alone carries a flag; `middle` and `weak` are descriptive."""
    if not roots:
        raise ValueError("no root")
    ref_score, cand_score = [], []
    for root in roots:
        if root["oracle"] not in ("fold", "continue"):
            raise ValueError(f"oracle class outside the vocabulary: {root['oracle']!r}")
        fold = root["oracle"] == "fold"
        ref_score.append(root["p_fold_ref"] if fold else 1.0 - root["p_fold_ref"])
        cand_score.append(root["p_fold_cand"] if fold else 1.0 - root["p_fold_cand"])
    verdict = DiagVerdict(global_ref=float(np.mean(ref_score)), global_cand=float(np.mean(cand_score)))
    names = sorted({r["stratum"] for r in roots})
    for name in names:
        rows = [r for r in roots if r["stratum"] == name]
        deltas = [r["p_fold_ref"] - r["p_fold_cand"] for r in rows]  # P_cand(continue) - P_ref(continue)
        samples = cluster_bootstrap(deltas, [r["cluster"] for r in rows], n_boot=n_boot)
        low, high = percentile_interval(samples)
        entry = {"n": len(rows), "delta_continue": float(np.mean(deltas)), "ci_low": low, "ci_high": high, "flag": None}
        if name == "premium" and low < PREMIUM_MARGIN:
            entry["flag"] = "premium_regression"
            verdict.flags.append("premium_regression")
        verdict.strata[name] = entry
    return verdict


# ── the reserved roots (pure) ────────────────────────────────────────────────

def flop_class(cards: Sequence[str]) -> str:
    """Canonical class of a 3-card flop: the smallest spelling over the 24 permutations of the suits, the cards of
    each spelling sorted (so the order of the input does not matter)."""
    cards = list(cards)
    if len(cards) != 3:
        raise ValueError(f"a flop has 3 cards, got {len(cards)}")
    suits = sorted({c[1] for c in cards})
    best = None
    for perm in itertools.permutations(range(4), len(suits)):
        mapping = dict(zip(suits, perm))
        spelling = tuple(sorted((-RANKS.index(c[0]), mapping[c[1]]) for c in cards))
        if best is None or spelling < best:
            best = spelling
    return "".join(f"{RANKS[-r]}{'abcd'[s]}" for r, s in best)


def _tier_set(tier_trees) -> set:
    return {tuple(t) for t in tier_trees}


def _classes(ranked_trees: Sequence[Sequence]) -> Dict[str, dict]:
    """Per class: the minimum rank of its trees (the order of the input is the rank), its flop, its trees."""
    out: Dict[str, dict] = {}
    for rank, tree in enumerate(ranked_trees):
        cls, line, flop = tree[0], tree[1], tree[2]
        entry = out.setdefault(cls, {"rank": rank, "flop": flop_class(flop), "trees": set()})
        entry["trees"].add((cls, line))
    return out


def _excluded(entry: dict, tier: set, forbidden: set) -> bool:
    return bool(entry["trees"] & tier) or entry["flop"] in forbidden


def select_roots(ranked_trees, tier_trees, forbidden_flops, n_max: int) -> List[str]:
    """The classes, best minimum rank first, that hold no tree of a tier and whose flop (up to suit permutation) is not
    forbidden; at most `n_max` (never above `MAX_ROOTS`). `ranked_trees` is `[(class, line, flop_cards), ...]`, best
    first; `tier_trees` a collection of `(class, line)`; `forbidden_flops` a collection of `flop_class` values."""
    if isinstance(n_max, bool) or not isinstance(n_max, int) or n_max < 0 or n_max > MAX_ROOTS:
        raise ValueError(f"n_max must be an integer in 0..{MAX_ROOTS}: {n_max!r}")
    tier, forbidden = _tier_set(tier_trees), set(forbidden_flops)
    kept = [(e["rank"], cls) for cls, e in _classes(ranked_trees).items() if not _excluded(e, tier, forbidden)]
    kept.sort()
    return [cls for _, cls in kept[:n_max]]


def check_no_overlap(selected: Iterable[str], ranked_trees, tier_trees, forbidden_flops) -> None:
    """Raises `OverlapError` when a selected class holds a tree of a tier or has a forbidden flop (an unknown class
    raises too: it cannot be checked)."""
    tier, forbidden = _tier_set(tier_trees), set(forbidden_flops)
    classes = _classes(ranked_trees)
    for cls in selected:
        if cls not in classes:
            raise OverlapError(f"class {cls!r} is not among the ranked trees: it cannot be checked")
        if _excluded(classes[cls], tier, forbidden):
            raise OverlapError(f"class {cls!r} overlaps a tier or a forbidden flop")


__all__ = [
    "DiagVerdict", "D_HISTORIES", "LOTS", "LotMixError", "MAX_ROOTS", "OverlapError", "PREMIUM_CLASSES",
    "PREMIUM_MARGIN", "aggregate", "check_no_overlap", "cluster_bootstrap", "diag_verdict", "enumerate_strata",
    "flop_class", "grappe_d", "grappe_r", "grappe_s", "percentile_interval", "preflop_roots", "select_roots",
]
