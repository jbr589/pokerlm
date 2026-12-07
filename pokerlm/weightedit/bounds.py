"""Lower bound of the equity of a hand class against a raiser's range (amendment).

The oracle of the experiment (the `oracle` module) never labels `continue` facing a raise: the
equity against a *random* hand is an upper bound of the equity against a raiser's range,
so it cannot justify a call. The amendment adds items where calling is defensible even
against a **strong** range. It needs a lower bound, and the naive one is degenerate
(the worst villain hand of any class is the class itself or a pair of aces: AA against AA
is 0.50, so the minimum over every villain hand is about 0.5 for every hand).

The bound used is the equity of the hero's class against **the worst range that covers a
fraction `q` of the villain combinations**: of the 1 225 combinations of two cards left
in the deck once the hero's two cards are removed, take those with the lowest equity
for the hero until `q * 1 225` combinations are covered (the last combination is taken
fractionally) and average their equities. `q = 1` gives the equity against a random
hand (it is checked against the committed equity table, maximum gap 0.0014, the Monte
Carlo noise of the two tables). With `q = 0.05` the worst 5 percent of the combinations
(61.25 of 1 225) are the strongest holdings (pairs, aces, broadways).

**This is a modelling hypothesis, not a measurement of the raiser**: it says the hero's equity
against the actual range is at least the bound, i.e. the raiser is no stronger than the
strongest 5 percent of random hands. A raiser who holds only the 3 or 4 best classes would be
stronger than this bound assumes.

Construction (seeded, deterministic, no I/O besides the output file):

1. hero = the first suit combination of the class (all suit combinations of a class are
   isomorphic once the villain is enumerated over every combination);
2. the villain combinations are grouped into suit-isomorphism patterns relative to the
   hero's suits (each pattern carries its multiplicity); the equity of each pattern is a
   seeded Monte Carlo over `samples` random five-card boards, card removal exact;
3. per class, `lower_q` of the weighted patterns -> the bound.

`python -m pokerlm.weightedit.bounds --build` rebuilds the committed table (about 25
minutes on 20 cores).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from pokerlm.equity import canonical_hand_of, canonical_hands, card_name, eval7, hand_combos

TABLE_PATH = Path(__file__).resolve().parents[2] / "data" / "weight-edit" / "bound-table.json"
Q = 0.05
SAMPLES = 40_000
SEED = 20261220
COMBOS = 1225           # two cards among the 50 left once the hero's two are removed
CHUNK = 50_000


def patterns(hero: Sequence[int]) -> Dict[tuple, List[tuple]]:
    """Villain combinations grouped by suit pattern relative to the hero's cards."""
    hero_suits = {c % 4 for c in hero}
    free = [s for s in range(4) if s not in hero_suits]
    perms = [dict(zip(free, p)) for p in itertools.permutations(free)]
    groups: Dict[tuple, List[tuple]] = {}
    for a, b in itertools.combinations([c for c in range(52) if c not in hero], 2):
        best = None
        for pm in perms:
            key = tuple(sorted((c // 4, pm.get(c % 4, c % 4)) for c in (a, b)))
            if best is None or key < best:
                best = key
        groups.setdefault(best, []).append((a, b))
    return groups


def _job(args):
    index, hand, samples, seed = args
    hero = tuple(hand_combos(hand)[0])
    rng = np.random.default_rng([seed, index])
    out = []
    for _key, members in patterns(hero).items():
        vil = members[0]
        deck = np.array([c for c in range(52) if c not in hero + vil])
        done, acc = 0, 0.0
        while done < samples:
            m = min(CHUNK, samples - done)
            board = deck[np.argpartition(rng.random((m, 48)), 5, axis=1)[:, :5]]
            h7 = np.concatenate([np.tile(hero, (m, 1)), board], 1)
            v7 = np.concatenate([np.tile(vil, (m, 1)), board], 1)
            hs, vs = eval7(h7), eval7(v7)
            acc += np.count_nonzero(hs > vs) + 0.5 * np.count_nonzero(hs == vs)
            done += m
        out.append((canonical_hand_of(card_name(vil[0]), card_name(vil[1])), len(members), float(acc / samples),
                    card_name(vil[0]) + card_name(vil[1])))
    return hand, out


def build_matrix(samples: int = SAMPLES, seed: int = SEED, workers: int = 16) -> Dict[str, list]:
    """Per hero class: `[villain class, multiplicity, equity, representative], ...` (one row per suit pattern)."""
    from concurrent.futures import ProcessPoolExecutor

    hands = canonical_hands()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(_job, [(i, h, samples, seed) for i, h in enumerate(hands)]))


def lower_q(rows: Sequence[Sequence], q: float) -> float:
    """Mean equity over the lowest-equity fraction `q` of the villain combinations
    (weights = multiplicities; the combination at the boundary is taken fractionally)."""
    rows = sorted(rows, key=lambda r: r[2])
    total = sum(r[1] for r in rows)
    need, taken, acc = q * total, 0.0, 0.0
    for _, mult, equity, *_ in rows:
        t = min(mult, need - taken)
        if t <= 0:
            break
        acc += t * equity
        taken += t
    return acc / taken


def mean_equity(rows: Sequence[Sequence]) -> float:
    total = sum(r[1] for r in rows)
    return math.fsum(r[1] * r[2] for r in rows) / total


def table_from_matrix(matrix: Dict[str, list], q: float = Q, samples: int = SAMPLES, seed: int = SEED) -> dict:
    hands = canonical_hands()
    assert set(matrix) == set(hands)
    for h in hands:
        assert sum(r[1] for r in matrix[h]) == COMBOS, h
    return {
        "method": ("equity of the hero's class against the worst range covering a fraction q of the 1225 villain "
                   "combinations (mean of the lowest-equity combinations, the last one taken fractionally); seeded "
                   "Monte Carlo per suit pattern; q = 1 gives the equity against a random hand"),
        "q": q,
        "villain_combinations": COMBOS,
        "seed": seed,
        "samples_per_pattern": samples,
        "bound": {h: round(lower_q(matrix[h], q), 6) for h in hands},
        "equity_vs_random": {h: round(mean_equity(matrix[h]), 6) for h in hands},
    }


def load_table(path: Path = TABLE_PATH) -> Dict[str, float]:
    """`{class: bound}`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))["bound"]


def table_sha256(path: Path = TABLE_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_table(table: dict, path: Path) -> str:
    Path(path).write_text(json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return table_sha256(Path(path))


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Build the committed table of 169 equity bounds.")
    p.add_argument("--build", action="store_true", required=True)
    p.add_argument("--out", default=str(TABLE_PATH))
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--matrix-json", default=None,
                   help="reuse a matrix written by an earlier run (`{class: rows}`) instead of sampling")
    p.add_argument("--save-matrix", default=None, help="write the sampled matrix here (not committed)")
    args = p.parse_args(argv)
    if args.matrix_json:
        raw = json.loads(Path(args.matrix_json).read_text(encoding="utf-8"))
        matrix = raw["matrix"] if "matrix" in raw else raw
    else:
        matrix = build_matrix(workers=args.workers)
        if args.save_matrix:
            Path(args.save_matrix).write_text(json.dumps({"n_samples": SAMPLES, "seed": SEED, "matrix": matrix}),
                                              encoding="utf-8")
    table = table_from_matrix(matrix)
    sha = write_table(table, Path(args.out))
    from . import oracle

    ref = oracle.load_table()
    gap = max(abs(table["equity_vs_random"][h] - ref[h]) for h in ref)
    print(args.out, sha, "max gap of the q = 1 check against equity-table.json: %.4f" % gap)
    return 0


if __name__ == "__main__":
    sys.exit(main())
