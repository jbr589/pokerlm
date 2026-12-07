"""Oracle of the weight-editing experiment: equity against a random hand.

**Limit, to be repeated wherever a result is quoted**: this oracle is *the equity
of the hero's hand against a uniformly random hand, preflop*. It is not a solver.
Its defensibility depends on the spot:

* **Family FA, SB opening** (the SB speaks first, nobody has acted, the opponent's
  hand is therefore uniform): the equity is the exact quantity (up to Monte Carlo
  noise). The label is `continue` when the equity exceeds the price asked by the
  small blind's completion plus a realisation margin; there is never a `fold`
  label at the opening (a fold of a hand that clears the price is not
  defensible, and an item inside the margin is dropped, never labelled).
* **Family FB, facing a raise**: the raiser's range is stronger than a random
  hand, so the hero's equity against it is **at most** the equity against a random
  hand. `fold` is therefore labelled only when even the optimistic equity (against
  random) stays at least `margin` below the equity the call requires. There is
  **never a `continue` label** facing a raise (not defensible with this oracle).

`required_equity(raise_to, invested)` is the break-even equity of calling a
raise to `raise_to` having already `invested` chips in, heads-up, ignoring any
realisation effect: `(raise_to - invested) / (2 * raise_to)`.

The equity table (169 canonical hands) is computed once by `build_table`
(seeded Monte Carlo, run with the `--build` option of this module) and
committed, so that labels never depend on a fresh sampling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from pokerlm.equity import canonical_hands, hand_combos, equity_vs_random

TABLE_PATH = Path(__file__).resolve().parents[2] / "data" / "weight-edit" / "equity-table.json"
CHUNK = 250_000


def required_equity(raise_to: float, invested: float) -> float:
    """Break-even equity of calling a raise to `raise_to` (heads-up, no rake)."""
    return (raise_to - invested) / (2.0 * raise_to)


def _one_hand(args):
    hand, index, seed, samples = args
    rng = np.random.default_rng([seed, index])
    hero = hand_combos(hand)[0]  # all suit combinations of a class have the same equity
    done, acc = 0, 0.0
    while done < samples:
        n = min(CHUNK, samples - done)
        acc += equity_vs_random(hero, n, rng) * n
        done += n
    return hand, acc / samples


def build_table(seed: int = 20261208, samples: int = 1_000_000, workers: int = 16) -> dict:
    """Equity of each of the 169 canonical hands against a random hand."""
    from concurrent.futures import ProcessPoolExecutor

    hands = canonical_hands()
    jobs = [(h, i, seed, samples) for i, h in enumerate(hands)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = dict(pool.map(_one_hand, jobs))
    return {
        "method": "equity against a uniformly random hand, 5-card board, seeded Monte Carlo",
        "seed": seed,
        "samples_per_hand": samples,
        "equity": {h: round(results[h], 6) for h in hands},
    }


def load_table(path: Path = TABLE_PATH) -> Dict[str, float]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["equity"]


def table_sha256(path: Path = TABLE_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def oracle_label(item: dict, cfg: dict, table: Optional[Dict[str, float]] = None) -> Optional[dict]:
    """Label an item, or return `None` when it must be dropped.

    `item` needs `family` (`FA` or `FB...`), `hand_class`, `raise_to`
    (the bet level the hero faces) and `invested` (chips the hero has in).
    `cfg` is the parsed pre-registration (`[oracle]` section).
    Returns `{"oracle", "equity", "margin", "required"}`."""
    table = load_table() if table is None else table
    o = cfg["oracle"]
    equity = table[item["hand_class"]]
    required = required_equity(item["raise_to"], item["invested"])
    if item["family"] == "FA":
        margin = o["fa_margin"]
        if equity >= required + margin:
            return {"oracle": "continue", "equity": equity, "margin": margin, "required": required}
        return None
    if item["family"].startswith("FB"):
        margin = o["fb_margin"]
        if equity <= required - margin:
            return {"oracle": "fold", "equity": equity, "margin": margin, "required": required}
        return None
    return None


def verify_fold_bound(items: Sequence[dict], top_fraction: float, n_samples: int, seed: int,
                      table: Optional[Dict[str, float]] = None) -> dict:
    """Check the conservative bound behind the FB `fold` labels on a sample.

    `items` are candidate points (`hand_class`, `cards`, `raise_to`, `invested`).
    Each hero hand is re-evaluated against villain hands drawn from the best
    `top_fraction` of the 169 classes (ranked by equity against random): a stand-in
    for a raiser's range. The bound holds for an item when that equity is at most
    the equity against random **and** at most the equity the call requires."""
    from pokerlm.equity import eval7, card_index

    table = load_table() if table is None else table
    ranked = sorted(table, key=lambda h: (-table[h], h))
    top = ranked[: max(1, int(round(top_fraction * len(ranked))))]
    rng = np.random.default_rng(seed)
    confirmed = 0
    rows = []
    for it in items:
        c1, c2 = it["cards"].split()
        hero = (card_index(c1), card_index(c2))
        # villain combos from the top classes, not clashing with the hero's cards
        combos = [cb for h in top for cb in hand_combos(h) if not set(cb) & set(hero)]
        combos = np.array(combos, dtype=np.int64)
        v = combos[rng.integers(0, len(combos), size=n_samples)]
        deck_rank = rng.random((n_samples, 52))
        for k in hero:
            deck_rank[:, k] = 2.0
        deck_rank[np.arange(n_samples)[:, None], v] = 2.0
        board = np.argpartition(deck_rank, 5, axis=1)[:, :5]
        hero7 = np.concatenate([np.tile(np.array(hero), (n_samples, 1)), board], axis=1)
        vil7 = np.concatenate([v, board], axis=1)
        hs, vs = eval7(hero7), eval7(vil7)
        eq = (np.count_nonzero(hs > vs) + 0.5 * np.count_nonzero(hs == vs)) / n_samples
        ok = eq <= table[it["hand_class"]] + 1e-9 and eq <= required_equity(it["raise_to"], it["invested"])
        confirmed += int(ok)
        rows.append(eq)
    return {"checked": len(items), "confirmed": confirmed,
            "mean_equity_vs_top": float(np.mean(rows)) if rows else None,
            "top_classes": len(top)}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build the committed equity table.")
    p.add_argument("--build", dest="rebuild", action="store_true")
    p.add_argument("--out", default=str(TABLE_PATH))
    args = p.parse_args(argv)
    if not args.rebuild:
        p.error("nothing to do (use --build)")
    table = build_table()
    Path(args.out).write_text(json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(args.out, table_sha256(Path(args.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
