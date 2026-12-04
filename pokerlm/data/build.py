"""Builds `data/{train,val,test}.jsonl` from `data/acpc/2009/`.

Two structural guarantees (see `docs/0-the-data.md` for the detail
of the two leaks they prevent):

1. **Split by source file, never by hand.** The hands of a single
   `.phhs` file come from the same match (same two bots, same dealing
   seed): a hand-by-hand split would leak the train set into the
   validation set. Each file is therefore assigned as a whole to one
   split (80/10/10), deterministically and seeded.
2. **Textual dedup of the validation set against train.** The
   bot-vs-bot corpus produces a non-negligible rate of identical CPN lines
   (measured, see the chapter): without filtering, the validation set would
   contain memorisation disguised as generalisation. Every `val`/`test`
   line whose text already appears in `train` is removed.

Usage:
    python -m pokerlm build-data
    python -m pokerlm build-data --seed 1 --source-dir /other/path --out-dir /other/output
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from pokerlm.data.phh import parse_phhs_file

# Fixed seed: the split must be reproducible identically by `make data`.
DEFAULT_SEED = 20260730

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_DIR = REPO_ROOT / "data" / "acpc" / "2009"
DEFAULT_OUT_DIR = REPO_ROOT / "data"

SPLIT_RATIOS = (0.8, 0.1, 0.1)  # train, val, test


def _split_files(files: list[Path], seed: int) -> tuple[list[Path], list[Path], list[Path]]:
    # Deterministic order (file name) *before* the seeded shuffle: the order
    # of `glob()` is not guaranteed to be stable from one system to another.
    ordered = sorted(files, key=lambda p: p.name)
    rng = random.Random(seed)
    rng.shuffle(ordered)

    n = len(ordered)
    n_train = int(n * SPLIT_RATIOS[0])
    n_val = int(n * SPLIT_RATIOS[1])

    train = ordered[:n_train]
    val = ordered[n_train : n_train + n_val]
    test = ordered[n_train + n_val :]
    return train, val, test


def _parse_files(files: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for f in files:
        for hand_id, seat, text in parse_phhs_file(f):
            rows.append({"text": text, "src": f.name, "hand_id": hand_id, "seat": seat})
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _hero_position_counts(rows: list[dict]) -> dict[str, int]:
    counts = {"SB": 0, "BB": 0}
    for row in rows:
        text = row["text"]
        marker = text.find("[HERO] ")
        if marker == -1:
            continue
        pos = text[marker + len("[HERO] ") :].split(" ", 1)[0]
        if pos in counts:
            counts[pos] += 1
    return counts


def build(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    seed: int = DEFAULT_SEED,
) -> dict:
    files = sorted(source_dir.glob("*.phhs"))
    if not files:
        raise FileNotFoundError(f"No .phhs file found in {source_dir}")

    train_files, val_files, test_files = _split_files(files, seed)

    t0 = time.time()
    train_rows = _parse_files(train_files)
    val_rows = _parse_files(val_files)
    test_rows = _parse_files(test_files)
    parse_seconds = time.time() - t0

    # Textual collision rate measured *before* any dedup (a property of the
    # corpus, not a defect to fix — see docs/0-the-data.md).
    all_rows_before = train_rows + val_rows + test_rows
    all_texts_before = [r["text"] for r in all_rows_before]
    collision_rate = (
        1 - (len(set(all_texts_before)) / len(all_texts_before))
        if all_texts_before
        else 0.0
    )

    # The real leak to fix: every val/test line whose exact text appears
    # in train is removed.
    train_texts = {r["text"] for r in train_rows}
    val_before, test_before = len(val_rows), len(test_rows)
    val_rows = [r for r in val_rows if r["text"] not in train_texts]
    test_rows = [r for r in test_rows if r["text"] not in train_texts]
    removed_val = val_before - len(val_rows)
    removed_test = test_before - len(test_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "train.jsonl", train_rows)
    _write_jsonl(out_dir / "val.jsonl", val_rows)
    _write_jsonl(out_dir / "test.jsonl", test_rows)

    hero_counts = _hero_position_counts(train_rows + val_rows + test_rows)
    total_hero = hero_counts["SB"] + hero_counts["BB"]

    return {
        "n_files": {"train": len(train_files), "val": len(val_files), "test": len(test_files)},
        "n_lines": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "hero_position_counts": hero_counts,
        "hero_position_pct": {
            pos: (count / total_hero * 100 if total_hero else 0.0)
            for pos, count in hero_counts.items()
        },
        "collision_rate_pct": collision_rate * 100,
        "removed_for_train_overlap": {"val": removed_val, "test": removed_test},
        "parse_seconds": parse_seconds,
        "out_dir": str(out_dir),
    }


def _print_summary(summary: dict) -> None:
    n_lines = summary["n_lines"]
    total = sum(n_lines.values())
    print(f"Hands per split (files -> CPN lines, 2 perspectives/hand):")
    for split in ("train", "val", "test"):
        print(f"  {split:<5} : {summary['n_files'][split]:>4} files -> {n_lines[split]:>9,} lines")
    print(f"  total : {total:,} lines")
    print()
    print(f"Hero SB/BB breakdown: {summary['hero_position_pct']}")
    print(f"Textual collision rate measured (before val/test dedup): {summary['collision_rate_pct']:.1f}%")
    print(
        "Lines removed from val/test for textual overlap with train: "
        f"val={summary['removed_for_train_overlap']['val']}, "
        f"test={summary['removed_for_train_overlap']['test']}"
    )
    print(f"Parse duration: {summary['parse_seconds']:.1f} s")
    out_dir = Path(summary["out_dir"])
    try:
        out_dir = out_dir.resolve().relative_to(REPO_ROOT)  # output replayable from one clone to another
    except ValueError:
        pass
    print(f"Outputs written to: {out_dir}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pokerlm build-data")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = build(source_dir=args.source_dir, out_dir=args.out_dir, seed=args.seed)
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
