"""Measures how many ACPC deals appear in more than one split.

The corpus holds 1,200 files: 10 bot pairings x 60 match numbers x 2 directions
(a `...matchNfwd.phhs` file and a `...matchNrev.phhs` file). The two files of
a match replay **the same cards**: the same hole cards in the same seats, the
same board, only the two bots swap places and the betting differs. The matches
that carry the same number replay the same deals under every pairing as well.
A split by file therefore leaks a deal from train into val/test whenever two
files of one match number land in different splits.

Definitions (see `data/acpc-overlap/RESULTS.md`):

- **Deal**: the two hole hands plus the board that was revealed, read from the
  `d dh` / `d db` actions of the `.phhs` TOML.
- **Key**: the *set* of the two hands (each hand is an unordered pair of
  cards), independent of the seat. It takes 812,175 values (1,326 hands x
  1,225 hands / 2), so on its own it collides by chance among millions of deals.
- **Compatible boards**: the revealed boards agree on the cards both sides
  saw (the flop is compared as a set; the turn and the river in order). One
  side may fold before the flop, or before the river, so a board can be a
  prefix of the other.
- **Classes** of two deals with the same key: `confirmed` (at least the three
  flop cards are seen on both sides and agree), `no_board` (at least one side
  never saw a flop: the key alone cannot tell a replay from a coincidence)
  and `conflict` (both saw a flop but the cards differ: a coincidence).
- **Relations** of two deals: `fwdrev` (the two files of one match), `same_file`
  (two deals of one file), `same_number` (two matches that carry the same
  number under different pairings) and `distinct_number` (matches of different
  numbers: a pair there is a coincidence, which gives the null level).

Usage:
    python -m pokerlm.data.overlap --source-dir data/acpc/2009 --split legacy
    python -m pokerlm.data.overlap --source-dir data/acpc/2009 --split grouped
    python -m pokerlm.data.overlap --source-dir data/acpc/2009 --split both \\
        --json-out data/acpc-overlap/overlap.json

`--split legacy` is the original split by file, `grouped` the split by match
number (`pokerlm/data/build.py`); `both` prints the two reports one after the other,
reading the corpus once.

The report is deterministic (no duration, no path).
"""

from __future__ import annotations

import argparse
import json
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pokerlm.data.build import (
    DEFAULT_SEED,
    DEFAULT_SOURCE_DIR,
    group_key,
    number_key,
    pairing_key,
    _select_split,
)

SPLITS = ("train", "val", "test")
SPLIT_PAIRS = (("train", "val"), ("train", "test"), ("val", "test"))
RELATIONS = ("fwdrev", "same_file", "same_number", "distinct_number")
CLASSES = ("confirmed", "no_board", "conflict")

_RANKS = "23456789TJQKA"
_SUITS = "cdhs"

# A record packs (file index, hand index in file, board code) in one integer.
_BOARD_BITS = 29  # 53**5 = 418,195,493 < 2**29
_HAND_BITS = 12  # 3,000 hands per file < 4096


# ── Reading ────────────────────────────────────────────────────────────────


def _card(token: str) -> int:
    return _RANKS.index(token[0]) * 4 + _SUITS.index(token[1])


def _cards(text: str) -> list[int]:
    return [_card(text[i : i + 2]) for i in range(0, len(text), 2)]


def _hand_id(cards: list[int]) -> int:
    lo, hi = sorted(cards)
    return lo * 52 + hi


def deal_key(hand_a: list[int], hand_b: list[int]) -> int:
    """Seat-independent key: the unordered pair of the two unordered hands."""
    lo, hi = sorted((_hand_id(hand_a), _hand_id(hand_b)))
    return lo * 2704 + hi


def board_tuple(cards: list[int]) -> tuple[int, ...]:
    """Canonical board: the flop sorted (its order carries no information),
    the turn and the river in order."""
    return tuple(sorted(cards[:3])) + tuple(cards[3:])


def encode_board(board: tuple[int, ...]) -> int:
    code = 0
    for card in board:
        code = code * 53 + card + 1
    return code


def decode_board(code: int) -> tuple[int, ...]:
    cards: list[int] = []
    while code:
        code, digit = divmod(code, 53)
        cards.append(digit - 1)
    return tuple(reversed(cards))


def parse_deals(text: str) -> tuple[list[tuple[int, int, int]], int]:
    """Reads one `.phhs` text. Returns `([(key, hand_index, board_code)], n_skipped)`;
    a hand without the hole cards of both seats is skipped (and counted)."""
    deals: list[tuple[int, int, int]] = []
    skipped = 0
    data = tomllib.loads(text)
    for number in sorted(data, key=int):
        hand = data[number]
        holes: dict[str, list[int]] = {}
        board: list[int] = []
        for action in hand.get("actions", []):
            parts = action.split()
            if len(parts) >= 4 and parts[0] == "d" and parts[1] == "dh":
                holes[parts[2]] = _cards(parts[3])
            elif len(parts) >= 3 and parts[0] == "d" and parts[1] == "db":
                board.extend(_cards(parts[2]))
        if len(holes.get("p1", [])) != 2 or len(holes.get("p2", [])) != 2:
            skipped += 1
            continue
        index = int(hand.get("hand", int(number) - 1))
        deals.append(
            (deal_key(holes["p1"], holes["p2"]), index, encode_board(board_tuple(board)))
        )
    return deals, skipped


# ── Analysis (pure: no I/O) ────────────────────────────────────────────────


@dataclass(frozen=True)
class FileInfo:
    name: str
    split: str
    group: str  # match (fwd and rev share it)
    pairing: str  # the two bots of the match
    number: str  # the match number (`match<N>`), shared across pairings


def classify(board_a: tuple[int, ...], board_b: tuple[int, ...]) -> str:
    common = min(len(board_a), len(board_b))
    if common < 3:
        return "no_board"
    return "confirmed" if board_a[:common] == board_b[:common] else "conflict"


def make_index(
    per_file_deals: list[list[tuple[int, int, int]]],
) -> dict[int, list[int]]:
    """`key -> packed records`, where a record is (file, hand index, board code)."""
    index: dict[int, list[int]] = {}
    for file_idx, deals in enumerate(per_file_deals):
        base = file_idx << (_HAND_BITS + _BOARD_BITS)
        for key, hand_idx, board_code in deals:
            rec = base | (hand_idx << _BOARD_BITS) | board_code
            index.setdefault(key, []).append(rec)
    return index


def analyse(index: dict[int, list[int]], files: list[FileInfo]) -> dict:
    """Counts the pairs of deals sharing a key, by relation, class and split pair.

    Returns a JSON-serialisable dict (keys sorted by the caller)."""
    shift = _HAND_BITS + _BOARD_BITS
    board_mask = (1 << _BOARD_BITS) - 1
    hand_mask = (1 << _HAND_BITS) - 1

    deals_per_split = Counter()
    for recs in index.values():
        for rec in recs:
            deals_per_split[files[rec >> shift].split] += 1

    # counts[(relation, class)] -> {"all": n, "same_index": n, "train|val": n, ...}
    counts: dict[tuple[str, str], Counter] = {
        (r, c): Counter() for r in RELATIONS for c in CLASSES
    }
    by_pairing: dict[str, Counter] = {}
    twins: dict[int, int] = {}  # deal id -> bitmask of the other splits holding a confirmed twin
    split_bit = {s: 1 << i for i, s in enumerate(SPLITS)}
    n_keys_shared = 0

    for recs in index.values():
        if len(recs) < 2:
            continue
        n_keys_shared += 1
        decoded = [
            (rec >> shift, (rec >> _BOARD_BITS) & hand_mask, decode_board(rec & board_mask), rec >> _BOARD_BITS)
            for rec in recs
        ]
        for i in range(len(decoded)):
            fa, ha, ba, ida = decoded[i]
            info_a = files[fa]
            for j in range(i + 1, len(decoded)):
                fb, hb, bb, idb = decoded[j]
                info_b = files[fb]
                if fa == fb:
                    relation = "same_file"
                elif info_a.group == info_b.group:
                    relation = "fwdrev"
                elif info_a.number == info_b.number:
                    relation = "same_number"
                else:
                    relation = "distinct_number"
                klass = classify(ba, bb)
                bucket = counts[(relation, klass)]
                bucket["all"] += 1
                if relation == "fwdrev" and ha == hb:
                    bucket["same_index"] += 1
                cross = None
                if info_a.split != info_b.split:
                    cross = "|".join(
                        sorted((info_a.split, info_b.split), key=SPLITS.index)
                    )
                    bucket[cross] += 1
                if klass == "confirmed":
                    label = info_a.pairing if info_a.pairing == info_b.pairing else ""
                    row = by_pairing.setdefault(label, Counter())
                    row[f"{relation}"] += 1
                    if cross:
                        row[f"{relation}:{cross}"] += 1
                        twins[ida] = twins.get(ida, 0) | split_bit[info_b.split]
                        twins[idb] = twins.get(idb, 0) | split_bit[info_a.split]

    # deals of split A that have a confirmed twin in split B
    split_of_deal_file = {i: f.split for i, f in enumerate(files)}
    with_twin: Counter = Counter()
    for deal_id, mask in twins.items():
        owner = split_of_deal_file[deal_id >> (_HAND_BITS)]
        for other in SPLITS:
            if mask & split_bit[other]:
                with_twin[f"{owner}|{other}"] += 1

    pairings = sorted({f.pairing for f in files})
    files_per_pairing = Counter(f.pairing for f in files)
    files_per_split = Counter(f.split for f in files)

    return {
        "files": {s: files_per_split[s] for s in SPLITS},
        "deals": {s: deals_per_split[s] for s in SPLITS},
        "keys_shared": n_keys_shared,
        "counts": {
            f"{r}/{c}": dict(sorted(counts[(r, c)].items()))
            for r in RELATIONS
            for c in CLASSES
        },
        "deals_with_confirmed_twin": {
            f"{a}|{b}": with_twin[f"{a}|{b}"] for a in SPLITS for b in SPLITS if a != b
        },
        "pairings": {
            (label if label else "(distinct pairings)"): dict(sorted(row.items()))
            for label, row in sorted(by_pairing.items())
        },
        "files_per_pairing": {p: files_per_pairing[p] for p in pairings},
    }


# ── Report ─────────────────────────────────────────────────────────────────


def _pct(part: int, whole: int) -> str:
    return f"{part / whole * 100:.2f}%" if whole else "n/a"


def _pairing_label(pairing: str) -> str:
    # `<prefix>.BotA.BotB` -> `BotA vs BotB` (bot names hold no dot)
    names = pairing.split(".")[-2:]
    return " vs ".join(names)


def render(split_name: str, result: dict) -> str:
    c = result["counts"]
    deals = result["deals"]
    files = result["files"]
    lines: list[str] = []
    lines.append(f"ACPC deal overlap - split: {split_name}")
    lines.append(
        "files : "
        + ", ".join(f"{s} {files[s]}" for s in SPLITS)
        + f" (total {sum(files.values())})"
    )
    lines.append(
        "deals : "
        + ", ".join(f"{s} {deals[s]:,}" for s in SPLITS)
        + f" (total {sum(deals.values()):,})"
    )
    lines.append("")
    lines.append("Pairs of deals sharing a key, by relation and class")
    lines.append("(cross-split columns count the pairs whose two deals sit in different splits)")
    lines.append(
        f"  {'relation':<17}{'class':<11}{'all':>12}{'train|val':>12}{'train|test':>12}{'val|test':>10}"
    )
    for relation in RELATIONS:
        for klass in CLASSES:
            row = c[f"{relation}/{klass}"]
            lines.append(
                f"  {relation:<17}{klass:<11}{row.get('all', 0):>12,}"
                f"{row.get('train|val', 0):>12,}{row.get('train|test', 0):>12,}"
                f"{row.get('val|test', 0):>10,}"
            )
    lines.append("")

    fr_conf = c["fwdrev/confirmed"]
    fr_nob = c["fwdrev/no_board"]
    lines.append("(i) fwd/rev pairs of one match sharing a deal")
    lines.append(
        f"    confirmed : {fr_conf.get('all', 0):,} "
        f"(same hand index in both files: {fr_conf.get('same_index', 0):,})"
    )
    lines.append(
        f"    no common board : {fr_nob.get('all', 0):,} "
        f"(same hand index: {fr_nob.get('same_index', 0):,}) - reported apart, never added to the confirmed count"
    )
    lines.append("")

    lines.append("(ii) confirmed deals shared by two splits (record pairs, then deals)")
    for a, b in SPLIT_PAIRS:
        key = f"{a}|{b}"
        pairs = sum(c[f"{r}/confirmed"].get(key, 0) for r in RELATIONS)
        lines.append(
            f"    {a} & {b:<5}: {pairs:>9,} pairs; "
            f"{b} deals with a twin in {a}: {result['deals_with_confirmed_twin'][f'{b}|{a}']:,} "
            f"of {deals[b]:,} ({_pct(result['deals_with_confirmed_twin'][f'{b}|{a}'], deals[b])}); "
            f"{a} deals with a twin in {b}: {result['deals_with_confirmed_twin'][f'{a}|{b}']:,} "
            f"of {deals[a]:,} ({_pct(result['deals_with_confirmed_twin'][f'{a}|{b}'], deals[a])})"
        )
    lines.append("")

    sn_conf = c["same_number/confirmed"]
    lines.append("(iii) same match number under different pairings (same deck dealt again)")
    lines.append(
        f"    confirmed : {sn_conf.get('all', 0):,} pairs, of which cross-split "
        f"{sum(v for k, v in sn_conf.items() if '|' in k):,}"
    )
    lines.append("")

    nul_conf = c["distinct_number/confirmed"]
    nul_nob = c["distinct_number/no_board"]
    lines.append("(iv) null: the same procedure on deals of matches of different numbers (coincidences)")
    lines.append(
        f"    confirmed : {nul_conf.get('all', 0):,} pairs, of which cross-split "
        f"{sum(v for k, v in nul_conf.items() if '|' in k):,}"
    )
    lines.append(
        f"    no common board : {nul_nob.get('all', 0):,} pairs, of which cross-split "
        f"{sum(v for k, v in nul_nob.items() if '|' in k):,}"
    )
    lines.append("")

    cross = {
        r: sum(v for k, v in c[f"{r}/confirmed"].items() if "|" in k) for r in RELATIONS
    }
    cross_conf = sum(cross.values())
    lines.append("(v) origin of the confirmed cross-split pairs")
    for r, label in (
        ("fwdrev", "fwd/rev files of one match, (i)"),
        ("same_number", "same match number under another pairing, (iii)"),
        ("distinct_number", "matches of different numbers, the null (iv)"),
        ("same_file", "one file"),
    ):
        lines.append(f"    {cross[r]:>10,} of {cross_conf:,} ({_pct(cross[r], cross_conf)}): {label}")
    lines.append("")

    lines.append("By pairing (confirmed pairs; a pair of two different pairings is listed apart)")
    lines.append(
        f"  {'pairing':<40}{'files':>6}{'fwd/rev':>10}{'cross t|v':>11}{'cross t|te':>12}{'cross v|te':>12}"
    )
    for label, row in result["pairings"].items():
        fr = row.get("fwdrev", 0)
        name = _pairing_label(label) if label != "(distinct pairings)" else label
        n_files = result["files_per_pairing"].get(label, 0) if label != "(distinct pairings)" else 0
        cross_cols = [
            sum(row.get(f"{r}:{k}", 0) for r in RELATIONS)
            for k in ("train|val", "train|test", "val|test")
        ]
        lines.append(
            f"  {name:<40}{n_files:>6}{fr:>10,}{cross_cols[0]:>11,}{cross_cols[1]:>12,}{cross_cols[2]:>12,}"
        )
    return "\n".join(lines) + "\n"


# ── CLI ────────────────────────────────────────────────────────────────────


def _assign(files: list[Path], split: str, seed: int) -> list[FileInfo]:
    parts = _select_split(files, seed, legacy_split=(split == "legacy"))
    infos = []
    for name, part in zip(SPLITS, parts):
        for path in part:
            infos.append(FileInfo(path.name, name, group_key(path), pairing_key(path), number_key(path)))
    return infos


def run(source_dir: Path, split: str, seed: int = DEFAULT_SEED) -> tuple[str, dict]:
    """Reads the corpus once and returns `(report text, {split name: result})`."""
    files = sorted(source_dir.glob("*.phhs"))
    if not files:
        raise FileNotFoundError(f"No .phhs file found in {source_dir}")
    names = ("legacy", "grouped") if split == "both" else (split,)

    per_split_infos = {name: _assign(files, name, seed) for name in names}
    # One fixed file order (sorted by name) for the parse, shared by the splits.
    per_file_deals = []
    skipped = 0
    for path in files:
        deals, n_skipped = parse_deals(path.read_text(encoding="utf-8"))
        per_file_deals.append(deals)
        skipped += n_skipped
    index = make_index(per_file_deals)

    results: dict[str, dict] = {}
    chunks = []
    for name in names:
        by_name = {info.name: info for info in per_split_infos[name]}
        infos = [by_name[p.name] for p in files]
        result = analyse(index, infos)
        result["deals_skipped"] = skipped
        results[name] = result
        chunks.append(render(name, result))
    return "\n".join(chunks), results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m pokerlm.data.overlap")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--split", choices=("legacy", "grouped", "both"), default="legacy")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--json-out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    text, results = run(args.source_dir, args.split, args.seed)
    print(text, end="")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
