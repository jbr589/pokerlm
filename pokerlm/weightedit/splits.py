"""Deterministic data sets of the experiment: S, T, V, E, C, O.

Construction (pure and seeded; the only I/O is reading the corpus file):

1. every hand of `test.jsonl` yields its labelled preflop candidates
   (`corpus.candidates` + `oracle.oracle_label`);
2. **one item per hand**: among the labelled candidates of a hand (both seats),
   the one of the smallest `priority` (FB before FA: the rarer family first),
   ties broken by a seeded hash;
3. each item belongs to **one set, chosen by a seeded hash of its prompt** and the
   cumulative set fractions of `[splits]`. A hand yields at most one item, so
   no hand is in two sets; a prompt maps to one set, so no prompt is shared;
4. inside a set, one item per distinct prompt (smallest seeded hash of the hand).

`E` is committed as prompts only: no model output is ever computed on it before
the end of the campaign. The `[family]` section of the pre-registration decides,
once the default is chosen, which items are the *target* (the family, the class
of its label), which are the *contrast* (opposite class) and which are
*out-of-family*; the sets themselves do not depend on that choice.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from . import corpus, legal, oracle

SET_ORDER = ("S", "T", "V", "E", "C", "O")


def _h(*parts: object) -> int:
    data = "\x00".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big")


def band_of(raise_to: float, edges: Sequence[float]) -> int:
    """Index of the size band of a facing raise (`edges` ascending, upper bounds inclusive)."""
    for i, e in enumerate(edges):
        if raise_to <= e + 1e-9:
            return i
    return len(edges)


def family_id(point: dict, cfg: dict) -> str:
    """Family id of an item: `FA`, or `FB-<size band>` (the sub-families of FB)."""
    if point["family"] == "FA":
        return "FA"
    names = cfg["family"]["fb_band_names"]
    return "FB-" + names[band_of(point["raise_to"], cfg["family"]["fb_band_edges"])]


def shape_of(point: dict, cfg: dict) -> str:
    """History shape of an item (the second factor of its cluster)."""
    if point["family"] == "FA":
        return "SB-open"
    names = cfg["family"]["fb_band_names"]
    band = names[band_of(point["raise_to"], cfg["family"]["fb_band_edges"])]
    return f"{point['position']}-r{point['n_raises']}-{band}"


def set_of(prompt: str, cfg: dict) -> str:
    """Set a prompt belongs to (seeded hash against the cumulative fractions)."""
    sp = cfg["splits"]
    u = (_h(sp["seed"], "set", prompt) % 10**9) / 10**9
    acc = 0.0
    for name in SET_ORDER:
        acc += sp["fractions"][name]
        if u < acc - 1e-12:
            return name
    return SET_ORDER[-1]


def make_item(hand: str, point: dict, lab: dict, cfg: dict) -> dict:
    return {
        "id": f"{hand}-{point['decision_index']}",
        "split": "",
        "family": family_id(point, cfg),
        "cluster": f"{point['hand_class']}|{shape_of(point, cfg)}",
        "prompt": point["prompt"],
        "legal": legal.legal_from_prefix(point["raw_prefix"]),
        "oracle": lab["oracle"],
        "equity": lab["equity"],
        "margin": lab["margin"],
        "raise_to": point["raise_to"],
        "invested": point["invested"],
    }


def build_splits(cfg: dict, hands: Optional[List[dict]] = None, path: Optional[Path] = None,
                 table: Optional[dict] = None) -> Dict[str, List[dict]]:
    """Return `{set name: [item, ...]}` (items sorted by id). `hands` is the output of
    `corpus.candidates` (read from `path` or the corpus directory when omitted)."""
    if hands is None:
        d = corpus.corpus_dir() if path is None else Path(path).parent
        hands = corpus.candidates(Path(path) if path else d / "test.jsonl")
    seed = cfg["splits"]["seed"]
    table = oracle.load_table() if table is None else table
    prio = {"FB": 0, "FA": 1}
    from pokerlm.bench.bench_easy import BENCHMARK

    bench = {b[k] for b in BENCHMARK for k in ("prompt", "prompt_corpus") if b.get(k)}
    chosen: Dict[str, dict] = {}
    for h in hands:
        best = None
        for pt in h["points"]:
            lab = oracle.oracle_label(pt, cfg, table)
            if lab is None or pt["prompt"] in bench or pt["raw_prefix"] in bench:
                continue
            key = (prio[pt["family"]], _h(seed, "pick", h["hand"], pt["decision_index"], pt["position"]))
            if best is None or key < best[0]:
                best = (key, pt, lab)
        if best is not None:
            chosen[h["hand"]] = make_item(h["hand"], best[1], best[2], cfg)
    out: Dict[str, Dict[str, dict]] = {n: {} for n in SET_ORDER}
    for hand, it in chosen.items():
        s = set_of(it["prompt"], cfg)
        it["split"] = s
        rank = _h(seed, "dedupe", hand, it["prompt"])
        cur = out[s].get(it["prompt"])
        if cur is None or rank < cur[0]:
            out[s][it["prompt"]] = (rank, it)
    return {s: sorted((v[1] for v in out[s].values()), key=lambda it: it["id"]) for s in SET_ORDER}


def in_family(item: dict, family: str) -> bool:
    """`FB` is the union of its size sub-families (`FB-s`, `FB-m`, `FB-l`)."""
    return item["family"] == family or (family == "FB" and item["family"].startswith("FB-"))


def write_split(path: Path, items: Iterable[dict]) -> str:
    """Write items as JSONL (sorted keys, one per line) and return the file SHA-256."""
    text = "".join(json.dumps(it, sort_keys=True, separators=(",", ":")) + "\n" for it in items)
    Path(path).write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompts_of(items: Iterable[dict]) -> set:
    return {it["prompt"] for it in items}


# ── command line: build and write the sets ────────────────────────────────────

SPLIT_DIR = Path(__file__).resolve().parents[2] / "data" / "weight-edit"
CORPUS_CHECKSUMS = "data/CHECKSUMS.txt"


def load_cfg(path: Path) -> dict:
    import tomllib

    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def build_cfg_sha(cfg: dict) -> str:
    """SHA-256 of the three sections the sets depend on (canonical JSON)."""
    sub = {k: cfg[k] for k in ("family", "oracle", "splits")}
    return hashlib.sha256(json.dumps(sub, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_all(cfg: dict, out_dir: Path, corpus_path: Path) -> str:
    """Build the sets from `corpus_path` (test.jsonl) and write `splits/*.jsonl` and
    `splits/MANIFEST.txt`; returns the text of the manifest."""
    sp = build_splits(cfg, path=corpus_path)
    d = Path(out_dir) / "splits"
    d.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Data sets of the weight-editing experiment (one item per hand, one set per prompt).",
        "# Rebuild: python -m pokerlm.weightedit.splits --build   (needs POKERLM_CORPUS_DIR)",
        f"corpus test.jsonl sha256 {corpus.file_sha256(corpus_path)}",
        f"equity-table.json sha256 {oracle.table_sha256()}",
        f"config (family+oracle+splits) sha256 {build_cfg_sha(cfg)}",
    ]
    for name in SET_ORDER:
        sha = write_split(d / f"{name}.jsonl", sp[name])
        fams = {}
        for it in sp[name]:
            fams[it["family"]] = fams.get(it["family"], 0) + 1
        lines.append(f"{name}.jsonl sha256 {sha} items {len(sp[name])} " +
                     " ".join(f"{k}={fams[k]}" for k in sorted(fams)))
    text = "\n".join(lines) + "\n"
    (d / "MANIFEST.txt").write_text(text, encoding="utf-8")
    return text


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import sys

    p = argparse.ArgumentParser(description="Build the data sets of the weight-edit experiment.")
    p.add_argument("--build", action="store_true", required=True)
    p.add_argument("--prereg", default=str(SPLIT_DIR / "preregistration.toml"))
    p.add_argument("--out", default=str(SPLIT_DIR))
    p.add_argument("--corpus-dir", default=None)
    args = p.parse_args(argv)
    cdir = corpus.corpus_dir(args.corpus_dir)
    sums = {}
    for line in (Path(__file__).resolve().parents[2] / CORPUS_CHECKSUMS).read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and not line.startswith("#"):
            sums[parts[1]] = parts[0]
    corpus.verify_corpus(cdir, {"test.jsonl": sums["test.jsonl"]})
    sys.stdout.write(write_all(load_cfg(Path(args.prereg)), Path(args.out), cdir / "test.jsonl"))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
