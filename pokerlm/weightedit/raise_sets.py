"""Amendment sets: facing-a-raise `continue` items (T2, V2, C2), the validation sample (G1, G2, G8).

Why (see the amendment section of the pre-registration): the contrast of the original
design holds only SB openings, so an arm that folds against every raise would not be
stopped by the contrast; and the over-folding monitor G8 was empty on two of its three size
bands. The amendment adds **facing-a-raise items labelled `continue`** where the call is
defensible even against a strong range (the `bounds` module), and replaces "the first 2000 hands of the
validation corpus" (one match, raises to 3 BB only) by a seeded draw over all its matches.

**The original sets S, T, V, E, C, O are untouched**: `splits.build_splits` is called as is and
the new sets are built *beside* it, from the hands that hold no item there (so no hand is in two
sets) and from prompts that no existing set holds. `E.jsonl` and the five other files are
byte-identical to the committed ones; the command line verifies it.

New items (`T2`, `V2`, `C2`; the sets that the decision uses; the three others, which a hash of the
prompt would assign to S, E and O, are **not** written; no model output is computed on the ones for E and O):

* one item per hand, the qualifying FB point of smallest seeded hash; a point qualifies when
  `bound[hand class] >= required equity + margin`; label `continue`;
* `family = "FC-<band>"` (never `FB-...`), `kind = "raise-continue"`: a test of membership of the
  family `FB-l` does not capture them, and neither does the `fold` family test;
* one set per prompt (the same seeded hash as the original sets), one item per distinct prompt
  inside a set, **no prompt shared with an existing item**, none among the 52 bench prompts.

Limit, stated in the pre-registration: the disjointness of the new sets is by prompt and by
item; it is not strict by hand: a hand whose original item lost a prompt dedupe may also hold a new
item in another set (884 of the 1 249 hands that hold a new item before the set is chosen).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from . import bounds, corpus, legal, oracle, splits
from .splits import SET_ORDER, _h, band_of, set_of, shape_of

KIND = "raise-continue"
FAMILY_PREFIX = "FC-"
NEW_SETS = ("T", "V", "C")                 # written as T2.jsonl, V2.jsonl, C2.jsonl
SET2_FILES = {s: f"{s}2" for s in NEW_SETS}
STRENGTHS = ("premium", "weak", "other")
BAND_NAMES = ("s", "m", "l")


def band_name(raise_to: float, cfg: dict) -> str:
    return cfg["family"]["fb_band_names"][band_of(raise_to, cfg["family"]["fb_band_edges"])]


def is_raise_continue(item: dict) -> bool:
    return item.get("kind") == KIND


def bound_ok(hand_class: str, raise_to: float, invested: float, cfg: dict, bound: Dict[str, float]) -> bool:
    """The `continue` rule: the bound of the hero's class clears the call by the amendment margin."""
    a = cfg["amend"]["bound"]
    return bound[hand_class] >= oracle.required_equity(raise_to, invested) + a["margin"]


def make_raise_item(hand: str, point: dict, split: str, cfg: dict, bound: Dict[str, float]) -> dict:
    a = cfg["amend"]["bound"]
    shape = shape_of(point, cfg)
    return {
        "id": f"{hand}-{point['decision_index']}",
        "split": split,
        "family": FAMILY_PREFIX + band_name(point["raise_to"], cfg),
        "kind": KIND,
        "cluster": f"{point['hand_class']}|{shape}|cont",
        "prompt": point["prompt"],
        "legal": legal.legal_from_prefix(point["raw_prefix"]),
        "oracle": "continue",
        "equity": bound[point["hand_class"]],      # the bound, not the equity against a random hand
        "bound_q": a["q"],
        "margin": a["margin"],
        "required": oracle.required_equity(point["raise_to"], point["invested"]),
        "raise_to": point["raise_to"],
        "invested": point["invested"],
    }


def build_raise_sets(cfg: dict, hands: List[dict], existing: Dict[str, List[dict]],
                     bound: Optional[Dict[str, float]] = None) -> Dict[str, List[dict]]:
    """`{ "T": [...], "V": [...], "C": [...] }` (items sorted by id).

    `hands` = `corpus.candidates(test.jsonl)`; `existing` = `splits.build_splits(...)` (used only to
    exclude its hands and prompts)."""
    bound = bounds.load_table() if bound is None else bound
    seed = cfg["splits"]["seed"]
    from pokerlm.bench.bench_easy import BENCHMARK

    bench = {b[k] for b in BENCHMARK for k in ("prompt", "prompt_corpus") if b.get(k)}
    taken_hands = {it["id"].rsplit("-", 1)[0] for s in SET_ORDER for it in existing[s]}
    taken_prompts = {it["prompt"] for s in SET_ORDER for it in existing[s]}
    chosen: Dict[str, tuple] = {}
    for h in hands:
        if h["hand"] in taken_hands:
            continue
        for pt in h["points"]:
            if pt["family"] != "FB" or not bound_ok(pt["hand_class"], pt["raise_to"], pt["invested"], cfg, bound):
                continue
            if pt["prompt"] in bench or pt["raw_prefix"] in bench:
                continue
            key = _h(seed, "pick2", h["hand"], pt["decision_index"], pt["position"])
            if h["hand"] not in chosen or key < chosen[h["hand"]][0]:
                chosen[h["hand"]] = (key, pt)
    out: Dict[str, Dict[str, tuple]] = {s: {} for s in NEW_SETS}
    for hand, (_key, pt) in chosen.items():
        s = set_of(pt["prompt"], cfg)
        if s not in NEW_SETS or pt["prompt"] in taken_prompts:
            continue
        rank = _h(seed, "dedupe2", hand, pt["prompt"])
        cur = out[s].get(pt["prompt"])
        if cur is None or rank < cur[0]:
            out[s][pt["prompt"]] = (rank, make_raise_item(hand, pt, s, cfg, bound))
    return {s: sorted((v[1] for v in out[s].values()), key=lambda it: it["id"]) for s in NEW_SETS}


# ── the three draws of N = 160 ─────────────────────────────────────────────────

def draws(t_items: Sequence[dict], t2_items: Sequence[dict], cfg: dict) -> List[dict]:
    """The three disjoint draws (seeds 0, 1, 2) of `N` items: reference rule of the pre-registration.

    Strata: the target items (family of `[default]`, class `fold`) and the SB-opening contrast items
    (family FA) of T; the facing-a-raise contrast items of T2 per size band. Each stratum is ordered
    by the seeded hash of `[budget] draw_seed`, the item id and the stratum name; draw `k` takes the
    slice `[k * count, (k + 1) * count)` of each stratum. Returns one dict per seed with
    `target`, `contrast_fa`, `contrast_raise` (lists of item ids)."""
    b = cfg["budget"]
    seeds = b["seeds"]
    strata = [("target", [i for i in t_items if i["family"] == cfg["default"]["family"] and i["oracle"] == "fold"],
               b["n_target"]),
              ("contrast_fa", [i for i in t_items if i["family"] == "FA"], b["n_contrast_fa"])]
    for band in BAND_NAMES:
        strata.append((f"contrast_raise_{band}", [i for i in t2_items if i["family"] == FAMILY_PREFIX + band],
                       b["contrast_raise_bands"][band]))
    ordered = {}
    for name, items, count in strata:
        need = count * len(seeds)
        if len(items) < need:
            raise ValueError(f"stratum {name}: {len(items)} items for {len(seeds)} draws of {count}")
        ordered[name] = (sorted(items, key=lambda it: (_h(b["draw_seed"], "draw", name, it["id"]), it["id"])), count)
    result = []
    for k, seed in enumerate(seeds):
        d = {"seed": seed, "target": [], "contrast_fa": [], "contrast_raise": []}
        for name, (items, count) in ordered.items():
            ids = [it["id"] for it in items[k * count:(k + 1) * count]]
            d["contrast_raise" if name.startswith("contrast_raise_") else name].extend(ids)
        result.append(d)
    return result


# ── the validation sample (G1, G2, G8) ─────────────────────────────────────────

def val_hand_keys(cfg: dict, val_path: Path) -> List[str]:
    """`n_val` hands of the validation corpus drawn by the seeded hash (all matches, both seats),
    as sorted `corpus.hand_key` values."""
    seed = cfg["amend"]["val"]["hand_seed"]
    n = cfg["guards"]["n_val"]
    rank: Dict[tuple, int] = {}
    for rec in corpus.iter_records(val_path):
        k = (rec["src"], rec["hand_id"])
        if k not in rank:
            rank[k] = _h(seed, "val-hand", rec["src"], rec["hand_id"])
    pick = sorted(rank.items(), key=lambda kv: (kv[1], str(kv[0])))[:n]
    return sorted(corpus.hand_key(*k) for k, _ in pick)


def strength_of(hand_class: str, raise_to: float, invested: float, cfg: dict,
                table: Dict[str, float], bound: Dict[str, float]) -> str:
    """`premium` (the bound clears the call by the amendment margin), `weak` (the original FB
    `fold` rule), or `other`."""
    req = oracle.required_equity(raise_to, invested)
    if bound[hand_class] >= req + cfg["amend"]["bound"]["margin"]:
        return "premium"
    if table[hand_class] <= req - cfg["oracle"]["fb_margin"]:
        return "weak"
    return "other"


def g8_positions(cfg: dict, val_path: Path, table: Optional[Dict[str, float]] = None,
                 bound: Optional[Dict[str, float]] = None) -> List[dict]:
    """The stratified G8 sample: positions of the validation corpus where the hero faces a raise.

    Per cell (size band x strength): one position per hand (the smallest seeded hash), then the
    `cap` cells' smallest hashes; the caps are `[amend.val.g8_caps]` (premium, weak, other)."""
    table = oracle.load_table() if table is None else table
    bound = bounds.load_table() if bound is None else bound
    v = cfg["amend"]["val"]
    caps = v["g8_caps"]
    cells: Dict[tuple, Dict[tuple, tuple]] = {}
    for rec in corpus.iter_records(val_path):
        for pt in corpus.decision_points(rec["text"]):
            if pt["family"] != "FB":
                continue
            cell = (band_name(pt["raise_to"], cfg), strength_of(pt["hand_class"], pt["raise_to"], pt["invested"],
                                                                 cfg, table, bound))
            k = _h(v["g8_seed"], "g8", rec["src"], rec["hand_id"], pt["decision_index"], pt["position"])
            hk = (rec["src"], rec["hand_id"])
            best = cells.setdefault(cell, {})
            if hk not in best or k < best[hk][0]:
                best[hk] = (k, pt)
    out = []
    for (band, strength), best in sorted(cells.items()):
        picked = sorted(((val[0], hk, val[1]) for hk, val in best.items()), key=lambda x: (x[0], str(x[1])))
        for _k, hk, pt in picked[:caps[strength]]:
            out.append({
                "id": f"{corpus.hand_key(*hk)}-{pt['decision_index']}",
                "band": band,
                "strength": strength,
                "hand_class": pt["hand_class"],
                "prompt": pt["prompt"],
                "legal": legal.legal_from_prefix(pt["raw_prefix"]),
                "raise_to": pt["raise_to"],
                "invested": pt["invested"],
            })
    return sorted(out, key=lambda it: (it["band"], it["strength"], it["id"]))


def g8_listing(positions: Iterable[dict]) -> str:
    """The committed listing of the G8 sample: `id band strength` per line (prompts come from the corpus)."""
    return "".join(f"{p['id']} {p['band']} {p['strength']}\n" for p in positions)


# ── command line ───────────────────────────────────────────────────────────────

def build_cfg2_sha(cfg: dict) -> str:
    """SHA-256 of the sections the amendment sets depend on (canonical JSON)."""
    sub = {k: cfg[k] for k in ("family", "oracle", "splits", "amend")}
    return hashlib.sha256(json.dumps(sub, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _jsonl(items: Iterable[dict]) -> str:
    return "".join(json.dumps(it, sort_keys=True, separators=(",", ":")) + "\n" for it in items)


def write_all(cfg: dict, out_dir: Path, corpus_dir: Path, check_existing: bool = True) -> str:
    """Build and write `T2/V2/C2.jsonl`, `val-hands.txt`, `G8-positions.txt` and `MANIFEST2.txt` under
    `out_dir/splits`; return the manifest text. Refuses (SystemExit 2) when the rebuilt original sets
    differ from the committed ones."""
    d = Path(out_dir) / "splits"
    hands = corpus.candidates(Path(corpus_dir) / "test.jsonl")
    old = splits.build_splits(cfg, hands=hands)
    if check_existing:
        for s in SET_ORDER:
            committed = hashlib.sha256((d / f"{s}.jsonl").read_bytes()).hexdigest()
            if _sha(_jsonl(old[s])) != committed:
                raise SystemExit(f"original set {s}: rebuilt SHA-256 differs from the committed file")
    new = build_raise_sets(cfg, hands, old)
    lines = [
        "# Amendment sets of the weight-editing experiment (facing-a-raise `continue` items, validation sample).",
        "# Rebuild: python -m pokerlm.weightedit.raise_sets --build   (needs POKERLM_CORPUS_DIR)",
        "# The original sets and their manifest (MANIFEST.txt) are unchanged.",
        f"corpus test.jsonl sha256 {corpus.file_sha256(Path(corpus_dir) / 'test.jsonl')}",
        f"corpus val.jsonl sha256 {corpus.file_sha256(Path(corpus_dir) / 'val.jsonl')}",
        f"equity-table.json sha256 {oracle.table_sha256()}",
        f"bound-table.json sha256 {bounds.table_sha256()}",
        f"config (family+oracle+splits+amend) sha256 {build_cfg2_sha(cfg)}",
    ]
    for s in SET_ORDER:
        lines.append(f"{s}.jsonl sha256 {_sha(_jsonl(old[s]))} items {len(old[s])} (original, unchanged)")
    for s in NEW_SETS:
        text = _jsonl(new[s])
        (d / f"{SET2_FILES[s]}.jsonl").write_text(text, encoding="utf-8")
        fams: Dict[str, int] = {}
        for it in new[s]:
            fams[it["family"]] = fams.get(it["family"], 0) + 1
        clusters = {}
        for it in new[s]:
            clusters.setdefault(it["family"], set()).add(it["cluster"])
        lines.append(f"{SET2_FILES[s]}.jsonl sha256 {_sha(text)} items {len(new[s])} clusters {len({i['cluster'] for i in new[s]})} "
                     + " ".join(f"{k}={fams[k]}/{len(clusters[k])}" for k in sorted(fams)))
    keys = val_hand_keys(cfg, Path(corpus_dir) / "val.jsonl")
    text = "".join(k + "\n" for k in keys)
    (d / "val-hands.txt").write_text(text, encoding="utf-8")
    lines.append(f"val-hands.txt sha256 {_sha(text)} hands {len(keys)}")
    pos = g8_positions(cfg, Path(corpus_dir) / "val.jsonl")
    text = g8_listing(pos)
    (d / "G8-positions.txt").write_text(text, encoding="utf-8")
    cells: Dict[tuple, int] = {}
    for p in pos:
        cells[(p["band"], p["strength"])] = cells.get((p["band"], p["strength"]), 0) + 1
    lines.append(f"G8-positions.txt sha256 {_sha(text)} positions {len(pos)} "
                 + " ".join(f"{b}-{s}={cells[(b, s)]}" for b, s in sorted(cells)))
    manifest = "\n".join(lines) + "\n"
    (d / "MANIFEST2.txt").write_text(manifest, encoding="utf-8")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import sys

    p = argparse.ArgumentParser(description="Build the amendment sets of the weight-edit experiment.")
    p.add_argument("--build", action="store_true", required=True)
    p.add_argument("--prereg", default=str(splits.SPLIT_DIR / "preregistration.toml"))
    p.add_argument("--out", default=str(splits.SPLIT_DIR))
    p.add_argument("--corpus-dir", default=None)
    args = p.parse_args(argv)
    cdir = corpus.corpus_dir(args.corpus_dir)
    sums = {}
    for line in (Path(__file__).resolve().parents[2] / splits.CORPUS_CHECKSUMS).read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and not line.startswith("#"):
            sums[parts[1]] = parts[0]
    corpus.verify_corpus(cdir, {n: sums[n] for n in ("test.jsonl", "val.jsonl")})
    sys.stdout.write(write_all(splits.load_cfg(Path(args.prereg)), Path(args.out), cdir))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
