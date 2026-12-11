"""Reports over generated trees: the fingerprints, the statistics of the Contract, the feasibility estimate.

Everything is read from the tree files of the work directory; only counts, rates and fingerprints leave it
(`manifest`, `stats`), plus the KL of the reference on V (`feasibility`, non-committing: the official
calibration is a later step).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from . import generate as gen
from . import items as items_mod
from . import metrics, power, splits
from .splits import N_T, N_V

# Thresholds of the Contract (STOP and report beyond them).
MAX_OUTSIDE_LEGAL = 0.02
MAX_PROMPT_COLLISIONS = 0.01
MAX_NON_CONVERGED = 0.05
MAX_COLLISION_NODES = 0.02
MAX_ERROR_SHARE = 0.02


def tree_files(directory: Path) -> List[Path]:
    return sorted(p for p in Path(directory).glob("*.json") if p.name != "manifest.json")


def _expected_stems(n: int) -> Dict[str, str]:
    """`{file stem: tree id}` of the tier of `n` trees of Tr (through the module: `splits.tier_trees`)."""
    return {gen.tree_stem(c, line): gen.tree_id(c, line) for c, line in splits.tier_trees(n)}


def _stem_id(stem: str) -> str:
    cls, _, line = stem.rpartition("_")
    return gen.tree_id(cls, line) if cls else stem


def tier_discrepancies(directory: Path, n: int):
    """`(extra, missing)`: the tree ids of the files of `directory` that are not in the tier of `n` trees of
    Tr, and the ids of the tier whose file is absent."""
    expected = _expected_stems(n)
    present = {p.stem for p in tree_files(directory)}
    extra = sorted(_stem_id(s) for s in present - set(expected))
    missing = sorted(expected[s] for s in set(expected) - present)
    return extra, missing


def check_tier(work: Path, tiers: Sequence[str], n: Optional[int]) -> None:
    """The directory of `tr` must hold exactly the files of `splits.tier_trees(n)`, else `GenerateError`."""
    if "tr" not in tiers:
        return
    if n is None:
        raise gen.GenerateError("the tier `tr` needs --n: its directory is checked against the tier list")
    extra, missing = tier_discrepancies(gen.tier_dir(work, "tr"), n)
    if extra or missing:
        parts = []
        if extra:
            parts.append(f"{len(extra)} tree(s) outside the tier of {n}: {', '.join(extra[:10])}" + (" ..." if len(extra) > 10 else ""))
        if missing:
            parts.append(f"{len(missing)} tree(s) of the tier of {n} not generated: {', '.join(missing[:10])}" + (" ..." if len(missing) > 10 else ""))
        raise gen.GenerateError("the directory of `tr` is not the tier list: " + "; ".join(parts))


def prune(work: Path, tier: str, n: int, *, dry_run: bool = False) -> List[str]:
    """Deletes the tree files of `tier` (`tr` only) that are not in the tier of `n` trees; returns their ids.

    A file of the tier list, `manifest.json` and any other tier directory are never touched."""
    if tier != "tr":
        raise gen.GenerateError(f"prune handles the tier `tr` only, got {tier!r}")
    directory = gen.tier_dir(work, tier)
    keep = set(_expected_stems(n))
    pruned: List[str] = []
    for path in tree_files(directory):
        if path.stem in keep:
            continue
        pruned.append(_stem_id(path.stem))
        if not dry_run:
            path.unlink()
    return pruned


def _sub_boards_of(classes: Sequence[str]) -> List[frozenset]:
    return [splits.sub_boards(c) for c in classes]


@lru_cache(maxsize=None)
def _flop_sets() -> Dict[str, frozenset]:
    sc = splits.split_classes()
    return {name: frozenset(splits.flop_class(c) for c in sc[name]) for name in ("T", "V")}


def overlap(tier_classes: Iterable[str]) -> Dict:
    """The overlap record of AMENDMENT-3 over the classes of the tier (a class counts once).

    `class_overlap`: classes shared between two of T, V and the tier. `flop_overlap`: classes of the first set
    whose flop class is the flop class of a class of the second. `sub_board_sharing`: classes of each set that
    share any three-card sub-board with a class of one of the other two sets (reported, never a stop).
    `stop`: a class overlap, or a flop shared by the tier with T or V (V/T is reported only)."""
    sc = splits.split_classes()
    sets = {"T": list(sc["T"]), "V": list(sc["V"]), "tier": list(dict.fromkeys(tier_classes))}
    members = {k: set(v) for k, v in sets.items()}
    class_overlap = {
        "T_V": len(members["T"] & members["V"]),
        "T_tier": len(members["T"] & members["tier"]),
        "V_tier": len(members["V"] & members["tier"]),
    }
    flops = _flop_sets()
    flop_of = {k: [splits.flop_class(c) for c in v] for k, v in sets.items()}
    flop_overlap = {
        "tier_T": sum(f in flops["T"] for f in flop_of["tier"]),
        "tier_V": sum(f in flops["V"] for f in flop_of["tier"]),
        "V_T": sum(f in flops["T"] for f in flop_of["V"]),
    }
    subs = {k: _sub_boards_of(v) for k, v in sets.items()}
    union = {k: frozenset().union(*subs[k]) if subs[k] else frozenset() for k in sets}
    sharing = {}
    for name in sets:
        others = frozenset().union(*[union[k] for k in sets if k != name])
        sharing[name] = sum(1 for s in subs[name] if s & others)
    stop = any(class_overlap.values()) or flop_overlap["tier_T"] > 0 or flop_overlap["tier_V"] > 0
    return {
        "class_overlap": class_overlap,
        "flop_overlap": flop_overlap,
        "sub_board_sharing": sharing,
        "stop": bool(stop),
    }


def manifest(work: Path, tiers: Sequence[str], n: Optional[int] = None) -> Dict:
    """Compact fingerprints: per tier, `{tree id: first 16 hex digits of the SHA-256}`, and one digest of all.

    With `tr`, `n` is required and the directory must hold exactly the files of `splits.tier_trees(n)`."""
    check_tier(work, tiers, n)
    out: Dict = {"format": 1, "digest_prefix_hex_digits": 16, "tiers": {}}
    overall = hashlib.sha256()
    for tier in tiers:
        scanned = gen.scan_manifest(gen.tier_dir(work, tier))
        out["tiers"][tier] = {"n": len(scanned), "trees": {k: v[:16] for k, v in sorted(scanned.items())}}
        for k, v in sorted(scanned.items()):
            overall.update(f"{tier}|{k}|{v}\n".encode("utf-8"))
    out["digest"] = overall.hexdigest()
    return out


def stats(work: Path, tiers: Sequence[str], n: Optional[int] = None) -> Dict:
    """The statistics of the Contract over the trees of the given tiers, and the overlap record (AMENDMENT-3).

    With `tr`, `n` is required and the directory must hold exactly the files of `splits.tier_trees(n)`."""
    check_tier(work, tiers, n)
    tier_classes: List[str] = []
    trees = converged = 0
    window_nodes = collision_nodes = 0
    errors: List[float] = []
    drawn = outside = unreplayable = collisions = river_dropped = kept = 0
    by_category: Dict[str, int] = {c: 0 for c in items_mod.CATEGORIES}
    raise_gap = 0.0
    for tier in tiers:
        for path in tree_files(gen.tier_dir(work, tier)):
            record = json.loads(path.read_text(encoding="utf-8"))
            s = record["stats"]
            trees += 1
            if tier == "tr":
                tier_classes.append(record["tree"].partition("|")[0])
            converged += bool(record["converged"])
            window_nodes += s["window_nodes"]
            collision_nodes += s["collision_nodes"]
            errors.extend(s["rounding_errors"])
            drawn += s["items_drawn"]
            outside += s["items_outside_legal"]
            unreplayable += s.get("items_unreplayable", 0)
            collisions += s["prompt_collisions"]
            river_dropped += s["river_dropped"]
            kept += s["items"]
            raise_gap = max(raise_gap, s["raise_gap_max_bb"])
            for item in record["items"]:
                by_category[item["category"]] += 1
    e = np.asarray(errors, dtype=np.float64)
    non_converged = trees - converged
    survivors = max(drawn - outside - unreplayable, 1)
    result = {
        "tiers": list(tiers),
        "trees": trees,
        "non_converged_trees": non_converged,
        "non_converged_share": non_converged / trees if trees else 0.0,
        "window_nodes": window_nodes,
        "collision_nodes": collision_nodes,
        "collision_node_share": collision_nodes / window_nodes if window_nodes else 0.0,
        "rounding_error": {
            "n": int(e.size),
            "median": float(np.median(e)) if e.size else None,
            "p95": float(np.percentile(e, 95)) if e.size else None,
            "max": float(e.max()) if e.size else None,
        },
        "raise_convention_gap_max_bb": raise_gap,
        "items_drawn": drawn,
        "items_outside_legal": outside,
        "items_unreplayable": unreplayable,
        "outside_legal_share": (outside + unreplayable) / drawn if drawn else 0.0,
        "prompt_collisions": collisions,
        "prompt_collision_share": collisions / survivors if drawn else 0.0,
        "river_items_dropped_by_anti_leak": river_dropped,
        "items": kept,
        "items_by_category": by_category,
        "overlap": overlap(tier_classes),
    }
    result["thresholds"] = {
        "non_converged_share_le_5pct": result["non_converged_share"] <= MAX_NON_CONVERGED,
        "outside_legal_share_le_2pct": result["outside_legal_share"] <= MAX_OUTSIDE_LEGAL,
        "prompt_collision_share_le_1pct": result["prompt_collision_share"] <= MAX_PROMPT_COLLISIONS,
        "collision_node_share_le_2pct": result["collision_node_share"] <= MAX_COLLISION_NODES,
        "no_overlap_stop": not result["overlap"]["stop"],
    }
    result["all_thresholds_met"] = all(result["thresholds"].values())
    return result


def feasibility(work: Path, prob_fn) -> Dict:
    """KL of the reference to the targets of V, the coefficient of variation by cluster and the MDE.

    Non-committing: the official calibration is made later on the same data with its own protocol."""
    values: List[float] = []
    clusters: List[str] = []
    ids = []
    for path in tree_files(gen.tier_dir(work, "v")):
        record = json.loads(path.read_text(encoding="utf-8"))
        for item in record["items"]:
            ids.append(item)
    if not ids:
        raise gen.GenerateError("no item in V: nothing to measure")
    from pokerlm.lang.vocab import TOKEN_TO_ID

    batch = 256
    for k in range(0, len(ids), batch):
        chunk = ids[k : k + batch]
        probs = np.asarray(prob_fn([it["prompt"] for it in chunk]), dtype=np.float64)
        for row, it in zip(probs, chunk):
            q = np.array([row[TOKEN_TO_ID[t]] for t in it["legal"]], dtype=np.float64)
            q = q / q.sum()
            values.append(metrics.kl(it["P"], q))
            clusters.append(it["cluster"])
    keys, sums, counts = power.cluster_rows(values, clusters)
    if len(keys) < 2:
        raise gen.GenerateError(f"{len(keys)} cluster in V: the coefficient of variation needs at least two")
    per_cluster = sums / counts
    cv_v = power.cv(per_cluster)
    mde_value = power.mde(cv_v)
    return {
        "non_committing": True,
        "items": len(values),
        "clusters": int(len(keys)),
        "expected_clusters": N_V,
        "kl_reference_mean": float(np.mean(values)),
        "kl_reference_per_cluster_mean": float(per_cluster.mean()),
        "cv_v": float(cv_v),
        "mde": float(mde_value),
        "n_t": N_T,
        "r_min": power.R_MIN,
        "indeterminate": bool(power.is_indeterminate(mde_value)),
    }
