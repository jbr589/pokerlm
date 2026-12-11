"""`python -m pokerlm.benchhu fidelity`: imitation fidelity of a checkpoint on the solver lot `S` (contract BC1, BC3, BC4).

The measure is the one of the `feasibility` function of the report module of `pokerlm.distill` (T1): for every item of a tree, `Q` is the model's
probability of the legal tokens renormalised, `P` the solver target projected on the same tokens, and the item's value
is `pokerlm.distill.metrics.kl(P, Q)` (T = 1). Imported, never copied; the per-tree and per-class aggregation, which
`feasibility` does not expose, is the only thing added here.

- unit of analysis = the board class; the three lines (`L1`, `L2`, `L3`) of a tree live in the same cluster
  (`lots.grappe_s`); the value of a line is the mean KL of its items;
- reference alone (gate B): `KL_ref` per class, hence the base; a candidate given a reference result adds
  `delta_root = KL_ref - KL_cand` per line and per class, and the ratio `KL_cand / KL_ref` per class (BC4);
- bootstrap by cluster through `lots.cluster_bootstrap` -> `weightedit.metrics.cluster_ratio_samples`, seed
  `inventory.BENCH_BOOT`; the ratio of the totals is the weighted mean of the per-class ratios, weights `KL_ref`;
- two lots are two measures that are never pooled: V (the 201 trees of the follow-up) and the reserved roots (the
  trees of `roots-manifest.json`): `pool` and `compare` raise `FidelityMixError` (a `lots.LotMixError`) when the lot
  of their inputs differ.

Pure as far as possible: `read_targets` reads the JSON files of a directory (read-only), `measure` and `compare` are
functions of in-memory records; the model is an argument (`prob_fn`), loaded by the command line only
(`pokerlm.distill.ranges.load_reference`). The result is a plain dict; `dumps` writes it with sorted keys, so two runs
on the same inputs write the same bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pokerlm.benchhu import inventory, lots
from pokerlm.distill import metrics as kl_metrics
from pokerlm.weightedit.metrics import cluster_ratio_samples

REPO_ROOT = Path(__file__).resolve().parents[2]
FIDELITY_LOTS = ("v", "roots")
LINES = ("L1", "L2", "L3")
N_BOOT = 2000
BATCH = 256  # prompts per forward pass, as `report.feasibility`
VERSION = 1
CAMPAIGN_WORK_NAME = "jbr-distill"


class FidelityError(ValueError):
    """A refusal: empty or incomplete targets, wrong checkpoint, inconsistent inputs."""


class FidelityMixError(lots.LotMixError):
    """Results of two different lots (V and the reserved roots) were pooled or compared."""


# ── targets ──────────────────────────────────────────────────────────────────

def tree_id(cls: str, line: str) -> str:
    """Same spelling as `pokerlm.distill.generate.tree_id`."""
    return f"{cls}|{line}"


def tree_stem(cls: str, line: str) -> str:
    """Same spelling as `pokerlm.distill.generate.tree_stem` (the file name without `.json`)."""
    return f"{cls}_{line}"


def sha256_file(path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def targets_digest(file_digests: Mapping[str, str]) -> str:
    """SHA-256 of the list of the targets: one `tree id<TAB>sha256 of its file` line per tree, tree ids in sorted order."""
    text = "".join(f"{tid}\t{file_digests[tid]}\n" for tid in sorted(file_digests))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Targets:
    """The tree records of one directory, in the order of `expected`, with the digest of each file."""

    def __init__(self, records: Dict[str, dict], digests: Dict[str, str]):
        self.records = records
        self.digests = digests


def read_targets(directory, expected: Sequence[Tuple[str, str]]) -> Targets:
    """Reads the files of `expected` (`[(class, line), ...]`) from `directory`, READ ONLY.

    Refused (`FidelityError`): an empty or missing directory; a missing tree; a file that is not in `expected`; a file
    whose SHA-256 differs from the `manifest.json` of the directory when it holds one."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FidelityError(f"targets directory {directory} does not exist")
    present = sorted(p for p in directory.glob("*.json") if p.name != "manifest.json")
    if not present:
        raise FidelityError(f"targets directory {directory} holds no tree file")
    want = {tree_stem(c, line): tree_id(c, line) for c, line in expected}
    if len(want) != len(list(expected)):
        raise FidelityError("the expected trees hold a duplicate")
    if not want:
        raise FidelityError("no expected tree: nothing to measure")
    have = {p.stem for p in present}
    missing = sorted(want[s] for s in set(want) - have)
    extra = sorted(have - set(want))
    if missing:
        raise FidelityError(f"incomplete targets: {len(missing)} of {len(want)} expected tree(s) missing in {directory} "
                            f"(first: {missing[:3]})")
    if extra:
        raise FidelityError(f"unexpected targets: {len(extra)} file(s) of {directory} are not in the expected list "
                            f"(first: {extra[:3]})")
    listed = {}
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file():
        listed = json.loads(manifest_path.read_text(encoding="utf-8"))
    records, digests = {}, {}
    for c, line in expected:
        tid = tree_id(c, line)
        path = directory / f"{tree_stem(c, line)}.json"
        digest = sha256_file(path)
        if tid in listed and listed[tid] != digest:
            raise FidelityError(f"{path.name}: its SHA-256 differs from the manifest of the directory")
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("tree") != tid:
            raise FidelityError(f"{path.name}: holds tree {record.get('tree')!r}, expected {tid!r}")
        records[tid], digests[tid] = record, digest
    return Targets(records, digests)


# ── the measure ──────────────────────────────────────────────────────────────

def item_kl(item: Mapping, row: Sequence[float], token_to_id: Mapping[str, int]) -> float:
    """KL of the target of an item against the model's distribution `row` (full vocabulary), restricted to the legal
    tokens and renormalised (the construction of `report.feasibility`), through `metrics.kl`."""
    q = np.array([row[token_to_id[t]] for t in item["legal"]], dtype=np.float64)
    q = q / q.sum()
    return kl_metrics.kl(item["P"], q)


def tree_item_kls(record: Mapping, prob_fn: Callable[[List[str]], np.ndarray], token_to_id: Mapping[str, int],
                  batch: int = BATCH) -> List[float]:
    """The KL of every item of a tree (in the order of the file)."""
    items = record["items"]
    out: List[float] = []
    for k in range(0, len(items), batch):
        chunk = items[k:k + batch]
        probs = np.asarray(prob_fn([it["prompt"] for it in chunk]), dtype=np.float64)
        out.extend(item_kl(it, row, token_to_id) for it, row in zip(chunk, probs))
    return out


def measure(targets: Targets, prob_fn: Callable[[List[str]], np.ndarray], *, batch: int = BATCH) -> Dict[str, dict]:
    """`{tree id: {"class", "line", "n_items", "kl_sum", "converged"}}`: the sum of the item KL of every tree."""
    from pokerlm.lang.vocab import TOKEN_TO_ID

    out: Dict[str, dict] = {}
    for tid in sorted(targets.records):
        record = targets.records[tid]
        cls, _, line = tid.partition("|")
        values = tree_item_kls(record, prob_fn, TOKEN_TO_ID, batch)
        out[tid] = {"class": cls, "line": line, "n_items": len(values), "kl_sum": float(np.sum(values)) if values else 0.0,
                    "converged": bool(record.get("converged"))}
    return out


# ── aggregation: lines -> classes, bootstrap by class ────────────────────────

def _line_values(measured: Mapping[str, dict]) -> Tuple[List[str], List[float], List[int]]:
    """Per tree with at least one item: id, mean item KL (the value of the line), item count. Trees without any item
    are left out (reported by `summary`)."""
    ids, values, counts = [], [], []
    for tid in sorted(measured):
        entry = measured[tid]
        if entry["n_items"] > 0:
            ids.append(tid)
            values.append(entry["kl_sum"] / entry["n_items"])
            counts.append(entry["n_items"])
    return ids, values, counts


def _interval(samples) -> Dict[str, float]:
    low, high = lots.percentile_interval(samples)
    return {"ci_low": low, "ci_high": high}


def summary(measured: Mapping[str, dict], *, n_boot: int = N_BOOT, seed: int = inventory.BENCH_BOOT) -> dict:
    """The fidelity of ONE checkpoint on ONE lot: per line, per class, and the bootstrap by class of the mean.

    The mean is over the lines, a class weighing as many lines as it holds (3, `lots.cluster_bootstrap`)."""
    ids, values, counts = _line_values(measured)
    if not ids:
        raise FidelityError("no tree with an item: nothing to measure")
    classes: Dict[str, dict] = {}
    for tid, value, n in zip(ids, values, counts):
        entry = classes.setdefault(measured[tid]["class"], {"lines": {}, "n_items": 0})
        entry["lines"][measured[tid]["line"]] = value
        entry["n_items"] += n
    for entry in classes.values():
        entry["kl"] = float(np.mean(list(entry["lines"].values())))
    cluster_of = [lots.grappe_s((measured[tid]["class"], measured[tid]["line"])) for tid in ids]
    samples = lots.cluster_bootstrap(values, cluster_of, n_boot=n_boot, seed=seed)
    class_kl = [classes[c]["kl"] for c in sorted(classes)]
    total_items = sum(counts)
    return {
        "counts": {
            "roots": len(measured), "roots_with_items": len(ids), "roots_without_items": len(measured) - len(ids),
            "classes": len(classes), "lines": len(ids), "items": total_items,
            "non_converged_roots": sum(1 for e in measured.values() if not e["converged"]),
        },
        "kl": {
            "mean": float(np.mean(values)), **_interval(samples),
            "class_median": float(np.median(class_kl)), "class_min": float(np.min(class_kl)),
            "class_max": float(np.max(class_kl)),
            "item_pooled_mean": float(sum(measured[t]["kl_sum"] for t in ids) / total_items),
        },
        "bootstrap": {"unit": "board class (the lines of a tree in the same cluster)", "n_boot": n_boot, "seed": seed,
                      "sampler": "pokerlm.weightedit.metrics.cluster_ratio_samples", "level": 0.95},
        "per_class": {c: {"kl": classes[c]["kl"], "n_items": classes[c]["n_items"], "lines": classes[c]["lines"]}
                      for c in sorted(classes)},
    }


def pool(results: Mapping[str, object]):
    """The result of ONE lot, as is; the results of two lots (`v`, `roots`) are never pooled."""
    for name in results:
        if name not in FIDELITY_LOTS:
            raise ValueError(f"unknown fidelity lot {name!r} (expected among {list(FIDELITY_LOTS)})")
    if len(results) > 1:
        raise FidelityMixError(f"the lots V and roots are never aggregated: got {sorted(results)}")
    if not results:
        raise ValueError("no lot to pool")
    return next(iter(results.values()))


def compare(reference: Mapping[str, dict], candidate: Mapping[str, dict], *, n_boot: int = N_BOOT,
            seed: int = inventory.BENCH_BOOT) -> dict:
    """`delta_root = KL_ref - KL_cand` per line and per class, the ratio `KL_cand / KL_ref` per class, the bootstrap
    by class of the mean delta and of the ratio of the totals. Both inputs are `measure` outputs of the same trees."""
    if set(reference) != set(candidate):
        raise FidelityError("the reference and the candidate were not measured on the same trees")
    ref_ids, ref_values, _ = _line_values(reference)
    cand_ids, cand_values, _ = _line_values(candidate)
    if ref_ids != cand_ids:
        raise FidelityError("the reference and the candidate have items on different trees")
    delta = [r - c for r, c in zip(ref_values, cand_values)]
    cluster_of = [lots.grappe_s((reference[t]["class"], reference[t]["line"])) for t in ref_ids]
    delta_samples = lots.cluster_bootstrap(delta, cluster_of, n_boot=n_boot, seed=seed)
    ref_by_class: Dict[str, List[float]] = {}
    cand_by_class: Dict[str, List[float]] = {}
    for tid, r, c in zip(ref_ids, ref_values, cand_values):
        ref_by_class.setdefault(reference[tid]["class"], []).append(r)
        cand_by_class.setdefault(reference[tid]["class"], []).append(c)
    names = sorted(ref_by_class)
    kl_ref = np.array([np.mean(ref_by_class[c]) for c in names])
    kl_cand = np.array([np.mean(cand_by_class[c]) for c in names])
    if not np.all(kl_ref > 0.0):
        raise FidelityError("a class has a null reference KL: the ratio is undefined")
    ratio = kl_cand / kl_ref
    ratio_samples = cluster_ratio_samples(ratio, kl_ref, n_boot, seed)
    return {
        "delta_root": {"mean": float(np.mean(delta)), **_interval(delta_samples),
                       "per_line": {t: r - c for t, r, c in zip(ref_ids, ref_values, cand_values)}},
        "ratio": {"total": float(kl_cand.sum() / kl_ref.sum()), **_interval(ratio_samples),
                  "per_class": {c: float(v) for c, v in zip(names, ratio)},
                  "per_class_delta": {c: float(r - k) for c, r, k in zip(names, kl_ref, kl_cand)},
                  "class_median": float(np.median(ratio))},
        "bootstrap": {"unit": "board class", "n_boot": n_boot, "seed": seed,
                      "sampler": "pokerlm.weightedit.metrics.cluster_ratio_samples", "level": 0.95},
    }


# ── the result file ──────────────────────────────────────────────────────────

def dumps(result: Mapping) -> str:
    """Deterministic text of a result: sorted keys, fixed indent, final newline."""
    return json.dumps(result, sort_keys=True, indent=2) + "\n"


def build_result(*, lot: str, targets: Targets, measured: Mapping[str, dict], checkpoint_sha256: str,
                 n_boot: int = N_BOOT, reference: Optional[Mapping] = None) -> dict:
    """The JSON result (no clock, no path: the same inputs write the same bytes). Nothing of the targets leaves it but
    counts, KL values and fingerprints (RC9). With `reference` (the result of the reference on the same lot and the
    same targets) it adds `against_reference`: `delta_root` and the ratio per class."""
    if lot not in FIDELITY_LOTS:
        raise ValueError(f"unknown fidelity lot {lot!r} (expected among {list(FIDELITY_LOTS)})")
    result = {
        "version": VERSION, "lot": lot, "kind": "fidelity",
        "role": "reference" if reference is None else "candidate",
        "checkpoint_sha256": checkpoint_sha256,
        "targets": {"sha256": targets_digest(targets.digests), "trees": len(targets.digests)},
        **summary(measured, n_boot=n_boot),
        "per_root": {tid: dict(measured[tid]) for tid in sorted(measured)},
    }
    if reference is not None:
        if reference["lot"] != lot:
            raise FidelityMixError(f"the reference result is of lot {reference['lot']!r}, this one of {lot!r}")
        if reference["targets"]["sha256"] != result["targets"]["sha256"]:
            raise FidelityError("the reference was measured on other targets (SHA-256 of the list differs)")
        result["reference"] = {"checkpoint_sha256": reference["checkpoint_sha256"]}
        result["against_reference"] = compare(reference["per_root"], measured, n_boot=n_boot)
    return result


# ── command line ─────────────────────────────────────────────────────────────

def expected_trees(lot: str, manifest: Optional[Path]) -> List[Tuple[str, str]]:
    """The trees the lot must hold: the 201 of V (`pokerlm.distill.splits`, imported), or those of the roots manifest."""
    if lot == "v":
        from pokerlm.distill import splits

        return [tuple(t) for t in splits.trees("V")]
    if manifest is None:
        raise FidelityError("--lot roots needs --manifest (data/bench-hu-v1/roots-manifest.json)")
    data = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if "trees" not in data:
        raise FidelityError(f"{manifest} holds no `trees`")
    return [tuple(t) for t in data["trees"]]


def check_out(out: Path, targets: Path) -> None:
    """The result never lands in the targets directory nor in the work directory of the campaign."""
    resolved, tdir = Path(out).expanduser().resolve(), Path(targets).expanduser().resolve()
    if CAMPAIGN_WORK_NAME in resolved.parts or tdir == resolved.parent or tdir in resolved.parents:
        raise FidelityError(f"--out {out} is inside the targets or the work directory of the campaign: refused")


def main(argv: Sequence[str]) -> int:
    default_manifest = REPO_ROOT / "data" / "bench-hu-v1" / "roots-manifest.json"
    ap = argparse.ArgumentParser(prog="python -m pokerlm.benchhu fidelity")
    ap.add_argument("--lot", required=True, choices=FIDELITY_LOTS)
    ap.add_argument("--targets", type=Path, required=True, help="directory of the tree files (read only)")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--checkpoint-sha256", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=default_manifest, help="roots manifest (lot roots)")
    ap.add_argument("--reference", type=Path, default=None, help="the result of the reference on the same lot: adds delta and ratio")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args(list(argv)[1:])
    try:
        return _run(args)
    except (FidelityError, OSError, KeyError, ValueError) as exc:
        print(f"pokerlm.benchhu fidelity: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


def _run(args) -> int:
    check_out(args.out, args.targets)
    targets = read_targets(args.targets, expected_trees(args.lot, args.manifest if args.lot == "roots" else None))
    if not args.checkpoint.is_file():
        raise FidelityError(f"checkpoint {args.checkpoint} not found")
    digest = sha256_file(args.checkpoint)
    if digest != args.checkpoint_sha256:
        raise FidelityError(f"checkpoint SHA-256 {digest} differs from --checkpoint-sha256")
    reference = None
    if args.reference is not None:
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        if reference.get("lot") != args.lot:
            raise FidelityMixError(f"--reference is of lot {reference.get('lot')!r}, this run of {args.lot!r}")
    from pokerlm.distill.ranges import load_reference

    started = time.monotonic()
    measured = measure(targets, load_reference(args.checkpoint))
    elapsed = time.monotonic() - started
    result = build_result(lot=args.lot, targets=targets, measured=measured, checkpoint_sha256=digest, n_boot=args.n_boot,
                          reference=reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f"{args.out.name}.tmp{os.getpid()}")
    tmp.write_text(dumps(result), encoding="utf-8")
    os.replace(tmp, args.out)
    counts, kl = result["counts"], result["kl"]
    print(f"fidelity {args.lot}: {counts['classes']} classes, {counts['lines']} lines, {counts['items']} items, "
          f"KL mean {kl['mean']:.4f} [{kl['ci_low']:.4f}, {kl['ci_high']:.4f}], {elapsed:.0f} s -> {args.out}")
    return 0


__all__ = [
    "FIDELITY_LOTS", "FidelityError", "FidelityMixError", "Targets", "build_result", "compare", "dumps", "item_kl",
    "main", "measure", "pool", "read_targets", "sha256_file", "summary", "targets_digest", "tree_id", "tree_stem",
]
