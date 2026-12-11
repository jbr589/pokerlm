"""`python -m pokerlm.benchhu roots`: the reserved roots of the solver lot `S`.

The selection itself is `lots.select_roots` (pure, judged by BJ11). Two ways to feed it:

- three explicit JSON inputs (the original form, no import of the distillation campaign):
  `--ranked FILE` (`[[class, line, [card, card, card]], ...]`, best rank first), `--tier FILE` (`[[class, line], ...]`,
  the trees of the tiers that must stay out), `--forbidden FILE` (3-card flops of the training and validation sets),
  `--n N` (at most `N` classes, never above 60);
- `--splits`: the inputs come from `pokerlm.distill.splits` (imported here, never copied): the classes of `Tr` in their
  historical rank (`ranked_trees`), the trees of the largest tier (`tier_trees(10000)`), the flops of the instances
  (`instance`) of the classes of T and V (the filter of AMENDMENT-3 section 1: `tr_flop_excluded`). The number of
  classes is `--n` or `[roots] classes` of `sizes.toml` (`--sizes`). The output is the manifest `roots-manifest.json`:
  classes, SHA-256 of the list, the overlap counts (every one must be 0: a positive overlap is exit 2, nothing written),
  the flops a class shares with a class of the tiers (REPORTED, not filtered) and the exact call of the generation.

The generation is NOT run by the selection. `--generate` (gate B of the plan, run by the orchestrator) builds the context of
`pokerlm.distill.__main__._context` and calls `generate.generate(ctx, "tr", trees, resume=True)` on the 3 lines of each
reserved class, in a work directory of its own (refused when it is, or is inside, the work directory of the campaign).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
from pathlib import Path
from typing import List, Optional, Sequence

from pokerlm.benchhu import lots

REPO_ROOT = Path(__file__).resolve().parents[2]
TIER_LARGEST = 10000
CAMPAIGN_WORK_NAME = "jbr-distill"
LINES = ("L1", "L2", "L3")


def classes_digest(classes: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(classes).encode("utf-8")).hexdigest()


def generation_trees(classes: Sequence[str]) -> List[tuple]:
    """The trees to solve: the three lines of every reserved class."""
    return [(cls, line) for cls in classes for line in LINES]


# ── the inputs from the splits of the campaign ───────────────────────────────

def splits_inputs() -> dict:
    """`ranked` (every tree of Tr, historical order, with its flop), `tier` (the trees of the largest tier), `forbidden`
    (the lots-format flop classes of the instances of T and V) and the parts used by the overlap report."""
    from pokerlm.distill import splits

    parts = splits.split_classes()
    tr = parts["Tr"]
    ranked = [(c, line, splits.instance(c)[0]) for c, line in splits.ranked_trees(len(tr) * len(LINES))]
    tier = splits.tier_trees(TIER_LARGEST)
    forbidden = {lots.flop_class(splits.instance(c)[0]) for name in ("T", "V") for c in parts[name]}
    return {"splits": splits, "parts": parts, "ranked": ranked, "tier": tier, "forbidden": forbidden}


def build_manifest(n: int, *, date: str, inputs: Optional[dict] = None, sizes_n: Optional[int] = None) -> dict:
    """The selection, its overlap checks (every count must be 0, `lots.OverlapError` otherwise), the manifest dict."""
    inputs = inputs or splits_inputs()
    splits, parts = inputs["splits"], inputs["parts"]
    selected = lots.select_roots(inputs["ranked"], inputs["tier"], inputs["forbidden"], n)
    lots.check_no_overlap(selected, inputs["ranked"], inputs["tier"], inputs["forbidden"])
    tier_set = set(inputs["tier"])
    tier_classes = {c for c, _ in inputs["tier"]}
    tier_flops = {lots.flop_class(splits.instance(c)[0]) for c in tier_classes}
    flop_of = {c: lots.flop_class(splits.instance(c)[0]) for c in selected}
    ranks = {}
    for rank, (c, _, _) in enumerate(inputs["ranked"]):
        ranks.setdefault(c, rank)
    overlaps = {
        "with_T_classes": len(set(selected) & set(parts["T"])),
        "with_V_classes": len(set(selected) & set(parts["V"])),
        "with_tier_classes": len(set(selected) & tier_classes),
        "with_T_or_V_flops": sum(1 for c in selected if flop_of[c] in inputs["forbidden"]),
        "with_T_or_V_flops_by_the_campaign_filter": sum(1 for c in selected if splits.tr_flop_excluded(c)),
        "trees_in_the_largest_tier": sum(1 for t in generation_trees(selected) if t in tier_set),
    }
    if any(overlaps.values()):
        raise lots.OverlapError(f"positive overlap: {overlaps}")
    return {
        "version": 1, "command": "python -m pokerlm.benchhu roots --splits", "date": date,
        "rule": "classes of Tr, best historical rank first, none of whose 3 trees is in tier_trees(10000) and whose flop "
                "(up to suit permutation) is not the flop of the instance of a class of T or V (AMENDMENT-3 section 1)",
        "n": len(selected), "n_from_sizes": sizes_n, "classes": selected, "classes_sha256": classes_digest(selected),
        "trees": [list(t) for t in generation_trees(selected)],
        "historical_rank_of_first_tree": {c: ranks[c] for c in selected},
        "flop": flop_of, "tier": TIER_LARGEST, "tier_trees": len(inputs["tier"]),
        "overlaps": overlaps,
        "flops_shared_with_a_class_of_the_tiers_reported_not_filtered": sorted(c for c in selected if flop_of[c] in tier_flops),
        "split": {"T": len(parts["T"]), "V": len(parts["V"]), "Tr": len(parts["Tr"]), "seed": splits.SPLIT_SEED},
        "generation": {
            "call": "from pokerlm.distill import generate; ctx = <_context of pokerlm.distill.__main__>; "
                    "generate.generate(ctx, 'tr', trees, resume=True)",
            "trees": "[(class, line) for class in classes for line in ('L1', 'L2', 'L3')]",
            "work": "a directory of its own (never WORK/targets/tr of the campaign); files land in <work>/targets/tr/",
            "command": "python -m pokerlm.benchhu roots --generate --manifest data/bench-hu-v1/roots-manifest.json "
                       "--work <WORKB>/roots-work --solver <pinned binary> --ckpt <reference checkpoint> --threads 10 --nice 10",
        },
    }


# ── the generation (gate B) ──────────────────────────────────────────────────

def check_work_dir(work) -> None:
    """The reserved roots never land in the work directory of the campaign."""
    resolved = Path(work).expanduser().resolve()
    if CAMPAIGN_WORK_NAME in resolved.parts:
        raise ValueError(f"--work {work} is (or is inside) the work directory of the campaign; give a directory of its own")


def generate_roots(manifest: dict, args) -> dict:
    """Solves the reserved trees. Imports the campaign only here; returns the summary of `generate.generate`."""
    check_work_dir(args.work)
    classes = manifest["classes"]
    if classes_digest(classes) != manifest["classes_sha256"]:
        raise ValueError("the manifest's classes do not match its SHA-256: refused")
    from pokerlm.distill import __main__ as campaign
    from pokerlm.distill import generate as gen

    ctx = campaign._context(args, gen.Params())
    return gen.generate(ctx, "tr", generation_trees(classes), resume=True)


# ── command line ─────────────────────────────────────────────────────────────

def _legacy(args) -> int:
    ranked = [(c, line, flop) for c, line, flop in json.loads(args.ranked.read_text(encoding="utf-8"))]
    tier = [tuple(t) for t in json.loads(args.tier.read_text(encoding="utf-8"))]
    forbidden = {lots.flop_class(f) for f in json.loads(args.forbidden.read_text(encoding="utf-8"))}
    selected = lots.select_roots(ranked, tier, forbidden, args.n)
    lots.check_no_overlap(selected, ranked, tier, forbidden)
    print(json.dumps({"classes": selected, "n": len(selected), "sha256": classes_digest(selected)}, sort_keys=True, indent=2))
    return 0


def main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m pokerlm.benchhu roots")
    ap.add_argument("--ranked", type=Path)
    ap.add_argument("--tier", type=Path)
    ap.add_argument("--forbidden", type=Path)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--splits", action="store_true", help="take the inputs from pokerlm.distill.splits")
    ap.add_argument("--sizes", type=Path, default=REPO_ROOT / "data" / "bench-hu-v1" / "sizes.toml")
    ap.add_argument("--date", default=None, help="date written in the manifest (ISO)")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "bench-hu-v1" / "roots-manifest.json")
    ap.add_argument("--generate", action="store_true", help="gate B: solve the reserved trees (never run by the selection)")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--solver", default=None)
    ap.add_argument("--resources", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--ulimit-kb", type=int, default=12_000_000)
    ap.add_argument("--timeout", type=float, default=None)
    args = ap.parse_args(list(argv)[1:])
    try:
        if args.generate:
            if args.manifest is None:
                ap.error("--generate needs --manifest")
            summary = generate_roots(json.loads(args.manifest.read_text(encoding="utf-8")), args)
            print(json.dumps(summary, sort_keys=True))
            return 0
        if args.splits:
            if not args.date:
                ap.error("--splits needs --date (the manifest is deterministic: the date is an input)")
            sizes_n = None
            if args.n is None:
                sizes_n = int(tomllib.loads(args.sizes.read_text(encoding="utf-8"))["roots"]["classes"])
            manifest = build_manifest(args.n if args.n is not None else sizes_n, date=args.date, sizes_n=sizes_n)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            print(f"written {args.out}: {manifest['n']} classes, sha256 {manifest['classes_sha256']}")
            return 0
        missing = [f"--{name}" for name in ("ranked", "tier", "forbidden") if getattr(args, name) is None]
        if missing:
            ap.error(f"the following arguments are required: {', '.join(missing)} (or --splits)")
        args.n = lots.MAX_ROOTS if args.n is None else args.n
        return _legacy(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"pokerlm.benchhu roots: {exc}", file=sys.stderr)
        return 2


__all__ = ["build_manifest", "check_work_dir", "classes_digest", "generate_roots", "generation_trees", "main", "splits_inputs"]
