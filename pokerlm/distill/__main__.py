"""`python -m pokerlm.distill {generate,bench,tiers,manifest,stats,prune,feasibility,loss-breakdown}`.

The solver run (`generate`, `bench`) is long and is meant to be started in the background; `generate` is
resumable (`--resume`). `tiers`, `manifest`, `stats` and `feasibility` are quick reports over files.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

from . import bench as bench_mod
from . import generate as gen
from . import guard, reads, report, tiers

DEFAULT_DATA = gen.repo_root() / "data" / "distill"
ENV_WORK = "POKERLM_DISTILL_WORK"
ENV_SOLVER = "POKERLM_DISTILL_SOLVER"
ENV_CKPT = "POKERLM_REFERENCE_CKPT"


def _env_default(name: str):
    return os.environ.get(name)


def _add_run_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--work", default=_env_default(ENV_WORK), help=f"work directory outside any repository (env {ENV_WORK})")
    p.add_argument("--solver", default=_env_default(ENV_SOLVER), help=f"path of the pinned console solver binary (env {ENV_SOLVER})")
    p.add_argument("--resources", default=None, help="resources directory of the solver (default: TexasSolver/resources beside the binary)")
    p.add_argument("--ckpt", default=_env_default(ENV_CKPT), help=f"reference checkpoint (env {ENV_CKPT})")
    p.add_argument("--threads", type=int, default=10, help="solver threads (the pre-registered cap is 14)")
    p.add_argument("--nice", type=int, default=10)
    p.add_argument("--ulimit-kb", type=int, default=12_000_000, help="address-space limit of the solver, in KB")
    p.add_argument("--timeout", type=float, default=None, help="kill the solver after this many seconds")


def _context(args, params: gen.Params) -> gen.Context:
    for name in ("work", "solver", "ckpt"):
        if not getattr(args, name):
            raise gen.GenerateError(f"--{name} is required (or the {dict(work=ENV_WORK, solver=ENV_SOLVER, ckpt=ENV_CKPT)[name]} variable)")
    if args.threads > 14:
        raise gen.GenerateError(f"--threads {args.threads} exceeds the pre-registered cap of 14")
    pin = gen.load_pin()
    digest = gen.check_binary(args.solver, pin)
    binary = Path(args.solver)
    resources = Path(args.resources) if args.resources else binary.parent / "TexasSolver" / "resources"
    if not resources.is_dir():
        raise gen.GenerateError(f"solver resources not found: {resources}")
    from .ranges import load_reference

    return gen.Context(
        prob_fn=load_reference(args.ckpt),
        binary=binary,
        resources=resources,
        work=Path(args.work),
        pin=pin,
        threads=args.threads,
        nice=args.nice,
        ulimit_kb=args.ulimit_kb,
        timeout_s=args.timeout,
        params=params,
        binary_sha256=digest,
    )


def _write(obj, out: Optional[str]) -> None:
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text, encoding="utf-8")
    print(text, end="")


def cmd_generate(args) -> int:
    if args.tier == "te":
        guard.require_for_tier("te", gen.repo_root())  # refuses before anything else is touched
    if args.smoke and args.tier == "te":
        raise gen.GenerateError("--smoke never reads T")
    if args.tier == "tr" and not args.smoke and args.n is None:
        raise gen.GenerateError("--tier tr needs --n (1000, 3000 or 10000)")
    params = gen.Params(**gen.SMOKE, smoke=True) if args.smoke else gen.Params()
    ctx = _context(args, params)
    trees = gen.trees_of(args.tier, 1 if args.smoke else args.n)
    summary = gen.generate(ctx, args.tier, trees, resume=args.resume, smoke=args.smoke, limit=args.limit)
    print(json.dumps(summary, sort_keys=True))
    return 0


def cmd_bench(args) -> int:
    ctx = _context(args, gen.Params())
    result = bench_mod.run_bench(ctx, gen.bench_trees(args.trees))
    _write(result, args.out)
    return 0


def cmd_tiers(args) -> int:
    bench = json.loads(Path(args.bench).read_text(encoding="utf-8"))
    plan = tiers.plan_tiers(bench, threads=args.threads, other_hours=args.other_hours)
    plan["tier_hours"] = {str(k): v for k, v in plan["tier_hours"].items()}
    plan["requested_threads"] = args.threads
    plan["threads_reduced"] = plan["status"] == "ok" and plan["threads"] < args.threads
    _write(plan, args.out)
    return 0 if plan["status"] == "ok" else 3


def _check_tiers(names: List[str]) -> None:
    if "te" in names:
        guard.require_for_tier("te", gen.repo_root())


def cmd_manifest(args) -> int:
    _check_tiers(args.tiers)
    _write(report.manifest(Path(args.work), args.tiers, n=args.n), args.out)
    return 0


def cmd_stats(args) -> int:
    _check_tiers(args.tiers)
    result = report.stats(Path(args.work), args.tiers, n=args.n)
    _write(result, args.out)  # written even on a STOP: the block names what stopped
    return 0 if result["all_thresholds_met"] else 4


def cmd_prune(args) -> int:
    pruned = report.prune(Path(args.work), args.tier, args.n, dry_run=args.dry_run)
    verb = "would delete" if args.dry_run else "deleted"
    for tree in pruned:
        print(f"{verb} {tree}")
    print(f"{len(pruned)} tree file(s) outside the tier of {args.n} {'to delete' if args.dry_run else 'deleted'}")
    return 0


def cmd_loss_breakdown(args) -> int:
    from . import losses

    records = losses.read_journals(Path(args.journals))
    result = losses.breakdown(records)  # refuses (ValueError) before anything is written
    _write(result, args.out)
    return 0


def cmd_evaluate(args) -> int:
    repo = gen.repo_root()
    if args.tier == "te":
        guard.require_for_tier("te", repo)  # the seal is checked before any other option is validated
    for name in ("work", "ckpt"):
        if not getattr(args, name):
            raise gen.GenerateError(f"--{name} is required")
    from pokerlm.model import load_model

    from . import evaluate as ev
    from . import reads

    items = ev.load_items(args.work, args.tier, repo)
    digest = ev.verify_manifest(args.work, args.tier, repo)
    ref = load_model(args.ckpt)
    thetas = [load_model(p) for p in args.theta]

    def reader():
        return ev.evaluate_arms(items, ev.last_logits(ref, items), [ev.last_logits(m, items) for m in thetas])

    if args.tier == "te":
        result = reads.read_t(repo, tier=args.n or 0, seed=args.seed, label=args.label, command="evaluate --tier te " + " ".join(args.theta),
                              manifest_sha256=digest, reader=reader)
    else:
        result = reader()
    result.pop("R_boot", None)
    _write(result, args.out)
    return 0


def cmd_campaign(args) -> int:
    from . import campaign

    return campaign.main(args.rest)


def cmd_feasibility(args) -> int:
    from .ranges import load_reference

    if not args.ckpt:
        raise gen.GenerateError(f"--ckpt is required (or the {ENV_CKPT} variable)")
    result = report.feasibility(Path(args.work), load_reference(args.ckpt))
    _write(result, args.out)
    return 5 if result["indeterminate"] else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m pokerlm.distill", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="solve the trees of a tier into the work directory (resumable)")
    g.add_argument("--tier", choices=gen.TIERS, required=True)
    g.add_argument("--n", type=int, default=None, help="trees of the tier `tr` (1000, 3000 or 10000)")
    g.add_argument("--resume", action="store_true", help="skip the trees already generated")
    g.add_argument("--limit", type=int, default=None, help="stop after this many NEW trees")
    g.add_argument("--smoke", action="store_true", help="one tree of Tr at a degraded precision, in work/smoke (not the pre-registered parameters)")
    _add_run_options(g)
    g.set_defaults(func=cmd_generate)

    b = sub.add_parser("bench", help="measure the solver on trees of Tr beyond the last tier; writes bench.json")
    b.add_argument("--trees", type=int, default=20)
    b.add_argument("--out", default=str(DEFAULT_DATA / "bench.json"))
    _add_run_options(b)
    b.set_defaults(func=cmd_bench)

    t = sub.add_parser("tiers", help="choose the training tier from bench.json (pure rule)")
    t.add_argument("--bench", default=str(DEFAULT_DATA / "bench.json"))
    t.add_argument("--threads", type=int, default=10)
    t.add_argument("--other-hours", type=float, default=0.0, help="wall hours already spent elsewhere under the ceiling")
    t.add_argument("--out", default=None)
    t.set_defaults(func=cmd_tiers)

    for name, func, helptext in (
        ("manifest", cmd_manifest, "compact SHA-256 fingerprints of the tree files"),
        ("stats", cmd_stats, "statistics of the Contract over the generated trees"),
    ):
        s = sub.add_parser(name, help=helptext)
        s.add_argument("--work", default=_env_default(ENV_WORK))
        s.add_argument("--tiers", nargs="+", default=["v", "tr"], choices=gen.TIERS)
        s.add_argument("--n", type=int, default=None, help="trees of the tier `tr`: its directory must be exactly the tier list")
        s.add_argument("--out", default=None)
        s.set_defaults(func=func)

    pr = sub.add_parser("prune", help="delete the tree files of `tr` that are not in the tier list of --n trees")
    pr.add_argument("--work", default=_env_default(ENV_WORK))
    pr.add_argument("--tier", choices=["tr"], required=True)
    pr.add_argument("--n", type=int, required=True)
    pr.add_argument("--dry-run", action="store_true", help="list the files, delete nothing")
    pr.set_defaults(func=cmd_prune)

    lb = sub.add_parser("loss-breakdown", help="breakdown of the reference losses on the development deals 60000-61999")
    lb.add_argument("--journals", required=True, help="directory of the *.jsonl journals (and of its vs-* sub-directories)")
    lb.add_argument("--out", required=True)
    lb.set_defaults(func=cmd_loss_breakdown)

    ev = sub.add_parser("evaluate", help="KL, TV, coarse KL and R of checkpoints on the targets of a tier (te: behind the seal)")
    ev.add_argument("--tier", choices=gen.TIERS, required=True)
    ev.add_argument("--work", default=_env_default(ENV_WORK))
    ev.add_argument("--ckpt", default=_env_default(ENV_CKPT), help="reference checkpoint")
    ev.add_argument("--theta", nargs="*", default=[], help="checkpoints of the trained seeds")
    ev.add_argument("--n", type=int, default=None, help="training tier (trees): needed to label a read of te")
    ev.add_argument("--seed", type=int, default=0, help="seed recorded in the journal of reads of te")
    ev.add_argument("--label", default="verdict", choices=["verdict", "exploratory"])
    ev.add_argument("--out", default=None)
    ev.set_defaults(func=cmd_evaluate)

    cp = sub.add_parser("campaign", help="grid, train-final, verdict, exploratory, league-report, calibrate, time-steps (see `campaign --help`)")
    cp.add_argument("rest", nargs=argparse.REMAINDER)
    cp.set_defaults(func=cmd_campaign)

    f = sub.add_parser("feasibility", help="KL of the reference on V, CV by cluster and MDE (non-committing)")
    f.add_argument("--work", default=_env_default(ENV_WORK))
    f.add_argument("--ckpt", default=_env_default(ENV_CKPT))
    f.add_argument("--out", default=None)
    f.set_defaults(func=cmd_feasibility)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "work", "x") is None and args.command in ("manifest", "stats", "feasibility", "prune"):
        print("--work is required (or the POKERLM_DISTILL_WORK variable)", file=sys.stderr)
        return 2
    try:
        return args.func(args)
    except (gen.GenerateError, guard.SealRefused, reads.ReadRefused, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
