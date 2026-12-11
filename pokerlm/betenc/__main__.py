"""`python -m pokerlm.betenc d5 {population,pairs,smoke,pilot,pilot-report,sizes,main,decide,report}`.

The work directory (`--work`, else `$POKERLM_BETENC_WORK`, else `~/.local/share/pokerlm-betenc`) holds everything that is not
committed: resolved trees, compact records, logs, the hours ledger. Only numeric summaries and fingerprints go to git.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PACKAGE_ROOT / "data" / "bet-encoding" / "d5"
D1_ACPC = PACKAGE_ROOT / "data" / "bench-hu-v1" / "diagnostics" / "D1-acpc.json"
ENV_CORPUS = "POKERLM_CORPUS_DIR"
ENV_SOLVER = "POKERLM_BETENC_SOLVER"
SEALED_CORPUS_FILE = "val.jsonl"  # the only corpus file D5 reads


class UsageError(Exception):
    """A usage failure: printed, exit 2."""


def _write_json(path: Path, obj, *, strict: bool = False) -> None:
    """Atomic write; `strict` refuses a NaN or an infinity (the documents of the interface carry `null` and a cause instead)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=not strict) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _iter_rows(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def _parity(pop, d1: dict) -> dict:
    s2 = d1["strata"]["S2"]
    got = {
        "corpus_lines": pop.lines, "decisions": pop.decisions_total, "groups": pop.groups_total,
        "groups_touched": len(pop.groups), "groups_with_mask_difference": pop.masks, "coll_info": pop.touched,
    }
    want = {
        "corpus_lines": d1["corpus_lines"], "decisions": s2["decisions"], "groups": s2["groups"],
        "groups_touched": s2["groups_touched"], "groups_with_mask_difference": s2["groups_with_mask_difference"],
        "coll_info": s2["coll_info"],
    }
    return {"checked_against": "data/bench-hu-v1/diagnostics/D1-acpc.json", "got": got, "expected": want, "ok": got == want}


def cmd_population(args) -> int:
    from pokerlm.betenc.d5 import population as P

    given = args.corpus or os.environ.get(ENV_CORPUS)
    path = Path(given) / SEALED_CORPUS_FILE if given else None
    if path is None or not path.is_file():
        raise UsageError(f"{SEALED_CORPUS_FILE} not found: pass --corpus DIR or set {ENV_CORPUS}")
    pop = P.build_population(_iter_rows(path))
    doc = P.describe(pop)
    doc["parity"] = _parity(pop, json.loads(D1_ACPC.read_text(encoding="utf-8")))
    doc["parity"]["deals_expected_from_contract"] = 179327
    doc["parity"]["deals_ok"] = pop.n_deals == 179327
    out = Path(args.out) if args.out else DATA_DIR / "population.json"
    _write_json(out, doc)
    print(json.dumps(doc, indent=2, sort_keys=True))
    return 0 if doc["parity"]["ok"] and doc["parity"]["deals_ok"] else 3


def cmd_smoke(args) -> int:
    from pokerlm.betenc.d5 import config, ledger, smoke

    work = Path(args.work) if args.work else ledger.work_dir()
    solver = args.solver or os.environ.get(ENV_SOLVER)
    if not solver:
        raise UsageError(f"--solver is required (or the {ENV_SOLVER} variable)")
    binary = Path(solver)
    resources = Path(args.resources) if args.resources else binary.parent / "TexasSolver" / "resources"
    if not resources.is_dir():
        raise UsageError(f"solver resources not found: {resources}")
    contention = ledger.running_contention()
    allowed = ledger.threads_allowed(contention)
    if args.threads > allowed:
        raise UsageError(f"--threads {args.threads} exceeds the {allowed} allowed now ({len(contention)} contention process(es))")
    if ledger.cap_reached(ledger.read_ledger(work)):
        raise UsageError("the 6 h solver cap is reached")
    out = Path(args.out) if args.out else DATA_DIR / "smoke.json"
    try:
        if args.explicit_allin or args.stack_below_both_raises:
            doc = json.loads(out.read_text(encoding="utf-8"))
            if args.explicit_allin:
                extra = smoke.run_explicit_allin_smoke(work, binary, resources, threads=args.threads, nice=args.nice, timeout_s=args.timeout)
                doc["explicit_allin"] = extra
                doc["hours"] = doc["hours"] + extra["hours"]
            if args.stack_below_both_raises:
                extra = smoke.run_stack_below_both_smoke(work, binary, resources, threads=args.threads, nice=args.nice, timeout_s=args.timeout)
                doc["stack_below_both_raises"] = extra
                doc["hours"] = doc["hours"] + extra["hours"]
        else:
            doc = smoke.run_smoke(work, binary, resources, threads=args.threads, nice=args.nice, timeout_s=args.timeout)
    except config.SmokeStop as exc:
        print(f"SMOKE STOP: {exc}", file=sys.stderr)
        return 4
    _write_json(out, doc)
    print(json.dumps(doc, indent=2, sort_keys=True))
    return 0


def _context(args, need_solver: bool = True):
    """Population, work directory and the solver context, with the BLAS caps and the contention guard applied BEFORE any heavy import."""
    from pokerlm.betenc.d5 import ledger

    threads = args.threads
    contention = ledger.running_contention()
    allowed = ledger.threads_allowed(contention)
    if threads > allowed:
        raise UsageError(f"--threads {threads} exceeds the {allowed} allowed now ({len(contention)} contention process(es))")
    os.environ.update(ledger.blas_env(threads))
    from pokerlm.betenc.d5 import population as P
    from pokerlm.betenc.d5 import run

    given = args.corpus or os.environ.get(ENV_CORPUS)
    path = Path(given) / SEALED_CORPUS_FILE if given else None
    if path is None or not path.is_file():
        raise UsageError(f"{SEALED_CORPUS_FILE} not found: pass --corpus DIR or set {ENV_CORPUS}")
    pop = P.build_population(_iter_rows(path))
    work = Path(args.work) if args.work else ledger.work_dir()
    work.mkdir(parents=True, exist_ok=True)
    if not need_solver:
        return pop, work, None
    solver = args.solver or os.environ.get(ENV_SOLVER)
    if not solver or not args.ckpt:
        raise UsageError(f"--solver (or {ENV_SOLVER}) and --ckpt are required")
    from pokerlm.betenc.d5 import smoke

    smoke.check_binary(solver)
    binary = Path(solver)
    resources = Path(args.resources) if args.resources else binary.parent / "TexasSolver" / "resources"
    return pop, work, run.Context(pop, work, binary, resources, args.ckpt, threads, args.nice)


def _mark_done(work: Path, name: str, content: str = "done") -> None:
    (work / f"{name}.DONE").write_text(f"{content}\n", encoding="utf-8")


def cmd_pairs(args) -> int:
    from pokerlm.betenc.d5 import run

    pop, work, _ = _context(args, need_solver=False)
    plan = run.plan_pairs(pop, "pilot")
    doc = {"pilot": plan, "witnesses": {d: run.witness_plan(pop, d, 12) for d in ("null", "intermediate", "strong")}}
    _write_json(work / "plan-pilot.json", doc)
    print(json.dumps({"pilot_pairs": len(plan), "witnesses": {d: len(v) for d, v in doc["witnesses"].items()}}, sort_keys=True))
    return 0


def _out_dir(args) -> Path:
    return Path(args.out_dir) if getattr(args, "out_dir", None) else DATA_DIR


def _read_json(path: Path, what: str) -> dict:
    if not path.is_file():
        raise UsageError(f"{what} not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_pilot(args) -> int:
    from pokerlm.betenc.d5 import ledger, run, witness
    from pokerlm.betenc.d5.constants import TAU

    pop, work, ctx = _context(args)
    run.execute(ctx, run.plan_pairs(pop, "pilot"), "pilot", run._pair_result)
    wit = [w for d in witness.DOSES for w in run.witness_plan(pop, d, run.PILOT_WITNESSES)]
    run.execute(ctx, wit, "pilot", run._witness_result)
    summary = run.pilot_summary(pop, run.read_results(work))
    summary["stop"] = bool(summary["nu_pilot"] is None or witness.pilot_stop(summary["nu_pilot"], pop.f_joueur, TAU))
    summary["hours"] = ledger.hours_total(ledger.read_ledger(work))
    _write_json(work / "pilot.json", summary, strict=True)
    _mark_done(work, "pilot")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 5 if summary["stop"] else 0


def cmd_pilot_report(args) -> int:
    """Session 4.A: `pilot/evaluator-validation.json` and `pilot/pilot-report.json` from the pilot results (no tree is solved)."""
    from pokerlm.betenc.d5 import ledger, run

    pop, work, _ = _context(args, need_solver=False)
    _read_json(work / "pilot.json", "pilot.json (run `d5 pilot` first)")
    docs = run.pilot_report(pop, run.read_results(work), ledger.hours_total(ledger.read_ledger(work)))
    out = Path(args.out_dir) if args.out_dir else DATA_DIR / "pilot"
    for name, doc in docs.items():
        _write_json(out / f"{name}.json", doc, strict=True)
    print(json.dumps({"scope": docs["evaluator-validation"]["scope"], "noise": docs["pilot-report"]["noise"]}, indent=2, sort_keys=True))
    return 0


def cmd_sizes(args) -> int:
    from pokerlm.betenc.d5 import ledger, run, sizing

    pop, work, _ = _context(args, need_solver=False)
    pilot = _read_json(work / "pilot.json", "pilot.json (run `d5 pilot` first)")
    if pilot["stop"]:
        raise UsageError("the pilot stopped the run (pilot-noise): no sizes, run `d5 decide`: the verdict is indeterminate")
    used = ledger.hours_total(ledger.read_ledger(work))
    cap = run.capacity_pairs(pilot, used)
    chosen = sizing.choose(run.sizing_input(pop, pilot), pop.f_rue, cap_pairs=cap)
    out = Path(args.out) if args.out else DATA_DIR / "sizes.toml"
    run.write_sizes(out, chosen, cap, run.sizes_projection(pilot, used, chosen) if chosen else None)
    print(out.read_text(encoding="utf-8"))
    return 0 if chosen else 6


def _write_outputs(pop, work: Path, out_dir: Path) -> list:
    from pokerlm.betenc.d5 import outputs, run

    return outputs.write_all(pop, run.read_results(work), work, out_dir)


def cmd_main(args) -> int:
    """Witnesses FIRST (the 6 remaining per dose: if the cap falls, it is the main pairs that are missing, never the witnesses), then the
    main read, then the descriptive extreme run (only if the projected hours stay within the cap), then the three documents."""
    from pokerlm.betenc.d5 import ledger, run, witness

    pop, work, ctx = _context(args)
    pilot = _read_json(work / "pilot.json", "pilot.json (run `d5 pilot` first)")
    if pilot["stop"]:
        raise UsageError("the pilot stopped the run (pilot-noise): no main read, run `d5 decide`")
    sizes = run.read_sizes(Path(args.sizes) if args.sizes else DATA_DIR / "sizes.toml")
    pilot_plan = run.plan_pairs(pop, "pilot")
    couples = run.pilot_couples(pop)
    wit = [w for d in witness.DOSES for w in run.witness_plan(pop, d, run.WITNESS_PER_DOSE)[run.PILOT_WITNESSES:]]
    marker = "done"
    try:
        run.execute(ctx, wit, "witness", run._witness_result)
        run.execute(ctx, run.plan_pairs(pop, "main", m_cert=sizes["m_cert"], n_s=sizes["n_s"], exclude=couples), "main", run._pair_result)
    except run.HoursCap as exc:
        marker = "cap"
        print(f"STOP at the cap: {exc}", file=sys.stderr)
    _mark_done(work, "main", marker)
    extreme = run.extreme_step(ctx) if marker == "done" and not args.no_extreme else {"status": "not-run"}
    names = _write_outputs(pop, work, _out_dir(args))
    print(f"main read {marker}: {ledger.hours_total(ledger.read_ledger(work)):.3f} h; pilot pairs reused {len(pilot_plan)}; extreme {extreme['status']}; wrote {', '.join(names)}")
    return 0 if marker == "done" else 7


def cmd_extreme(args) -> int:
    """The descriptive extreme run alone (it is also the last step of `d5 main`)."""
    from pokerlm.betenc.d5 import run

    pop, work, ctx = _context(args)
    status = run.extreme_step(ctx)
    _write_outputs(pop, work, _out_dir(args))
    print(json.dumps(status, indent=2, sort_keys=True))
    return 0


def cmd_decide(args) -> int:
    """`decision.json` from the results. A run that ended BEFORE its main read (pilot-noise, `sizes.toml` saying `stop`) is a verdict too:
    `indeterminate`, produced by `decide_d5`, with its causes."""
    from pokerlm.betenc.d5 import prereg, run

    pop, work, _ = _context(args, need_solver=False)
    meta = _read_json(Path(args.meta), "meta")
    pilot = _read_json(work / "pilot.json", "pilot.json (run `d5 pilot` first)")
    sizes_path = Path(args.sizes) if args.sizes else DATA_DIR / "sizes.toml"
    sizes = run.load_sizes(sizes_path)
    if sizes is None and not pilot["stop"]:
        raise UsageError(f"{sizes_path} not found: run `d5 sizes` first (only a pilot that stopped the run may be decided without sizes)")
    results = run.read_results(work)
    doc = run.build_decision(pop, results, work=work, sizes=sizes, pilot=pilot, meta=meta)
    prereg.validate_decision(doc)
    out = Path(args.out) if args.out else DATA_DIR / "decision.json"
    _write_json(out, doc, strict=True)
    if any(r.get("role") in ("main", "extreme") for r in results.values()):
        _write_outputs(pop, work, out.parent)
    print(json.dumps({k: doc[k] for k in ("verdict", "scope", "causes", "K_floor", "K_cross", "nu", "hours", "stop")}, indent=2, sort_keys=True))
    return 0


def _num(value, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _detail(args) -> None:
    """`report.json`: the numeric summary behind `RESULTS.md` (per-street K, realised population, identical share, convergence, witnesses, policy gap)."""
    from pokerlm.betenc.d5 import report, run

    pop, work, _ = _context(args, need_solver=False)
    sizes = run.read_sizes(Path(args.sizes) if args.sizes else DATA_DIR / "sizes.toml")
    plan = {p["id"]: p for p in run.main_plan(pop, sizes)}
    pop_doc = json.loads((DATA_DIR / "population.json").read_text(encoding="utf-8"))
    doc = report.build_report(pop, run.read_results(work), d1_parity=_parity(pop, json.loads(D1_ACPC.read_text(encoding="utf-8"))),
                              expected_identical=pop_doc["identical_pair_share"], plan_by_id=plan, load=lambda tree_id: report.load_record(work, tree_id))
    out = Path(args.detail_out) if args.detail_out else DATA_DIR / "report.json"
    _write_json(out, doc, strict=True)
    print(f"detail report written to {out}")


def cmd_report(args) -> int:
    doc = _read_json(Path(args.decision) if args.decision else DATA_DIR / "decision.json", "decision.json")
    print(f"verdict {doc['verdict']} (scope {doc['scope']}, causes {doc['causes']}, stop {doc.get('stop')})")
    for key in ("K_floor", "K_cross"):
        lo, hi = doc[key]["ci"] or (None, None)
        print(f"{key} = {_num(doc[key]['point'])} BB/100 per player, 95% CI [{_num(lo)}, {_num(hi)}] against tau = {doc['tau']}")
    print(f"nu = {_num(doc['nu'])} BB; unconverged share {doc['unconverged_share']:.4f}; hours {doc['hours']:.3f}; share removed by x2 {doc['share_removed_by_x2']:.3f}")
    for path, cause in sorted(doc.get("nonfinite", {}).items()):
        print(f"  null {path}: {cause}")
    if args.detail:
        _detail(args)
    if args.check:
        from pokerlm.betenc.d5 import outputs, run

        pop, work, _ = _context(args, need_solver=False)
        drift = outputs.check_all(pop, run.read_results(work), work, Path(args.decision).parent if args.decision else DATA_DIR)
        print("outputs: " + ("identical to the regenerated documents" if not drift else f"DRIFT in {', '.join(drift)}"))
        return 8 if drift else 0
    return 0


def _solver_opts(p) -> None:
    p.add_argument("--work", default=None, help="work directory (env POKERLM_BETENC_WORK)")
    p.add_argument("--corpus", default=None, help=f"directory holding {SEALED_CORPUS_FILE} (env {ENV_CORPUS})")
    p.add_argument("--solver", default=None, help=f"pinned console solver binary (env {ENV_SOLVER})")
    p.add_argument("--resources", default=None)
    p.add_argument("--ckpt", default=None, help="reference checkpoint")
    p.add_argument("--threads", type=int, default=10, help="at most 10; at most 4 while a distillation runs (refused otherwise)")
    p.add_argument("--nice", type=int, default=10)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m pokerlm.betenc")
    top = parser.add_subparsers(dest="experiment", required=True)
    d5 = top.add_parser("d5", help="D5: the strategic cost of a bet-size collision").add_subparsers(dest="command", required=True)
    p = d5.add_parser("population", help="recompute the S2 population on val.jsonl and check the parity with D1")
    p.add_argument("--corpus", default=None, help=f"directory holding {SEALED_CORPUS_FILE} (env {ENV_CORPUS})")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_population)
    s = d5.add_parser("smoke", help="the two synthetic smoke trees (before the tag)")
    s.add_argument("--work", default=None, help="work directory (env POKERLM_BETENC_WORK)")
    s.add_argument("--solver", default=None, help=f"pinned console solver binary (env {ENV_SOLVER})")
    s.add_argument("--resources", default=None)
    s.add_argument("--threads", type=int, default=10)
    s.add_argument("--nice", type=int, default=10)
    s.add_argument("--timeout", type=float, default=600.0)
    s.add_argument("--out", default=None)
    s.add_argument("--explicit-allin", action="store_true", help="only the supplementary turn smoke with a 120 BB stack; added to --out")
    s.add_argument("--stack-below-both-raises", action="store_true", help="only the fourth smoke, a 44 BB stack below both raises; added to --out")
    s.set_defaults(func=cmd_smoke)
    for name, func, text in (("pairs", cmd_pairs, "draw the pilot pairs and witness roots (no solver)"), ("pilot", cmd_pilot, "pilot: 32 pairs and 18 witnesses, resumable"),
                             ("pilot-report", cmd_pilot_report, "pilot/evaluator-validation.json and pilot/pilot-report.json from the pilot results (no tree)"),
                             ("sizes", cmd_sizes, "sizes.toml from the pilot (pure rule)"),
                             ("main", cmd_main, "the other witnesses, the main read, the extreme run, the documents; resumable"),
                             ("extreme", cmd_extreme, "the descriptive extreme run alone (last step of main)"), ("decide", cmd_decide, "decision.json from the results")):
        q = d5.add_parser(name, help=text)
        _solver_opts(q)
        q.add_argument("--out", default=None)
        if name in ("main", "decide"):
            q.add_argument("--sizes", default=None)
        if name == "pilot-report":
            q.add_argument("--out-dir", default=None, help="directory of the two documents (default: data/bet-encoding/d5/pilot)")
        if name == "main":
            q.add_argument("--no-extreme", action="store_true", help="do not run the descriptive extreme pairs")
            q.add_argument("--out-dir", default=None, help="directory of pairs.json, nodes-manifest.json, hours.json (default: data/bet-encoding/d5)")
        if name == "decide":
            q.add_argument("--meta", required=True, help="JSON with prereg_sha256, tag_sha, code_sha, solver_sha256, ckpt_sha256")
        q.set_defaults(func=func)
    r = d5.add_parser("report", help="print the decision; --check also regenerates pairs.json, nodes-manifest.json, hours.json and compares")
    r.add_argument("--decision", default=None)
    r.add_argument("--check", action="store_true", help="regenerate the three documents from the work directory and refuse any drift (exit 8)")
    r.add_argument("--detail", action="store_true", help="also write report.json: the numeric summary behind RESULTS.md (needs the work directory)")
    r.add_argument("--detail-out", default=None, help="where --detail writes (default: data/bet-encoding/d5/report.json)")
    r.add_argument("--sizes", default=None)
    _solver_opts(r)
    r.set_defaults(func=cmd_report)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - a STOP of the run is named, never a bare traceback
        from pokerlm.betenc.d5 import run, trees

        if isinstance(exc, (run.RunStop, trees.ConventionStop)):
            print(f"STOP: {exc}", file=sys.stderr)
            return 4
        raise


if __name__ == "__main__":
    sys.exit(main())
