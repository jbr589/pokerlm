"""`python -m pokerlm.benchhu {run,pilot,duel,diag,roots,doses,fidelity,freeze,verify,reads,versions}`.

Every refusal is an explicit exit 2 with its reason on stderr, never a silent fallback. `torch` is imported only by the
commands that play, after the guards have spoken. Nothing here reaches a network or an API.

- `run`: one candidate against opponents on a role's seeds, duplicate pairs, journals under `<out>/vs-<run>/`
  (`<run>.jsonl`, `pairs.tsv`, `meta.json`); resumable. The role `test` records its read BEFORE playing.
- `pilot`: the plan of the pilot (the reference and the five proxies against the four development opponents, the
  duels of proxies, control (a)); `--list` prints it without playing; `--only` shards it for parallel lots.
- `duel`: one duel between two explicit checkpoints (BC10), registered in `bench-reads.jsonl`.
- `diag`, `roots`, `doses`, `fidelity`, `situations`, `sizes`, `duelfig`, `witnesses`, `stage0`: the diagnostics of the later phases; they run the module `pokerlm.benchhu.<name>` when it
  exists (`main(argv)`) and say "not implemented" otherwise.
- `freeze`: the deterministic manifest (`--dry-run` prints it, fails when an entry is missing).
- `verify`: replays every line of a journal directory (`--dir`) or compares `protocol.toml` with the code (`--protocol`).
- `reads`, `versions`: the registry of reads and of the versions compared.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
import tomllib
from datetime import date, datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence

from pokerlm.benchhu import bots, duels, freeze, inventory, paired, reads, verify, witness
from pokerlm.league.match import ORIENTATION_DIRECT, ORIENTATION_MIRROR, STATUS_ABORTED, play_duplicate

REPO_ROOT = Path(__file__).resolve().parents[2]
#: Work directory of the benchmark (journals, registry of reads), off the repository; `POKERLM_BENCH_HU_WORK` overrides it.
DEFAULT_WORK = Path(os.environ.get("POKERLM_BENCH_HU_WORK") or Path.home() / ".local" / "share" / "pokerlm-bench-hu")
PROTOCOL_PATH = REPO_ROOT / "data" / "bench-hu-v1" / "protocol.toml"
CANDIDATES = ("reference", *witness.PROXIES)
CONTROL_A_SEEDS = tuple(range(70000, 70020))
DEFERRED = {"diag": "diag", "roots": "roots", "doses": "diag", "situations": "situations", "sizes": "sizes",
            "duelfig": "duelfig", "witnesses": "witnesses", "stage0": "stage0", "fidelity": "fidelity"}


class CliError(Exception):
    """A usage or guard failure: printed, exit 2."""


# ── helpers ──────────────────────────────────────────────────────────────────

def _today() -> str:
    return date.today().isoformat()


def _utc_iso(epoch_seconds: float) -> str:
    return datetime.fromtimestamp(epoch_seconds, tz=timezone.utc).isoformat()


def code_sha256() -> str:
    """SHA-256 of the Python modules of this package, in name order."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        digest.update(f"{path.name}\n".encode("utf-8"))
        digest.update(path.read_bytes())
        digest.update(b"\n")
    return digest.hexdigest()


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, sort_keys=True, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _seeds(first: int, pairs: int) -> List[int]:
    if pairs < 1:
        raise CliError("--pairs must be >= 1")
    return [first + i for i in range(pairs)]


def _role_base(role: str, extended: bool, spare: bool) -> int:
    return inventory.allowed_range(role, extended=extended, spare=spare).start


def _sha_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_model(checkpoint: Optional[str], expected_sha: Optional[str], threads: int):
    if checkpoint is None or expected_sha is None:
        raise CliError("--checkpoint and --checkpoint-sha256 are required to play")
    from pokerlm.weightedit import measure

    measure.verify_checkpoint(checkpoint, expected_sha)
    import torch

    torch.set_num_threads(max(1, threads))
    from pokerlm.sample import resolve_model

    model, origin = resolve_model(str(checkpoint), 0, "cpu")
    if "RANDOM weights" in str(origin):
        raise CliError(f"the checkpoint resolved to random weights ({origin})")
    return model


def _doses(args) -> Optional[Sequence[float]]:
    """The two calibrated doses: `--deltas a,b`, else `protocol.toml` once the thresholds commit wrote them."""
    if args.deltas:
        try:
            first, second = (float(x) for x in args.deltas.split(","))
        except ValueError as exc:
            raise CliError("--deltas is two numbers: delta1,delta2") from exc
        if not 0 <= first < second:
            raise CliError("--deltas needs 0 <= delta1 < delta2")
        return (first, second)
    try:
        written = tomllib.loads(PROTOCOL_PATH.read_text(encoding="utf-8")).get("witnesses", {})
    except (OSError, ValueError):
        return None
    if "delta1" in written and "delta2" in written:
        return (float(written["delta1"]), float(written["delta2"]))
    return None


def _agent(candidate: str, model, deltas):
    if candidate == "reference":
        return witness.make_reference(model)
    if candidate.startswith("fold-more") and deltas is None:
        raise CliError(f"{candidate} needs the calibrated doses: pass --deltas or write them in protocol.toml (phase 3)")
    return witness.make_proxy(candidate, model, deltas=deltas)


# ── one played cell ──────────────────────────────────────────────────────────

def play_cell(
    *, run: str, role: str, candidate: str, bot_name: str, agent, seeds: Sequence[int], out_dir, resume: bool,
    meta_extra: Optional[dict] = None, clock=time.time,
) -> dict:
    """The opponent `bot_name` (agent_a) against `agent` (agent_b), duplicate pairs, journaled under `out_dir/vs-<run>/`.
    `meta.json` and `pairs.tsv` are rebuilt from the whole journal on every call, so a resumed run loses nothing."""
    from pokerlm.llm.runlog import RunLog

    seat_a = bots.make_opponent(bot_name)
    folder = Path(out_dir) / f"vs-{run}"
    meta_path = folder / "meta.json"
    started = _utc_iso(clock())
    if resume and meta_path.exists():
        started = json.loads(meta_path.read_text(encoding="utf-8")).get("started_at", started)
    log = RunLog(folder, run)
    try:
        done = log.already_done() if resume else set()
        for seed in seeds:
            keys = [f"{bot_name}|{seed}|{o}" for o in (ORIENTATION_DIRECT, ORIENTATION_MIRROR)]
            if all(k in done for k in keys):
                continue
            first, second = play_duplicate(int(seed), seat_a, agent)
            for deal, key in zip((first, second), keys):
                if deal.status == STATUS_ABORTED:
                    raise RuntimeError(f"{key}: the deal aborted ({deal.abort_reason}); a measured cell has none")
                log.record(key, model=bot_name, prompt="", response_text=deal.status, usage={}, cost_usd=0.0, extra={
                    "seed": deal.seed, "orientation": deal.orientation, "opponent": candidate, "status": deal.status,
                    "net_bb_llm_seat0": deal.net_bb[0], "net_bb_llm_seat1": deal.net_bb[1],
                    "actions": [[e.seat, e.token] for e in deal.action_log],
                })
        rows = log.read_rows()
    finally:
        log.close()
    # The candidate's score of a pair is the opposite of the bot's (zero-sum): direct seat 1 + mirror seat 0.
    by_seed = {}
    for row in rows:
        by_seed.setdefault(row["seed"], {})[row["orientation"]] = row
    scores = {
        seed: by[ORIENTATION_DIRECT]["net_bb_llm_seat1"] + by[ORIENTATION_MIRROR]["net_bb_llm_seat0"]
        for seed, by in by_seed.items() if set(by) == {ORIENTATION_DIRECT, ORIENTATION_MIRROR}
    }
    paired.write_pairs_tsv(folder / "pairs.tsv", scores)
    meta = {
        "run": run, "role": role, "candidate": candidate, "bot": bot_name, "pairs": len(scores),
        "started_at": started, "finished_at": _utc_iso(clock()), "benchhu_code_sha256": code_sha256(),
        "bots_params_sha256": bots.bots_params_sha256(), "evaluator": getattr(seat_a, "evaluator", "numpy"),
        "seed_first": min(scores) if scores else None, "seed_last": max(scores) if scores else None,
        **dict(meta_extra or {}),
    }
    _write_json(meta_path, meta)
    return meta


def _control_a(model) -> None:
    """Control (a) on 70000-70019: the reference against itself with the same draw stream on both seats."""
    result = duels.control_a(witness.make_reference(model), witness.make_reference(model), CONTROL_A_SEEDS)
    if not result.ok:
        raise CliError(
            f"control (a) FAILED on 70000-70019 (logs identical: {result.logs_identical}, every pair exactly 0.0: "
            f"{result.exact_zero}, aborted: {result.aborted}): the harness is not trustworthy; nothing was played"
        )
    print("control (a): ok (20 pairs, logs identical, every pair exactly 0.0)")


# ── run ──────────────────────────────────────────────────────────────────────

def cmd_run(args) -> int:
    seeds = _seeds(args.seed_base if args.seed_base is not None else _role_base(args.role, args.extended, args.spare), args.pairs)
    opponents = list(args.bots) if args.bots else list(bots.DEVELOPMENT_OPPONENTS)
    if args.role == "test":
        opponents = list(args.bots) if args.bots else [*bots.DEVELOPMENT_OPPONENTS, bots.RESERVED_OPPONENT]
    for name in opponents:
        if name not in (*bots.DEVELOPMENT_OPPONENTS, bots.RESERVED_OPPONENT):
            raise CliError(f"unknown opponent {name!r}")
        if name == bots.RESERVED_OPPONENT and args.role != "test":
            raise CliError(f"{name} is the reserved profile: it is played once, at the test")
    if args.candidate not in CANDIDATES:
        raise CliError(f"--candidate must be among {list(CANDIDATES)}")
    inventory.check_run(args.role, seeds=seeds, repo_root=args.repo_root, extended=args.extended, spare=args.spare)
    deltas = _doses(args)
    label = args.label or args.candidate
    log = reads.ReadsLog(args.reads)
    if args.role == "test":
        # The read is journalled BEFORE anything is played; a resumed read continues the one already journalled.
        span, stamp = (seeds[0], seeds[-1]), args.date or _today()
        if args.extended:
            if not (args.resume and any(
                r["kind"] == "test" and r.get("part") == "extension" and r["candidate"] == label for r in log.lines()
            )):
                log.record_test_extension(label, seeds=span, n=args.pairs, date=stamp)
        elif not (args.resume and log.has_test_read(label)):
            log.record_test_read(label, seeds=span, n=args.pairs, date=stamp)
    model = _load_model(args.checkpoint, args.checkpoint_sha256, args.threads)
    if args.role != "test":
        _control_a(model)
    agent = _agent(args.candidate, model, deltas)
    extra = {"checkpoint_sha256": args.checkpoint_sha256, "temperature": getattr(agent, "_temperature", None),
             "deltas": list(deltas) if deltas else None}
    for name in opponents:
        meta = play_cell(
            run=f"{args.role}-{label}-{name}", role=args.role, candidate=label, bot_name=name, agent=agent, seeds=seeds,
            out_dir=args.out, resume=args.resume, meta_extra=extra,
        )
        print(json.dumps({k: meta[k] for k in ("run", "pairs")}, sort_keys=True))
    if args.role == "follow":
        log.record_follow_read(label, seeds=(seeds[0], seeds[-1]), n=args.pairs, date=args.date or _today())
    return 0


# ── pilot ────────────────────────────────────────────────────────────────────

#: The duels of proxies of the pilot (BC10): control (b), the reference against T = 0.9 and against fold-more.
PILOT_DUELS = (("control-b", "null"), ("ref-t09", "t09"), ("ref-fold-more-1", "fold-more-1"), ("ref-fold-more-2", "fold-more-2"))


def pilot_plan() -> dict:
    cells = [
        {"candidate": c, "bot": b}
        for c in ("reference", *witness.PROXIES) for b in bots.DEVELOPMENT_OPPONENTS
    ]
    return {"seeds": [70000, 70999], "cells": cells, "duels": [{"name": n, "proxy": p} for n, p in PILOT_DUELS],
            "control_a": [70000, 70019]}


def cmd_pilot(args) -> int:
    plan = pilot_plan()
    only = set(args.only.split(",")) if args.only else None
    if only is not None and not only <= set(CANDIDATES) | {"duels"}:
        raise CliError(f"--only takes candidates among {list(CANDIDATES)} and 'duels'")
    selected = [c for c in plan["cells"] if only is None or c["candidate"] in only]
    if args.list:
        print(json.dumps({**plan, "cells": selected, "duels": plan["duels"] if only is None or "duels" in only else []},
                         indent=2, sort_keys=True))
        return 0
    seeds = _seeds(70000, args.pairs)
    inventory.check_run("pilot", seeds=seeds, repo_root=args.repo_root)
    deltas = _doses(args)
    model = _load_model(args.checkpoint, args.checkpoint_sha256, args.threads)
    _control_a(model)
    log = reads.ReadsLog(args.reads)
    for cell in selected:
        agent = _agent(cell["candidate"], model, deltas)
        meta = play_cell(
            run=f"pilot-{cell['candidate']}-{cell['bot']}", role="pilot", candidate=cell["candidate"],
            bot_name=cell["bot"], agent=agent, seeds=seeds, out_dir=args.out, resume=True,
            meta_extra={"checkpoint_sha256": args.checkpoint_sha256},
        )
        print(json.dumps({k: meta[k] for k in ("run", "pairs")}, sort_keys=True))
    if only is None or "duels" in only:
        for name, proxy in PILOT_DUELS:
            result = duels.duel_pairs(_agent(proxy, model, deltas), witness.make_reference(model), seeds)
            folder = Path(args.out) / "duels" / f"pilot-{name}"
            folder.mkdir(parents=True, exist_ok=True)
            paired.write_pairs_tsv(folder / "pairs.tsv", dict(zip(seeds, result.pair_scores)))
            _write_json(folder / "meta.json", {
                "name": name, "proxy": proxy, "pairs": result.n_pairs, "gain": result.gain, "se": result.stat.se,
                "checkpoint_sha256": args.checkpoint_sha256,
            })
            sha = args.checkpoint_sha256
            offset = inventory.BENCH_DRAW if proxy == "null" else 0
            log.record_duel(sha, sha, temperature_a=0.8, temperature_b=0.8, offset_a=offset, offset_b=0,
                            seeds=(seeds[0], seeds[-1]), n=len(seeds), role="pilot", date=args.date or _today())
            print(json.dumps({"duel": name, "pairs": result.n_pairs, "gain": result.gain, "se": result.stat.se}, sort_keys=True))
    return 0


# ── duel ─────────────────────────────────────────────────────────────────────

def cmd_duel(args) -> int:
    seeds = _seeds(args.seed_base if args.seed_base is not None else _role_base(args.role, False, False), args.pairs)
    inventory.check_run(args.role, seeds=seeds, repo_root=args.repo_root)
    for flag in ("checkpoint_a", "checkpoint_b", "expect_sha256_a", "expect_sha256_b"):
        if getattr(args, flag) is None:
            raise CliError(f"--{flag.replace('_', '-')} is required: both checkpoints and both digests are explicit")
    result = duels.duel(
        args.checkpoint_a, args.checkpoint_b, seeds, expect_sha256_a=args.expect_sha256_a,
        expect_sha256_b=args.expect_sha256_b, temperature_a=args.temperature_a, temperature_b=args.temperature_b,
        offset_a=args.offset_a, offset_b=args.offset_b,
    )
    folder = Path(args.out) / "duels" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    paired.write_pairs_tsv(folder / "pairs.tsv", dict(zip(seeds, result.pair_scores)))
    stat = result.stat
    _write_json(folder / "meta.json", {
        "name": args.name, "role": args.role, "pairs": result.n_pairs, "gain": result.gain, "ci_low": stat.ci_low,
        "ci_high": stat.ci_high, "se": stat.se, "mde": stat.mde, "sha256_a": args.expect_sha256_a,
        "sha256_b": args.expect_sha256_b,
    })
    reads.ReadsLog(args.reads).record_duel(
        args.expect_sha256_a, args.expect_sha256_b,
        temperature_a=args.temperature_a if args.temperature_a is not None else 0.8,
        temperature_b=args.temperature_b if args.temperature_b is not None else 0.8,
        offset_a=args.offset_a, offset_b=args.offset_b, seeds=(seeds[0], seeds[-1]), n=len(seeds), role=args.role,
        date=args.date or _today(),
    )
    print(json.dumps({"duel": args.name, "pairs": result.n_pairs, "gain": result.gain, "se": stat.se,
                      "ci": [stat.ci_low, stat.ci_high]}, sort_keys=True))
    return 0


# ── later phases ─────────────────────────────────────────────────────────────

def cmd_deferred(args) -> int:
    module = DEFERRED[args.command]
    try:
        target = importlib.import_module(f"pokerlm.benchhu.{module}")
    except ModuleNotFoundError as exc:
        if exc.name != f"pokerlm.benchhu.{module}":
            raise
        print(f"pokerlm.benchhu {args.command}: not implemented (module pokerlm.benchhu.{module} comes with a later phase)",
              file=sys.stderr)
        return 2
    return int(target.main([args.command, *args.rest]))


# ── freeze, verify, reads, versions ──────────────────────────────────────────

def cmd_freeze(args) -> int:
    try:
        manifest = freeze.build_manifest(args.repo_root)
    except freeze.FreezeError as exc:
        raise CliError(str(exc)) from exc
    if args.dry_run:
        sys.stdout.write(freeze.manifest_text(manifest))
        return 0
    path = freeze.write_manifest(args.repo_root)
    print(f"freeze manifest written: {path}")
    return 0


def cmd_verify(args) -> int:
    if args.protocol:
        problems = freeze.check_protocol(PROTOCOL_PATH if args.dir is None else args.dir / "protocol.toml")
        for problem in problems:
            print(f"DIFF {problem}")
        print("protocol: " + ("CONSISTENT with the code" if not problems else "DIFFERS from the code"))
        return 0 if not problems else 1
    if args.dir is None or not args.dir.is_dir():
        raise CliError("verify needs --dir <journal directory> or --protocol")
    result = verify.audit_directory(args.dir)
    for name, folder in sorted(result.folders.items()):
        print(f"{name}: ok {folder.ok}, ko {folder.ko}, pairs {folder.pairs}")
    for failure in result.failures:
        print(f"FAIL {failure}")
    print("verify: " + ("PASSED" if result.passed else "FAILED"))
    return 0 if result.passed else 1


def cmd_reads(args) -> int:
    log = reads.ReadsLog(args.reads)
    if args.action == "show":
        for row in log.lines():
            print(json.dumps(row, sort_keys=True))
        print(f"active test lot: {log.active_lot('test')}")
        return 0
    if args.action == "declassify":
        if not args.note:
            raise CliError("reads declassify needs --note: why the lot is declassified")
        print(f"active test lot: {log.modify_after_read('test', note=args.note)}")
        return 0
    raise CliError(f"unknown reads action {args.action!r}")


def cmd_versions(args) -> int:
    rows = reads.ReadsLog(args.reads).versions()
    for row in rows:
        print(json.dumps(row, sort_keys=True))
    print(f"{len(rows)} duel(s) registered")
    return 0


# ── parser ───────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m pokerlm.benchhu", description="Heads-up decision benchmark (v1).")
    sub = ap.add_subparsers(dest="command", required=True)

    def common(sp, *, model=True):
        sp.add_argument("--repo-root", type=Path, default=REPO_ROOT)
        sp.add_argument("--out", type=Path, default=DEFAULT_WORK / "journals")
        sp.add_argument("--reads", type=Path, default=DEFAULT_WORK / "bench-reads.jsonl")
        sp.add_argument("--date", default=None, help="ISO date written in the registry (default: today)")
        if model:
            sp.add_argument("--checkpoint", default=None)
            sp.add_argument("--checkpoint-sha256", default=None)
            sp.add_argument("--threads", type=int, default=1)
            sp.add_argument("--deltas", default=None, help="delta1,delta2 of the fold-more witness")

    sp = sub.add_parser("run", help="one candidate against the opponents of a role")
    common(sp)
    sp.add_argument("--role", required=True, choices=sorted(inventory.ROLE_RANGES))
    sp.add_argument("--candidate", default="reference")
    sp.add_argument("--label", default=None, help="name of the candidate in the registry (default: --candidate)")
    sp.add_argument("--bots", nargs="*", default=None)
    sp.add_argument("--pairs", type=int, required=True)
    sp.add_argument("--seed-base", type=int, default=None)
    sp.add_argument("--extended", action="store_true", help="the extension range of the primary cells (final candidates)")
    sp.add_argument("--spare", action="store_true", help="the spare lot (after a declassification)")
    sp.add_argument("--resume", action="store_true")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("pilot", help="the pilot on 70000-70999 (or its plan with --list)")
    common(sp)
    sp.add_argument("--list", action="store_true")
    sp.add_argument("--only", default=None, help="comma-separated candidates and/or 'duels' (parallel lots)")
    sp.add_argument("--pairs", type=int, default=1000)
    sp.set_defaults(func=cmd_pilot)

    sp = sub.add_parser("duel", help="a duel between two explicit checkpoints (BC10)")
    common(sp, model=False)
    sp.add_argument("--role", required=True, choices=sorted(inventory.ROLE_RANGES))
    sp.add_argument("--name", required=True)
    sp.add_argument("--checkpoint-a", default=None)
    sp.add_argument("--checkpoint-b", default=None)
    sp.add_argument("--expect-sha256-a", default=None)
    sp.add_argument("--expect-sha256-b", default=None)
    sp.add_argument("--temperature-a", type=float, default=None)
    sp.add_argument("--temperature-b", type=float, default=None)
    sp.add_argument("--offset-a", type=int, default=0)
    sp.add_argument("--offset-b", type=int, default=0)
    sp.add_argument("--pairs", type=int, required=True)
    sp.add_argument("--seed-base", type=int, default=None)
    sp.set_defaults(func=cmd_duel)

    for name in DEFERRED:
        sp = sub.add_parser(name, help=f"{name} (a later phase)")
        sp.add_argument("rest", nargs=argparse.REMAINDER)
        sp.set_defaults(func=cmd_deferred)

    sp = sub.add_parser("freeze", help="the deterministic freeze manifest")
    sp.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_freeze)

    sp = sub.add_parser("verify", help="replay of a journal directory, or protocol against code")
    sp.add_argument("--dir", type=Path, default=None)
    sp.add_argument("--protocol", action="store_true")
    sp.set_defaults(func=cmd_verify)

    sp = sub.add_parser("reads", help="the registry of reads")
    sp.add_argument("action", choices=("show", "declassify"))
    sp.add_argument("--note", default=None)
    sp.add_argument("--reads", type=Path, default=DEFAULT_WORK / "bench-reads.jsonl")
    sp.set_defaults(func=cmd_reads)

    sp = sub.add_parser("versions", help="the registry of the versions compared")
    sp.add_argument("--reads", type=Path, default=DEFAULT_WORK / "bench-reads.jsonl")
    sp.set_defaults(func=cmd_versions)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in DEFERRED:  # the options of these commands belong to their own module, in their own order
        args = argparse.Namespace(command=argv[0], rest=argv[1:], func=cmd_deferred)
    else:
        args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (CliError, inventory.GuardError, reads.ReadRefused) as exc:
        print(f"pokerlm.benchhu {args.command}: {exc}", file=sys.stderr)
        return 2
    except (OSError, KeyError, ValueError) as exc:
        print(f"pokerlm.benchhu {args.command}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


__all__ = ["CANDIDATES", "CliError", "build_parser", "main", "pilot_plan", "play_cell"]
