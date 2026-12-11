"""D5 smoke (contract DC3, A7): two synthetic trees, BEFORE the tag, that verify the conventions of the paired trees.

(S-turn) board `Ks 7d 2c 9h`, pot 40 BB, stack 80 BB, uniform ranges, the responder OOP checks, the bettor IP bets the raw 13.37 BB;
(S-river) the same tree plus `Tc`. They measure nothing of D5 (no population tree is resolved). Ceiling: 600 s per tree. A failure
other than a river root the solver refuses is a STOP; a refused river root declares `scope = turn-only`.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from pokerlm.betenc.d5 import config as cfg
from pokerlm.betenc.d5 import ledger
from pokerlm.distill import solver_io

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
PIN_PATH = PACKAGE_ROOT / "data" / "distill" / "solver.toml"
SMOKE_TIMEOUT_S = 600.0
ULIMIT_KB = 12_000_000


class SolverError(RuntimeError):
    """The solver failed in a way that is not a clean refusal (timeout, missing binary, signal)."""


@dataclass
class SolverRun:
    seconds: float
    rss_kb: int
    exit_status: Optional[int]       # None: killed by a signal
    timed_out: bool
    dump: Path
    log_text: str                    # tmp_log.txt (the exploitability checkpoints), "" when absent
    solver_log_bytes: int


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pinned_binary_sha256() -> str:
    return tomllib.loads(PIN_PATH.read_text(encoding="utf-8"))["build"]["binary_sha256"]


def check_binary(binary) -> str:
    """The SHA-256 of the binary, which must be the pinned one of T1."""
    if not Path(binary).is_file():
        raise SolverError(f"solver binary not found: {binary}")
    digest = sha256_file(binary)
    if digest != pinned_binary_sha256():
        raise SolverError(f"the solver binary is not the pinned one: sha256 {digest}")
    return digest


def run_solver(
    binary, resources, scratch: Path, config: str, *, nice: int = 10, ulimit_kb: int = ULIMIT_KB, timeout_s: Optional[float] = None,
) -> SolverRun:
    """Runs the solver in `scratch` (it writes `tmp_log.txt` and the dump there). Never raises on a nonzero exit: the caller
    decides what a refusal means. A timeout kills the solver and is flagged."""
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "input.txt").write_text(config, encoding="utf-8")
    (scratch / "tmp_log.txt").unlink(missing_ok=True)
    (scratch / "dump.json").unlink(missing_ok=True)
    limit = ulimit_kb * 1024

    def prepare():
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        os.nice(nice)

    started = time.monotonic()
    timer = None
    timed_out = []
    with open(scratch / "solver.log", "wb") as log:
        proc = subprocess.Popen(
            [str(binary), "-i", "input.txt", "-r", str(resources)], cwd=str(scratch), stdout=log, stderr=subprocess.STDOUT,
            preexec_fn=prepare,
        )
        if timeout_s:
            import threading

            def kill():
                timed_out.append(True)
                proc.kill()

            timer = threading.Timer(timeout_s, kill)
            timer.start()
        try:
            _, status, usage = os.wait4(proc.pid, 0)
        finally:
            if timer is not None:
                timer.cancel()
    seconds = time.monotonic() - started
    log_path = scratch / "tmp_log.txt"
    return SolverRun(
        seconds=seconds, rss_kb=int(usage.ru_maxrss), exit_status=os.WEXITSTATUS(status) if os.WIFEXITED(status) else None,
        timed_out=bool(timed_out), dump=scratch / "dump.json",
        log_text=log_path.read_text(encoding="utf-8") if log_path.is_file() else "",
        solver_log_bytes=(scratch / "solver.log").stat().st_size,
    )


def _summary(street: str, config: str, run: SolverRun, read_seconds: float, dump_bytes: int, checks: dict, outcome: str) -> dict:
    progress = None
    try:
        progress = solver_io.read_progress(run.log_text)
    except solver_io.SolverFormatError:
        pass
    return {
        "street": street, "outcome": outcome, "config_sha256": hashlib.sha256(config.encode("utf-8")).hexdigest(),
        "solver_seconds": round(run.seconds, 3), "read_seconds": round(read_seconds, 3), "exit_status": run.exit_status,
        "timed_out": run.timed_out, "solver_rss_kb": run.rss_kb, "dump_bytes": dump_bytes,
        "last_checkpoint": progress, "checks": checks,
    }


def run_tree(
    street: str, work: Path, binary, resources, *, threads: int, nice: int, timeout_s: float, stack_bb: float = cfg.SMOKE_STACK_BB,
    name: Optional[str] = None,
) -> dict:
    """One smoke tree: solve, read the dump, check, delete the dump, record the hours. Outcome: `solved`, `refused` (clean nonzero
    exit or no dump), `timeout`, `killed`. `stack_bb` is 80 (the two smoke trees) or the deeper stack of the explicit all-in smoke."""
    scratch = Path(work) / "smoke" / (name or street)
    dump_file = "dump.json"
    config = cfg.smoke_config(street, threads=threads, dump_file=dump_file, stack_bb=stack_bb)
    run = run_solver(binary, resources, scratch, config, nice=nice, timeout_s=timeout_s)
    read_seconds, dump_bytes, dump = 0.0, 0, {}
    if run.timed_out:
        outcome = "timeout"
    elif run.exit_status is None:
        outcome = "killed"
    elif run.exit_status != 0 or not run.dump.is_file():
        outcome = "refused"
    else:
        outcome = "solved"
        dump_bytes = run.dump.stat().st_size
        started = time.monotonic()
        try:
            dump = solver_io.read_dump(run.dump)
        except solver_io.SolverFormatError:
            dump, outcome = {}, "refused"
        read_seconds = time.monotonic() - started
    run.dump.unlink(missing_ok=True)
    checks = cfg.smoke_checks(dump, street=street, log_text=run.log_text, stack_bb=stack_bb)
    ledger.append_entry(work, "smoke", (run.seconds + read_seconds) / 3600.0, street=street, tree=name or street)
    return _summary(street, config, run, read_seconds, dump_bytes, checks, outcome)


def run_smoke(
    work: Path, binary, resources, *, threads: int, nice: int = 10, timeout_s: float = SMOKE_TIMEOUT_S,
    free_gb: Callable[[], float] = ledger.available_gb,
) -> dict:
    """Both smoke trees, one at a time (RAM checked before each). Returns the document of `smoke.json`; raises `SmokeStop` for a
    failure other than a refused river root (the turn failing, a river failure beside its root, a timeout)."""
    digest = check_binary(binary)
    trees: dict = {}

    def one(street: str) -> None:
        trees[street] = run_tree(street, work, binary, resources, threads=threads, nice=nice, timeout_s=timeout_s)

    ledger.run_batches(["turn"], free_gb, one)
    if trees["turn"]["outcome"] != "solved" or not trees["turn"]["checks"]["ok"]:
        raise cfg.SmokeStop(f"the turn smoke failed: {json.dumps(trees['turn'], sort_keys=True)}")
    ledger.run_batches(["river"], free_gb, one)
    river = trees["river"]
    if river["outcome"] in ("timeout", "killed"):
        raise cfg.SmokeStop(f"the river smoke did not end cleanly: {json.dumps(river, sort_keys=True)}")
    scope = cfg.scope_from_smoke(trees["turn"]["checks"], river["checks"])
    return {
        "version": 1, "command": "python -m pokerlm.betenc d5 smoke", "solver_sha256": digest, "threads": threads,
        "timeout_s": timeout_s, "trees": trees, "scope": scope,
        "hours": sum(t["solver_seconds"] + t["read_seconds"] for t in trees.values()) / 3600.0,
    }


def run_explicit_allin_smoke(
    work: Path, binary, resources, *, threads: int, nice: int = 10, timeout_s: float = SMOKE_TIMEOUT_S,
    free_gb: Callable[[], float] = ledger.available_gb,
) -> dict:
    """The supplementary smoke of I2: the turn tree with a stack of 120 BB, deep enough that the 100 % raise does not reach it, so the
    explicit all-in line of the responder (`100 x remaining / pot_after_call`) is WRITTEN and its dump holds exactly one RAISE equal to
    the stack. Returns the document that `d5 smoke --explicit-allin` adds to `smoke.json` under `explicit_allin`; raises `SmokeStop`
    when the tree does not solve or a check fails (no variant is tried)."""
    digest = check_binary(binary)
    config = cfg.smoke_config("turn", threads=threads, dump_file="dump.json", stack_bb=cfg.SMOKE_STACK_ALLIN_BB)
    line = next((x for x in config.splitlines() if x.startswith("set_bet_sizes oop,turn,raise,")), "")
    if line == "set_bet_sizes oop,turn,raise,50,100":
        raise cfg.SmokeStop(f"the explicit all-in line is not written for a stack of {cfg.SMOKE_STACK_ALLIN_BB} BB: {line!r}")
    out: dict = {}

    def one(_) -> None:
        out["tree"] = run_tree("turn", work, binary, resources, threads=threads, nice=nice, timeout_s=timeout_s,
                               stack_bb=cfg.SMOKE_STACK_ALLIN_BB, name="turn-explicit-allin")

    ledger.run_batches(["turn-explicit-allin"], free_gb, one)
    tree = out["tree"]
    if tree["outcome"] != "solved" or not tree["checks"]["ok"]:
        raise cfg.SmokeStop(f"the explicit all-in smoke failed: {json.dumps(tree, sort_keys=True)}")
    return {
        "stack_bb": cfg.SMOKE_STACK_ALLIN_BB, "responder_raise_line": line, "solver_sha256": digest, "threads": threads,
        "timeout_s": timeout_s, "tree": tree, "hours": (tree["solver_seconds"] + tree["read_seconds"]) / 3600.0,
    }


def run_stack_below_both_smoke(
    work: Path, binary, resources, *, threads: int, nice: int = 10, timeout_s: float = SMOKE_TIMEOUT_S,
    free_gb: Callable[[], float] = ledger.available_gb,
) -> dict:
    """The fourth smoke: the turn tree with a stack of 44 BB, BELOW both raises of the responder (the remaining stack, 30.63 BB, is under
    half the pot after the call): the responder's raise line stays `50,100` (no explicit all-in is written) and the dump must hold exactly
    ONE RAISE equal to the stack (the solver merges the two raises that reach it). Returns the document that `d5 smoke
    --stack-below-both-raises` adds to `smoke.json` under `stack_below_both_raises`; raises `SmokeStop` when the tree does not solve, a
    check fails or an explicit all-in line is written (no variant is tried: the behaviour is the one the pre-registration writes)."""
    digest = check_binary(binary)
    config = cfg.smoke_config("turn", threads=threads, dump_file="dump.json", stack_bb=cfg.SMOKE_STACK_BELOW_BB)
    line = next((x for x in config.splitlines() if x.startswith("set_bet_sizes oop,turn,raise,")), "")
    if line != "set_bet_sizes oop,turn,raise,50,100":
        raise cfg.SmokeStop(f"an explicit all-in line is written for a stack of {cfg.SMOKE_STACK_BELOW_BB} BB: {line!r}")
    out: dict = {}

    def one(_) -> None:
        out["tree"] = run_tree("turn", work, binary, resources, threads=threads, nice=nice, timeout_s=timeout_s,
                               stack_bb=cfg.SMOKE_STACK_BELOW_BB, name="turn-stack-below-both")

    ledger.run_batches(["turn-stack-below-both"], free_gb, one)
    tree = out["tree"]
    if tree["outcome"] != "solved" or not tree["checks"]["ok"]:
        raise cfg.SmokeStop(f"the stack-below-both-raises smoke failed: {json.dumps(tree, sort_keys=True)}")
    return {
        "stack_bb": cfg.SMOKE_STACK_BELOW_BB, "responder_raise_line": line, "raise_lines_at_the_stack": 1, "solver_sha256": digest,
        "threads": threads, "timeout_s": timeout_s, "tree": tree, "hours": (tree["solver_seconds"] + tree["read_seconds"]) / 3600.0,
    }
