"""Generation of the solver targets: one resumable file per tree.

For a tree (board class, line): the instance of the class, the ranges of both players from the reference
model, one run of the console solver in its own working directory, the streaming read of its dump, the draw of
the items, their projection on the token vocabulary, and one atomic file in the work directory. The raw dump
is deleted as soon as it is adapted; nothing of the solver output, no target and no weight is ever written
under the repository.

The pin (`data/distill/solver.toml`) must be filled (no placeholder) and the SHA-256 of the binary used must be
the pinned one: `generate` refuses to run otherwise. `--tier te` refuses unless the freeze of T is proved
(`guard.require_frozen`).
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import shutil
import subprocess
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import guard, items as items_mod, prompts, solver_io, splits
from .abstraction import line_root
from .projection import merge_by_prompt, project
from .ranges import range_weights

ACCURACY_PCT = 0.5  # target exploitability, % of the pot
I_MAX = 200
NON_CONVERGED_PCT = 1.0  # above it (at the last checkpoint) a tree is discarded and counted
PRINT_INTERVAL = 10
SMOKE = {"accuracy_pct": 5.0, "max_iteration": 40, "print_interval": 10, "keep_pct": 100.0}  # NOT the pre-registered parameters
TIERS = ("v", "tr", "te")
BENCH_AFTER = 10000  # the bench trees are the unfiltered ranks from here (AMENDMENT-3)
FORMAT = 1


class GenerateError(RuntimeError):
    """A generation precondition is not met, or the solver failed."""


PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def repo_root() -> Path:
    """The repository whose history proves the seal of T."""
    return PACKAGE_ROOT


def pin_path() -> Path:
    return PACKAGE_ROOT / "data" / "distill" / "solver.toml"


def load_pin(path: Optional[Path] = None) -> dict:
    """`solver.toml`, refused while any value still holds a placeholder (`TBD`)."""
    path = Path(path) if path else pin_path()
    pin = tomllib.loads(path.read_text(encoding="utf-8"))

    def walk(value, trail):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, f"{trail}.{k}" if trail else k)
        elif isinstance(value, str) and "TBD" in value:
            raise GenerateError(f"solver pin not filled: {trail} = {value!r} (fill {path.name} and commit it first)")

    walk(pin, "")
    for section, key in (("solver", "commit"), ("patch", "sha256"), ("build", "binary_sha256")):
        if key not in pin.get(section, {}):
            raise GenerateError(f"solver pin incomplete: [{section}] {key} is missing")
    return pin


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_binary(binary, pin: dict) -> str:
    """The SHA-256 of the binary, which must be the pinned one."""
    if not Path(binary).is_file():
        raise GenerateError(f"solver binary not found: {binary}")
    digest = sha256_file(binary)
    if digest != pin["build"]["binary_sha256"]:
        raise GenerateError(
            f"the solver binary is not the pinned one: sha256 {digest} != {pin['build']['binary_sha256']}"
        )
    return digest


def tree_id(cls: str, line: str) -> str:
    return f"{cls}|{line}"


def tree_stem(cls: str, line: str) -> str:
    return f"{cls}_{line}"


def trees_of(tier: str, n: Optional[int] = None) -> List[Tuple[str, str]]:
    """The trees of a tier: `v` the 201 of V, `te` the 402 of T, `tr` the first `n` of Tr (nested tiers)."""
    if tier == "v":
        return splits.trees("V")
    if tier == "te":
        return splits.trees("T")
    if tier == "tr":
        if n is None:
            raise ValueError("--tier tr needs the number of trees (--n 1000, 3000 or 10000)")
        return splits.tier_trees(n)
    raise ValueError(f"unknown tier {tier!r} (expected one of {TIERS})")


def bench_trees(count: int = 20) -> List[Tuple[str, str]]:
    """The historical UNFILTERED ranks 10000-10019 of Tr (the ones of `bench.json`): disjoint from the filtered
    tiers of 1,000 and 3,000 trees, which only served the measure of the resources."""
    return splits.ranked_trees(BENCH_AFTER + count)[BENCH_AFTER:]


def set_of_tier(tier: str) -> str:
    return {"v": "V", "tr": "Tr", "te": "T"}[tier]


@dataclass
class Params:
    accuracy_pct: float = ACCURACY_PCT
    max_iteration: int = I_MAX
    print_interval: int = PRINT_INTERVAL
    keep_pct: float = NON_CONVERGED_PCT  # a tree above this exploitability (% of the pot) is discarded
    smoke: bool = False

    def as_dict(self) -> dict:
        return {
            "accuracy_pct": self.accuracy_pct,
            "max_iteration": self.max_iteration,
            "print_interval": self.print_interval,
            "keep_pct": self.keep_pct,
            "smoke": self.smoke,
        }


@dataclass
class Context:
    prob_fn: Callable
    binary: Path
    resources: Path
    work: Path
    pin: dict
    threads: int = 10
    nice: int = 10
    ulimit_kb: int = 12_000_000
    timeout_s: Optional[float] = None
    params: Params = field(default_factory=Params)
    binary_sha256: str = ""


# ------------------------------------------------------------------------------------------------ ranges


def hole_of(combo: str) -> List[str]:
    return [combo[:2], combo[2:]]


def build_ranges(prob_fn, line: str, board4: Sequence[str]) -> Tuple[Dict[str, float], Dict[str, float]]:
    """`(range of the small blind = in position, range of the big blind)` for a tree."""
    combos = [c for c in _live_combos(board4)]
    out = []
    for position in ("SB", "BB"):
        table = {c: prompts.script_decisions(line, position, hole_of(c), list(board4)) for c in combos}
        played = [token for _, _, token in table[combos[0]]]
        tokens_ok = all([t for _, _, t in d] == played for d in table.values())
        if not tokens_ok:
            raise GenerateError("the scripted tokens of a line differ between combos")
        out.append(
            range_weights(
                prob_fn,
                lambda combo, i, table=table: (table[combo][i][0], table[combo][i][1]),
                played,
                list(board4),
                combos=combos,
            )
        )
    return out[0], out[1]


def _live_combos(board4: Sequence[str]) -> List[str]:
    from .ranges import all_combos

    blocked = set(board4)
    return [c for c in all_combos() if c[:2] not in blocked and c[2:] not in blocked]


# ------------------------------------------------------------------------------------------------ solver


@dataclass
class SolverRun:
    seconds: float
    rss_kb: int
    dump_bytes: int
    peak_disk_bytes: int
    progress: Optional[dict]
    dump: Path


def run_solver(ctx: Context, scratch: Path, config: str) -> SolverRun:
    """Runs the solver in `scratch` (its own `tmp_log` is written to the working directory). The dump stays."""
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "input.txt").write_text(config, encoding="utf-8")
    limit = ctx.ulimit_kb * 1024

    def prepare():
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        os.nice(ctx.nice)

    started = time.monotonic()
    with open(scratch / "solver.log", "wb") as log:
        proc = subprocess.Popen(
            [str(ctx.binary), "-i", "input.txt", "-r", str(ctx.resources)],
            cwd=str(scratch),
            stdout=log,
            stderr=subprocess.STDOUT,
            preexec_fn=prepare,
        )
        if ctx.timeout_s:
            import threading

            timer = threading.Timer(ctx.timeout_s, proc.kill)
            timer.start()
        else:
            timer = None
        try:
            _, status, usage = os.wait4(proc.pid, 0)
        finally:
            if timer is not None:
                timer.cancel()
    seconds = time.monotonic() - started
    if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
        raise GenerateError(f"the solver failed (wait status {status}); see {scratch / 'solver.log'}")
    dump = scratch / "dump.json"
    if not dump.is_file():
        raise GenerateError(f"the solver wrote no dump; see {scratch / 'solver.log'}")
    log_path = scratch / "tmp_log.txt"
    progress = solver_io.read_progress(log_path.read_text(encoding="utf-8")) if log_path.is_file() else None
    size = dump.stat().st_size
    others = sum(p.stat().st_size for p in scratch.iterdir() if p.is_file())
    return SolverRun(seconds, int(usage.ru_maxrss), size, others, progress, dump)


# ------------------------------------------------------------------------------------------------ one tree


def _bucket_value(token: str) -> Optional[float]:
    """The multiple of the big blind of a `b_<v>x` / `r_<v>x` token, `None` for any other token."""
    if token[:2] in ("b_", "r_") and token.endswith("x"):
        return float(token[2:-1])
    return None


def tree_record(ctx: Context, cls: str, line: str, set_name: str, scratch: Path) -> Tuple[dict, dict]:
    """Solves and adapts one tree. Returns `(tree file content, measures)`; the dump is deleted."""
    started = time.monotonic()
    flop, turn = splits.instance(cls)
    board4 = flop + [turn]
    pot_bb, stack_bb = line_root(line)
    ip, oop = build_ranges(ctx.prob_fn, line, board4)
    if not ip or not oop:
        raise GenerateError(f"empty range for {tree_id(cls, line)}")
    p = ctx.params
    config = solver_io.config_text(
        pot_bb=pot_bb,
        stack_bb=stack_bb,
        board=board4,
        range_ip=ip,
        range_oop=oop,
        accuracy_pct=p.accuracy_pct,
        max_iteration=p.max_iteration,
        threads=ctx.threads,
        print_interval=p.print_interval,
        dump_file="dump.json",
    )
    run = run_solver(ctx, scratch, config)
    try:
        root = solver_io.read_dump(run.dump)
        pair = solver_io.RangePair(ip, oop)
        nodes = solver_io.adapt(root, pot_bb=pot_bb, stack_bb=stack_bb, board=board4, pair=pair)
        del root
    finally:
        run.dump.unlink(missing_ok=True)
    adapt_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tid = tree_id(cls, line)
    converged = run.progress is not None and run.progress["exploitability_pct"] <= p.keep_pct
    window = [n for n in nodes if n.in_window]
    stats = {
        "nodes": len(nodes),
        "window_nodes": len(window),
        "collision_nodes": sum(1 for n in window if len(set(n.action_tokens)) < len(n.action_tokens)),
        "raise_gap_max_bb": max(solver_io.raise_gaps(window), default=0.0),
        "rounding_errors": [],
        "items_drawn": 0,
        "items_outside_legal": 0,
        "items_unreplayable": 0,
        "prompt_collisions": 0,
        "river_dropped": 0,
        "items": 0,
    }
    for n, token, (kind, amount) in solver_io.iter_actions(window):
        v = _bucket_value(token)
        if v is not None and amount:
            stats["rounding_errors"].append(round(abs(amount - v) / amount, 6))
    items: List[dict] = []
    if converged:
        items = _items_of_tree(window, line, board4, tid, cls, set_name, stats)
    record = {
        "format": FORMAT,
        "tree": tid,
        "class": cls,
        "line": line,
        "set": set_name,
        "board": board4,
        "converged": bool(converged),
        "exploitability_pct": None if run.progress is None else run.progress["exploitability_pct"],
        "last_check_iteration": None if run.progress is None else run.progress["iteration"],
        "params": p.as_dict(),
        "stats": stats,
        "items": items,
    }
    measures = {
        "tree": tid,
        "seconds": time.monotonic() - started,
        "solve_seconds": run.seconds,
        "dump_bytes": run.dump_bytes,
        "peak_disk_bytes": run.peak_disk_bytes,
        "solver_rss_kb": run.rss_kb,
        "adapter_rss_kb": int(adapt_rss),
        "exploitability_pct": record["exploitability_pct"],
        "last_check_iteration": record["last_check_iteration"],
        "converged": record["converged"],
        "range_sizes": [len(ip), len(oop)],
    }
    return record, measures


def _items_of_tree(window: Sequence[solver_io.AdaptedNode], line: str, board4: Sequence[str], tid: str, cls: str, set_name: str, stats: dict) -> List[dict]:
    pairs = items_mod.draw_tree_items(window, tid, splits.DRAW_SEED)
    stats["items_drawn"] = len(pairs)
    by_path = {" ".join(n.path): n for n in window}
    entries: List[Tuple[str, Dict[str, float], float]] = []
    meta: Dict[str, dict] = {}
    for path_text, combo in pairs:
        node = by_path[path_text]
        board = list(board4) + list(node.deals)
        try:
            prompt = prompts.node_prompt(line, node.tokens, hole_of(combo), board)
        except ValueError:  # the engine refuses a token of the path (a sized token below its minimum raise)
            stats["items_unreplayable"] += 1
            continue
        projection = project(node.solved(combo), combo, prompt.legal)
        if projection.discarded:
            stats["items_outside_legal"] += 1
            continue
        weight = items_mod.play_weight(node, combo)
        entries.append((prompt.text, projection.P, weight))
        meta.setdefault(
            prompt.text,
            {"path_text": path_text, "combo": combo, "legal": prompt.legal, "node": node, "board": board},
        )
    merged, colliding = merge_by_prompt(entries)
    stats["prompt_collisions"] = colliding
    built: List[dict] = []
    for text, P, _weight in merged:
        m = meta[text]
        node = m["node"]
        item = items_mod.build_item(
            tree=tid,
            cluster=cls,
            path_text=m["path_text"],
            combo=m["combo"],
            prompt=text,
            legal=m["legal"],
            P=[P[t] for t in m["legal"]],
            pot_bb=node.pot_bb,
            street=node.street,
            role=node.role,
        )
        item["street"], item["board"] = node.street, m["board"]  # temporary: the anti-leak reads them
        built.append(item)
    roots = {name: splits.split_classes()[name] for name in ("T", "V")}
    kept, dropped = splits.filter_river_items(built, set_name=set_name, roots=roots)
    stats["river_dropped"] = dropped
    for item in kept:
        del item["street"], item["board"]
    stats["items"] = len(kept)
    return kept


# ------------------------------------------------------------------------------------------------ files


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def dumps(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def tier_dir(work: Path, tier: str, smoke: bool = False) -> Path:
    return Path(work) / ("smoke" if smoke else "targets") / tier


def read_manifest(directory: Path) -> Dict[str, str]:
    path = directory / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def scan_manifest(directory: Path) -> Dict[str, str]:
    """`{tree id: sha256 of its file}` read from the files themselves."""
    out: Dict[str, str] = {}
    for path in sorted(directory.glob("*.json")):
        if path.name == "manifest.json":
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        out[record["tree"]] = sha256_file(path)
    return out


def generate(
    ctx: Context,
    tier: str,
    trees: Sequence[Tuple[str, str]],
    *,
    resume: bool,
    smoke: bool = False,
    limit: Optional[int] = None,
    log: Callable[[str], None] = print,
) -> Dict:
    """Generates the trees of a tier into `WORK/targets/<tier>/`, one atomic file per tree.

    Without `resume`, a directory that already holds trees is refused (no silent overwrite). With `resume`, a
    tree whose file exists and matches the manifest is skipped; a file missing from the manifest is adopted
    after hashing; a file whose hash differs from the manifest is recomputed. Returns a summary."""
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r} (expected one of {TIERS})")
    directory = tier_dir(ctx.work, tier, smoke)
    existing = [p for p in directory.glob("*.json") if p.name != "manifest.json"] if directory.is_dir() else []
    if existing and not resume:
        raise GenerateError(f"{directory} already holds {len(existing)} trees: pass --resume to continue")
    directory.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(directory)
    set_name = set_of_tier(tier)
    done = skipped = 0
    for cls, line in trees:
        tid = tree_id(cls, line)
        path = directory / (tree_stem(cls, line) + ".json")
        if path.is_file():
            digest = sha256_file(path)
            if manifest.get(tid) in (None, digest):
                manifest[tid] = digest
                skipped += 1
                continue
            log(f"manifest mismatch for {tid}: recomputed")
        if limit is not None and done >= limit:
            break
        scratch = Path(ctx.work) / "run" / tier / tree_stem(cls, line)
        if scratch.exists():
            shutil.rmtree(scratch)
        try:
            record, measures = tree_record(ctx, cls, line, set_name, scratch)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        data = dumps(record)
        write_atomic(path, data)
        manifest[tid] = hashlib.sha256(data).hexdigest()
        write_atomic(directory / "manifest.json", dumps(manifest))
        done += 1
        log(
            f"{tid}: {measures['seconds']:.1f} s (solver {measures['solve_seconds']:.1f} s), "
            f"dump {measures['dump_bytes'] / 1e6:.0f} MB, solver RSS {measures['solver_rss_kb'] / 1e6:.2f} GB, "
            f"adapter RSS {measures['adapter_rss_kb'] / 1e6:.2f} GB, ranges {measures['range_sizes']}, "
            f"expl {measures['exploitability_pct']} at iteration {measures['last_check_iteration']}, "
            f"{record['stats']['items']} items"
        )
    write_atomic(directory / "manifest.json", dumps(manifest))
    return {"tier": tier, "done": done, "skipped": skipped, "directory": str(directory), "trees": len(manifest)}


def require_tier_allowed(tier: str, repo: Optional[Path] = None) -> None:
    """`te` needs the freeze of T proved; `v` and `tr` never do."""
    guard.require_for_tier(tier, repo or repo_root())
