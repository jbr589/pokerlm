"""`python -m pokerlm.benchhu sizes`: `sizes.toml`, the sizes of the benchmark from the pilot (contracts BC4 and BC11).

The rule is `sizing` (pure, judged by BJ3); this module only reads the pilot (`pairs.tsv` of every cell and of the duels
of proxies, the timestamps of `meta.json`) and `data/distill/feasibility.json`, calls the rule and writes the result as
TOML with sorted, stable content: running it again on the same pilot files gives the same bytes. Nothing is written but
the `--out` file; nothing is played.

Per cell the proxies are the five candidates of the pilot (`null`, T = 0.7, T = 0.9, `fold-more` at both doses): `sd_d`
is the standard deviation of `d(s) = pair_proxy(s) - pair_reference(s)` and the binding proxy is the one with the
largest `sd_d` (every proxy is listed, so that a proxy at 0.0 is visible and never binds silently). For the duels of
versions the "difference" is the pair score of the duel itself (the duel is already a difference), taken on control (b)
and on the duels of proxies.

The hour ceiling H (BC11) is in WALL-CLOCK hours: the compute of the reads is divided by the number of parallel
single-thread lots (`PARALLEL`), the roots (10 threads, never together with a duel) and the diagnostics are added as
they are, then the margin, then the rounding up. Seconds per pair are measured on the pilot; the counts of candidates
and the hours of diagnostics are ASSUMPTIONS, written as such in the file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

from pokerlm.benchhu import bots, paired, sizing, witness

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_PAIRS = 1000
PROXIES = witness.PROXIES
CELLS = tuple(bots.DEVELOPMENT_OPPONENTS)
PRIMARY = paired.PRIMARY_CELLS
DUEL_RUNS = ("control-b", "ref-t09", "ref-fold-more-1", "ref-fold-more-2")
#: ASSUMPTIONS of the hour budget (not measured): candidates read at the follow-up (BC11 says about 9), final candidates
#: (the primary cells are extended for those only), the diagnostics (D, fidelity of the candidates), parallel lots.
FOLLOW_CANDIDATES = 9
FINAL_CANDIDATES = 2
DIAGNOSTICS_HOURS = 2.0
PARALLEL = 4
MARGIN = 0.25
#: The reserved roots: 50.3 s p90 per tree at 10 threads (BC11), three trees per class.
TREE_SECONDS = 50.3
TREES_PER_CLASS = 3
ROOTS_CAP = 60
ROOTS_RELATIVE_MDE = 0.15
#: BC4: the roots follow "the same rule" as the cells, hence the same two-sided alpha as `sizing.SIZING_ALPHA` (0.025, pinned in
#: `protocol.toml` as `roots_alpha` and checked by `freeze.check_protocol`).
ROOTS_ALPHA, ROOTS_POWER = 0.025, 0.80


def _sd(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _pairs(path: Path) -> Dict[int, float]:
    return paired.read_pairs_tsv(path)


def _seconds(meta: Mapping) -> float:
    return (datetime.fromisoformat(meta["finished_at"]) - datetime.fromisoformat(meta["started_at"])).total_seconds()


def _folder_hash(paths: Sequence[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(f"{path.relative_to(root).as_posix()}\n".encode("utf-8"))
        digest.update(hashlib.sha256(path.read_bytes()).hexdigest().encode("ascii") + b"\n")
    return digest.hexdigest()


def roots_count(cv: float) -> int:
    """Classes needed for a relative MDE of `ROOTS_RELATIVE_MDE` on the ratio `KL_cand / KL_ref`, from the coefficient
    of variation `cv` of the per-class KL on V (an upper bound of the spread of the ratio of two correlated KLs):
    `ceil(((z(1 - alpha/2) + z(power)) * cv / target)^2)`, never above `ROOTS_CAP`."""
    from statistics import NormalDist

    k = NormalDist().inv_cdf(1 - ROOTS_ALPHA / 2) + NormalDist().inv_cdf(ROOTS_POWER)
    return min(ROOTS_CAP, math.ceil((k * cv / ROOTS_RELATIVE_MDE) ** 2))


def build(journals: Path, repo_root: Path = REPO_ROOT) -> dict:
    journals = Path(journals)
    files = sorted(journals.glob("vs-pilot-*/pairs.tsv")) + sorted(journals.glob("duels/pilot-*/pairs.tsv"))
    metas = {p.parent.name: json.loads((p.parent / "meta.json").read_text(encoding="utf-8")) for p in files if p.parent.parent == journals}
    follow: Dict[str, dict] = {}
    test: Dict[str, dict] = {}
    seconds: Dict[str, List[float]] = {b: [] for b in CELLS}
    sd_by_cell: Dict[str, Dict[str, float]] = {}
    zero_proxies: Dict[str, List[str]] = {}
    for bot in CELLS:
        ref = _pairs(journals / f"vs-pilot-reference-{bot}" / "pairs.tsv")
        sds = {}
        for proxy in PROXIES:
            cand = _pairs(journals / f"vs-pilot-{proxy}-{bot}" / "pairs.tsv")
            seeds = sorted(set(cand) & set(ref))
            if len(seeds) != PILOT_PAIRS:
                raise ValueError(f"{bot}/{proxy}: {len(seeds)} pairs in common, expected {PILOT_PAIRS}")
            sds[proxy] = _sd([cand[s] - ref[s] for s in seeds])
        for name, meta in metas.items():
            if name.endswith(f"-{bot}") and meta.get("pairs") == PILOT_PAIRS:
                seconds[bot].append(_seconds(meta) / meta["pairs"])
        sd_by_cell[bot] = sds
        zero_proxies[bot] = sorted(p for p, v in sds.items() if v == 0.0)
        follow[bot] = {**_cell_row(sizing.cell_size(sds, cap=sizing.FOLLOW_CAP)), "sd_d_by_proxy": sds}
        test[bot] = {**_cell_row(sizing.cell_size(sds, cap=sizing.TEST_CAP)), "sd_d_by_proxy": sds}
    # The reserved profile is played once, at the test, and never at the pilot: no sd_d exists, the cell takes the cap.
    test[bots.RESERVED_OPPONENT] = {"n": sizing.TEST_CAP, "no_pilot_measure": True}
    duel_sd = {name: _sd(list(_pairs(journals / "duels" / f"pilot-{name}" / "pairs.tsv").values())) for name in DUEL_RUNS}
    duel_follow = sizing.cell_size(duel_sd, cap=sizing.FOLLOW_CAP)
    duel_test = sizing.cell_size(duel_sd, cap=sizing.TEST_CAP)
    primary_final = {}
    for bot in PRIMARY:
        full = sizing.cell_size(sd_by_cell[bot], primary_final=True)
        primary_final[bot] = {**_cell_row(full), "sd_d_by_proxy": sd_by_cell[bot]}
    sec = {b: statistics.median(v) for b, v in seconds.items()}
    duel_mtimes = sorted((files_dir.stat().st_mtime for files_dir in (journals / "duels").glob("pilot-*/meta.json")))
    duel_sec = statistics.median(b - a for a, b in zip(duel_mtimes, duel_mtimes[1:])) / PILOT_PAIRS
    worst_sec = max(sec.values())
    feasibility = json.loads((repo_root / "data" / "distill" / "feasibility.json").read_text(encoding="utf-8"))
    n_roots = roots_count(feasibility["cv_v"])
    roots_hours = n_roots * TREES_PER_CLASS * TREE_SECONDS / 3600.0
    hours = _hours(sec, duel_sec, worst_sec, follow, test, duel_follow, duel_test, primary_final, metas, roots_hours)
    cell_files = [p for p in files if p.parent.parent == journals or p.parent.parent.name == "duels"]
    return {
        "inputs": {"pilot_pairs_sha256": _folder_hash(cell_files, journals), "pilot_pairs_files": len(cell_files),
                   "pilot_seeds": [70000, 70999], "cv_v": feasibility["cv_v"], "v_clusters": feasibility["clusters"]},
        "follow": follow, "follow_duel": {**_cell_row(duel_follow), "sd_d_by_run": duel_sd},
        "test": test, "test_duel": {**_cell_row(duel_test), "sd_d_by_run": duel_sd},
        "primary_final": primary_final, "proxies_at_zero": zero_proxies,
        "roots": {"classes": n_roots, "trees": n_roots * TREES_PER_CLASS, "cap": ROOTS_CAP,
                  "relative_mde_target": ROOTS_RELATIVE_MDE, "cv_v": feasibility["cv_v"],
                  "relative_mde_reached": (_roots_k() * feasibility["cv_v"]) / math.sqrt(n_roots)},
        "hours": hours,
    }


def _roots_k() -> float:
    from statistics import NormalDist

    return NormalDist().inv_cdf(1 - ROOTS_ALPHA / 2) + NormalDist().inv_cdf(ROOTS_POWER)


def _cell_row(c: sizing.CellSize) -> dict:
    return {"n": c.n, "sd_d": c.sd_d, "binding_proxy": c.binding_proxy, "n_required": c.n_required,
            "underpowered": c.underpowered, "mde": c.mde}


def _hours(sec, duel_sec, worst_sec, follow, test, duel_follow, duel_test, primary_final, metas, roots_hours) -> dict:
    def read(sizes: Mapping[str, int], duel_n: int, *, reserved: bool = False) -> float:
        total = sum(sizes[b] * sec[b] for b in CELLS) + duel_n * duel_sec
        if reserved:  # the reserved profile: never played at the pilot, costed at the slowest opponent
            total += sizes[bots.RESERVED_OPPONENT] * worst_sec
        return total

    follow_n = {b: follow[b]["n"] for b in CELLS}
    test_n = {b: test[b]["n"] for b in (*CELLS, bots.RESERVED_OPPONENT)}
    pilot_seconds = sum(_seconds(m) for m in metas.values() if m.get("pairs"))
    duel_pilot = len(DUEL_RUNS) * PILOT_PAIRS * duel_sec
    ext = sum(primary_final[b]["n"] * sec[b] for b in PRIMARY)
    reads = {
        "pilot_measured": pilot_seconds + duel_pilot,
        "reference_on_follow": read(follow_n, 0),
        "follow_reads": FOLLOW_CANDIDATES * read(follow_n, duel_follow.n),
        "primary_extension_reads": (FINAL_CANDIDATES + 1) * 2 * ext,
        "test_reads": (FINAL_CANDIDATES + 1) * read(test_n, 0, reserved=True) + FINAL_CANDIDATES * duel_test.n * duel_sec,
    }
    process_hours = {k: v / 3600.0 for k, v in reads.items()}
    wall = {k: v / PARALLEL for k, v in process_hours.items()}
    components = {**wall, "reserved_roots": roots_hours, "diagnostics": DIAGNOSTICS_HOURS}
    return {
        "seconds_per_pair": {**{b: sec[b] for b in CELLS}, "duel": duel_sec, "reserved_profile_assumed": worst_sec},
        "assumptions": {"follow_candidates": FOLLOW_CANDIDATES, "final_candidates": FINAL_CANDIDATES,
                        "diagnostics_hours": DIAGNOSTICS_HOURS, "parallel_lots": PARALLEL, "margin": MARGIN,
                        "tree_seconds_p90": TREE_SECONDS, "trees_per_class": TREES_PER_CLASS},
        "process_hours": process_hours, "wall_hours": components, "sum": sum(components.values()),
        "H": sizing.hours_budget(components, margin=MARGIN),
    }


# ── TOML ─────────────────────────────────────────────────────────────────────

def _scalar(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_scalar(v) for v in value) + "]"
    return json.dumps(str(value))


def _emit(prefix: str, node: Mapping, out: List[str]) -> None:
    scalars = {k: v for k, v in node.items() if not isinstance(v, Mapping)}
    tables = {k: v for k, v in node.items() if isinstance(v, Mapping)}
    if prefix and scalars:
        out += ["", f"[{prefix}]"]
    for key in sorted(scalars):
        out.append(f"{key} = {_scalar(scalars[key])}")
    for key in sorted(tables):
        _emit(f"{prefix}.{key}" if prefix else key, tables[key], out)


HEADER = """# Sizes of the heads-up decision benchmark (contracts BC4 and BC11), written by
# `python -m pokerlm.benchhu sizes` from the pilot (seeds 70000-70999), BEFORE any read of the reference on the follow-up.
# n = min(cap, n_required) with a floor of 500; `underpowered` = n < n_required, `mde` = the MDE actually reached
# (BB/100, alpha 0.025, power 0.80). `primary_final` is the lifted ceiling of the primary cells of the FINAL candidates
# only (seeds 200000+i at the follow-up, 400000+i at the test, at most 130000 pairs). `hours.H` is in wall-clock hours.
# The binding proxy of a cell is the one with the largest sd_d; `proxies_at_zero` lists the proxies whose pair
# differences are all 0.0 against the reference (they cannot bind, and measure nothing in that cell)."""


def render(doc: Mapping) -> str:
    lines: List[str] = [HEADER, "version = 1"]
    _emit("", doc, lines)
    return "\n".join(lines).replace("\n\n\n", "\n\n") + "\n"


def main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m pokerlm.benchhu sizes")
    ap.add_argument("--journals", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "bench-hu-v1" / "sizes.toml")
    args = ap.parse_args(list(argv)[1:])
    text = render(build(args.journals))
    args.out.write_text(text, encoding="utf-8")
    print(f"written {args.out}")
    return 0


__all__ = ["build", "main", "render", "roots_count"]
