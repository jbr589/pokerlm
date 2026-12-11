"""The bench of the solver: 20 trees of Tr beyond the last tier, strategies thrown away.

Measures, per tree, the wall seconds of the whole pipeline (ranges, solve, adaptation, items), the size of the
JSON dump, the peak resident memory (solver and adapter), the peak disk and the exploitability and iterations
at the last checkpoint. The bench trees are the UNFILTERED ranks 10000-10019 of Tr (AMENDMENT-3): disjoint from T, from V and from
the filtered tiers of 1,000 and 3,000 trees; the filtered tier of 10,000 trees (outside the 36 h ceiling)
would contain 19 of them. They served resource measurement only. `bench.json` holds measures only: no
strategy, no target.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from . import generate as gen

GB = 1e9


def run_bench(ctx: gen.Context, trees: Sequence[Tuple[str, str]], *, log: Callable[[str], None] = print) -> Dict:
    """Solves `trees` one at a time, keeps only the measures. Returns the content of `bench.json`."""
    measures: List[dict] = []
    for cls, line in trees:
        scratch = Path(ctx.work) / "bench" / gen.tree_stem(cls, line)
        if scratch.exists():
            shutil.rmtree(scratch)
        try:
            _, m = gen.tree_record(ctx, cls, line, "Tr", scratch)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        measures.append(m)
        log(f"{m['tree']}: {m['seconds']:.1f} s, dump {m['dump_bytes'] / 1e6:.0f} MB, solver RSS {m['solver_rss_kb'] / 1e6:.2f} GB")
    return summarise(measures, ctx)


def summarise(measures: Sequence[dict], ctx: gen.Context) -> Dict:
    seconds = [m["seconds"] for m in measures]
    return {
        "trees": [m["tree"] for m in measures],
        "seconds_per_tree": seconds,
        "solve_seconds": [m["solve_seconds"] for m in measures],
        "seconds_p50": float(np.percentile(seconds, 50)),
        "seconds_p90": float(np.percentile(seconds, 90)),
        "dump_gb": max(m["dump_bytes"] for m in measures) / GB,
        "rss_gb": max(max(m["solver_rss_kb"], m["adapter_rss_kb"]) for m in measures) * 1024 / GB,
        "peak_disk_gb": max(m["peak_disk_bytes"] for m in measures) / GB,
        "exploitability_pct": [m["exploitability_pct"] for m in measures],
        "last_check_iteration": [m["last_check_iteration"] for m in measures],
        "converged": [m["converged"] for m in measures],
        "range_sizes": [m["range_sizes"] for m in measures],
        "threads": ctx.threads,
        "params": ctx.params.as_dict(),
        "solver_binary_sha256": ctx.binary_sha256,
    }
