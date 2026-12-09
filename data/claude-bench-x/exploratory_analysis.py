"""Exploratory analysis of the extension of the Claude bench (see PRE-REGISTERED.md).

Usage, from the repository root (no network, no key, no checkpoint, no torch):

    python3 data/claude-bench-x/exploratory_analysis.py \\
        --original data/claude-bench --extension data/claude-bench-x \\
        --ledger data/claude-bench-x/ledger.jsonl

It prints, deterministically, for the one cell of the extension (`claude-opus-4-8`
against pokerlm):

- X1: the BB/100 of the extension cell alone;
- X2: the exploratory aggregate of the original cell and the extension cell pooled.

Both use the statistics of `pokerlm.league.report` unchanged (pair score, last line per
key, exclusion of `aborted` seeds, bootstrap with the module's fixed resamples and seed,
p, SE, MDE). Neither is a primary result, and neither is added to the Holm family of the
original campaign. Before pooling, the script checks that the seeds of the two cells are
disjoint and lie in the ranges of their configurations, and that every `meta.json` of both
cells records the same checkpoint, prompt, `max_tokens` and pokerlm temperature; it exits
with code 2 otherwise.
"""

import argparse
import glob
import json
import os
import sys
import tomllib
from pathlib import Path

# The package of THIS repository, never another installed copy.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pokerlm.league.report import (  # noqa: E402
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    POKERLM,
    compute_stat,
    load_cells,
)

MODEL = "claude-opus-4-8"
#: `meta.json` fields that must be identical across every fragment of both cells.
SAME_FIELDS = ("checkpoint_sha256", "prompt_sha256", "prompt_label", "max_tokens", "pokerlm_temperature",
               "model", "opponent")


def _fail(message):
    print(f"exploratory_analysis: {message}", file=sys.stderr)
    sys.exit(2)


def _campaign(directory):
    with open(os.path.join(directory, "campaign.toml"), "rb") as handle:
        cfg = tomllib.load(handle)
    campaign = cfg["campaign"]
    return campaign["seed_base"], campaign["pairs"], cfg["analysis"]["alpha"]


def _metas(directory):
    paths = sorted(glob.glob(os.path.join(directory, f"vs-{POKERLM}", f"*-{MODEL}.meta.json")))
    if not paths:
        _fail(f"no meta.json of {MODEL} vs {POKERLM} under {directory}")
    metas = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            metas.append(json.load(handle))
    return metas


def _num(value, signed=False):
    if value is None:
        return "n/a"
    text = f"{value:+.2f}" if signed else f"{value:.2f}"
    return "+0.00" if signed and float(text) == 0.0 else text


def _row(label, description, stat, excluded, unscored):
    ci = "n/a" if stat.ci_low is None else f"[{_num(stat.ci_low, True)}, {_num(stat.ci_high, True)}]"
    p = "n/a" if stat.p is None else f"{stat.p:.4f}"
    std_err = getattr(stat, "se")  # standard error of the BB/100
    mde, verdict = stat.mde, stat.verdict
    return (f"| {label} | {description} | {stat.n_pairs} | {excluded} | {unscored} | {_num(stat.bb_per_100, True)} | "
            f"{ci} | {p} | {_num(std_err)} | {_num(mde)} | {verdict} |")


def _ledger_settled(path):
    total, reserves, settles = 0.0, set(), set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("kind") == "settle":
                total += float(row["usd"])
                settles.add(row["pair_key"])
            elif row.get("kind") == "reserve":
                reserves.add(row["pair_key"])
    return total, len(settles), len(reserves - settles)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--original", default="data/claude-bench")
    parser.add_argument("--extension", default="data/claude-bench-x")
    parser.add_argument("--ledger", default=None, help="ledger of the extension (settled spend)")
    args = parser.parse_args(argv)

    base_o, pairs_o, _alpha_o = _campaign(args.original)
    base_x, pairs_x, alpha = _campaign(args.extension)
    range_o, range_x = set(range(base_o, base_o + pairs_o)), set(range(base_x, base_x + pairs_x))
    if range_o & range_x:
        _fail("the seed ranges of the two configurations overlap")

    cells_o, _ = load_cells(args.original)
    cells_x, skipped_x = load_cells(args.extension)
    cell_o, cell_x = cells_o.get((MODEL, POKERLM)), cells_x.get((MODEL, POKERLM))
    if cell_o is None or cell_x is None:
        _fail(f"missing cell {MODEL} vs {POKERLM} in {args.original if cell_o is None else args.extension}")
    other = sorted(f"{p} vs {o}" for (p, o) in cells_x if (p, o) != (MODEL, POKERLM))
    if other:
        _fail(f"the extension holds other cells than the registered one: {other}")
    if not cell_o.seen_seeds <= range_o or not cell_x.seen_seeds <= range_x:
        _fail("a cell holds seeds outside the range of its configuration")
    if cell_o.seen_seeds & cell_x.seen_seeds:
        _fail("the two cells share seeds")

    metas = _metas(args.original) + _metas(args.extension)
    for field_name in SAME_FIELDS:
        values = sorted({json.dumps(m.get(field_name), sort_keys=True) for m in metas})
        if len(values) != 1:
            _fail(f"meta.json field {field_name!r} differs between fragments: {values}")

    stat_x = compute_stat(cell_x.pair_scores(), alpha=alpha)
    pooled = cell_o.pair_scores() + cell_x.pair_scores()  # original seeds first, then the extension's
    stat_xx = compute_stat(pooled, alpha=alpha)
    stat_o = compute_stat(cell_o.pair_scores(), alpha=alpha)

    metas_x = _metas(args.extension)
    out = [
        "Claude bench - exploratory extension (not a primary result; see PRE-REGISTERED.md)",
        "",
        f"Cell: {MODEL} vs {POKERLM}. Bootstrap over pairs ({BOOTSTRAP_RESAMPLES} resamples, fixed seed "
        f"{BOOTSTRAP_SEED}), 95% CI, two-sided bootstrap p, MDE at alpha {alpha:g} with 80% power. No multiplicity "
        "correction.",
        f"Seeds planned: original {base_o}-{base_o + pairs_o - 1} ({pairs_o}), "
        f"extension {base_x}-{base_x + pairs_x - 1} ({pairs_x}).",
        "Same across every meta.json of both cells: " + ", ".join(
            f"{f}={metas[0].get(f)}" for f in SAME_FIELDS),
        "",
        "| Id | Analysis | Pairs | Excluded (aborted) | Unscored | BB/100 | 95% CI | p | SE | MDE | Verdict vs 0 |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|",
        _row("C1 (original, unchanged)", f"original cell alone, seeds {base_o}-{base_o + pairs_o - 1}", stat_o,
             len(cell_o.aborted_seeds), cell_o.unscored),
        _row("X1", "extension cell alone", stat_x, len(cell_x.aborted_seeds), cell_x.unscored),
        _row("X2", "exploratory aggregate, original + extension pooled", stat_xx,
             len(cell_o.aborted_seeds) + len(cell_x.aborted_seeds), cell_o.unscored + cell_x.unscored),
        "",
        "Extension fragments (meta.json):",
    ]
    for meta in metas_x:
        out.append(f"- {meta['run_id']}: seeds {meta['seed_base']}+{meta['pairs_planned']}, pairs_ok "
                   f"{meta['pairs_ok']}, stop_reason {meta['stop_reason']}, cost_usd {meta['cost_usd']:.6f}, "
                   f"calls {meta['calls']}, off_format {meta['off_format_calls']}, error_calls {meta['error_calls']}, "
                   f"rate_limit_429 {meta['rate_limit_429']}, aborted_lines {meta['aborted_lines']}, "
                   f"returned_models {meta['returned_models']}")
    off_rate = f"{100.0 * cell_x.off_format_calls / cell_x.answered_calls:.1f}%" if cell_x.answered_calls else "n/a"
    out += [
        "",
        f"Extension cell: {cell_x.n_calls} calls, off-format {off_rate}, fallback {cell_x.fallback_calls}, "
        f"aborted lines {cell_x.aborted_lines}, journal cost {cell_x.cost_usd:.6f} USD, "
        f"sum of call latencies {cell_x.latency_total_s / 60.0:.1f} min.",
        f"Sum of meta.json cost_usd: {sum(m['cost_usd'] for m in metas_x):.6f} USD.",
    ]
    if args.ledger:
        total, n_settled, open_reserves = _ledger_settled(args.ledger)
        out.append(f"Ledger: {total:.6f} USD settled over {n_settled} pair(s), {open_reserves} open reservation(s).")
    if skipped_x:
        out += ["", "Lines set aside in the extension:"] + [f"- {r}: {c}" for r, c in sorted(skipped_x.items())]
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
