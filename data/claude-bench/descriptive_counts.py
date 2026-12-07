"""Descriptive counts behind `RESULTS.md` (stdlib only, no network, no torch).

Usage, from the repository root:

    python3 data/claude-bench/descriptive_counts.py data/claude-bench \\
        --ledger data/claude-bench/ledger.jsonl --august data/token-maxing/league
    python3 data/claude-bench/descriptive_counts.py data/claude-bench/pilot

It reads the journals `<dir>/vs-<opponent>/*.jsonl` and prints, deterministically:

1. per (model, opponent) cell: calls, outcomes, stop reasons, content block types, model ids
   returned by the API, mean tokens per call, longest raw answer, retries, fallbacks and the cost recorded in the journal;
2. against `always-fold`: the first decision of the model (its only decision) and the
   distribution of pair scores;
3. with `--ledger <file>`: the spend recorded by the ledger of the campaign (settled spend);
4. with `--august <dir>`: the free controls played again for this campaign against the ones
   recorded in August, key by key.

It computes no statistic: the matrix, the confidence intervals and the pre-registered
comparisons come from `python -m pokerlm league --report <dir> --matrix --config <campaign.toml>`.
"""

import glob
import json
import os
import sys
from collections import Counter, defaultdict


def _rows(path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _fmt(counter):
    return ", ".join(f"{key}={counter[key]}" for key in sorted(counter, key=str))


def cells(directory):
    paths = sorted(glob.glob(os.path.join(directory, "vs-*", "*.jsonl")))
    stats = defaultdict(lambda: defaultdict(Counter))
    totals = defaultdict(lambda: Counter())
    costs = Counter()
    longest = defaultdict(int)
    first = defaultdict(Counter)
    pair = defaultdict(dict)
    for path in paths:
        opponent = os.path.basename(os.path.dirname(path))[len("vs-"):]
        for row in _rows(path):
            if "calls" not in row:
                continue  # a free control: no model call
            key = (row["model"], opponent)
            totals[key]["journal lines"] += 1
            costs[key] += row["cost_usd"]
            totals[key]["retries"] += row["retry_count"]
            totals[key]["fallback decisions"] += row["fallback_count"]
            for call in row["calls"]:
                totals[key]["calls"] += 1
                totals[key]["input tokens"] += call["usage"]["input_tokens"]
                totals[key]["output tokens"] += call["usage"]["output_tokens"]
                stats[key]["outcome"][call["outcome"]] += 1
                stats[key]["stop reason"][call["stop_reason"]] += 1
                stats[key]["block types"]["+".join(call["block_types"])] += 1
                stats[key]["returned model"][call["model"]] += 1
                longest[key] = max(longest[key], len(call["raw_text"]))
            if opponent == "always-fold":
                if row["orientation"] == "direct":
                    token = row["actions"][0][1]
                    kind = "fold" if token == "f" else "call" if token == "c" else "raise" if token[0] in "rba" else token
                    first[key][kind] += 1
                pair[key].setdefault(row["seed"], {})[row["orientation"]] = (
                    row["net_bb_llm_seat0"] if row["orientation"] == "direct" else row["net_bb_llm_seat1"]
                )
    return stats, totals, longest, first, pair, costs


def print_cells(directory):
    stats, totals, longest, first, pair, costs = cells(directory)
    print("## Per cell (journal lines of every fragment)")
    for key in sorted(totals):
        model, opponent = key
        count = totals[key]
        calls = count["calls"]
        print(f"- {model} vs {opponent}: {count['journal lines']} lines, {calls} calls")
        print(f"  outcome: {_fmt(stats[key]['outcome'])}; stop reason: {_fmt(stats[key]['stop reason'])}")
        print(f"  content blocks: {_fmt(stats[key]['block types'])}; returned model: {_fmt(stats[key]['returned model'])}")
        print(f"  mean tokens per call: input {count['input tokens'] / calls:.1f}, output {count['output tokens'] / calls:.2f}; "
              f"longest raw answer: {longest[key]} characters")
        print(f"  retries: {count['retries']}; decisions played by the fallback: {count['fallback decisions']}; "
              f"journal cost {costs[key]:.6f} USD")
    print(f"- all cells: journal cost {sum(costs[key] for key in sorted(costs)):.6f} USD")
    if not first:
        return
    print()
    print("## Against always-fold: the model's only decision (small blind, first to act)")
    for key in sorted(first):
        total = sum(first[key].values())
        scores = Counter(round(sum(sides.values()), 1) for sides in pair[key].values() if len(sides) == 2)
        print(f"- {key[0]}: {total} deals; first action {_fmt(first[key])}; "
              f"fold rate {first[key]['fold'] / total * 100:.1f} %; pair scores {_fmt(scores)}")


def print_ledger(path):
    print()
    print("## Ledger (append-only; settled spend = sum of the `settle` lines)")
    settled = Counter()
    for row in _rows(path):
        if row["kind"] == "settle":
            settled[row["cell"]] += row["usd"]
    lines = sum(1 for _ in _rows(path))
    total = 0.0
    for cell in sorted(settled):
        print(f"- {cell}: settled {settled[cell]:.6f} USD")
        total += settled[cell]
    print(f"- all cells: settled {total:.6f} USD over {lines} ledger lines")


def print_august(directory, august):
    print()
    print("## Free controls played again vs the ones recorded in August (net BB, both seats, key by key)")
    for control in ("always-fold", "random-legal"):
        new_rows = {}
        for path in sorted(glob.glob(os.path.join(directory, "vs-*", f"claude-bench-witness-{control}.jsonl"))):
            for row in _rows(path):
                new_rows[row["idempotency_key"]] = (row["net_bb_llm_seat0"], row["net_bb_llm_seat1"])
        old_rows = {}
        for path in sorted(glob.glob(os.path.join(august, f"league-witness-{control}.jsonl"))):
            for row in _rows(path):
                old_rows[row["idempotency_key"]] = (row["net_bb_llm_seat0"], row["net_bb_llm_seat1"])
        common = sorted(set(new_rows) & set(old_rows))
        differing = sum(1 for key in common if new_rows[key] != old_rows[key])
        print(f"- {control}: {len(new_rows)} keys now, {len(old_rows)} in August, {len(common)} in common, {differing} differing")


def main(argv):
    usage = "usage: descriptive_counts.py [DIRECTORY] [--ledger FILE] [--august DIRECTORY]"
    ledger = None
    if "--ledger" in argv:
        position = argv.index("--ledger")
        if position + 1 >= len(argv):
            print(usage, file=sys.stderr)
            return 2
        ledger = argv[position + 1]
        argv = argv[:position] + argv[position + 2:]
    august = None
    if "--august" in argv:
        position = argv.index("--august")
        if position + 1 >= len(argv):
            print(usage, file=sys.stderr)
            return 2
        august = argv[position + 1]
        argv = argv[:position] + argv[position + 2:]
    directory = argv[0] if argv else os.path.dirname(os.path.abspath(__file__))
    print_cells(directory)
    if ledger is not None:
        print_ledger(ledger)
    if august is not None:
        print_august(directory, august)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
