"""Report of the decision: a pure function of the decision and of the metadata.

No torch, no clock, no I/O: the same inputs give the same text, to the byte, whatever the
order of the mappings. Floats are printed with four decimals. Every verdict other than
`E_wins` is written as a negative answer to the question of the experiment.
"""

from __future__ import annotations

from typing import Mapping, Optional

NEGATIVE = ("both_fail", "E_fails", "F_wins", "indistinguishable")

MEANING = {
    "E_wins": "the edit passes and fine-tuning does not, or the edit is significantly ahead of it",
    "F_wins": "both pass and fine-tuning is significantly ahead of the edit",
    "indistinguishable": "both pass and the paired difference is not significant",
    "E_fails": "the edit does not pass and fine-tuning does",
    "both_fail": "neither arm passes",
}


def _f(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def render(decision: Mapping, meta: Mapping) -> str:
    verdict = decision["verdict"]
    lines = ["# Direct weight editing against targeted fine-tuning: decision", ""]
    lines.append(f"Verdict: **{verdict}** ({MEANING.get(verdict, 'unknown verdict')}).")
    if verdict in NEGATIVE:
        lines.append("This is a negative answer to the question 'does editing the weights beat fine-tuning': "
                     "it is published as such.")
    else:
        lines.append("This is the only positive outcome of the pre-registered rule.")
    mde = decision.get("mde")
    lines += ["", f"Minimum detectable difference of the paired comparison C3 (80% power, two-sided): {_f(mde)}.", ""]

    lines += ["## Primary tests (Holm over three)", "", "| test | estimate | p | adjusted p | significant |", "|---|---|---|---|---|"]
    for name in sorted(decision["primaries"]):
        c = decision["primaries"][name]
        lines.append(f"| {name} | {_f(c['estimate'])} | {_f(c['p'])} | {_f(c['p_adj'])} | {'yes' if c['significant'] else 'no'} |")

    lines += ["", "## Vetoes (non-inferiority, Holm over eight)", "",
              "| arm | guard | degradation | margin | p | adjusted p | veto |", "|---|---|---|---|---|---|---|"]
    for arm in sorted(decision["vetoes"]):
        for guard in sorted(decision["vetoes"][arm]):
            v = decision["vetoes"][arm][guard]
            lines.append(f"| {arm} | {guard} | {_f(v['d'])} | {_f(v['margin'])} | {_f(v['p'])} | {_f(v['p_adj'])} | "
                         f"{'raised' if v['raised'] else 'no'} |")

    arms = meta.get("arms", {})
    if arms:
        lines += ["", "## Consumption", "", "| arm | FLOPs | wall seconds |", "|---|---|---|"]
        for arm in sorted(arms):
            a = arms[arm]
            lines.append(f"| {arm} | {int(a['flops'])} | {_f(float(a['wall_seconds']))} |")

    lines += ["", "## Limits", "",
              "The oracle is the equity of the hand against a random hand, preflop: it is not a solver. "
              "Labels are conservative (fold only when the hand is priced out even against a random hand).", "",
              "## Seals", "",
              f"* pre-registration SHA-256: {meta['preregistration_sha256']}",
              f"* sealed test set SHA-256: {meta['e_sha256']}", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    import argparse
    import json
    import sys

    ap = argparse.ArgumentParser(description="Render the report of a decision from two JSON files.")
    ap.add_argument("--decision", required=True, help="the output of decide, as JSON")
    ap.add_argument("--meta", required=True, help="preregistration_sha256, e_sha256 and arms, as JSON")
    args = ap.parse_args(argv)
    with open(args.decision, encoding="utf-8") as fh:
        decision = json.load(fh)
    with open(args.meta, encoding="utf-8") as fh:
        meta = json.load(fh)
    sys.stdout.write(render(decision, meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
