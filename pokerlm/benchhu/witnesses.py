"""`python -m pokerlm.benchhu witnesses`: the report of the witnesses of the pilot (contract BC12).

Reads the PILOT cells (`pairs.tsv`), the doses of `protocol.toml`, `pilot/fold-more-situations.json`, and evaluates the
reference and the biased reference on the diagnostic lot `D` (`lots.diag_verdict`, the reading rule of BC5). Writes
`pilot/witnesses.json` and `pilot/WITNESSES.md`; nothing is played but control (a) (20 pairs on 70000-70019).

- the null witness is read twice, both verdicts reported: the rule AS TAGGED (`duels.accept_null`, BC12, the cells pooled as
  if independent) and, as a declared secondary reading, Amendment 1 of 2026-12-10 (`duels.accept_null_paired`, the pooled
  effect is the per-seed mean of the cells, which share their seeds); the four opponents and the duel of control (b);
  a verdict is reported, never massaged;
- the temperatures 0.7 and 0.9 give the noise floor of a difference (SE per cell and for the duel against the reference);
- the fold-more witness: the gains against every opponent (the primary ones first), the pair differences that are not 0,
  and the reading of `D` at each dose (does `premium_regression` fire?). A dose whose reading of `D` stays silent and whose
  gains are all 0.0 is a witness the benchmark cannot hear: that is written down, not repaired (the doses are fixed by the
  protocol tag).
"""

from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path
from typing import Sequence

from pokerlm.benchhu import bots, diag, duels, lots, paired, witness
from pokerlm.league.report import compute_stat

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = REPO_ROOT / "data" / "bench-hu-v1" / "pilot"
CONTROL_A_SEEDS = tuple(range(70000, 70020))
ORDER = (*paired.PRIMARY_CELLS, "bluff-lo", "bluff-hi")


def _cell(journals: Path, proxy: str, bot: str) -> dict:
    ref = paired.read_pairs_tsv(journals / f"vs-pilot-reference-{bot}" / "pairs.tsv")
    cand = paired.read_pairs_tsv(journals / f"vs-pilot-{proxy}-{bot}" / "pairs.tsv")
    seeds = sorted(set(ref) & set(cand))
    result = paired.paired_from_maps({s: cand[s] for s in seeds}, {s: ref[s] for s in seeds})
    row = paired.cell_row(bot, result)
    row["nonzero_pairs"] = sum(1 for x in result.d if x != 0.0)
    row["primary"] = bot in paired.PRIMARY_CELLS
    return row


def _duel_cell(journals: Path, name: str) -> dict:
    scores = list(paired.read_pairs_tsv(journals / "duels" / f"pilot-{name}" / "pairs.tsv").values())
    stat = compute_stat(scores, alpha=paired.MDE_ALPHA)
    return {"cell": name, "gain": stat.bb_per_100, "se": stat.se, "ci_low": stat.ci_low, "ci_high": stat.ci_high,
            "n_pairs": len(scores), "nonzero_pairs": sum(1 for x in scores if x != 0.0)}


def d_lot_reading(model, deltas: Sequence[float], n_boot: int) -> dict:
    """`lots.diag_verdict` of the reference against the reference biased by each dose, on the follow-up histories of `D`."""
    from pokerlm.weightedit import oracle

    histories = lots.D_HISTORIES["follow"]
    roots = lots.preflop_roots(histories)
    probs = diag.preflop_root_probs(model, roots, histories)
    equity = oracle.load_table()
    out = {}
    for name, delta in (("delta1", deltas[0]), ("delta2", deltas[1])):
        rows = []
        for root, p in zip(roots, probs):
            hand = lots.canonical_hand_of(*root["cards"])
            biased = witness.apply_fold_bias(p, delta, street="PREFLOP", facing_raise_bb=root["raise_to"])
            required = oracle.required_equity(root["raise_to"], 1.0)
            rows.append({
                "stratum": root["stratum"], "cluster": root["cluster"],
                "oracle": "fold" if equity[hand] < required else "continue",
                "p_fold_ref": p["f"], "p_fold_cand": biased["f"],
            })
        verdict = lots.diag_verdict(rows, n_boot=n_boot)
        out[name] = {
            "delta": delta, "flags": verdict.flags, "global_ref": verdict.global_ref, "global_cand": verdict.global_cand,
            "strata": {k: dict(v) for k, v in sorted(verdict.strata.items())},
        }
    return out


def null_cell_pairs(journals: Path) -> dict:
    """`{cell: {seed: pair}}` of the null witness: candidate minus reference for the four opponents (on the seeds both
    have), the pair scores of the duel of control (b)."""
    cells = {}
    for bot in ORDER:
        ref = paired.read_pairs_tsv(journals / f"vs-pilot-reference-{bot}" / "pairs.tsv")
        cand = paired.read_pairs_tsv(journals / f"vs-pilot-null-{bot}" / "pairs.tsv")
        cells[bot] = {s: cand[s] - ref[s] for s in sorted(set(ref) & set(cand))}
    cells["duel-b"] = paired.read_pairs_tsv(journals / "duels" / "pilot-control-b" / "pairs.tsv")
    return cells


def null_correlation(cells: dict) -> dict:
    """The cells of the null witness all play the same 1000 seeds, so they are not independent: the correlation of their
    pair differences (the reason of Amendment 1)."""
    import numpy as np

    names = list(cells)
    seeds = sorted(set.intersection(*(set(v) for v in cells.values())))
    corr = np.corrcoef(np.array([[cells[n][s] for s in seeds] for n in names]))
    return {
        "cells": names, "pearson": [[float(x) for x in row] for row in corr],
        "mean_off_diagonal": float((corr.sum() - len(names)) / (len(names) * (len(names) - 1))),
    }


def build(journals: Path, model, deltas: Sequence[float], n_boot: int) -> dict:
    situations = json.loads((PILOT_DIR / "fold-more-situations.json").read_text(encoding="utf-8"))
    null_cells = [_cell(journals, "null", bot) for bot in ORDER]
    duel_b = _duel_cell(journals, "control-b")
    verdict = duels.accept_null([(c["gain"], c["se"]) for c in null_cells] + [(duel_b["gain"], duel_b["se"])])
    pairs = null_cell_pairs(journals)
    amended = duels.accept_null_paired(pairs)
    opponents_only = duels.accept_null_paired({k: v for k, v in pairs.items() if k != "duel-b"})
    control = duels.control_a(witness.make_reference(model), witness.make_reference(model), CONTROL_A_SEEDS)
    fold = {name: [_cell(journals, name, bot) for bot in ORDER] for name in ("fold-more-1", "fold-more-2")}
    return {
        "version": 1, "command": "python -m pokerlm.benchhu witnesses", "deltas": list(deltas), "n_boot": n_boot,
        "control_a": {"seeds": [CONTROL_A_SEEDS[0], CONTROL_A_SEEDS[-1]], "pairs": len(control.pair_scores),
                      "logs_identical": control.logs_identical, "every_pair_exactly_zero": control.exact_zero,
                      "aborted": control.aborted, "ok": control.ok, "pair_scores": control.pair_scores},
        "null": {"cells": null_cells, "duel_control_b": duel_b,
                 "tagged_rule": {"rule": "duels.accept_null (BC12 as tagged), k = 5 cells, the cells pooled as if independent",
                                 "accepted": verdict.accepted, "threshold": verdict.threshold, "z": verdict.z_values,
                                 "pooled_z": verdict.pooled_z, "cells_ok": verdict.cells_ok, "pooled_ok": verdict.pooled_ok},
                 "amendment_1": {"rule": "duels.accept_null_paired (Amendment 1, 2026-12-10, secondary reading), k = 5 cells, "
                                         "pooled = compute_stat of the per-seed mean of the cells",
                                 "accepted": amended.accepted, "threshold": amended.threshold,
                                 "pooled_threshold": amended.pooled_threshold,
                                 "cells": [{"cell": n, "gain": g, "se": se, "z": z} for n, g, se, z in amended.cells],
                                 "cells_ok": amended.cells_ok, "pooled_gain": amended.pooled_gain,
                                 "pooled_se": amended.pooled_se, "pooled_z": amended.pooled_z,
                                 "pooled_ok": amended.pooled_ok, "n_seeds": amended.n_seeds,
                                 "n_excluded_seeds": amended.n_excluded,
                                 "opponents_only": {"pooled_gain": opponents_only.pooled_gain,
                                                    "pooled_se": opponents_only.pooled_se,
                                                    "pooled_z": opponents_only.pooled_z,
                                                    "n_seeds": opponents_only.n_seeds}},
                 "correlation": null_correlation(pairs)},
        "noise_floor": {name: {"cells": [_cell(journals, name, bot) for bot in ORDER],
                               "duel_against_reference": _duel_cell(journals, "ref-t09") if name == "t09" else None}
                        for name in ("t07", "t09")},
        "fold_more": {"cells": fold,
                      "duels": {n: _duel_cell(journals, n) for n in ("ref-fold-more-1", "ref-fold-more-2")},
                      "d_lot": d_lot_reading(model, deltas, n_boot),
                      "situations": {"deltas": situations["deltas"], "duels": situations["duels"]}},
    }


def _f(x, d=2) -> str:
    return "n/a" if x is None else f"{x:.{d}f}"


def render_md(doc: dict) -> str:
    n, fm = doc["null"], doc["fold_more"]
    t, a = n["tagged_rule"], n["amendment_1"]
    out = [
        "# Witnesses of the pilot (contract BC12)", "",
        "Generated by `python -m pokerlm.benchhu witnesses` from the pilot cells (`pairs.tsv`), `protocol.toml` and "
        "`fold-more-situations.json`; every figure is read from `witnesses.json`. Gains are BB/100 of the candidate minus the "
        "reference, paired by seed.", "",
        "## Control (a)", "",
        f"- {doc['control_a']['pairs']} pairs on {doc['control_a']['seeds'][0]}-{doc['control_a']['seeds'][1]}: logs identical "
        f"**{doc['control_a']['logs_identical']}**, every pair exactly 0.0 **{doc['control_a']['every_pair_exactly_zero']}**, "
        f"aborted {doc['control_a']['aborted']}: ok **{doc['control_a']['ok']}**", "",
        "## Null witness (reference with another draw stream)", "",
        "| cell | gain | SE | pairs | pairs differing |", "|---|---|---|---|---|",
    ]
    for c in n["cells"]:
        out.append(f"| {c['cell']} | {_f(c['gain'])} | {_f(c['se'])} | {c['n_pairs']} | {c['nonzero_pairs']} |")
    b = n["duel_control_b"]
    out += [f"| duel (b) | {_f(b['gain'])} | {_f(b['se'])} | {b['n_pairs']} | {b['nonzero_pairs']} |", "",
            f"**Rule as tagged** (BC12, `accept_null`; the verdict of the tag, kept as measured): all |z| <= "
            f"{_f(t['threshold'], 3)} (z = {', '.join(_f(z, 2) for z in t['z'])}), pooled z {_f(t['pooled_z'], 2)} -> cells "
            f"{t['cells_ok']}, pooled {t['pooled_ok']}: **accepted = {t['accepted']}**.", "",
            f"The five cells play the same 1000 seeds and are not independent (mean correlation of their pair differences "
            f"{_f(n['correlation']['mean_off_diagonal'], 2)}); the tagged pooled z treats them as independent. "
            "[Amendment 1](../AMENDMENT-1.md) (2026-12-10, decided before any read of the follow-up) pools the per-seed mean of "
            "the cells instead (`compute_stat`); it is a **secondary reading**, declared as such, and does not replace the "
            "verdict above.", "",
            f"**Amendment 1** (`accept_null_paired`): every cell |z| <= {_f(a['threshold'], 3)} "
            f"(z = {', '.join(_f(c['z'], 2) for c in a['cells'])}) -> cells {a['cells_ok']}; pooled over {a['n_seeds']} seeds "
            f"({a['n_excluded_seeds']} excluded): gain {_f(a['pooled_gain'])} BB/100, SE {_f(a['pooled_se'])}, z "
            f"{_f(a['pooled_z'], 2)} against {_f(a['pooled_threshold'], 3)} -> pooled {a['pooled_ok']}: "
            f"**accepted = {a['accepted']}**.", "",
            f"Without duel (b), the four opponents alone: gain {_f(a['opponents_only']['pooled_gain'])} BB/100, SE "
            f"{_f(a['opponents_only']['pooled_se'])}, z {_f(a['opponents_only']['pooled_z'], 2)}.", "",
            "## Noise floor (T = 0.7 and T = 0.9)", "", "| candidate | cell | gain | SE | pairs differing |", "|---|---|---|---|---|"]
    for name, block in doc["noise_floor"].items():
        for c in block["cells"]:
            out.append(f"| {name} | {c['cell']} | {_f(c['gain'])} | {_f(c['se'])} | {c['nonzero_pairs']} |")
        if block["duel_against_reference"]:
            d = block["duel_against_reference"]
            out.append(f"| {name} | duel against the reference | {_f(d['gain'])} | {_f(d['se'])} | {d['nonzero_pairs']} |")
    out += ["", "## Fold-more", "",
            f"Doses fixed by the protocol: delta1 = {doc['deltas'][0]}, delta2 = {doc['deltas'][1]}.", "",
            "| dose | cell | gain | 95 % CI | SE | primary | pairs differing |", "|---|---|---|---|---|---|---|"]
    for name, cells in fm["cells"].items():
        for c in cells:
            out.append(f"| {name} | {c['cell']} | {_f(c['gain'])} | [{_f(c['ci_low'])}, {_f(c['ci_high'])}] | {_f(c['se'])} | "
                       f"{'yes' if c['primary'] else 'no'} | {c['nonzero_pairs']} |")
    for name, d in fm["duels"].items():
        out.append(f"| {name} | duel against the reference | {_f(d['gain'])} | [{_f(d['ci_low'])}, {_f(d['ci_high'])}] | {_f(d['se'])} | no | {d['nonzero_pairs']} |")
    out += ["", "### Reading of the diagnostic lot D (premium non-inferiority)", "",
            "| dose | flags | premium delta_continue | premium CI low | middle delta_continue | weak delta_continue |", "|---|---|---|---|---|---|"]
    for name, r in fm["d_lot"].items():
        s = r["strata"]
        out.append(f"| {name} = {r['delta']} | {', '.join(r['flags']) or 'none'} | {_f(s['premium']['delta_continue'], 4)} | "
                   f"{_f(s['premium']['ci_low'], 4)} | {_f(s['middle']['delta_continue'], 4)} | {_f(s['weak']['delta_continue'], 4)} |")
    sit = fm["situations"]["duels"]
    out += ["", "### How often the situation arises", "",
            "The situation is a preflop raise above 30 BB in total faced by the seat (fold legal). See `fold-more-situations.json`.", "",
            "| duel against the reference | situations faced by the fold-more seat | by the reference seat | draws the dose changed | pairs differing |", "|---|---|---|---|---|"]
    for name, r in sit.items():
        out.append(f"| {name} | {r['fold_more_seat']['faced']} | {r['reference_seat']['faced']} | {r['fold_more_seat']['changed']} | {r['nonzero_pairs']} |")
    out.append("")
    return "\n".join(out)


def main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m pokerlm.benchhu witnesses")
    ap.add_argument("--journals", type=Path, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--checkpoint-sha256", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-dir", type=Path, default=PILOT_DIR)
    args = ap.parse_args(list(argv)[1:])
    model = diag.load_reference_model(args.checkpoint, args.checkpoint_sha256, args.threads)
    written = tomllib.loads((REPO_ROOT / "data" / "bench-hu-v1" / "protocol.toml").read_text(encoding="utf-8"))["witnesses"]
    deltas = (float(written["delta1"]), float(written["delta2"]))
    doc = build(args.journals, model, deltas, args.n_boot)
    diag.write_json(args.out_dir / "witnesses.json", doc)
    (args.out_dir / "WITNESSES.md").write_text(render_md(doc), encoding="utf-8")
    print(f"written {args.out_dir / 'witnesses.json'} and WITNESSES.md")
    return 0


__all__ = ["build", "d_lot_reading", "main", "render_md"]
