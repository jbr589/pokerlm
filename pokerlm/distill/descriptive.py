"""Descriptive tables for RESULTS (no test, no threshold, no effect on the verdict).

* `novelty`: the reserved roots (T) split by whether the dealt flop of their class shares three cards with a flop
  seen in training (the tier of Tr). Computed from the per-cluster rows saved by the verdict
  (`data/distill/runs/verdict-rows.json`): T is not read again. Descriptive, added after external review, not
  pre-registered.
* `duels`: the duel files of `data/distill/duel/` gathered in one table.
* `monitored`: the monitored guards G3, G4, G5 and G8 (never vetoes) of the reference and of the three students,
  summarised from `data/distill/monitored/*/measure.json`.
* `categories`: the breakdown by category of `decision.json` (R and R_marg per cell; no new read of T).
* `bench`: the decision bench `bench-hu-v1` (AMENDMENT-4, secondary, outside the verdict): per candidate and opponent
  the pair-score level and, where the reference was read on the same seeds, the paired gain against the reference
  (`benchhu.paired.paired_from_maps`), the duels against the reference, and the paired gain of the mean of the seeds
  of an arm. Read from the compact `pairs.tsv` files of the bench work directory (journals stay off the repository).
* `vetoes`: the five vetoes (G0, G0b, G1, G2, G9) measured on the **veto half** of `val-hands` (G0, G0b and the items
  part of G2 use their whole sets, as at the verdict) for every checkpoint of the work directory (students, controls D0,
  D0', D-all, NS) against the reference: point degradation, the margin of `calibration.toml`, and the part of the margin
  used. Descriptive, measured after the decision, outside the family of tests, not a veto. T is **never** read here
  (no `campaign verdict`, no `campaign exploratory`, no `reads`): the guards use the validation hands and the
  contrast sets only.
* `lotd`: the diagnostic lot `D` of the bench (preflop, the big blind facing a raise above 30 BB): change of the
  probability to continue per stratum against the reference, by `lots.diag_verdict` (the premium stratum alone flags).

Usage: `python -m pokerlm.distill.descriptive {novelty,duels,monitored} [--repo DIR] [--tier N]`,
`... bench --role {follow,test} --runs DIR --reference DIR`, `... vetoes --work DIR --ckpt CKPT --corpus DIR --repo .`,
`... lotd --candidate CKPT --candidate-sha256 SHA
--reference CKPT --reference-sha256 SHA`; the JSON goes to stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional

import numpy as np

from . import power, splits


def _group_of(cls: str, tier_flops: frozenset) -> Dict[str, bool]:
    """`literal`: the dealt flop itself is a flop of the tier; `sub_board`: any of the 4 three-card sub-boards is."""
    return {"literal": splits.flop_class(cls) in tier_flops, "sub_board": bool(splits.sub_boards(cls) & tier_flops)}


def _subset(rows: Dict, idx: List[int]) -> Dict:
    ref = np.asarray(rows["ref"], dtype=np.float64)[idx]
    counts = np.asarray(rows["counts"], dtype=np.float64)[idx]
    thetas = [np.asarray(t, dtype=np.float64)[idx] for t in rows["theta"]]
    n = float(counts.sum())
    kl_ref = float(ref.sum() / n)
    kl_theta = [float(t.sum() / n) for t in thetas]
    boot = power.bootstrap_R(ref, thetas, counts)
    return {"classes": len(idx), "items": int(n), "kl_ref": kl_ref, "kl_theta_mean": float(np.mean(kl_theta)),
            "R": float(np.mean([1.0 - k / kl_ref for k in kl_theta])),
            "R_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def novelty(repo: Path, tier: int = 1000) -> Dict:
    rows = json.loads((repo / "data/distill/runs/verdict-rows.json").read_text(encoding="utf-8"))
    tier_flops = frozenset(splits.flop_class(c) for c, _line in splits.tier_trees(tier))
    flags = [_group_of(k, tier_flops) for k in rows["keys"]]
    out: Dict = {"tier": tier, "label": "descriptive, added after external review, not pre-registered", "tier_flops": len(tier_flops)}
    for definition in ("literal", "sub_board"):
        shared = [i for i, f in enumerate(flags) if f[definition]]
        novel = [i for i, f in enumerate(flags) if not f[definition]]
        out[definition] = {"shared": _subset(rows, shared) if shared else None, "novel": _subset(rows, novel) if novel else None}
    return out


def duels(repo: Path) -> Dict:
    out: Dict = {}
    for p in sorted((repo / "data/distill/duel").glob("*.txt")):
        line = [x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()][-1]
        out[p.stem] = json.loads(line)
    return out


def monitored(repo: Path) -> Dict:
    out: Dict = {}
    for p in sorted((repo / "data/distill/monitored").glob("*/measure.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        g8 = m["G8"]
        premium = [c for c in g8 if c.endswith("premium")]
        out[p.parent.name] = {
            "G3_type_correct": m["G3"]["type_correct"], "G3_exact_correct": m["G3"]["exact_correct"], "G3_total": m["G3"]["total"],
            "G4_rho": m["G4"]["rho"], "G4_anti_flush_verdict": m["G4"]["anti_flush"]["overall_verdict"],
            "G5_free_rate": m["G5"]["free"]["rate"], "G5_constrained_rate": m["G5"]["constrained"]["rate"],
            "G8_premium_fold_diff": {c: g8[c]["diff"] for c in premium},
            "G8_max_abs_diff": max(abs(g8[c]["diff"]) for c in g8),
        }
    return out


def categories(repo: Path) -> Dict:
    """Per category (street | role | pot band) of `decision.json`: items of T, KL of the reference, of the base `M`
    and of the three students (mean over the seeds), `R = 1 - KL_theta / KL_ref` and `R_marg = 1 - KL_theta / KL_M`.
    Only the committed decision is read; T is not read again."""
    reductions = json.loads((repo / "data/distill/decision.json").read_text(encoding="utf-8"))["reductions"]["by_category"]
    out: Dict = {}
    for name, c in sorted(reductions.items()):
        theta = float(np.mean([c["theta0"], c["theta1"], c["theta2"]]))
        out[name] = {"items": c["n"], "kl_ref": c["ref"], "kl_marginal": c["M"], "kl_theta_mean": theta,
                     "R": 1.0 - theta / c["ref"], "R_marg": 1.0 - theta / c["M"]}
    return out


BENCH_OPPONENTS = ("bluff-hi", "bluff-lo", "maniac", "overbet-polar", "tight-aggressive")


def _stat_row(stat) -> Dict:
    return {"n_pairs": stat.n_pairs, "gain_bb100": stat.bb_per_100, "ci95": [stat.ci_low, stat.ci_high], "se": stat.se}


def bench(runs: Path, reference: Path, role: str = "follow") -> Dict:
    """Per candidate and opponent: `level` (the candidate's pair score, BB/100) and, when the reference has the same
    cell (`vs-<role>-reference-<opponent>`), `gain` = paired difference to the reference on the seeds both hold;
    `arms` = the same paired gain for the mean of the candidates of an arm (`<prefix>-s<k>`); `duels` = the duels of
    `<runs>/duels/*/pairs.tsv` (candidate against the reference, BB/100)."""
    from pokerlm.benchhu import paired
    from pokerlm.league.report import compute_stat

    cells: Dict[str, Dict[str, Dict]] = {}
    maps: Dict[str, Dict[str, Dict[int, float]]] = {}
    prefix = f"vs-{role}-"
    for d in sorted(runs.glob(f"{prefix}*")):
        name = d.name[len(prefix):]
        bot = next((b for b in BENCH_OPPONENTS if name.endswith("-" + b)), None)
        if bot is None or not (d / "pairs.tsv").is_file():
            continue
        cand = name[: -len(bot) - 1]
        scores = paired.read_pairs_tsv(d / "pairs.tsv")
        maps.setdefault(cand, {})[bot] = scores
        row = {"level": _stat_row(compute_stat(list(scores.values()), alpha=paired.MDE_ALPHA))}
        ref_file = reference / f"{prefix}reference-{bot}" / "pairs.tsv"
        if ref_file.is_file():
            ref = paired.read_pairs_tsv(ref_file)
            result = paired.paired_from_maps(scores, ref)
            row["gain"] = {**_stat_row(result.stat), "excluded": result.excluded}
        cells.setdefault(cand, {})[bot] = row
    arms: Dict[str, Dict] = {}
    for arm in sorted({c.rsplit("-s", 1)[0] for c in maps if "-s" in c}):
        members = [c for c in sorted(maps) if c.rsplit("-s", 1)[0] == arm]
        for bot in BENCH_OPPONENTS:
            ref_file = reference / f"{prefix}reference-{bot}" / "pairs.tsv"
            have = [maps[c][bot] for c in members if bot in maps[c]]
            if len(have) != len(members) or len(members) < 2 or not ref_file.is_file():
                continue
            seeds = sorted(set.intersection(*(set(m) for m in have)))
            mean = {s: sum(m[s] for m in have) / len(have) for s in seeds}
            result = paired.paired_from_maps(mean, paired.read_pairs_tsv(ref_file))
            arms.setdefault(arm, {})[bot] = {**_stat_row(result.stat), "members": len(have), "excluded": result.excluded}
    duel_rows: Dict[str, Dict] = {}
    for d in sorted((runs / "duels").glob("*/pairs.tsv")) if (runs / "duels").is_dir() else []:
        duel_rows[d.parent.name] = _stat_row(compute_stat(list(paired.read_pairs_tsv(d).values()), alpha=paired.MDE_ALPHA))
    return {"role": role, "candidates": cells, "arms": arms, "duels": duel_rows}

# (arm, first seed .. last seed, file name pattern in the work directory); the order of the output.
VETO_ARMS = (("student", (0, 1, 2), "theta-s{k}.pt"), ("D0", (0, 1, 2), "D0-s{k}.pt"), ("D0prime", (0,), "D0prime-s{k}.pt"),
             ("Dall", (0,), "Dall-s{k}.pt"), ("NS", (0, 1, 2), "NS-s{k}.pt"))
VETO_LABEL = "descriptive, measured after the decision, outside the family of tests, not a veto"


def veto_row(degradation: Mapping[str, float], margin: Mapping[str, float]) -> Dict:
    """Per guard: the point degradation `d` (bigger = worse), the margin of `calibration.toml` and `d / margin`."""
    from .guards import GUARDS

    return {g: {"degradation": float(degradation[g]), "margin": float(margin[g]), "fraction_of_margin": float(degradation[g]) / float(margin[g])}
            for g in GUARDS}


def vetoes_table(ref_rows: Mapping, arm_rows: Mapping[str, Mapping[int, Mapping]], margin: Mapping[str, float]) -> Dict:
    """`arm_rows[arm][seed]` = the rows of `GuardSuite.measure(model, "verdict")`. One entry per arm and seed, and `mean`
    = the mean of the per-seed degradations of the arm (the degradation of the mean rows, as the verdict averages them)."""
    from .guards import GUARDS, degradations

    out: Dict = {"label": VETO_LABEL, "half": "veto", "margins": {g: float(margin[g]) for g in GUARDS}, "arms": {}}
    for arm, seeds in arm_rows.items():
        per = {k: degradations(rows, ref_rows) for k, rows in sorted(seeds.items())}
        mean = {g: sum(d[g] for d in per.values()) / len(per) for g in GUARDS}
        out["arms"][arm] = {"seeds": {str(k): veto_row(d, margin) for k, d in per.items()}, "mean": veto_row(mean, margin)}
    return out


def vetoes(repo: Path, work: Path, ckpt: str, corpus: Optional[str] = None, *, suite_factory: Optional[Callable] = None,
           load: Optional[Callable] = None, load_reference: Optional[Callable] = None) -> Dict:
    """Measures the five vetoes of the reference's own rows and of every checkpoint that exists, with
    `GuardSuite.measure(model, "verdict")` (veto half). Reads no T: only `val-hands`, the contrast sets and O."""
    from pokerlm.model import load_model

    from . import campaign
    from .guards import GuardSuite

    ref = (load_reference or campaign.load_ref)(ckpt)
    suite = (suite_factory or (lambda r: GuardSuite(r, repo=repo, corpus_dir=corpus)))(ref)
    margin = tomllib.loads((repo / "data/distill/calibration.toml").read_text(encoding="utf-8"))["margins"]
    ref_rows = suite.measure(ref, "verdict")
    loader = load or (lambda path: load_model(path).eval())
    arm_rows: Dict[str, Dict[int, Mapping]] = {}
    sha: Dict[str, str] = {}
    for arm, seeds, pattern in VETO_ARMS:
        for k in seeds:
            path = work / pattern.format(k=k)
            if not path.is_file():
                continue
            arm_rows.setdefault(arm, {})[k] = suite.measure(loader(path), "verdict")
            sha[f"{arm}-s{k}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    out = vetoes_table(ref_rows, arm_rows, margin)
    out["checkpoint_sha256"] = sha
    out["reference_sha256"] = campaign.REF_SHA
    return out


def lot_d_rows(roots: List[Dict], p_ref: List[Dict], p_cand: List[Dict], required_equity, equity: Dict, hand_of) -> List[Dict]:
    """The rows `lots.diag_verdict` reads: oracle class (`fold` when the equity of the hand is below the required one)
    and the probability to fold under the reference and under the candidate."""
    rows = []
    for root, pr, pc in zip(roots, p_ref, p_cand):
        hand = hand_of(*root["cards"])
        oracle = "fold" if equity[hand] < required_equity(root["raise_to"], 1.0) else "continue"
        rows.append({"stratum": root["stratum"], "cluster": root["cluster"], "oracle": oracle,
                     "p_fold_ref": pr["f"], "p_fold_cand": pc["f"]})
    return rows


def lot_d(candidate: str, candidate_sha256: str, reference: str, reference_sha256: str, lot: str = "follow",
          threads: int = 1, n_boot: int = 2000) -> Dict:
    from pokerlm.benchhu import diag, lots
    from pokerlm.weightedit import oracle

    histories = lots.D_HISTORIES[lot]
    roots = lots.preflop_roots(histories)
    ref_model = diag.load_reference_model(reference, reference_sha256, threads)
    cand_model = diag.load_reference_model(candidate, candidate_sha256, threads)
    p_ref = diag.preflop_root_probs(ref_model, roots, histories)
    p_cand = diag.preflop_root_probs(cand_model, roots, histories)
    rows = lot_d_rows(roots, p_ref, p_cand, oracle.required_equity, oracle.load_table(), lots.canonical_hand_of)
    v = lots.diag_verdict(rows, n_boot=n_boot)
    return {"lot": lot, "histories": list(histories), "candidate_sha256": candidate_sha256, "flags": v.flags,
            "global_ref": v.global_ref, "global_cand": v.global_cand, "strata": {k: dict(x) for k, x in sorted(v.strata.items())},
            "label": "descriptive, outside the verdict"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pokerlm.distill.descriptive")
    ap.add_argument("what", choices=["novelty", "duels", "monitored", "categories", "bench", "lotd", "vetoes"])
    ap.add_argument("--repo", default=".")
    ap.add_argument("--tier", type=int, default=1000)
    ap.add_argument("--role", default="follow", choices=["follow", "test"])
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--reference", help="bench: directory of the reference journals; lotd: the reference checkpoint")
    ap.add_argument("--reference-sha256")
    ap.add_argument("--candidate")
    ap.add_argument("--candidate-sha256")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--work", type=Path, help="vetoes: the work directory holding the checkpoints")
    ap.add_argument("--ckpt", help="vetoes: the reference checkpoint")
    ap.add_argument("--corpus", help="vetoes: the corpus directory")
    args = ap.parse_args(argv)
    repo = Path(args.repo)
    result = {"novelty": lambda: novelty(repo, args.tier), "duels": lambda: duels(repo), "monitored": lambda: monitored(repo), "categories": lambda: categories(repo),
              "vetoes": lambda: vetoes(repo.resolve(), args.work, args.ckpt, args.corpus),
              "bench": lambda: bench(args.runs, Path(args.reference), args.role),
              "lotd": lambda: lot_d(args.candidate, args.candidate_sha256, args.reference, args.reference_sha256,
                                   "follow" if args.role == "follow" else "test", args.threads)}[args.what]()
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
