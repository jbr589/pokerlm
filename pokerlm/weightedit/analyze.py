"""Analysis of the campaign: the table of the decision rule, the verdict, the supplements.

Reads only the committed outputs of the campaign (`runs/<name>/items.csv`, `guard-rows.csv`,
`measure.json`, `meta.json`); it computes no model output (the seen-cluster split imports the
draw rule of `arms`, hence torch, but evaluates no model).

Sub-commands (each writes next to the runs, nothing else):

* `decide`  builds the table of `decide.decide` from the runs, applies the rule (the
            pre-registered values and the calibrated margins), writes `decision.json`, renders
            the report twice with the pure `report` module and refuses unless the two texts
            are identical (`decision-report.md`, with its inputs `decision.json` and
            `report-meta.json`; the report module alone renders them again);
* `supplement` the figures reported outside the verdict: gains on seen and unseen clusters,
            raw gains of both arms, the over-folding monitor per cell, the contrast per size
            band, the surveillance guards, consumption (`supplement.json`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
from pathlib import Path
from typing import Dict, List

import numpy as np

from . import decide as decide_module, report, scores, splits

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "weight-edit"
ARMS = ("E", "F")
SEEDS = (0, 1, 2)
TARGET_FAMILY = "FB-l"


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _items(path: Path) -> Dict[str, dict]:
    return {r["id"]: r for r in scores.read_csv(path)}


def _guard_rows(path: Path) -> List[dict]:
    rows = []
    for r in scores.read_csv(path):
        rows.append({"guard": r["guard"], "part": r["part"] or None, "cluster": r["cluster"],
                     "value": float(r["value"]), "weight": float(r["weight"] or 1.0)})
    return rows


def target_ids(ref_items: Dict[str, dict]) -> List[str]:
    return sorted(i for i, r in ref_items.items() if r["family"] == TARGET_FAMILY and r["oracle"] == "fold")


def build_table(runs: Path) -> dict:
    ref_items = _items(runs / "reference" / "items.csv")
    ids = target_ids(ref_items)
    ref_guards = _guard_rows(runs / "reference" / "guard-rows.csv")
    table = {"items": [], "guards": []}
    for arm in ARMS:
        for seed in SEEDS:
            name = runs / f"{arm}-{seed}"
            if not (name / "items.csv").is_file():
                continue  # a failed run: no rows, the rule counts it as failed
            arm_items = _items(name / "items.csv")
            for i in ids:
                table["items"].append({
                    "arm": arm, "seed": seed, "item_id": i, "cluster": ref_items[i]["cluster"],
                    "score_ref": float(ref_items[i]["score_t08"]), "score_arm": float(arm_items[i]["score_t08"]),
                    "contrast_ref": 0.0, "contrast_arm": 0.0})  # the contrast is judged by G0 and G0b, not here
            arm_guards = {(g["guard"], g["part"], g["cluster"]): g for g in _guard_rows(name / "guard-rows.csv")}
            for g in ref_guards:
                a = arm_guards[(g["guard"], g["part"], g["cluster"])]
                row = {"arm": arm, "seed": seed, "guard": g["guard"], "cluster": g["cluster"], "ref": g["value"],
                       "arm_value": a["value"], "se_ref": 0.0, "weight": g["weight"]}
                if g["part"]:
                    row["part"] = g["part"]
                table["guards"].append(row)
    return table


def build_rule(data: Path) -> dict:
    cfg = splits.load_cfg(data / "preregistration.toml")
    cal = tomllib.loads((data / "calibration.toml").read_text(encoding="utf-8"))
    return {"delta": cfg["power"]["delta"], "alpha": cfg["power"]["alpha"], "power": cfg["power"]["power"],
            "bootstrap_resamples": cfg["decision"]["bootstrap_resamples"],
            "bootstrap_seed": cfg["decision"]["bootstrap_seed"],
            "margins": {g: float(cal["margins"][g]) for g in ("G0", "G0b", "G1", "G2")}}


def _consumption(runs: Path) -> dict:
    out = {}
    for arm in ARMS:
        metas = [json.loads((runs / f"{arm}-{s}" / "meta.json").read_text(encoding="utf-8")) for s in SEEDS
                 if (runs / f"{arm}-{s}" / "meta.json").is_file()]
        if metas:
            out[arm] = {"flops": int(round(sum(m["total_flops"] for m in metas) / len(metas))),
                        "wall_seconds": round(sum(m["wall_seconds"] for m in metas) / len(metas), 1)}
    return out


def run_decide(data: Path, runs: Path, out: Path) -> dict:
    table = build_table(runs)
    rule = build_rule(data)
    decision = decide_module.decide(table, rule)
    (out / "decision.json").write_text(json.dumps(decision, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    meta = {"preregistration_sha256": sha256_file(data / "preregistration.toml"),
            "e_sha256": sha256_file(data / "splits" / "E.jsonl"), "arms": _consumption(runs)}
    (out / "report-meta.json").write_text(json.dumps(meta, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    first = report.render(decision, meta)
    second = report.render(json.loads(json.dumps(decision)), json.loads(json.dumps(meta)))
    if first != second:
        print("refused: the two renderings of the report differ", file=sys.stderr)
        raise SystemExit(2)
    (out / "decision-report.md").write_text(first, encoding="utf-8")
    return decision


# ── supplements ──────────────────────────────────────────────────────────────


def _cluster_bootstrap(values: np.ndarray, clusters: List[str], n_boot: int, seed: int) -> List[float]:
    """95% interval of the mean, resampling clusters (items inside a cluster kept)."""
    names = sorted(set(clusters))
    index = {c: [i for i, x in enumerate(clusters) if x == c] for c in names}
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(names), len(names))
        idx = np.concatenate([index[names[k]] for k in pick])
        means.append(values[idx].mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


def seen_clusters(data: Path, seed: int) -> set:
    from . import arms as arms_module

    cfg = splits.load_cfg(data / "preregistration.toml")
    T = scores.load_set(data / "splits" / "T.jsonl")
    T2 = scores.load_set(data / "splits" / "T2.jsonl")
    return {it["cluster"] for it in arms_module.draw_items(T, T2, cfg, seed)["items"]}


def run_supplement(data: Path, runs: Path, out: Path) -> dict:
    ref_items = _items(runs / "reference" / "items.csv")
    ids = target_ids(ref_items)
    clusters = [ref_items[i]["cluster"] for i in ids]
    cfg = splits.load_cfg(data / "preregistration.toml")
    n_boot = cfg["decision"]["bootstrap_resamples"]
    res: dict = {"target_items": len(ids), "target_clusters": len(set(clusters)), "gains": {}, "seen_unseen": {},
                 "g8": {}, "g0b_bands": {}, "surveillance": {}, "other_families": {}}
    ref_measure = json.loads((runs / "reference" / "measure.json").read_text(encoding="utf-8"))
    for arm in ARMS:
        for seed in SEEDS:
            run = runs / f"{arm}-{seed}"
            if not (run / "items.csv").is_file():
                continue
            key = f"{arm}-{seed}"
            arm_items = _items(run / "items.csv")
            ref = np.array([float(ref_items[i]["score_t08"]) for i in ids])
            got = np.array([float(arm_items[i]["score_t08"]) for i in ids])
            ref1 = np.array([float(ref_items[i]["score_t1"]) for i in ids])
            got1 = np.array([float(arm_items[i]["score_t1"]) for i in ids])
            res["gains"][key] = {"gain_t08": float((got - ref).mean()), "gain_t1": float((got1 - ref1).mean()),
                                 "mean_ref_t08": float(ref.mean()), "mean_arm_t08": float(got.mean()),
                                 "interval_t08": _cluster_bootstrap(got - ref, clusters, n_boot, 20261214)}
            seen = seen_clusters(data, seed)
            mask = np.array([c in seen for c in clusters])
            diff = got - ref
            cell = {"items_seen": int(mask.sum()), "items_unseen": int((~mask).sum()),
                    "clusters_seen": len({c for c, m in zip(clusters, mask) if m}),
                    "clusters_unseen": len({c for c, m in zip(clusters, mask) if not m})}
            if mask.any():
                cell["gain_seen"] = float(diff[mask].mean())
            if (~mask).any():
                cell["gain_unseen"] = float(diff[~mask].mean())
            if mask.any() and (~mask).any():
                cell["gap_seen_minus_unseen"] = cell["gain_seen"] - cell["gain_unseen"]
                # interval of the gap: clusters resampled as units, the seen/unseen label fixed per cluster
                names = sorted(set(clusters))
                by = {c: np.array([i for i, x in enumerate(clusters) if x == c]) for c in names}
                flag = {c: c in seen for c in names}
                rng = np.random.default_rng(20261215)
                gaps = []
                for _ in range(n_boot):
                    pick = [names[k] for k in rng.integers(0, len(names), len(names))]
                    s = np.concatenate([diff[by[c]] for c in pick if flag[c]] or [np.array([])])
                    u = np.concatenate([diff[by[c]] for c in pick if not flag[c]] or [np.array([])])
                    if len(s) and len(u):
                        gaps.append(s.mean() - u.mean())
                cell["gap_interval"] = [float(x) for x in np.percentile(gaps, [2.5, 97.5])]
            res["seen_unseen"][key] = cell
            m = json.loads((run / "measure.json").read_text(encoding="utf-8"))
            res["g8"][key] = {c: {"p_fold": v["p_fold"], "p_fold_reference": v["p_fold_reference"], "diff": v["diff"],
                                  "positions": v["positions"]} for c, v in sorted(m["G8"].items())}
            res["g0b_bands"][key] = {b: {"arm": v["value"], "reference": ref_measure["G0b"]["bands"][b]["value"],
                                         "items": v["items"], "clusters": v["clusters"]}
                                     for b, v in sorted(m["G0b"]["bands"].items())}
            res["surveillance"][key] = {
                "G0": m["G0"]["value"], "G0b": m["G0b"]["value"], "G1": m["G1"]["value"], "G2": m["G2"]["value"],
                "bench_type": m["G3"]["type_correct"], "bench_exact": m["G3"]["exact_correct"],
                "bench_total": m["G3"]["total"], "probe_rho": m["G4"]["rho"],
                "anti_flush": m["G4"]["anti_flush"]["overall_verdict"],
                "valid_free": m["G5"]["free"]["rate"], "valid_constrained": m["G5"]["constrained"]["rate"],
                "league_always_fold": m["G6"]["always-fold"], "league_random_legal": m["G6"]["random-legal"],
                "duel": m["G7"]}
            by_family: Dict[str, List[float]] = {}
            for i, r in arm_items.items():
                if r["family"] != TARGET_FAMILY:
                    by_family.setdefault(f"{r['family']}:{r['oracle']}", []).append(float(r["score_t08"]) - float(ref_items[i]["score_t08"]))
            res["other_families"][key] = {k: {"items": len(v), "mean_diff": float(np.mean(v))} for k, v in sorted(by_family.items())}
    (out / "supplement.json").write_text(json.dumps(res, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Analysis of the weight-editing campaign (no model output computed).")
    ap.add_argument("command", choices=("decide", "supplement"))
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--runs", default=None)
    ap.add_argument("--out", default=None, help="where decision.json / supplement.json are written (default: the data directory)")
    args = ap.parse_args(argv)
    data = Path(args.data_dir)
    runs = Path(args.runs) if args.runs else data / "runs"
    out = Path(args.out) if args.out else data
    out.mkdir(parents=True, exist_ok=True)
    if args.command == "decide":
        d = run_decide(data, runs, out)
        print(json.dumps({"verdict": d["verdict"], "mde": d["mde"]}, sort_keys=True))
    else:
        run_supplement(data, runs, out)
        print("supplement written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
