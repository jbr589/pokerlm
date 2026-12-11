"""D5 detailed report (`d5 report --detail`): the numeric summary behind `RESULTS.md`, read from the results and the compact records.

It applies the written rules and changes none: no threshold, no estimator, no verdict is computed here (the verdict is `decision.json`,
produced by `decide_d5`). Every figure of `RESULTS.md` that `decision.json` does not carry (per-street `K`, the realised population,
the identical share, the convergence, the strong-witness interval, the policy gap, the extreme pairs) is printed by this command from the
committed `pairs.json` inputs and the out-of-repository work directory, and written to `report.json`.

The per-street intervals are single-street stratified bootstraps (`aggregate.ci_K` on one street, same seed, same 2 000 replicates): they
are not a decomposition of the joint interval of `decision.json`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from pokerlm.benchhu import collide
from pokerlm.betenc.d5 import aggregate, evaluator, metrics, population, run, trees, witness
from pokerlm.betenc.d5.constants import TAU

STREETS = population.STREETS


def _stats(values: Sequence[float]) -> Optional[dict]:
    if not values:
        return None
    v = np.asarray(values, dtype=float)
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)), "max": float(v.max()), "min": float(v.min())}


def load_record(work: Path, tree_id: str) -> dict:
    """The compact record of a tree (out of the repository), by the file name `save_record` derives from the tree id."""
    name = hashlib.sha256(tree_id.encode("utf-8")).hexdigest()[:24]
    return json.loads(gzip.decompress((Path(work) / "nodes" / f"{name}.json.gz").read_bytes()))


def side_from_record(record: Mapping, spec: trees.TreeSpec) -> dict:
    node = evaluator.NodeRecord(actions=list(record["actions"]), w=dict(record["w"]), Q=record["Q"], strategy=record["strategy"])
    return trees.side_of(node, spec)


def policy_gaps(
    results: Mapping[str, dict], specs: Mapping[str, tuple], load: Callable[[str], Mapping],
) -> Dict[str, dict]:
    """Jensen-Shannon gap (nats) between the policies of A and B, fine and coarse, of every solved main pair. `specs[id]` = (spec of A, spec of B).
    Descriptive only: a large gap at a null value cost (indifferent hands) is not a cost."""
    out: Dict[str, dict] = {}
    for rid, r in sorted(results.items()):
        if r.get("role") != "main" or r.get("identical") or not run.usable(r):
            continue
        spec_a, spec_b = specs[rid]
        side_a, side_b = side_from_record(load(f"{rid}|A"), spec_a), side_from_record(load(f"{rid}|B"), spec_b)
        out[rid] = {"fine": metrics.policy_jsd(side_a, side_b, "fine"), "coarse": metrics.policy_jsd(side_a, side_b, "coarse")}
    return out


def _street_k(pop, results: Mapping[str, dict]) -> dict:
    valid = run.validity(results.values())
    f_rue = run.f_valid(pop.f_rue, valid)
    out = {}
    for key, field in (("K_floor", "cost_floor"), ("K_cross", "cost_cross")):
        strata = run.strata_from(pop, results, field)
        out[key] = {}
        for street in STREETS:
            one, f_one = {street: strata[street]}, {street: f_rue[street]}
            lo, hi = aggregate.ci_K(one, f_one)
            out[key][street] = {"point": aggregate.point_estimate(one, f_one), "ci": [lo, hi], "f_rue": f_rue[street],
                                "C_r_bb_per_decision": aggregate.rue_estimate(strata[street])}
        both = aggregate.ci_K(strata, f_rue)
        out[key]["global"] = {"point": aggregate.point_estimate(strata, f_rue), "ci": list(both)}
    return out


def _pairs_block(pop, results: Mapping[str, dict], expected_identical: Optional[Mapping]) -> dict:
    main = run.main_results(results)
    weight = run.masses(pop, main)
    total = sum(weight.values()) or 1.0
    by_cell: Dict[str, dict] = {}
    for r in main:
        cell = by_cell.setdefault(r["stratum"], {"pairs": 0, "identical": 0, "discarded": 0, "failed": 0, "groups": set(), "mass": 0.0, "mass_identical": 0.0})
        cell["pairs"] += 1
        cell["identical"] += bool(r.get("identical"))
        cell["discarded"] += bool(r.get("discarded"))
        cell["failed"] += bool(r.get("failed"))
        cell["groups"].add(r["gid"])
        cell["mass"] += weight[r["id"]]
        cell["mass_identical"] += weight[r["id"]] if r.get("identical") else 0.0
    cells = {k: {**{f: v[f] for f in ("pairs", "identical", "discarded", "failed")}, "groups": len(v["groups"]),
                 "identical_share_by_mass": v["mass_identical"] / v["mass"] if v["mass"] else None} for k, v in sorted(by_cell.items())}
    shares = run.run_shares(pop, results)
    return {
        "main_pairs": len(main), "identical": sum(1 for r in main if r.get("identical")), "discarded": sum(1 for r in main if r.get("discarded")),
        "failed": sum(1 for r in main if r.get("failed")), "solved_pairs": sum(1 for r in main if r.get("trees") == 2),
        "identical_share_by_count": sum(1 for r in main if r.get("identical")) / len(main) if main else None,
        "identical_share_by_mass": sum(weight[r["id"]] for r in main if r.get("identical")) / total,
        "identical_share_expected_by_population": expected_identical, "discarded_share": shares["discarded_share"], "failed_share": shares["failed_share"],
        "cells": cells,
    }


def _convergence(results: Mapping[str, dict]) -> dict:
    out: Dict[str, dict] = {}
    for role in ("main", "pilot", "witness", "extreme"):
        ex = [e for r in results.values() if r.get("role") == role for e in r.get("exploit", ())]
        if not ex:
            continue
        gaps = [abs(e["recomputed"] - e["logged"]) for e in ex if e["logged"] is not None and e["accuracy"]]
        out[role] = {"trees": len(ex), "unconverged": sum(1 for e in ex if e["unconverged"]), "stopped_by_accuracy": sum(1 for e in ex if e["accuracy"]),
                     "max_exploitability_pct_of_pot": max(e["recomputed"] for e in ex), "max_recomputed_vs_logged_gap_pct_of_pot": max(gaps) if gaps else None,
                     "max_amount_gap_bb": max(e["amount_gap_bb"] for e in ex)}
    allx = [e for r in results.values() for e in r.get("exploit", ())]
    out["all"] = {"trees": len(allx), "unconverged": sum(1 for e in allx if e["unconverged"]), "max_amount_gap_bb": max((e["amount_gap_bb"] for e in allx), default=None)}
    return out


def _witness_block(pop, results: Mapping[str, dict]) -> dict:
    costs = run.witness_costs(results)
    checked = witness.check_witnesses(costs["null"], costs["intermediate"], costs["strong"], pop.f_joueur, TAU)
    return {"doses": {d: {**(_stats(costs[d]) or {}), "values": costs[d]} for d in witness.DOSES}, "nu": checked["nu"], "nu_ci": checked["nu_ci"],
            "nu_times_f_joueur_ci_high": checked["nu_ci"][1] * pop.f_joueur, "bound_tau_over_4": TAU / 4, "null_ok": checked["null_ok"],
            "strong_median": checked["medians"][2], "strong_median_ci": checked["strong_median_ci"], "w_fort": run.W_FORT, "strong_alive": checked["strong_alive"],
            "medians": checked["medians"], "monotone": checked["monotone"]}


def _times(results: Mapping[str, dict]) -> dict:
    out: Dict[str, dict] = {}
    for role in ("main", "pilot", "witness", "extreme"):
        for street in STREETS:
            per_tree = [r["seconds"] / (r.get("trees") or 2) for r in results.values() if r.get("role") == role and r.get("street") == street and "seconds" in r]
            if per_tree:
                out[f"{role}-{street}"] = _stats(per_tree)
    return out


def _extreme_block(results: Mapping[str, dict]) -> List[dict]:
    mine = sorted((r for r in results.values() if r.get("role") == "extreme" and run.usable(r)), key=lambda r: -r["cost_floor"])
    return [{"id": r["id"], "street": r["street"], "cost_floor_bb": r["cost_floor"], "cost_cross_bb": r["cost_cross"], "pct_of_pot": r["pct_of_pot"], "pot_bb": r["pot"],
             "only_a": r["only_a"], "only_b": r["only_b"]} for r in mine]


def x2_comparison(pop, results: Mapping[str, dict], plan_by_id: Mapping[str, dict]) -> dict:
    """`share_removed_by_x2` under the exact table E1 (the one of `decision.json`) and under the non-rounded `collide.REFINED_TABLE` (not E1):
    the share of `sum(cost_floor x n_g)` carried by the non-identical usable main pairs whose refined contexts differ under that table.
    That weighting is the one of `decision.json`; it is NOT the share of `K_floor` (see `by_estimator_mass`, `mass_weighted_shares`)."""
    rows = [(pop.decisions[tuple(plan_by_id[i]["a"])], pop.decisions[tuple(plan_by_id[i]["b"])], r["cost_floor"] * r["n_g"])
            for i, r in sorted(results.items()) if r.get("role") == "main" and not r.get("identical") and run.usable(r)]
    return {"E1": metrics.share_removed_by_x2(rows, metrics.E1_TABLE), "REFINED_TABLE": metrics.share_removed_by_x2(rows, collide.REFINED_TABLE),
            "refined_table": list(collide.REFINED_TABLE), "by_estimator_mass": mass_weighted_shares(pop, results, plan_by_id)}


def mass_weighted_shares(pop, results: Mapping[str, dict], plan_by_id: Mapping[str, dict]) -> dict:
    """The shares of `x2_comparison` and of `decision.json["breakdown"]` weighted by the MASS of the estimator (`run.masses`: `n_g / k` per pair of a
    census group of `k` entries, `n_g N_S / n_S` per pair of a sampled group), i.e. `cost_floor x mass`, the contribution of the pair to `K_floor`.
    `decision.json` weights each pair by `cost_floor x n_g` instead: that is NOT the share of `K_floor` (descriptive labelling defect found at the
    review, with no effect on the verdict). Same pairs as there (non-identical, usable, main), same `x2` tables, same thresholds.
    `breakdown`: share carried by the pairs with a stack difference >= 20 BB (`stack_ge_20`), a pot-odds difference >= 0.02 (`cote_ge_0.02`), a
    different raise mask (`mask`). The mass of a pair counts every entry of its group, identical or not (as in `run.run_shares`)."""
    weight = run.masses(pop, run.main_results(results))
    rows = [(r, weight[i]) for i, r in sorted(results.items()) if r.get("role") == "main" and not r.get("identical") and run.usable(r)]
    pairs = [(pop.decisions[tuple(plan_by_id[r["id"]]["a"])], pop.decisions[tuple(plan_by_id[r["id"]]["b"])], r["cost_floor"] * m) for r, m in rows]
    total = sum(r["cost_floor"] * m for r, m in rows) or 1.0
    share = lambda pred: sum(r["cost_floor"] * m for r, m in rows if pred(r)) / total  # noqa: E731
    return {
        "weighting": "cost_floor x estimator mass (run.masses): the share of K_floor",
        "E1": metrics.share_removed_by_x2(pairs, metrics.E1_TABLE), "REFINED_TABLE": metrics.share_removed_by_x2(pairs, collide.REFINED_TABLE),
        "breakdown": {"stack_ge_20": share(lambda r: r["d_tapis"] >= collide.STACK_THRESHOLD), "cote_ge_0.02": share(lambda r: r["d_cote"] >= collide.COTE_THRESHOLD),
                      "mask": share(lambda r: r["d_mask"])},
    }


def build_report(pop, results: Mapping[str, dict], *, d1_parity: Mapping, expected_identical: Optional[Mapping], plan_by_id: Mapping[str, dict],
                 load: Callable[[str], Mapping]) -> dict:
    """`report.json`: everything the prose of `RESULTS.md` quotes beyond `decision.json`. `plan_by_id` = the plan of the pairs (`a`, `b` keys)."""
    specs = {i: (trees.tree_spec(pop.decisions[tuple(plan_by_id[i]["a"])]), trees.tree_spec(pop.decisions[tuple(plan_by_id[i]["b"])])) for i in plan_by_id}
    gaps = policy_gaps(results, specs, load)
    fine, coarse = [g["fine"] for g in gaps.values()], [g["coarse"] for g in gaps.values()]
    main = {i: r for i, r in results.items() if r.get("role") == "main" and not r.get("identical") and run.usable(r)}
    return {
        "version": 1, "command": "python -m pokerlm.betenc d5 report --detail",
        "population": {"realised": d1_parity, "deals": pop.n_deals, "decisions_touched": pop.touched, "groups_touched": len(pop.groups), "f_joueur": pop.f_joueur,
                       "f_rue": dict(pop.f_rue), "t_r": dict(pop.t_r)},
        "pairs": _pairs_block(pop, results, expected_identical),
        "K": _street_k(pop, results),
        "convergence": _convergence(results),
        "witnesses": _witness_block(pop, results),
        "seconds_per_tree": _times(results),
        "extreme": _extreme_block(results),
        "policy_gap_nats": {"pairs": len(gaps), "fine": _stats(fine), "coarse": _stats(coarse),
                            "reference_kl_on_V": "1.2965 [1.2186, 1.3833] (contract DC5, descriptive comparison only)"},
        "main_pairs_with_cost": {"n": len(main), "pct_of_pot": _stats([r["pct_of_pot"] for r in main.values()]), "cost_floor_bb": _stats([r["cost_floor"] for r in main.values()])},
        "x2": x2_comparison(pop, results, plan_by_id),
    }
