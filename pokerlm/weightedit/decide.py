"""The pre-registered decision rule: pure, seeded, independent of the order of the rows.

Input `table = {"items": [...], "guards": [...]}` and `rule` (see the judge of this module
for the exact shapes). The unit of analysis is the **cluster**.

Primaries (Holm over three tests): C1 gain of E over the reference (> delta), C2 the same
for F, C3 = E - F paired. The effect of an arm is the mean over the three seeds of its mean
gain over the test items, and the sign of the gain must be the same on the three seeds,
otherwise the test is declared not significant (p = 1). One hierarchical resampling (the same
clusters, the same items) is applied to the reference, both arms and the three seeds.

Vetoes (non-inferiority on G0, G0b, G1, G2, per arm, Holm over the eight tests): the degradation
`d` of a guard is averaged over the seeds, paired with the reference on the same clusters;
H0 is `d >= margin`. The guard rows are **already one row per cluster**, so their bootstrap
resamples clusters only (the second level of the item bootstrap is absent: a cluster
aggregate has no items left). Optional keys of a guard row:

* `weight` (default 1): the weight of the cluster in the guard, e.g. the number of tokens of
  a hand for the validation loss, which is a ratio estimator (total NLL over total tokens);
* `part` (default none): a guard made of several independent means, e.g. G2, the mean of the
  KL on the out-of-family items and the KL on the corpus positions: each part carries its own
  clusters, is resampled independently, and the guard is the mean of its parts.

An arm with no row for a seed has failed that seed: it passes nothing and its vetoes are
raised.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import NormalDist
from typing import Dict, List, Sequence, Tuple

import numpy as np

from . import metrics

SEEDS = (0, 1, 2)
ARMS = ("E", "F")
GUARDS = ("G0", "G0b", "G1", "G2")
#: guards whose value is a score (higher is better): degradation = reference - arm
HIGHER_IS_BETTER = ("G0", "G0b")


def holm_adjust(pvalues: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values, in the input order, capped at 1."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: (pvalues[i], i))
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def _same_sign(values: Sequence[float]) -> bool:
    return len(set(np.sign(values).tolist())) == 1


def _p_upper(replicates: np.ndarray, threshold: float, direction: str) -> float:
    """`(1 + count) / (B + 1)`, count = replicates on the contradicting side of `threshold`."""
    b = len(replicates)
    count = int((replicates <= threshold).sum() if direction == "le" else (replicates >= threshold).sum())
    return (1 + count) / (b + 1)


def _primary_inputs(table: dict, seeds: Sequence[int]):
    """Gain vectors `{arm: {seed: array}}` over the sorted item ids; failed (arm, seed) absent."""
    rows = defaultdict(dict)  # (arm, seed) -> {item_id: row}
    cluster_of: Dict[str, str] = {}
    for r in table["items"]:
        rows[(r["arm"], r["seed"])][r["item_id"]] = r
        cluster_of[r["item_id"]] = r["cluster"]
    ids = sorted(cluster_of)
    gains: Dict[str, Dict[int, np.ndarray]] = {a: {} for a in ARMS}
    for arm in ARMS:
        for seed in seeds:
            got = rows.get((arm, seed))
            if got is None or sorted(got) != ids:
                continue
            gains[arm][seed] = np.array([got[i]["score_arm"] - got[i]["score_ref"] for i in ids])
    return ids, [cluster_of[i] for i in ids], gains


def _guard_inputs(table: dict, seeds: Sequence[int]):
    """`{arm: {guard: {part: {"clusters", "weights", "d": {seed: array}}}}}` and the set of
    seeds present per (arm, guard)."""
    cells = defaultdict(lambda: defaultdict(dict))  # (arm, guard, part) -> seed -> cluster -> (d, w)
    for r in table["guards"]:
        d = r["ref"] - r["arm_value"] if r["guard"] in HIGHER_IS_BETTER else r["arm_value"] - r["ref"]
        cells[(r["arm"], r["guard"], r.get("part"))][r["seed"]][r["cluster"]] = (d, float(r.get("weight", 1.0)))
    return cells


def _veto_samples(cells, arm: str, guard: str, seeds: Sequence[int], n_boot: int, base_seed: int,
                  gi: int) -> Tuple[float, np.ndarray, bool]:
    """Observed degradation, its replicates, and whether the arm has every part and seed.

    The parts of a guard are those of the table whatever the arm; the resampling of a part
    uses one seed sequence per (guard, part), so that both arms see the same clusters drawn."""
    parts = sorted({p for (_a, g, p) in cells if g == guard}, key=lambda p: (p is not None, str(p)))
    complete = all(
        (arm, guard, p) in cells and all(s in cells[(arm, guard, p)] for s in seeds) for p in parts
    )
    values, reps = [], []
    for pi, part in enumerate(parts):
        per_seed = cells.get((arm, guard, part), {})
        have = [s for s in seeds if s in per_seed]
        if not have:
            continue
        clusters = sorted(set().union(*[set(per_seed[s]) for s in have]))
        d = np.array([[per_seed[s][c][0] if c in per_seed[s] else np.nan for c in clusters] for s in have])
        w = np.array([[per_seed[s][c][1] if c in per_seed[s] else np.nan for c in clusters] for s in have])
        d_mean = np.nanmean(d, axis=0)
        w_mean = np.nanmean(w, axis=0)
        values.append(float((d_mean * w_mean).sum() / w_mean.sum()))
        state = np.random.SeedSequence([base_seed, gi, pi]).generate_state(1)[0]
        reps.append(metrics.cluster_ratio_samples(d_mean, w_mean, n_boot, int(state)))
    if not values:
        return 0.0, np.zeros(n_boot), False
    return float(np.mean(values)), np.mean(reps, axis=0), complete


def decide(table: dict, rule: dict) -> dict:
    delta = float(rule["delta"])
    alpha = float(rule["alpha"])
    n_boot = int(rule["bootstrap_resamples"])
    seed = int(rule["bootstrap_seed"])
    seeds = tuple(rule.get("seeds", SEEDS))

    # ── primaries ────────────────────────────────────────────────────────────
    ids, clusters, gains = _primary_inputs(table, seeds)
    counts = metrics.cluster_counts(clusters, n_boot, seed) if ids else np.zeros((n_boot, 0))
    ok = {a: all(s in gains[a] for s in seeds) for a in ARMS}
    boot = {a: {s: metrics.counts_mean(counts, gains[a][s]) for s in gains[a]} for a in ARMS} if ids else {a: {} for a in ARMS}

    def effect(arm):
        have = [gains[arm][s].mean() for s in seeds if s in gains[arm]]
        return float(np.mean(have)) if have else 0.0

    def mean_boot(arm):
        return np.mean([boot[arm][s] for s in seeds], axis=0)

    est = {a: effect(a) for a in ARMS}
    p = {}
    for arm, name in (("E", "C1"), ("F", "C2")):
        if ok[arm] and _same_sign([gains[arm][s].mean() for s in seeds]):
            p[name] = _p_upper(mean_boot(arm), delta, "le")
        else:
            p[name] = 1.0
    c3_estimate = est["E"] - est["F"]
    c3_boot = None
    if ok["E"] and ok["F"]:
        per_seed_diff = [gains["E"][s].mean() - gains["F"][s].mean() for s in seeds]
        c3_boot = mean_boot("E") - mean_boot("F")
        if _same_sign(per_seed_diff):
            low = _p_upper(c3_boot, 0.0, "le")
            high = _p_upper(c3_boot, 0.0, "ge")
            p["C3"] = min(1.0, 2.0 * min(low, high))
        else:
            p["C3"] = 1.0
    else:
        p["C3"] = 1.0
    names = ("C1", "C2", "C3")
    adj = dict(zip(names, holm_adjust([p[n] for n in names])))
    estimates = {"C1": est["E"], "C2": est["F"], "C3": c3_estimate}
    primaries = {
        n: {"estimate": float(estimates[n]), "p": float(p[n]), "p_adj": float(adj[n]),
            "significant": bool(adj[n] <= alpha)}
        for n in names
    }

    # ── vetoes ───────────────────────────────────────────────────────────────
    cells = _guard_inputs(table, seeds)
    margins = rule["margins"]
    raw: Dict[Tuple[str, str], dict] = {}
    for arm in ARMS:
        for gi, guard in enumerate(GUARDS):
            d, reps, complete = _veto_samples(cells, arm, guard, seeds, n_boot, seed, gi)
            margin = float(margins[guard])
            pv = _p_upper(reps, margin, "ge") if complete else 1.0
            raw[(arm, guard)] = {"d": d, "margin": margin, "p": float(pv)}
    keys = [(a, g) for a in ARMS for g in GUARDS]
    vadj = holm_adjust([raw[k]["p"] for k in keys])
    vetoes: Dict[str, Dict[str, dict]] = {a: {} for a in ARMS}
    for k, pa in zip(keys, vadj):
        cell = dict(raw[k])
        cell["p_adj"] = float(pa)
        cell["raised"] = bool(pa > alpha)
        vetoes[k[0]][k[1]] = cell

    # ── verdict ──────────────────────────────────────────────────────────────
    def passes(arm: str, name: str) -> bool:
        return (ok[arm] and primaries[name]["significant"] and est[arm] > delta
                and not any(vetoes[arm][g]["raised"] for g in GUARDS))

    pass_e, pass_f = passes("E", "C1"), passes("F", "C2")
    c3_sig = primaries["C3"]["significant"]
    if not pass_e:
        verdict = "E_fails" if pass_f else "both_fail"
    elif not pass_f:
        verdict = "E_wins"
    elif c3_sig:
        verdict = "E_wins" if est["E"] > est["F"] else "F_wins"
    else:
        verdict = "indistinguishable"

    z = NormalDist().inv_cdf
    se = metrics.standard_error(c3_boot) if c3_boot is not None else float("nan")
    mde = (z(1 - alpha / 2) + z(float(rule["power"]))) * se
    return {"verdict": verdict, "primaries": primaries, "vetoes": vetoes,
            "mde": None if np.isnan(mde) else float(mde)}
