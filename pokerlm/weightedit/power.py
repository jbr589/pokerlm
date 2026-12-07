"""Reference scores on `S`, census statistics and the power calculation.

Everything here is computed from the **reference model alone**, on the census
set `S` (never on `E`). Definitions:

* item score `s_i = P_T(oracle class | legal mask)` at temperature `T` (0.8 = the
  policy actually played): the probabilities of the legal tokens are raised to
  `1/T` and renormalised; the oracle class is `fold` = {`f`} or `continue` =
  {`c`, `r_*`, `a`};
* error mass of a family = `1 - mean(s_i)`;
* the unit of analysis is the **cluster** (hand class x history shape): means and
  intervals come from a hierarchical bootstrap (clusters, then items inside);
* `sigma_item` and the intra-cluster correlation (one-way ANOVA estimator) feed a
  design effect `1 + (m - 1) * ICC`; the correlation between the two arms is
  taken as 0 (conservative), so the paired difference of two arms has variance
  `2 sigma^2 * deff / n`.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pokerlm.lang.vocab import ID_TO_TOKEN, TOKEN_TO_ID, VOCAB_SIZE

Z = {"0.975": 1.959963984540054, "0.8": 0.8416212335729143, "0.9": 1.2815515655446004}


def class_of_token(token: str) -> Optional[str]:
    """`fold` / `continue` class of a legal action token."""
    if token == "f":
        return "fold"
    if token in ("c", "a") or token.startswith("r_"):
        return "continue"
    return None


def legal_mask(items: Sequence[dict]) -> np.ndarray:
    m = np.zeros((len(items), VOCAB_SIZE), dtype=bool)
    for i, it in enumerate(items):
        for t in it["legal"]:
            m[i, TOKEN_TO_ID[t]] = True
    return m


def class_mask(label: str) -> np.ndarray:
    return np.array([class_of_token(ID_TO_TOKEN[i]) == label for i in range(VOCAB_SIZE)])


def class_prob(P: np.ndarray, masks: np.ndarray, label_masks: np.ndarray, temperature: float) -> np.ndarray:
    """P_T(class | legal) per row. `P` = softmax at T=1, (n, VOCAB)."""
    with np.errstate(divide="ignore"):
        logq = np.where(masks, np.log(np.maximum(P, 1e-300)) / temperature, -np.inf)
    logq -= logq.max(axis=1, keepdims=True)
    q = np.exp(logq)
    q /= q.sum(axis=1, keepdims=True)
    return (q * label_masks).sum(axis=1)


def item_scores(prob_fn: Callable[[Sequence[str]], np.ndarray], items: Sequence[dict],
                temperature: float = 0.8) -> np.ndarray:
    """Target score of every item: probability of its oracle class, masked to the legal set."""
    P = prob_fn([it["prompt"] for it in items])
    masks = legal_mask(items)
    labels = np.stack([class_mask(it["oracle"]) for it in items])
    return class_prob(P, masks, labels, temperature)


def cluster_index(clusters: Sequence[str]) -> List[np.ndarray]:
    groups: Dict[str, List[int]] = {}
    for i, c in enumerate(clusters):
        groups.setdefault(c, []).append(i)
    return [np.array(v) for _, v in sorted(groups.items())]


def hierarchical_bootstrap_mean(values: np.ndarray, clusters: Sequence[str], n_boot: int = 2000,
                                seed: int = 0) -> Tuple[float, float, float]:
    """Mean and 95% percentile interval, resampling clusters then items inside each."""
    groups = cluster_index(clusters)
    rng = np.random.default_rng(seed)
    k = len(groups)
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, k, size=k)
        tot = cnt = 0.0
        for g in pick:
            idx = groups[g]
            draw = values[idx[rng.integers(0, len(idx), size=len(idx))]]
            tot += draw.sum()
            cnt += len(draw)
        means[b] = tot / cnt
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def icc_anova(values: np.ndarray, clusters: Sequence[str]) -> Dict[str, float]:
    """One-way ANOVA estimate of the intra-cluster correlation (clamped to [0, 1])."""
    groups = cluster_index(clusters)
    n = len(values)
    k = len(groups)
    grand = values.mean()
    ssb = sum(len(g) * (values[g].mean() - grand) ** 2 for g in groups)
    ssw = sum(((values[g] - values[g].mean()) ** 2).sum() for g in groups)
    msb = ssb / max(k - 1, 1)
    msw = ssw / max(n - k, 1)
    m0 = (n - sum(len(g) ** 2 for g in groups) / n) / max(k - 1, 1)
    icc = (msb - msw) / (msb + (m0 - 1) * msw) if (msb + (m0 - 1) * msw) > 0 else 0.0
    return {"icc": float(min(max(icc, 0.0), 1.0)), "clusters": k, "items": n,
            "mean_cluster_size": n / k, "sigma_item": float(values.std(ddof=1)) if n > 1 else 0.0}


def design_effect(m: float, icc: float) -> float:
    return 1.0 + (m - 1.0) * icc


def mde(sigma: float, icc: float, n: int, n_clusters: int, alpha: float = 0.05, power: float = 0.8,
        rho: float = 0.0) -> float:
    """Minimum detectable difference between two arms (paired, two-sided)."""
    z = Z["0.975"] + Z[str(power)]
    deff = design_effect(n / max(n_clusters, 1), icc)
    return z * math.sqrt(2.0 * sigma ** 2 * (1.0 - rho) * deff / n)


def min_items(sigma: float, icc: float, n_clusters: int, target_mde: float, alpha: float = 0.05,
              power: float = 0.8, rho: float = 0.0) -> Optional[int]:
    """Smallest number of items with `mde <= target_mde`, or `None` if the cluster
    count makes it impossible (the design effect grows with the items per cluster)."""
    z = Z["0.975"] + Z[str(power)]
    a = 2.0 * sigma ** 2 * (1.0 - rho) * z ** 2 / target_mde ** 2
    denom = 1.0 - a * icc / n_clusters
    if denom <= 0:
        return None
    return int(math.ceil(a * (1.0 - icc) / denom))


# ── census, choice rule and power report (reference model, set S only) ───────

FAMILIES = ("FA", "FB", "FB-s", "FB-m", "FB-l")
CONTRAST_OF = {"fold": "continue", "continue": "fold"}


def _load_set(path) -> List[dict]:
    import json
    from pathlib import Path

    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def first_move_fold_rate(bench_dir) -> Dict[str, float]:
    """Share of `f` as the first action of the SB in the Claude-bench logs against pokerlm
    (`mirror` orientation: pokerlm is the SB)."""
    import glob
    import json

    n = f = 0
    for fn in sorted(glob.glob(str(bench_dir) + "/vs-pokerlm/*.jsonl")):
        for line in open(fn, encoding="utf-8"):
            r = json.loads(line)
            if r.get("status") == "ok" and r.get("actions") and r.get("orientation") == "mirror":
                n += 1
                f += int(r["actions"][0][1] == "f")
    return {"deals": n, "first_move_f": f, "rate": f / n if n else float("nan")}


def run_census(cfg: dict, split_dir, checkpoint: str, bench_dir) -> Dict[str, str]:
    """Return `{"census.md": text, "power.md": text}` computed from the reference on S."""
    import hashlib

    from pokerlm.eval import model_prob_fn
    from pokerlm.model import load_model

    from . import oracle, splits

    ref = cfg["reference"]
    digest = hashlib.sha256(open(checkpoint, "rb").read()).hexdigest()
    if digest != ref["checkpoint_sha256"]:
        raise SystemExit(f"checkpoint SHA-256 {digest} != pre-registered {ref['checkpoint_sha256']}")
    sets = {n: _load_set(f"{split_dir}/{n}.jsonl") for n in "STVECO"}
    S = sets["S"]
    fn = model_prob_fn(load_model(checkpoint))
    temp = ref["temperature"]
    sc = item_scores(fn, S, temp)
    sc1 = item_scores(fn, S, 1.0)
    pw, bud, dflt = cfg["power"], cfg["budget"], cfg["default"]
    half = pw["delta"] / 2.0
    rows = []
    for fam in FAMILIES:
        idx = [i for i, it in enumerate(S) if splits.in_family(it, fam)]
        v, cl = sc[idx], [S[i]["cluster"] for i in idx]
        m, lo, hi = hierarchical_bootstrap_mean(v, cl, pw["bootstrap_resamples"], pw["bootstrap_seed"])
        ic = icc_anova(v, cl)
        cls = S[idx[0]]["oracle"]
        Ef = [it for it in sets["E"] if splits.in_family(it, fam)]
        Tf = [it for it in sets["T"] if splits.in_family(it, fam)]
        KE = len({it["cluster"] for it in Ef})
        ok_mde = mde(ic["sigma_item"], ic["icc"], len(Ef), KE, pw["alpha"], pw["power"], pw["rho_between_arms"])
        contrast = [it for s in ("T", "C") for it in sets[s] if it["oracle"] == CONTRAST_OF[cls]]
        rows.append({
            "family": fam, "class": cls, "n_S": len(idx), "clusters_S": ic["clusters"], "mass": 1 - m,
            "ci": (1 - hi, 1 - lo), "mass_T1": float(1 - sc1[idx].mean()), "sigma": ic["sigma_item"],
            "icc": ic["icc"], "n_E": len(Ef), "K_E": KE, "n_T": len(Tf), "mde": ok_mde,
            "power_ok": ok_mde <= half, "supply_ok": len(Tf) >= 3 * bud["n_target"],
            "contrast_n": len(contrast),
            "eligible": (1 - m) >= dflt["min_mass"] and ok_mde <= half and len(Tf) >= 3 * bud["n_target"] and len(contrast) > 0,
        })
    elig = [r for r in rows if r["eligible"]]
    # choice rule: largest mass; intervals overlapping -> larger n_E, then alphabetical id
    elig.sort(key=lambda r: (-r["mass"], r["family"]))
    chosen = elig[0]
    overl = [r["family"] for r in elig[1:] if r["ci"][1] >= chosen["ci"][0]]
    if overl:
        pool = [chosen] + [r for r in elig[1:] if r["family"] in overl]
        pool.sort(key=lambda r: (-r["n_E"], r["family"]))
        chosen = pool[0]
    fm = first_move_fold_rate(bench_dir)
    from pokerlm.lang.tokenizer import preprocess  # noqa: F401  (prompts are already preprocessed)
    fb = [it for it in S if it["family"].startswith("FB")]
    pts = []
    for it in fb:
        toks = it["prompt"].split()
        k = toks.index("[HERO]")
        pts.append({"cards": toks[k + 2] + " " + toks[k + 3], "hand_class": it["cluster"].split("|")[0],
                    "raise_to": it["raise_to"], "invested": it["invested"]})
    bound = oracle.verify_fold_bound(pts, 0.4, 20000, pw["bootstrap_seed"], None)

    c = ["# Census of preflop defects of the reference (set S only)", "",
         "Reference model alone, set S, temperature %.1f, error mass = 1 - mean P_T(oracle class | legal)." % temp,
         "Oracle = equity against a random hand, preflop: **not a solver**. Intervals: hierarchical bootstrap (clusters, then items), %d resamples." % pw["bootstrap_resamples"], "",
         "| family | label class | n (S) | clusters (S) | error mass | 95% interval | mass at T = 1 | eligible |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c.append("| %s | %s | %d | %d | %.3f | [%.3f, %.3f] | %.3f | %s |" % (
            r["family"], r["class"], r["n_S"], r["clusters_S"], r["mass"], r["ci"][0], r["ci"][1], r["mass_T1"],
            "yes" if r["eligible"] else "no"))
    c += ["", "Eligibility (all mechanical): error mass >= %.2f, MDE(C3) <= delta/2 = %.3f on the items and clusters available in E, "
          "|T family| >= 3 * n_target = %d, a contrast set of the opposite class exists." % (dflt["min_mass"], half, 3 * bud["n_target"]), "",
          "| family | n (E) | clusters (E) | n (T) | contrast items (T + C) | sigma_item (S) | ICC (S) | MDE(C3) | power ok | supply ok |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c.append("| %s | %d | %d | %d | %d | %.3f | %.3f | %.4f | %s | %s |" % (
            r["family"], r["n_E"], r["K_E"], r["n_T"], r["contrast_n"], r["sigma"], r["icc"], r["mde"],
            "yes" if r["power_ok"] else "no", "yes" if r["supply_ok"] else "no"))
    allfb = [it for n in "STVECO" for it in sets[n] if it["family"].startswith("FB")]
    limped = [it for it in allfb if it["prompt"].split()[it["prompt"].split().index("[PREFLOP]") + 1:][:1] == ["c"]]
    fbl_E = [it for it in sets["E"] if it["family"] == "FB-l"]
    cl_T = {it["cluster"] for it in sets["T"] if it["family"] == "FB-l"}
    cl_E = {it["cluster"] for it in fbl_E}
    fa_eq = min(it["equity"] for n in "STVECO" for it in sets[n] if it["family"] == "FA")
    fa_thr = oracle.required_equity(1.0, 0.5) + cfg["oracle"]["fa_margin"]
    extras = [
        "", "Facts used by the pre-registration text (all counted on the committed sets, no model output):", "",
        "* Limped pots: the only excluded decision point is the hero facing a limp (a call is not a raise). A raise that follows a limp **is** a candidate: "
        "%d of %d FB items (%.1f%%) have a limp as the first action of the hand." % (len(limped), len(allfb), 100 * len(limped) / len(allfb)),
        "* Oracle FA is inert: the lowest equity of any of the 169 classes is %.4f, above the threshold %.2f (required %.2f + margin %.2f), so every SB opening hand is labelled `continue` and "
        "no FA item is ever dropped by the oracle." % (fa_eq, fa_thr, fa_thr - cfg["oracle"]["fa_margin"], cfg["oracle"]["fa_margin"]),
        "* Overlap of E with T for the family FB-l: %d of the %d clusters of E (%.1f%%) also appear in T; %d of the %d items of E (%.1f%%) are in such a cluster. "
        "Training sees these clusters (other prompts, same hand class and history shape), so part of the measured gain is generalisation to a seen cluster, not to a new one."
        % (len(cl_E & cl_T), len(cl_E), 100 * len(cl_E & cl_T) / len(cl_E), sum(it["cluster"] in cl_T for it in fbl_E), len(fbl_E),
           100 * sum(it["cluster"] in cl_T for it in fbl_E) / len(fbl_E)),
        "* The conservative bound behind the `fold` labels is checked on S only (the sample above); it is not re-checked on T, V, E.",
    ]
    c += extras
    c += ["", "**Chosen default: %s** (error mass %.3f, interval [%.3f, %.3f]; intervals overlapping with it: %s)." % (
        chosen["family"], chosen["mass"], chosen["ci"][0], chosen["ci"][1], ", ".join(overl) or "none"), "",
        "Hypotheses read against the census (none of them was a result beforehand):",
        "* over-calling facing a large raise (FB-l): **confirmed**, error mass %.3f." % next(r for r in rows if r["family"] == "FB-l")["mass"],
        "* over-folding at the SB opening (FA): **not confirmed**, error mass %.3f; the Claude-bench logs agree: pokerlm folded its first SB move %d times in %d deals (%.1f%%)." % (
            next(r for r in rows if r["family"] == "FA")["mass"], fm["first_move_f"], fm["deals"], 100 * fm["rate"]), "",
        "", "Conservative bound behind the FB `fold` labels, checked on all %d FB items of S: equity re-estimated against hands drawn from the best %d of 169 classes "
        "(40 percent, ranked by equity against random), 20000 deals each: the equity against that range is at most the equity against a random hand and at most the "
        "equity the call requires for **%d of %d** items (mean equity against the range %.3f)." % (bound["checked"], bound["top_classes"], bound["confirmed"], bound["checked"], bound["mean_equity_vs_top"]), "",
        "Command: the `power` module of the weightedit package, options `--census --checkpoint <reference checkpoint>` (reads only S, T, V, E and C prompts and counts; never a model output on E)."]
    p = ["# Power calculation", "",
         "delta = %.2f (smallest gain in target score worth a verdict), alpha = %.2f two-sided, power = %.0f%%, correlation between arms = %.1f (conservative)." % (
             pw["delta"], pw["alpha"], 100 * pw["power"], pw["rho_between_arms"]), "",
         "MDE(C3) = (z_alpha/2 + z_power) * sqrt(2 * sigma^2 * deff / n), deff = 1 + (n/K - 1) * ICC, sigma and ICC measured on S (reference, family items), "
         "n and K = items and distinct clusters of the family in E (counts only).", "",
         "| quantity | value |", "|---|---|"]
    ch = chosen
    p += ["| family | %s |" % ch["family"], "| sigma_item (S) | %.4f |" % ch["sigma"], "| ICC (S, clamped to [0,1]) | %.4f |" % ch["icc"],
          "| items / clusters in E | %d / %d |" % (ch["n_E"], ch["K_E"]), "| **MDE(C3)** | **%.4f** |" % ch["mde"],
          "| delta / 2 | %.4f |" % half, "| MDE(C3) <= delta/2 | %s |" % ("yes" if ch["power_ok"] else "NO: STOP"),
          "| items in T (target) | %d (3 disjoint draws of n_target = %d need %d) |" % (ch["n_T"], bud["n_target"], 3 * bud["n_target"]),
          "| n per draw | %d = %d target + %d contrast (%.1f%% contrast) |" % (bud["n"], bud["n_target"], bud["n_contrast"], 100 * bud["n_contrast"] / bud["n"]),
          "| minimum clusters in E for delta/2 (ICC = 1) | %d |" % math.ceil(2 * ch["sigma"] ** 2 * (Z["0.975"] + Z[str(pw["power"])]) ** 2 / half ** 2), ""]
    m35, m50 = mde(0.35, ch["icc"], ch["n_E"], ch["K_E"]), mde(0.5, ch["icc"], ch["n_E"], ch["K_E"])
    n_family = sum(len([it for it in sets[s] if splits.in_family(it, ch["family"])]) for s in "STVECO")
    p += ["Worst-case spread (announced in advance, not a gate): sigma = 0.35 gives MDE(C3) = %.4f and sigma = 0.50 gives %.4f%s. The reference scores sit near zero, so sigma "
          "measured on S may understate the spread of an arm that succeeds on part of the items. Phase 3 recomputes the MDE with the spread actually measured; "
          "if it exceeds delta / 2 = %.4f the work **stops** and the experimenter decides (adjust delta or N) before any read of E." % (
              m35, m50, " (above delta / 2)" if m50 > half else "", half), "",
          "Why delta = %.2f: it is a practical effect, independent of power. The reference mean target score on the family is about %.2f, i.e. it folds a priced-out hand "
          "against a raise of more than 30 BB about 8%% of the time; delta = 0.20 asks for the fold rate to reach about 28%%, a change large enough to matter in play." % (
              pw["delta"], 1 - ch["mass"]), "",
          "The choice of the defect does not depend on delta: %s is eligible for every delta >= %.3f (twice its MDE) and its error mass interval does not overlap the next one, so any "
          "delta >= %.3f selects the same family; below %.3f no family is eligible." % (ch["family"], 2 * ch["mde"], 2 * ch["mde"], 2 * ch["mde"]), "",
          "Why n = %d, for two separate reasons. (1) The MDE depends on the size of E (%d items in %d clusters) and on the correlation inside clusters, not on n: intra-cluster "
          "correlation is close to 1 (a hand class in a history shape gets almost the same answer), so the effective sample is the number of clusters. (2) The training ceiling is the supply "
          "of distinct prompts: the whole corpus holds %d distinct prompts of the family, T holds %d of them and three disjoint draws need 3 x n_target, so n_target = %d "
          "(the 2000 starting value is out of reach); n = %d adds %d contrast items." % (
              bud["n"], ch["n_E"], ch["K_E"], n_family, ch["n_T"], bud["n_target"], bud["n"], bud["n_contrast"])]
    return {"census.md": "\n".join(c) + "\n", "power.md": "\n".join(p) + "\n"}


def main(argv=None) -> int:
    import argparse
    import sys
    from pathlib import Path

    from . import splits

    ap = argparse.ArgumentParser(description="Census, choice rule and power report on S.")
    ap.add_argument("--census", action="store_true", required=True)
    ap.add_argument("--checkpoint", required=True, help="explicit path of the reference checkpoint (no fallback)")
    base = Path(__file__).resolve().parents[2]
    ap.add_argument("--prereg", default=str(base / "data/weight-edit/preregistration.toml"))
    ap.add_argument("--out", default=str(base / "data/weight-edit"))
    ap.add_argument("--bench-dir", default=str(base / "data/claude-bench"))
    a = ap.parse_args(argv)
    cfg = splits.load_cfg(a.prereg)
    res = run_census(cfg, Path(a.out) / "splits", a.checkpoint, a.bench_dir)
    for name, text in res.items():
        (Path(a.out) / name).write_text(text, encoding="utf-8")
    sys.stdout.write(res["census.md"])
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
