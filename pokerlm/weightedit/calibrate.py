"""Mechanical calibration of the experiment from the measured reference: `calibration.toml`.

Nothing here is a choice. The pre-registration gives the formulas, this module applies them
to what the reference measured, before any arm code exists:

* non-inferiority margins `M_g = max(floor_g, k * SE_g)` for the hard vetoes G0, G0b, G1, G2, where
  `SE_g` is the cluster-bootstrap standard error of the reference value of the guard (the
  bootstrap resamples and seed of the power section; G2 compares the reference with itself, so
  its standard error is 0 and its margin is its floor);
* the budget caps `B_run` and `B_grid` (pre-registered formulas) cross-checked by the measured
  cost of one fine-tuning step of the real model, counted by `FlopCounterMode`, within the
  pre-registered tolerance of `6 * P * T`;
* the minimum detectable difference of the paired comparison C3 recomputed with the spread
  actually measured (standard deviation and intra-cluster correlation of the reference scores
  on the family items of S, V and T, never E) and the item and cluster counts of E, which come
  from the committed prompts only.

The power of the pooled G0b veto to catch a loss concentrated in one size band of the facing-a-raise
contrast set (the band `l` holds nine items) is computed and written as information, never as a
criterion.

The command stops (exit code 3, no file) when the recomputed MDE exceeds `delta / 2` or when a
margin cannot be held (a margin as large as the reference value of its guard cannot be violated).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

from statistics import NormalDist

import numpy as np

from . import metrics, power, scores, splits

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "weight-edit"
SCORED_SETS = ("S", "V", "T")
HARD = ("G0", "G0b", "G1", "G2")


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_guard_rows(path, guard: str, part: Optional[str] = None) -> List[dict]:
    rows = []
    for r in scores.read_csv(path):
        if r["guard"] == guard and (part is None or r["part"] == part):
            rows.append({"cluster": r["cluster"], "value": float(r["value"]), "weight": float(r["weight"])})
    return rows


def margin_for(guard: str, rows: List[dict], cfg: dict) -> dict:
    """`M_g = max(floor_g, k * SE_g)` and the facts behind it."""
    g = cfg["guards"]
    floor = float(g[f"floor_{guard}"])
    k = float(g["k"])
    if guard == "G2":
        se, value = float(g["G2_se_ref"]), 0.0
    else:
        v = [r["value"] for r in rows]
        w = [r["weight"] for r in rows]
        value = float(np.dot(v, w) / np.sum(w))
        se = metrics.standard_error(
            metrics.cluster_ratio_samples(v, w, cfg["power"]["bootstrap_resamples"], cfg["power"]["bootstrap_seed"]))
    margin = max(floor, k * se)
    # a margin as large as the reference value of a guard measured on a scale starting at 0 cannot be violated
    tenable = bool(np.isfinite(margin) and margin > 0 and (guard == "G2" or margin < value))
    return {"floor": floor, "k": k, "se_ref": se, "reference_value": value, "margin": margin,
            "binding": "k_se" if k * se > floor else "floor", "clusters": len(rows), "tenable": tenable}


def family_spread(reference_dir, cfg: dict) -> Dict[str, dict]:
    """sigma, ICC and counts of the reference target scores on the family items of S, V, T."""
    family = cfg["default"]["family"]
    out: Dict[str, dict] = {}
    pooled_v: List[float] = []
    pooled_c: List[str] = []
    for name in SCORED_SETS:
        rows = [r for r in scores.read_csv(Path(reference_dir) / f"scores-{name}.csv") if r["family"] == family]
        v = np.array([float(r["score_t08"]) for r in rows])
        c = [r["cluster"] for r in rows]
        out[name] = power.icc_anova(v, c)
        out[name]["mean"] = float(v.mean())
        pooled_v += v.tolist()
        pooled_c += c
    pooled = power.icc_anova(np.array(pooled_v), pooled_c)
    pooled["mean"] = float(np.mean(pooled_v))
    out["pooled"] = pooled
    return out


def e_counts(data_dir, cfg: dict) -> dict:
    """Items and distinct clusters of the family in E (the committed prompts: no model output)."""
    family = cfg["default"]["family"]
    items = [it for it in scores.load_set(Path(data_dir) / "splits" / "E.jsonl") if it["family"] == family]
    return {"items": len(items), "clusters": len({it["cluster"] for it in items})}


def recompute_mde(spread: Dict[str, dict], counts: dict, cfg: dict) -> dict:
    pw = cfg["power"]
    per = {}
    for name, s in spread.items():
        per[name] = power.mde(s["sigma_item"], s["icc"], counts["items"], counts["clusters"],
                              pw["alpha"], pw["power"], pw["rho_between_arms"])
    worst = max(per.values())
    return {"per_set": per, "mde": worst, "delta_over_2": pw["delta"] / 2.0, "ok": bool(worst <= pw["delta"] / 2.0)}


def g0b_band_power(reference_dir, cfg: dict, margin: float, se_pooled: float) -> Optional[dict]:
    """Information, not a criterion: what the pooled G0b veto can see of a loss concentrated in one
    size band of the facing-a-raise set C2.

    Per band: items, clusters, reference mean, cluster-bootstrap standard error of the band mean,
    the pooled degradation caused by a complete collapse of the band (`share * mean`), the
    probability that the pooled veto is raised by that collapse, and the smallest drop of the
    band mean that raises the veto with 80 percent probability. The veto is raised when
    non-inferiority is not shown, i.e. when the pooled degradation estimate is at least
    `margin - z * se` (`z` = one-sided normal quantile of `alpha`, and of `alpha / 8` for the
    Holm family of eight); the noise is the standard error of the reference value, an unpaired
    (conservative) proxy for the paired noise of the real comparison."""
    path = Path(reference_dir) / "scores-C2.csv"
    if not path.is_file():
        return None
    rows = scores.read_csv(path)
    total = len(rows)
    alpha = cfg["power"]["alpha"]
    nd = NormalDist()
    z80 = nd.inv_cdf(cfg["power"]["power"])
    out: Dict[str, dict] = {}
    for band in cfg["family"]["fb_band_names"]:
        sel = [r for r in rows if r["family"] == f"FC-{band}"]
        cell: Dict[str, object] = {"items": len(sel), "clusters": len({r["cluster"] for r in sel})}
        if not sel:
            out[band] = cell
            continue
        by: Dict[str, List[float]] = {}
        for r in sel:
            by.setdefault(r["cluster"], []).append(float(r["score_t08"]))
        v = [float(np.mean(x)) for _, x in sorted(by.items())]
        w = [float(len(x)) for _, x in sorted(by.items())]
        mean = float(np.dot(v, w) / np.sum(w))
        se_band = metrics.standard_error(metrics.cluster_ratio_samples(
            v, w, cfg["power"]["bootstrap_resamples"], cfg["power"]["bootstrap_seed"]))
        share = len(sel) / total
        collapse = share * mean
        cell.update({"mean": mean, "se_band": se_band, "share_of_c2": share, "pooled_drop_if_band_collapses": collapse})
        for tag, a in (("alpha", alpha), ("holm8", alpha / 8.0)):
            z = nd.inv_cdf(1.0 - a)
            cell[f"p_veto_if_band_collapses_{tag}"] = float(nd.cdf((collapse - margin + z * se_pooled) / max(se_pooled, 1e-12)))
            d80 = margin - (z - z80) * se_pooled
            cell[f"band_drop_detected_80_{tag}"] = d80 / share
        out[band] = cell
    return out


def _p_unchanged(margin: dict, alpha: float) -> float:
    """Probability that the pooled veto is not raised when the arm equals the reference (noise = the
    standard error of the reference value): `P(0 < M - z * se + se * N(0, 1))`."""
    se = max(margin["se_ref"], 1e-12)
    return float(NormalDist().cdf(margin["margin"] / se - NormalDist().inv_cdf(1.0 - alpha)))


def crosscheck_flops(checkpoint, cfg: dict, data_dir) -> dict:
    """Measured FLOPs of one training step of the largest recipe on the real model, against
    `6 * P * T`, and the run and grid caps extrapolated from it."""
    import torch

    from pokerlm.eval import encode_prompt
    from pokerlm.model import load_model

    from .meter import Meter

    b, ft = cfg["budget"], cfg["recipe"]["ft"]
    model = load_model(str(checkpoint))
    model.train()
    params = model.num_params()
    items = scores.load_set(Path(data_dir) / "splits" / "T.jsonl")
    longest = b["prompt_tokens_max"]
    lens = [len(encode_prompt(it["prompt"])) for it in items]
    if max(lens) != longest:
        raise SystemExit(f"longest prompt of T is {max(lens)} tokens, pre-registered {longest}")
    batch = ft["batch"]
    n_replay = int(round(b["replay_frac_max"] * batch))
    prompts = torch.zeros((batch, longest), dtype=torch.long)
    for i, it in enumerate(items[:batch]):
        ids = encode_prompt(it["prompt"])
        prompts[i, : len(ids)] = torch.tensor(ids)
    replay = torch.randint(0, 100, (n_replay, b["replay_len"]), generator=torch.Generator().manual_seed(0))
    meter = Meter(cap_flops=10**15)
    with meter.measure("train_step"):
        for x in (prompts, replay):
            _, loss = model(x, targets=x)
            loss.backward()
    t_step = prompts.numel() + replay.numel()
    step_flops = meter.total
    est = 6 * params * t_step
    steps = ft["epochs"] * -(-b["n"] // batch)
    run_measured = step_flops * steps
    return {
        "parameters": params, "tokens_per_step": t_step, "measured_step_flops": step_flops,
        "six_p_t_step": est, "step_ratio": step_flops / est, "steps_per_run": steps,
        "b_run_measured": run_measured, "b_run_formula": b["b_run_flops"],
        "run_ratio": run_measured / b["b_run_flops"],
        "b_grid_measured": 6 * run_measured, "b_grid_formula": b["b_grid_flops"],
        "tolerance": b["tolerance_6pt"],
        "ok": bool(abs(step_flops / est - 1.0) <= b["tolerance_6pt"]
                   and abs(run_measured / b["b_run_flops"] - 1.0) <= b["tolerance_6pt"]),
    }


# ── TOML writer (the file is small and flat: a dedicated writer keeps the bytes stable) ──


def _v(x) -> str:
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return repr(x)
    return json.dumps(x)


def toml_text(sections: Dict[str, Dict[str, object]], header: List[str]) -> str:
    lines = list(header)
    for name, table in sections.items():
        lines += ["", f"[{name}]"]
        lines += [f"{k} = {_v(v)}" for k, v in table.items()]
    return "\n".join(lines) + "\n"


def calibrate(reference_dir, cfg: dict, prereg_path, data_dir, checkpoint=None) -> dict:
    """Return `{"text": toml text or None, "stop": [reasons], "facts": {...}}`."""
    ref = Path(reference_dir)
    rows = {g: read_guard_rows(ref / "guard-rows.csv", g) for g in HARD if g != "G2"}
    rows["G2"] = []
    margins = {g: margin_for(g, rows[g], cfg) for g in HARD}
    spread = family_spread(ref, cfg)
    counts = e_counts(data_dir, cfg)
    mde = recompute_mde(spread, counts, cfg)
    band_power = g0b_band_power(ref, cfg, margins["G0b"]["margin"], margins["G0b"]["se_ref"])
    flops = crosscheck_flops(checkpoint, cfg, data_dir) if checkpoint else None
    stop = []
    if not mde["ok"]:
        stop.append(f"MDE(C3) {mde['mde']:.4f} exceeds delta/2 = {mde['delta_over_2']:.4f}")
    for g, m in margins.items():
        if not m["tenable"]:
            stop.append(f"margin of {g} ({m['margin']:.4f}) cannot be held")
    if flops is not None and not flops["ok"]:
        stop.append("measured FLOPs leave the tolerance around 6 * P * T")
    facts = {"margins": margins, "spread": spread, "counts": counts, "mde": mde, "flops": flops,
             "g0b_band_power": band_power}
    if stop:
        return {"text": None, "stop": stop, "facts": facts}
    b = cfg["budget"]
    sections: Dict[str, Dict[str, object]] = {
        "provenance": {
            "preregistration_sha256": _sha256(prereg_path),
            "reference_checkpoint_sha256": cfg["reference"]["checkpoint_sha256"],
            "guard_rows_sha256": _sha256(ref / "guard-rows.csv"),
            "bootstrap_resamples": cfg["power"]["bootstrap_resamples"],
            "bootstrap_seed": cfg["power"]["bootstrap_seed"],
        },
        "margins": {g: margins[g]["margin"] for g in HARD},
    }
    for g in HARD:
        m = margins[g]
        sections[f"margin_detail.{g}"] = {
            "floor": m["floor"], "k": m["k"], "se_ref": m["se_ref"], "reference_value": m["reference_value"],
            "binding": m["binding"], "clusters": m["clusters"],
        }
    sections["budget"] = {
        "b_run_flops": b["b_run_flops"], "b_grid_flops": b["b_grid_flops"],
        "source": "pre-registered formula, cross-checked below",
    }
    if flops is not None:
        sections["budget.crosscheck"] = {
            "parameters": flops["parameters"], "tokens_per_step": flops["tokens_per_step"],
            "measured_step_flops": flops["measured_step_flops"], "six_p_t_step": flops["six_p_t_step"],
            "step_ratio": flops["step_ratio"], "steps_per_run": flops["steps_per_run"],
            "b_run_measured": flops["b_run_measured"], "b_run_ratio": flops["run_ratio"],
            "b_grid_measured": flops["b_grid_measured"], "tolerance": flops["tolerance"], "ok": flops["ok"],
        }
    sections["mde"] = {
        "mde_c3": mde["mde"], "delta_over_2": mde["delta_over_2"], "ok": mde["ok"],
        "items_in_E": counts["items"], "clusters_in_E": counts["clusters"],
        "source": "reference scores on the family items of S, V and T; the largest of the four values is kept",
    }
    for name, s in spread.items():
        sections[f"mde.{name}"] = {
            "sigma_item": s["sigma_item"], "icc": s["icc"], "items": s["items"], "clusters": s["clusters"],
            "mean_score": s["mean"], "mde_c3": mde["per_set"][name],
        }
    if band_power is not None:
        sections["g0b_power"] = {
            "note": "information, not a criterion: the pooled G0b veto against a loss concentrated in one size band; "
                    "noise = standard error of the reference value (unpaired, conservative)",
            "margin": margins["G0b"]["margin"], "se_pooled": margins["G0b"]["se_ref"],
            "p_no_veto_if_arm_unchanged_alpha": _p_unchanged(margins["G0b"], cfg["power"]["alpha"]),
            "p_no_veto_if_arm_unchanged_holm8": _p_unchanged(margins["G0b"], cfg["power"]["alpha"] / 8.0),
        }
        for band, cell in band_power.items():
            sections[f"g0b_power.{band}"] = dict(cell)
    header = [
        "# Calibration of the weight-editing experiment, computed mechanically from the measured",
        "# reference by the calibrate module (formulas of the pre-registration, no discretionary choice).",
        "# Committed before any arm code exists.",
    ]
    return {"text": toml_text(sections, header), "stop": [], "facts": facts}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Compute calibration.toml from the measured reference.")
    ap.add_argument("--reference-dir", default=str(DATA_DIR / "reference"))
    ap.add_argument("--prereg", default=str(DATA_DIR / "preregistration.toml"))
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--checkpoint", default=None, help="explicit reference checkpoint (SHA-256 verified) for the FLOP cross-check")
    ap.add_argument("--out", default=str(DATA_DIR / "calibration.toml"))
    args = ap.parse_args(argv)
    cfg = splits.load_cfg(Path(args.prereg))
    if args.checkpoint:
        from .measure import verify_checkpoint

        verify_checkpoint(args.checkpoint, cfg["reference"]["checkpoint_sha256"])
    res = calibrate(args.reference_dir, cfg, args.prereg, args.data_dir, args.checkpoint)
    print(json.dumps(res["facts"], sort_keys=True, default=float, indent=1))
    if res["stop"]:
        print("STOP: " + "; ".join(res["stop"]), file=sys.stderr)
        return 3
    Path(args.out).write_text(res["text"], encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
