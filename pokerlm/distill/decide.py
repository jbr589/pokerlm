"""The decision rule of the pre-registration (`[decision]`): pure functions, no clock, no path.

C1 is the single primary test (H0 `R <= r_min`, one-sided bootstrap p, same sign of `R(seed) - r_min` on the three
seeds); five vetoes (non-inferiority, Holm over the five). Verdict, first match wins: (1) a named stop -> no
verdict; (2) indeterminate; (3) a failed seed -> `below_threshold`; (4) NOT (C1 significant AND R > r_min) ->
`below_threshold`; (5) C1 significant AND R > r_min AND a raised veto -> `gain_vetoed`; (6) `pass`.
The test is an imitation test of the solver, not a promise of playing strength.
"""

from __future__ import annotations

import json
from typing import Dict, List, Mapping, Optional, Sequence

GUARDS = ("G0", "G0b", "G1", "G2", "G9")
VERDICTS = ("pass", "below_threshold", "gain_vetoed", "indeterminate")
ALPHA = 0.05
R_MIN = 0.30
_EPS = 1e-12


def holm_adjust(pvalues: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values, in the input order, capped at 1."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: (pvalues[i], i))
    out = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvalues[i])
        out[i] = min(1.0, running)
    return out


def c1_pvalue(boot_r: Sequence[float], seed_r: Sequence[float], r_min: float = R_MIN) -> float:
    """`(1 + #{R* <= r_min}) / (B + 1)`, or 1 when the sign of `R(seed) - r_min` differs across the seeds
    (an exact 0 counts as a negative sign)."""
    signs = {r - r_min > 0 for r in seed_r}
    if len(signs) > 1:
        return 1.0
    return (1 + sum(1 for b in boot_r if b <= r_min)) / (len(boot_r) + 1)


def veto_pvalue(boot_d: Sequence[float], margin: float) -> float:
    """`(1 + #{d* >= margin}) / (B + 1)` (non-inferiority: H0 `d >= margin`)."""
    return (1 + sum(1 for d in boot_d if d >= margin)) / (len(boot_d) + 1)


def reductions(kl_theta: Sequence[float], kl_ref: float, kl_marginal: float) -> Dict:
    """`R = mean over seeds (1 - KL_theta / KL_ref)`, `R_marg` likewise against the marginal base."""
    r_seeds = [1.0 - k / kl_ref for k in kl_theta]
    m_seeds = [1.0 - k / kl_marginal for k in kl_theta]
    return {"R": sum(r_seeds) / len(r_seeds), "R_marg": sum(m_seeds) / len(m_seeds), "R_seeds": r_seeds}


def decide(*, c1_p: float, R: float, veto_p: Mapping[str, float], failed_seeds: Sequence[int] = (),
           indeterminate: bool = False, stop: Optional[str] = None, alpha: float = ALPHA, r_min: float = R_MIN) -> Dict:
    raw = [float(veto_p[g]) for g in GUARDS]
    adjusted = holm_adjust(raw)
    vetoes = {g: {"p": p, "p_adj": a, "raised": not a <= alpha + _EPS} for g, p, a in zip(GUARDS, raw, adjusted)}
    significant = bool(c1_p <= alpha + _EPS)
    failed = [int(s) for s in failed_seeds]
    gain = significant and R > r_min
    if stop is not None:
        verdict = None
    elif indeterminate:
        verdict = "indeterminate"
    elif failed or not gain:
        verdict = "below_threshold"
    elif any(v["raised"] for v in vetoes.values()):
        verdict = "gain_vetoed"
    else:
        verdict = "pass"
    return {"verdict": verdict, "stop": stop, "failed_seeds": failed, "alpha": alpha, "r_min": r_min,
            "c1": {"p": float(c1_p), "R": float(R), "significant": significant}, "vetoes": vetoes}


def decision_json(decision: Mapping) -> str:
    return json.dumps(decision, sort_keys=True, indent=2) + "\n"


def render_report(decision: Mapping) -> str:
    c1 = decision["c1"]
    lines = ["# Decision (imitation test of the solver)", "",
             f"verdict: {decision['verdict']}",
             f"stop: {decision['stop']}",
             f"failed seeds: {decision['failed_seeds']}", "",
             f"C1: R = {c1['R']:.6f} (r_min {decision['r_min']}), p = {c1['p']:.6f}, significant = {c1['significant']}", "",
             "| veto | p | p (Holm) | raised |", "| --- | --- | --- | --- |"]
    for g in GUARDS:
        v = decision["vetoes"][g]
        lines.append(f"| {g} | {v['p']:.6f} | {v['p_adj']:.6f} | {v['raised']} |")
    return "\n".join(lines) + "\n"
