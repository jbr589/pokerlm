"""Evaluation on the solver targets: KL, TV, mass outside the support, coarse KL, the marginal base, `R`, bootstrap.

Items are read from `<work>/targets/<tier>/*_L?.json` (`v`, `tr`, `te`); the tier `te` goes through the seal BEFORE
the directory is touched. This is an imitation test of the solver (the KL is measured at T = 1), not a promise of
playing strength. The statistics use the one-level cluster bootstrap of `power` (clusters = board classes, one
shared draw for the reference and every seed).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from . import guard, metrics, power

_TREE = re.compile(r"_L[0-9]\.json$")


def load_items(work, tier: str, repo) -> List[dict]:
    """The items of every tree file of the tier, files in ascending name order, items in file order."""
    guard.require_for_tier(tier, repo)  # unknown tier: ValueError; `te`: the seal, before any disk access
    items: List[dict] = []
    for path in sorted(p for p in (Path(work) / "targets" / tier).glob("*.json") if _TREE.search(p.name)):
        items.extend(json.loads(path.read_text(encoding="utf-8"))["items"])
    return items


def verify_manifest(work, tier: str, repo) -> str:
    """Fingerprints of the tree files of `tier` against the committed `targets-manifest.json`; returns the SHA-256 of
    the fingerprints of the tier (what the journal of reads records for `te`, which is not in the committed file)."""
    import hashlib

    from . import generate as gen

    scanned = gen.scan_manifest(gen.tier_dir(Path(work), tier))
    digest = hashlib.sha256("".join(f"{k}|{v}\n" for k, v in sorted(scanned.items())).encode()).hexdigest()
    committed = Path(repo) / "data" / "distill" / "targets-manifest.json"
    if tier != "te" and committed.exists():
        want = json.loads(committed.read_text(encoding="utf-8"))["tiers"].get(tier)
        if want is not None:
            got = {k: v[:16] for k, v in scanned.items()}
            if got != want["trees"]:
                raise ValueError(f"the tree files of {tier!r} differ from targets-manifest.json: refusing to evaluate")
    return digest


def last_logits(model, items: Sequence[dict], batch: int = 256) -> np.ndarray:
    """`(N, V)` logits at the last prompt position of every item, float64."""
    import torch

    from pokerlm.weightedit._common import at_last, encode_batch

    model.eval()
    order = sorted(range(len(items)), key=lambda i: len(items[i]["prompt"]))
    out = np.zeros((len(items), model.token_embedding.weight.shape[0]), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            tokens, last = encode_batch([items[i]["prompt"] for i in idx])
            logits = at_last(model(tokens[:, : int(last.max()) + 1])[0], last)
            out[idx] = logits.double().numpy()
    return out


def item_qs(logits: np.ndarray, items: Sequence[dict]) -> List[np.ndarray]:
    from pokerlm.lang.vocab import TOKEN_TO_ID

    return [metrics.q_from_logits(logits[i][[TOKEN_TO_ID[t] for t in it["legal"]]], [True] * len(it["legal"])) for i, it in enumerate(items)]


def per_item(items: Sequence[dict], qs: Sequence[np.ndarray]) -> Dict[str, np.ndarray]:
    return {"kl": np.array([metrics.kl(it["P"], q) for it, q in zip(items, qs)]),
            "tv": np.array([metrics.tv(it["P"], q) for it, q in zip(items, qs)]),
            "out": np.array([metrics.mass_outside_support(it["P"], q) for it, q in zip(items, qs)]),
            "ckl": np.array([metrics.coarse_kl(it["P"], q, it["legal"]) for it, q in zip(items, qs)])}


def clusters_of(items: Sequence[dict], values: np.ndarray):
    """`(keys, sums, counts)`, keys in ascending text order (one aggregate row per board class)."""
    return power.cluster_rows(list(values), [it["cluster"] for it in items])


def evaluate_arms(items: Sequence[dict], ref_logits: np.ndarray, theta_logits: Sequence[np.ndarray], marginal_items: Optional[Sequence[dict]] = None) -> Dict:
    """`R`, `R_marg`, the bootstrap `R*` and the descriptive tables, for the reference, `M` and every seed in `theta_logits`."""
    arms = {"ref": per_item(items, item_qs(ref_logits, items))}
    for k, lg in enumerate(theta_logits):
        arms[f"theta{k}"] = per_item(items, item_qs(lg, items))
    if marginal_items is not None:
        marg = metrics.fit_marginal(marginal_items)
        arms["M"] = per_item(items, [np.asarray(marg.predict(it)) for it in items])
    keys, s_ref, counts = clusters_of(items, arms["ref"]["kl"])
    out: Dict = {"n_items": len(items), "n_clusters": len(keys), "kl_ref": float(arms["ref"]["kl"].mean())}
    thetas = [n for n in arms if n.startswith("theta")]
    sums = [clusters_of(items, arms[n]["kl"])[1] for n in thetas]
    out["kl_theta"] = [float(arms[n]["kl"].mean()) for n in thetas]
    out["R_seeds"] = [1.0 - k / out["kl_ref"] for k in out["kl_theta"]]
    out["R"] = float(np.mean(out["R_seeds"])) if thetas else None
    if thetas:
        boot = power.bootstrap_R(s_ref, sums, counts)
        out["R_boot"] = boot.tolist()
        out["R_ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    if "M" in arms:
        out["kl_marginal"] = float(arms["M"]["kl"].mean())
        out["R_marg"] = float(np.mean([1.0 - k / out["kl_marginal"] for k in out["kl_theta"]])) if thetas else None
    out["descriptive"] = {name: {m: float(v.mean()) for m, v in a.items()} for name, a in arms.items()}
    cats: Dict[str, dict] = {}
    for c in sorted({it["category"] for it in items}):
        sel = np.array([it["category"] == c for it in items])
        cats[c] = {"n": int(sel.sum()), **{name: float(a["kl"][sel].mean()) for name, a in arms.items()}}
    out["by_category"] = cats
    out["rows"] = {"keys": [str(k) for k in keys], "counts": counts.tolist(), "ref": s_ref.tolist(), "theta": [s.tolist() for s in sums]}
    return out
