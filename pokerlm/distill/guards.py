"""The five vetoes (G0, G0b, G1, G2, G9), their margins, the calibration, and their measurement.

G9 (new): mean KL(reference || arm) over the POSTFLOP positions of the hands of `val-hands` (input positions from
the first `[FLOP]` token included, full softmax, T = 1; the unit is the hand). G2-corpus is the same KL over the
first 64 positions. Floors: G0 0.05, G0b 0.05, G1 0.02, G2 0.05 and `floor_G9 = min(0.05, 0.25 x KL_ref(V))`
(a pre-registered convention); `margin_g = max(floor_g, 2 x SE_ref_g)`. G1, G2-corpus and G9 use the selection half
of `val-hands` at the grid and the veto half at the verdict; G0, G0b and G2-O use their whole sets at both (a
written limit). G0, G0b and the G2 items part reuse `pokerlm.weightedit.measure`; the bootstrap is the one-level
`cluster_ratio_samples` of `pokerlm.weightedit.metrics`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from . import power
from .power import BOOT_SEED, N_BOOT

GUARDS = ("G0", "G0b", "G1", "G2", "G9")
FLOORS = {"G0": 0.05, "G0b": 0.05, "G1": 0.02, "G2": 0.05}
G9_CAP = 0.05
G9_FRACTION = 0.25
K_SE = 2.0
CORPUS_POSITIONS = 64
PROVENANCE_KEYS = ("preregistration_sha256", "reference_checkpoint_sha256", "manifest_sha256")
_HALF_PARTS = ("G1", "G2-corpus", "G9")
_WHOLE_PARTS = ("G0", "G0b", "G2-O")


class Indeterminate(RuntimeError):
    """The MDE of C1 exceeds `r_min / 2`: no calibration is written, the experiment stops before any training."""


def _flop_id() -> int:
    from pokerlm.lang.vocab import TOKEN_TO_ID

    return TOKEN_TO_ID["[FLOP]"]


def postflop_positions(tokens: Sequence[int]) -> List[int]:
    """Input positions (0-based, in `tokens[:-1]`) from the first `[FLOP]` token included; `[]` without one."""
    flop = _flop_id()
    for i, t in enumerate(tokens):
        if t == flop:
            return list(range(i, len(tokens) - 1))
    return []


def g9_floor(kl_ref_v: float) -> float:
    return min(G9_CAP, G9_FRACTION * kl_ref_v)


def margins(se_ref: Mapping[str, float], kl_ref_v: float) -> Dict[str, float]:
    floors = dict(FLOORS, G9=g9_floor(kl_ref_v))
    return {g: max(floors[g], K_SE * se_ref[g]) for g in GUARDS}


def half_for(guard: str, stage: str) -> Optional[str]:
    if stage not in ("grid", "verdict"):
        raise ValueError(f"unknown stage {stage!r} (expected 'grid' or 'verdict')")
    if guard in _WHOLE_PARTS:
        return None
    if guard in _HALF_PARTS:
        return "selection" if stage == "grid" else "veto"
    raise ValueError(f"unknown guard part {guard!r}")


# ----------------------------------------------------------------------------------------- per-hand KL


def _kl_by_position(model, ref, tokens: Sequence[int]):
    import torch

    x = torch.tensor([list(tokens[:-1])], dtype=torch.long)
    with torch.no_grad():
        lp_ref = torch.log_softmax(ref(x)[0].double(), dim=-1)[0]
        lp_arm = torch.log_softmax(model(x)[0].double(), dim=-1)[0]
    return (lp_ref.exp() * (lp_ref - lp_arm)).sum(-1)


def g9_hand(model, ref, tokens: Sequence[int]):
    """`(sum of KL(reference || model) over the postflop positions, their count)`; models in `eval()`."""
    pos = postflop_positions(tokens)
    if not pos:
        return 0.0, 0
    kl = _kl_by_position(model, ref, tokens)
    return float(kl[pos].sum()), len(pos)


def g2_corpus_hand(model, ref, tokens: Sequence[int]):
    """The same KL over the first 64 input positions of the hand."""
    n = min(CORPUS_POSITIONS, len(tokens) - 1)
    if n <= 0:
        return 0.0, 0
    return float(_kl_by_position(model, ref, tokens)[:n].sum()), n


# ----------------------------------------------------------------------------------------- calibration


def calibrate(per_cluster_kl: Sequence[float], kl_ref_v: float, se_ref: Mapping[str, float],
              provenance: Mapping[str, str], n_t: int = power.N_T) -> Dict:
    missing = [k for k in PROVENANCE_KEYS if k not in provenance]
    if missing:
        raise KeyError(f"provenance incomplete: {missing}")
    if len(per_cluster_kl) < 2:
        raise ValueError("the coefficient of variation needs at least two clusters")
    cv_v = power.cv(per_cluster_kl)
    mde = power.mde(cv_v, n_t)
    return {"kl_ref_v": float(kl_ref_v), "cv_v": cv_v, "mde": mde, "indeterminate": bool(power.is_indeterminate(mde)),
            "g9_floor": g9_floor(kl_ref_v), "margins": margins(se_ref, kl_ref_v), "n_t": int(n_t),
            "se_ref": {g: float(se_ref[g]) for g in GUARDS}, "provenance": {k: provenance[k] for k in PROVENANCE_KEYS}}


def render_calibration(cal: Mapping) -> str:
    if cal["indeterminate"]:
        raise Indeterminate(f"MDE {cal['mde']:.6f} > r_min / 2 = {power.R_MIN / 2}: indeterminate, nothing is written")
    f = repr
    lines = ["# Calibration of the distillation experiment: the reference alone, on V, before any training.",
             "# Computed mechanically by `python -m pokerlm.distill campaign calibrate` (formulas of the pre-registration).", "",
             "[provenance]"]
    lines += [f'{k} = "{cal["provenance"][k]}"' for k in PROVENANCE_KEYS]
    lines += ["", "[power]", f"kl_ref_v = {f(float(cal['kl_ref_v']))}", f"cv_v = {f(float(cal['cv_v']))}", f"mde = {f(float(cal['mde']))}",
              f"r_min = {f(power.R_MIN)}", f"n_t = {int(cal['n_t'])}", "", "[margins]"]
    lines += [f"{g} = {f(float(cal['margins'][g]))}" for g in GUARDS]
    lines += ["", "[se_ref]"] + [f"{g} = {f(float(cal['se_ref'][g]))}" for g in GUARDS]
    lines += ["", "[g9]", f"floor = {f(float(cal['g9_floor']))}", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------- measurement


def hand_pass(model, ref, val: Mapping, batch: int = 64) -> Dict[str, np.ndarray]:
    """Per hand key of `val` (`keys`, `hands`, `owner` as built by `weightedit.measure._load_val`): NLL and token
    count (G1), KL(ref || model) summed over the first 64 positions (G2 corpus) and over the postflop positions (G9)."""
    import torch
    import torch.nn.functional as F

    n = len(val["keys"])
    out = {k: np.zeros(n) for k in ("nll", "tok", "kl64", "pos64", "kl9", "pos9")}
    hands, owner = val["hands"], val["owner"]
    order = sorted(range(len(hands)), key=lambda i: (len(hands[i]), i))
    model.eval()
    ref.eval()
    with torch.no_grad():
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            width = max(len(hands[i]) for i in idx) - 1
            inputs = torch.zeros((len(idx), width), dtype=torch.long)
            for row, i in enumerate(idx):
                inputs[row, : len(hands[i]) - 1] = torch.tensor(list(hands[i][:-1]), dtype=torch.long)
            lp = F.log_softmax(model(inputs)[0].double(), dim=-1)
            lp_ref = F.log_softmax(ref(inputs)[0].double(), dim=-1)
            kl = (lp_ref.exp() * (lp_ref - lp)).sum(-1)
            for row, i in enumerate(idx):
                h, toks = owner[i], list(hands[i])
                m = len(toks) - 1
                tgt = torch.tensor(toks[1:], dtype=torch.long)
                out["nll"][h] += float(-lp[row, torch.arange(m), tgt].sum())
                out["tok"][h] += m
                k = min(CORPUS_POSITIONS, m)
                out["kl64"][h] += float(kl[row, :k].sum())
                out["pos64"][h] += k
                pos = postflop_positions(toks)
                if pos:
                    out["kl9"][h] += float(kl[row, pos].sum())
                    out["pos9"][h] += len(pos)
    return out


def _rows(clusters: Sequence[str], values, weights) -> List[dict]:
    rows = [{"cluster": c, "value": float(v), "weight": float(w)} for c, v, w in zip(clusters, values, weights) if w > 0]
    return sorted(rows, key=lambda r: r["cluster"])


def rows_value(rows: Sequence[Mapping]) -> float:
    w = np.array([r["weight"] for r in rows])
    v = np.array([r["value"] for r in rows])
    return float((w * v).sum() / w.sum())


def boot_values(rows: Sequence[Mapping], n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    from pokerlm.weightedit import metrics

    return metrics.cluster_ratio_samples([r["value"] for r in rows], [r["weight"] for r in rows], n_boot, seed)


def se_of(rows: Sequence[Mapping], seed: int = BOOT_SEED) -> float:
    return float(np.std(boot_values(rows, seed=seed), ddof=1))


def degradations(arm: Mapping, ref: Mapping) -> Dict[str, float]:
    """The point estimates of `d_g` (bigger = worse): G0, G0b `ref - arm`; G1 `arm - ref`; G2 and G9 are KLs to the reference."""
    return {"G0": rows_value(ref["G0"]) - rows_value(arm["G0"]), "G0b": rows_value(ref["G0b"]) - rows_value(arm["G0b"]),
            "G1": rows_value(arm["G1"]) - rows_value(ref["G1"]),
            "G2": 0.5 * (rows_value(arm["G2_O"]) + rows_value(arm["G2_corpus"])), "G9": rows_value(arm["G9"])}


def _same_clusters(*row_sets: Sequence[Mapping]) -> None:
    keys = [[r["cluster"] for r in rows] for rows in row_sets]
    if any(k != keys[0] for k in keys):
        raise ValueError("the reference and the arms must share the same ordered clusters")


def _mean_rows(arms: Sequence[Sequence[Mapping]]) -> List[dict]:
    _same_clusters(*arms)
    return [{"cluster": rs[0]["cluster"], "weight": rs[0]["weight"], "value": float(np.mean([r["value"] for r in rs]))}
            for rs in zip(*arms)]


def veto_boot(guard: str, ref: Mapping, arms: Sequence[Mapping], n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    """The resampled degradations `d*` of a guard, averaged over the training seeds, on ONE shared cluster draw
    (the guards are specified in `[guards]`; G2 resamples its two parts independently and averages them)."""
    if guard in ("G0", "G0b", "G1"):
        _same_clusters(ref[guard], *[a[guard] for a in arms])
        sign = 1.0 if guard == "G1" else -1.0
        d = boot_values(_mean_rows([a[guard] for a in arms]), n_boot, seed) - boot_values(ref[guard], n_boot, seed)
        return sign * d
    if guard == "G9":
        return boot_values(_mean_rows([a["G9"] for a in arms]), n_boot, seed)
    if guard == "G2":
        part_o = boot_values(_mean_rows([a["G2_O"] for a in arms]), n_boot, seed)
        part_c = boot_values(_mean_rows([a["G2_corpus"] for a in arms]), n_boot, seed + 1)
        return 0.5 * (part_o + part_c)
    raise ValueError(f"unknown guard {guard!r}")


def se_reference(ref: Mapping, seed: int = BOOT_SEED) -> Dict[str, float]:
    """SE of the reference value of each guard (G2 and G9 are KL(reference || reference) = 0: SE 0)."""
    return {"G0": se_of(ref["G0"], seed), "G0b": se_of(ref["G0b"], seed), "G1": se_of(ref["G1"], seed), "G2": 0.0, "G9": 0.0}


class GuardSuite:
    """Sets and hands of the guards, loaded once; `measure(model, stage)` -> rows of every guard."""

    def __init__(self, ref, *, repo: Path, corpus_dir=None, halves_dir: Optional[Path] = None):
        from pokerlm.weightedit import corpus, measure, splits

        self.ref = ref.eval()
        self.cfg = splits.load_cfg(measure.DATA_DIR / "preregistration.toml")
        self.repo = Path(repo)
        halves = Path(halves_dir) if halves_dir else self.repo / "data" / "distill" / "splits"
        directory = corpus.corpus_dir(corpus_dir)
        corpus.verify_corpus(directory, {"val.jsonl": self.cfg["reference"]["corpus_val_sha256"]})
        records = list(corpus.iter_records(directory / "val.jsonl"))
        self.val = {name: measure._load_val(self.cfg, corpus_dir, halves / f"val-hands-{file}.txt", records)
                    for name, file in (("selection", "select"), ("veto", "veto"))}
        self._cache: Dict = {}

    def _items_ctx(self, model):
        from pokerlm.eval import model_prob_fn
        from pokerlm.weightedit import measure

        class _Ctx(measure._Context):
            def __init__(inner, m, cfg):  # noqa: N805  (bypasses the checkpoint loading of the parent)
                inner.cfg, inner.model, inner.data_dir = cfg, m, measure.DATA_DIR
                inner.prob_fn = model_prob_fn(m)
                inner.temperature = cfg["reference"]["temperature"]
                inner.n_boot, inner.boot_seed = N_BOOT, BOOT_SEED
                inner._sets = {}

        return _Ctx(model, self.cfg)

    def _o_rows(self, model) -> List[dict]:
        ctx = self._items_ctx(model)
        fam = self.cfg["default"]["family"]
        items = [it for it in ctx.items("O") if it["family"] != fam]
        prompts = [it["prompt"] for it in items]
        if "p_ref_o" not in self._cache:
            from pokerlm.eval import model_prob_fn

            self._cache["p_ref_o"] = model_prob_fn(self.ref)(prompts)
        p_ref, p_arm = self._cache["p_ref_o"], ctx.prob_fn(prompts)
        with np.errstate(divide="ignore", invalid="ignore"):
            kl = np.where(p_ref > 0, p_ref * (np.log(np.maximum(p_ref, 1e-300)) - np.log(np.maximum(p_arm, 1e-300))), 0.0).sum(axis=1)
        by: Dict[str, List[float]] = {}
        for it, v in zip(items, kl):
            by.setdefault(it["cluster"], []).append(float(v))
        return [{"cluster": c, "value": float(np.mean(v)), "weight": float(len(v))} for c, v in sorted(by.items())]

    def measure(self, model, stage: str) -> Dict[str, List[dict]]:
        from pokerlm.weightedit import measure

        half = half_for("G9", stage)
        val = self.val[half]
        ctx = self._items_ctx(model)
        vp = hand_pass(model, self.ref, val)
        keys = val["keys"]
        g0, g0b = measure._g0(ctx)["rows"], measure._g0b(ctx)["rows"]
        strip = lambda rows: sorted(({"cluster": r["cluster"], "value": r["value"], "weight": r["weight"]} for r in rows), key=lambda r: r["cluster"])  # noqa: E731
        with np.errstate(divide="ignore", invalid="ignore"):
            g1 = _rows(keys, vp["nll"] / np.maximum(vp["tok"], 1), vp["tok"])
            g2c = _rows(keys, vp["kl64"] / np.maximum(vp["pos64"], 1), vp["pos64"])
            g9 = _rows(keys, vp["kl9"] / np.maximum(vp["pos9"], 1), vp["pos9"])
        return {"G0": strip(g0), "G0b": strip(g0b), "G1": g1, "G2_O": self._o_rows(model), "G2_corpus": g2c, "G9": g9}
