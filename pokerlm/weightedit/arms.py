"""The two arms of the experiment, their grids on `V`, the selection and the freeze.

* (E) edit: `locate` (activation patching) -> optimised residual shifts -> corpus covariance ->
  `memit.edit` of `blocks[l*].mlp.fc2.weight` only;
* (F) fine-tuning: the `run` function of the finetune module, all parameters, dropout on.

Both arms train on the same draw of `N` items (`draw_items`), under the same `Meter` and the same caps
(`B_run` per run, `B_grid` for a grid). A grid (six configurations per arm) is played **once**, on `V`
only, with the draw of seed 0; the configuration is chosen by `select` (maximise the target score on `V`
under the four hard vetoes, by point estimate, first admissible in grid order on a tie) and **frozen**,
for both arms in one command, in `arms/frozen.toml`. This module never opens the sealed test set `E`:
the only door to it is `scores.read_E`, used by the campaign.

Command line (each step is a separate command, so the configurations can run as parallel jobs)::

    python -m pokerlm.weightedit.arms grid-train   --arm E|F --checkpoint CKPT --workdir DIR [--configs 0,1]
    python -m pokerlm.weightedit.arms grid-measure --arm E|F --checkpoint CKPT --workdir DIR --configs ref|0,1,...
    python -m pokerlm.weightedit.arms grid-report  --arm E|F --workdir DIR [--out data/weight-edit/arms]
    python -m pokerlm.weightedit.arms freeze       --workdir DIR [--out data/weight-edit/arms]
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
import time
import tomllib
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from . import finetune, locate as locate_module, memit, metrics, raise_sets, scores, splits
from ._common import (at_last, class_nll, clone_eval, encode_batch, item_masks, save_checkpoint, sha256_file)
from .meter import BudgetExceeded, Meter, solve_flops

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "weight-edit"
ARMS = ("E", "F")
HARD_ORDER = ("G0", "G0b", "G1", "G2")
#: guards where a higher value is better (degradation = reference - arm); the others are losses
HIGHER_IS_BETTER = ("G0", "G0b")
#: corpus sequences drawn for the covariance (E) and the replay (F): a seeded sample of the training corpus
CORPUS_SEQUENCES = 2000
CHECKPOINT_NAME = "model.ckpt"


# ── the draw ─────────────────────────────────────────────────────────────────


def draw_items(T_items: Sequence[dict], T2_items: Sequence[dict], cfg: dict, seed: int) -> dict:
    """The draw of one seed, as items (the rule is `raise_sets.draws`, the reference implementation)."""
    by_seed = {d["seed"]: d for d in raise_sets.draws(T_items, T2_items, cfg)}
    if seed not in by_seed:
        raise ValueError(f"seed {seed} is not one of the pre-registered seeds {sorted(by_seed)}")
    ids = by_seed[seed]
    t_by_id = {it["id"]: it for it in T_items}
    t2_by_id = {it["id"]: it for it in T2_items}
    target = [t_by_id[i] for i in ids["target"]]
    contrast_fa = [t_by_id[i] for i in ids["contrast_fa"]]
    contrast_raise = [t2_by_id[i] for i in ids["contrast_raise"]]
    contrast = contrast_fa + contrast_raise
    return {"target": target, "contrast_fa": contrast_fa, "contrast_raise": contrast_raise,
            "contrast": contrast, "items": target + contrast}


def grid_configs(arm: str, cfg: dict) -> List[dict]:
    """The six configurations of an arm, in the pre-registered order (the first key varies slowest)."""
    if arm == "E":
        e = cfg["recipe"]["edit"]
        return [{"rank": r, "lam": l} for r, l in itertools.product(e["grid_rank"], e["grid_lam"])]
    if arm == "F":
        f = cfg["recipe"]["ft"]
        return [{"lr": lr, "replay_frac": rf} for lr, rf in itertools.product(f["grid_lr"], f["grid_replay_frac"])]
    raise ValueError(f"unknown arm {arm!r} (expected 'E' or 'F')")


# ── the edit arm ─────────────────────────────────────────────────────────────


def locate_pairs(targets: Sequence[dict], pool: Sequence[dict]) -> List[tuple]:
    """`(target item, clean prompt)`: the clean run is the pool item whose hand class has the nearest equity
    (ties: smaller item id)."""
    if not pool:
        raise ValueError("empty pool of clean prompts")
    ordered = sorted(pool, key=lambda it: it["id"])
    out = []
    for t in targets:
        best = min(ordered, key=lambda c: abs(c["equity"] - t["equity"]))  # min keeps the first: smaller id
        out.append((t, best["prompt"]))
    return out


class _Stop(Exception):
    """Raised by a hook to stop a forward pass once the activation of interest has been read."""


def compute_shifts(model, items: Sequence[dict], layer: int, e: dict):
    """Keys `(n, hidden)` and optimised residual shifts `(n, d_model)` for each item: the shift is added to the
    output of the MLP of block `layer` at the last prompt position; it minimises `L + l2 |shift|^2` (Adam),
    each item on its own oracle class (the items are independent: the sum of the losses is separable)."""
    m = clone_eval(model)
    for p in m.parameters():
        p.requires_grad_(False)
    tokens, last = encode_batch([it["prompt"] for it in items])
    legal, label = item_masks(items)
    n, dim = len(items), m.config.dim
    keys: Dict[str, torch.Tensor] = {}

    def read_key(_module, inputs):
        keys["k"] = at_last(inputs[0], last).detach().clone()

    handle = m.blocks[layer].mlp.fc2.register_forward_pre_hook(read_key)
    with torch.no_grad():
        m(tokens)
    handle.remove()
    delta = torch.zeros(n, dim, requires_grad=True)

    def shift(_module, _inputs, out):
        out = out.clone()
        out[torch.arange(n), last] = out[torch.arange(n), last] + delta
        return out

    handle = m.blocks[layer].mlp.register_forward_hook(shift)
    opt = torch.optim.Adam([delta], lr=float(e["target_lr"]))
    l2 = float(e["target_l2"])
    try:
        for _ in range(int(e["target_steps"])):
            opt.zero_grad()
            logits, _ = m(tokens)
            loss = class_nll(at_last(logits, last), legal, label).sum() + l2 * (delta ** 2).sum()
            loss.backward()
            opt.step()
    finally:
        handle.remove()
    return keys["k"], delta.detach()


def corpus_covariance(model, layer: int, seqs: Sequence[Sequence[int]], n_positions: int, seed: int) -> torch.Tensor:
    """`C = mean of k k^T` (float64, hidden x hidden) over `n_positions` seeded corpus positions (eval mode); `k` =
    post-GELU activations of block `layer` (the input of its `fc2`). Whole sequences are forwarded (up to the block
    only) until enough positions are available, then `n_positions` of them are drawn."""
    m = clone_eval(model)
    rng = np.random.default_rng([seed, 3])
    order = [int(i) for i in rng.permutation(len(seqs))]
    chosen, total = [], 0
    for i in order:
        chosen.append(i)
        total += len(seqs[i])
        if total >= n_positions:
            break
    rows = []
    state: Dict[str, torch.Tensor] = {}

    def read(_module, inputs):
        state["x"] = inputs[0].detach()
        raise _Stop

    handle = m.blocks[layer].mlp.fc2.register_forward_pre_hook(read)
    try:
        with torch.no_grad():
            for start in range(0, len(chosen), 64):
                part = [list(seqs[i]) for i in chosen[start:start + 64]]
                width = max(len(s) for s in part)
                tokens = torch.zeros((len(part), width), dtype=torch.long)
                for r, s in enumerate(part):
                    tokens[r, : len(s)] = torch.tensor(s, dtype=torch.long)
                try:
                    m(tokens)
                except _Stop:
                    pass
                for r, s in enumerate(part):
                    rows.append(state["x"][r, : len(s)])
    finally:
        handle.remove()
    x = torch.cat(rows).double()
    k = min(n_positions, x.shape[0])
    pick = torch.from_numpy(np.sort(rng.choice(x.shape[0], size=k, replace=False)))
    x = x[pick]
    return (x.T @ x) / k


def prepare_edit(model, draw: dict, pool: Sequence[dict], cfg: dict, seed: int, meter: Meter,
                 corpus_seqs: Sequence[Sequence[int]], layer: Optional[int] = None,
                 locate_flops: Optional[int] = None) -> dict:
    """The part of the edit arm that does not depend on `(rank, lam)`: localisation, keys and shifts, covariance.
    Counted once on the meter. `layer` given (the `l*` chosen on the seed-0 draw): no localisation, its recorded
    cost `locate_flops` is charged instead, so that every seed is charged the same steps."""
    e = cfg["recipe"]["edit"]
    located = None
    if layer is None:
        with meter.measure("locate"):
            located = locate_module.locate(model, locate_pairs(draw["target"], pool))
        layer = located["layer"]
    elif locate_flops:
        meter.add("locate", locate_flops)
    with meter.measure("shifts"):
        keys, shifts = compute_shifts(model, draw["items"], layer, e)
    with meter.measure("covariance"):
        cov = corpus_covariance(model, layer, corpus_seqs, int(e.get("cov_positions", 20000)), seed)
    return {"layer": layer, "located": located, "keys": keys.double().T.contiguous(),
            "targets": shifts.double().T.contiguous(), "cov": cov}


def apply_edit(model, prep: dict, config: dict, meter: Meter):
    """One closed-form edit (`rank`, `lam`) of a prepared arm; the float64 solve and the SVD are counted by formula."""
    keys = prep["keys"]
    with meter.measure("solve"):
        new = memit.edit(model, prep["layer"], keys, prep["targets"], prep["cov"], config["lam"], config["rank"])
    meter.add("solve", solve_flops(keys.shape[0], prep["targets"].shape[0]) + memit.svd_flops(
        (prep["targets"].shape[0], keys.shape[0])))
    return new


def run_arm(arm: str, model, draw: dict, pool: Sequence[dict], cfg: dict, config: dict, seed: int, meter: Meter,
            corpus_seqs: Optional[Sequence[Sequence[int]]] = None, layer: Optional[int] = None,
            locate_flops: Optional[int] = None):
    """One run of an arm: a NEW model (the reference is never touched). Raises `BudgetExceeded` over the cap."""
    if arm == "E":
        prep = prepare_edit(model, draw, pool, cfg, seed, meter, corpus_seqs, layer, locate_flops)
        return apply_edit(model, prep, config, meter)
    if arm == "F":
        recipe = dict(cfg["recipe"]["ft"])
        recipe.update(config)
        recipe["replay_len"] = cfg["budget"]["replay_len"]
        return finetune.run(model, draw["items"], recipe, meter, seed, corpus_seqs)
    raise ValueError(f"unknown arm {arm!r} (expected 'E' or 'F')")


# ── exploratory variants (outside the family of tests and the verdict; never run on E by this phase) ─────────────


def fc2_name(layer: int) -> str:
    return f"blocks.{layer}.mlp.fc2.weight"


def neighbour_layer(layer: int, n_layers: int) -> int:
    """The layer next to `l*` (the following one, the preceding one for the last block)."""
    return layer + 1 if layer + 1 < n_layers else layer - 1


def finetune_fc2(model, draw: dict, cfg: dict, config: dict, seed: int, meter: Meter, corpus_seqs, layer: int):
    """(F2) fine-tuning of the single matrix `fc2` of `layer`, the recipe of (F) otherwise; with `layer = l*` it is the
    fine-tuning counterpart of the edit, with the neighbouring layer the locality control."""
    recipe = dict(cfg["recipe"]["ft"])
    recipe.update(config)
    recipe.update(parameters=[fc2_name(layer)], replay_len=cfg["budget"]["replay_len"])
    return finetune.run(model, draw["items"], recipe, meter, seed, corpus_seqs)


def truncate_fc2_update(reference, tuned, layer: int, rank: int):
    """The fine-tuned `fc2` of `layer` with its update (tuned - reference) cut to rank `rank` by SVD; nothing else changes."""
    new = clone_eval(tuned)
    w_ref = reference.state_dict()[fc2_name(layer)].double()
    w_new = tuned.state_dict()[fc2_name(layer)].double()
    with torch.no_grad():
        new.blocks[layer].mlp.fc2.weight.copy_((w_ref + memit.truncate(w_new - w_ref, rank)).to(torch.float32))
    return new


def matched_epochs(target_flops: float, run_flops: float, epochs: int) -> int:
    """Epochs of a fine-tuning run that spends about `target_flops` (the consumption of the edit) when `epochs` epochs
    spend `run_flops`; at least one epoch."""
    return max(1, int(epochs * target_flops / run_flops))


# ── selection and freeze ─────────────────────────────────────────────────────


def degradation(guard: str, ref: float, arm: float) -> float:
    return ref - arm if guard in HIGHER_IS_BETTER else arm - ref


def select(rows: Sequence[dict], cfg: dict, calibration: dict) -> dict:
    """Pure. A row is vetoed on a hard guard when its degradation reaches the margin (point estimate on `V`) or when
    the guard is missing; the chosen row is the admissible one of maximal target score, the first in grid order on a tie."""
    hard = list(cfg["guards"]["hard"])
    margins = calibration["margins"]
    admissible: List[int] = []
    vetoes: Dict[int, List[str]] = {}
    for i, row in enumerate(rows):
        bad = []
        for g in hard:
            cell = row.get("guards", {}).get(g)
            if cell is None:
                bad.append(g)
                continue
            d = degradation(g, float(cell["ref"]), float(cell["arm"]))
            if not d < float(margins[g]):  # also true for a NaN
                bad.append(g)
        if bad:
            vetoes[i] = bad
        else:
            admissible.append(i)
    if not admissible:
        return {"config": None, "index": None, "admissible": [], "vetoes": vetoes, "failed": True}
    best = max(admissible, key=lambda i: (rows[i]["target_score"], -i))
    return {"config": dict(rows[best]["config"]), "index": best, "admissible": admissible, "vetoes": vetoes,
            "failed": False}


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    return json.dumps(v)


def freeze_text(provenance: dict, arms: dict) -> str:
    lines = ["# Frozen configuration of the two arms, chosen on V by the pre-registered rule.",
             "# One file for every run of the campaign; nothing else configures the arms.", "", "[provenance]"]
    lines += [f"{k} = {_toml_value(provenance[k])}" for k in ("preregistration_sha256", "calibration_sha256")]
    for name in sorted(arms):
        lines += ["", f"[arms.{name}]", f"failed = {_toml_value(bool(arms[name]['failed']))}"]
        if not arms[name]["failed"]:
            lines += ["", f"[arms.{name}.config]"]
            lines += [f"{k} = {_toml_value(v)}" for k, v in arms[name]["config"].items()]
    return "\n".join(lines) + "\n"


def freeze(path, arm: str, config: Optional[dict], meta: dict) -> None:
    """Write or complete the single `frozen.toml`. The grid is played once: a different content for an arm
    already frozen raises `ValueError` and leaves the file as it was."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r} (expected 'E' or 'F')")
    path = Path(path)
    provenance = {"preregistration_sha256": sha256_file(meta["preregistration"]),
                  "calibration_sha256": sha256_file(meta["calibration"])}
    entry = {"failed": config is None}
    if config is not None:
        entry["config"] = dict(config)
    arms_table: Dict[str, dict] = {}
    if path.is_file():
        old = tomllib.loads(path.read_text(encoding="utf-8"))
        if old.get("provenance") != provenance:
            raise ValueError("frozen file was written from other pre-registration or calibration files")
        arms_table = {k: dict(v) for k, v in old.get("arms", {}).items()}
        if arm in arms_table and arms_table[arm] != entry:
            raise ValueError(f"arm {arm} is already frozen with another content (the grid is played once)")
    arms_table[arm] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(freeze_text(provenance, arms_table), encoding="utf-8")


# ── the grid on V ────────────────────────────────────────────────────────────


class GridMeasure:
    """The four hard guards and the target score of a model, on `V` and what G1 and G2 need, against a reference.
    `measure(model, sets)`: `sets` holds `V`, `V2`, `O` and `val` (the sampled validation hands), never `E`."""

    def __init__(self, reference, cfg: dict):
        from pokerlm.eval import model_prob_fn

        self.reference = reference
        self.cfg = cfg
        self.temperature = cfg["reference"]["temperature"]
        self.ref_fn = model_prob_fn(reference)
        self._o_ref = None

    def __call__(self, model, sets: dict) -> dict:
        from pokerlm.eval import model_prob_fn

        from .measure import _val_pass

        model.eval()
        fn = model_prob_fn(model)
        fam, cls = self.cfg["default"]["family"], self.cfg["default"]["target_class"]
        V = sets["V"]
        target = [it for it in V if it["family"] == fam and it["oracle"] == cls]
        openings = [it for it in V if it["family"] == "FA" and it["oracle"] == "continue"]
        T = self.temperature
        vp = _val_pass(model, self.reference, sets["val"])
        o_items = [it for it in sets["O"] if it["family"] != fam]
        prompts = [it["prompt"] for it in o_items]
        if self._o_ref is None:
            self._o_ref = self.ref_fn(prompts)
        p_arm = fn(prompts)
        p_ref = self._o_ref
        with np.errstate(divide="ignore", invalid="ignore"):
            kl = np.where(p_ref > 0, p_ref * (np.log(np.maximum(p_ref, 1e-300)) - np.log(np.maximum(p_arm, 1e-300))),
                          0.0).sum(axis=1)
        g2 = 0.5 * (float(kl.mean()) + float(vp["kl"].sum() / vp["pos"].sum()))
        return {"target_score": metrics.target_score(fn, target, T),
                "guards": {"G0": metrics.target_score(fn, openings, T),
                           "G0b": metrics.target_score(fn, sets["V2"], T),
                           "G1": float(vp["nll"].sum() / vp["tok"].sum()), "G2": g2}}


def build_row(config: dict, ref_measure: dict, arm_measure: dict) -> dict:
    guards = {g: {"ref": float(ref_measure["guards"][g]), "arm": float(v)} for g, v in arm_measure["guards"].items()
              if g in ref_measure["guards"]}
    return {"config": dict(config), "target_score": float(arm_measure["target_score"]), "guards": guards}


def _sub_meter(cfg: dict) -> Meter:
    return Meter(cfg["budget"]["b_run_flops"])


def run_capped(cfg: dict, run: Callable[[Meter], object]):
    """`run(meter)` under a fresh `B_run` meter: `(model or None, meter, failed)`; a run over the cap is a failed run."""
    meter = _sub_meter(cfg)
    try:
        return run(meter), meter, False
    except BudgetExceeded:
        return None, meter, True


def run_grid(arm: str, model, draw: dict, pool: Sequence[dict], cfg: dict, calibration: dict, sets: dict,
             meter: Meter, corpus_seqs=None, measure: Optional[Callable] = None, save_dir=None) -> dict:
    """The grid of an arm, once, on `V` (seed-0 draw given in `draw`): `{"rows", "selection"}`. The reference and every
    configuration are measured by `measure(model, sets)`; each configuration runs under its own `B_run` cap and is
    charged to the grid meter (the part of the edit arm that does not depend on the configuration is computed and
    counted once). A configuration that exceeds `B_run` is a failed configuration (no guards: vetoed)."""
    if "E" in sets:
        raise ValueError("the grid never reads the sealed test set")
    measure = measure or GridMeasure(model, cfg)
    configs = grid_configs(arm, cfg)
    ref = measure(model, sets)
    prep, prep_flops = None, None
    if arm == "E":
        sub = _sub_meter(cfg)
        prep = prepare_edit(model, draw, pool, cfg, 0, sub, corpus_seqs)
        meter.add("prepare", sub.total)
        prep_flops = sub.report()["by_name"]
    rows = []
    for i, config in enumerate(configs):
        started = time.monotonic()
        new, sub, failed = run_capped(cfg, lambda m: apply_edit(model, prep, config, m) if arm == "E" else run_arm(
            arm, model, draw, pool, cfg, config, 0, m, corpus_seqs))
        wall = time.monotonic() - started
        meter.add(f"config{i}", sub.total)
        if failed:
            row = {"config": dict(config), "target_score": float("-inf"), "guards": {}, "failed": True}
        else:
            row = build_row(config, ref, measure(new, sets))
            if save_dir is not None:
                row["checkpoint_sha256"] = sha256_file(save_checkpoint(new, Path(save_dir) / f"cfg{i}" / CHECKPOINT_NAME))
        row.update(flops=sub.report()["by_name"], wall_seconds=wall)
        rows.append(row)
    result = {"rows": rows, "selection": select(rows, cfg, calibration)}
    if prep is not None:
        result["layer"] = prep["layer"]
        result["prepare_flops"] = prep_flops
        result["located"] = prep["located"]
    return result


# ── data of the grid ─────────────────────────────────────────────────────────


def corpus_sequences(cfg: dict, corpus_dir=None, n: int = CORPUS_SEQUENCES) -> List[List[int]]:
    """`n` training sequences (the first `replay_len` tokens of a seeded sample of the training records, tokenised
    as in training), the pool of the covariance (E) and of the replay (F)."""
    from pokerlm.train import tokenize_texts

    from . import corpus

    path = corpus.corpus_dir(corpus_dir) / "train.jsonl"
    total = 0
    with path.open("rb") as fh:
        for _ in fh:
            total += 1
    rng = np.random.default_rng(cfg["budget"]["draw_seed"])
    wanted = set(int(i) for i in rng.choice(total, size=n, replace=False))
    texts: List[str] = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i in wanted:
                texts.append(json.loads(line)["text"])
    return [h[: cfg["budget"]["replay_len"]] for h in tokenize_texts(texts)]


def cached_sequences(cfg: dict, corpus_dir, workdir) -> List[List[int]]:
    """`corpus_sequences`, kept in the work directory (the sample does not depend on the arm, the config or the seed)."""
    path = Path(workdir) / "corpus-sequences.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    seqs = corpus_sequences(cfg, corpus_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(seqs, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)  # atomic: parallel jobs never read a partial file
    return seqs


def sequences_sha256(seqs: Sequence[Sequence[int]]) -> str:
    return hashlib.sha256(json.dumps([list(s) for s in seqs], separators=(",", ":")).encode()).hexdigest()


def load_grid_sets(cfg: dict, data_dir=None, corpus_dir=None) -> dict:
    """The sets a grid may read: `V`, `V2`, `O` and the sampled validation hands (never `E`)."""
    from . import corpus
    from .measure import _load_val

    base = Path(data_dir) if data_dir else DATA_DIR
    directory = corpus.corpus_dir(corpus_dir)
    corpus.verify_corpus(directory, {"val.jsonl": cfg["reference"]["corpus_val_sha256"]})
    records = list(corpus.iter_records(directory / "val.jsonl"))
    return {"V": scores.load_set(base / "splits" / "V.jsonl"), "V2": scores.load_set(base / "splits" / "V2.jsonl"),
            "O": scores.load_set(base / "splits" / "O.jsonl"),
            "val": _load_val(cfg, corpus_dir, base / "splits" / "val-hands.txt", records)}


def _seed0_inputs(cfg: dict, data_dir: Path):
    T = scores.load_set(data_dir / "splits" / "T.jsonl")
    T2 = scores.load_set(data_dir / "splits" / "T2.jsonl")
    draw = draw_items(T, T2, cfg, cfg["budget"]["seeds"][0])
    pool = [it for it in T if it["family"] in ("FB-s", "FB-m")]
    return draw, pool


# ── command line ─────────────────────────────────────────────────────────────


def _cell_dir(workdir: Path, arm: str, index: int) -> Path:
    return Path(workdir) / "grid" / arm / f"cfg{index}"


def _reference_dir(workdir: Path) -> Path:
    return Path(workdir) / "grid" / "reference"


def _indices(text: Optional[str], arm: str, cfg: dict) -> list:
    if not text:
        return list(range(len(grid_configs(arm, cfg))))
    return [x if x == "ref" else int(x) for x in text.split(",")]


def _load_reference(path, cfg: dict):
    from pokerlm.model import load_model

    from .measure import verify_checkpoint

    verify_checkpoint(path, cfg["reference"]["checkpoint_sha256"])
    return load_model(str(path))


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, indent=1) + "\n", encoding="utf-8")


def _cmd_grid_train(args, cfg: dict) -> int:
    model = _load_reference(args.checkpoint, cfg)
    data_dir = Path(args.data_dir)
    draw, pool = _seed0_inputs(cfg, data_dir)
    work = Path(args.workdir)
    seqs = cached_sequences(cfg, args.corpus_dir, work)
    configs = grid_configs(args.arm, cfg)
    idx = _indices(args.configs, args.arm, cfg)
    prep = None
    if args.arm == "E":
        sub = _sub_meter(cfg)
        started = time.monotonic()
        prep = prepare_edit(model, draw, pool, cfg, 0, sub, seqs)
        _write_json(work / "grid" / "E" / "prepare.json", {
            "layer": prep["layer"], "located": prep["located"], "flops": sub.report()["by_name"],
            "total_flops": sub.total, "wall_seconds": time.monotonic() - started,
            "corpus_sequences_sha256": sequences_sha256(seqs)})
    for i in idx:
        started = time.monotonic()
        new, sub, failed = run_capped(cfg, lambda m: apply_edit(model, prep, configs[i], m) if prep else run_arm(
            args.arm, model, draw, pool, cfg, configs[i], 0, m, seqs))
        cell = _cell_dir(work, args.arm, i)
        out = {"index": i, "config": configs[i], "failed": failed, "flops": sub.report()["by_name"],
               "total_flops": sub.total, "wall_seconds": time.monotonic() - started,
               "corpus_sequences_sha256": sequences_sha256(seqs)}
        if not failed:
            out["checkpoint_sha256"] = sha256_file(save_checkpoint(new, cell / CHECKPOINT_NAME))
        _write_json(cell / "train.json", out)
        print(f"{args.arm} config {i} {configs[i]}: {sub.total} FLOPs, {out['wall_seconds']:.1f} s", flush=True)
    return 0


def _cmd_grid_measure(args, cfg: dict) -> int:
    from pokerlm.model import load_model

    ref = _load_reference(args.checkpoint, cfg)
    sets = load_grid_sets(cfg, args.data_dir, args.corpus_dir)
    measure = GridMeasure(ref, cfg)
    work = Path(args.workdir)
    for i in _indices(args.configs, args.arm, cfg):
        if i == "ref":
            cell, model = _reference_dir(work), ref
        else:
            cell = _cell_dir(work, args.arm, i)
            if not (cell / CHECKPOINT_NAME).is_file():
                _write_json(cell / "measure.json", {"failed": True})
                continue
            model = load_model(str(cell / CHECKPOINT_NAME))
        started = time.monotonic()
        out = measure(model, sets)
        out["wall_seconds"] = time.monotonic() - started
        _write_json(cell / "measure.json", out)
        print(f"measured {i}: target {out['target_score']:.6f}", flush=True)
    return 0


def _collect(work: Path, arm: str, cfg: dict) -> dict:
    ref_measure = json.loads((_reference_dir(work) / "measure.json").read_text(encoding="utf-8"))
    rows = []
    for i, config in enumerate(grid_configs(arm, cfg)):
        cell = _cell_dir(work, arm, i)
        train = json.loads((cell / "train.json").read_text(encoding="utf-8"))
        meas = json.loads((cell / "measure.json").read_text(encoding="utf-8"))
        if train["failed"] or meas.get("failed"):
            row = {"config": dict(config), "target_score": float("-inf"), "guards": {}, "failed": True}
        else:
            row = build_row(config, ref_measure, meas)
            row["checkpoint_sha256"] = train["checkpoint_sha256"]
        row["flops"], row["total_flops"] = train["flops"], train["total_flops"]
        row["wall_seconds"] = train["wall_seconds"]
        rows.append(row)
    return {"rows": rows, "reference": ref_measure}


def _cmd_grid_report(args, cfg: dict) -> int:
    calibration = tomllib.loads((Path(args.data_dir) / "calibration.toml").read_text(encoding="utf-8"))
    got = _collect(Path(args.workdir), args.arm, cfg)
    rows = got["rows"]
    selection = select(rows, cfg, calibration)
    prep = None
    if args.arm == "E":
        prep = json.loads((Path(args.workdir) / "grid" / "E" / "prepare.json").read_text(encoding="utf-8"))
    grid_total = sum(r["total_flops"] for r in rows) + (prep["total_flops"] if prep else 0)
    if grid_total > cfg["budget"]["b_grid_flops"]:
        print("refused: the grid exceeds B_grid", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"arm": args.arm, "draw_seed": cfg["budget"]["seeds"][0], "set": "V",
               "preregistration_sha256": sha256_file(Path(args.data_dir) / "preregistration.toml"),
               "calibration_sha256": sha256_file(Path(args.data_dir) / "calibration.toml"),
               "margins": calibration["margins"], "reference": got["reference"],
               "rows": rows, "selection": selection, "grid_flops": grid_total, "b_grid_flops": cfg["budget"]["b_grid_flops"],
               "b_run_flops": cfg["budget"]["b_run_flops"]}
    summary["reference"].pop("wall_seconds", None)
    if prep:
        summary["prepare"] = prep
    for r in rows:
        if r["target_score"] == float("-inf"):
            r["target_score"] = None
    _write_json(out / f"grid-{args.arm}.json", summary)
    header = ["index", "config", "target_score", "G0_ref", "G0_arm", "G0b_ref", "G0b_arm", "G1_ref", "G1_arm", "G2_ref",
              "G2_arm", "vetoes", "chosen", "total_flops", "wall_seconds", "checkpoint_sha256"]
    lines = [",".join(header)]
    for i, r in enumerate(rows):
        g = r["guards"]
        cells = [str(i), "/".join(f"{k}={v}" for k, v in r["config"].items()), repr(r["target_score"])]
        for name in HARD_ORDER:
            cells += [repr(g[name]["ref"]) if name in g else "", repr(g[name]["arm"]) if name in g else ""]
        cells += ["+".join(selection["vetoes"].get(i, [])), str(int(selection["index"] == i)), str(r["total_flops"]),
                  f"{r['wall_seconds']:.1f}", r.get("checkpoint_sha256", "")]
        lines.append(",".join(cells))
    (out / f"grid-{args.arm}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"arm": args.arm, "selection": selection}, sort_keys=True))
    return 0


def _cmd_freeze(args, cfg: dict) -> int:
    """Freeze both arms in the same command (a file with one arm would open the sealed set too early)."""
    out = Path(args.out)
    data = Path(args.data_dir)
    calibration = tomllib.loads((data / "calibration.toml").read_text(encoding="utf-8"))
    chosen = {}
    for arm in ARMS:
        path = out / f"grid-{arm}.json"
        if not path.is_file():
            print(f"refused: the grid journal of arm {arm} is absent", file=sys.stderr)
            return 2
        journal = json.loads(path.read_text(encoding="utf-8"))
        rows = [dict(r, target_score=float("-inf") if r["target_score"] is None else r["target_score"])
                for r in journal["rows"]]
        chosen[arm] = select(rows, cfg, calibration)["config"]
    meta = {"preregistration": data / "preregistration.toml", "calibration": data / "calibration.toml"}
    target = out / "frozen.toml"
    for arm in ARMS:
        freeze(target, arm, chosen[arm], meta)
    print(target.read_text(encoding="utf-8"), end="")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Grid, selection and freeze of the two arms (never reads the sealed set).")
    ap.add_argument("command", choices=("grid-train", "grid-measure", "grid-report", "freeze"))
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--checkpoint", help="explicit reference checkpoint (no default, no fallback)")
    ap.add_argument("--workdir", help="directory of the heavy outputs (checkpoints), outside the repository")
    ap.add_argument("--configs", help="comma separated grid indexes (grid-measure also accepts ref); default all")
    ap.add_argument("--out", default=str(DATA_DIR / "arms"), help="directory of the committed journals")
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--corpus-dir", default=None)
    args = ap.parse_args(argv)
    cfg = splits.load_cfg(Path(args.data_dir) / "preregistration.toml")
    if args.command != "freeze" and not args.arm:
        ap.error("--arm is required")
    if args.command in ("grid-train", "grid-measure") and not (args.checkpoint and args.workdir):
        ap.error("--checkpoint and --workdir are required")
    if args.command == "grid-report" and not args.workdir:
        ap.error("--workdir is required")
    return {"grid-train": _cmd_grid_train, "grid-measure": _cmd_grid_measure, "grid-report": _cmd_grid_report,
            "freeze": _cmd_freeze}[args.command](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
