"""Exploratory variants of the fine-tuning arm: outside the family of tests, outside the verdict.

Run only after the verdict of `analyze decide` is committed. Three variants, each on the three seeds,
with the frozen configuration of arm F (nothing is chosen again):

* `F2`      fine-tuning of the single matrix `fc2` of the located layer l* (the counterpart of the edit);
* `F2-rank` the update of `F2` cut to the rank of the edit by a truncated SVD;
* `F2-next` fine-tuning of the single matrix `fc2` of the neighbouring layer (locality control).

The fine-tuning at the consumption of the edit is not run: the consumptions differ by less than 3 times
(the pre-registered condition for that variant).

Each variant and seed reads `E` through `scores.read_E` (logged, with a command that starts with
`exploratory`), and gets the cheap guards G0, G0b, G1, G2 and G8 (point estimates, no test, no margin).
Heavy outputs (checkpoints) stay in the work directory; the committed result is `exploratory.json`::

    python -m pokerlm.weightedit.exploratory --checkpoint CKPT --workdir DIR
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

from . import arms as arms_module, measure, scores, splits
from ._common import save_checkpoint

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "weight-edit"
VARIANTS = ("F2", "F2-rank", "F2-next")
SEEDS = (0, 1, 2)
GUARDS = ("G0", "G0b", "G1", "G2", "G8")


def main(argv=None) -> int:
    from pokerlm.eval import model_prob_fn
    from pokerlm.model import load_model

    ap = argparse.ArgumentParser(description="Exploratory variants of the fine-tuning arm, outside the verdict.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--corpus-dir", default=None)
    args = ap.parse_args(argv)
    data = Path(args.data_dir)
    cfg = splits.load_cfg(data / "preregistration.toml")
    frozen = tomllib.loads((data / scores.FROZEN).read_text(encoding="utf-8"))
    config = frozen["arms"]["F"]["config"]
    rank = int(frozen["arms"]["E"]["config"]["rank"])
    grid = json.loads((data / "arms" / "grid-E.json").read_text(encoding="utf-8"))
    layer = int(grid["prepare"]["layer"])
    ref_path = measure.verify_checkpoint(args.checkpoint, cfg["reference"]["checkpoint_sha256"])
    reference = load_model(str(ref_path))
    T = scores.load_set(data / "splits" / "T.jsonl")
    T2 = scores.load_set(data / "splits" / "T2.jsonl")
    seqs = arms_module.cached_sequences(cfg, args.corpus_dir, Path(args.workdir))
    n_layers = len(reference.blocks)
    next_layer = arms_module.neighbour_layer(layer, n_layers)
    ref_rows = {r["id"]: r for r in scores.read_csv(data / "runs" / "reference" / "items.csv")}
    out = {"layer": layer, "neighbour_layer": next_layer, "rank": rank, "config": config, "runs": {}}
    for seed in SEEDS:
        draw = arms_module.draw_items(T, T2, cfg, seed)
        trained = {}
        for variant in VARIANTS:
            if variant == "F2-rank":
                continue
            lay = next_layer if variant == "F2-next" else layer
            model, meter, failed = arms_module.run_capped(cfg, lambda m, lay=lay: arms_module.finetune_fc2(
                reference, draw, cfg, config, seed, m, seqs, lay))
            trained[variant] = (model, meter, failed, lay)
        if trained["F2"][0] is not None:
            truncated = arms_module.truncate_fc2_update(reference, trained["F2"][0], layer, rank)
            trained["F2-rank"] = (truncated, trained["F2"][1], False, layer)
        for variant in VARIANTS:
            model, meter, failed, lay = trained.get(variant, (None, None, True, None))
            name = f"{variant}-{seed}"
            if model is None:
                out["runs"][name] = {"failed": True}
                continue
            ckpt = save_checkpoint(model, Path(args.workdir) / "exploratory" / name / "model.ckpt")
            items = scores.read_E(data, f"exploratory {variant} seed {seed}")
            rows = scores.score_rows(model_prob_fn(model), items, cfg["reference"]["temperature"])
            gain = {}
            for fam in sorted({r["family"] for r in rows}):
                d = [float(r["score_t08"]) - float(ref_rows[r["id"]]["score_t08"]) for r in rows if r["family"] == fam]
                gain[fam] = {"items": len(d), "mean_diff_t08": float(np.mean(d))}
            guards = measure.measure_all(ckpt, cfg, guards=GUARDS, workdir=Path(args.workdir) / "exploratory" / name,
                                         reference=Path(args.checkpoint), data_dir=data, corpus_dir=args.corpus_dir,
                                         run_id=name.replace("-", ""))
            summary = {k: ({a: b for a, b in v.items() if a != "rows"} if isinstance(v, dict) else v)
                       for k, v in guards.items()}
            out["runs"][name] = {"variant": variant, "seed": seed, "layer": lay, "failed": False,
                                 "checkpoint_sha256": measure.sha256_file(ckpt),
                                 "total_flops": meter.total, "target_gain_and_other_families": gain,
                                 "guards": summary}
    (data / "exploratory.json").write_text(json.dumps(out, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
