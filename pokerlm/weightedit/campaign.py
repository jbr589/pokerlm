"""The campaign: the single script of the last phase (3 seeds x 2 arms + the reference, measured on `E`).

Nothing here runs before `arms/frozen.toml` holds **both** arms (a file with one arm would open the
sealed set too early): a file without the sections `arms.E` and `arms.F`, or written from other
pre-registration or calibration files than the committed ones, is refused (exit code 2). `E` is read
through `scores.read_E` only, once per arm and seed and once for the reference, and every read is
logged with the SHA-256 of `frozen.toml` (`e-reads.jsonl`).

Jobs (one process each, `OMP_NUM_THREADS=1`, run in parallel; each writes its outputs last, so a rerun
skips what is done and is idempotent):

* `train`   arm x seed : the frozen configuration trained on the draw of that seed under `B_run`
            (checkpoint in the work directory, never committed; FLOPs and wall time in `train.json`);
* `score`   arm x seed, reference : the item scores on `E` (`items.csv`), one read of `E`;
* `guards`  arm x seed, reference : `measure_all` (G0-G8) into `measure.json`, `guard-rows.csv` ...;
* `meta.json` is written last by the `guards` job, and is its done marker: SHA-256 of the checkpoint, of `frozen.toml`, of the pre-registration, FLOPs, time.

A run that exceeds `B_run` is a failed run: no checkpoint, `failed` in its `train.json`, no later job
for it. Command::

    python -m pokerlm.weightedit.campaign run --checkpoint CKPT --workdir DIR [--jobs 14] [--out data/weight-edit/runs]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Dict, List, Sequence

from . import arms as arms_module, measure, scores, splits

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "weight-edit"
ARMS = arms_module.ARMS
REFERENCE = "reference"


def _refuse(message: str) -> None:
    print(f"refused: {message}", file=sys.stderr)
    raise SystemExit(2)


def load_frozen(data_dir) -> dict:
    """The frozen file of `data_dir`, checked: both arms present, written from the committed files."""
    base = Path(data_dir)
    path = base / scores.FROZEN
    if not path.is_file():
        _refuse("the frozen configuration file is absent")
    frozen = tomllib.loads(path.read_text(encoding="utf-8"))
    for arm in ARMS:
        if arm not in frozen.get("arms", {}):
            _refuse(f"the frozen file has no section for arm {arm}: both arms must be frozen in one command")
        entry = frozen["arms"][arm]
        if "failed" not in entry or (not entry["failed"] and "config" not in entry):
            _refuse(f"the frozen section of arm {arm} is incomplete")
    prov = frozen.get("provenance", {})
    for key, name in (("preregistration_sha256", "preregistration.toml"), ("calibration_sha256", "calibration.toml")):
        if prov.get(key) != measure.sha256_file(base / name):
            _refuse(f"the frozen file was written from another {name}")
    return frozen


def run_name(arm: str, seed: int) -> str:
    return f"{arm}-{seed}"


def plan(frozen: dict, seeds: Sequence[int], arm_names: Sequence[str] = ARMS) -> Dict[str, List[dict]]:
    """The two stages of jobs: stage 1 trains (and measures the reference), stage 2 measures what stage 1 made.
    An arm frozen as failed has no run (it passes nothing)."""
    stage1: List[dict] = [{"kind": "score", "name": REFERENCE, "arm": None, "seed": None},
                          {"kind": "guards", "name": REFERENCE, "arm": None, "seed": None}]
    stage2: List[dict] = []
    for arm in arm_names:
        if frozen["arms"][arm]["failed"]:
            continue
        for seed in seeds:
            stage1.append({"kind": "train", "name": run_name(arm, seed), "arm": arm, "seed": seed})
            stage2.append({"kind": "score", "name": run_name(arm, seed), "arm": arm, "seed": seed})
            stage2.append({"kind": "guards", "name": run_name(arm, seed), "arm": arm, "seed": seed})
    return {"stage1": stage1, "stage2": stage2}


def output_of(job: dict, out_dir: Path, workdir: Path) -> Path:
    """The file whose existence means the job is done (written last)."""
    if job["kind"] == "train":
        return Path(workdir) / "runs" / job["name"] / "train.json"
    if job["kind"] == "score":
        return Path(out_dir) / job["name"] / "items.csv"
    return Path(out_dir) / job["name"] / "meta.json"  # written last


def pending(jobs: Sequence[dict], out_dir: Path, workdir: Path) -> List[dict]:
    return [j for j in jobs if not output_of(j, out_dir, workdir).is_file()]


def _command(job: dict, args) -> List[str]:
    cmd = [sys.executable, "-m", "pokerlm.weightedit.campaign", "job", job["kind"], "--name", job["name"],
           "--checkpoint", str(args.checkpoint), "--workdir", str(args.workdir), "--out", str(args.out),
           "--data-dir", str(args.data_dir)]
    if job["arm"]:
        cmd += ["--arm", job["arm"], "--seed", str(job["seed"])]
    if args.corpus_dir:
        cmd += ["--corpus-dir", str(args.corpus_dir)]
    return cmd


def _launch(job: dict, args) -> int:
    log = Path(args.workdir) / "logs" / f"{job['kind']}-{job['name']}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with log.open("ab") as fh:
        return subprocess.call(_command(job, args), stdout=fh, stderr=subprocess.STDOUT, env=env)


def _run_stage(jobs: Sequence[dict], args) -> List[str]:
    todo = pending(jobs, Path(args.out), Path(args.workdir))
    failed: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for job, code in zip(todo, pool.map(lambda j: _launch(j, args), todo)):
            print(f"{job['kind']} {job['name']}: exit {code}", flush=True)
            if code != 0:
                failed.append(f"{job['kind']} {job['name']}")
    return failed


# ── the jobs ─────────────────────────────────────────────────────────────────


def _train_job(args, cfg: dict, frozen: dict) -> int:
    import json as _json

    from pokerlm.model import load_model

    data = Path(args.data_dir)
    run = Path(args.workdir) / "runs" / args.name
    ref_path = measure.verify_checkpoint(args.checkpoint, cfg["reference"]["checkpoint_sha256"])
    model = load_model(str(ref_path))
    T = scores.load_set(data / "splits" / "T.jsonl")
    T2 = scores.load_set(data / "splits" / "T2.jsonl")
    draw = arms_module.draw_items(T, T2, cfg, args.seed)
    pool = [it for it in T if it["family"] in ("FB-s", "FB-m")]
    seqs = arms_module.cached_sequences(cfg, args.corpus_dir, Path(args.workdir))
    config = frozen["arms"][args.arm]["config"]
    layer = locate_flops = None
    if args.arm == "E":
        journal = _json.loads((data / "arms" / "grid-E.json").read_text(encoding="utf-8"))
        layer = journal["prepare"]["layer"]
        locate_flops = journal["prepare"]["flops"]["locate"]
    started = time.monotonic()
    out = {"arm": args.arm, "seed": args.seed, "config": config}
    if layer is not None:
        out["layer"] = layer
    new, meter, out["failed"] = arms_module.run_capped(cfg, lambda m: arms_module.run_arm(
        args.arm, model, draw, pool, cfg, config, args.seed, m, seqs, layer, locate_flops))
    out.update(flops=meter.report()["by_name"], total_flops=meter.total, cap_flops=meter.cap_flops,
               wall_seconds=time.monotonic() - started, corpus_sequences_sha256=arms_module.sequences_sha256(seqs),
               draw_ids_sha256=_ids_sha(draw["items"]))
    if new is not None:
        out["checkpoint_sha256"] = arms_module.sha256_file(
            arms_module.save_checkpoint(new, run / arms_module.CHECKPOINT_NAME))
    arms_module._write_json(run / "train.json", out)
    return 0


def _ids_sha(items: Sequence[dict]) -> str:
    import hashlib

    return hashlib.sha256("\n".join(it["id"] for it in items).encode()).hexdigest()


def _checkpoint_of(args) -> Path:
    if args.name == REFERENCE:
        return Path(args.checkpoint)
    return Path(args.workdir) / "runs" / args.name / arms_module.CHECKPOINT_NAME


def _score_job(args, cfg: dict) -> int:
    """The only job that reads `E`, through `scores.read_E` (logged with the SHA-256 of `frozen.toml`)."""
    from pokerlm.eval import model_prob_fn
    from pokerlm.model import load_model

    ckpt = _checkpoint_of(args)
    if args.name == REFERENCE:
        measure.verify_checkpoint(ckpt, cfg["reference"]["checkpoint_sha256"])
    elif not ckpt.is_file():
        return 0  # a failed run: nothing to score
    model = load_model(str(ckpt))
    items = scores.read_E(args.data_dir, f"campaign score --name {args.name}")
    rows = scores.score_rows(model_prob_fn(model), items, cfg["reference"]["temperature"])
    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    scores.write_csv(out / "items.csv", rows, ["id", "cluster", "family", "oracle", "score_t08", "score_t1"])
    return 0


def _guards_job(args, cfg: dict) -> int:
    ckpt = _checkpoint_of(args)
    ref = Path(args.checkpoint)
    if args.name == REFERENCE:
        measure.verify_checkpoint(ckpt, cfg["reference"]["checkpoint_sha256"])
    elif not ckpt.is_file():
        return 0
    work = Path(args.workdir) / "runs" / args.name
    result = measure.measure_all(ckpt, cfg, workdir=work, reference=ref, data_dir=args.data_dir,
                                 corpus_dir=args.corpus_dir, run_id=args.name.replace("-", ""))
    out = Path(args.out) / args.name
    measure.write_outputs(result, out, cfg, [], ckpt, args.data_dir)
    train = work / "train.json"
    meta = {"name": args.name, "checkpoint_sha256": measure.sha256_file(ckpt)}
    if train.is_file():
        info = json.loads(train.read_text(encoding="utf-8"))
        meta.update({k: info[k] for k in ("arm", "seed", "config", "total_flops", "cap_flops", "flops", "wall_seconds",
                                          "draw_ids_sha256", "corpus_sequences_sha256") if k in info})
        if "layer" in info:
            meta["layer"] = info["layer"]
    data = Path(args.data_dir)
    if (data / "arms" / "grid-E.json").is_file():
        meta["grid_E_journal_sha256"] = measure.sha256_file(data / "arms" / "grid-E.json")
    meta.update(frozen_sha256=measure.sha256_file(data / scores.FROZEN),
                preregistration_sha256=measure.sha256_file(data / "preregistration.toml"),
                calibration_sha256=measure.sha256_file(data / "calibration.toml"))
    arms_module._write_json(out / "meta.json", meta)
    return 0


def _job_main(args) -> int:
    data = Path(args.data_dir)
    cfg = splits.load_cfg(data / "preregistration.toml")
    frozen = load_frozen(data)
    if args.kind == "train":
        return _train_job(args, cfg, frozen)
    if args.kind == "score":
        return _score_job(args, cfg)
    return _guards_job(args, cfg)


def _run_main(args) -> int:
    data = Path(args.data_dir)
    cfg = splits.load_cfg(data / "preregistration.toml")
    frozen = load_frozen(data)  # exit 2 before anything starts
    measure.verify_checkpoint(args.checkpoint, cfg["reference"]["checkpoint_sha256"])
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else list(cfg["budget"]["seeds"])
    if seeds != list(cfg["budget"]["seeds"]):
        _refuse(f"the campaign runs the pre-registered seeds {list(cfg['budget']['seeds'])}, not {seeds}")
    stages = plan(frozen, seeds)
    for arm in ARMS:
        if frozen["arms"][arm]["failed"]:
            print(f"arm {arm} is frozen as failed: no run, it passes nothing", flush=True)
    failed = _run_stage(stages["stage1"], args) + _run_stage(stages["stage2"], args)
    print("frozen sha256", measure.sha256_file(data / scores.FROZEN),
          "preregistration sha256", measure.sha256_file(data / "preregistration.toml"), flush=True)
    if failed:
        print("failed jobs:", ", ".join(failed), file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Campaign: both frozen arms x 3 seeds + the reference, measured on E.")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("run", "job"):
        p = sub.add_parser(name)
        p.add_argument("--checkpoint", required=True, help="explicit reference checkpoint (no default, no fallback)")
        p.add_argument("--workdir", required=True, help="heavy outputs (checkpoints, league journals, logs), outside the repository")
        p.add_argument("--out", default=str(DATA_DIR / "runs"), help="committed outputs: one directory per run")
        p.add_argument("--data-dir", default=str(DATA_DIR))
        p.add_argument("--corpus-dir", default=None)
        if name == "run":
            p.add_argument("--jobs", type=int, default=14)
            p.add_argument("--seeds", default=None, help="only the pre-registered seeds are accepted (kept for explicitness)")
        else:
            p.add_argument("kind", choices=("train", "score", "guards"))
            p.add_argument("--name", required=True)
            p.add_argument("--arm", choices=ARMS)
            p.add_argument("--seed", type=int)
    args = ap.parse_args(argv)
    return _run_main(args) if args.command == "run" else _job_main(args)


if __name__ == "__main__":
    sys.exit(main())
