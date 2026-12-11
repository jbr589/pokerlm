"""`python -m pokerlm.distill campaign <step>`: calibrate, time-steps, grid, train-final, verdict, exploratory, league-report.

Every step is resumable and never run by an agent in the foreground when long (they are gates of the orchestrator).
`grid` appends one row per configuration to `data/distill/runs/grid.jsonl` and, with `--resume`, skips the rows
already there. T is read only through `reads.read_t` (the seal, the journal, one verdict read per tier and seed).
Imitation test of the solver, not a promise of playing strength.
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
from typing import Dict, List

import numpy as np

REF_SHA = "264d9a1c127c6c79ad8c6edff7511643cb3f4a6dbc99cc2b13c0f38ad84c8b7d"
LAYERS, LRS, BETAS = range(6), (3e-4, 1e-3), (0.5, 2.0)
ARMS = {  # name -> (gamma, beta from frozen? , use_items, parameters, seeds)
    "student": dict(gamma=1.0, beta=None, use_items=True, parameters="fc2", seeds=(0, 1, 2)),
    "D0": dict(gamma=0.0, beta=0.0, use_items=True, parameters="fc2", seeds=(0, 1, 2)),
    "D0prime": dict(gamma=1.0, beta=0.0, use_items=True, parameters="fc2", seeds=(0,)),
    "NS": dict(gamma=1.0, beta=None, use_items=False, parameters="fc2", seeds=(0, 1, 2)),
    "Dall": dict(gamma=1.0, beta=None, use_items=True, parameters="all", seeds=(0,)),
}


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _toml(path) -> dict:
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def _ensure_device(device: str) -> None:
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch

        torch.use_deterministic_algorithms(True)


def load_ref(path):
    from pokerlm.model import load_model

    if _sha(path) != REF_SHA:
        raise ValueError("the reference checkpoint does not have the pre-registered SHA-256")
    return load_model(path).eval()


def replay_set(work: Path, corpus_dir, repo: Path, n: int = 20000, pool: int = 200000):
    """20 000 complete hands (<= 256 tokens) of the training corpus, `REPLAY_SEED`, never a hand of `val-hands`;
    two-stage draw (a seeded pool of line indexes, then `train.select_replay`), cached in the work directory."""
    from pokerlm.train import tokenize_texts
    from pokerlm.weightedit import corpus

    from . import splits, train

    cache = Path(work) / "replay.json"
    exclude = set((repo / "data" / "weight-edit" / "splits" / "val-hands.txt").read_text(encoding="utf-8").split())
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        return d["tokens"], d["meta"]
    path = corpus.corpus_dir(corpus_dir) / "train.jsonl"
    with path.open(encoding="utf-8") as fh:
        total = sum(1 for _ in fh)
    chosen = set(int(i) for i in np.random.default_rng(splits.REPLAY_SEED).choice(total, size=pool, replace=False))
    recs = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i in chosen:
                recs.append(json.loads(line))
    toks = tokenize_texts([r["text"] for r in recs])
    pool_recs = [{"hand_key": corpus.hand_key(r["src"], r["hand_id"]), "tokens": list(t)} for r, t in zip(recs, toks)]
    picked = train.select_replay(pool_recs, n, splits.REPLAY_SEED, exclude)
    meta = {"n": len(picked), "pool": pool, "seed": splits.REPLAY_SEED, "overlap_with_val_hands": len({r["hand_key"] for r in picked} & exclude),
            "max_tokens": max(len(r["tokens"]) for r in picked), "corpus_train_sha256": _sha(path)}
    cache.write_text(json.dumps({"meta": meta, "tokens": [r["tokens"] for r in picked]}), encoding="utf-8")
    return [r["tokens"] for r in picked], meta


class Env:
    def __init__(self, args):
        from . import generate as gen

        self.repo = Path(args.repo) if args.repo else gen.repo_root()
        self.work = Path(args.work)
        self.ckpt = args.ckpt
        self.corpus = args.corpus
        self.data = self.repo / "data" / "distill"
        self.runs = self.data / "runs"
        self.device = getattr(args, "device", "cpu")
        _ensure_device(self.device)

    def suite(self, ref):
        from .guards import GuardSuite

        return GuardSuite(ref, repo=self.repo, corpus_dir=self.corpus)

    def calibration(self) -> dict:
        return _toml(self.data / "calibration.toml")


def cmd_calibrate(args) -> int:
    from . import evaluate as ev
    from . import guards
    from .guards import Indeterminate

    env = Env(args)
    items = ev.load_items(env.work, "v", env.repo)
    ev.verify_manifest(env.work, "v", env.repo)
    ref = load_ref(env.ckpt)
    kl = ev.per_item(items, ev.item_qs(ev.last_logits(ref, items), items))["kl"]
    _, sums, counts = ev.clusters_of(items, kl)
    suite = env.suite(ref)
    se = guards.se_reference(suite.measure(ref, "verdict"))
    prov = {"preregistration_sha256": _sha(env.data / "preregistration.toml"), "reference_checkpoint_sha256": REF_SHA,
            "manifest_sha256": _sha(env.data / "targets-manifest.json")}
    cal = guards.calibrate(list(sums / counts), float(sums.sum() / counts.sum()), se, prov)
    print(json.dumps({k: v for k, v in cal.items() if k != "provenance"}, sort_keys=True, indent=2))
    try:
        text = guards.render_calibration(cal)
    except Indeterminate as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 5
    (env.data / "calibration.toml").write_text(text, encoding="utf-8")
    return 0


def _fit_kwargs(arm: str, frozen: dict) -> dict:
    a = ARMS[arm]
    beta = frozen["config"]["beta"] if a["beta"] is None else a["beta"]
    return dict(layer=frozen["config"]["layer"], lr=frozen["config"]["lr"], beta=beta, gamma=a["gamma"], use_items=a["use_items"], parameters=a["parameters"])


def cmd_time_steps(args) -> int:
    from . import evaluate as ev
    from . import train

    env = Env(args)
    ref = load_ref(env.ckpt)
    items = ev.load_items(env.work, "tr", env.repo)[:2000]
    replay, meta = replay_set(env.work, env.corpus, env.repo)
    out = {}
    for device in args.devices:
        _ensure_device(device)
        t0 = time.time()
        train.fit(ref, ref, items, replay, layer=3, lr=1e-3, beta=0.5, steps=20, seed=0, device=device)
        out[device] = {"seconds_20_steps": time.time() - t0, "seconds_per_step": (time.time() - t0) / 20}
    print(json.dumps(out, indent=2))
    return 0


BENCH_TAG = "bench-hu-v1"


def bench_tag_commit(repo) -> str:
    """The commit the tag `bench-hu-v1` points at (AMENDMENT-4), read with git; refuses when the tag is missing."""
    import subprocess

    done = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", f"{BENCH_TAG}^{{commit}}"], capture_output=True, text=True, check=False)
    sha = done.stdout.strip()
    if done.returncode != 0 or len(sha) != 40:
        raise RuntimeError(f"the tag {BENCH_TAG} is not in {repo}: frozen.toml cannot record the bench (AMENDMENT-4)")
    return sha


def cmd_grid(args) -> int:
    from . import evaluate as ev
    from . import guards, select, train

    env = Env(args)
    _check_tier(args.tier, args.league_report)
    cal = env.calibration()
    items_v, items_tr = ev.load_items(env.work, "v", env.repo), ev.load_items(env.work, "tr", env.repo)
    ev.verify_manifest(env.work, "v", env.repo)
    ev.verify_manifest(env.work, "tr", env.repo)
    ref = load_ref(env.ckpt)
    replay, _ = replay_set(env.work, env.corpus, env.repo)
    suite = env.suite(ref)
    ref_rows = suite.measure(ref, "grid")
    log = env.runs / "grid.jsonl"
    env.runs.mkdir(parents=True, exist_ok=True)
    done = {(r["layer"], r["lr"], r["beta"]): r for r in map(json.loads, log.read_text(encoding="utf-8").splitlines())} if args.resume and log.exists() else {}
    for layer, lr, beta in itertools.product(LAYERS, LRS, BETAS):
        if (layer, lr, beta) in done:
            continue
        t0 = time.time()
        res = train.fit(ref, ref, items_tr, replay, layer=layer, lr=lr, beta=beta, steps=train.steps_for_tier(args.tier), seed=0, device=env.device)
        row = {"layer": layer, "lr": lr, "beta": beta, "diverged": res.diverged, "steps": res.steps_done}
        if res.diverged:
            row.update(kl_v=float("nan"), G0=float("nan"), G0b=float("nan"), G1=float("nan"), G2=float("nan"), G9=float("nan"))
        else:
            kl = ev.per_item(items_v, ev.item_qs(ev.last_logits(res.model, items_v), items_v))["kl"]
            row["kl_v"] = float(kl.mean())
            row.update(guards.degradations(suite.measure(res.model, "grid"), ref_rows))
        row["seconds"] = time.time() - t0
        with log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
        done[(layer, lr, beta)] = row
    rows = [done[k] for k in sorted(done)]
    try:
        chosen = select.select_config(rows, cal["margins"])
    except select.NoConfigPasses as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 5
    prereg_sha = _sha(env.data / "preregistration.toml")
    calib_sha = _sha(env.data / "calibration.toml")
    manifest_sha = _sha(env.data / "targets-manifest.json")
    grid_sha = _sha(log)
    tag = bench_tag_commit(env.repo)
    lines = ["# Frozen configuration (written by `campaign grid`, committed BEFORE any read of T).", "", "[config]",
             f"layer = {chosen['layer']}", f"lr = {chosen['lr']!r}", f"beta = {chosen['beta']!r}", f"tier = {args.tier}", "", "[provenance]",
             f'preregistration_sha256 = "{prereg_sha}"', f'calibration_sha256 = "{calib_sha}"',
             f'manifest_sha256 = "{manifest_sha}"', f'grid_sha256 = "{grid_sha}"',
             f'bench_tag = "{tag}"', ""]  # AMENDMENT-4: no timestamp, the selection replays to the byte
    (env.data / "frozen.toml").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(chosen, sort_keys=True))
    return 0


def _check_tier(tier: int, report) -> None:
    from . import train

    train.steps_for_tier(tier)
    if tier > 1000:
        allowed = report and json.loads(Path(report).read_text(encoding="utf-8")).get("escalation", {}).get("allowed")
        if not allowed:
            raise ValueError(f"tier {tier} > 1000 needs a league report whose escalation rule allows it (AMENDMENT-3): refused")


def cmd_train_final(args) -> int:
    from pokerlm.weightedit._common import save_checkpoint

    from . import evaluate as ev
    from . import train

    env = Env(args)
    _check_tier(args.tier, args.league_report)
    frozen = _toml(env.data / "frozen.toml")
    items = ev.load_items(env.work, "tr", env.repo)
    ref = load_ref(env.ckpt)
    replay, _ = replay_set(env.work, env.corpus, env.repo)
    env.runs.mkdir(parents=True, exist_ok=True)
    for seed in ARMS[args.arm]["seeds"]:
        name = f"theta-s{seed}.pt" if args.arm == "student" else f"{args.arm}-s{seed}.pt"
        meta_path = env.runs / f"train-{args.arm}-s{seed}.json"
        if args.resume and meta_path.exists():
            continue
        t0 = time.time()
        res = train.fit(ref, ref, items, replay, steps=train.steps_for_tier(args.tier), seed=seed, device=env.device, **_fit_kwargs(args.arm, frozen))
        path = save_checkpoint(res.model, env.work / name)
        meta = {"arm": args.arm, "seed": seed, "tier": args.tier, "steps": res.steps_done, "tokens": res.tokens, "diverged": res.diverged,
                "sha256": _sha(path), "seconds": time.time() - t0, "device": env.device, "final_loss": res.losses[-1] if res.losses else None}
        meta_path.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(meta, sort_keys=True))
    return 0


def _theta(env: Env, arm: str, seed: int):
    from pokerlm.model import load_model

    meta = env.runs / f"train-{arm}-s{seed}.json"
    path = env.work / (f"theta-s{seed}.pt" if arm == "student" else f"{arm}-s{seed}.pt")
    if not meta.exists() or not path.exists() or json.loads(meta.read_text(encoding="utf-8"))["diverged"]:
        return None
    return load_model(path).eval()


def cmd_verdict(args) -> int:
    from . import decide, guards, reads
    from . import evaluate as ev

    env = Env(args)
    cal = env.calibration()
    frozen_sha = _sha(env.data / "frozen.toml")
    ref = load_ref(env.ckpt)
    items_te = ev.load_items(env.work, "te", env.repo)  # the seal, before the directory is touched
    digest = ev.verify_manifest(env.work, "te", env.repo)
    marginal = ev.load_items(env.work, "tr", env.repo)
    suite = env.suite(ref)
    ref_rows, arm_rows, logits, failed = suite.measure(ref, "verdict"), [], [], []
    ref_logits = None
    for seed in (0, 1, 2):
        model = _theta(env, "student", seed)
        if model is None:
            failed.append(seed)
            continue
        out = reads.read_t(env.repo, tier=args.tier, seed=seed, label="verdict", command=f"campaign verdict --tier {args.tier}", manifest_sha256=digest,
                           reader=lambda m=model: (ev.last_logits(m, items_te), ev.last_logits(ref, items_te)))
        logits.append(out[0])
        ref_logits = out[1]
        arm_rows.append(suite.measure(model, "verdict"))
    if not logits:
        raise RuntimeError("no trained seed available")
    stats = ev.evaluate_arms(items_te, ref_logits, logits, marginal)
    veto_p = {g: decide.veto_pvalue(guards.veto_boot(g, ref_rows, arm_rows), cal["margins"][g]) for g in decide.GUARDS}
    decision = decide.decide(c1_p=decide.c1_pvalue(stats["R_boot"], stats["R_seeds"]), R=stats["R"], veto_p=veto_p, failed_seeds=failed)
    decision["frozen_sha256"], decision["tier"] = frozen_sha, args.tier
    decision["reductions"] = {k: stats[k] for k in ("kl_ref", "kl_theta", "R_seeds", "R_ci95", "kl_marginal", "R_marg", "descriptive", "by_category")}
    (env.data / "decision.json").write_text(decide.decision_json(decision), encoding="utf-8")
    (env.runs / "verdict-rows.json").write_text(json.dumps(stats["rows"], sort_keys=True) + "\n", encoding="utf-8")
    (env.data / "decision-report.md").write_text(decide.render_report(decision), encoding="utf-8")
    print(json.dumps({"verdict": decision["verdict"], "R": stats["R"], "c1_p": decision["c1"]["p"]}))
    return 0


def cmd_exploratory(args) -> int:
    from . import decide, reads, power
    from . import evaluate as ev

    env = Env(args)
    ref = load_ref(env.ckpt)
    items_te = ev.load_items(env.work, "te", env.repo)
    digest = ev.verify_manifest(env.work, "te", env.repo)
    student = json.loads((env.runs / "verdict-rows.json").read_text(encoding="utf-8"))
    out: Dict = {"arm": args.arm, "label": "exploratory", "R_seeds": []}
    sums = []
    for seed in ARMS[args.arm]["seeds"]:
        model = _theta(env, args.arm, seed)
        if model is None:
            out["R_seeds"].append(None)
            continue
        lg = reads.read_t(env.repo, tier=args.tier, seed=seed, label="exploratory", command=f"campaign exploratory --arm {args.arm}", manifest_sha256=digest,
                          reader=lambda m=model: (ev.last_logits(m, items_te), ev.last_logits(ref, items_te)))
        stats = ev.evaluate_arms(items_te, lg[1], [lg[0]])
        out["R_seeds"].append(stats["R"])
        sums.append(stats["rows"]["theta"][0])
    out["R_mean"] = float(np.mean([r for r in out["R_seeds"] if r is not None])) if sums else None
    if sums:
        boot_c = power.bootstrap_R(student["ref"], sums, student["counts"])
        boot_s = power.bootstrap_R(student["ref"], student["theta"], student["counts"])
        diff = boot_s - boot_c
        out["R_student_minus_control"] = {"ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}
    (env.runs / f"exploratory-{args.arm}.json").write_text(json.dumps(out, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, sort_keys=True))
    return 0


def cmd_league_report(args) -> int:
    from . import league

    def journals(directory: Path) -> Dict[str, List[dict]]:
        by: Dict[str, List[dict]] = {}
        for p in sorted(Path(directory).rglob("*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                r = json.loads(line) if line.strip() else None
                if r and league.SEED_MIN <= r.get("seed", -1) <= league.SEED_MAX and r.get("model") in league.ADVERSARIES:
                    by.setdefault(r["model"], []).append(r)
        return by

    arms = [journals(Path(d)) for d in args.arm_dirs]
    ref = journals(Path(args.ref_dir))
    report, intervals = {}, {}
    order = ["tight-aggressive", "maniac"] + [a for a in league.ADVERSARIES if a not in league.TARGETS]
    for adv in order:
        diff = league.paired_difference([a.get(adv, []) for a in arms], ref.get(adv, []))
        # the standard deviation of the PAIR score of the reference (direct + mirror), as the pre-registration says
        sd = float(np.std(list(league.pair_scores(ref.get(adv, [])).values()), ddof=1))
        diff["sd_pair_reference"] = sd
        diff["mde_bb100_conservative"] = league.mde_bb100(sd, diff["n_deals"])
        diff["inconclusive_gap"] = diff["ci95"][0] <= 0 <= diff["ci95"][1]
        report[adv] = diff
        intervals[adv] = tuple(diff["ci95"])
    result = {"paired": {a: {k: v for k, v in d.items() if k != "diffs_bb100"} for a, d in report.items()}, "escalation": league.escalation(intervals),
              "note": "paired differences in BB/100 from PokerLM's side; the KL is measured at T = 1 and the league is played at T = 0.8"}
    Path(args.out).write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["escalation"]))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m pokerlm.distill campaign")
    sub = p.add_subparsers(dest="step", required=True)

    def common(s, ckpt=True):
        s.add_argument("--work", default=os.environ.get("POKERLM_DISTILL_WORK"), required=False)
        s.add_argument("--ckpt", default=os.environ.get("POKERLM_REFERENCE_CKPT"))
        s.add_argument("--corpus", default=None, help="corpus directory (default: POKERLM_CORPUS_DIR)")
        s.add_argument("--repo", default=None)
        s.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
        s.add_argument("--resume", action="store_true")
        s.add_argument("--tier", type=int, default=1000)
        s.add_argument("--league-report", default=None, help="league report allowing a tier above 1000")

    for name, fn in (("calibrate", cmd_calibrate), ("grid", cmd_grid), ("verdict", cmd_verdict)):
        common(sub.add_parser(name))
        sub.choices[name].set_defaults(func=fn)
    t = sub.add_parser("time-steps")
    common(t)
    t.add_argument("--devices", nargs="+", default=["cpu", "cuda"])
    t.set_defaults(func=cmd_time_steps)
    tf = sub.add_parser("train-final")
    common(tf)
    tf.add_argument("--arm", choices=sorted(ARMS), default="student")
    tf.set_defaults(func=cmd_train_final)
    ex = sub.add_parser("exploratory")
    common(ex)
    ex.add_argument("--arm", choices=["D0", "D0prime", "Dall", "NS"], required=True)
    ex.set_defaults(func=cmd_exploratory)
    lr = sub.add_parser("league-report")
    lr.add_argument("--arm-dirs", nargs=3, required=True)
    lr.add_argument("--ref-dir", default="data/rule-bots")
    lr.add_argument("--out", default="data/distill/league-report.json")
    lr.set_defaults(func=cmd_league_report)
    args = p.parse_args(argv)
    if args.step != "league-report" and not args.work:
        print("--work is required (or POKERLM_DISTILL_WORK)", file=sys.stderr)
        return 2
    return args.func(args)
