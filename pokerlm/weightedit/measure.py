"""Guards of the experiment, measured on one checkpoint: `measure_all(ckpt, cfg)`.

Hard vetoes (their per-cluster rows feed `decide`): G0 contrast (SB openings), G0b facing-a-raise
contrast (set C2), G1 validation loss, G2 KL from the reference. Monitored only (reported, never a veto): G3 bench of 52 situations,
G4 preflop strength probe and anti-flush-blindness harness, G5 validity (free and
constrained decoding), G6 local league against the free controls, G7 duplicate duel against
the reference, G8 over-folding monitor.

Existing instruments are called through their functions (`run_bench`, `probe_hand_strength`,
`compute_report`, `generate_batch`, `validate_many`) or their command line (the league), never
rewritten. The checkpoint is verified against its SHA-256 **before** anything is read, and a
journal row that looks like a filesystem path is refused.

Row conventions (the same as `decide` reads): a row is `{guard, part, cluster, value, weight}`
with one row per cluster; the value of a guard is `sum(weight * value) / sum(weight)`; G2 has two
parts, `O` (out-of-family items, cluster = item cluster) and `corpus` (positions of the
validation hands, cluster = hand) and is the mean of the two part values.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import metrics, scores

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "weight-edit"
REPO_ROOT = Path(__file__).resolve().parents[2]

ALL_GUARDS = ("G0", "G0b", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8")
#: contract constants of the local league (seeds 1000-1749)
LEAGUE_SEED_BASE = 1000
LEAGUE_DEALS = 750
WITNESSES = ("always-fold", "random-legal")
#: validity measurement: hands generated at the sampling temperature, per decoding regime
VALIDITY_N = 1000
VALIDITY_SEED = 0
CORPUS_POSITIONS = 64  # input positions kept per hand for the corpus part of G2


# ── refusals ─────────────────────────────────────────────────────────────────


def _refuse(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(2)


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_checkpoint(path, expected_sha256: str) -> Path:
    """The checkpoint path, after checking that the file exists and has the expected SHA-256;
    `SystemExit(2)` with a message otherwise. Nothing is loaded before this check."""
    p = Path(path)
    if not p.is_file():
        _refuse("refused: checkpoint file not found")
    digest = sha256_file(p)
    if digest != expected_sha256:
        _refuse(f"refused: checkpoint SHA-256 {digest} differs from the expected {expected_sha256}")
    return p


_PATH_LIKE = (
    re.compile(r"(?:^|[\s\"'=(,;])/[\w.~-]+(?:/|\s|$)"),  # absolute path
    re.compile(r"[A-Za-z]:\\"),  # Windows drive
    re.compile(r"(?:^|[\s\"'=(,;])(?:\.\.?/|~/)"),  # relative escape or home
    re.compile(r"\\[\w.-]+\\"),  # backslash separated segments
)


def looks_like_path(value: str) -> bool:
    return any(p.search(value) for p in _PATH_LIKE)


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v)


def write_journal(path, rows: Sequence[dict]) -> None:
    """One JSON line per row, keys sorted. Refuses (exit 2, nothing written) any row holding a
    string value that looks like a filesystem path."""
    rows = list(rows)
    for row in rows:
        for text in _strings(row):
            if looks_like_path(text):
                _refuse("refused: a journal row holds a filesystem path")
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    Path(path).write_text(text, encoding="utf-8")


# ── shared context ───────────────────────────────────────────────────────────


class _Context:
    """Lazily loaded sets, models and the validation hands, shared by the guards."""

    def __init__(self, ckpt, cfg: dict, reference=None, data_dir=None, corpus_dir=None):
        from pokerlm.eval import model_prob_fn
        from pokerlm.model import load_model

        self.cfg = cfg
        self.ckpt = str(ckpt)
        self.data_dir = Path(data_dir) if data_dir else DATA_DIR
        self.corpus_dir = corpus_dir
        self.model = load_model(self.ckpt)
        self.reference_path = str(reference) if reference else None
        self.ref_model = load_model(self.reference_path) if reference else None
        self.prob_fn = model_prob_fn(self.model)
        self.ref_prob_fn = model_prob_fn(self.ref_model) if self.ref_model else None
        self.temperature = cfg["reference"]["temperature"]
        self.n_boot = cfg["power"]["bootstrap_resamples"]
        self.boot_seed = cfg["power"]["bootstrap_seed"]
        self._sets: Dict[str, List[dict]] = {}
        self._val = None
        self._val_records = None

    def items(self, name: str) -> List[dict]:
        if name not in self._sets:
            self._sets[name] = scores.load_set(self.data_dir / "splits" / f"{name}.jsonl")
        return self._sets[name]

    def val_hands(self) -> dict:
        if self._val is None:
            self._val = _load_val(self.cfg, self.corpus_dir, self.data_dir / "splits" / "val-hands.txt",
                                  self.val_records())
        return self._val

    def val_records(self) -> List[dict]:
        """Every record of the validation corpus (SHA-256 verified), read once."""
        if self._val_records is None:
            from . import corpus

            directory = corpus.corpus_dir(self.corpus_dir)
            corpus.verify_corpus(directory, {"val.jsonl": self.cfg["reference"]["corpus_val_sha256"]})
            self._val_records = list(corpus.iter_records(directory / "val.jsonl"))
        return self._val_records


def _guard_value(rows: Sequence[dict]) -> float:
    w = np.array([r["weight"] for r in rows], dtype=np.float64)
    v = np.array([r["value"] for r in rows], dtype=np.float64)
    return float((w * v).sum() / w.sum())


def _guard_se(rows: Sequence[dict], n_boot: int, seed: int) -> float:
    v = [r["value"] for r in rows]
    w = [r["weight"] for r in rows]
    return metrics.standard_error(metrics.cluster_ratio_samples(v, w, n_boot, seed))


# ── validation corpus ────────────────────────────────────────────────────────


def _read_listing(path) -> List[str]:
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_val(cfg: dict, corpus_dir, listing, records: Sequence[dict]) -> dict:
    """The records of the sampled validation hands (the hand keys of `listing`, one per line, in
    listing order; both seat records of a hand), tokenised as in training."""
    from pokerlm.train import tokenize_texts

    from . import corpus

    keys = _read_listing(listing)
    wanted = {k: i for i, k in enumerate(keys)}
    found: Dict[str, List[str]] = {}
    for rec in records:
        key = corpus.hand_key(rec["src"], rec["hand_id"])
        if key in wanted:
            found.setdefault(key, []).append(rec["text"])
    missing = [k for k in keys if k not in found]
    if missing:
        raise SystemExit(f"{len(missing)} hand(s) of the validation listing are absent from the validation corpus")
    texts: List[str] = []
    owner: List[int] = []
    for key in keys:
        for text in found[key]:
            texts.append(text)
            owner.append(wanted[key])
    return {"keys": keys, "texts": texts, "owner": owner, "hands": tokenize_texts(texts)}


def _val_pass(model, ref_model, val: dict, batch: int = 64) -> dict:
    """Per hand: negative log-likelihood and token count (G1), summed KL(reference || model)
    and position count over the first positions of each record (G2, corpus part)."""
    import torch
    import torch.nn.functional as F

    from pokerlm.ablation import IGNORE_INDEX
    from pokerlm.lang.tokenizer import PAD_ID

    n_hands = len(val["keys"])
    nll = np.zeros(n_hands)
    tok = np.zeros(n_hands)
    kl = np.zeros(n_hands)
    pos = np.zeros(n_hands)
    hands, owner = val["hands"], val["owner"]
    order = sorted(range(len(hands)), key=lambda i: (len(hands[i]), i))  # same-length batches: less padding
    with torch.no_grad():
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            width = max(len(hands[i]) for i in idx) - 1
            inputs = torch.full((len(idx), width), PAD_ID, dtype=torch.long)
            targets = torch.full((len(idx), width), IGNORE_INDEX, dtype=torch.long)
            for row, i in enumerate(idx):
                n = len(hands[i]) - 1
                inputs[row, :n] = torch.tensor(hands[i][:-1], dtype=torch.long)
                targets[row, :n] = torch.tensor(hands[i][1:], dtype=torch.long)
            model.eval()
            logits, _ = model(inputs)
            logp = F.log_softmax(logits.double(), dim=-1)
            valid = targets != IGNORE_INDEX
            safe = targets.clamp(min=0)
            tok_nll = -logp.gather(-1, safe.unsqueeze(-1)).squeeze(-1) * valid
            ref_logits, _ = ref_model(inputs)
            ref_logp = F.log_softmax(ref_logits.double(), dim=-1)
            tok_kl = (ref_logp.exp() * (ref_logp - logp)).sum(-1) * valid
            keep = valid.clone()
            keep[:, CORPUS_POSITIONS:] = False
            for row, i in enumerate(idx):
                h = owner[i]
                nll[h] += float(tok_nll[row].sum())
                tok[h] += float(valid[row].sum())
                kl[h] += float((tok_kl[row] * keep[row]).sum())
                pos[h] += float(keep[row].sum())
    return {"nll": nll, "tok": tok, "kl": kl, "pos": pos}


# ── the guards ───────────────────────────────────────────────────────────────


def _g0(ctx: _Context) -> dict:
    items = [it for it in ctx.items("C") if it["oracle"] == "continue"]
    s = metrics.item_scores(ctx.prob_fn, items, ctx.temperature)
    by: Dict[str, List[float]] = {}
    for it, v in zip(items, s):
        by.setdefault(it["cluster"], []).append(float(v))
    rows = [{"guard": "G0", "part": "", "cluster": c, "value": float(np.mean(v)), "weight": float(len(v))}
            for c, v in sorted(by.items())]
    return {"value": _guard_value(rows), "se": _guard_se(rows, ctx.n_boot, ctx.boot_seed),
            "clusters": len(rows), "items": len(items), "rows": rows}


def _g0b(ctx: _Context) -> dict:
    """Facing-a-raise contrast: mean P_T(continue | legal) over the items of C2 (never C)."""
    items = ctx.items("C2")
    s = metrics.item_scores(ctx.prob_fn, items, ctx.temperature)
    by: Dict[str, List[float]] = {}
    for it, v in zip(items, s):
        by.setdefault(it["cluster"], []).append(float(v))
    rows = [{"guard": "G0b", "part": "", "cluster": c, "value": float(np.mean(v)), "weight": float(len(v))}
            for c, v in sorted(by.items())]
    bands: Dict[str, dict] = {}
    for band in ctx.cfg["family"]["fb_band_names"]:
        sel = np.array([it["family"] == f"FC-{band}" for it in items], dtype=bool)
        if sel.any():
            clusters = {it["cluster"] for it, k in zip(items, sel) if k}
            bands[band] = {"items": int(sel.sum()), "clusters": len(clusters), "value": float(s[sel].mean())}
        else:
            bands[band] = {"items": 0, "clusters": 0, "value": None}
    return {"value": _guard_value(rows), "se": _guard_se(rows, ctx.n_boot, ctx.boot_seed),
            "clusters": len(rows), "items": len(items), "rows": rows, "bands": bands}


def _g1_g2(ctx: _Context, want_g1: bool, want_g2: bool) -> dict:
    ref = ctx.ref_model if ctx.ref_model is not None else ctx.model
    val = ctx.val_hands()
    vp = _val_pass(ctx.model, ref, val)
    out = {}
    if want_g1:
        rows = [{"guard": "G1", "part": "", "cluster": k, "value": float(vp["nll"][i] / vp["tok"][i]),
                 "weight": float(vp["tok"][i])} for i, k in enumerate(val["keys"])]
        out["G1"] = {"value": float(vp["nll"].sum() / vp["tok"].sum()),
                     "se": _guard_se(rows, ctx.n_boot, ctx.boot_seed), "clusters": len(rows),
                     "tokens": int(vp["tok"].sum()), "hands": len(rows), "rows": rows}
    if want_g2:
        fam = ctx.cfg["default"]["family"]
        items = [it for it in ctx.items("O") if it["family"] != fam]
        ref_fn = ctx.ref_prob_fn or ctx.prob_fn
        p_ref = ref_fn([it["prompt"] for it in items])
        p_arm = ctx.prob_fn([it["prompt"] for it in items])
        with np.errstate(divide="ignore", invalid="ignore"):
            kl_items = np.where(p_ref > 0, p_ref * (np.log(np.maximum(p_ref, 1e-300))
                                                    - np.log(np.maximum(p_arm, 1e-300))), 0.0).sum(axis=1)
        by: Dict[str, List[float]] = {}
        for it, v in zip(items, kl_items):
            by.setdefault(it["cluster"], []).append(float(v))
        rows_o = [{"guard": "G2", "part": "O", "cluster": c, "value": float(np.mean(v)), "weight": float(len(v))}
                  for c, v in sorted(by.items())]
        rows_c = [{"guard": "G2", "part": "corpus", "cluster": k, "value": float(vp["kl"][i] / vp["pos"][i]),
                   "weight": float(vp["pos"][i])} for i, k in enumerate(val["keys"]) if vp["pos"][i] > 0]
        m_o, m_c = _guard_value(rows_o), _guard_value(rows_c)
        se = 0.5 * float(np.hypot(_guard_se(rows_o, ctx.n_boot, ctx.boot_seed),
                                  _guard_se(rows_c, ctx.n_boot, ctx.boot_seed + 1)))
        out["G2"] = {"value": 0.5 * (m_o + m_c), "m_O": m_o, "m_corpus": m_c, "se": se,
                     "clusters_O": len(rows_o), "clusters_corpus": len(rows_c), "rows": rows_o + rows_c}
    return out


def _g3(ctx: _Context) -> dict:
    import pokerlm.bench.bench_easy as bench_module
    from pokerlm.eval import run_bench

    rep = run_bench(ctx.prob_fn, bench_module.BENCHMARK)
    return {"total": rep["total"], "type_correct": rep["type_correct"], "exact_correct": rep["exact_correct"],
            "by_category": {k: dict(v) for k, v in sorted(rep["by_category"].items())}}


CACHE_ENV = "POKERLM_WEIGHTEDIT_CACHE"


@contextlib.contextmanager
def _cached_equity_gaps(cache_dir):
    """The three equity gaps of the anti-flush report do not depend on the model (seeded Monte
    Carlo on fixed boards) and cost most of its running time: memoise them in `cache_dir` (a JSON
    file keyed by the gap and its arguments), outside the repository. Without a directory nothing
    changes."""
    import pokerlm.bench.measure_anti_flush_blindness as module

    if not cache_dir:
        yield
        return
    path = Path(cache_dir) / "equity-gaps.json"
    store = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    originals = {name: getattr(module, name) for name in ("suit_grid_equity_gap", "straight_made_equity_gap")}

    def wrap(name):
        def cached(*args, **kwargs):
            key = json.dumps([name, args, sorted(kwargs.items())], sort_keys=True, default=str)
            if key not in store:
                store[key] = float(originals[name](*args, **kwargs))
            return store[key]
        return cached

    for name in originals:
        setattr(module, name, wrap(name))
    try:
        yield
    finally:
        for name, fn in originals.items():
            setattr(module, name, fn)
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(store, sort_keys=True, indent=1) + "\n", encoding="utf-8")


def _g4(ctx: _Context) -> dict:
    from pokerlm.bench.measure_anti_flush_blindness import compute_report
    from pokerlm.equity import canonical_hands, hand_equities
    from pokerlm.eval import probe_hand_strength, spearman

    probe = probe_hand_strength(ctx.prob_fn)
    equities = hand_equities()
    hands = [h for h in canonical_hands() if h in probe]
    rho, p, n = spearman([equities[h] for h in hands], [probe[h]["p_aggressive"] for h in hands])
    with _cached_equity_gaps(os.environ.get(CACHE_ENV)):
        report = compute_report(ctx.prob_fn)
    contexts = {}
    for label, c in sorted(report["per_context"].items()):
        contexts[label] = {
            "flush_made_interaction": float(c["flush_made"]["interaction"]),
            "flush_draw_interaction": float(c["flush_draw"]["interaction"]),
            "straight_made_interaction": float(c["straight_made_interaction"]),
            "condition_1_ok": bool(c["condition_1"]["ok"]),
            "condition_2_ok": bool(c["condition_2"]["ok"]) if c["condition_2"] else None,
            "verdict": bool(c["verdict"]),
        }
    return {"rho": float(rho), "p": float(p), "n": int(n),
            "max_p_allin": float(max(v["p_allin"] for v in probe.values())),
            "anti_flush": {"overall_verdict": bool(report["overall_verdict"]), "contexts": contexts}}


def _g5(ctx: _Context) -> dict:
    import torch

    from pokerlm.sample import DEFAULT_MAX_NEW_TOKENS, _validate_hands, generate_batch
    from pokerlm.validity import FAILURE_CATEGORIES

    out = {}
    for regime, constrained in (("free", False), ("constrained", True)):
        torch.manual_seed(VALIDITY_SEED)
        gen = torch.Generator(device="cpu").manual_seed(VALIDITY_SEED)
        hands: list = []
        remaining = VALIDITY_N
        while remaining > 0:
            this = min(remaining, 512)
            hands.extend(generate_batch(ctx.model, this, DEFAULT_MAX_NEW_TOKENS, ctx.temperature, 0, False,
                                        "cpu", gen, constrained=constrained))
            remaining -= this
        report, _ = _validate_hands(hands)
        out[regime] = {"total": report.total, "valid": report.valid, "rate": report.rate,
                       "by_category": {c: int(report.by_category.get(c, 0)) for c in FAILURE_CATEGORIES}}
    return out


def _league(ckpt, workdir: Path, run_id: str) -> dict:
    """Run the local league through its command line and read the journals back. Values are
    from the point of view of the measured model (the league logs the control's side)."""
    from pokerlm.league.report import bootstrap_ci_95, load_records_by_model, pair_scores_for_model

    out_dir = Path(workdir) / "league"
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    base = [sys.executable, "-m", "pokerlm", "league"]
    subprocess.check_call(base + ["--play-witnesses", "--checkpoint", str(ckpt), "--seed-base", str(LEAGUE_SEED_BASE),
                                  "--deals", str(LEAGUE_DEALS), "--out", str(out_dir), "--run-id", run_id,
                                  "--env-path", os.devnull], cwd=REPO_ROOT, env=env, stdout=subprocess.DEVNULL)
    subprocess.check_call(base + ["--verify-journals", str(out_dir)], cwd=REPO_ROOT, env=env,
                          stdout=subprocess.DEVNULL)
    records = load_records_by_model(out_dir)
    res = {}
    for name in WITNESSES:
        recs = records[name]
        control_pairs, n_hands, *_ = pair_scores_for_model(recs)
        by_seed: Dict[int, dict] = {}
        for r in recs:
            by_seed.setdefault(r["seed"], {})[r["orientation"]] = r
        seeds = [s for s in sorted(by_seed) if len(by_seed[s]) == 2]
        low, high = bootstrap_ci_95(control_pairs)
        model_pairs = [-x for x in control_pairs]
        res[name] = {"pairs": len(control_pairs), "bb100": 100.0 * sum(model_pairs) / n_hands,
                     "ci": (-high, -low), "seeds": seeds, "pair_scores": model_pairs}
    return res


G8_STRENGTHS = ("premium", "weak", "other")


def _g8(ctx: _Context) -> dict:
    """Over-folding monitor: P_T(fold | legal) at the stratified validation positions where the
    hero faces a raise (`splits/G8-positions.txt`, `id band strength` per line, `id` = hand key and
    decision index), per cell of size band by hand strength, arm minus reference."""
    from . import corpus, legal
    from .power import class_mask, class_prob, legal_mask

    listing = [line.split() for line in
               (ctx.data_dir / "splits" / "G8-positions.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    wanted: Dict[str, Dict[int, tuple]] = {}
    for pos_id, band, strength in listing:
        key, _, index = pos_id.rpartition("-")
        wanted.setdefault(key, {})[int(index)] = (band, strength)
    items, cells = [], []
    found = set()
    for rec in ctx.val_records():
        key = corpus.hand_key(rec["src"], rec["hand_id"])
        if key not in wanted:
            continue
        for pt in corpus.decision_points(rec["text"]):
            cell = wanted[key].get(pt["decision_index"]) if pt["family"] == "FB" else None
            if cell is None or (key, pt["decision_index"]) in found:
                continue
            found.add((key, pt["decision_index"]))
            items.append({"prompt": pt["prompt"], "legal": legal.legal_from_prefix(pt["raw_prefix"]), "oracle": "fold"})
            cells.append(cell)
    if len(found) != len(listing):
        raise SystemExit(f"{len(listing) - len(found)} position(s) of the G8 listing are absent from the validation corpus")
    out = {}
    names = ctx.cfg["family"]["fb_band_names"]
    p_arm = p_ref = None
    if items:
        masks, fold = legal_mask(items), np.stack([class_mask("fold")] * len(items))
        prompts = [it["prompt"] for it in items]
        p_arm = class_prob(ctx.prob_fn(prompts), masks, fold, ctx.temperature)
        p_ref = class_prob(ctx.ref_prob_fn(prompts), masks, fold, ctx.temperature) if ctx.ref_prob_fn else None
    for band in names:
        for strength in G8_STRENGTHS:
            sel = np.array([c == (band, strength) for c in cells], dtype=bool)
            cell = {"positions": int(sel.sum()), "p_fold": None}
            if sel.any():  # a cell without a position is reported as such, never as a number
                cell["p_fold"] = float(p_arm[sel].mean())
                if p_ref is not None:
                    cell["p_fold_reference"] = float(p_ref[sel].mean())
                    cell["diff"] = float(p_arm[sel].mean() - p_ref[sel].mean())
            out[f"{band}-{strength}"] = cell
    return out


def measure_all(ckpt, cfg: dict, guards: Optional[Sequence[str]] = None, workdir=None, reference=None,
                data_dir=None, corpus_dir=None, run_id: str = "ref") -> dict:
    """Measure the requested guards (default: all) on `ckpt`. `reference` is the reference
    checkpoint: without it G2 and G7 are absent and G8 has no difference. `workdir` receives
    the league journals (a temporary directory when omitted)."""
    want = tuple(guards) if guards else ALL_GUARDS
    ctx = _Context(ckpt, cfg, reference, data_dir, corpus_dir)
    out: dict = {}
    if "G0" in want:
        out["G0"] = _g0(ctx)
    if "G0b" in want:
        out["G0b"] = _g0b(ctx)
    if "G1" in want or ("G2" in want and ctx.ref_model is not None):
        got = _g1_g2(ctx, "G1" in want, "G2" in want and ctx.ref_model is not None)
        out.update(got)
    if "G3" in want:
        out["G3"] = _g3(ctx)
    if "G4" in want:
        out["G4"] = _g4(ctx)
    if "G5" in want:
        out["G5"] = _g5(ctx)
    if "G6" in want:
        with contextlib.ExitStack() as stack:
            wd = Path(workdir) if workdir else Path(stack.enter_context(tempfile.TemporaryDirectory()))
            out["G6"] = _league(ckpt, wd, run_id)
    if "G7" in want and reference is not None:
        from . import duel

        out["G7"] = duel.duel(ckpt, reference, [LEAGUE_SEED_BASE + i for i in range(LEAGUE_DEALS)])
    if "G8" in want:
        out["G8"] = _g8(ctx)
    return out


# ── command line ─────────────────────────────────────────────────────────────

SCORE_SETS = ("S", "T", "V", "O", "C", "T2", "V2", "C2")


def write_outputs(result: dict, out_dir: Path, ctx_cfg: dict, sets: Sequence[str], ckpt, data_dir=None) -> None:
    """Write the deterministic outputs of a measurement: `measure.json` (summaries), the
    per-cluster guard rows, the league pair scores, the duel noise and the item scores."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    guard_rows: List[dict] = []
    for g, v in result.items():
        cell = dict(v) if isinstance(v, dict) else v
        if isinstance(cell, dict) and "rows" in cell:
            guard_rows += cell.pop("rows")
        if g == "G6":
            pairs = []
            for name in WITNESSES:
                cell[name] = dict(cell[name])
                seeds = cell[name].pop("seeds")
                for s, x in zip(seeds, cell[name].pop("pair_scores")):
                    pairs.append({"opponent": name, "seed": s, "pair_net_bb": x})
            scores.write_csv(out_dir / "league-pairs.csv", pairs, ["opponent", "seed", "pair_net_bb"])
        if g == "G7":
            cell = dict(cell)
            seeds = [LEAGUE_SEED_BASE + i for i in range(cell["pairs"])]
            scores.write_csv(out_dir / "duel-pairs.csv",
                             [{"seed": s, "pair_net_bb": x} for s, x in zip(seeds, cell.pop("pair_scores"))],
                             ["seed", "pair_net_bb"])
        summary[g] = cell
    (out_dir / "measure.json").write_text(json.dumps(summary, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    if guard_rows:
        scores.write_csv(out_dir / "guard-rows.csv", guard_rows, ["guard", "part", "cluster", "value", "weight"])
    if sets:
        from pokerlm.eval import model_prob_fn
        from pokerlm.model import load_model

        fn = model_prob_fn(load_model(str(ckpt)))
        base = Path(data_dir) if data_dir else DATA_DIR
        for name in sets:
            items = scores.load_set(base / "splits" / f"{name}.jsonl")
            scores.write_csv(out_dir / f"scores-{name}.csv",
                             scores.score_rows(fn, items, ctx_cfg["reference"]["temperature"]),
                             ["id", "cluster", "family", "oracle", "score_t08", "score_t1"])


def build_meta(run_dirs: Sequence[Path], journal_dirs: Sequence[Path], cfg: dict, prereg_path) -> dict:
    """Provenance of a reference measurement made several times: the SHA-256 of every output
    file of each run, whether the runs are identical to the byte, the SHA-256 of the journals
    kept outside the repository (names only, never paths) and of the code that measured."""
    import platform

    import numpy
    import torch

    runs = []
    for d in run_dirs:
        runs.append({p.name: sha256_file(p) for p in sorted(Path(d).iterdir()) if p.is_file()})
    journals = []
    for d in journal_dirs:
        journals.append({str(p.relative_to(d)): sha256_file(p) for p in sorted(Path(d).rglob("*")) if p.is_file()})
    code = {p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    return {
        "checkpoint_sha256": cfg["reference"]["checkpoint_sha256"],
        "preregistration_sha256": sha256_file(prereg_path),
        "runs": len(runs),
        "outputs_identical": all(r == runs[0] for r in runs),
        "outputs_sha256": runs[0],
        "journals_sha256": journals,
        "code_sha256": code,
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__},
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "league": {"seed_base": LEAGUE_SEED_BASE, "deals": LEAGUE_DEALS, "witnesses": list(WITNESSES)},
        "validity": {"n": VALIDITY_N, "seed": VALIDITY_SEED},
    }


def _meta_cli(argv: Sequence[str]) -> int:
    from . import splits

    ap = argparse.ArgumentParser(prog="measure meta", description="Write the provenance file of repeated measurements.")
    ap.add_argument("--runs", required=True, help="comma separated output directories of identical measurements")
    ap.add_argument("--journals", required=True, help="comma separated league journal directories (outside the repository)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prereg", default=str(DATA_DIR / "preregistration.toml"))
    args = ap.parse_args(argv)
    cfg = splits.load_cfg(Path(args.prereg))
    meta = build_meta([Path(x) for x in args.runs.split(",")], [Path(x) for x in args.journals.split(",")], cfg, args.prereg)
    Path(args.out).write_text(json.dumps(meta, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return 0 if meta["outputs_identical"] else 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "meta":
        return _meta_cli(argv[1:])
    ap = argparse.ArgumentParser(description="Measure the guards of one checkpoint (explicit, SHA-256 verified).")
    ap.add_argument("--checkpoint", required=True, help="explicit path of the checkpoint: no default, no fallback")
    ap.add_argument("--expect-sha256", required=True, help="the SHA-256 the checkpoint must have")
    ap.add_argument("--reference-checkpoint", default=None,
                    help="the reference checkpoint (verified against the pre-registered SHA-256); enables G2, G7, G8 differences")
    ap.add_argument("--guards", default=None, help="comma separated, default all of G0..G8")
    ap.add_argument("--scores", default=None, help="comma separated sets to score item by item, among S,T,V,O,C,T2,V2,C2 (never E)")
    ap.add_argument("--out", default=None, help="directory of the outputs (measure.json and CSV files)")
    ap.add_argument("--workdir", default=None, help="directory of the league journals")
    ap.add_argument("--prereg", default=str(DATA_DIR / "preregistration.toml"))
    args = ap.parse_args(argv)

    verify_checkpoint(args.checkpoint, args.expect_sha256)  # first: nothing else is read before this
    from . import splits

    cfg = splits.load_cfg(Path(args.prereg))
    if args.reference_checkpoint:
        verify_checkpoint(args.reference_checkpoint, cfg["reference"]["checkpoint_sha256"])
    guards = args.guards.split(",") if args.guards else None
    sets = args.scores.split(",") if args.scores else []
    if "E" in sets or any(s not in SCORE_SETS for s in sets):
        _refuse("refused: item scores are available on S, T, V, O, C, T2, V2, C2 only (E stays sealed)")
    result = measure_all(args.checkpoint, cfg, guards, args.workdir, args.reference_checkpoint)
    if args.out:
        write_outputs(result, Path(args.out), cfg, sets, args.checkpoint)
    else:
        print(json.dumps({g: {k: v for k, v in c.items() if k not in ("rows", "pair_scores")}
                          if isinstance(c, dict) else c for g, c in result.items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
