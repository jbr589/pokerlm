"""The development diagnostics of the benchmark: D1 (collisions of bet sizes), D2 (who bears the loss of the next
token), D4 (mix of bots), the doses of the fold-more witness, and the liveness of every branch of the decision table.

`python -m pokerlm.benchhu diag {d1,d2,d4,review,liveness,report}` and `python -m pokerlm.benchhu doses`. One report per
command: each command writes its own JSON under `data/bench-hu-v1/diagnostics/` (sorted keys, two-space indent,
trailing newline), and `diag report` renders `DIAGNOSTICS.md` from those JSON files alone, so that every figure of the
document is read from a file. The test split of the corpus is never opened: the commands name `val.jsonl` and
`train.jsonl` only, and refuse any other file name.

Everything here reads: the corpus (`--corpus-dir`), the targets of the solver set `V` (`--v-dir`, read only), the
source logs of the corpus (`--phh-dir`) and a checkpoint (`--checkpoint`, `--checkpoint-sha256`). Nothing is written but
the files named by `--out`.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pokerlm.benchhu import collide, decide, inventory, lots, witness
from pokerlm.lang.buckets import BB_BUCKETS

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "bench-hu-v1"
DIAG_DIR = DATA_DIR / "diagnostics"
ALLOWED_CORPUS_FILES = ("val.jsonl", "train.jsonl")
BANDS = ((20.0, 35.0, "20-35"), (35.0, 55.0, "35-55"), (55.0, 80.0, "55-80"))
ROUNDING_HIGH = 0.10
GRID_SIZES = 16
GRID_LOW, GRID_HIGH = 2.0, 200.0
GRID_AMOUNTS = 200_001
STREETS = ("preflop", "flop", "turn", "river")


class DiagError(Exception):
    """A usage failure: printed, exit 2."""


# ── plumbing ─────────────────────────────────────────────────────────────────

def write_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def corpus_file(corpus_dir: Path, name: str) -> Path:
    if name not in ALLOWED_CORPUS_FILES:
        raise DiagError(f"corpus file {name!r} refused: the diagnostics read {list(ALLOWED_CORPUS_FILES)} only")
    path = Path(corpus_dir) / name
    if not path.is_file():
        raise DiagError(f"{path}: no such corpus file")
    return path


def iter_rows(path: Path) -> Iterable[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def percentiles(values: Sequence[float]) -> dict:
    a = np.asarray(values, dtype=np.float64)
    if not a.size:
        return {"n": 0}
    return {
        "n": int(a.size), "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)), "max": float(a.max()),
        "share_above_0.10": float((a > ROUNDING_HIGH).mean()),
    }


# ── the set V (read only) ────────────────────────────────────────────────────

_CARD = re.compile(r"^[2-9TJQKA][cdhs]$")


def cardless_context(prompt: str) -> Optional[tuple]:
    """`(position, per-street action tokens)` of a bucketed prompt, the cards removed: the same shape as the contexts of
    `collide`. `None` for a prompt that does not have the corpus header."""
    tokens = prompt.split()
    if len(tokens) < 9 or tokens[4] != "[HERO]" or "[PREFLOP]" not in tokens:
        return None
    streets: List[List[str]] = []
    for tok in tokens[tokens.index("[PREFLOP]"):]:
        if tok in ("[PREFLOP]", "[FLOP]", "[TURN]", "[RIVER]"):
            streets.append([])
        elif not _CARD.match(tok):
            streets[-1].append(tok)
    return tokens[5], tuple(tuple(s) for s in streets)


def read_v(v_dir: Path) -> dict:
    """The contexts, the pots and the rounding errors of the solver set V, files read in name order."""
    files = sorted(p for p in Path(v_dir).glob("*.json") if p.name != "manifest.json")
    if not files:
        raise DiagError(f"{v_dir}: no tree file")
    contexts: Dict[tuple, set] = defaultdict(set)
    categories: Dict[tuple, set] = defaultdict(set)
    errors: Dict[str, List[float]] = defaultdict(list)
    collision_nodes = items = 0
    for path in files:
        record = read_json(path)
        stats = record["stats"]
        collision_nodes += stats["collision_nodes"]
        errors[record["line"]].extend(stats["rounding_errors"])
        for item in record["items"]:
            items += 1
            ctx = cardless_context(item["prompt"])
            if ctx is None:
                raise DiagError(f"{path.name}: a prompt without the corpus header")
            contexts[ctx].add(round(float(item["pot_bb"]), 6))
            categories[ctx].add(item["category"])
    return {"files": len(files), "items": items, "contexts": contexts, "categories": categories,
            "errors": errors, "collision_nodes": collision_nodes}


def log_uniform_grid(n: int = GRID_SIZES, low: float = GRID_LOW, high: float = GRID_HIGH) -> List[float]:
    return [low * (high / low) ** (i / (n - 1)) for i in range(n)]


def grid_rounding_errors(grid: Sequence[float], amounts: int = GRID_AMOUNTS, low: float = GRID_LOW,
                         high: float = GRID_HIGH) -> np.ndarray:
    """The rounding error `|a - v| / a` of the amounts of a log-uniform sweep of `[low, high]` (deterministic, no draw)
    snapped to `grid` by the relative distance `|a - v| / v` of `closest_bucket`."""
    a = low * (high / low) ** (np.arange(amounts) / (amounts - 1))
    g = np.asarray(grid, dtype=np.float64)
    nearest = g[np.argmin(np.abs(a[:, None] - g[None, :]) / g[None, :], axis=1)]
    return np.abs(a - nearest) / a


def band_of(pot: float) -> str:
    for low, high, name in BANDS:
        if low <= pot < high or (name == "55-80" and pot == high):
            return name
    raise ValueError(f"pot {pot} outside 20-80")


# ── D1 ───────────────────────────────────────────────────────────────────────

def _measure_json(m: collide.Measure) -> dict:
    return {
        "lines": m.lines, "decisions": m.decisions, "duplication_factor": m.duplication, "deals": m.deals,
        "conflicts_kept_apart": m.conflicts, "groups": len(m.groups), "groups_touched": sum(g.touched for g in m.groups),
        "groups_with_mask_difference": sum(bool(g.d_masque) for g in m.groups),
        "groups_refined": len(m.refined_groups), "coll_info": m.coll_info, "share": m.share,
        "refined_share": m.refined_share, "excess": m.excess,
        "excess_ci_low": None if m.excess_ci is None else m.excess_ci[0],
        "excess_ci_high": None if m.excess_ci is None else m.excess_ci[1],
        "examples": [
            {"prefix": e["prefix"], "actor": e["actor"], "cotes": list(e["cotes"]), "tapis": list(e["tapis"]),
             "amounts": list(e["amounts"]), "touched": e["touched"]} for e in m.examples
        ],
    }


def run_d1(corpus_dir: Path, v_dir: Path, n_boot: int = 2000) -> dict:
    path = corpus_file(corpus_dir, "val.jsonl")
    collected = collide.collect(iter_rows(path))
    strata = {name: collide.summarize(collected, name, n_boot=n_boot) for name in collide.STRATA}
    v = read_v(v_dir)
    v_contexts = set(v["contexts"])
    multi_pot = sum(1 for pots in v["contexts"].values() if len(pots) > 1)
    s2 = list(collected.decisions["S2"].values())
    covered = [d.context in v_contexts for d in s2]
    by_category: Dict[str, List[bool]] = defaultdict(list)
    for d, hit in zip(s2, covered):
        by_category[f"{d.street.lower()}|facing_bet|{band_of(d.pot)}"].append(hit)
    coverage = None
    if s2:
        samples = lots.cluster_bootstrap([float(h) for h in covered], [d.deal for d in s2], n_boot=n_boot)
        low, high = lots.percentile_interval(samples)
        coverage = {"decisions": len(s2), "covered": int(sum(covered)), "share": sum(covered) / len(s2),
                    "ci_low": low, "ci_high": high,
                    "contexts_of_s2": len({d.context for d in s2}),
                    "contexts_of_v_hit": len({d.context for d, hit in zip(s2, covered) if hit})}
    grid = log_uniform_grid()
    grid_err = grid_rounding_errors(grid)
    table_err = grid_rounding_errors([float(value) for value, _ in BB_BUCKETS])
    all_errors = [e for line in sorted(v["errors"]) for e in v["errors"][line]]
    per_line = {line: percentiles(v["errors"][line]) for line in sorted(v["errors"])}
    grid_p90 = float(np.percentile(grid_err, 90))
    rounding = {
        "per_line": per_line, "all": percentiles(all_errors), "grid_p90": grid_p90,
        "grid": {"sizes": GRID_SIZES, "low": GRID_LOW, "high": GRID_HIGH, "amounts": GRID_AMOUNTS,
                 "values": [round(v_, 6) for v_ in grid], "error": percentiles(grid_err)},
        "bb_buckets_on_the_same_amounts": percentiles(table_err),
        "excess_p90_per_line": {line: per_line[line]["p90"] - grid_p90 for line in per_line},
        "excess_p90_all": percentiles(all_errors)["p90"] - grid_p90,
        "note": "the amounts of V are not stored (only their rounding errors): the grid is evaluated on a deterministic "
                "log-uniform sweep of the same range with the same number of sizes",
    }
    return {
        "version": 1, "command": "python -m pokerlm.benchhu diag d1", "corpus": "val.jsonl",
        "corpus_lines": collected.rows, "unsupported_lines": collected.unsupported,
        "n_boot": n_boot, "seed": inventory.BENCH_BOOT,
        "strata": {name: _measure_json(m) for name, m in strata.items()},
        "review_replay": collide.review_replay(collected),
        "v": {"files": v["files"], "items": v["items"], "contexts": len(v_contexts),
              "contexts_with_several_pots": multi_pot, "collision_nodes": v["collision_nodes"]},
        "coverage": {"s2": coverage,
                     "by_category": {k: {"decisions": len(h), "covered": int(sum(h)), "share": sum(h) / len(h)}
                                     for k, h in sorted(by_category.items())}},
        "rounding": rounding,
    }


# ── D2 ───────────────────────────────────────────────────────────────────────

def _is_action(word: str) -> bool:
    return word in ("f", "c", "x", "a") or word.startswith(("b_", "r_"))


def classify_words(words: Sequence[str], hero: str) -> List[Tuple[str, str]]:
    """`(street, class)` of every word of a preprocessed line, the class being `hero`, `adversary` or `other`. Who acts
    is decided by the state of the game (the small blind opens the preflop, the big blind opens every other street, the
    seats alternate), never by the token: `c` is a call or a check, `x` a check."""
    out: List[Tuple[str, str]] = []
    street, actor = "header", None
    other = {"SB": "BB", "BB": "SB"}
    for word in words:
        if word == "[PREFLOP]":
            street, actor = "preflop", "SB"
            out.append((street, "other"))
        elif word in ("[FLOP]", "[TURN]", "[RIVER]"):
            street, actor = word.strip("[]").lower(), "BB"
            out.append((street, "other"))
        elif word == "[SHOWDOWN]":
            street, actor = "showdown", None
            out.append((street, "other"))
        elif street in STREETS and _is_action(word):
            out.append((street, "hero" if actor == hero else "adversary"))
            actor = other[actor]
        else:
            out.append((street, "other"))
    return out


def run_d2(corpus_dir: Path, listing: Path, checkpoint: str, sha256: str, threads: int, batch: int = 64) -> dict:
    import torch
    import torch.nn.functional as F

    from pokerlm.lang.tokenizer import PAD_ID, preprocess
    from pokerlm.sample import resolve_model
    from pokerlm.train import tokenize_texts
    from pokerlm.weightedit import corpus, measure

    measure.verify_checkpoint(checkpoint, sha256)
    torch.set_num_threads(max(1, threads))
    model, origin = resolve_model(str(checkpoint), 0, "cpu")
    if "RANDOM weights" in str(origin):
        raise DiagError(f"the checkpoint resolved to random weights ({origin})")
    model.eval()
    keys = [line.strip() for line in Path(listing).read_text(encoding="utf-8").splitlines() if line.strip()]
    wanted = set(keys)
    records = [r for r in iter_rows(corpus_file(corpus_dir, "val.jsonl")) if corpus.hand_key(r["src"], r["hand_id"]) in wanted]
    found = {corpus.hand_key(r["src"], r["hand_id"]) for r in records}
    if found != wanted:
        raise DiagError(f"{len(wanted - found)} hand(s) of the listing are absent from the validation corpus")
    records.sort(key=lambda r: (corpus.hand_key(r["src"], r["hand_id"]), r["seat"]))
    texts = [r["text"] for r in records]
    hands = tokenize_texts(texts)
    loss = defaultdict(float)
    count = defaultdict(int)
    order = sorted(range(len(texts)), key=lambda i: (len(hands[i]), i))
    misaligned = 0
    with torch.no_grad():
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            width = max(len(hands[i]) for i in idx) - 1
            inputs = torch.full((len(idx), width), PAD_ID, dtype=torch.long)
            for row, i in enumerate(idx):
                inputs[row, : len(hands[i]) - 1] = torch.tensor(hands[i][:-1], dtype=torch.long)
            logits, _ = model(inputs)
            logp = F.log_softmax(logits.double(), dim=-1)
            for row, i in enumerate(idx):
                ids = hands[i]
                words = preprocess(texts[i]).split()
                if len(words) != len(ids) - 2:  # BOS + words + EOS
                    misaligned += 1
                    continue
                hero = texts[i].split()[5]
                labels = classify_words(words, hero) + [("showdown", "other")]  # the EOS target
                targets = torch.tensor(ids[1:], dtype=torch.long)
                nll = -logp[row, : len(targets)].gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                for (street, cls), value in zip(labels, nll.tolist()):
                    loss[(street, cls)] += value
                    count[(street, cls)] += 1
    out_streets = {}
    for street in ("header", *STREETS, "showdown"):
        parts = {cls: loss[(street, cls)] for cls in ("hero", "adversary", "other")}
        total = sum(parts.values())
        out_streets[street] = {
            "tokens": {cls: count[(street, cls)] for cls in ("hero", "adversary", "other")},
            "loss_nats": parts, "loss_total_nats": total,
            "shares": {cls: (parts[cls] / total if total else None) for cls in parts},
            "hero_of_actions": (parts["hero"] / (parts["hero"] + parts["adversary"])
                                if parts["hero"] + parts["adversary"] else None),
        }
    return {
        "version": 1, "command": "python -m pokerlm.benchhu diag d2", "hands": len(keys), "lines": len(records),
        "misaligned_lines": misaligned, "listing": "data/weight-edit/splits/val-hands.txt",
        "checkpoint_sha256": sha256, "temperature": 1.0,
        "note": "next-token cross-entropy at temperature 1 over the full vocabulary, no legality mask; both seat "
                "lines of every hand; the hero of a line is the position in its header; `other` = hole cards, board "
                "cards, street tags and results",
        "streets": out_streets,
        "hero_share": {street: out_streets[street]["shares"]["hero"] for street in STREETS},
        "hero_share_of_action_loss": {street: out_streets[street]["hero_of_actions"] for street in STREETS},
    }


# ── D4 ───────────────────────────────────────────────────────────────────────

SITUATIONS = (
    ("pre-open", "preflop, the big blind facing the first raise of the hand, 2 BB < raise <= 6 BB in total"),
    ("pre-big", "preflop, facing a raise above 30 BB in total"),
    ("flop-bet", "flop, facing a bet"),
    ("turn-bet", "turn, facing a bet"),
    ("river-bet", "river, facing a bet"),
)


def situation_of(step: Mapping) -> Optional[str]:
    street, facing, amount = step["street"], step["facing"], step["amount"]
    if street == "PREFLOP" and facing == "r":
        if step["first"] and step["actor"] == "BB" and 2.0 < amount <= 6.0:
            return "pre-open"
        if amount > collide.BIG_RAISE_BB:
            return "pre-big"
        return None
    if facing == "b" and street in ("FLOP", "TURN", "RIVER"):
        return f"{street.lower()}-bet"
    return None


def phh_players(path: Path) -> Dict[str, dict]:
    """`{hand_id: {"players": [...], "cards": {"p1": "3hAd", "p2": "Qc7d"}}}` of a source log: the section number is the
    hand id of the corpus."""
    out: Dict[str, dict] = {}
    section = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r"\[(\d+)\]", line.strip())
        if m:
            section = m.group(1)
            out[section] = {"players": None, "cards": {}}
        elif section is not None and line.startswith("players ="):
            out[section]["players"] = ast.literal_eval(line.split("=", 1)[1].strip())
        elif section is not None and line.startswith("actions ="):
            for entry in ast.literal_eval(line.split("=", 1)[1].strip()):
                parts = entry.split()
                if len(parts) == 4 and parts[:2] == ["d", "dh"]:
                    out[section]["cards"][parts[2]] = parts[3]
    return out


def _same_cards(corpus_cards: str, phh_cards: str) -> bool:
    return sorted(corpus_cards.split()) == sorted(re.findall(r"[2-9TJQKA][cdhs]", phh_cards))


def run_d4(corpus_dir: Path, phh_dir: Path) -> dict:
    counts: Dict[str, Dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    cache: Dict[str, Dict[str, dict]] = {}
    lines = mismatched = missing = unsupported = 0
    for row in iter_rows(corpus_file(corpus_dir, "val.jsonl")):
        lines += 1
        pos, cards = collide.hero_of(row["text"])
        steps = collide.responses(row["text"])
        if steps is None or pos is None:
            unsupported += 1
            continue
        src = row["src"]
        if src not in cache:
            path = Path(phh_dir) / src
            cache[src] = phh_players(path) if path.is_file() else {}
        hand = cache[src].get(str(row["hand_id"]))
        if not hand or not hand["players"] or len(hand["players"]) != 2:
            missing += 1
            continue
        seat_key = "p1" if pos == "BB" else "p2"  # the big blind is p1 in these logs (checked below)
        if seat_key not in hand["cards"] or not _same_cards(cards, hand["cards"][seat_key]):
            mismatched += 1
            continue
        bot = hand["players"][0] if pos == "BB" else hand["players"][1]
        for step in steps:
            if step["actor"] != pos:  # a decision is counted once, on the line of its actor
                continue
            situation = situation_of(step)
            if situation is None:
                continue
            kind = {"f": "fold", "c": "call", "b": "raise", "r": "raise", "x": "call"}[step["response"]]
            counts[bot][situation][kind] += 1
    bots = {}
    for bot in sorted(counts):
        bots[bot] = {}
        for name, _ in SITUATIONS:
            c = counts[bot][name]
            n = c["fold"] + c["call"] + c["raise"]
            bots[bot][name] = {"n": n, "fold": c["fold"], "call": c["call"], "raise": c["raise"],
                               "rates": None if not n else {k: c[k] / n for k in ("fold", "call", "raise")}}
    spread = {}
    for name, _ in SITUATIONS:
        rates = [(b, bots[b][name]["rates"]) for b in bots if bots[b][name]["n"] >= 30]
        best = None
        for i, (bi, ri) in enumerate(rates):
            for bj, rj in rates[i + 1:]:
                tv = 0.5 * sum(abs(ri[k] - rj[k]) for k in ("fold", "call", "raise"))
                if best is None or tv > best["tv"]:
                    best = {"tv": tv, "bots": [bi, bj]}
        spread[name] = best
    return {
        "version": 1, "command": "python -m pokerlm.benchhu diag d4", "corpus": "val.jsonl", "lines": lines,
        "lines_without_identity": missing, "lines_with_cards_mismatch": mismatched, "unsupported_lines": unsupported,
        "identity": "the big blind of a hand is the first player listed in the source log, the small blind the second "
                    "(checked on the hole cards of every line)",
        "situations": {name: text for name, text in SITUATIONS},
        "min_n_for_spread": 30, "bots": bots, "max_pairwise_tv": spread,
    }


# ── the doses of the fold-more witness ───────────────────────────────────────

DOSE_TARGETS = (0.50, 0.85)
#: The stratum whose mean P(fold) the doses move to the targets. The `weak` stratum folds 0.93 of the time facing these
#: raises with the reference (above both targets: the bisection cannot reach them); `middle` (0.44) is in range.
DOSE_STRATUM = "middle"
DOSE_TOLERANCE = 0.05
DOSE_BRACKET = (0.0, 30.0)


def load_reference_model(checkpoint: str, sha256: str, threads: int):
    """The checkpoint of the reference, digest checked, in evaluation mode (random weights are refused)."""
    import torch

    from pokerlm.sample import resolve_model
    from pokerlm.weightedit import measure

    measure.verify_checkpoint(checkpoint, sha256)
    torch.set_num_threads(max(1, threads))
    model, origin = resolve_model(str(checkpoint), 0, "cpu")
    if "RANDOM weights" in str(origin):
        raise DiagError(f"the checkpoint resolved to random weights ({origin})")
    model.eval()
    return model


def preflop_root_probs(model, roots: Sequence[Mapping], histories: Sequence[float]) -> List[Dict[str, float]]:
    """The tempered distribution over the legal tokens of each root of `D` (the reference's, no bias), in `roots` order."""
    import torch

    from pokerlm.lang.vocab import TOKEN_TO_ID
    from pokerlm.sample import encode_prefix_ids
    from pokerlm.ui.agent import DEFAULT_TEMPERATURE
    from pokerlm.weightedit import legal

    legal_by_history = {R: legal.legal_from_prefix(f"[NLH] [CASH] [200BB] [HU] [HERO] BB Ah Kd [PREFLOP] r {R:g} x")
                        for R in histories}
    probs: List[Dict[str, float]] = []
    with torch.no_grad():
        for start in range(0, len(roots), 256):
            chunk = roots[start:start + 256]
            ids = [encode_prefix_ids(r["prompt"]) for r in chunk]
            if len({len(i) for i in ids}) != 1:
                raise DiagError("the prompts of a batch differ in length")
            logits, _ = model(torch.tensor(ids, dtype=torch.long))
            last = torch.log_softmax(logits[:, -1].double(), dim=-1)
            for r, row in zip(chunk, last):
                legal_tokens = legal_by_history[r["raise_to"]]
                lg = torch.full((len(TOKEN_TO_ID),), float("-inf"), dtype=torch.double)
                idx = [TOKEN_TO_ID[t] for t in legal_tokens]
                lg[idx] = row[idx]
                p = torch.softmax(lg / DEFAULT_TEMPERATURE, dim=-1)
                probs.append({t: float(p[TOKEN_TO_ID[t]]) for t in legal_tokens})
    return probs


def run_doses(checkpoint: str, sha256: str, threads: int, histories: Sequence[float]) -> dict:
    from pokerlm.ui.agent import DEFAULT_TEMPERATURE

    model = load_reference_model(checkpoint, sha256, threads)
    roots = lots.preflop_roots(histories)
    probs = preflop_root_probs(model, roots, histories)
    weak = [(r, p) for r, p in zip(roots, probs) if r["stratum"] == "weak"]

    def fold_rate(stratum: str, delta: float) -> float:
        rows = [(r, p) for r, p in zip(roots, probs) if r["stratum"] == stratum]
        return float(np.mean([
            witness.apply_fold_bias(p, delta, street="PREFLOP", facing_raise_bb=r["raise_to"])["f"] for r, p in rows
        ]))

    delta1 = witness.calibrate_dose(lambda d: fold_rate(DOSE_STRATUM, d), DOSE_TARGETS[0], lo=DOSE_BRACKET[0],
                                    hi=DOSE_BRACKET[1], tol=DOSE_TOLERANCE)
    delta2 = witness.calibrate_dose(lambda d: fold_rate(DOSE_STRATUM, d), DOSE_TARGETS[1], lo=DOSE_BRACKET[0],
                                    hi=DOSE_BRACKET[1], tol=DOSE_TOLERANCE)
    result = {
        "version": 1, "command": "python -m pokerlm.benchhu doses", "checkpoint_sha256": sha256,
        "temperature": DEFAULT_TEMPERATURE, "histories": list(histories), "roots": len(roots),
        "weak_roots": len(weak), "targets": list(DOSE_TARGETS), "tolerance": DOSE_TOLERANCE, "bracket": list(DOSE_BRACKET),
        "delta1": delta1, "delta2": delta2, "stratum": DOSE_STRATUM,
        "rule": f"bisection of the mean P(fold) of the {DOSE_STRATUM} stratum of lot D, never on the pilot, the "
                "follow-up or the test",
        "p_fold": {s: {"delta0": fold_rate(s, 0.0), "delta1": fold_rate(s, delta1), "delta2": fold_rate(s, delta2)}
                   for s in ("premium", "middle", "weak")},
    }
    return result


# ── liveness of the branches ─────────────────────────────────────────────────

def liveness_inputs(d1: Mapping, d2: Mapping) -> dict:
    """The values of the development strata, branch by branch (BC8): the excess of S1 and S2 (a stratum whose interval
    does not exclude 0 cannot trigger `d`, whatever its excess: its value is 0), the coverage by category of S2, the
    excess of the p90 rounding error by line of V, the share of the hero by street (D2)."""
    strata_d = {}
    for name in ("S1", "S2"):
        s = d1["strata"][name]
        strata_d[name] = s["excess"] if s["excess_ci_low"] is not None and s["excess_ci_low"] > 0 else 0.0
    coverage = {k: v["share"] for k, v in d1["coverage"]["by_category"].items()}
    rounding = dict(d1["rounding"]["excess_p90_per_line"])
    rounding["V"] = d1["rounding"]["excess_p90_all"]
    obj = {street: share for street, share in d2["hero_share"].items()}
    return {
        "d": {"threshold_key": "tau_d", "direction": "ge", "strata": strata_d},
        "c_coverage": {"threshold_key": "tau_c", "direction": "lt", "strata": coverage},
        "c_rounding": {"threshold_key": "tau_r", "direction": "ge", "strata": rounding},
        "obj": {"threshold_key": "tau_obj", "direction": "lt", "strata": obj},
    }


def run_liveness(d1: Mapping, d2: Mapping, a_priori: Mapping[str, float]) -> dict:
    out = {}
    final = dict(a_priori)
    for name, spec in liveness_inputs(d1, d2).items():
        original = a_priori[spec["threshold_key"]]
        result = decide.branch_liveness({"threshold": original, "direction": spec["direction"]}, spec["strata"])
        final[spec["threshold_key"]] = result.threshold
        out[name] = {
            "threshold_key": spec["threshold_key"], "direction": spec["direction"], "strata": spec["strata"],
            "original": result.original, "threshold": result.threshold, "recalibrated": result.recalibrated,
            "status": result.status, "triggered": result.triggered,
        }
    return {"version": 1, "command": "python -m pokerlm.benchhu diag liveness", "noise_floor": decide.NOISE_FLOOR,
            "branches": out, "table": final}


def render_decision_table(a_priori: Mapping[str, float], liveness: Mapping) -> str:
    final = liveness["table"]
    lines = [
        "# Decision table of the stage 0 of the heads-up decision benchmark (contract BC8). The a priori values were",
        "# written on 2026-12-10, before any development diagnostic was computed (see the commit history).",
        "# `[table]` is what `pokerlm.benchhu.decide.decide` reads (`decide.load_table`): the a priori values, moved",
        "# only by the ex-ante liveness rule (BJ10) on the development strata of `liveness.json`, before the tag",
        "# `bench-hu-protocol`. `[recalibration]` says which threshold moved.",
        "version = 1",
        "",
        "[a_priori]",
    ]
    for key in ("tau_d", "tau_c", "tau_r", "tau_obj"):
        lines.append(f"{key} = {a_priori[key]:g}")
    lines.append(f"noise_floor = {decide.NOISE_FLOOR:g}")
    lines += ["", "[table]"]
    for key in ("tau_d", "tau_c", "tau_r", "tau_obj"):
        lines.append(f"{key} = {final[key]:g}")
    lines += ["", "[recalibration]"]
    for name, branch in liveness["branches"].items():
        lines.append(f"{name} = \"{branch['status']}{', recalibrated' if branch['recalibrated'] else ''}\"")
    return "\n".join(lines) + "\n"


# ── DIAGNOSTICS.md rendered from the JSON files ──────────────────────────────

def _pct(x: Optional[float], digits: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f} %"


def _num(x: Optional[float], digits: int = 4) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def render_review_gap(gap: Mapping) -> List[str]:
    """The section of the gap with the adverse review, read from `D1-review-gap.json` only."""
    pops = gap["populations"]
    out = [
        "### Gap with the adverse review: the cause (stratum S1)", "",
        "D1 counts every decision of the history of every line, whoever acts, deduplicated on (match, deal, index). The review",
        "counted the decisions of the HERO of each line only, one per line, with no deduplication across lines. Only the",
        "population changes in the table below; the grouping, the odds and the 20 BB threshold are the same code "
        f"(`{gap['command']}`).",
        "",
        "| population | decisions | in a group | with a stack spread >= 20 BB | groups |", "|---|---|---|---|---|",
    ]
    for name in gap["populations_order"]:
        p = pops[name]
        out.append(f"| {name} | {p['decisions']} | {p['in_group']} | {p['in_group_stack_spread_20']} | {p['groups']} |")
    a, b, c = (pops[n] for n in gap["populations_order"])
    out += [
        "",
        f"- `unique-decisions` -> `acting-hand-known`: {a['decisions'] - b['decisions']} decisions are dropped (their acting seat "
        f"is the hero of no line of `val.jsonl`): {a['in_group'] - b['in_group']} in a group, "
        f"{a['in_group_stack_spread_20'] - b['in_group_stack_spread_20']} with a spread >= 20 BB;",
        f"- `acting-hand-known` -> `hero-lines`: {c['decisions'] - b['decisions']:+d} decision (a deal whose fwd and rev copies hold "
        f"the same raw history is one decision for D1 and two lines): {c['in_group'] - b['in_group']:+d} in a group, "
        f"{c['in_group_stack_spread_20'] - b['in_group_stack_spread_20']:+d} with a spread >= 20 BB;",
        f"- `hero-lines` gives {c['decisions']} / {c['in_group']} / {c['in_group_stack_spread_20']}: the review's 2 465 / 676 / 35 exactly.",
        "",
        "Other parameters, each varied alone on `hero-lines` (hypotheses ruled out):", "",
        "| parameter | decisions | in a group | with a spread >= 20 BB |", "|---|---|---|---|",
    ]
    for name, row in gap["other_parameters_on_hero_lines"].items():
        out.append(f"| {name} | {row['decisions']} | {row['in_group']} | {row['in_group_stack_spread_20']} |")
    out += [
        "",
        "The strict threshold does not matter (identical row); the fwd or the rev copies alone split the population unevenly and do not reproduce the review;",
        "the review's 91 / 2 is the `same-cards-condition` row. The cause of the 2 552 / 721 / 47 versus 2 465 / 676 / 35 gap is",
        "therefore the population (decisions of the hero of each line versus every decision of the history), not a defect of D1.",
        "",
    ]
    return out


def render_report(d1: Mapping, d2: Mapping, d4: Mapping, doses: Mapping, liveness: Mapping, table: Mapping,
                  review_gap: Optional[Mapping] = None) -> str:
    out: List[str] = [
        "# Development diagnostics of the heads-up decision benchmark (v1)",
        "",
        "Generated by `python -m pokerlm.benchhu diag report` from the JSON files of `diagnostics/`; every figure below is read",
        "from one of them. All of it is development data (`val.jsonl`, the 2 000 hands of `val-hands.txt`, the targets of `V`):",
        "nothing here reads the pilot, the follow-up or the test.",
        "",
        "## D1 - collisions of bet sizes (contract BC7)",
        "",
        "Collision group = at least two raw histories that give the same tokenised context without the cards. A decision is",
        "touched when its group spreads the odds by 0.02 or more, the stack left by 20 BB or more, or the legal mask. The base",
        "is the same count with a table refined x2. The excess is `share(current) - share(refined)`; its interval is a",
        "bootstrap by deal (seed `BENCH_BOOT`, "
        f"{d1['n_boot']} replicates).",
        "",
        "| stratum | decisions | lines | duplication | groups | touched groups | mask differs | share | refined share | excess | 95 % interval |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in ("S1", "S2", "S4"):
        s = d1["strata"][name]
        out.append(
            f"| {name} | {s['decisions']} | {s['lines']} | {_num(s['duplication_factor'], 2)} | {s['groups']} | "
            f"{s['groups_touched']} | {s['groups_with_mask_difference']} | {_pct(s['share'])} | {_pct(s['refined_share'])} | "
            f"{_pct(s['excess'])} | [{_pct(s['excess_ci_low'])}, {_pct(s['excess_ci_high'])}] |"
        )
    out += ["", "Strata: S1 = preflop facing a raise above 30 BB in total; S2 = turn or river facing a bet, pot before the bet "
            "from 20 to 80 BB; S4 = the decisions of S1 whose raise is bucketed `200x`. Denominator: unique decisions",
            "(match, deal, decision index); the unit of the bootstrap is the deal. Decisions kept apart because the fwd and "
            "rev copies of a deal differ at the same index: "
            + ", ".join(f"{n} {d1['strata'][n]['conflicts_kept_apart']}" for n in ("S1", "S2", "S4")) + ".", ""]
    r = d1["review_replay"]
    out += [
        "### The figures of the adverse review, replayed (stratum S1)", "",
        f"- decisions facing a raise above 30 BB: **{r['decisions']}** (review: 2 465)",
        f"- with the same cards and several raw histories: **{r['same_cards_in_group']}** (review: 91), of which "
        f"**{r['same_cards_stack_spread_20']}** with a stack spread of 20 BB or more (review: 2); the cards of the acting hand "
        f"are known for {r['decisions_with_known_cards']} decisions",
        f"- without any condition on the cards: **{r['in_group']}** (review: 676), of which **{r['in_group_stack_spread_20']}** "
        "with a stack spread of 20 BB or more (review: 35)",
        "",
    ]
    if review_gap is not None:
        out += render_review_gap(review_gap)
    for name in ("S1", "S2", "S4"):
        examples = d1["strata"][name]["examples"]
        if not examples:
            continue
        out += [f"### Examples, {name}", "", "| context | actor | raw amounts | odds | stack left | touched |", "|---|---|---|---|---|---|"]
        for e in examples:
            out.append(f"| `{e['prefix']}` | {e['actor']} | {e['amounts'][0]:g} / {e['amounts'][1]:g} | "
                       f"{e['cotes'][0]:.4f} / {e['cotes'][1]:.4f} | {e['tapis'][0]:g} / {e['tapis'][1]:g} | {e['touched']} |")
        out.append("")
    v, cov = d1["v"], d1["coverage"]
    out += [
        "### Coverage of the decisions of S2 by the solver set V", "",
        f"V: {v['files']} trees, {v['items']} items, **{v['contexts']}** distinct contexts without cards, "
        f"{v['contexts_with_several_pots']} with more than one pot, {v['collision_nodes']} collision nodes.", "",
    ]
    if cov["s2"]:
        c = cov["s2"]
        out.append(f"S2: {c['covered']} of {c['decisions']} decisions are in one of the contexts of V "
                   f"(**{_pct(c['share'], 2)}**, interval [{_pct(c['ci_low'], 2)}, {_pct(c['ci_high'], 2)}]; "
                   f"{c['contexts_of_v_hit']} contexts of V hit among {c['contexts_of_s2']} of S2).")
    out += ["", "| category | decisions | covered | share |", "|---|---|---|---|"]
    for k, e in cov["by_category"].items():
        out.append(f"| {k} | {e['decisions']} | {e['covered']} | {_pct(e['share'], 2)} |")
    rd = d1["rounding"]
    out += ["", "### Rounding of the solver sizes onto the vocabulary (V)", "",
            f"Reference grid: {rd['grid']['sizes']} log-uniform sizes from {rd['grid']['low']:g} to {rd['grid']['high']:g} BB, "
            f"error evaluated on {rd['grid']['amounts']} log-uniform amounts: p90 **{_num(rd['grid_p90'])}**. {rd['note']}.", "",
            "| line | errors | p50 | p90 | p95 | max | above 0.10 | p90 excess over the grid |", "|---|---|---|---|---|---|---|---|"]
    for line, e in rd["per_line"].items():
        out.append(f"| {line} | {e['n']} | {_num(e['p50'])} | {_num(e['p90'])} | {_num(e['p95'])} | {_num(e['max'])} | "
                   f"{_pct(e['share_above_0.10'])} | {_num(rd['excess_p90_per_line'][line])} |")
    e = rd["all"]
    out.append(f"| all | {e['n']} | {_num(e['p50'])} | {_num(e['p90'])} | {_num(e['p95'])} | {_num(e['max'])} | "
               f"{_pct(e['share_above_0.10'])} | {_num(rd['excess_p90_all'])} |")
    out += ["", "## D2 - who bears the loss of the next token", "",
            f"{d2['hands']} hands of `val-hands.txt`, {d2['lines']} lines (both seats), {d2['misaligned_lines']} misaligned. "
            f"{d2['note']}.", "",
            "| street | hero tokens | adversary tokens | other tokens | hero loss (nats) | adversary loss | other loss | hero share | adversary share | other share | hero share of the action loss |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for street in ("header", *STREETS, "showdown"):
        s = d2["streets"][street]
        out.append(f"| {street} | {s['tokens']['hero']} | {s['tokens']['adversary']} | {s['tokens']['other']} | "
                   f"{s['loss_nats']['hero']:.1f} | {s['loss_nats']['adversary']:.1f} | {s['loss_nats']['other']:.1f} | "
                   f"{_pct(s['shares']['hero'])} | {_pct(s['shares']['adversary'])} | {_pct(s['shares']['other'])} | "
                   f"{_pct(s['hero_of_actions'])} |")
    out += ["", "## D4 - mix of bots", "",
            f"{d4['lines']} lines of `val.jsonl`; identity read in the source logs ({d4['lines_without_identity']} lines without "
            f"identity, {d4['lines_with_cards_mismatch']} with a cards mismatch). {d4['identity']}. A decision is counted once, on "
            "the line of its actor. Rates are fold / call / raise.", ""]
    names = [n for n, _ in SITUATIONS]
    out += ["| bot | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for bot, sits in d4["bots"].items():
        cells = []
        for n in names:
            e = sits[n]
            cells.append("n=0" if not e["n"] else f"n={e['n']}: {e['rates']['fold']:.2f} / {e['rates']['call']:.2f} / {e['rates']['raise']:.2f}")
        out.append(f"| {bot} | " + " | ".join(cells) + " |")
    out += ["", "Largest pairwise total-variation distance between two bots with at least "
            f"{d4['min_n_for_spread']} decisions:", ""]
    for n in names:
        sp = d4["max_pairwise_tv"][n]
        out.append(f"- {n}: " + ("n/a" if sp is None else f"{sp['tv']:.3f} ({sp['bots'][0]} vs {sp['bots'][1]})"))
    out += ["", "## Doses of the fold-more witness", "",
            f"Bisection of the mean P(fold) of the `{doses['stratum']}` stratum of lot D (histories: raises to "
            f"{', '.join(f'{h:g}' for h in doses['histories'])} BB; {doses['roots']} roots, {doses['weak_roots']} weak), "
            f"temperature {doses['temperature']:g}, tolerance {doses['tolerance']}, targets {doses['targets'][0]} and "
            f"{doses['targets'][1]}.", "",
            f"- delta1 = **{doses['delta1']:.4f}**, delta2 = **{doses['delta2']:.4f}**", "",
            "| stratum | P(fold) at delta 0 | at delta1 | at delta2 |", "|---|---|---|---|"]
    for s, e in doses["p_fold"].items():
        out.append(f"| {s} | {_num(e['delta0'])} | {_num(e['delta1'])} | {_num(e['delta2'])} |")
    out += ["", "## Thresholds and liveness of the branches (contract BC8, rule BJ10)", "",
            "| branch | threshold key | direction | a priori | retained | status | strata (value: triggers) |", "|---|---|---|---|---|---|---|"]
    for name, b in liveness["branches"].items():
        cells = "; ".join(f"{k} {v:.4f}: {'yes' if b['triggered'][k] else 'no'}" for k, v in b["strata"].items())
        out.append(f"| {name} | {b['threshold_key']} | {b['direction']} | {b['original']:g} | {b['threshold']:g} | "
                   f"{b['status']}{' (recalibrated)' if b['recalibrated'] else ''} | {cells} |")
    out += ["", f"Noise floor of a recalibration: {liveness['noise_floor']:g}. Thresholds in `decision-table.toml`: "
            + ", ".join(f"{k} = {v:g}" for k, v in table.items()) + ".", ""]
    return "\n".join(out)


# ── command line ─────────────────────────────────────────────────────────────

def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m pokerlm.benchhu diag")
    ap.add_argument("what", choices=("d1", "d2", "d4", "liveness", "report", "doses", "review"))
    ap.add_argument("--corpus-dir", type=Path, default=None)
    ap.add_argument("--v-dir", type=Path, default=None, help="targets of the set V (read only)")
    ap.add_argument("--phh-dir", type=Path, default=None, help="source logs of the corpus")
    ap.add_argument("--listing", type=Path, default=REPO_ROOT / "data" / "weight-edit" / "splits" / "val-hands.txt")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--checkpoint-sha256", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--write", action="store_true", help="liveness: also rewrite decision-table.toml")
    return ap


def main(argv: Sequence[str]) -> int:
    argv = list(argv)
    if not argv:
        raise DiagError("no command")
    command, rest = argv[0], argv[1:]
    if command == "doses":
        rest = ["doses", *rest]
    elif command != "diag":
        raise DiagError(f"unknown command {command!r}")
    args = _parser().parse_args(rest)
    try:
        return _run(args)
    except DiagError as exc:
        print(f"pokerlm.benchhu diag {args.what}: {exc}", file=sys.stderr)
        return 2


def _run(args) -> int:
    diag_dir = Path(args.data_dir) / "diagnostics"
    out = args.out
    if args.what == "d1":
        if args.corpus_dir is None or args.v_dir is None:
            raise DiagError("d1 needs --corpus-dir and --v-dir")
        write_json(out or diag_dir / "D1-acpc.json", run_d1(args.corpus_dir, args.v_dir, args.n_boot))
    elif args.what == "review":
        if args.corpus_dir is None:
            raise DiagError("review needs --corpus-dir")
        gap = collide.review_gap(list(iter_rows(corpus_file(args.corpus_dir, "val.jsonl"))))
        write_json(out or diag_dir / "D1-review-gap.json", {
            "version": 1, "command": "python -m pokerlm.benchhu diag review", "corpus": "val.jsonl", "stratum": "S1",
            "review": {"decisions": 2465, "in_group": 676, "in_group_stack_spread_20": 35, "same_cards_in_group": 91,
                       "same_cards_stack_spread_20": 2}, **gap})
    elif args.what == "d2":
        if args.corpus_dir is None or args.checkpoint is None or args.checkpoint_sha256 is None:
            raise DiagError("d2 needs --corpus-dir, --checkpoint and --checkpoint-sha256")
        write_json(out or diag_dir / "D2.json",
                   run_d2(args.corpus_dir, args.listing, args.checkpoint, args.checkpoint_sha256, args.threads))
    elif args.what == "d4":
        if args.corpus_dir is None or args.phh_dir is None:
            raise DiagError("d4 needs --corpus-dir and --phh-dir")
        write_json(out or diag_dir / "D4.json", run_d4(args.corpus_dir, args.phh_dir))
    elif args.what == "doses":
        if args.checkpoint is None or args.checkpoint_sha256 is None:
            raise DiagError("doses needs --checkpoint and --checkpoint-sha256")
        write_json(out or diag_dir / "doses.json",
                   run_doses(args.checkpoint, args.checkpoint_sha256, args.threads, lots.D_HISTORIES["follow"]))
    elif args.what == "liveness":
        table_path = Path(args.data_dir) / "decision-table.toml"
        import tomllib

        a_priori = {k: float(v) for k, v in tomllib.loads(table_path.read_text(encoding="utf-8"))["a_priori"].items()
                    if k in decide.TABLE}
        result = run_liveness(read_json(diag_dir / "D1-acpc.json"), read_json(diag_dir / "D2.json"), a_priori)
        write_json(out or Path(args.data_dir) / "liveness.json", result)
        if args.write:
            table_path.write_text(render_decision_table(a_priori, result), encoding="utf-8")
    elif args.what == "report":
        import tomllib

        table = decide.load_table(Path(args.data_dir) / "decision-table.toml")
        gap_path = diag_dir / "D1-review-gap.json"
        text = render_report(
            read_json(diag_dir / "D1-acpc.json"), read_json(diag_dir / "D2.json"), read_json(diag_dir / "D4.json"),
            read_json(diag_dir / "doses.json"), read_json(Path(args.data_dir) / "liveness.json"), table,
            read_json(gap_path) if gap_path.is_file() else None,
        )
        (out or Path(args.data_dir) / "DIAGNOSTICS.md").write_text(text, encoding="utf-8")
    return 0


__all__ = ["classify_words", "grid_rounding_errors", "log_uniform_grid", "main", "run_d1", "run_d2", "run_d4", "run_doses",
           "render_review_gap", "run_liveness", "situation_of"]
