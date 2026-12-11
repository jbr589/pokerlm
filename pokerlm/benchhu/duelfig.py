"""`python -m pokerlm.benchhu duelfig`: D1 on the duels of the engine (stratum S3) and the coverage of the contexts of the
reference by the solver set V, both read from the PILOT journals of the reference.

Each journal line is replayed on the public API of `Engine` (the replay of `replay.py` reads the state before an action
but not the amount the engine applied, which D1 needs): for every action the module reads the snapshot before it, the
view of the acting seat, and after it the applied action (kind, amount in BB). Two outputs, from one pass:

- `D1-duel.json`: the decisions of the REFERENCE seat facing a preflop raise above 30 BB (S3, preflop), facing a turn or
  river bet with the pot before the bet from 20 to 80 BB (S3, turn/river), and the worst case `r_200x` of the first (S4).
  Every line is turned into a corpus-format line (raw amounts, `fwd`/`rev` copies of one deal under one match name)
  and measured by `collide.collect` / `collide.summarize`, the very code of the D1 of the corpus: the same
  definitions, the same dedup, the same excess over the table refined x2, the same bootstrap by deal (seed `BENCH_BOOT`).
  Only the decisions of the reference are kept.
- `coverage.json`: the share of the reference's turn/river decisions whose context without the cards is one of the
  contexts of V (the prompt of the engine's view, cards removed by `diag.cardless_context`), over every decision and by
  category `street|situation|pot band` (the categories of V), plus the figure comparable with S2 of the corpus (facing a
  bet, pot 20 to 80).

Nothing is played: the journals are read and replayed. The unit of the bootstrap is the deal (both orientations).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

from pokerlm.benchhu import bots, collide, diag, inventory, lots
from pokerlm.league.bench import read_journal
from pokerlm.table.engine import Engine

CANDIDATE_SEAT = {"direct": 1, "mirror": 0}
SUFFIX = {"direct": "fwd.phhs", "mirror": "rev.phhs"}
STREET_NAMES = ("PREFLOP", "FLOP", "TURN", "RIVER")


def _situation(last_street_tokens: Sequence[str]) -> str:
    """`opens` | `facing_bet` | `facing_raise` | `facing_allin` from the actions of the current street."""
    if not last_street_tokens:
        return "opens"
    last = last_street_tokens[-1]
    if last.startswith("b_"):
        return "facing_bet"
    if last.startswith("r_"):
        return "facing_raise"
    if last == "a":
        return "facing_allin"
    return "opens"


def replay_reference_line(row: Mapping) -> dict:
    """`{"text": corpus-format line, "ref_pos", "decisions": [{street, context, situation, pot_bb}]}` of one journal line,
    the decisions being those of the candidate seat."""
    ref_seat = CANDIDATE_SEAT[row["orientation"]]
    engine = Engine(seed=int(row["seed"]))
    engine.start_new_hand()
    parts: List[str] = []
    last_street = None
    header = None
    decisions = []
    for seat, token in row["actions"]:
        street = engine.street
        snap = engine.snapshot(seat)
        view = list(engine.cpn_view(seat))
        if seat == ref_seat:
            if header is None:
                header = view[:8]
            ctx = diag.cardless_context(" ".join(view))
            decisions.append({"street": street, "context": ctx, "pot_bb": snap.pot_bb,
                              "situation": _situation(ctx[1][-1] if ctx else ())})
        if street != last_street:
            parts.append(f"[{street}]")
            last_street = street
        applied = engine.apply_action(token)
        if applied.kind == "fold":
            parts.append("f")
        elif applied.kind == "call":
            parts.append("c")
        elif applied.kind == "check":
            parts.append("x")
        elif applied.kind in ("bet", "raise"):
            parts += ["b" if applied.kind == "bet" else "r", f"{applied.amount_bb:g}", "x"]
        elif applied.kind == "allin":
            to = snap.street_bets_bb[seat] + snap.stacks_bb[seat]
            parts += ["r" if snap.to_call_bb > 0 else "b", f"{to:g}", "x"]
        else:
            raise ValueError(f"unknown applied action kind {applied.kind!r}")
    if header is None:
        # the reference never acted: take the header from its view at the start of the hand
        engine = Engine(seed=int(row["seed"]))
        engine.start_new_hand()
        header = list(engine.cpn_view(ref_seat))[:8]
    text = " ".join([*header, *parts, "[SHOWDOWN]"])
    return {"text": text, "ref_pos": header[5], "decisions": decisions}


def read_cells(journals: Path) -> Dict[str, List[dict]]:
    """`{bot: [journal rows]}` of the reference's pilot cells."""
    out = {}
    for bot in bots.DEVELOPMENT_OPPONENTS:
        rows = []
        for path in sorted((Path(journals) / f"vs-pilot-reference-{bot}").glob("*.jsonl")):
            rows += [row for _, row in read_journal(path)]
        out[bot] = rows
    return out


def run(journals: Path, v_dir: Path, n_boot: int = 2000) -> tuple:
    cells = read_cells(journals)
    corpus_rows, decisions = [], []
    for bot, rows in cells.items():
        for row in rows:
            line = replay_reference_line(row)
            corpus_rows.append({
                "text": line["text"], "src": f"{bot}-{row['seed']}{SUFFIX[row['orientation']]}", "hand_id": "1",
                "seat": CANDIDATE_SEAT[row["orientation"]], "ref_pos": line["ref_pos"],
            })
            decisions += [{**d, "deal": (bot, row["seed"]), "bot": bot} for d in line["decisions"]]
    collected = collide.collect(corpus_rows, keep=lambda row, d: d.actor == row["ref_pos"])
    names = {"S1": "S3_preflop", "S2": "S3_turn_river", "S4": "S4_worst_case"}
    strata = {names[s]: diag._measure_json(collide.summarize(collected, s, n_boot=n_boot)) for s in ("S1", "S2", "S4")}
    d1 = {
        "version": 1, "command": "python -m pokerlm.benchhu duelfig", "source": "pilot journals of the reference, "
        "seeds 70000-70999, against tight-aggressive, maniac, bluff-lo, bluff-hi", "n_boot": n_boot,
        "seed": inventory.BENCH_BOOT, "reference_lines": len(corpus_rows), "unsupported_lines": collected.unsupported,
        "only": "decisions of the reference seat", "strata": strata,
    }
    v = diag.read_v(v_dir)
    v_contexts = set(v["contexts"])
    tr = [d for d in decisions if d["street"] in ("TURN", "RIVER") and d["context"] is not None]

    def cat(d) -> str:
        try:
            band = diag.band_of(d["pot_bb"])
        except ValueError:
            band = "outside-20-80"
        return f"{d['street'].lower()}|{d['situation']}|{band}"

    def block(items) -> dict:
        if not items:
            return {"decisions": 0, "covered": 0, "share": None, "ci_low": None, "ci_high": None}
        hits = [float(tuple_in(d["context"], v_contexts)) for d in items]
        samples = lots.cluster_bootstrap(hits, [d["deal"] for d in items], n_boot=n_boot)
        low, high = lots.percentile_interval(samples)
        return {"decisions": len(items), "covered": int(sum(hits)), "share": sum(hits) / len(items),
                "ci_low": low, "ci_high": high, "contexts": len({d["context"] for d in items}),
                "contexts_of_v_hit": len({d["context"] for d in items if tuple_in(d["context"], v_contexts)})}

    by_category = defaultdict(list)
    for d in tr:
        by_category[cat(d)].append(d)
    s2_like = [d for d in tr if d["situation"] == "facing_bet" and not cat(d).endswith("outside-20-80")]
    cov = {
        "version": 1, "command": "python -m pokerlm.benchhu duelfig", "source": d1["source"], "n_boot": n_boot,
        "v": {"contexts": len(v_contexts), "files": v["files"]},
        "turn_river_all": block(tr), "turn_river_facing_bet_pot_20_80_like_S2": block(s2_like),
        "by_category": {k: block(v_) for k, v_ in sorted(by_category.items())},
    }
    return d1, cov


def tuple_in(context, v_contexts) -> bool:
    return context in v_contexts


def main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m pokerlm.benchhu duelfig")
    ap.add_argument("--journals", type=Path, required=True)
    ap.add_argument("--v-dir", type=Path, required=True, help="targets of the set V (read only)")
    ap.add_argument("--out-dir", type=Path, default=diag.DIAG_DIR)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(list(argv)[1:])
    d1, cov = run(args.journals, args.v_dir, args.n_boot)
    diag.write_json(args.out_dir / "D1-duel.json", d1)
    diag.write_json(args.out_dir / "coverage.json", cov)
    print(f"written {args.out_dir / 'D1-duel.json'} and {args.out_dir / 'coverage.json'}")
    return 0


__all__ = ["main", "replay_reference_line", "run"]
