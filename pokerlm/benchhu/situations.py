"""`python -m pokerlm.benchhu situations`: how often the situation of the fold-more witness arises, and whether a dose
changes the sampled action when it does (an instrument for the pilot report of the witnesses).

The fold-more witness biases the fold token `f` ONLY facing a preflop raise above 30 BB in total. A witness whose
situation never arises, or whose dose never changes the draw, plays exactly like the reference: gain 0.0 with a
standard error of 0.0 is then the correct measurement of a mute lever, not a defect of the harness. Two separate
questions, each answered by counting:

1. `faced`: the number of decisions of the candidate seat in the situation (preflop, raise above 30 BB in total
   facing the seat, `f` legal), read from the JOURNALS of the pilot (`vs-pilot-<candidate>-<bot>`, a replay on the
   public `Engine` API, no model needed) and from the duel played again here;
2. `changed`: when it arises, the number of times the dose changes the sampled token. The biased draw and the plain
   draw of the base class are both taken from the SAME generator state (restored in between), so a difference is the
   effect of the dose alone.

Nothing here changes a result of the pilot: it plays the duel again with the same checkpoint, doses and seeds, and
reads the journals. The doses are the ones of `protocol.toml` and are never altered.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from pokerlm.benchhu import bots, paired, witness
from pokerlm.league.bench import read_journal
from pokerlm.table.engine import Engine

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = REPO_ROOT / "data" / "bench-hu-v1" / "protocol.toml"
PILOT_SEEDS = (70000, 70999)
CANDIDATE_SEAT = {"direct": 1, "mirror": 0}  # the opponent bot is agent_a: seat 0 when `direct`


def in_situation(street: str, facing_raise_bb: Optional[float], legal: Iterable[str]) -> bool:
    """The situation of the witness: preflop, a raise above `BIG_RAISE_BB` in total faced, a fold available."""
    return street == "PREFLOP" and facing_raise_bb is not None and facing_raise_bb > witness.BIG_RAISE_BB \
        and witness.FOLD_TOKEN in list(legal)


# ── 1a. the journals of the pilot ────────────────────────────────────────────

def faced_in_row(row: dict) -> int:
    """Decisions of the candidate seat of one journal line that are in the situation (replay on the public API)."""
    seat_of_candidate = CANDIDATE_SEAT[row["orientation"]]
    engine = Engine(seed=int(row["seed"]))
    engine.start_new_hand()
    faced = 0
    for seat, token in row["actions"]:
        if seat == seat_of_candidate and in_situation(
            engine.street, witness.facing_raise_total_bb(engine, seat), engine.legal_actions(seat)
        ):
            faced += 1
        engine.apply_action(token)
    return faced


def faced_in_folder(folder: Path) -> dict:
    """`deals_with_it` (lines holding at least one such decision), `decisions`, `lines`."""
    lines = decisions = deals = 0
    for path in sorted(Path(folder).glob("*.jsonl")):
        for _, row in read_journal(path):
            lines += 1
            n = faced_in_row(row)
            decisions += n
            deals += n > 0
    return {"lines": lines, "decisions": decisions, "lines_with_it": deals}


def pair_differences(candidate_tsv: Path, reference_tsv: Path) -> dict:
    """`d(s) = pair_candidate(s) - pair_reference(s)` of two `pairs.tsv`: pairs, non-zero differences, sd, mean."""
    cand, ref = paired.read_pairs_tsv(candidate_tsv), paired.read_pairs_tsv(reference_tsv)
    seeds = sorted(set(cand) & set(ref))
    d = [cand[s] - ref[s] for s in seeds]
    n = len(d)
    mean = sum(d) / n if n else 0.0
    sd = (sum((x - mean) ** 2 for x in d) / (n - 1)) ** 0.5 if n > 1 else 0.0
    return {"pairs": n, "nonzero": sum(1 for x in d if x != 0.0), "sd_d": sd, "mean_d": mean}


# ── 1b. the duel, played again with counters ─────────────────────────────────

def _counting_classes():
    """`(FoldMoreAgent subclass, PokerLMAgent subclass)` that count; `torch` is imported here only."""
    from pokerlm.ui.agent import DEFAULT_TEMPERATURE, ModelAgent

    base = witness._fold_model_agent_class()

    class CountingFoldModelAgent(base):
        def _sample_legal(self, probs, legal_tokens):
            street, facing = self.situation
            if not in_situation(street, facing, legal_tokens):
                return super()._sample_legal(probs, legal_tokens)
            before = self._generator.get_state()
            biased = super()._sample_legal(probs, legal_tokens)
            after = self._generator.get_state()
            self._generator.set_state(before)
            plain = ModelAgent._sample_legal(self, probs, legal_tokens)
            self._generator.set_state(after)
            self.counts["faced"] += 1
            self.counts["changed"] += biased != plain
            self.counts["biased_fold"] += biased == witness.FOLD_TOKEN
            self.counts["plain_fold"] += plain == witness.FOLD_TOKEN
            return biased

    class CountingFoldMore(witness.FoldMoreAgent):
        def __init__(self, model, *, delta, counts):
            super().__init__(model, delta=delta)
            self.counts = counts

        def reset_for_deal(self, seed):
            agent = CountingFoldModelAgent(self._model, device=self._device, seed=seed, temperature=DEFAULT_TEMPERATURE)
            agent.delta, agent.counts = self.delta, self.counts
            self._agent = agent

    class CountingReference(witness.PokerLMAgent):
        def __init__(self, model, counts):
            super().__init__(model)
            self.counts = counts

        def decide(self, engine, seat):
            if in_situation(engine.street, witness.facing_raise_total_bb(engine, seat), engine.legal_actions(seat)):
                self.counts["faced"] += 1
            return super().decide(engine, seat)

    return CountingFoldMore, CountingReference


def duel_counts(model, delta: float, seeds: Sequence[int]) -> dict:
    """The reference against the fold-more witness at `delta` on `seeds`: situations faced by each seat, effect of the
    dose on the draw, and the pairs (`pair_scores`, `n_nonzero`)."""
    from pokerlm.benchhu import duels

    fold_cls, ref_cls = _counting_classes()
    fold_counts, ref_counts = Counter(), Counter()
    result = duels.duel_pairs(fold_cls(model, delta=delta, counts=fold_counts), ref_cls(model, ref_counts), seeds)
    return {
        "delta": delta, "pairs": result.n_pairs, "gain": result.gain, "se": result.stat.se,
        "nonzero_pairs": sum(1 for s in result.pair_scores if s != 0.0),
        "fold_more_seat": {k: int(fold_counts[k]) for k in ("faced", "changed", "biased_fold", "plain_fold")},
        "reference_seat": {"faced": int(ref_counts["faced"])},
    }


# ── the report ───────────────────────────────────────────────────────────────

def build_report(journals: Path, model, deltas: Sequence[float], seeds: Sequence[int]) -> dict:
    cells: Dict[str, dict] = {}
    for candidate in ("reference", "fold-more-1", "fold-more-2"):
        for bot in bots.DEVELOPMENT_OPPONENTS:
            folder = Path(journals) / f"vs-pilot-{candidate}-{bot}"
            row = faced_in_folder(folder)
            if candidate != "reference":
                row["versus_reference"] = pair_differences(folder / "pairs.tsv", Path(journals) / f"vs-pilot-reference-{bot}" / "pairs.tsv")
            cells[f"{candidate}|{bot}"] = row
    duels = {f"fold-more-{i + 1}": duel_counts(model, float(deltas[i]), seeds) for i in range(2)}
    for name in duels:
        folder = Path(journals) / "duels" / f"pilot-ref-{name}"
        duels[name]["journal_pairs_tsv"] = str(folder.name)
    return {
        "version": 1, "command": "python -m pokerlm.benchhu situations", "seeds": list(PILOT_SEEDS),
        "situation": f"preflop, facing a raise above {witness.BIG_RAISE_BB:g} BB in total, f legal",
        "deltas": [float(d) for d in deltas], "cells": cells, "duels": duels,
    }


def main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m pokerlm.benchhu situations")
    ap.add_argument("--journals", type=Path, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--checkpoint-sha256", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(list(argv)[1:])
    from pokerlm.weightedit import measure

    measure.verify_checkpoint(args.checkpoint, args.checkpoint_sha256)
    import torch

    torch.set_num_threads(max(1, args.threads))
    from pokerlm.sample import resolve_model

    model, _ = resolve_model(str(args.checkpoint), 0, "cpu")
    written = tomllib.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))["witnesses"]
    deltas = (float(written["delta1"]), float(written["delta2"]))
    seeds = list(range(PILOT_SEEDS[0], PILOT_SEEDS[1] + 1))
    report = build_report(args.journals, model, deltas, seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(f"written {args.out}")
    return 0


__all__ = ["build_report", "duel_counts", "faced_in_folder", "faced_in_row", "in_situation", "main", "pair_differences"]
