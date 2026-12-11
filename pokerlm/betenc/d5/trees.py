"""D5 paired trees (contract DC3, DC4): the spec of a tree from a decision, the solve, the evaluation and the compact record.

STACK RULE (closes the open point of the phase 2). `collide.Decision` has no stack field; for a bet capped by the stack (`tapis == 0`,
the "different mask" case) the amount actually paid is not `Decision.amount`. With `cote = p / (pot + 2 p)` (`collide.cote`: the call price,
`p` = the bet paid, `pot` = the pot before the bet), `p = cote x pot / (1 - 2 cote)`, rounded to the hundredth; the stack behind at the root of the
street is `tapis + p`. Verified against `collide._walk` (`tests/test_betenc_d5_stack.py`). When `tapis > 0` the bet is not capped: `p = amount`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

from pokerlm.betenc.d5 import config as cfg
from pokerlm.betenc.d5 import evaluator, ledger, metrics, smoke
from pokerlm.betenc.d5.constants import ACCURACY_PCT, AMOUNT_TOLERANCE_BB, NON_CONVERGED_PCT
from pokerlm.distill import solver_io
from pokerlm.distill.projection import token_of

_EPS = 1e-9


def paid_bet_bb(decision) -> float:
    """The bet actually paid, in BB (see the module docstring)."""
    if decision.tapis > _EPS:
        return float(decision.amount)
    return round(decision.cote * decision.pot / (1.0 - 2.0 * decision.cote), 2)


@dataclass(frozen=True)
class TreeSpec:
    street: str          # "turn" | "river"
    pot_bb: float        # the pot before the bet
    stack_bb: float      # the stack behind at the root of the street
    bet_bb: float        # the raw bet actually paid
    bettor: str          # "ip" | "oop"

    @property
    def capped(self) -> bool:
        return self.bet_bb >= self.stack_bb - _EPS


def tree_spec(decision) -> TreeSpec:
    """Root of the tree = start of the street of the decision; the bettor is the seat other than the actor (`SB` is in position)."""
    paid = paid_bet_bb(decision)
    return TreeSpec(
        street=decision.street.lower(), pot_bb=float(decision.pot), stack_bb=round(float(decision.tapis) + paid, 2), bet_bb=paid,
        bettor="oop" if decision.actor == "SB" else "ip",
    )


def action_tokens(actions: Sequence[str], spec: TreeSpec) -> List[str]:
    """The projected token of each action of the decision node (the faced bet is in the pot, the responder paid nothing yet)."""
    pot_node = spec.pot_bb + spec.bet_bb
    out = []
    for raw in actions:
        kind, amount = solver_io._action(raw)
        if kind in ("bet", "raise"):
            bb = amount / solver_io.SCALE
            kind, value = ("allin", spec.stack_bb) if bb >= spec.stack_bb - 1e-6 else (kind, bb)
        else:
            kind, value = kind, (spec.bet_bb if kind == "call" else None)
        out.append(token_of(kind, value, pot_bb=pot_node, stack_bb=spec.stack_bb))
    return out


def side_of(node: evaluator.NodeRecord, spec: TreeSpec) -> dict:
    """The side of `metrics`: values and policy per hand, actions merged by token (`FOLD` has `Q = 0`)."""
    tokens = action_tokens(node.actions, spec)
    side: dict = {"w": dict(node.w), "Q": {}, "pi": {}}
    rows = {h: metrics.merge_tokens(tokens, [node.Q[a][h] for a in node.actions], node.strategy[h]) for h in node.w}
    for h, (toks, q, pi) in rows.items():
        for t, qv, pv in zip(toks, q, pi):
            side["Q"].setdefault(t, {})[h] = qv
            side["pi"].setdefault(t, {})[h] = pv
    return side


def compact_record(
    node: evaluator.NodeRecord, spec: TreeSpec, board: Sequence[str], ranges: Mapping[str, Mapping[str, float]],
    node_game: Optional[evaluator.NodeRecord] = None,
) -> dict:
    """`Q` is in the SOLVER game (the one whose profile is the equilibrium, chance divisor 46 on a turn: the verdict reads it);
    `Q_game` (optional) is the same values in the real game (44), descriptive."""
    record = {
        "board": list(board), "bet_bb": spec.bet_bb, "pot_bb": spec.pot_bb, "actions": list(node.actions),
        "ranges": {"ip": dict(ranges["ip"]), "oop": dict(ranges["oop"])}, "w": node.w, "Q": node.Q, "strategy": node.strategy,
    }
    if node_game is not None:
        record["Q_game"] = node_game.Q
    return record


def save_record(work: Path, tree_id: str, record: dict) -> str:
    """Writes the compact record under `WORK/nodes/` (outside git) and returns the SHA-256 of the file."""
    name = hashlib.sha256(tree_id.encode("utf-8")).hexdigest()[:24]
    path = Path(work) / "nodes" / f"{name}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = gzip.compress(json.dumps({"id": tree_id, **record}, sort_keys=True).encode("utf-8"), mtime=0)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


class TreeFailure(RuntimeError):
    """A tree that could not be solved or read (the solver timed out, crashed or wrote no dump; the dump is unreadable or the
    evaluator cannot walk it). The pair is COUNTED as failed, written to the results, never replayed (I5)."""


class ConventionStop(RuntimeError):
    """A convention of the paired trees does not hold on a tree that was solved (the raw bet is off by more than the tolerance, the
    responder's all-in is not there exactly once): a STOP of the run, never a counted failure (a failure counted would hide a
    systematic defect of the instrument)."""


def accuracy_stopped(progress: Optional[Mapping]) -> bool:
    """A tree is STOPPED BY THE ACCURACY iff its last logged exploitability is at most `ACCURACY_PCT`. The solver (`PCfrSolver.cpp`,
    the loop that prints every `PRINT_INTERVAL` iterations from 10 to 190) leaves the loop at the first checkpoint whose exploitability
    is at most the accuracy; a tree that ran to `I_MAX` always logs iteration 190 with an exploitability ABOVE the accuracy (and is
    then up to 9 iterations behind its dump). The iteration number says nothing: 190 is also where a converging tree can stop."""
    logged = (progress or {}).get("exploitability_pct")
    return logged is not None and logged <= ACCURACY_PCT


def solve_tree(
    spec: TreeSpec, board: Sequence[str], ranges: Mapping[str, Mapping[str, float]], *, tree_id: str, role: str, work: Path, binary,
    resources, threads: int, nice: int, timeout_s: float, free_gb=ledger.available_gb,
) -> dict:
    """One tree: RAM check, solve, read the dump, check the raw bet and the responder's all-in on the real tree, evaluate the decision
    node and the exploitability, save the compact record, delete the dump, book the hours (a failed tree is booked too). Returns the
    numbers of the tree (never the dump). `node` / `side` / `exploitability_pct` are in the SOLVER game (chance divisor 46 on a turn);
    the real game (44) is kept as `node_game`, descriptive. Raises `TreeFailure` (counted by the caller) or `ConventionStop`."""
    ledger.run_batches([tree_id], free_gb, lambda _: None)
    scratch = Path(work) / "scratch"
    config = cfg.config_text(
        street=spec.street, board=board, pot_bb=spec.pot_bb, stack_bb=spec.stack_bb, bet_bb=spec.bet_bb, bettor=spec.bettor,
        range_ip=ranges["ip"], range_oop=ranges["oop"], threads=threads, dump_file="dump.json",
    )
    run = smoke.run_solver(binary, resources, scratch, config, nice=nice, timeout_s=timeout_s)
    started = time.monotonic()
    status = "failed"
    try:
        if run.timed_out or run.exit_status != 0 or not run.dump.is_file():
            raise TreeFailure(f"tree {tree_id}: the solver did not produce a dump (exit {run.exit_status}, timeout {run.timed_out})")
        try:
            dump = solver_io.read_dump(run.dump)
        except (solver_io.SolverFormatError, OSError, ValueError) as exc:
            raise TreeFailure(f"tree {tree_id}: the dump is unreadable ({exc})") from exc
        gap = cfg.amount_gap_bb(dump, spec.bet_bb)
        if not gap <= AMOUNT_TOLERANCE_BB + 1e-9:
            status = "stop"
            raise ConventionStop(f"tree {tree_id}: the solved bet is {gap} BB from the raw bet {spec.bet_bb} (tolerance {AMOUNT_TOLERANCE_BB})")
        if not spec.capped and cfg.responder_allin_count(dump, spec.bet_bb, spec.stack_bb) != 1:
            status = "stop"
            raise ConventionStop(f"tree {tree_id}: the responder does not hold exactly one RAISE equal to the stack ({spec.stack_bb} BB)")
        kw = dict(board=board, pot_bb=spec.pot_bb, stack_bb=spec.stack_bb, range_ip=ranges["ip"], range_oop=ranges["oop"])
        try:
            (node,) = evaluator.evaluate_nodes(dump, bet_bb=spec.bet_bb, chance="solver", **kw)
            (node_game,) = evaluator.evaluate_nodes(dump, bet_bb=spec.bet_bb, chance="game", **kw)
            exploit = evaluator.exploitability_pct(dump, chance="solver", **kw)
        except (solver_io.SolverFormatError, ValueError, KeyError, IndexError) as exc:
            raise TreeFailure(f"tree {tree_id}: the evaluator cannot walk the dump ({exc})") from exc
        status = "solved"
    finally:
        run.dump.unlink(missing_ok=True)
        hours = (run.seconds + time.monotonic() - started) / 3600.0
        ledger.append_entry(work, role, hours, tree=tree_id, status=status)
    try:
        progress = solver_io.read_progress(run.log_text) or {}
    except solver_io.SolverFormatError:
        progress = {}
    logged = progress.get("exploitability_pct")
    sha = save_record(work, tree_id, compact_record(node, spec, board, ranges, node_game))
    return {
        "node": node, "side": side_of(node, spec), "sha256": sha, "amount_gap_bb": gap, "solver_seconds": run.seconds,
        "seconds": run.seconds + time.monotonic() - started, "logged_exploitability_pct": logged,
        "iteration": progress.get("iteration"), "exploitability_pct": exploit,
        "unconverged": logged is None or logged > NON_CONVERGED_PCT,
        "stopped_by_accuracy": accuracy_stopped(progress),
    }
