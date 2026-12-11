"""D5 orchestration (contract DC9, DC10): resumable pilot / main read / witnesses / extreme / decision, one tree at a time.

Every result is one line of `WORK/results.jsonl` keyed by its pair id (a rerun skips what is there: `--resume` is the default); the
trees, the dumps' compact records and the ledger live in `WORK` (outside git). Only numeric summaries leave it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import tomllib
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from pokerlm.benchhu import collide, roots
from pokerlm.betenc.d5 import aggregate, boards, decide, ledger, metrics, pairs, population, prereg, ranges, sizing, trees, witness
from pokerlm.betenc.d5.constants import (
    AMOUNT_TOLERANCE_BB, CAPACITY_MARGIN, CERTAINTY_GROUPS, D5_EXTREME_SEED, D5_GROUP_SEED, D5_WITNESS_SEED, E1_TABLE,
    EXPLOITABILITY_GAP_MAX_PCT, EXPLOITABILITY_VALUE_MAX_PCT, EXTREME_GROUPS, HOURS_CAP, NULL_FRACTION_OF_TAU, PILOT_PAIRS_PER_CELL,
    ROOTS_CLASSES_SHA256, SCOPE, TAU, UNCONVERGED_MAX_SHARE, W_FORT, WITNESS_PER_DOSE,
)

STREETS = population.STREETS
PILOT_WITNESSES = 6
CONVENTION_STOP_PREFIX = "convention-stop:"  # the `failure` of an extreme pair whose tree broke a convention (recorded, never a STOP)
ROOTS_MANIFEST = Path(__file__).resolve().parents[3] / "data" / "bench-hu-v1" / "roots-manifest.json"


class RunStop(RuntimeError):
    """A STOP of the run (never a counted failure): the instrument or its inputs are not what the pre-registration pins."""


class RootsManifestStop(RunStop):
    """The reserved roots the boards exclude are not the ones the pre-registration pins (`ROOTS_CLASSES_SHA256`)."""


class HoursCap(RuntimeError):
    """The 6 h solver cap is reached: what is left of the plan is not run (the verdict says `hours-cap`)."""


def verified_roots(manifest: Mapping) -> List[str]:
    """The reserved root classes of the manifest, after two checks: the digest the manifest CLAIMS is the pinned one, and the digest of
    the classes it HOLDS is the one it claims. Any other manifest is a STOP before the first tree of the population."""
    claimed = manifest.get("classes_sha256")
    classes = list(manifest.get("classes", ()))
    if claimed != ROOTS_CLASSES_SHA256:
        raise RootsManifestStop(f"roots manifest: classes_sha256 {claimed!r} is not the pinned {ROOTS_CLASSES_SHA256}")
    if roots.classes_digest(classes) != ROOTS_CLASSES_SHA256:
        raise RootsManifestStop("roots manifest: the classes it holds do not hash to the pinned classes_sha256")
    return classes


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rank_groups(gids: Iterable[int], seed: int, salt: str = "") -> List[int]:
    return sorted(gids, key=lambda g: (_digest(f"{seed}|{salt}|{g}"), g))


# ── plans (no solver) ────────────────────────────────────────────────────────

def plan_pairs(pop: population.Population, salt: str, *, m_cert: Optional[Mapping[str, int]] = None, n_s: Optional[Mapping[str, int]] = None,
               exclude: frozenset = frozenset()) -> List[dict]:
    """The pairs of a salvo. Pilot (`m_cert is None`): the `PILOT_PAIRS_PER_CELL` biggest census groups and the first sampled groups of each
    street, one pair each. Main: every census group with `m_g >= 2` pairs, `n_S` sampled groups with one pair.

    A sampled group that has no couple left once the couples of the pilot are excluded (a group of two members whose only couple was drawn at
    the pilot) is REPLACED by the next group of the hash rank, until `n_S` groups hold a pair (rule written in the pre-registration)."""
    cells = population.strata(pop.groups)
    by_id = {g.gid: g for g in pop.groups}
    plan: List[dict] = []
    for street in STREETS:
        cert = sorted(cells[("certainty", street)], key=lambda g: (-by_id[g].n_g, g))
        m = {g: 1 for g in cert[:PILOT_PAIRS_PER_CELL]} if m_cert is None else dict(zip(cert, sizing.census_counts([by_id[g].n_g for g in cert], m_cert[street])))
        want = PILOT_PAIRS_PER_CELL if n_s is None else min(n_s[street], len(cells[("sampled", street)]))
        samp: List[int] = []
        for gid in rank_groups(cells[("sampled", street)], D5_GROUP_SEED):
            if len(samp) == want:
                break
            if pairs.draw_pairs(by_id[gid].keys, salt=salt, group=gid, n=1, exclude=exclude):
                samp.append(gid)
        for cell, gids, counts in (("certainty", cert, m), ("sampled", samp, {g: 1 for g in samp})):
            for gid in gids:
                if gid not in counts:
                    continue
                drawn = pairs.draw_pairs(by_id[gid].keys, salt=salt, group=gid, n=counts[gid], exclude=exclude)
                for k, a, b in drawn:
                    plan.append({"id": f"{gid}|{salt}|{k}", "gid": gid, "street": street, "stratum": f"{cell}-{street}", "n_g": by_id[gid].n_g,
                                 "a": list(a), "b": list(b)})
    return plan


def pilot_couples(pop: population.Population) -> frozenset:
    """The (pair, board) couples drawn at the pilot: the main draw skips them."""
    return frozenset(frozenset((tuple(p["a"]), tuple(p["b"]))) for p in plan_pairs(pop, "pilot"))


def main_plan(pop: population.Population, sizes: Mapping) -> List[dict]:
    """The pairs of the main read for the sizes of `sizes.toml` (`m_cert`, `n_s`): what `d5 main` plays and `build_decision` expects."""
    return plan_pairs(pop, "main", m_cert=sizes["m_cert"], n_s=sizes["n_s"], exclude=pilot_couples(pop))


def extreme_plan(pop: population.Population) -> List[dict]:
    """The `EXTREME_GROUPS` groups of the descriptive extreme run: for each street, the first `EXTREME_GROUPS / 2` touched groups of the street
    (census and sampled alike: the whole touched population of the street) ranked by `sha256(f"{D5_EXTREME_SEED}|extreme|{gid}")` ascending
    (ties by increasing `gid`); the pair of a group is `pairs.extreme_pair` over its members. The result never enters the verdict."""
    out: List[dict] = []
    for street in STREETS:
        gids = [g.gid for g in pop.groups if g.street == street]
        for gid in rank_groups(gids, D5_EXTREME_SEED, "extreme")[: EXTREME_GROUPS // 2]:
            group = next(g for g in pop.groups if g.gid == gid)
            a, b = pairs.extreme_pair([pop.decisions[k] for k in group.keys])
            out.append({"id": f"{gid}|extreme|0", "gid": gid, "street": street, "stratum": f"extreme-{street}", "n_g": group.n_g,
                        "a": list(a.key), "b": list(b.key)})
    return out


def witness_plan(pop: population.Population, dose: str, count: int) -> List[dict]:
    """`count` witness roots of a dose: groups ranked by `D5_WITNESS_SEED`; a root whose dose gap is wrong is replaced by the next group."""
    out: List[dict] = []
    for gid in rank_groups((g.gid for g in pop.groups), D5_WITNESS_SEED, dose):
        root = pop.decisions[sorted(next(g for g in pop.groups if g.gid == gid).keys)[0]]
        spec = trees.tree_spec(root)
        base = spec.bet_bb
        bets = {"null": (base, witness.null_partner(base)), "intermediate": (0.33 * spec.pot_bb, 0.5 * spec.pot_bb),
                "strong": (0.33 * spec.pot_bb, 1.0 * spec.pot_bb)}[dose]
        if max(bets) >= spec.stack_bb - 0.5 or witness.dose_of(*bets) != dose:
            continue
        out.append({"id": f"{gid}|witness|{dose}", "gid": gid, "dose": dose, "street": spec.street, "root": list(root.key), "bets": list(bets)})
        if len(out) == count:
            break
    return out


# ── execution ────────────────────────────────────────────────────────────────

class Context:
    """Everything a tree needs: the population, the reference model, the solver, the work directory."""

    def __init__(self, pop, work: Path, binary, resources, ckpt, threads: int, nice: int, timeout_s: float = 600.0, manifest_path=None):
        reserved = verified_roots(json.loads(Path(manifest_path or ROOTS_MANIFEST).read_text(encoding="utf-8")))  # BEFORE any tree
        self.pop, self.work, self.binary, self.resources = pop, Path(work), binary, resources
        self.threads, self.nice, self.timeout_s = threads, nice, timeout_s
        self._prob = None
        self._ckpt = ckpt
        self._ranges: Dict[tuple, dict] = {}
        self.eligible = boards.eligible_turn_classes(reserved)
        self.forbidden5 = boards.forbidden_class5(reserved)

    def board(self, pair_id: str, street: str):
        return boards.turn_board(pair_id, self.eligible) if street == "turn" else boards.river_board(pair_id, self.eligible, self.forbidden5)

    def ranges_of(self, decision, board) -> dict:
        tokens = tuple(ranges.line_tokens(decision)[:-1])  # the line BEFORE the faced bet: the bettor's bet is the solver's choice
        key = (tokens, tuple(board))
        if key not in self._ranges:
            if self._prob is None:
                self._prob = ranges.load_reference(self._ckpt)
            both = ranges.line_ranges(self._prob, tokens, board)
            self._ranges[key] = {"ip": both["SB"], "oop": both["BB"]}
        return self._ranges[key]

    def tree(self, spec, board, rng, tree_id, role) -> dict:
        return trees.solve_tree(spec, board, rng, tree_id=tree_id, role=role, work=self.work, binary=self.binary, resources=self.resources,
                                threads=self.threads, nice=self.nice, timeout_s=self.timeout_s)


def _pair_result(ctx: Context, plan: dict, role: str) -> dict:
    a, b = ctx.pop.decisions[tuple(plan["a"])], ctx.pop.decisions[tuple(plan["b"])]
    board_cls, board = ctx.board(plan["id"], plan["street"])
    out = {"id": plan["id"], "role": role, "gid": plan["gid"], "street": plan["street"], "stratum": plan.get("stratum"), "n_g": plan.get("n_g"),
           "class": board_cls, "board": board, "raw_a": [list(e) for e in a.raw], "raw_b": [list(e) for e in b.raw],
           "tokens": ranges.line_tokens(a)[:-1], "token_line": ranges.line_tokens(a), "discarded": False}
    if repr(a.raw) == repr(b.raw):
        return {**out, "identical": True, "cost_floor": 0.0, "cost_cross": 0.0, "trees": 0}
    if not ranges.legal_line(ranges.line_tokens(a), board) or ranges.line_tokens(a) != ranges.line_tokens(b):
        return {**out, "identical": False, "discarded": True, "cost_floor": 0.0, "cost_cross": 0.0, "trees": 0}
    rng = ctx.ranges_of(a, board)
    try:
        solved = [ctx.tree(trees.tree_spec(d), board, rng, f"{plan['id']}|{name}", role) for name, d in (("A", a), ("B", b))]
    except trees.TreeFailure as exc:
        return {**out, "identical": False, "failed": True, "failure": str(exc), "trees": 0}
    except trees.ConventionStop as exc:
        if role != "extreme":
            raise
        # The descriptive extreme run never stops the run nor invalidates the verdict: the pair is recorded as a failed extreme pair.
        return {**out, "identical": False, "failed": True, "failure": f"{CONVENTION_STOP_PREFIX} {exc}", "trees": 0}
    m = metrics.pair_metrics(solved[0]["side"], solved[1]["side"])
    pot_mean = (a.pot + b.pot) / 2.0
    return {**out, "identical": False, "cost_floor": m["c_floor"], "cost_cross": m["c_cross"], "only_a": m["only_a"], "only_b": m["only_b"],
            "pct_of_pot": metrics.cost_pct_of_pot(m["c_floor"], a.pot, b.pot), "pot": pot_mean, "trees": 2,
            "d_tapis": abs(a.tapis - b.tapis), "d_cote": abs(a.cote - b.cote), "d_mask": a.can_raise != b.can_raise,
            "x2_separates": metrics.refined_context(a) != metrics.refined_context(b),
            "nodes": {n: s["sha256"] for n, s in zip("AB", solved)},
            "exploit": [{"recomputed": s["exploitability_pct"], "logged": s["logged_exploitability_pct"], "accuracy": s["stopped_by_accuracy"],
                         "unconverged": s["unconverged"], "amount_gap_bb": s["amount_gap_bb"]} for s in solved],
            "seconds": sum(s["seconds"] for s in solved)}


def _witness_result(ctx: Context, plan: dict, role: str) -> dict:
    root = ctx.pop.decisions[tuple(plan["root"])]
    _, board = ctx.board(plan["id"], plan["street"])
    base = trees.tree_spec(root)
    rng = ctx.ranges_of(root, board)
    solved = []
    try:
        for name, bet in zip("AB", plan["bets"]):
            spec = trees.TreeSpec(base.street, base.pot_bb, base.stack_bb, round(bet, 2), base.bettor)
            solved.append(ctx.tree(spec, board, rng, f"{plan['id']}|{name}", role))
    except trees.TreeFailure as exc:
        return {"id": plan["id"], "role": role, "dose": plan["dose"], "street": plan["street"], "failed": True, "failure": str(exc)}
    m = metrics.pair_metrics(solved[0]["side"], solved[1]["side"])
    return {"id": plan["id"], "role": role, "dose": plan["dose"], "street": plan["street"], "cost_floor": m["c_floor"], "seconds": sum(s["seconds"] for s in solved),
            "nodes": {n: s["sha256"] for n, s in zip("AB", solved)},
            "exploit": [{"recomputed": s["exploitability_pct"], "logged": s["logged_exploitability_pct"], "accuracy": s["stopped_by_accuracy"],
                         "unconverged": s["unconverged"], "amount_gap_bb": s["amount_gap_bb"]} for s in solved]}


def read_results(work: Path) -> Dict[str, dict]:
    path = Path(work) / "results.jsonl"
    return {r["id"]: r for r in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())} if path.is_file() else {}


def execute(ctx: Context, items: Sequence[dict], role: str, fn: Callable, *, stop_at_hours: bool = True) -> int:
    """Runs the items not yet in `results.jsonl`, one at a time, the cap of hours checked before each one. Returns the number run."""
    done, count = read_results(ctx.work), 0
    for item in items:
        if item["id"] in done:
            continue
        if stop_at_hours and ledger.cap_reached(ledger.read_ledger(ctx.work)):
            raise HoursCap("the 6 h solver cap is reached: the run stops here (indeterminate, hours-cap)")
        allowed = ledger.threads_allowed(ledger.running_contention())
        if ctx.threads > allowed:
            raise RuntimeError(f"{ctx.threads} threads requested, {allowed} allowed: a distillation runs")
        result = fn(ctx, item, role)
        with (ctx.work / "results.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(result, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        count += 1
    return count


# ── statistics from the results ──────────────────────────────────────────────

def usable(result: Mapping) -> bool:
    """A result that carries a cost: neither refused by the engine (`discarded`) nor a tree that failed (`failed`)."""
    return not result.get("discarded") and not result.get("failed")


def main_results(results: Mapping[str, dict]) -> List[dict]:
    """The results of role `main` (the pilot and the extreme never feed the estimator); results are dicts, not objects."""
    return [r for r in results.values() if r.get("role") == "main"]


def strata_from(pop: population.Population, results: Mapping[str, dict], key: str = "cost_floor") -> Dict[str, dict]:
    """The strata of `aggregate` from the usable `main` pairs. A census group with NO usable pair (every pair refused or failed) leaves the
    estimator WITH ITS WEIGHT: `T_r` loses its `n_g` (its mass is counted in the shares of `run_shares`, which stop the verdict above the
    written bound); dropping it from the sum alone would impute it a zero cost, a bias toward `no-go`."""
    cells = population.strata(pop.groups)
    by_id = {g.gid: g for g in pop.groups}
    main = main_results(results)
    out = {}
    for street in STREETS:
        cert = {g: [r[key] for r in main if r["gid"] == g and usable(r)] for g in cells[("certainty", street)]}
        samp = {g: [r[key] for r in main if r["gid"] == g and usable(r)] for g in cells[("sampled", street)]}
        lost = sum(by_id[g].n_g for g, c in cert.items() if not c)
        out[street] = {"certainty": [(by_id[g].n_g, c) for g, c in sorted(cert.items()) if c],
                       "sampled": [(by_id[g].n_g, c[0]) for g, c in sorted(samp.items()) if c],
                       "N_S": len(cells[("sampled", street)]), "T_r": pop.t_r[street] - lost}
    return out


def masses(pop: population.Population, main: Sequence[Mapping]) -> Dict[str, float]:
    """The estimator weight (the MASS) of each entry of the main read, by pair id: a pair of a census group holding `k` entries weighs
    `n_g / k`; the pair of a sampled group weighs `n_g N_S,r / (sampled groups with an entry on the street)`. Entries count whatever their
    status (a refused or failed pair keeps its mass: nothing disappears). It is the `weight` of `pairs.json` and the base of the shares."""
    cells = population.strata(pop.groups)
    census = {g for (cell, _), ids in cells.items() if cell == "certainty" for g in ids}
    by_id = {g.gid: g for g in pop.groups}
    entries: Dict[int, int] = {}
    for r in main:
        entries[r["gid"]] = entries.get(r["gid"], 0) + 1
    sampled_n = {s: len({r["gid"] for r in main if r["street"] == s and r["gid"] not in census}) for s in STREETS}
    n_sampled = {s: len(cells[("sampled", s)]) for s in STREETS}

    def mass(r: Mapping) -> float:
        g = by_id[r["gid"]]
        return g.n_g / entries[g.gid] if g.gid in census else g.n_g * n_sampled[r["street"]] / sampled_n[r["street"]]

    return {r["id"]: mass(r) for r in main}


def run_shares(pop: population.Population, results: Mapping[str, dict]) -> Dict[str, float]:
    """`discarded_share` and `failed_share` (I5), both over the MASS of the population, the weights of the estimator: a pair of a census
    group of `k` entries weighs `n_g / k`, the pair of a sampled group `n_g N_S,r / (sampled groups with an entry on the street)`. A census
    group whose pairs are ALL refused thus counts its whole `n_g` as discarded; none disappears.
    `discarded_share` = mass of the refused pairs / mass of the main read. `failed_share` = the larger of (mass of the failed pairs / mass of
    the pairs sent to the solver, main read) and (failed / sent among the unweighted items of the pilot and the witnesses)."""
    main = main_results(results)
    weight = masses(pop, main)
    mass = lambda r: weight[r["id"]]  # noqa: E731
    total = sum(mass(r) for r in main)
    discarded = sum(mass(r) for r in main if r.get("discarded"))
    sent = sum(mass(r) for r in main if r.get("failed") or (not r.get("identical") and not r.get("discarded")))
    failed = sum(mass(r) for r in main if r.get("failed"))
    others = [r for r in results.values() if r.get("role") not in ("main", "extreme") and not r.get("identical") and not r.get("discarded")]
    return {
        "discarded_share": discarded / total if total else 0.0,
        "failed_share": max(failed / sent if sent else 0.0, sum(1 for r in others if r.get("failed")) / len(others) if others else 0.0),
    }


def f_valid(f_rue: Mapping[str, float], valid: Mapping[str, bool]) -> Dict[str, float]:
    """`K` is the sum over the VALIDATED streets only (I4): the frequency of a street whose evaluator is not validated is set to 0, so
    a reduced `scope` never carries the cost of a street the instrument did not prove."""
    return {s: (f if valid[s] else 0.0) for s, f in f_rue.items()}


def validity(results: Iterable[Mapping]) -> Dict[str, bool]:
    """Per street: every tree stopped by the accuracy has `|recomputed - logged| <= 0.25 %` and a value `<= 1 %`; reported apart: the others."""
    ok = {s: True for s in STREETS}
    seen = {s: 0 for s in STREETS}
    for r in results:
        for e in r.get("exploit", ()):
            if e["accuracy"] and e["logged"] is not None:
                seen[r["street"]] += 1
                ok[r["street"]] &= abs(e["recomputed"] - e["logged"]) <= EXPLOITABILITY_GAP_MAX_PCT and e["recomputed"] <= EXPLOITABILITY_VALUE_MAX_PCT
    return {s: ok[s] and seen[s] > 0 for s in STREETS}


def scope_of(valid: Mapping[str, bool]) -> Optional[str]:
    if valid["turn"] and valid["river"]:
        return SCOPE
    return "turn-only" if valid["turn"] else "river-only" if valid["river"] else None


def witness_costs(results: Mapping[str, dict]) -> Dict[str, List[float]]:
    return {d: [r["cost_floor"] for r in results.values() if r.get("dose") == d and usable(r)] for d in witness.DOSES}


# ── pilot summary, sizes, decision ───────────────────────────────────────────

def pilot_summary(pop: population.Population, results: Mapping[str, dict]) -> dict:
    """`nu_pilot` (mean of the 6 pilot nulls), the majored sd per cell and the time per tree (evaluator and dump reading included)."""
    pilot = [r for r in results.values() if r["role"] == "pilot" and "dose" not in r and usable(r)]
    nulls = [r["cost_floor"] for r in results.values() if r.get("dose") == "null" and r["role"] == "pilot" and usable(r)]
    cells = population.strata(pop.groups)
    n_g = {g.gid: g.n_g for g in pop.groups}
    out = {"nu_pilot": float(np.mean(nulls)) if nulls else None, "street": {}}
    for street in STREETS:
        cert = [r["cost_floor"] for r in pilot if r["stratum"] == f"certainty-{street}"]
        samp = [n_g[r["gid"]] * r["cost_floor"] for r in pilot if r["stratum"] == f"sampled-{street}"]
        sd = lambda v: aggregate.sd_upper(float(np.std(v, ddof=1)), len(v) - 1) if len(v) > 1 else None  # noqa: E731
        out["street"][street] = {"sd_cert": sd(cert), "sd_samp": sd(samp), "n_cert": len(cert), "n_samp": len(samp)}
    trees_run = [r["seconds"] / r["trees"] for r in pilot if r.get("trees")]
    out["seconds_per_tree"] = float(np.mean(trees_run)) if trees_run else None
    out["identical_share"] = sum(1 for r in pilot if r["identical"]) / len(pilot) if pilot else 0.0
    return out


def _round(value: Optional[float], digits: int = 6) -> Optional[float]:
    return None if value is None else round(float(value), digits)


def pilot_report(pop: population.Population, results: Mapping[str, dict], hours: float) -> Dict[str, dict]:
    """The numeric summaries of the pilot (session 4.A), as two documents, from `results.jsonl` alone (no tree is solved, no dump is read:
    each tree recomputed its exploitability when it was solved, and `exploit` keeps it next to the logged one). It applies the written rules and
    changes none: `validity` (evaluator, per street, the trees stopped by the accuracy; the trees that ran to `I_MAX` apart), the 5 % bound of
    the unconverged trees, the raw bet at `AMOUNT_TOLERANCE_BB`, `witness.pilot_stop` (`nu_pilot x f_joueur > tau / 4`). Returns
    `{"evaluator-validation": ..., "pilot-report": ...}`. Time per tree = solver + dump reading + evaluator (`trees.solve_tree`)."""
    items = sorted((r for r in results.values() if r.get("role") == "pilot"), key=lambda r: r["id"])
    valid = validity(items)
    tolerance = EXPLOITABILITY_GAP_MAX_PCT
    per_street: Dict[str, dict] = {}
    for street in STREETS:
        mine = [e for r in items if r.get("street") == street for e in r.get("exploit", ())]
        accuracy = [e for e in mine if e["accuracy"] and e["logged"] is not None]
        capped = [e for e in mine if not (e["accuracy"] and e["logged"] is not None)]
        per_street[street] = {
            "trees": len(mine), "stopped_by_accuracy": len(accuracy), "stopped_at_i_max": len(capped),
            "i_max_share": len(capped) / len(mine) if mine else 0.0,
            "max_gap_pct_of_pot": _round(max((abs(e["recomputed"] - e["logged"]) for e in accuracy), default=None)),
            "max_value_pct_of_pot": _round(max((e["recomputed"] for e in accuracy), default=None)),
            "i_max_trees": [{"recomputed": _round(e["recomputed"]), "logged": _round(e["logged"])} for e in capped],
            "valid": valid[street],
        }
    validation = {"command": "python -m pokerlm.betenc d5 pilot-report", "gap_limit_pct_of_pot": tolerance, "value_limit_pct_of_pot": EXPLOITABILITY_VALUE_MAX_PCT,
                  "rule": "trees stopped by the accuracy only: |recomputed - logged| <= gap limit and recomputed <= value limit, per street; trees that ran to I_MAX are reported apart",
                  "streets": per_street, "scope": scope_of(valid)}
    exploits = [e for r in items for e in r.get("exploit", ())]
    summary = pilot_summary(pop, results)
    seconds: Dict[str, dict] = {}
    for street in STREETS:
        per_tree = [r["seconds"] / (r["trees"] if "trees" in r else 2) for r in items if r.get("street") == street and r.get("seconds") and r.get("trees", 2)]
        seconds[street] = {"trees_timed": len(per_tree), "mean": _round(float(np.mean(per_tree)) if per_tree else None, 3),
                           "min": _round(min(per_tree, default=None), 3), "max": _round(max(per_tree, default=None), 3)}
    nu = summary["nu_pilot"]
    doses = {d: sorted(round(r["cost_floor"], 6) for r in items if r.get("dose") == d and usable(r)) for d in witness.DOSES}
    report = {
        "command": "python -m pokerlm.betenc d5 pilot-report", "items": len(items), "pairs": sum(1 for r in items if "dose" not in r),
        "witnesses": sum(1 for r in items if "dose" in r), "trees": len(exploits), "hours": _round(hours, 6),
        "raw_bet": {"tolerance_bb": AMOUNT_TOLERANCE_BB, "max_gap_bb": max((e["amount_gap_bb"] for e in exploits), default=None),
                    "ok": all(e["amount_gap_bb"] <= AMOUNT_TOLERANCE_BB + 1e-9 for e in exploits)},
        "unconverged": {"trees": sum(1 for e in exploits if e["unconverged"]), "share": sum(1 for e in exploits if e["unconverged"]) / len(exploits) if exploits else None,
                        "limit": UNCONVERGED_MAX_SHARE},
        "seconds_per_tree": {"rule_value_pairs_only": _round(summary["seconds_per_tree"], 3), "by_street_pairs_and_witnesses": seconds,
                             "includes": "solver, dump reading, evaluator (two chance conventions and the exploitability)"},
        "identical_share_pilot_pairs": summary["identical_share"],
        "noise": {"nu_pilot_bb": nu, "f_joueur": pop.f_joueur, "unit": "nu in BB per touched decision; f_joueur in touched decisions per 100 deals per player; "
                  "nu x f_joueur in BB/100 per player", "nu_times_f_joueur_bb_per_100": None if nu is None else nu * pop.f_joueur,
                  "bound_tau_over_4_bb_per_100": NULL_FRACTION_OF_TAU * TAU, "pilot_stop": bool(nu is None or witness.pilot_stop(nu, pop.f_joueur, TAU))},
        "witness_costs_bb": doses, "strong_floor_w_fort_bb": W_FORT,
        "stratum_sd_majored": summary["street"],
        "pairs_summary": [{"id": r["id"], "street": r["street"], "stratum": r["stratum"], "n_g": r["n_g"], "identical": r["identical"],
                           "cost_floor": _round(r["cost_floor"]), "cost_cross": _round(r["cost_cross"]), "seconds": _round(r.get("seconds"), 3)}
                          for r in items if "dose" not in r],
    }
    return {"evaluator-validation": validation, "pilot-report": report}


def sizing_input(pop: population.Population, pilot: Mapping) -> Dict[str, dict]:
    """Per street: the census weights, the majored sds, `N_S`, `T_r`, and the identical-pair probabilities of the survey plan itself
    (`p_cert` per census group, in the order of `n_g_cert`; `p_samp` the mean over the sampled groups): exact, not read off the pilot."""
    cells = population.strata(pop.groups)
    by_id = {g.gid: g for g in pop.groups}

    def p_of(gid: int) -> float:
        return population.identical_probability([pop.decisions[k] for k in by_id[gid].keys])

    out = {}
    for s in STREETS:
        cert = sorted(cells[("certainty", s)], key=lambda g: (-by_id[g].n_g, g))
        samp = cells[("sampled", s)]
        out[s] = {"n_g_cert": [by_id[g].n_g for g in cert], "sd_cert": pilot["street"][s]["sd_cert"], "sd_samp": pilot["street"][s]["sd_samp"],
                  "N_S": len(samp), "T_r": pop.t_r[s], "p_cert": [p_of(g) for g in cert],
                  "p_samp": sum(p_of(g) for g in samp) / len(samp) if samp else 0.0}
    return out


def capacity_pairs(pilot: Mapping, used_hours: float, margin: float = CAPACITY_MARGIN) -> int:
    """NON-IDENTICAL pairs affordable under the cap (each costs two trees): `margin x` the hours left after the remaining witnesses, over the
    measured time per tree, over two. The identical share is NOT read off the pilot (its 32 pairs are the biggest census groups and the first
    sampled ones, not a sample of the plan): `sizing.choose` counts the expected non-identical pairs of each candidate from the plan itself."""
    per_tree = pilot["seconds_per_tree"]
    if per_tree is None or not (per_tree > 0.0):
        return 0  # no measured time per tree: no capacity, no candidate fits, `sizes.toml` says stop (cause `mde`), never an exception
    reserve = 2 * 3 * (WITNESS_PER_DOSE - PILOT_WITNESSES) * per_tree / 3600.0
    left = max(0.0, HOURS_CAP - used_hours - reserve)
    return int(margin * left * 3600.0 / per_tree / 2.0)


def sizes_projection(pilot: Mapping, used_hours: float, chosen: Mapping) -> Optional[dict]:
    """Descriptive hours of the chosen sizes (read by nothing): the 36 remaining witness trees and `2 x expected_pairs` main trees at the
    measured time per tree, then the same with the 25 % margin (`1 / CAPACITY_MARGIN`), on top of the hours already booked. The descriptive
    extreme run (at most `2 x EXTREME_GROUPS` trees) is not in it: it runs last and only if its own projection stays within the cap."""
    per_tree = pilot["seconds_per_tree"]
    if per_tree is None or not (per_tree > 0.0):
        return None
    witness_trees = 2 * len(witness.DOSES) * (WITNESS_PER_DOSE - PILOT_WITNESSES)
    reading = (witness_trees + 2.0 * chosen["pairs"]) * per_tree / 3600.0
    return {"hours_used": used_hours, "witness_trees_left": witness_trees, "main_trees_expected": 2.0 * chosen["pairs"], "seconds_per_tree": per_tree,
            "projected_hours": used_hours + reading, "projected_hours_with_margin": used_hours + reading / CAPACITY_MARGIN,
            "extreme_trees_at_most": 2 * EXTREME_GROUPS}


def write_sizes(path: Path, chosen: Optional[Mapping], cap_pairs: int, projection: Optional[Mapping] = None) -> None:
    lines = ["# D5 sizes of the main read, written by `d5 sizes` from the pilot (pure rule `sizing.choose`)",
             f"cap_pairs = {cap_pairs}   # NON-IDENTICAL pairs (two trees each), with the capacity margin"]
    if chosen is None:
        lines.append('stop = "indeterminate"   # no candidate meets MDE <= tau / 2 under the cap; the cap is never raised')
    else:
        lines += [f"M_cert_turn = {chosen['M_cert']['turn']}", f"M_cert_river = {chosen['M_cert']['river']}", f"n_S_turn = {chosen['n_S']['turn']}",
                  f"n_S_river = {chosen['n_S']['river']}", f"expected_pairs = {chosen['pairs']}", f"se = {chosen['se']:.6g}", f"mde = {chosen['mde']:.6g}"]
        if projection:  # descriptive: `read_sizes` reads the keys above by name and ignores these
            lines += ["# descriptive projection (hours of the solver, cap 6 h; the capacity margin is 25 %)",
                      f"witness_trees_left = {projection['witness_trees_left']}", f"main_trees_expected = {projection['main_trees_expected']:.6g}",
                      f"seconds_per_tree = {projection['seconds_per_tree']:.6g}", f"hours_used = {projection['hours_used']:.6g}",
                      f"projected_hours = {projection['projected_hours']:.6g}", f"projected_hours_with_margin = {projection['projected_hours_with_margin']:.6g}",
                      f"extreme_trees_at_most = {projection['extreme_trees_at_most']}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_sizes(path: Path) -> Optional[dict]:
    """`None` when `sizes.toml` does not exist (the run ended before the sizing), `{"stop": True}` when it says `stop`, else `read_sizes`."""
    if not Path(path).is_file():
        return None
    if tomllib.loads(Path(path).read_text(encoding="utf-8")).get("stop"):
        return {"stop": True}
    return read_sizes(path)


def read_sizes(path: Path) -> dict:
    doc = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("stop"):
        raise RuntimeError("sizes.toml says stop: the verdict is indeterminate (MDE above tau / 2 under the cap)")
    return {"m_cert": {"turn": doc["M_cert_turn"], "river": doc["M_cert_river"]}, "n_s": {"turn": doc["n_S_turn"], "river": doc["n_S_river"]}, "mde": doc["mde"]}


def _unestimable(strata: Mapping[str, dict], f_rue: Mapping[str, float]) -> Optional[str]:
    """Why `K` has no estimate (the cause written in `decision.nonfinite`), or `None`. A street that counts in `K` (its `f_rue` is not 0)
    needs a usable pair and, when it has a sampled stratum, a usable sampled pair: otherwise the estimator would read an empty read as a
    zero cost (a bias toward `no-go`). A census group with a single usable pair and no variance to borrow has no interval either."""
    if not any(f_rue.get(s, 0.0) > 0.0 for s in STREETS):
        return "no street is validated: nothing enters K"
    for street in STREETS:
        if f_rue.get(street, 0.0) <= 0.0:
            continue
        st = strata[street]
        if st["T_r"] <= 0 or not (st["certainty"] or st["sampled"]):
            return f"no usable main pair on the {street} (no main read, or every pair refused or failed)"
        if st["N_S"] and not st["sampled"]:
            return f"no usable pair of the sampled stratum on the {street}"
    if aggregate.unimputable(strata):
        return "a census group has a single usable pair and no census group has two: its variance cannot be borrowed"
    return None


def _extreme_summary(results: Mapping[str, dict], work: Path) -> dict:
    """The descriptive extreme run (never in the verdict): its status (`extreme.json`), the pairs played and their floor cost."""
    path = Path(work) / "extreme.json"
    status = json.loads(path.read_text(encoding="utf-8")).get("status", "unknown") if path.is_file() else "not-run"
    mine = [r for r in results.values() if r.get("role") == "extreme"]
    costs = [r["cost_floor"] for r in mine if usable(r)]
    out: dict = {"status": status, "pairs": len(mine), "usable": len(costs)}
    if costs:
        out.update({"mean_cost_floor": float(np.mean(costs)), "max_cost_floor": float(max(costs))})
    return out


def _clean(value, path: str, why: str, nonfinite: Dict[str, str]):
    """`value`, or `None` with its cause recorded when it is not a finite number: a NaN never reaches a document."""
    if value is None or not math.isfinite(value):
        nonfinite[path] = why
        return None
    return value


def main_read_incomplete(pop: population.Population, results: Mapping[str, dict], work: Path, sizes: Optional[Mapping], pilot: Mapping) -> Optional[str]:
    """Why the main read cannot be read as COMPLETE, or `None`. A read that stopped (a STOP of exit 4, a crash) leaves a partial `results.jsonl`
    and `strata_from` would silently drop the groups with no result: the verdict is taken only on a main read that `d5 main` ended
    (`main.DONE` = `done`) and whose planned pairs ALL have a result. `main.DONE` = `cap` is the hours cap (the cause `hours-cap` says it).
    Without sizes that carry a plan (`m_cert`, `n_s`: the pilot stop, the sizing stop, a run not sized) there is no main read to complete."""
    if pilot.get("stop") or not sizes or "m_cert" not in sizes or "n_s" not in sizes:
        return None
    marker = Path(work) / "main.DONE"
    state = marker.read_text(encoding="utf-8").strip() if marker.is_file() else None
    if state == "cap":
        return None
    if state != "done":
        return f"the main read did not end (main.DONE is {'absent' if state is None else repr(state)}): a partial read is never decided"
    have = {r["id"] for r in main_results(results)}
    missing = [p["id"] for p in main_plan(pop, sizes) if p["id"] not in have]
    if missing:
        return f"the main read is incomplete: {len(missing)} planned main pairs have no result (first: {missing[0]})"
    return None


def build_decision(pop: population.Population, results: Mapping[str, dict], *, work: Path, sizes: Optional[Mapping], pilot: Mapping, meta: Mapping) -> dict:
    """The document of `decision.json` (and the verdict through the pure `decide_d5`). `meta` carries the SHAs (prereg, tag, code, solver, ckpt).
    The role `extreme` is descriptive: its trees, its failures and its hours never enter the verdict.

    A run that ended BEFORE its main read is a verdict too, never an exception: `pilot["stop"]` (pilot-noise), `sizes == {"stop": True}` (no
    candidate meets the MDE under the cap) or `sizes is None` (not sized) and no main result give `indeterminate` with their causes
    (`K` is then `null`, its cause in `nonfinite`)."""
    extreme = _extreme_summary(results, work)
    results = {k: r for k, r in results.items() if r.get("role") != "extreme"}
    nonfinite: Dict[str, str] = {}
    valid = validity(results.values())
    scope = scope_of(valid) or SCOPE
    f_rue = f_valid(pop.f_rue, valid)
    strata = strata_from(pop, results)
    cross_strata = strata_from(pop, results, "cost_cross")
    nu_missing = pilot["nu_pilot"] is None
    why = main_read_incomplete(pop, results, work, sizes, pilot) or ("no usable pilot null witness (nu_pilot is null)" if nu_missing else None) or _unestimable(strata, f_rue)
    if why is None:
        k_floor, k_cross = aggregate.ci_K(strata, f_rue), aggregate.ci_K(cross_strata, f_rue)
        floor_doc = {"point": aggregate.point_estimate(strata, f_rue), "ci": list(k_floor)}
        cross_doc = {"point": aggregate.point_estimate(cross_strata, f_rue), "ci": list(k_cross)}
    else:
        k_floor = k_cross = None
        floor_doc = cross_doc = {"point": None, "ci": None}
        nonfinite["K_floor"] = nonfinite["K_cross"] = why
    costs = witness_costs(results)
    checked = witness.check_witnesses(costs["null"], costs["intermediate"], costs["strong"], pop.f_joueur, TAU)
    trees_all = [e for r in results.values() for e in r.get("exploit", ())]
    unconverged = sum(1 for e in trees_all if e["unconverged"]) / len(trees_all) if trees_all else 1.0
    shares = run_shares(pop, results)
    hours = ledger.hours_total(ledger.read_ledger(work), exclude_roles=("extreme",))
    sizes_stop = bool(sizes and sizes.get("stop"))
    mde = None if sizes is None or sizes_stop else sizes["mde"]
    # A pilot with no usable null has no `nu_pilot`: that is a missing input (cause `missing-input`), not noise measured above the bound.
    pilot_noise = not nu_missing and (bool(pilot.get("stop")) or witness.pilot_stop(pilot["nu_pilot"], pop.f_joueur, TAU))
    verdict = decide.decide_d5(
        k_floor=k_floor, k_cross=k_cross, scope=scope, tau=TAU, evaluator_validated=scope_of(valid) is not None, mde=mde, mde_stop=sizes_stop,
        unconverged_share=unconverged, failed_share=shares["failed_share"], discarded_share=shares["discarded_share"],
        pilot_noise=pilot_noise, null_ok=checked["null_ok"],
        strong_alive=checked["strong_alive"], monotone=checked["monotone"], hours=hours,
    )
    main = [r for r in main_results(results) if not r["identical"] and usable(r)]
    total = sum(r["cost_floor"] * r["n_g"] for r in main) or 1.0
    share = lambda pred: sum(r["cost_floor"] * r["n_g"] for r in main if pred(r)) / total  # noqa: E731
    no_null = "no usable null witness"
    nu_ci = [_clean(v, "witnesses.nu_ci", no_null, nonfinite) for v in checked["nu_ci"]]
    medians = [_clean(v, "witnesses.medians", "a dose has no usable witness", nonfinite) for v in checked["medians"]]
    return {
        **verdict, "K_floor": floor_doc, "K_cross": cross_doc,
        "tau": TAU, "f_joueur": pop.f_joueur, "nu": _clean(checked["nu"], "nu", no_null, nonfinite),
        "witnesses": {**{d: costs[d] for d in witness.DOSES}, "monotone": checked["monotone"], "nu_ci": nu_ci, "medians": medians},
        "breakdown": {"stack_ge_20": share(lambda r: r["d_tapis"] >= collide.STACK_THRESHOLD), "cote_ge_0.02": share(lambda r: r["d_cote"] >= collide.COTE_THRESHOLD),
                      "mask": share(lambda r: r["d_mask"])},
        "share_removed_by_x2": share(lambda r: r["x2_separates"]), "e1_table": list(E1_TABLE),
        "population": {"deals": pop.n_deals, "groups": len(pop.groups), "decisions": pop.touched},
        "strata": {k: len(v["certainty"]) + len(v["sampled"]) for k, v in strata.items()}, "evaluator_valid_by_street": valid,
        "unconverged_share": unconverged, "failed_share": shares["failed_share"], "discarded_share": shares["discarded_share"], "hours": hours,
        "stop": "pilot-noise" if pilot_noise else "sizes" if sizes_stop else None, "extreme": extreme, "nonfinite": dict(sorted(nonfinite.items())),
        "prereg_sha256": meta["prereg_sha256"], "tag_sha": meta["tag_sha"], "code_sha": meta["code_sha"], "solver_sha256": meta["solver_sha256"],
        "ckpt_sha256": meta["ckpt_sha256"],
    }


# ── the descriptive extreme run (last, only when the hours allow it) ─────────

def seconds_per_tree(results: Mapping[str, dict]) -> Optional[float]:
    """Mean seconds of a tree (evaluator and dump reading included) over the pairs of the main read, else of the pilot; `None` if none."""
    for role in ("main", "pilot"):
        times = [r["seconds"] / r["trees"] for r in results.values() if r.get("role") == role and r.get("trees") and "seconds" in r]
        if times:
            return float(np.mean(times))
    return None


def extreme_step(ctx: Context, *, fn: Callable = None) -> dict:
    """Plays the 12 groups of `extreme_plan` LAST and only if the hours PROJECTED stay within the cap (`used + 2 x pairs left x time per tree
    <= HOURS_CAP`): otherwise it is skipped and the status says why. Role `extreme`; never in the verdict. The run itself still stops at the cap.
    Writes `WORK/extreme.json` (the status) and returns it."""
    fn = fn or _pair_result
    plan = extreme_plan(ctx.pop)
    done = read_results(ctx.work)
    todo = [p for p in plan if p["id"] not in done]
    used = ledger.hours_total(ledger.read_ledger(ctx.work))
    per_tree = seconds_per_tree(done)
    status: dict = {"pairs": len(plan), "left": len(todo), "used_hours": used, "seconds_per_tree": per_tree}
    if per_tree is None:
        status.update(status="skipped", reason="no measured time per tree")
    else:
        status["projected_hours"] = used + 2 * len(todo) * per_tree / 3600.0
        if status["projected_hours"] > HOURS_CAP:
            status.update(status="skipped", reason=f"the projected hours exceed the {HOURS_CAP:g} h cap")
        else:
            try:
                execute(ctx, plan, "extreme", fn)
                stops = [r for r in read_results(ctx.work).values() if r.get("role") == "extreme" and str(r.get("failure", "")).startswith(CONVENTION_STOP_PREFIX)]
                if stops:
                    status.update(status="partial", reason=f"{len(stops)} extreme tree(s) broke a convention (recorded as failed extreme pairs; the verdict is not concerned)")
                else:
                    status["status"] = "played"
            except HoursCap:
                status.update(status="partial", reason="the cap was reached during the run")
    (Path(ctx.work) / "extreme.json").write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return status
