"""Judges of the corrections of the blind review of the D5 pre-registration (before the tag `betenc-d5-prereg`).

One judge per finding, each naming in its docstring the mutation it must catch (proved on a copy of the tree, never in place):

- C1  "stopped by the accuracy" is the last logged exploitability `<= ACCURACY_PCT`, never the iteration number;
- I1  the chance divisor of a turn node (44 the game, 46 the solver), the validity and the `Q` of the verdict in the solver game;
- I2  the responder's all-in: the 120 BB smoke, and the run-time assertion "exactly one RAISE equal to the stack";
- I3  a census group has at least two pairs and its bootstrap carries the unbiased variance;
- I4  `K` sums the validated streets only;
- I5  a failed tree is counted, booked, not replayed; the refused and failed masses reach the verdict; no group vanishes;
- I6  `decide_d5` and the pilot stop are closed on a NaN;
- I7  the capacity does not read the identical share of the pilot, it carries a margin, and the plan's own share is exact;
- minors: extreme hours out of the verdict, `n_S <= N_S`, `TAU` for the pilot stop, the selector of the extreme groups, the literal
  `Q` of the toy 1 in the machine twin.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pokerlm.betenc import __main__ as CLI
from pokerlm.betenc.d5 import aggregate, config as CF, decide as D, evaluator as EV, ledger, metrics, pairs, population as P
from pokerlm.betenc.d5 import prereg as PR, run, sizing, smoke, trees, witness
from pokerlm.betenc.d5 import constants as C
from pokerlm.distill import solver_io as S
from pokerlm.distill import ranges as R
from pokerlm.table.showdown import determine_winner

ROOT = Path(__file__).resolve().parents[1]
D5_DATA = ROOT / "data" / "bet-encoding" / "d5"
SOLVER = Path(os.environ.get("POKERLM_BETENC_SOLVER", "/nonexistent"))

# ── C1 ───────────────────────────────────────────────────────────────────────

LOG = '{{"iteration": {it}, "exploitibility": {ex}, "time_ms": 5}}\n'
BOARD4 = ["Ks", "7d", "2c", "9h"]
RANGES = {"ip": {"AdAc": 1.0}, "oop": {"KhQh": 1.0}}
SPEC = trees.TreeSpec("turn", 40.0, 120.0, 13.37, "ip")
ACTIONS = ["FOLD", "CALL", "RAISE 6674.000000", "RAISE 12000.000000"]


def _node(q_call=1.0):
    return EV.NodeRecord(
        actions=list(ACTIONS), w={"AdAc": 1.0},
        Q={"FOLD": {"AdAc": 0.0}, "CALL": {"AdAc": q_call}, "RAISE 6674.000000": {"AdAc": 0.5}, "RAISE 12000.000000": {"AdAc": 0.2}},
        strategy={"AdAc": [0.0, 1.0, 0.0, 0.0]},
    )


def _tree_dump(responder=tuple(ACTIONS), bet="BET 1337.000000"):
    resp = {"node_type": "action_node", "player": S.OOP, "actions": list(responder), "childrens": {}}
    ip = {"node_type": "action_node", "player": S.IP, "actions": ["CHECK", bet], "childrens": {bet: resp}}
    return {"node_type": "action_node", "player": S.OOP, "actions": ["CHECK"], "childrens": {"CHECK": ip}}


def _solve(monkeypatch, tmp_path, *, log=LOG.format(it=60, ex=0.4), dump=None, spec=SPEC, timed_out=False, exit_status=0, make_dump=True,
           read_error=None, seconds=2.0, calls=None):
    """`trees.solve_tree` with the solver, the dump reader and the evaluator replaced (no solver, no tree of the population)."""
    def fake_run(binary, resources, scratch, config, *, nice, timeout_s):
        scratch.mkdir(parents=True, exist_ok=True)
        path = scratch / "dump.json"
        if make_dump:
            path.write_text("{}")
        return smoke.SolverRun(seconds=seconds, rss_kb=1, exit_status=exit_status, timed_out=timed_out, dump=path, log_text=log,
                               solver_log_bytes=0)

    def fake_read(path):
        if read_error is not None:
            raise read_error
        return dump if dump is not None else _tree_dump()

    def fake_nodes(dump, **kw):
        if calls is not None:
            calls.append(kw["chance"])
        return [_node(1.0 if kw["chance"] == "solver" else 7.0)]

    monkeypatch.setattr(trees.smoke, "run_solver", fake_run)
    monkeypatch.setattr(trees.solver_io, "read_dump", fake_read)
    monkeypatch.setattr(trees.evaluator, "evaluate_nodes", fake_nodes)
    monkeypatch.setattr(trees.evaluator, "exploitability_pct", lambda dump, **kw: 0.3 if kw["chance"] == "solver" else 0.9)
    return trees.solve_tree(spec, BOARD4, RANGES, tree_id="t|A", role="pilot", work=tmp_path, binary="b", resources="r", threads=1, nice=10,
                            timeout_s=600.0, free_gb=lambda: 99.0)


def test_accuracy_stopped_is_the_logged_exploitability_not_the_iteration():
    """The solver leaves its loop at the first checkpoint (10, 20, ... 190) whose exploitability is `<= ACCURACY_PCT`; a tree that ran
    to `I_MAX` always logs iteration 190 ABOVE it. Mutation: `iteration < I_MAX - 9` (a tree at 190 with 3 % counts as stopped by the accuracy
    and its recomputed gap invalidates the street)."""
    log = lambda it, ex: {"iteration": it, "exploitability_pct": ex}  # noqa: E731
    assert trees.accuracy_stopped(log(190, 3.0)) is False
    assert trees.accuracy_stopped(log(190, 0.49)) is True      # a converging tree can stop at 190 too
    assert trees.accuracy_stopped(log(20, 0.5)) is True        # the bound is inclusive: the solver breaks on `<=`
    assert trees.accuracy_stopped(log(20, 0.51)) is False
    assert trees.accuracy_stopped(log(190, float("nan"))) is False
    assert trees.accuracy_stopped({}) is False and trees.accuracy_stopped(None) is False


@pytest.mark.parametrize("log, accuracy, unconverged", [
    (LOG.format(it=190, ex=3.0), False, True), (LOG.format(it=190, ex=0.7), False, False), (LOG.format(it=190, ex=0.4), True, False),
    (LOG.format(it=30, ex=0.4), True, False), ("", False, True),
])
def test_solve_tree_reports_the_stop_and_the_convergence_from_the_log(monkeypatch, tmp_path, log, accuracy, unconverged):
    """A non-converged tree that ran to `I_MAX` must not be an accuracy-stopped one; no log at all is non-converged (fail-closed).
    Mutation: the old iteration rule, or `unconverged` false when nothing is logged."""
    got = _solve(monkeypatch, tmp_path, log=log)
    assert got["stopped_by_accuracy"] is accuracy and got["unconverged"] is unconverged


# ── I5, I2 : a tree that fails, a convention that does not hold ──────────────

def test_a_timed_out_tree_is_a_counted_failure_and_its_hours_are_booked(monkeypatch, tmp_path):
    """A solver that times out raises `TreeFailure` (the caller counts it, never replays it) and its wall time is in the ledger: the 6 h cap
    must see it. Mutation: a plain `RuntimeError` that stops the run, or the hours booked only on success."""
    with pytest.raises(trees.TreeFailure):
        _solve(monkeypatch, tmp_path, timed_out=True, make_dump=False, seconds=600.0)
    (entry,) = ledger.read_ledger(tmp_path)
    assert entry["role"] == "pilot" and entry["status"] == "failed" and entry["hours"] >= 600.0 / 3600.0


def test_a_crash_a_missing_dump_and_an_unreadable_dump_are_failures(monkeypatch, tmp_path):
    for kw in (dict(exit_status=3), dict(make_dump=False), dict(read_error=S.SolverFormatError("truncated"))):
        with pytest.raises(trees.TreeFailure):
            _solve(monkeypatch, tmp_path, **kw)
    assert len(ledger.read_ledger(tmp_path)) == 3


def test_a_convention_that_does_not_hold_is_a_stop_never_a_counted_failure(monkeypatch, tmp_path):
    """The responder holds zero or two RAISE equal to the stack, or the solved bet is off: `ConventionStop`, which is NOT a `TreeFailure`
    (a failure counted would hide a systematic defect of the instrument). Mutation: the assertion removed; `ConventionStop` a `TreeFailure`."""
    assert not issubclass(trees.ConventionStop, trees.TreeFailure)
    two = _tree_dump(responder=("FOLD", "CALL", "RAISE 12000.000000", "RAISE 12000.000000"))
    none = _tree_dump(responder=("FOLD", "CALL", "RAISE 6674.000000"))
    off = _tree_dump(bet="BET 1340.000000")
    for dump in (two, none, off):
        with pytest.raises(trees.ConventionStop):
            _solve(monkeypatch, tmp_path, dump=dump)
    ok = _solve(monkeypatch, tmp_path, dump=_tree_dump())
    assert ok["amount_gap_bb"] == pytest.approx(0.0, abs=1e-9)
    capped = trees.TreeSpec("turn", 40.0, 10.0, 10.0, "ip")   # a bet at the stack: the responder has no raise line
    assert _solve(monkeypatch, tmp_path, spec=capped, dump=_tree_dump(responder=("FOLD", "CALL"), bet="BET 1000.000000"))["node"]


def test_responder_allin_count_on_synthetic_dumps():
    assert CF.responder_allin_count(_tree_dump(), 13.37, 120.0) == 1
    assert CF.responder_allin_count(_tree_dump(responder=("FOLD", "CALL")), 13.37, 120.0) == 0
    assert CF.responder_allin_count(_tree_dump(responder=("FOLD", "CALL", "RAISE 12000", "RAISE 12000")), 13.37, 120.0) == 2
    assert CF.responder_allin_count({"node_type": "chance_node"}, 13.37, 120.0) == 0


def test_the_explicit_allin_smoke_config_writes_the_responder_line():
    """Stack 120, pot 40, bet 13.37: pot after the call 66.74 < remaining 106.63, so the line `100 x remaining / pot_after_call` is written,
    `:.9g`. Mutation: the line omitted (the 80 BB smoke does not write it: its 100 % raise already reaches the stack)."""
    lines = CF.smoke_config("turn", threads=4, dump_file="d.json", stack_bb=CF.SMOKE_STACK_ALLIN_BB).splitlines()
    assert "set_effective_stack 12000" in lines
    assert "set_bet_sizes oop,turn,raise,50,100,159.769254" in lines
    assert "set_bet_sizes oop,turn,raise,50,100" in CF.smoke_config("turn", threads=4, dump_file="d.json").splitlines()


def test_smoke_checks_read_the_stack_they_are_given():
    dump = _tree_dump()
    assert CF.smoke_checks(dump, street="turn", log_text=LOG.format(it=60, ex=0.4), stack_bb=120.0)["allin_once"] is True
    assert CF.smoke_checks(dump, street="turn", log_text=LOG.format(it=60, ex=0.4))["allin_once"] is False   # 80 BB: no RAISE 8000


def test_the_explicit_allin_smoke_is_a_stop_when_a_check_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(smoke, "check_binary", lambda b: "0" * 64)
    summary = {"outcome": "solved", "checks": {"ok": True}, "solver_seconds": 3.6, "read_seconds": 0.0}
    monkeypatch.setattr(smoke, "run_tree", lambda *a, **k: dict(summary))
    doc = smoke.run_explicit_allin_smoke(tmp_path, "b", "r", threads=1, free_gb=lambda: 99.0)
    assert doc["stack_bb"] == 120.0 and doc["responder_raise_line"].endswith("159.769254") and doc["hours"] == pytest.approx(0.001)
    monkeypatch.setattr(smoke, "run_tree", lambda *a, **k: {**summary, "checks": {"ok": False}})
    with pytest.raises(CF.SmokeStop):
        smoke.run_explicit_allin_smoke(tmp_path, "b", "r", threads=1, free_gb=lambda: 99.0)


def test_the_smoke_command_adds_the_explicit_allin_tree_without_touching_the_others(monkeypatch, tmp_path):
    """`d5 smoke --explicit-allin` merges into `smoke.json`: the two committed trees keep their numbers. Mutation: the file rewritten from scratch."""
    out = tmp_path / "smoke.json"
    out.write_text(json.dumps({"hours": 0.5, "scope": "turn+river", "trees": {"turn": {"x": 1}}}))
    monkeypatch.setattr(smoke, "run_explicit_allin_smoke", lambda *a, **k: {"hours": 0.25, "stack_bb": 120.0})
    (tmp_path / "res").mkdir()
    code = CLI.main(["d5", "smoke", "--explicit-allin", "--solver", str(tmp_path / "s"), "--resources", str(tmp_path / "res"), "--work", str(tmp_path / "w"),
                     "--threads", "1", "--out", str(out)])
    doc = json.loads(out.read_text())
    assert code == 0 and doc["trees"] == {"turn": {"x": 1}} and doc["explicit_allin"]["stack_bb"] == 120.0 and doc["hours"] == pytest.approx(0.75)


# ── I1 : the chance convention ───────────────────────────────────────────────

TURN = ["2c", "7d", "9h", "Ks"]


def test_chance_divisor_literals():
    assert EV.chance_divisor(4, "game") == 44 and EV.chance_divisor(4, "solver") == 46
    with pytest.raises(ValueError):
        EV.chance_divisor(4, "other")


def test_solver_game_divides_the_river_values_by_46_and_leaves_the_fold_alone():
    """The toy turn tree of `test_toy_turn_tree_equals_an_enumeration_of_the_river_cards` in the SOLVER game: `Q_call = (sum_c paid x sign_c) / 46
    + base`, the `+ base` (the part that ends on the turn) is not scaled. Mutation: divisor 44 in solver mode, or 46 in game mode."""
    hero, value, bluff = S.canon_combo("KhQh"), S.canon_combo("AdAc"), S.canon_combo("6c5c")

    def blk(rows):
        combos = list(rows)
        return S.StrategyBlock(combos, np.array([rows[c] for c in combos], dtype=float))

    def node(player, actions, rows, children=None):
        return {"node_type": "action_node", "player": player, "actions": actions,
                "strategy": {"actions": actions, "strategy": blk(rows)}, "childrens": children or {}}

    resp = node(S.OOP, ["FOLD", "CALL"], {hero: [0.0, 1.0]})
    ip = node(S.IP, ["CHECK", "BET 100"], {value: [0.0, 1.0], bluff: [0.0, 1.0]}, {"BET 100": resp})
    dump = node(S.OOP, ["CHECK"], {hero: [1.0]}, {"CHECK": ip})
    kw = dict(board=TURN, pot_bb=1.0, stack_bb=10.0, range_ip={value: 0.6, bluff: 0.4}, range_oop={hero: 1.0})
    game = EV.evaluate_nodes(dump, chance="game", **kw)[0].value("CALL")
    solver = EV.evaluate_nodes(dump, chance="solver", **kw)[0].value("CALL")
    assert EV.evaluate_nodes(dump, **kw)[0].value("CALL") == pytest.approx(game)       # the default stays the real game
    want = 0.0
    for combo, weight in ((value, 0.6), (bluff, 0.4)):
        cards = [c for c in EV.DECK if c not in TURN + [hero[:2], hero[2:], combo[:2], combo[2:]]]
        net = [{0: 1.5, 1: -1.5, None: 0.0}[determine_winner([hero[:2], hero[2:]], [combo[:2], combo[2:]], TURN + [c])] for c in cards]
        want += weight * (sum(net) / 46.0 + 0.5)
    assert solver == pytest.approx(want)
    assert solver != pytest.approx(game)


def test_solve_tree_takes_the_verdict_q_in_the_solver_game_and_keeps_the_real_game_apart(monkeypatch, tmp_path):
    """`node` / `side` (what `K` reads) come from `chance="solver"`; the compact record keeps `Q` (solver) and `Q_game`. Mutation: the two
    conventions swapped, or `Q_game` not kept."""
    calls = []
    got = _solve(monkeypatch, tmp_path, calls=calls)
    assert sorted(calls) == ["game", "solver"] and got["node"].Q["CALL"]["AdAc"] == 1.0
    assert got["exploitability_pct"] == 0.3     # the validity witness is recomputed in the solver game as well
    name = hashlib.sha256(b"t|A").hexdigest()[:24]
    record = json.loads(gzip.decompress((tmp_path / "nodes" / f"{name}.json.gz").read_bytes()))
    assert record["Q"]["CALL"]["AdAc"] == 1.0 and record["Q_game"]["CALL"]["AdAc"] == 7.0
    assert got["sha256"] == hashlib.sha256((tmp_path / "nodes" / f"{name}.json.gz").read_bytes()).hexdigest()


@pytest.mark.skipif(not SOLVER.is_file(), reason="set POKERLM_BETENC_SOLVER to the pinned console solver to run the real-tree check")
@pytest.mark.parametrize("street", ["turn", "river"])
def test_turn_chance_convention(street, tmp_path, capsys):
    """The synthetic smoke tree (uniform ranges, no tree of the population), real solver: the recomputed exploitability against the logged
    one, in the real game (44) and in the solver game (46). It PRINTS both gaps (RC6: the figure comes from this command). On the turn
    the solver game agrees with the log to 1e-4 of the pot and the real game does not; on the river both agree. Mutation: the solver
    game not honoured (divisor 44)."""
    board = CF.smoke_board(street)
    run_ = smoke.run_solver(SOLVER, SOLVER.parent / "TexasSolver" / "resources", tmp_path, CF.smoke_config(street, threads=2, dump_file="dump.json"),
                            nice=10, timeout_s=300)
    dump = S.read_dump(run_.dump)
    logged = S.read_progress(run_.log_text)["exploitability_pct"]
    uniform = {c: 1.0 for c in R.all_combos() if c[:2] not in set(board) and c[2:] not in set(board)}
    kw = dict(board=board, pot_bb=40.0, stack_bb=80.0, range_ip=uniform, range_oop=uniform)
    gaps = {m: EV.exploitability_pct(dump, chance=m, **kw) - logged for m in ("game", "solver")}
    with capsys.disabled():
        divisors = "no chance node" if street == "river" else f"divisor {EV.chance_divisor(4, 'game')} / {EV.chance_divisor(4, 'solver')}"
        print(f"\nchance convention, {street} ({divisors}): logged {logged:.6f} %, gap game {gaps['game']:+.6f}, gap solver {gaps['solver']:+.6f}")
    assert abs(gaps["solver"]) <= 1e-4
    if street == "turn":
        assert abs(gaps["game"]) > 1e-2
    else:
        assert abs(gaps["game"]) <= 1e-4


# ── I3 : census pairs and the bootstrap ──────────────────────────────────────

def _group(gid, street, n_g):
    return P.Group(gid=gid, street=street, n_g=n_g, keys=tuple(("m", str(gid), i) for i in range(n_g)))


def test_census_counts_never_fewer_than_two_pairs():
    """`census_pairs` is the raw rule (judged elsewhere); `census_counts` floors it at `M_G_MIN = 2`. Mutation: floor 1."""
    assert C.M_G_MIN == 2
    assert sizing.census_counts([300, 100, 1], 40) == [30, 10, 2]
    assert sizing.census_counts([5, 5], 2) == [2, 2]


def test_the_plan_draws_at_least_two_pairs_per_census_group():
    pop = SimpleNamespace(groups=[_group(0, "turn", 50), _group(1, "turn", 20), _group(2, "turn", 3)])
    plan = run.plan_pairs(pop, "main", m_cert={"turn": 4, "river": 4}, n_s={"turn": 0, "river": 0})
    assert [sum(1 for p in plan if p["gid"] == g) for g in (0, 1, 2)] == [3, 2, 2]


@pytest.mark.parametrize("costs, sd_mean", [([0.0, 10.0], 5.0), ([0.0, 0.0, 10.0, 10.0], (100 / 3 / 4) ** 0.5)])
def test_bootstrap_carries_the_unbiased_variance_of_a_census_group(costs, sd_mean):
    """One census group (weight = T_r), `m` pairs: the replicates of `K` have the standard deviation `s / sqrt(m)` (5.0 for (0, 10);
    2.887 for (0, 0, 10, 10)). Resampling `m` pairs gives `s / sqrt(m) x sqrt((m - 1) / m)` (3.54 and 2.50). Mutation: `m` draws."""
    one = {"certainty": [(4, costs)], "sampled": [], "N_S": 0, "T_r": 4}
    draws = aggregate.bootstrap_K({"turn": one}, {"turn": 1.0}, n_boot=40000)
    assert float(np.std(draws)) == pytest.approx(sd_mean, rel=0.03)
    assert float(np.mean(draws)) == pytest.approx(float(np.mean(costs)), rel=0.02)
    assert min(draws) >= min(costs) and max(draws) <= max(costs)


# ── I4 : K sums the validated streets only ───────────────────────────────────

GOOD = {"recomputed": 0.40, "logged": 0.41, "accuracy": True, "unconverged": False, "amount_gap_bb": 0.0}
BAD = {**GOOD, "recomputed": 0.90}


def _pop(groups, f_rue=None):
    t_r = {s: sum(g.n_g for g in groups if g.street == s) for s in P.STREETS}
    return SimpleNamespace(groups=groups, t_r=t_r, f_rue=f_rue or {"turn": 2.0, "river": 1.0}, f_joueur=1.5, n_deals=1000, touched=sum(t_r.values()), decisions={})


def _res(pop, gid, cost, *, k=0, role="main", exploit=(GOOD, GOOD), **kw):
    g = next(g for g in pop.groups if g.gid == gid)
    out = dict(id=f"{gid}|{role}|{k}", role=role, gid=gid, street=g.street, stratum=f"certainty-{g.street}", n_g=g.n_g, identical=False, discarded=False,
               cost_floor=cost, cost_cross=2 * cost, trees=2, seconds=2.0, d_tapis=0.0, d_cote=0.0, d_mask=False, x2_separates=False,
               exploit=list(exploit))
    out.update(kw)
    return out


def _witnesses(exploit=(GOOD, GOOD)):
    values = {"null": (0.0, 0.01, 0.02), "intermediate": (0.3, 0.4, 0.5), "strong": (0.9, 1.0, 1.1)}
    return [dict(id=f"w|{d}|{i}", role="witness", dose=d, street="turn", cost_floor=v, exploit=list(exploit))
            for d, vs in values.items() for i, v in enumerate(vs)]


def _decision(pop, results, tmp_path, extra_ledger=(("main", 1.0),)):
    for role, hours in extra_ledger:
        ledger.append_entry(tmp_path, role, hours)
    meta = {"prereg_sha256": "a" * 64, "tag_sha": "b" * 40, "code_sha": "c" * 40, "solver_sha256": "d" * 64, "ckpt_sha256": "e" * 64}
    return run.build_decision(pop, {r["id"]: r for r in results}, work=tmp_path, sizes={"mde": 1.0}, pilot={"nu_pilot": 0.0}, meta=meta)


def _world():
    return _pop([_group(0, "turn", 60), _group(1, "turn", 30), _group(2, "river", 10)])


def test_k_of_a_reduced_scope_carries_only_the_validated_streets(tmp_path):
    """The turn evaluator is not validated (recomputed 0.9 against logged 0.41), the river is: `scope = river-only` and `K` is
    `f_river x C_river` = 1.0, not `2 x 10 + 1`. Mutation: `K` computed with the `f_rue` of both streets."""
    pop = _world()
    results = [_res(pop, 0, 10.0, k=0, exploit=(BAD, BAD)), _res(pop, 0, 10.0, k=1, exploit=(BAD, BAD)), _res(pop, 1, 10.0, k=0, exploit=(BAD, BAD)),
               _res(pop, 1, 10.0, k=1, exploit=(BAD, BAD)), _res(pop, 2, 1.0, k=0), _res(pop, 2, 1.0, k=1), *_witnesses()]
    doc = _decision(pop, results, tmp_path)
    assert doc["scope"] == "river-only" and doc["verdict"] == "indeterminate"
    assert doc["K_floor"]["point"] == pytest.approx(1.0) and doc["K_cross"]["point"] == pytest.approx(2.0)
    assert run.f_valid({"turn": 2.0, "river": 1.0}, {"turn": False, "river": True}) == {"turn": 0.0, "river": 1.0}


# ── I5 : counted, never silently dropped ─────────────────────────────────────

def test_a_census_group_with_every_pair_refused_leaves_with_its_weight(tmp_path):
    """Group 1 (30 of the 90 turn decisions) has two refused pairs: it is neither a zero in the mean nor a silent hole. `T_turn` loses
    its 30 and the estimate is the mean of the others (3.0, not 2.0); its mass is the discarded share (0.3) and the verdict is `indeterminate`
    with the cause `discarded-share`. Mutation: `T_r` kept whole (2.0), the share not passed to `decide_d5`."""
    pop = _world()
    results = [_res(pop, 0, 3.0, k=0), _res(pop, 0, 3.0, k=1), _res(pop, 1, 0.0, k=0, discarded=True), _res(pop, 1, 0.0, k=1, discarded=True),
               _res(pop, 2, 1.0, k=0), _res(pop, 2, 1.0, k=1), *_witnesses()]
    by_id = {r["id"]: r for r in results}
    strata = run.strata_from(pop, by_id)
    assert strata["turn"]["T_r"] == 60 and [n for n, _ in strata["turn"]["certainty"]] == [60]
    assert aggregate.rue_estimate(strata["turn"]) == pytest.approx(3.0)
    shares = run.run_shares(pop, by_id)
    assert shares["discarded_share"] == pytest.approx(30 / 100) and shares["failed_share"] == 0.0
    doc = _decision(pop, results, tmp_path)
    assert doc["verdict"] == "indeterminate" and "discarded-share" in doc["causes"] and doc["discarded_share"] == pytest.approx(0.3)


def test_failed_pairs_are_counted_and_stop_the_verdict_above_five_percent(tmp_path):
    """One of the two pairs of group 0 (mass 30 of 100) failed: failed share 0.3, cause `failed-trees`; the group keeps its other pair and
    stays in the estimator. Mutation: failed pairs read as zero costs, or the share not passed."""
    pop = _world()
    results = [_res(pop, 0, 3.0, k=0), {"id": "0|main|1", "role": "main", "gid": 0, "street": "turn", "stratum": "certainty-turn", "n_g": 60,
                                       "identical": False, "discarded": False, "failed": True, "failure": "timeout", "trees": 0},
               _res(pop, 1, 3.0, k=0), _res(pop, 1, 3.0, k=1), _res(pop, 2, 1.0, k=0), _res(pop, 2, 1.0, k=1), *_witnesses()]
    by_id = {r["id"]: r for r in results}
    strata = run.strata_from(pop, by_id)
    assert strata["turn"]["T_r"] == 90 and rue(strata) == pytest.approx(3.0)
    assert run.run_shares(pop, by_id)["failed_share"] == pytest.approx(30 / 100)
    doc = _decision(pop, results, tmp_path)
    assert "failed-trees" in doc["causes"] and doc["verdict"] == "indeterminate"


def rue(strata):
    return aggregate.rue_estimate(strata["turn"])


def test_a_failed_witness_is_counted_among_the_unweighted_items():
    pop = _world()
    w = _witnesses()
    w[0] = {"id": w[0]["id"], "role": "witness", "dose": "null", "street": "turn", "failed": True, "failure": "timeout"}
    got = run.run_shares(pop, {r["id"]: r for r in w})
    assert got["failed_share"] == pytest.approx(1 / 9) and got["discarded_share"] == 0.0
    assert [x for x in run.witness_costs({r["id"]: r for r in w})["null"]] == [0.01, 0.02]


def test_the_mass_of_a_sampled_pair_is_n_g_times_n_s_over_the_sampled_groups_drawn():
    """40 census groups of weight 5 (one entry each) and two sampled groups of weight 1 on the turn, one sampled entry that failed: its mass
    is `1 x 2 / 1 = 2` against a total of `200 + 2`. Mutation: the sampled weight `n_g` alone (1)."""
    groups = [_group(i, "turn", 5) for i in range(40)] + [_group(40, "turn", 1), _group(41, "turn", 1)]
    pop = _pop(groups)
    results = {f"{i}|main|0": _res(pop, i, 1.0) for i in range(40)}
    results["40|main|0"] = {"id": "40|main|0", "role": "main", "gid": 40, "street": "turn", "n_g": 1, "identical": False, "discarded": False,
                            "failed": True, "trees": 0}
    got = run.run_shares(pop, results)
    assert got["failed_share"] == pytest.approx(2 / 202) and got["discarded_share"] == 0.0


def test_a_failed_pair_is_written_once_and_never_replayed(monkeypatch, tmp_path):
    """`_pair_result` turns a `TreeFailure` into a failed result (hours already booked by `solve_tree`); `execute` writes it and a second run does
    not call the solver again. Mutation: the exception left to escape (the run stops and the resume replays it for ever)."""
    a = SimpleNamespace(raw=(("TURN", "b", 10.0),), key=("m", "1", 0))
    b = SimpleNamespace(raw=(("TURN", "b", 10.5),), key=("m", "1", 1))
    calls = []

    def tree(spec, board, rng, tree_id, role):
        calls.append(tree_id)
        raise trees.TreeFailure("timeout")

    ctx = SimpleNamespace(pop=SimpleNamespace(decisions={a.key: a, b.key: b}), board=lambda pid, street: ("cls", BOARD4), ranges_of=lambda d, bd: {},
                          tree=tree, work=tmp_path, threads=1)
    monkeypatch.setattr(run.ranges, "line_tokens", lambda d: ["x", "y"])
    monkeypatch.setattr(run.ranges, "legal_line", lambda t, bd: True)
    monkeypatch.setattr(run.trees, "tree_spec", lambda d: d)
    plan = [{"id": "1|main|0", "gid": 1, "street": "turn", "stratum": "certainty-turn", "n_g": 2, "a": list(a.key), "b": list(b.key)}]
    assert run.execute(ctx, plan, "main", run._pair_result) == 1
    (row,) = run.read_results(tmp_path).values()
    assert row["failed"] is True and row["failure"] == "timeout" and "cost_floor" not in row
    assert run.execute(ctx, plan, "main", run._pair_result) == 0 and len(calls) == 1


def test_decide_gets_the_new_run_causes_in_their_place_and_at_the_exact_bound():
    """`failed-trees` and `discarded-share` follow `unconverged-share`; 5 % exactly is fine. `CAUSE_ORDER` itself (the ten of the older judges)
    is not changed: `ALL_CAUSES` is the whole order. Mutation: a cause out of order, `>=` for `>`."""
    ok = dict(k_floor=(6.0, 9.0), scope="turn+river", tau=5.0, evaluator_validated=True, unconverged_share=0.0, pilot_noise=False, mde=2.0,
              null_ok=True, strong_alive=True, monotone=True, hours=1.0)
    assert D.ALL_CAUSES == ("missing-input", "evaluator-not-validated", "unconverged-share", "failed-trees", "discarded-share", "pilot-noise", "mde",
                            "null-nonconforming", "strong-mute", "monotonicity", "hours-cap", "invalid-interval")
    assert D.decide_d5(**ok, failed_share=0.05, discarded_share=0.05)["verdict"] == "go"
    assert D.decide_d5(**ok, failed_share=0.0501)["causes"] == ["failed-trees"]
    assert D.decide_d5(**ok, discarded_share=0.0501)["causes"] == ["discarded-share"]
    both = D.decide_d5(**{**ok, "unconverged_share": 0.5, "pilot_noise": True}, failed_share=0.5, discarded_share=0.5)
    assert both["causes"] == ["unconverged-share", "failed-trees", "discarded-share", "pilot-noise"]


# ── I6 : closed on a NaN ─────────────────────────────────────────────────────

NAN = float("nan")
OK = dict(k_floor=(6.0, 9.0), scope="turn+river", tau=5.0, evaluator_validated=True, unconverged_share=0.02, pilot_noise=False, mde=2.0,
          null_ok=True, strong_alive=True, monotone=True, hours=4.0)


@pytest.mark.parametrize("name", ["mde", "unconverged_share", "hours", "tau", "failed_share", "discarded_share"])
@pytest.mark.parametrize("bad", [NAN, float("inf"), None])
def test_a_missing_numeric_input_is_never_a_verdict(name, bad):
    """A `go`-looking interval with one NaN / infinite / absent numeric precondition is `indeterminate` with `missing-input`. Mutation: the
    open form `x > bound` (a NaN raises no cause and the verdict is `go`)."""
    got = D.decide_d5(**{**OK, name: bad})
    assert got["verdict"] == "indeterminate" and "missing-input" in got["causes"]


def test_an_interval_that_is_not_two_finite_ordered_numbers_is_invalid():
    for bad in ((NAN, NAN), (6.0, float("inf")), (float("-inf"), 4.0), (9.0, 6.0), (6.0,), "ab"):
        got = D.decide_d5(**{**OK, "k_floor": bad})
        assert got["verdict"] == "indeterminate" and got["causes"] == ["invalid-interval"], bad
    assert D.decide_d5(**{**OK, "k_floor": (np.float32(6.0), np.float32(9.0))})["verdict"] == "go"


def test_the_pilot_stop_and_the_witness_tests_are_false_on_a_nan():
    """Mutation: `pilot_stop` as `nu x f > bound` (False on a NaN: the run goes on with no noise measure)."""
    assert witness.pilot_stop(NAN, 1.65, 5.0) is True and witness.pilot_stop(None, 1.65, 5.0) is True
    assert witness.pilot_stop(0.75, 1.65, 5.0) is False and witness.pilot_stop(0.76, 1.65, 5.0) is True
    assert witness.null_conforming(NAN, 1.65, 5.0) is False and witness.strong_alive(NAN) is False and witness.monotone(0.0, NAN, 1.0) is False


def test_a_dose_with_no_witness_gives_a_closed_instrument_not_an_exception():
    got = witness.check_witnesses([], [0.3], [0.9], 1.65, 5.0)
    assert got["null_ok"] is False and got["monotone"] is False and np.isnan(got["nu"])


# ── I7 : the capacity ────────────────────────────────────────────────────────

def test_capacity_has_a_margin_and_does_not_read_the_pilots_identical_share():
    """`0.8 x (6 - 0.5 - 0.6) h x 3600 / 60 s / 2 = 117.6`: 117 non-identical pairs, whatever the pilot's own share of identical pairs.
    Mutation: the pilot's share divides the capacity again, or the margin is dropped (147)."""
    pilot = {"seconds_per_tree": 60.0, "identical_share": 0.59}
    assert run.capacity_pairs(pilot, 0.5) == 117
    assert run.capacity_pairs({**pilot, "identical_share": 0.0}, 0.5) == 117
    assert C.CAPACITY_MARGIN == 0.8 and run.capacity_pairs(pilot, 0.5, margin=1.0) == 147


def test_sizing_counts_the_expected_non_identical_pairs_of_the_plan():
    """Census weights (100, 50), `p_cert = (0.5, 0.2)`, `M_cert = 40`: `m_g = (27, 13)`; sampled `n_S = 10`, `p_samp = 0.25`. Per street
    `27 x 0.5 + 13 x 0.8 + 10 x 0.75 = 31.4`, 62.8 for both. A cap of 70 keeps it; the legacy count (100 pairs) would not. Mutation:
    `p_cert` / `p_samp` ignored."""
    street = {s: {"n_g_cert": [100, 50], "sd_cert": 0.1, "sd_samp": 0.1, "N_S": 40, "T_r": 400, "p_cert": [0.5, 0.2], "p_samp": 0.25} for s in ("turn", "river")}
    got = sizing.choose(street, {"turn": 1.0, "river": 1.0}, cap_pairs=70, m_grid=(40,), n_grid=(10,))
    assert got is not None and got["pairs"] == pytest.approx(62.8)
    legacy = {s: {k: v for k, v in street[s].items() if k not in ("p_cert", "p_samp")} for s in street}
    assert sizing.choose(legacy, {"turn": 1.0, "river": 1.0}, cap_pairs=70, m_grid=(40,), n_grid=(10,)) is None


def test_sizing_input_carries_the_identical_probability_of_the_plan():
    """A group whose members have raw histories A, A, B: two of the six ordered draws are identical, `p = 2 x 1 / (3 x 2) = 1/3`."""
    def dec(raw):
        return SimpleNamespace(raw=raw)

    groups = [_group(0, "turn", 3), _group(1, "river", 3)]
    decisions = {k: dec(r) for g in groups for k, r in zip(g.keys, ("A", "A", "B"))}
    pop = SimpleNamespace(groups=groups, decisions=decisions, t_r={"turn": 3, "river": 3})
    pilot = {"street": {s: {"sd_cert": 1.0, "sd_samp": 1.0} for s in ("turn", "river")}}
    got = run.sizing_input(pop, pilot)
    assert got["turn"]["p_cert"] == [pytest.approx(1 / 3)] and got["turn"]["p_samp"] == 0.0


# ── minors ───────────────────────────────────────────────────────────────────

def test_the_hours_of_the_extreme_run_are_not_the_hours_of_the_verdict(tmp_path):
    """4 h of the main read and 9 h of the descriptive extreme run: the verdict sees 4 h and no `hours-cap`; an extreme tree that is invalid
    does not invalidate the street. Mutation: the role `extreme` counted."""
    pop = _world()
    results = [_res(pop, g, c, k=k) for g, c in ((0, 1.0), (1, 1.0), (2, 1.0)) for k in (0, 1)] + _witnesses()
    results.append(_res(pop, 0, 50.0, k=5, role="extreme", exploit=(BAD, BAD)))
    doc = _decision(pop, results, tmp_path, extra_ledger=(("main", 4.0), ("extreme", 9.0)))
    assert doc["hours"] == pytest.approx(4.0) and "hours-cap" not in doc["causes"] and doc["scope"] == "turn+river"
    assert ledger.hours_total(ledger.read_ledger(tmp_path)) == pytest.approx(13.0)


def test_n_s_is_capped_at_the_stratum_size():
    street = {s: {"n_g_cert": [100], "sd_cert": 1.0, "sd_samp": 1.0, "N_S": 5, "T_r": 200} for s in ("turn", "river")}
    f = {"turn": 1.0, "river": 1.0}
    capped = sizing.standard_error(street, f, {"turn": 40, "river": 40}, {"turn": 5, "river": 5})
    assert sizing.standard_error(street, f, {"turn": 40, "river": 40}, {"turn": 160, "river": 160}) == pytest.approx(capped)
    got = sizing.choose(street, f, cap_pairs=10_000)
    assert got is not None and got["n_S"] == {"turn": 5, "river": 5}


def test_the_pilot_stop_uses_tau_not_a_literal():
    source = (ROOT / "pokerlm" / "betenc" / "__main__.py").read_text(encoding="utf-8")
    assert "pop.f_joueur, TAU)" in source and "5.0" not in source


def test_the_selector_of_the_extreme_groups_is_the_written_hash_rank():
    """Six groups per street among ALL its touched groups, by `sha256(f"{D5_EXTREME_SEED}|extreme|{gid}")`; the pair is `extreme_pair`.
    Mutation: another salt, the census groups only, or the first gids."""
    groups, decisions = [], {}
    for gid in range(16):
        street = "turn" if gid < 8 else "river"
        g = _group(gid, street, 3)
        groups.append(g)
        for i, k in enumerate(g.keys):
            decisions[k] = SimpleNamespace(key=k, amount=10.0 + i, raw=(("TURN", "b", 10.0 + i),), cote=0.2 + 0.01 * i, tapis=30.0 - 5 * i, can_raise=True)
    pop = SimpleNamespace(groups=groups, decisions=decisions)
    plan = run.extreme_plan(pop)
    want = []
    for street, gids in (("turn", range(8)), ("river", range(8, 16))):
        ranked = sorted(gids, key=lambda g: (hashlib.sha256(f"{C.D5_EXTREME_SEED}|extreme|{g}".encode()).hexdigest(), g))[:6]
        want += ranked
    assert [p["gid"] for p in plan] == want and len(plan) == C.EXTREME_GROUPS
    a, b = pairs.extreme_pair([decisions[k] for k in groups[want[0]].keys])
    assert plan[0]["a"] == list(a.key) and plan[0]["b"] == list(b.key) and plan[0]["stratum"] == "extreme-turn"


def test_the_machine_twin_carries_the_literal_q_of_the_toy_one_and_the_new_constants():
    twin = tomllib.loads((D5_DATA / "preregistration.toml").read_text(encoding="utf-8"))
    toy = twin["metrics"]["toy_1"]
    tok = ["a1", "a2"]

    def side(q):
        return {"w": {"h": toy["w"]}, "Q": {t: {"h": v} for t, v in zip(tok, q)},
                "pi": {t: {"h": 1.0 if v == max(q) else 0.0} for t, v in zip(tok, q)}}

    a, b = side(toy["Q_A"]), side(toy["Q_B"])
    assert metrics.c_floor(a, b) == pytest.approx(toy["C_floor"]) and metrics.c_cross(a, b) == pytest.approx(toy["C_cross"])
    assert twin["decision"]["FAILED_MAX_SHARE"] == C.FAILED_MAX_SHARE == 0.05 and twin["decision"]["DISCARDED_MAX_SHARE"] == C.DISCARDED_MAX_SHARE == 0.05
    assert twin["implementation"]["CAPACITY_MARGIN"] == C.CAPACITY_MARGIN and twin["survey"]["M_G_MIN"] == C.M_G_MIN
    assert tuple(twin["decision"]["cause_order"]) == D.ALL_CAUSES
    assert "per street" in twin["survey"]["m_g"] and "D5_EXTREME_SEED" in twin["pair"]["extreme_selector"]
    assert "last logged exploitability <= ACCURACY_PCT" in twin["implementation"]["accuracy_stopped"] and "I_MAX - 9" not in twin["implementation"]["accuracy_stopped"]
    assert "bias nu" in twin["verdict_sentences"]["go"] and "bias nu" in twin["verdict_sentences"]["no_go"]


def test_the_interface_accepts_the_descriptive_keys_and_nothing_else():
    spec = importlib.util.spec_from_file_location("prereg_judge", ROOT / "tests" / "test_betenc_d5_prereg.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    PR.validate_compact_record({**mod.COMPACT, "Q_game": {"CALL": {"KhQh": 0.3}}})
    PR.validate_decision({**mod.DECISION, "failed_share": 0.01, "discarded_share": 0.0, "causes": ["failed-trees"]})
    with pytest.raises(ValueError):
        PR.validate_compact_record({**mod.COMPACT, "Q_other": {}})
    with pytest.raises(ValueError):
        PR.validate_decision({**mod.DECISION, "failed_share": float("nan")})


def test_a_sampled_group_with_no_couple_left_after_the_pilot_is_replaced_by_the_next_in_rank():
    """Three sampled groups of two members each (one couple each); the couple of the first one in hash rank was drawn at the pilot and is
    excluded: the main draw of `n_S = 2` groups takes the second and the third of the rank. Mutation: the first `n_S` of the rank kept
    whatever they hold (the group has no pair and the sample shrinks to one)."""
    groups = [_group(i, "turn", 5) for i in range(40)] + [_group(i, "turn", 2) for i in (40, 41, 42)]
    pop = SimpleNamespace(groups=groups)
    ranked = run.rank_groups([40, 41, 42], C.D5_GROUP_SEED)
    by_id = {g.gid: g for g in groups}
    exclude = frozenset({frozenset(by_id[ranked[0]].keys)})
    plan = run.plan_pairs(pop, "main", m_cert={"turn": 40, "river": 40}, n_s={"turn": 2, "river": 0}, exclude=exclude)
    assert sorted({p["gid"] for p in plan if p["stratum"] == "sampled-turn"}) == sorted(ranked[1:])
