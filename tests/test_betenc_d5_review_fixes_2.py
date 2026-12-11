"""Judges of the second corrections of the blind review of the D5 pre-registration (before the tag `betenc-d5-prereg`).

One judge per finding, each naming in its docstring the mutation it must catch (proved on a copy of the tree, never in place):

- F1  a truncated main read is never decided: `build_decision` reads `main.DONE` and the planned pairs;
- F2  the regime where BOTH raises of the responder reach the stack (the fourth smoke, 44 BB): config, committed document, run-time assertion;
- F3  the chance-convention gaps of the synthetic smoke trees are written in the pre-registration (printed by `test_turn_chance_convention`);
- F4  the imputation of a single-pair census group is NOT clipped (unbiased mean of the replicates);
- F5  a convention stop of the descriptive extreme run is recorded, never a STOP of `d5 main`;
- F6  `nu_pilot` null is `missing-input` (not `pilot-noise`); no measured time per tree is a capacity of 0 (cause `mde`), never an exception.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pokerlm.betenc import __main__ as CLI
from pokerlm.betenc.d5 import aggregate, config as CF, ledger, population as P, run, smoke, trees
from pokerlm.betenc.d5 import constants as C

ROOT = Path(__file__).resolve().parents[1]
D5_DATA = ROOT / "data" / "bet-encoding" / "d5"
BOARD4 = ["Ks", "7d", "2c", "9h"]
GOOD = {"recomputed": 0.40, "logged": 0.41, "accuracy": True, "unconverged": False, "amount_gap_bb": 0.0}
META = {"prereg_sha256": "a" * 64, "tag_sha": "b" * 40, "code_sha": "c" * 40, "solver_sha256": "d" * 64, "ckpt_sha256": "e" * 64}
SIZES = {"m_cert": {"turn": 40, "river": 40}, "n_s": {"turn": 6, "river": 6}, "mde": 1.0}


def _group(gid, street, n_g):
    return P.Group(gid=gid, street=street, n_g=n_g, keys=tuple(("m", str(gid), i) for i in range(n_g)))


def _decision(gid, i, street, pot):
    amount = round(8.0 + 1.7 * i + (gid % 5), 2)
    name = street.upper()
    return SimpleNamespace(key=("m", str(gid), i), raw=(("PREFLOP", "r", 10.0), ("PREFLOP", "c", None), (name, "b", amount)), amount=amount, pot=pot,
                           tapis=60.0, cote=round(amount / (pot + 2 * amount), 4), can_raise=True, actor="BB" if street == "turn" else "SB", street=name,
                           context=("c", (("r_10x", "c"), ("b_10x",))))


def _world():
    """30 census groups on the turn, 10 on the river (n_g 6), 8 sampled on the turn and 12 on the river (n_g 3), pots 20-80 BB."""
    layout = [(g, "turn", 6) for g in range(30)] + [(g, "river", 6) for g in range(30, 40)] + [(g, "turn", 3) for g in range(40, 48)] \
        + [(g, "river", 3) for g in range(48, 60)]
    groups = [_group(g, s, n) for g, s, n in layout]
    t_r = {s: sum(g.n_g for g in groups if g.street == s) for s in P.STREETS}
    pop = SimpleNamespace(groups=groups, t_r=t_r, f_rue={"turn": 1.0, "river": 0.7}, f_joueur=1.5, n_deals=1000, touched=sum(t_r.values()), decisions={})
    pop.decisions = {k: _decision(g.gid, i, g.street, 20.0 + (g.gid * 7) % 60) for g in groups for i, k in enumerate(g.keys)}
    return pop


def _main_result(item, cost=0.0):
    return dict(id=item["id"], role="main", gid=item["gid"], street=item["street"], stratum=item["stratum"], n_g=item["n_g"], identical=False,
                discarded=False, cost_floor=cost, cost_cross=2 * cost, trees=2, seconds=2.0, d_tapis=0.0, d_cote=0.0, d_mask=False, x2_separates=False,
                exploit=[GOOD, GOOD], **{"class": "c"}, raw_a=[["TURN", "b", 10.0]], raw_b=[["TURN", "b", 11.0]], board=BOARD4, tokens=["x"],
                nodes={"A": "a" * 64, "B": "b" * 64})


def _witnesses():
    values = {"null": (0.0, 0.01, 0.02), "intermediate": (0.3, 0.4, 0.5), "strong": (0.9, 1.0, 1.1)}
    return [dict(id=f"w|{d}|{i}", role="witness", dose=d, street="turn", cost_floor=v, exploit=[GOOD, GOOD])
            for d, vs in values.items() for i, v in enumerate(vs)]


def _decide(pop, results, work, *, sizes=SIZES, pilot=None, done=None, hours=1.0):
    ledger.append_entry(work, "main", hours)
    if done is not None:
        (work / "main.DONE").write_text(f"{done}\n", encoding="utf-8")
    return run.build_decision(pop, {r["id"]: r for r in results}, work=work, sizes=sizes, pilot=pilot or {"nu_pilot": 0.0}, meta=META)


# ── F1: a truncated main read is never decided ───────────────────────────────

def test_a_main_read_that_did_not_end_or_lacks_planned_pairs_is_missing_input_never_a_verdict(tmp_path):
    """The sizes carry a plan: with every planned pair read and `main.DONE = done` the all-zero read is `no-go`; with `main.DONE` absent, or
    `done` but one planned pair without a result, or an unknown marker, `K` is `null` (cause `missing-input`, named in `nonfinite`) and the
    verdict is `indeterminate`; `main.DONE = cap` keeps the cause `hours-cap` (no `missing-input`) when the ledger holds the cap. Mutation:
    `main.DONE` or the planned ids not read (`strata_from` then drops the groups with no result and the truncated read gives `no-go`)."""
    pop = _world()
    plan = run.main_plan(pop, SIZES)
    assert plan and len({p["id"] for p in plan}) == len(plan)
    full = [_main_result(p) for p in plan] + _witnesses()
    complete = _decide(pop, full, tmp_path / "ok", done="done")
    assert complete["verdict"] == "no-go" and complete["causes"] == [] and complete["K_floor"]["point"] == 0.0
    cases = {
        "no marker": (full, None, "did not end"),
        "unknown marker": (full, "crashed", "did not end"),
        "one pair missing": ([r for r in full if r["id"] != plan[0]["id"]], "done", "1 planned main pairs have no result"),
        "a census group missing": ([r for r in full if r.get("gid") != plan[0]["gid"]], "done", "planned main pairs have no result"),
    }
    for name, (results, marker, why) in cases.items():
        work = tmp_path / name.replace(" ", "-")
        work.mkdir()
        doc = _decide(pop, results, work, done=marker)
        assert doc["verdict"] == "indeterminate" and "missing-input" in doc["causes"], name
        assert doc["K_floor"] == {"point": None, "ci": None} == doc["K_cross"], name
        assert why in doc["nonfinite"]["K_floor"], (name, doc["nonfinite"])
    work = tmp_path / "cap"
    work.mkdir()
    capped = _decide(pop, full[: len(plan) - 3] + _witnesses(), work, done="cap", hours=C.HOURS_CAP)
    assert "hours-cap" in capped["causes"] and "missing-input" not in capped["causes"] and capped["K_floor"]["point"] is not None


def test_a_sizes_without_a_plan_or_a_stopped_pilot_make_no_completeness_claim(tmp_path):
    """The pilot stop, the sizing stop and a run not sized have no main read to complete: `main_read_incomplete` is `None` there (their own
    causes say why). Mutation: the check applied to a sizes without a plan (a `KeyError`, or a `missing-input` that hides the real cause)."""
    pop = _world()
    assert run.main_read_incomplete(pop, {}, tmp_path, None, {"nu_pilot": 0.0}) is None
    assert run.main_read_incomplete(pop, {}, tmp_path, {"stop": True}, {"nu_pilot": 0.0}) is None
    assert run.main_read_incomplete(pop, {}, tmp_path, SIZES, {"nu_pilot": 9.0, "stop": True}) is None
    assert run.main_read_incomplete(pop, {}, tmp_path, SIZES, {"nu_pilot": 0.0}) is not None   # a plan and no marker: incomplete


def test_decide_reads_the_marker_of_the_work_directory_through_the_command(monkeypatch, tmp_path):
    """`d5 decide` hands the work directory to `build_decision`: a partial `results.jsonl` with no `main.DONE` writes an indeterminate
    decision (exit 0, `K` null) and never a `go` / `no-go`; once the read ended and is complete the same command writes `no-go`. Mutation: the command passing another directory than `--work`."""
    pop = _world()
    work = tmp_path / "w"
    work.mkdir()
    plan = run.main_plan(pop, SIZES)
    lines = [_main_result(p) for p in plan[:-3]] + _witnesses()
    (work / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    (work / "pilot.json").write_text(json.dumps({"nu_pilot": 0.0, "stop": False}), encoding="utf-8")
    sizes = tmp_path / "sizes.toml"
    run.write_sizes(sizes, {"M_cert": SIZES["m_cert"], "n_S": SIZES["n_s"], "pairs": 50, "se": 0.1, "mde": 0.3}, 200)
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps(META), encoding="utf-8")
    monkeypatch.setattr(CLI, "_context", lambda args, need_solver=True: (pop, work, None))
    out = tmp_path / "decision.json"
    assert CLI.main(["d5", "decide", "--work", str(work), "--sizes", str(sizes), "--meta", str(meta), "--out", str(out), "--threads", "1"]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["verdict"] == "indeterminate" and "missing-input" in doc["causes"] and doc["K_floor"]["point"] is None
    # the same directory, the read ended and complete: the command reads ITS marker and writes the verdict
    (work / "main.DONE").write_text("done\n", encoding="utf-8")
    ledger.append_entry(work, "main", 1.0)
    with (work / "results.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(_main_result(p)) + "\n" for p in plan[-3:]))
    assert CLI.main(["d5", "decide", "--work", str(work), "--sizes", str(sizes), "--meta", str(meta), "--out", str(out), "--threads", "1"]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["verdict"] == "no-go"


def test_the_rule_of_the_complete_main_read_is_written_in_the_twin_and_the_prose():
    twin = tomllib.loads((D5_DATA / "preregistration.toml").read_text(encoding="utf-8"))
    rule = twin["implementation"]["indeterminate_path"]
    for word in ("COMPLETE MAIN READ", "main.DONE = done", "ALL have a result", "never a verdict on a truncated read", "main.DONE = cap stays the cause hours-cap"):
        assert word in rule
    assert "A truncated main read is never decided" in (D5_DATA / "PRE-REGISTERED.md").read_text(encoding="utf-8")


# ── F2: the fourth smoke, a stack below both raises ──────────────────────────

def test_the_stack_below_both_raises_config_writes_no_explicit_allin_line():
    """Stack 44, pot 40, bet 13.37: pot after the call 66.74, remaining 30.63, under half of it (both raises reach the stack): the responder's
    line stays `50,100`, written once, with the stack in hundredths. Mutation: an explicit line written (then two all-ins at the responder),
    or the stack of the smoke changed."""
    assert CF.SMOKE_STACK_BELOW_BB == 44.0
    after_call, remaining = CF.SMOKE_POT_BB + 2 * CF.SMOKE_BET_BB, CF.SMOKE_STACK_BELOW_BB - CF.SMOKE_BET_BB
    assert remaining < 0.5 * after_call and CF.SMOKE_STACK_BELOW_BB > CF.SMOKE_BET_BB
    lines = CF.smoke_config("turn", threads=4, dump_file="d.json", stack_bb=CF.SMOKE_STACK_BELOW_BB).splitlines()
    assert "set_effective_stack 4400" in lines
    assert [x for x in lines if x.startswith("set_bet_sizes oop,turn,raise,")] == ["set_bet_sizes oop,turn,raise,50,100"]
    assert "set_bet_sizes ip,turn,bet,33.425" in lines


def test_the_stack_below_both_raises_dump_holds_one_raise_at_the_stack_and_two_is_a_stop():
    """The dump the solver wrote at 44 BB: `CALL`, one `RAISE 4400`, `FOLD`: count 1 (the assertion passes). Two raises equal to the stack
    (or none) are counted 2 (or 0), which the run turns into a `ConventionStop`. Mutation: the count read at another stack (a 80 BB reading
    of a 44 BB tree counts 0)."""
    def dump(*responder):
        resp = {"node_type": "action_node", "player": 0, "actions": list(responder), "childrens": {}}
        bet = "BET 1337.000000"
        ip = {"node_type": "action_node", "player": 1, "actions": ["CHECK", bet], "childrens": {bet: resp}}
        return {"node_type": "action_node", "player": 0, "actions": ["CHECK"], "childrens": {"CHECK": ip}}

    assert CF.responder_allin_count(dump("CALL", "RAISE 4400.000000", "FOLD"), 13.37, 44.0) == 1
    assert CF.responder_allin_count(dump("CALL", "RAISE 4400.000000", "RAISE 4400.000000", "FOLD"), 13.37, 44.0) == 2
    assert CF.responder_allin_count(dump("CALL", "FOLD"), 13.37, 44.0) == 0
    assert CF.responder_allin_count(dump("CALL", "RAISE 4400.000000", "FOLD"), 13.37, 80.0) == 0


def test_the_stack_below_both_raises_smoke_is_a_stop_when_a_check_fails_or_a_line_is_written(monkeypatch, tmp_path):
    """Mutation: the checks not read; the explicit line tolerated (the pre-registration writes none at this stack)."""
    monkeypatch.setattr(smoke, "check_binary", lambda b: "0" * 64)
    summary = {"outcome": "solved", "checks": {"ok": True}, "solver_seconds": 3.6, "read_seconds": 0.0}
    seen = {}

    def fake(*a, **k):
        seen.update(k)
        return dict(summary)

    monkeypatch.setattr(smoke, "run_tree", fake)
    doc = smoke.run_stack_below_both_smoke(tmp_path, "b", "r", threads=1, free_gb=lambda: 99.0)
    assert doc["stack_bb"] == 44.0 and doc["raise_lines_at_the_stack"] == 1 and doc["responder_raise_line"] == "set_bet_sizes oop,turn,raise,50,100"
    assert seen["stack_bb"] == 44.0 and seen["name"] == "turn-stack-below-both" and doc["hours"] == pytest.approx(0.001)
    monkeypatch.setattr(smoke, "run_tree", lambda *a, **k: {**summary, "checks": {"ok": False}})
    with pytest.raises(CF.SmokeStop):
        smoke.run_stack_below_both_smoke(tmp_path, "b", "r", threads=1, free_gb=lambda: 99.0)
    monkeypatch.setattr(smoke, "run_tree", lambda *a, **k: dict(summary))
    monkeypatch.setattr(CF, "smoke_config", lambda *a, **k: "set_bet_sizes oop,turn,raise,50,100,159.7\n")
    with pytest.raises(CF.SmokeStop):
        smoke.run_stack_below_both_smoke(tmp_path, "b", "r", threads=1, free_gb=lambda: 99.0)


def test_the_smoke_command_adds_the_fourth_tree_and_keeps_the_others(monkeypatch, tmp_path):
    """`d5 smoke --stack-below-both-raises` merges into `smoke.json` under its own key; the committed trees, `explicit_allin` included, keep
    their numbers and the hours add up. Mutation: the key overwritten or the file rewritten from scratch."""
    out = tmp_path / "smoke.json"
    out.write_text(json.dumps({"hours": 0.5, "scope": "turn+river", "trees": {"turn": {"x": 1}}, "explicit_allin": {"stack_bb": 120.0}}))
    monkeypatch.setattr(smoke, "run_stack_below_both_smoke", lambda *a, **k: {"hours": 0.25, "stack_bb": 44.0})
    (tmp_path / "res").mkdir()
    code = CLI.main(["d5", "smoke", "--stack-below-both-raises", "--solver", str(tmp_path / "s"), "--resources", str(tmp_path / "res"),
                     "--work", str(tmp_path / "w"), "--threads", "1", "--out", str(out)])
    doc = json.loads(out.read_text())
    assert code == 0 and doc["trees"] == {"turn": {"x": 1}} and doc["explicit_allin"] == {"stack_bb": 120.0}
    assert doc["stack_below_both_raises"]["stack_bb"] == 44.0 and doc["hours"] == pytest.approx(0.75)


def test_the_committed_smoke_holds_the_fourth_tree_with_its_checks():
    """The committed `smoke.json`: the 44 BB tree solved, every check true, the config sha of the 44 BB config, ONE raise at the stack, the
    solver the pinned one; the three earlier trees untouched. Mutation: the tree absent or its checks not all true."""
    doc = json.loads((D5_DATA / "smoke.json").read_text(encoding="utf-8"))
    tree = doc["stack_below_both_raises"]
    assert tree["stack_bb"] == 44.0 and tree["raise_lines_at_the_stack"] == 1 and tree["responder_raise_line"] == "set_bet_sizes oop,turn,raise,50,100"
    assert tree["tree"]["outcome"] == "solved" and tree["tree"]["checks"]["ok"] is True and all(tree["tree"]["checks"][k] for k in CF._OTHER_CHECKS)
    assert tree["solver_sha256"] == smoke.pinned_binary_sha256() == doc["solver_sha256"] and doc["scope"] == "turn+river"
    assert set(doc["trees"]) == {"turn", "river"} and doc["explicit_allin"]["stack_bb"] == 120.0
    import hashlib

    config = CF.smoke_config("turn", threads=tree["threads"], dump_file="dump.json", stack_bb=44.0)
    assert tree["tree"]["config_sha256"] == hashlib.sha256(config.encode("utf-8")).hexdigest()


def test_the_fourth_smoke_is_written_in_the_twin_and_the_prose():
    twin = tomllib.loads((D5_DATA / "preregistration.toml").read_text(encoding="utf-8"))
    rule = twin["smoke"]["stack_below_both_raises_smoke"]
    for word in ("44 BB", "BELOW both raises", "stack_below_both_raises", "exactly ONE RAISE equal to the stack", "remains a STOP"):
        assert word in rule
    prose = (D5_DATA / "PRE-REGISTERED.md").read_text(encoding="utf-8")
    assert "`stack_below_both_raises`" in prose and "44 BB" in prose and "no STOP after the tag opens a degree of freedom" in prose


# ── F3: the chance-convention gaps are written ───────────────────────────────

def test_the_chance_convention_gaps_of_the_smoke_trees_are_written_not_omitted():
    """The gaps (recomputed minus logged exploitability) printed by `test_turn_chance_convention` are in the twin and in the prose: the solver
    game (46) agrees with the log, the real game (44) does not on a turn, both agree on a river. Mutation: `no figure is written here` back,
    or the 44 and 46 figures swapped."""
    twin = tomllib.loads((D5_DATA / "preregistration.toml").read_text(encoding="utf-8"))
    gap = twin["smoke"]["chance_convention_gap"]
    assert abs(gap["turn_gap_divisor_46"]) <= 1e-4 and abs(gap["turn_gap_divisor_44"]) > 1e-2
    assert abs(gap["river_gap_divisor_44"]) <= 1e-4 and gap["river_gap_divisor_44"] == gap["river_gap_divisor_46"]
    assert "test_turn_chance_convention" in gap["printed_by"]
    prose = (D5_DATA / "PRE-REGISTERED.md").read_text(encoding="utf-8")
    assert "no figure is written here" not in prose
    for figure in ("+0.089994", "+0.000006", "-0.000005"):
        assert figure in prose


# ── F4: the imputation is not clipped ────────────────────────────────────────

def _stratum(groups, T=100):
    return {"certainty": groups, "sampled": [], "N_S": 0, "T_r": T}


def test_the_imputation_of_a_single_pair_group_at_a_zero_cost_is_unbiased():
    """Group A has one usable pair of cost 0, group B has four (0, 2, 6, 8): the point estimate is 2.0. The deviations have mean zero, so the
    mean of the replicates is 2.0 and a replicate may be negative; a clip at 0 would lift the mean (to about 2.5). Mutation: the replicate
    clipped to `[0, c_max]` again."""
    strata = {"turn": _stratum([(50, [0.0]), (50, [0.0, 2.0, 6.0, 8.0])])}
    assert aggregate.point_estimate(strata, {"turn": 1.0}) == pytest.approx(2.0)
    draws = aggregate.bootstrap_K(strata, {"turn": 1.0}, n_boot=40000)
    assert float(np.mean(draws)) == pytest.approx(2.0, abs=0.05)
    assert float(np.min(draws)) < 0.0
    pool = aggregate.pooled_deviations([(50, [0.0, 2.0, 6.0, 8.0])])
    assert float(np.mean(pool)) == pytest.approx(0.0, abs=1e-12)


def test_the_imputation_keeps_a_variance_and_the_fallbacks_without_the_clip():
    """No clip does not mean no variance: the single group still varies (more than B alone), the other street still lends its pool, and a group
    with nothing to borrow is still named `unimputable`. Mutation: the single group resampled alone (zero variance), the pool not shared."""
    strata = {"turn": _stratum([(50, [4.0]), (50, [0.0, 2.0, 6.0, 8.0])])}
    draws = aggregate.bootstrap_K(strata, {"turn": 1.0}, n_boot=20000)
    only_b = aggregate.bootstrap_K({"turn": _stratum([(50, [0.0, 2.0, 6.0, 8.0])])}, {"turn": 1.0}, n_boot=20000)
    assert float(np.std(draws)) > 1.2 * float(np.std(only_b)) and float(np.mean(draws)) == pytest.approx(4.0, abs=0.1)
    other = {"turn": _stratum([(50, [4.0])]), "river": _stratum([(50, [0.0, 2.0])])}
    assert aggregate.unimputable(other) is False and float(np.std(aggregate.bootstrap_K(other, {"turn": 1.0, "river": 1.0}, n_boot=2000))) > 0.0
    assert aggregate.unimputable({"turn": _stratum([(50, [4.0])]), "river": _stratum([(50, [3.0])])}) is True


def test_the_unclipped_imputation_is_written_in_the_twin_and_the_prose():
    twin = tomllib.loads((D5_DATA / "preregistration.toml").read_text(encoding="utf-8"))
    rule = twin["estimator"]["single_pair_imputation"]
    assert "NOT clipped" in rule and "mean of the replicates is the observed cost" in rule and "a replicate may be negative" in rule
    assert "the result clipped" not in rule
    prose = (D5_DATA / "PRE-REGISTERED.md").read_text(encoding="utf-8")
    assert "**not clipped**" in prose and "the result clipped to" not in prose


# ── F5: a convention stop of the extreme run ─────────────────────────────────

class _ConventionCtx:
    """A context whose every tree breaks a convention of the paired trees."""

    def __init__(self, pop, work):
        self.pop, self.work, self.threads, self.nice = pop, Path(work), 1, 10

    def board(self, pair_id, street):
        return "c", BOARD4

    def ranges_of(self, decision, board):
        return {"ip": {}, "oop": {}}

    def tree(self, *args, **kwargs):
        raise trees.ConventionStop("tree x: the responder does not hold exactly one RAISE equal to the stack")


@pytest.fixture
def convention_world(monkeypatch, tmp_path):
    monkeypatch.setattr(run.ranges, "line_tokens", lambda d: list(d.context[1][0]) + list(d.context[1][1]))
    monkeypatch.setattr(run.ranges, "legal_line", lambda tokens, board: True)
    monkeypatch.setattr(ledger, "running_contention", lambda: [])
    pop = _world()
    work = tmp_path / "w"
    work.mkdir()
    (work / "results.jsonl").write_text(json.dumps({"id": "m", "role": "main", "trees": 2, "seconds": 2.0}) + "\n", encoding="utf-8")
    return pop, work


def test_a_convention_stop_of_the_extreme_run_is_recorded_and_never_raised(convention_world):
    """Every extreme tree breaks a convention: `extreme_step` returns `partial` with the reason, each extreme pair is a FAILED extreme result
    (`failure` begins `convention-stop:`), `extreme.json` is written and nothing is raised (so `d5 main` writes its outputs). Mutation: the
    `ConventionStop` propagating (exit 4 after `main.DONE`, before the outputs)."""
    pop, work = convention_world
    status = run.extreme_step(_ConventionCtx(pop, work))
    assert status["status"] == "partial" and "convention" in status["reason"]
    extreme = [r for r in run.read_results(work).values() if r["role"] == "extreme"]
    assert len(extreme) == C.EXTREME_GROUPS and all(r["failed"] and r["failure"].startswith(run.CONVENTION_STOP_PREFIX) for r in extreme)
    assert json.loads((work / "extreme.json").read_text(encoding="utf-8"))["status"] == "partial"
    summary = run._extreme_summary(run.read_results(work), work)
    assert summary["status"] == "partial" and summary["usable"] == 0


def test_a_convention_stop_of_the_pilot_or_the_main_read_is_still_a_stop(convention_world):
    """Only the extreme role is spared: a convention broken on a pilot or main pair is a systematic defect, a STOP. Mutation: the role not tested."""
    pop, work = convention_world
    item = run.plan_pairs(pop, "pilot")[0]
    with pytest.raises(trees.ConventionStop):
        run._pair_result(_ConventionCtx(pop, work), item, "main")
    with pytest.raises(trees.ConventionStop):
        run._pair_result(_ConventionCtx(pop, work), item, "pilot")


def test_the_extreme_stop_never_changes_the_verdict_and_is_written(convention_world):
    """The verdict of a decision is the same with and without the failed extreme pairs (the role `extreme` never enters it)."""
    pop, work = convention_world
    plan = run.main_plan(pop, SIZES)
    base = [_main_result(p) for p in plan] + _witnesses()
    (work / "results.jsonl").write_text("", encoding="utf-8")
    ledger.append_entry(work, "main", 1.0)
    (work / "main.DONE").write_text("done\n", encoding="utf-8")
    before = run.build_decision(pop, {r["id"]: r for r in base}, work=work, sizes=SIZES, pilot={"nu_pilot": 0.0}, meta=META)
    (work / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in base), encoding="utf-8")
    run.extreme_step(_ConventionCtx(pop, work), fn=run._pair_result)
    after = run.build_decision(pop, run.read_results(work), work=work, sizes=SIZES, pilot={"nu_pilot": 0.0}, meta=META)
    assert before["verdict"] == after["verdict"] == "no-go" and before["K_floor"] == after["K_floor"] and after["extreme"]["status"] == "partial"
    twin = tomllib.loads((D5_DATA / "preregistration.toml").read_text(encoding="utf-8"))
    assert "a STOP of the extreme run never invalidates the verdict" in twin["implementation"]["extreme_run"]
    assert "a STOP of the extreme run never invalidates the verdict" in (D5_DATA / "PRE-REGISTERED.md").read_text(encoding="utf-8")


# ── F6: nu_pilot null, no time per tree ──────────────────────────────────────

def test_a_pilot_without_a_usable_null_is_missing_input_not_pilot_noise(tmp_path):
    """`nu_pilot` null (no usable pilot null, `d5 pilot` writes `stop`): the cause is `missing-input`, never `pilot-noise` (no noise was
    measured); `K` is null with its cause, `stop` is not `pilot-noise`. A measured `nu_pilot` above the bound stays `pilot-noise`. Mutation:
    `nu_pilot is None` labelled `pilot-noise`."""
    pop = _world()
    for name, pilot in (("stopped", {"nu_pilot": None, "stop": True}), ("not flagged", {"nu_pilot": None})):
        work = tmp_path / name.replace(" ", "-")
        work.mkdir()
        doc = _decide(pop, [], work, sizes=None, pilot=pilot)
        assert doc["verdict"] == "indeterminate" and "missing-input" in doc["causes"] and "pilot-noise" not in doc["causes"], name
        assert doc["stop"] != "pilot-noise" and "pilot null" in doc["nonfinite"]["K_floor"], name
    work = tmp_path / "noisy"
    work.mkdir()
    noisy = _decide(pop, [], work, sizes=None, pilot={"nu_pilot": 9.0, "stop": True})
    assert "pilot-noise" in noisy["causes"] and noisy["stop"] == "pilot-noise"


def test_a_pilot_without_a_measured_time_per_tree_has_no_capacity_and_the_sizes_say_stop(monkeypatch, tmp_path):
    """`seconds_per_tree` null (no pilot tree was run) or zero: `capacity_pairs` is 0 (no exception), no candidate fits, `d5 sizes` writes
    `stop` and exits 6, `d5 decide` then gives the cause `mde`. Mutation: the division by a null time (a `TypeError`)."""
    assert run.capacity_pairs({"seconds_per_tree": None}, 0.0) == 0 and run.capacity_pairs({"seconds_per_tree": 0.0}, 0.0) == 0
    assert run.capacity_pairs({"seconds_per_tree": 60.0}, 1.0) == 105   # the measured case is untouched
    work = tmp_path / "w"
    work.mkdir()
    (work / "pilot.json").write_text(json.dumps({"nu_pilot": 0.0, "stop": False, "seconds_per_tree": None}), encoding="utf-8")
    street = {s: {"n_g_cert": [200, 100, 50, 20], "sd_cert": 2.0, "sd_samp": 3.0, "N_S": 100, "T_r": 2000} for s in ("turn", "river")}
    pop = SimpleNamespace(f_rue={"turn": 0.96, "river": 0.69})
    monkeypatch.setattr(CLI, "_context", lambda args, need_solver=True: (pop, work, None))
    monkeypatch.setattr(run, "sizing_input", lambda p, pilot: street)
    out = tmp_path / "sizes.toml"
    assert CLI.main(["d5", "sizes", "--work", str(work), "--out", str(out), "--threads", "1"]) == 6
    assert run.load_sizes(out) == {"stop": True}
    doc = run.build_decision(_world(), {}, work=work, sizes=run.load_sizes(out), pilot={"nu_pilot": 0.0}, meta=META)
    assert "mde" in doc["causes"] and doc["stop"] == "sizes"
