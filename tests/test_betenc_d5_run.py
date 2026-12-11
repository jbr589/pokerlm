"""Judges of the run plumbing of D5 (`run`, `outputs`, the `d5` commands): the instruments around the solver, on synthetic populations and stubs.

No tree of the real population and no real solver: the solver, the dump reader and the evaluator are replaced, the population is synthetic,
the work directory is a temporary one. One judge per rule, each naming in its docstring the mutation it must catch (proved on a copy of
the tree, never in place):

- R1  `validity`, `strata_from` / `main_results`, `masses`, `capacity_pairs`: the arithmetic of the read;
- R2  `plan_pairs` and `witness_plan`: the plans of the pilot and of the main read;
- R3  the reserved-roots hash is checked before any tree;
- R4  a census group with ONE usable pair has an imputed variance (never a zero one);
- R5  the path `indeterminate` of `d5 decide` (pilot-noise, `sizes` stop, no main result) and the closed schema of `decision.json`;
- R6  the writers of `pairs.json`, `nodes-manifest.json`, `hours.json` (schemas, weights, byte reproducibility);
- R7  `d5 pilot` / `d5 main` end to end on stubs: resume, markers, witnesses first, cap, contention, RAM per tree, the extreme run LAST.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pokerlm.betenc import __main__ as CLI
from pokerlm.betenc.d5 import aggregate, boards, constants as C, evaluator as EV, ledger, outputs, population as P, prereg as PR, run, trees, witness
from pokerlm.betenc.d5 import smoke
from pokerlm.distill import solver_io as S

ROOT = Path(__file__).resolve().parents[1]
D5_DATA = ROOT / "data" / "bet-encoding" / "d5"
BOARD4 = ["Ks", "7d", "2c", "9h"]
GOOD = {"recomputed": 0.40, "logged": 0.41, "accuracy": True, "unconverged": False, "amount_gap_bb": 0.0}
META = {"prereg_sha256": "a" * 64, "tag_sha": "b" * 40, "code_sha": "c" * 40, "solver_sha256": "d" * 64, "ckpt_sha256": "e" * 64}


def _group(gid, street, n_g):
    return P.Group(gid=gid, street=street, n_g=n_g, keys=tuple(("m", str(gid), i) for i in range(n_g)))


def _pop(groups, f_rue=None):
    t_r = {s: sum(g.n_g for g in groups if g.street == s) for s in P.STREETS}
    return SimpleNamespace(groups=groups, t_r=t_r, f_rue=f_rue or {"turn": 2.0, "river": 1.0}, f_joueur=1.5, n_deals=1000,
                           touched=sum(t_r.values()), decisions={})


def _res(pop, gid, cost, *, k=0, role="main", stratum=None, exploit=(GOOD, GOOD), **kw):
    g = next(g for g in pop.groups if g.gid == gid)
    out = dict(id=f"{gid}|{role}|{k}", role=role, gid=gid, street=g.street, stratum=stratum or f"certainty-{g.street}", n_g=g.n_g, identical=False,
               discarded=False, cost_floor=cost, cost_cross=2 * cost, trees=2, seconds=2.0, d_tapis=0.0, d_cote=0.0, d_mask=False,
               x2_separates=False, exploit=list(exploit), class_="c", raw_a=[["TURN", "b", 10.0]], raw_b=[["TURN", "b", 11.0]], board=BOARD4,
               tokens=["x"], nodes={"A": "a" * 64, "B": "b" * 64})
    out["class"] = out.pop("class_")
    out.update(kw)
    return out


def _witnesses(values=None):
    values = values or {"null": (0.0, 0.01, 0.02), "intermediate": (0.3, 0.4, 0.5), "strong": (0.9, 1.0, 1.1)}
    return [dict(id=f"w|{d}|{i}", role="witness", dose=d, street="turn", cost_floor=v, exploit=[GOOD, GOOD], nodes={"A": "1" * 64, "B": "2" * 64})
            for d, vs in values.items() for i, v in enumerate(vs)]


def _decide(pop, results, tmp_path, *, sizes=None, pilot=None, hours=(("main", 1.0),)):
    for role, h in hours:
        ledger.append_entry(tmp_path, role, h)
    return run.build_decision(pop, {r["id"]: r for r in results}, work=tmp_path, sizes=sizes if sizes is not None else {"mde": 1.0},
                              pilot=pilot or {"nu_pilot": 0.0}, meta=META)


def _small():
    return _pop([_group(0, "turn", 60), _group(1, "turn", 30), _group(2, "river", 10)])


# ── R1: the arithmetic of the read ───────────────────────────────────────────

def test_validity_is_per_street_on_the_accuracy_stopped_trees_only():
    """Turn: every accuracy-stopped tree has `|0.40 - 0.41| <= 0.25` and a value `<= 1`; river: one has a recomputed value of 1.2 %. A tree that
    ran to `I_MAX` (not stopped by the accuracy) never validates nor invalidates; a street with no accuracy-stopped tree is not validated.
    Mutation: `<` for `<=` at the bound, the value bound dropped, the unconverged trees counted, `seen > 0` dropped."""
    turn = {"street": "turn", "exploit": [GOOD, {**GOOD, "recomputed": 1.0, "logged": 1.2}]}
    river = {"street": "river", "exploit": [GOOD, {**GOOD, "recomputed": 1.2, "logged": 1.19}]}
    assert run.validity([turn, river]) == {"turn": True, "river": False}
    gap = {"street": "turn", "exploit": [{**GOOD, "recomputed": 0.65, "logged": 0.40}]}
    assert run.validity([gap]) == {"turn": True, "river": False}
    assert run.validity([{**gap, "exploit": [{**GOOD, "recomputed": 0.66, "logged": 0.40}]}])["turn"] is False
    capped = {"street": "turn", "exploit": [{**GOOD, "accuracy": False, "recomputed": 9.0, "logged": 1.4}]}
    assert run.validity([capped]) == {"turn": False, "river": False}
    assert run.validity([turn, capped])["turn"] is True
    assert run.scope_of({"turn": True, "river": False}) == "turn-only" and run.scope_of({"turn": False, "river": False}) is None


def test_main_results_and_strata_use_the_main_role_and_the_usable_pairs_only():
    """The pilot, the witnesses and the extreme pairs never feed the estimator; a refused or failed pair leaves its group's mean; a census
    group with no usable pair leaves with its weight (`T_r` loses its `n_g`). Mutation: the extreme pair counted, the failed pair read as 0."""
    pop = _small()
    results = {r["id"]: r for r in [_res(pop, 0, 2.0, k=0), _res(pop, 0, 4.0, k=1), _res(pop, 0, 99.0, k=2, role="extreme"),
                                    _res(pop, 0, 98.0, k=3, role="pilot"), _res(pop, 1, 0.0, k=0, discarded=True), _res(pop, 1, 0.0, k=1, failed=True),
                                    _res(pop, 2, 1.0, k=0), *_witnesses()]}
    assert sorted(r["id"] for r in run.main_results(results)) == ["0|main|0", "0|main|1", "1|main|0", "1|main|1", "2|main|0"]
    strata = run.strata_from(pop, results)
    assert strata["turn"]["certainty"] == [(60, [2.0, 4.0])] and strata["turn"]["T_r"] == 60
    assert strata["river"]["certainty"] == [(10, [1.0])] and strata["river"]["T_r"] == 10
    assert run.usable({"failed": True}) is False and run.usable({"discarded": True}) is False and run.usable({}) is True


def test_the_mass_of_a_pair_is_the_weight_of_the_estimator_and_sums_to_the_population():
    """Census group of 60 with 3 entries: 20 each, whatever their status; sampled groups: `n_g N_S / n_S`. The masses of the main read add up to
    `T_r` of the street. Mutation: `n_g / usable` (a failed pair would move its mass to its sister), the sampled factor dropped."""
    groups = [_group(i, "turn", 5) for i in range(40)] + [_group(40, "turn", 2), _group(41, "turn", 2), _group(42, "turn", 2)]
    pop = _pop(groups)
    main = [_res(pop, 0, 1.0, k=k) for k in range(3)] + [_res(pop, i, 1.0) for i in range(1, 40)]
    main[1]["failed"] = True
    main += [_res(pop, 40, 1.0, stratum="sampled-turn"), _res(pop, 41, 1.0, stratum="sampled-turn")]
    weight = run.masses(pop, main)
    assert weight["0|main|0"] == weight["0|main|1"] == weight["0|main|2"] == pytest.approx(5 / 3)
    assert weight["40|main|0"] == pytest.approx(2 * 3 / 2) and weight["1|main|0"] == 5
    assert sum(weight.values()) == pytest.approx(sum(g.n_g for g in groups[:40]) + 2 * 3)


def test_capacity_counts_the_hours_left_after_the_remaining_witnesses_with_the_margin():
    """60 s per tree, 1 h used: the 36 remaining witness trees cost 0.6 h, 4.4 h are left, `0.8 x 4.4 x 3600 / 60 / 2 = 105.6`, so 105 pairs.
    Mutation: no reserve (126), no margin (132), one tree per pair (211)."""
    assert run.capacity_pairs({"seconds_per_tree": 60.0}, 1.0) == 105
    assert run.capacity_pairs({"seconds_per_tree": 60.0}, 7.0) == 0


# ── R2: the plans ────────────────────────────────────────────────────────────

def _decision(gid, i, street, pot):
    amount = round(8.0 + 1.7 * i + (gid % 5), 2)
    name = street.upper()
    return SimpleNamespace(key=("m", str(gid), i), raw=(("PREFLOP", "r", 10.0), ("PREFLOP", "c", None), (name, "b", amount)), amount=amount, pot=pot,
                           tapis=60.0, cote=round(amount / (pot + 2 * amount), 4), can_raise=True, actor="BB" if street == "turn" else "SB", street=name,
                           context=("c", (("r_10x", "c"), ("b_10x",))))  # a collision: one token line for every member


def _world():
    """30 census groups on the turn, 10 on the river (n_g 6), 8 sampled on the turn and 12 on the river (n_g 3), pots 20-80 BB."""
    layout = [(g, "turn", 6) for g in range(30)] + [(g, "river", 6) for g in range(30, 40)] + [(g, "turn", 3) for g in range(40, 48)] \
        + [(g, "river", 3) for g in range(48, 60)]
    groups = [_group(g, s, n) for g, s, n in layout]
    pop = _pop(groups, f_rue={"turn": 1.0, "river": 0.7})
    pop.decisions = {k: _decision(g.gid, i, g.street, 20.0 + (g.gid * 7) % 60) for g in groups for i, k in enumerate(g.keys)}
    for g in groups:
        if g.n_g == 3 and g.gid % 2 == 0:  # an identical pair is possible in half of the sampled groups
            d = pop.decisions[g.keys[1]]
            pop.decisions[g.keys[1]] = SimpleNamespace(**{**vars(d), "raw": pop.decisions[g.keys[0]].raw})
    pop.f_joueur = 1.5
    return pop


def test_the_pilot_plan_takes_eight_pairs_per_cell_and_the_main_plan_excludes_the_pilot_couples():
    """Pilot: the 8 biggest census groups and the first 8 sampled groups of each street, one pair each (32 or fewer when a stratum is smaller),
    ids `gid|pilot|k`; main: every census group with `m_g >= 2` pairs, `n_S` sampled groups with one pair, the pilot couples removed, ids unique.
    Mutation: pilot couples not excluded, `m_g` floor 1, a sampled group with two pairs."""
    pop = _world()
    pilot = run.plan_pairs(pop, "pilot")
    assert {p["stratum"]: sum(1 for q in pilot if q["stratum"] == p["stratum"]) for p in pilot} == {
        "certainty-turn": 8, "certainty-river": 8, "sampled-turn": 8, "sampled-river": 8}
    couples = frozenset(frozenset((tuple(p["a"]), tuple(p["b"]))) for p in pilot)
    main = run.plan_pairs(pop, "main", m_cert={"turn": 40, "river": 40}, n_s={"turn": 6, "river": 6}, exclude=couples)
    assert len({p["id"] for p in main}) == len(main)
    assert not couples & {frozenset((tuple(p["a"]), tuple(p["b"]))) for p in main}
    per_group = {}
    for p in main:
        per_group.setdefault(p["gid"], []).append(p)
    assert all(len(v) >= 2 for gid, v in per_group.items() if v[0]["stratum"].startswith("certainty"))
    assert all(len(v) == 1 for v in per_group.values() if v[0]["stratum"].startswith("sampled"))
    assert sum(1 for v in per_group.values() if v[0]["stratum"] == "sampled-turn") == 6
    assert all(p["a"] != p["b"] for p in main) and main == run.plan_pairs(pop, "main", m_cert={"turn": 40, "river": 40}, n_s={"turn": 6, "river": 6}, exclude=couples)


def test_the_witness_plan_holds_roots_of_the_right_dose_and_replaces_a_wrong_gap():
    """12 roots per dose, ids `gid|witness|dose`, the bets of the dose (null: bet and +1 %; intermediate 0.33 / 0.50 of the pot; strong 0.33 / 1.00),
    the gap of the dose verified and no bet reaching the stack; the first 6 of 12 are the pilot's. Mutation: the gap not verified, the stack
    not checked, the dose bets swapped."""
    pop = _world()
    for dose in witness.DOSES:
        plan = run.witness_plan(pop, dose, 12)
        assert len(plan) == 12 and len({w["gid"] for w in plan}) == 12 and run.witness_plan(pop, dose, 6) == plan[:6]
        for w in plan:
            spec = trees.tree_spec(pop.decisions[tuple(w["root"])])
            assert witness.dose_of(*w["bets"]) == dose and max(w["bets"]) < spec.stack_bb - 0.5 and w["id"] == f"{w['gid']}|witness|{dose}"
            if dose == "strong":
                assert w["bets"] == [pytest.approx(0.33 * spec.pot_bb), pytest.approx(spec.pot_bb)]
            if dose == "null":
                assert w["bets"][1] == pytest.approx(witness.null_partner(spec.bet_bb))


# ── R3: the reserved roots ───────────────────────────────────────────────────

def test_the_pinned_roots_digest_is_in_the_twin_and_the_real_manifest_passes():
    twin = tomllib.loads((D5_DATA / "preregistration.toml").read_text(encoding="utf-8"))
    assert twin["boards"]["roots_classes_sha256"] == C.ROOTS_CLASSES_SHA256 and C.ROOTS_CLASSES_SHA256.startswith("4929af78")
    manifest = json.loads(run.ROOTS_MANIFEST.read_text(encoding="utf-8"))
    assert len(run.verified_roots(manifest)) == 29


def test_a_manifest_other_than_the_pinned_one_stops_before_any_tree(tmp_path):
    """The claimed digest changed, the classes changed under the right digest, a class dropped: `RootsManifestStop` from `Context`, before a
    tree. Mutation: the check removed, only the claimed digest compared."""
    good = json.loads(run.ROOTS_MANIFEST.read_text(encoding="utf-8"))
    for name, bad in (("claim", {**good, "classes_sha256": "0" * 64}), ("classes", {**good, "classes": good["classes"][:-1]}),
                      ("order", {**good, "classes": list(reversed(good["classes"]))})):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(run.RootsManifestStop):
            run.Context(_small(), tmp_path, "b", "r", "c", 1, 10, manifest_path=path)
    assert run.Context(_small(), tmp_path, "b", "r", "c", 1, 10).eligible


# ── R4: a census group with one usable pair ──────────────────────────────────

def _stratum(groups, T=100):
    return {"certainty": groups, "sampled": [], "N_S": 0, "T_r": T}


def test_a_single_pair_census_group_gets_a_borrowed_unclipped_variance():
    """Group A has one usable pair (cost 4), group B has four (0, 2, 6, 8): without the rule the replicates of A are all 4 (no variance); with it
    the replicates vary by the pooled deviations of B (scaled by sqrt(4 / 3), so +-4.62 and +-2.31), are NOT clipped (a replicate of A may fall
    to -0.62 or rise to 8.62, outside [0, 8]) and keep their centre at the observed cost. Mutation: the single group resampled alone (zero
    variance), the imputation clipped to `[0, c_max]` again, the deviations not scaled."""
    strata = {"turn": _stratum([(50, [4.0]), (50, [0.0, 2.0, 6.0, 8.0])])}
    draws = aggregate.bootstrap_K(strata, {"turn": 1.0}, n_boot=20000)
    alone = aggregate.bootstrap_K({"turn": _stratum([(50, [4.0])])}, {"turn": 1.0}, n_boot=2000)
    assert float(np.std(alone)) == 0.0
    only_b = aggregate.bootstrap_K({"turn": _stratum([(50, [0.0, 2.0, 6.0, 8.0])])}, {"turn": 1.0}, n_boot=20000)
    assert float(np.std(draws)) > float(np.std(only_b)) * 1.2
    # K = (A + mean of 3 draws of B) / 2, B in [0, 8]: only an unclipped A (-0.62 / 8.62) takes K below -0.2 or above 8.2
    assert float(np.min(draws)) < -0.2 and float(np.max(draws)) > 8.2
    assert float(np.mean(draws)) == pytest.approx(4.0, abs=0.15)
    pool = aggregate.pooled_deviations([(50, [0.0, 2.0, 6.0, 8.0])])
    assert sorted(float(x) for x in pool) == pytest.approx([-4.6188, -2.3094, 2.3094, 4.6188], abs=1e-4)
    assert float(np.mean(pool ** 2)) == pytest.approx(40.0 / 3.0)


def test_the_pool_falls_back_to_the_other_street_and_an_unimputable_group_is_named():
    one = {"turn": _stratum([(50, [4.0])]), "river": _stratum([(50, [0.0, 2.0])])}
    assert aggregate.unimputable(one) is False and float(np.std(aggregate.bootstrap_K(one, {"turn": 1.0, "river": 1.0}, n_boot=2000))) > 0.0
    nothing = {"turn": _stratum([(50, [4.0])]), "river": _stratum([(50, [3.0])])}
    assert aggregate.unimputable(nothing) is True
    assert aggregate.unimputable({"turn": _stratum([(50, [4.0, 5.0])])}) is False


def test_the_rule_is_written_in_the_twin_and_in_the_prose():
    twin = tomllib.loads((D5_DATA / "preregistration.toml").read_text(encoding="utf-8"))
    rule = twin["estimator"]["single_pair_imputation"]
    for word in ("EXACTLY ONE usable pair", "POOLED within-group variance", "sqrt(m / (m - 1))", "[0, c_max]", "null"):
        assert word in rule
    assert "single usable pair" in (D5_DATA / "PRE-REGISTERED.md").read_text(encoding="utf-8")


# ── R5: the path indeterminate and the closed schema ─────────────────────────

def test_a_pilot_that_stopped_gives_an_indeterminate_decision_through_decide_not_an_exception(tmp_path):
    """`pilot.json` with `stop`, no `sizes.toml`, no main result: `decision.json` is built by `decide_d5`, validated, `K` null with its cause, the
    causes `missing-input` and `pilot-noise`, `stop = pilot-noise`. Mutation: `K = 0` from an empty read (`no-go` reachable), the `stop` flag
    ignored, an exception."""
    pop = _small()
    results = {r["id"]: r for r in [_res(pop, 0, 0.1, role="pilot"), *_witnesses()]}
    doc = run.build_decision(pop, results, work=tmp_path, sizes=None, pilot={"nu_pilot": 9.0, "stop": True}, meta=META)
    PR.validate_decision(doc)
    assert doc["verdict"] == "indeterminate" and doc["stop"] == "pilot-noise" and doc["causes"][:1] == ["missing-input"] and "pilot-noise" in doc["causes"]
    assert doc["K_floor"] == {"point": None, "ci": None} and "no usable main pair" in doc["nonfinite"]["K_floor"]
    json.dumps(doc, allow_nan=False)


def test_a_sizing_stop_is_the_cause_mde_and_never_a_verdict_on_a_zero_k(tmp_path):
    """`sizes.toml` says `stop` and the main read never ran: `mde` and `missing-input` in the fixed order. With a full main read the same stop is the
    only cause. Mutation: `mde_stop` ignored, the stop read as a number."""
    pop = _small()
    pilot_only = [_res(pop, 0, 0.1, role="pilot"), *_witnesses()]
    doc = run.build_decision(pop, {r["id"]: r for r in pilot_only}, work=tmp_path, sizes={"stop": True}, pilot={"nu_pilot": 0.0}, meta=META)
    PR.validate_decision(doc)
    assert doc["stop"] == "sizes" and doc["causes"] == ["missing-input", "mde"] and doc["verdict"] == "indeterminate"
    full = [_res(pop, g, 1.0, k=k) for g in (0, 1, 2) for k in (0, 1)] + _witnesses()
    again = _decide(pop, full, tmp_path / "x", sizes={"stop": True})
    assert again["causes"] == ["mde"] and again["verdict"] == "indeterminate" and again["K_floor"]["point"] is not None


def test_a_street_with_no_usable_pair_has_no_k_and_nothing_non_finite_is_written(tmp_path):
    """The river has only refused pairs: no `K` rather than a river cost of 0; a dose with no witness gives a null `nu` / medians with their cause, never
    a NaN. Mutation: the empty street read as a zero cost, a NaN written."""
    pop = _small()
    results = [_res(pop, 0, 5.0, k=0), _res(pop, 0, 5.0, k=1), _res(pop, 1, 5.0, k=0), _res(pop, 1, 5.0, k=1),
               _res(pop, 2, 0.0, k=0, discarded=True), _res(pop, 2, 0.0, k=1, discarded=True), *[w for w in _witnesses() if w["dose"] != "null"]]
    doc = _decide(pop, results, tmp_path)
    PR.validate_decision(doc)
    assert doc["K_floor"]["point"] is None and doc["verdict"] == "indeterminate"
    assert doc["nu"] is None and doc["witnesses"]["nu_ci"] == [None, None] and doc["witnesses"]["medians"][0] is None
    assert {"nu", "witnesses.nu_ci", "witnesses.medians", "K_floor"} <= set(doc["nonfinite"])
    json.dumps(doc, allow_nan=False)


def test_the_decision_schema_accepts_a_null_only_with_its_cause_and_refuses_a_nan():
    mod = _load_prereg_judge()
    PR.validate_decision(mod.DECISION)
    nulled = {**mod.DECISION, "nu": None}
    with pytest.raises(ValueError):
        PR.validate_decision(nulled)
    PR.validate_decision({**nulled, "nonfinite": {"nu": "no usable null witness"}})
    with pytest.raises(ValueError):
        PR.validate_decision({**mod.DECISION, "nu": float("nan")})
    with pytest.raises(ValueError):
        PR.validate_decision({**mod.DECISION, "K_floor": {"point": None, "ci": None}})
    PR.validate_decision({**mod.DECISION, "K_floor": {"point": None, "ci": None}, "nonfinite": {"K_floor": "no main read"}, "stop": "sizes"})
    with pytest.raises(ValueError):
        PR.validate_decision({**mod.DECISION, "stop": "whatever"})


def _load_prereg_judge():
    import importlib.util

    spec = importlib.util.spec_from_file_location("prereg_judge_run", ROOT / "tests" / "test_betenc_d5_prereg.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_full_decision_is_valid_and_carries_the_new_descriptive_keys(tmp_path):
    pop = _small()
    results = [_res(pop, g, 1.0, k=k) for g in (0, 1, 2) for k in (0, 1)] + _witnesses()
    doc = _decide(pop, results, tmp_path)
    PR.validate_decision(doc)
    assert doc["evaluator_valid_by_street"] == {"turn": True, "river": True} and doc["stop"] is None and doc["nonfinite"] == {}
    assert doc["extreme"]["status"] == "not-run" and doc["witnesses"]["medians"] == [pytest.approx(0.01), pytest.approx(0.4), pytest.approx(1.0)]


# ── R6: the writers ──────────────────────────────────────────────────────────

def test_the_writers_round_trip_through_the_schemas_and_are_reproducible(tmp_path):
    """Every entry of `pairs.json` passes `validate_pair`; the weights are the masses (0 for an extreme pair); a failed or refused pair has its status
    and null costs; the manifest keys every tree `<id>|A` / `|B` (witnesses included); `hours.json` leaves the extreme hours out of the verdict hours;
    a second rendering is identical to the byte. Mutation: unsorted pairs, a NaN written, the extreme pair weighted, the witnesses missing from the manifest."""
    pop = _small()
    failed = {k: v for k, v in _res(pop, 1, 0.0, k=1, failed=True, failure="timeout").items() if k not in ("cost_floor", "cost_cross", "nodes")}
    results = {r["id"]: r for r in [_res(pop, 0, 2.0, k=1), _res(pop, 0, 4.0, k=0), failed, _res(pop, 1, 0.0, k=0, discarded=True),
                                    _res(pop, 2, 1.0, k=0), _res(pop, 0, 9.0, k=0, role="extreme", stratum="extreme-turn"), *_witnesses()]}
    ledger.append_entry(tmp_path, "main", 1.5)
    ledger.append_entry(tmp_path, "extreme", 0.5)
    text = outputs.render_all(pop, results, tmp_path)
    assert text == outputs.render_all(pop, dict(reversed(list(results.items()))), tmp_path)
    pairs = json.loads(text["pairs.json"])["pairs"]
    assert [p["id"] for p in pairs] == sorted(p["id"] for p in pairs) and len(pairs) == 6
    by_id = {p["id"]: p for p in pairs}
    assert by_id["0|main|0"]["weight"] == pytest.approx(30.0) and by_id["2|main|0"]["weight"] == 10.0 and by_id["0|extreme|0"]["weight"] == 0.0
    assert by_id["1|main|1"]["status"] == "failed" and by_id["1|main|1"]["cost_floor"] is None and by_id["1|main|0"]["status"] == "discarded"
    assert by_id["0|main|0"]["status"] == "ok" and by_id["0|main|0"]["cost_floor"] == 4.0
    assert by_id["0|main|0"]["stratum"] == "certainty-turn" and by_id["0|extreme|0"]["stratum"] == "extreme-turn"
    nodes = json.loads(text["nodes-manifest.json"])["nodes"]
    assert "0|main|0|A" in nodes and "w|null|0|B" in nodes and "1|main|1|A" not in nodes
    hours = json.loads(text["hours.json"])
    assert hours["total"] == 2.0 and hours["verdict_hours"] == 1.5 and hours["by_role"] == {"extreme": 0.5, "main": 1.5} and hours["cap"] == 6.0
    out = tmp_path / "out"
    assert outputs.write_all(pop, results, tmp_path, out) == list(outputs.FILES) and outputs.check_all(pop, results, tmp_path, out) == []
    (out / "pairs.json").write_text("{}\n", encoding="utf-8")
    assert outputs.check_all(pop, results, tmp_path, out) == ["pairs.json"]


def test_the_pair_schema_keeps_its_closed_keys_with_the_new_optional_ones():
    mod = _load_prereg_judge()
    PR.validate_pair({**mod.PAIR, "id": "3|main|0", "role": "main", "status": "ok", "cost_floor": 0.2, "cost_cross": 0.4})
    PR.validate_pair({**mod.PAIR, "status": "failed", "cost_floor": None, "cost_cross": None})
    for bad in ({"status": "lost"}, {"role": "pilot"}, {"cost_floor": None}, {"surprise": 1}, {"cost_floor": float("nan")}):
        with pytest.raises(ValueError):
            PR.validate_pair({**mod.PAIR, **bad})


# ── R7: the commands, end to end on stubs ────────────────────────────────────

ACTIONS = ["FOLD", "CALL", "RAISE 6674.000000"]


class StubContext(run.Context):
    """The real `Context` (so the roots check runs) with the boards, the ranges and the solve replaced: the real `trees.solve_tree` runs on a fake solver."""

    instances: list = []
    free = 99.0

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        StubContext.instances.append(self)

    def board(self, pair_id, street):
        return "cls", BOARD4 + (["Tc"] if street == "river" else [])

    def ranges_of(self, decision, board):
        return {"ip": {"AdAc": 1.0}, "oop": {"KhQh": 1.0}}

    def tree(self, spec, board, rng, tree_id, role):
        return trees.solve_tree(spec, board, rng, tree_id=tree_id, role=role, work=self.work, binary="b", resources="r", threads=self.threads,
                                nice=self.nice, timeout_s=1.0, free_gb=lambda: StubContext.free)


@pytest.fixture
def stubs(monkeypatch, tmp_path):
    calls = []
    world = _world()

    def fake_run(binary, resources, scratch, config, *, nice, timeout_s):
        scratch.mkdir(parents=True, exist_ok=True)
        path = scratch / "dump.json"
        path.write_text("{}")
        calls.append(config)
        return smoke.SolverRun(seconds=36.0, rss_kb=1, exit_status=0, timed_out=False, dump=path, log_text='{"iteration": 60, "exploitibility": 0.4}\n',
                               solver_log_bytes=0)

    def fake_nodes(dump, **kw):
        bet = kw["bet_bb"]
        q = {"FOLD": {"AdAc": 0.0}, "CALL": {"AdAc": 1.0}, "RAISE 6674.000000": {"AdAc": 0.5 * (bet - 10.0)}}
        return [EV.NodeRecord(actions=list(ACTIONS), w={"AdAc": 1.0}, Q=q, strategy={"AdAc": [0.0, 1.0, 0.0]})]

    monkeypatch.setattr(trees.smoke, "run_solver", fake_run)
    monkeypatch.setattr(trees.solver_io, "read_dump", lambda path: {})
    monkeypatch.setattr(trees.cfg, "amount_gap_bb", lambda dump, bet: 0.0)
    monkeypatch.setattr(trees.cfg, "responder_allin_count", lambda dump, bet, stack: 1)
    monkeypatch.setattr(trees.evaluator, "evaluate_nodes", fake_nodes)
    monkeypatch.setattr(trees.evaluator, "exploitability_pct", lambda dump, **kw: 0.3)
    monkeypatch.setattr(P, "build_population", lambda rows: world)
    monkeypatch.setattr(smoke, "check_binary", lambda binary: "sha")
    monkeypatch.setattr(run, "Context", StubContext)
    monkeypatch.setattr(run.ranges, "line_tokens", lambda d: list(d.context[1][0]) + list(d.context[1][1]))
    monkeypatch.setattr(run.ranges, "legal_line", lambda tokens, board: True)
    monkeypatch.setattr(ledger, "running_contention", lambda: [])
    StubContext.instances, StubContext.free = [], 99.0
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "val.jsonl").write_text("", encoding="utf-8")
    work = tmp_path / "work"
    base = ["--work", str(work), "--corpus", str(corpus), "--solver", "solver", "--ckpt", "ckpt", "--threads", "4"]
    sizes = tmp_path / "sizes.toml"
    run.write_sizes(sizes, {"M_cert": {"turn": 40, "river": 40}, "n_S": {"turn": 6, "river": 6}, "pairs": 50, "se": 0.1, "mde": 0.3}, 200)
    return SimpleNamespace(work=work, base=base, calls=calls, sizes=sizes, out=tmp_path / "out", tmp=tmp_path, world=world)


def _lines(work):
    return [json.loads(line) for line in (work / "results.jsonl").read_text(encoding="utf-8").splitlines()]


def test_the_pilot_runs_resumes_and_marks_done(stubs):
    """`d5 pilot` on stubs: 32 pair lines and 18 witness lines, `pilot.json` and `pilot.DONE`; a second run solves nothing and writes nothing.
    Mutation: no resume (the second run duplicates), no marker."""
    assert CLI.main(["d5", "pilot", *stubs.base]) == 0
    first = _lines(stubs.work)
    assert len(first) == 32 + 18 and (stubs.work / "pilot.DONE").is_file()
    pilot = json.loads((stubs.work / "pilot.json").read_text(encoding="utf-8"))
    assert pilot["stop"] is False and pilot["seconds_per_tree"] > 0 and len({r["id"] for r in first}) == len(first)
    n_calls = len(stubs.calls)
    assert CLI.main(["d5", "pilot", *stubs.base]) == 0 and len(_lines(stubs.work)) == len(first) and len(stubs.calls) == n_calls
    assert [r["id"] for r in _lines(stubs.work)] == [r["id"] for r in first]


def test_main_plays_the_witnesses_before_the_main_read_then_the_extreme_pairs_last_and_writes_the_documents(stubs, capsys):
    """After the pilot, `d5 main`: the 18 remaining witnesses FIRST, then the main pairs, then the 12 extreme pairs (role `extreme`, 24 trees at
    most); `main.DONE`, `extreme.json`, the three documents written and reproducible (`report --check`). Mutation: witnesses after the main read,
    extreme before the main read, extreme in the verdict, a document not written."""
    assert CLI.main(["d5", "pilot", *stubs.base]) == 0
    before = len(_lines(stubs.work))
    assert CLI.main(["d5", "main", *stubs.base, "--sizes", str(stubs.sizes), "--out-dir", str(stubs.out)]) == 0
    new = _lines(stubs.work)[before:]
    roles = [r["role"] for r in new]
    assert roles.count("witness") == 18 and roles.count("extreme") == C.EXTREME_GROUPS
    assert max(i for i, r in enumerate(roles) if r == "witness") < min(i for i, r in enumerate(roles) if r == "main")
    assert max(i for i, r in enumerate(roles) if r == "main") < min(i for i, r in enumerate(roles) if r == "extreme")
    assert (stubs.work / "main.DONE").read_text(encoding="utf-8").strip() == "done"
    assert json.loads((stubs.work / "extreme.json").read_text(encoding="utf-8"))["status"] == "played"
    pairs = json.loads((stubs.out / "pairs.json").read_text(encoding="utf-8"))["pairs"]
    assert {p["role"] for p in pairs} == {"main", "extreme"} and all(p["weight"] == 0.0 for p in pairs if p["role"] == "extreme")
    assert json.loads((stubs.out / "hours.json").read_text(encoding="utf-8"))["by_role"].keys() >= {"pilot", "witness", "main", "extreme"}
    assert len(json.loads((stubs.out / "nodes-manifest.json").read_text(encoding="utf-8"))["nodes"]) == sum(2 for r in _lines(stubs.work) if r.get("nodes"))
    n_calls = len(stubs.calls)
    assert CLI.main(["d5", "main", *stubs.base, "--sizes", str(stubs.sizes), "--out-dir", str(stubs.out)]) == 0 and len(stubs.calls) == n_calls
    meta = stubs.tmp / "meta.json"
    meta.write_text(json.dumps(META), encoding="utf-8")
    decision = stubs.tmp / "decision.json"
    assert CLI.main(["d5", "decide", *stubs.base, "--sizes", str(stubs.sizes), "--meta", str(meta), "--out", str(decision)]) == 0
    doc = json.loads(decision.read_text(encoding="utf-8"))
    PR.validate_decision(doc)
    assert doc["extreme"]["status"] == "played" and doc["extreme"]["pairs"] == C.EXTREME_GROUPS and doc["hours"] < ledger.hours_total(ledger.read_ledger(stubs.work))
    assert CLI.main(["d5", "report", *stubs.base, "--decision", str(decision), "--check"]) == 0 and "identical" in capsys.readouterr().out
    (stubs.tmp / "pairs.json").write_text("{}\n", encoding="utf-8")
    assert CLI.main(["d5", "report", *stubs.base, "--decision", str(decision), "--check"]) == 8


def test_the_extreme_run_is_skipped_when_the_projected_hours_exceed_the_cap_and_is_never_in_the_verdict(stubs):
    """Used 5.8 h, 24 trees at 36 s would cost 0.24 h: projected 6.04 > 6, skipped and said; 5.7 h projects 5.94 and plays. Mutation: `>=`, the
    projection ignoring the pairs left, the skip not written."""
    ctx = StubContext(stubs.world, stubs.work, "b", "r", "c", 4, 10)
    stubs.work.mkdir(parents=True, exist_ok=True)
    done = {"id": "0|main|0", "role": "main", "trees": 2, "seconds": 72.0}
    (stubs.work / "results.jsonl").write_text(json.dumps(done) + "\n", encoding="utf-8")
    ledger.append_entry(stubs.work, "main", 5.8)
    status = run.extreme_step(ctx)
    assert status["status"] == "skipped" and status["projected_hours"] == pytest.approx(5.8 + 24 * 36 / 3600) and "cap" in status["reason"]
    assert not stubs.calls and json.loads((stubs.work / "extreme.json").read_text(encoding="utf-8"))["status"] == "skipped"
    ledger.append_entry(stubs.work, "main", -0.1)
    assert run.extreme_step(ctx)["status"] == "played" and len([r for r in _lines(stubs.work) if r["role"] == "extreme"]) == C.EXTREME_GROUPS


def test_the_cap_stops_the_main_read_with_a_marker_and_skips_the_extreme_run(stubs):
    assert CLI.main(["d5", "pilot", *stubs.base]) == 0
    ledger.append_entry(stubs.work, "main", 6.0)
    assert CLI.main(["d5", "main", *stubs.base, "--sizes", str(stubs.sizes), "--out-dir", str(stubs.out)]) == 7
    assert (stubs.work / "main.DONE").read_text(encoding="utf-8").strip() == "cap" and not (stubs.work / "extreme.json").exists()
    assert not [r for r in _lines(stubs.work) if r["role"] in ("main", "witness", "extreme")] and (stubs.out / "hours.json").is_file()


def test_more_than_four_threads_are_refused_while_a_distillation_runs(stubs, monkeypatch):
    """Under contention (a `python -m pokerlm.distill` line) `--threads 10` is refused, exit 2, before the population or any tree; `--threads 4`
    passes. Mutation: the guard dropped from `_context`, 10 allowed."""
    monkeypatch.setattr(ledger, "running_contention", lambda: ["4242 python -m pokerlm.distill generate"])
    wide = [*stubs.base[:-1], "10"]
    assert CLI.main(["d5", "pilot", *wide]) == 2 and not stubs.work.exists() and not stubs.calls
    assert CLI.main(["d5", "pilot", *stubs.base]) == 0
    ctx = StubContext(stubs.world, stubs.work, "b", "r", "c", 10, 10)
    with pytest.raises(RuntimeError, match="a distillation runs"):
        run.execute(ctx, [{"id": "z", "gid": 0}], "main", lambda c, i, r: {"id": "z"})


def test_the_ram_is_checked_before_every_tree_and_a_low_ram_writes_nothing(stubs):
    """The `free` method of `StubContext` under 12 GB: the first tree raises `RamLow` (the run stops, nothing is written, no hours booked). Mutation: the RAM check
    only once per run."""
    StubContext.free = 5.0
    with pytest.raises(ledger.RamLow):
        CLI.main(["d5", "pilot", *stubs.base])
    assert not (stubs.work / "results.jsonl").exists() and not stubs.calls


def test_decide_on_a_stopped_pilot_writes_an_indeterminate_decision_and_main_refuses(stubs):
    """The pilot stopped (noise): `d5 main` refuses (exit 2), `d5 decide` needs no `sizes.toml` and writes the validated `indeterminate`; `d5 report`
    prints the nulls. A pilot that did not stop but has no `sizes.toml`: `decide` refuses. Mutation: an exception in `decide`, `main` running."""
    assert CLI.main(["d5", "pilot", *stubs.base]) == 0
    pilot = json.loads((stubs.work / "pilot.json").read_text(encoding="utf-8"))
    meta = stubs.tmp / "meta.json"
    meta.write_text(json.dumps(META), encoding="utf-8")
    decision = stubs.tmp / "decision.json"
    missing = [*stubs.base, "--sizes", str(stubs.tmp / "absent.toml"), "--meta", str(meta), "--out", str(decision)]
    assert CLI.main(["d5", "decide", *missing]) == 2 and not decision.exists()
    (stubs.work / "pilot.json").write_text(json.dumps({**pilot, "stop": True, "nu_pilot": 9.0}), encoding="utf-8")
    assert CLI.main(["d5", "main", *stubs.base, "--sizes", str(stubs.sizes)]) == 2
    assert CLI.main(["d5", "decide", *missing]) == 0
    doc = json.loads(decision.read_text(encoding="utf-8"))
    PR.validate_decision(doc)
    assert doc["verdict"] == "indeterminate" and doc["stop"] == "pilot-noise" and {"missing-input", "pilot-noise"} <= set(doc["causes"])
    stubs.sizes.write_text('cap_pairs = 3\nstop = "indeterminate"\n', encoding="utf-8")
    (stubs.work / "pilot.json").write_text(json.dumps({**pilot, "stop": False}), encoding="utf-8")
    assert CLI.main(["d5", "decide", *stubs.base, "--sizes", str(stubs.sizes), "--meta", str(meta), "--out", str(decision)]) == 0
    assert json.loads(decision.read_text(encoding="utf-8"))["stop"] == "sizes" and "mde" in json.loads(decision.read_text(encoding="utf-8"))["causes"]


def test_a_tampered_roots_manifest_stops_the_command_before_any_tree(stubs, monkeypatch, tmp_path):
    bad = json.loads(run.ROOTS_MANIFEST.read_text(encoding="utf-8"))
    bad["classes_sha256"] = "f" * 64
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    monkeypatch.setattr(run, "ROOTS_MANIFEST", path)
    assert CLI.main(["d5", "pilot", *stubs.base]) == 4 and not stubs.calls and not (stubs.work / "results.jsonl").exists()
