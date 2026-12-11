"""Judge of `run.pilot_report` (session 4.A): the numeric summaries of the pilot, from synthetic results (no tree, no solver).

The report applies the written rules and changes none. Mutations it must catch (proved on a copy of the tree, never in place):
the trees that ran to `I_MAX` counted as validated trees; the gap of the validation read on the wrong side of the bound; the time per
tree of a street averaged over the wrong trees; `nu x f_joueur` compared with `tau` instead of `tau / 4`; the extreme or main results read.
"""

from __future__ import annotations

from types import SimpleNamespace

from pokerlm.betenc.d5 import constants as C, population as P, run

GOOD = {"recomputed": 0.40, "logged": 0.41, "accuracy": True, "unconverged": False, "amount_gap_bb": 0.0}
CAPPED = {"recomputed": 0.9, "logged": 1.4, "accuracy": False, "unconverged": True, "amount_gap_bb": 0.01}


def _pop():
    groups = [P.Group(gid=0, street="turn", n_g=4, keys=tuple(("m", "0", i) for i in range(4))),
              P.Group(gid=1, street="river", n_g=3, keys=tuple(("m", "1", i) for i in range(3)))]
    return SimpleNamespace(groups=groups, t_r={"turn": 4, "river": 3}, f_rue={"turn": 1.0, "river": 0.65}, f_joueur=1.65, n_deals=100, touched=7, decisions={})


def _pair(gid, street, cost, seconds, exploit=(GOOD, GOOD), role="pilot", identical=False):
    out = {"id": f"{gid}|{role}|0", "role": role, "gid": gid, "street": street, "stratum": f"certainty-{street}", "n_g": 4, "identical": identical,
           "cost_floor": cost, "cost_cross": 2 * cost}
    if not identical:
        out.update(trees=2, seconds=seconds, exploit=list(exploit))
    else:
        out["trees"] = 0
    return out


def _witness(dose, street, cost, seconds):
    return {"id": f"w|{dose}|{street}|{cost}", "role": "pilot", "dose": dose, "street": street, "cost_floor": cost, "seconds": seconds,
            "exploit": [GOOD, GOOD]}


def _results(items):
    return {r["id"]: r for r in items}


def test_validation_is_per_street_and_keeps_the_i_max_trees_apart():
    """Turn: two accuracy-stopped trees plus one that ran to `I_MAX` (reported apart, never in the gap nor the value); river: all validated.
    Mutation: the `I_MAX` tree counted in the max gap (1.4 - 0.9) or in `stopped_by_accuracy`."""
    pop = _pop()
    results = _results([_pair(0, "turn", 0.1, 20.0, exploit=(GOOD, CAPPED)), _witness("null", "turn", 0.001, 10.0), _pair(1, "river", 0.0, 6.0)])
    doc = run.pilot_report(pop, results, 0.5)["evaluator-validation"]
    turn, river = doc["streets"]["turn"], doc["streets"]["river"]
    assert (turn["trees"], turn["stopped_by_accuracy"], turn["stopped_at_i_max"]) == (4, 3, 1)
    assert turn["i_max_share"] == 0.25 and turn["i_max_trees"] == [{"recomputed": 0.9, "logged": 1.4}]
    assert turn["max_gap_pct_of_pot"] == 0.01 and turn["max_value_pct_of_pot"] == 0.4
    assert turn["valid"] is True and river["valid"] is True and doc["scope"] == "turn+river"


def test_a_street_with_a_gap_over_the_bound_reduces_the_scope():
    """River gap 0.30 > 0.25: the river is not validated, the scope falls to `turn-only`; no street validated: `None` (the stop path)."""
    pop = _pop()
    bad = {**GOOD, "recomputed": 0.40, "logged": 0.70}
    results = _results([_pair(0, "turn", 0.1, 20.0), _pair(1, "river", 0.0, 6.0, exploit=(GOOD, bad))])
    doc = run.pilot_report(pop, results, 0.1)["evaluator-validation"]
    assert doc["streets"]["river"]["valid"] is False and doc["scope"] == "turn-only"
    only_bad = _results([_pair(0, "turn", 0.1, 20.0, exploit=(bad, bad)), _pair(1, "river", 0.0, 6.0, exploit=(bad, bad))])
    assert run.pilot_report(pop, only_bad, 0.1)["evaluator-validation"]["scope"] is None


def test_report_times_noise_and_ignores_other_roles():
    """Time per tree: pairs by `seconds / trees`, witnesses by `seconds / 2`, per street; `nu x f_joueur` against `tau / 4` (1.25), never `tau`.
    The main and the extreme results are not read. Mutation: `tau` instead of `tau / 4` (stop would be False at 1.8 BB/100), the main role read."""
    pop = _pop()
    results = _results([_pair(0, "turn", 0.1, 20.0), _witness("null", "turn", 1.0, 10.0), _witness("null", "river", 1.0, 4.0), _witness("strong", "river", 0.05, 6.0),
                        _pair(1, "river", 0.0, 6.0), _pair(0, "turn", 9.0, 999.0, role="main"), _pair(0, "turn", 9.0, 999.0, role="extreme"), ])
    doc = run.pilot_report(pop, results, 0.25)["pilot-report"]
    assert doc["items"] == 5 and doc["pairs"] == 2 and doc["witnesses"] == 3 and doc["trees"] == 10
    assert doc["seconds_per_tree"]["by_street_pairs_and_witnesses"]["turn"]["mean"] == 7.5      # (10 + 5) / 2
    assert doc["seconds_per_tree"]["by_street_pairs_and_witnesses"]["river"]["mean"] == 2.667   # (2 + 3 + 3) / 3
    noise = doc["noise"]
    assert noise["nu_pilot_bb"] == 1.0 and abs(noise["nu_times_f_joueur_bb_per_100"] - 1.65) < 1e-12
    assert noise["bound_tau_over_4_bb_per_100"] == C.TAU / 4 and noise["pilot_stop"] is True
    assert doc["witness_costs_bb"]["strong"] == [0.05] and doc["raw_bet"]["ok"] is True and doc["hours"] == 0.25


def test_sizes_projection_is_descriptive_and_read_back_unchanged(tmp_path):
    """36 remaining witness trees + 2 x expected main pairs at the measured time per tree, then the 25 % margin (x 1.25) on the reading; `read_sizes`
    still returns the same plan with or without the projection. Mutation: the margin applied to the hours already used, the witness trees dropped."""
    chosen = {"M_cert": {"turn": 40, "river": 40}, "n_S": {"turn": 10, "river": 10}, "pairs": 54.0, "se": 0.1, "mde": 0.3}
    proj = run.sizes_projection({"seconds_per_tree": 36.0}, 0.5, chosen)
    assert proj["witness_trees_left"] == 36 and proj["main_trees_expected"] == 108.0
    assert abs(proj["projected_hours"] - (0.5 + 144 * 36.0 / 3600.0)) < 1e-12
    assert abs(proj["projected_hours_with_margin"] - (0.5 + 144 * 36.0 / 3600.0 * 1.25)) < 1e-12
    assert run.sizes_projection({"seconds_per_tree": None}, 0.5, chosen) is None
    with_proj, without = tmp_path / "a.toml", tmp_path / "b.toml"
    run.write_sizes(with_proj, chosen, 800, proj)
    run.write_sizes(without, chosen, 800)
    assert run.read_sizes(with_proj) == run.read_sizes(without) == {"m_cert": {"turn": 40, "river": 40}, "n_s": {"turn": 10, "river": 10}, "mde": 0.3}
    assert "projected_hours_with_margin" in with_proj.read_text(encoding="utf-8") and "projected" not in without.read_text(encoding="utf-8")
