"""Tests of the development diagnostics (`pokerlm.benchhu.diag`) and three supplements to the judges of phase 1.

The supplements are written because a mutation proof showed that the corresponding judge cannot tell the mutant from the
code (the judges themselves are not modified): the excess over a refined base that is POSITIVE (BJ6), a logged net that
disagrees with the replayed one (BJ4), the in-place modification of the inputs of the decision (BJ7).
"""

from __future__ import annotations

import copy

import pytest

from pokerlm.benchhu import collide, decide, diag, lots, replay
from pokerlm.lang.tokenizer import preprocess
from pokerlm.league import bench
from pokerlm.league.agents import RandomLegalAgent
from pokerlm.league.match import play_duplicate


# ── who bears the loss: the state of the game decides, never the token ───────

def test_classify_words_decides_the_actor_by_the_state_of_the_game():
    """Mutation caught: an actor read from the token (`c` is a call by the small blind and a check by the big blind, `x`
    a check by either), a street that does not reset the actor (the big blind opens every street after the flop)."""
    text = "[NLH] [CASH] [200BB] [HU] [HERO] BB 3h Ad [PREFLOP] c r 3 x c [FLOP] 5c 9c Kd b 3 x f [SHOWDOWN] [WIN]"
    words = preprocess(text).split()
    labels = diag.classify_words(words, "BB")
    classes = [(w, street, cls) for w, (street, cls) in zip(words, labels) if cls != "other"]
    assert classes == [
        ("c", "preflop", "adversary"), ("r_3x", "preflop", "hero"), ("c", "preflop", "adversary"),
        ("b_3x", "flop", "hero"), ("f", "flop", "adversary"),
    ]
    as_small_blind = [cls for _, (_, cls) in zip(words, diag.classify_words(words, "SB")) if cls != "other"]
    assert as_small_blind == ["hero", "adversary", "hero", "adversary", "hero"]


def test_classify_words_puts_cards_tags_and_results_in_other_and_the_header_apart():
    """Mutation caught: a card or a street tag counted as an action, a header counted as a street."""
    words = preprocess("[NLH] [CASH] [200BB] [HU] [HERO] SB Qc 7d [PREFLOP] c c [FLOP] 5c 9c Kd x x [SHOWDOWN] [LOSE]").split()
    labels = diag.classify_words(words, "SB")
    assert {street for street, _ in labels[:8]} == {"header"}
    assert all(cls == "other" for (_, cls), w in zip(labels, words) if w.startswith("[") or w in ("5c", "9c", "Kd", "Qc", "7d"))
    assert [street for street, cls in labels if cls == "hero"] == ["preflop", "flop"]


# ── the grid of the rounding criterion ───────────────────────────────────────

def test_grid_rounding_error_is_deterministic_and_exact_on_a_small_case():
    """Mutation caught: an error divided by the grid value instead of the amount, a nearest value chosen by the
    absolute distance, a draw. Amounts 50, 100, 200 on the grid {100}: errors 1.0, 0.0, 0.5."""
    errors = diag.grid_rounding_errors([100.0], amounts=3, low=50.0, high=200.0)
    assert errors.tolist() == pytest.approx([1.0, 0.0, 0.5])
    again = diag.grid_rounding_errors([100.0], amounts=3, low=50.0, high=200.0)
    assert errors.tolist() == again.tolist()


def test_the_log_uniform_grid_has_the_written_size_and_ends():
    grid = diag.log_uniform_grid()
    assert len(grid) == 16 and grid[0] == pytest.approx(2.0) and grid[-1] == pytest.approx(200.0)
    ratios = [b / a for a, b in zip(grid, grid[1:])]
    assert max(ratios) == pytest.approx(min(ratios))


# ── the situations of D4 ─────────────────────────────────────────────────────

def test_the_situations_of_d4():
    """Mutation caught: a situation read on the response, a first-raise condition dropped (the open of the small blind
    is the first action of the hand)."""
    def step(street, facing, amount, first, actor="BB"):
        return {"street": street, "facing": facing, "amount": amount, "first": first, "actor": actor, "response": "c"}

    assert diag.situation_of(step("PREFLOP", "r", 3.0, True)) == "pre-open"
    assert diag.situation_of(step("PREFLOP", "r", 3.0, False)) is None
    assert diag.situation_of(step("PREFLOP", "r", 7.0, True)) is None
    assert diag.situation_of(step("PREFLOP", "r", 31.0, False)) == "pre-big"
    assert diag.situation_of(step("PREFLOP", "r", 30.0, False)) is None
    assert diag.situation_of(step("TURN", "b", 20.0, False)) == "turn-bet"
    assert diag.situation_of(step("RIVER", "r", 20.0, False)) is None


# ── the liveness of the four branches ────────────────────────────────────────

def _d1(excess_s1, low_s1, excess_s2, low_s2):
    return {
        "strata": {"S1": {"excess": excess_s1, "excess_ci_low": low_s1}, "S2": {"excess": excess_s2, "excess_ci_low": low_s2}},
        "coverage": {"by_category": {"turn|facing_bet|20-35": {"share": 0.23}, "river|facing_bet|20-35": {"share": 0.05}}},
        "rounding": {"excess_p90_per_line": {"L1": 0.004, "L2": 0.003}, "excess_p90_all": 0.004},
    }


def test_a_stratum_whose_interval_does_not_exclude_zero_cannot_trigger_d():
    """Mutation caught: the excess read without its interval (the value of a noisy stratum must be 0)."""
    inputs = diag.liveness_inputs(_d1(0.12, 0.10, 0.20, -0.01), {"hero_share": {"preflop": 0.4}})
    assert inputs["d"]["strata"] == {"S1": 0.12, "S2": 0.0}


def test_the_liveness_report_carries_the_status_and_the_final_table():
    d2 = {"hero_share": {"preflop": 0.47, "flop": 0.08, "turn": 0.16, "river": 0.18}}
    report = diag.run_liveness(_d1(0.128, 0.11, 0.165, 0.16), d2, dict(decide.TABLE))
    branches = report["branches"]
    assert branches["d"]["status"] == "saturated" and branches["d"]["threshold"] == 0.05
    assert branches["c_rounding"]["status"] == "mute"
    assert branches["obj"]["status"] == "alive" and branches["obj"]["recalibrated"] is False
    assert report["table"]["tau_obj"] == 0.15


def test_the_decision_table_file_round_trips_through_load_table(tmp_path):
    d2 = {"hero_share": {"preflop": 0.47, "flop": 0.08, "turn": 0.16, "river": 0.18}}
    report = diag.run_liveness(_d1(0.128, 0.11, 0.165, 0.16), d2, dict(decide.TABLE))
    path = tmp_path / "decision-table.toml"
    path.write_text(diag.render_decision_table(dict(decide.TABLE), report), encoding="utf-8")
    assert decide.load_table(path) == report["table"]


def test_diag_refuses_a_corpus_file_other_than_the_two_development_files(tmp_path):
    """The test split of the corpus is never opened: any other file name is refused before it is touched."""
    (tmp_path / "test.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(diag.DiagError):
        diag.corpus_file(tmp_path, "test.jsonl")


# ── supplements to the judges of phase 1 ─────────────────────────────────────

def _hand(hand_id, bb_hole, sb_hole, actions):
    src = "2009_logs_nolimit2009logs_nolimitFINAL_nolimitHU.HyperboreanNL-BR.Tartanian3.match13fwd.phhs"
    return [
        {"text": f"[NLH] [CASH] [200BB] [HU] [HERO] BB {bb_hole} {actions} [SHOWDOWN] [WIN]", "src": src, "hand_id": hand_id, "seat": 0},
        {"text": f"[NLH] [CASH] [200BB] [HU] [HERO] SB {sb_hole} {actions} [SHOWDOWN] [LOSE]", "src": src, "hand_id": hand_id, "seat": 1},
    ]


def test_supplement_bj6_the_excess_is_the_share_minus_a_positive_refined_share():
    """Supplement to BJ6. Mutation caught: an excess that forgets the base (it equals the share). A raise to 199.9 and a
    raise to 200 share `r_200x` and differ by the mask (the second leaves no raise) on both tables: touched either way,
    refined share 1, excess 0."""
    rows = _hand("1", "3h Ad", "Qc 7d", "[PREFLOP] r 199.9 x f") + _hand("2", "8h 5c", "Js 2h", "[PREFLOP] r 200 x c")
    result = collide.measure(rows, "S1")
    assert result.decisions == 2
    assert result.share == pytest.approx(1.0)
    assert result.refined_share == pytest.approx(1.0)
    assert result.excess == pytest.approx(0.0)


def test_supplement_bj4_a_logged_net_that_disagrees_with_the_replay_is_refused():
    """Supplement to BJ4. Mutation caught: a net read from the log instead of the replayed engine."""
    first, _ = play_duplicate(70001, RandomLegalAgent(1), RandomLegalAgent(2))
    row = {
        "seed": first.seed, "orientation": first.orientation, "status": "ok", "model": "witness",
        "actions": [[e.seat, e.token] for e in first.action_log],
        "net_bb_llm_seat0": first.net_bb[0], "net_bb_llm_seat1": first.net_bb[1],
    }
    assert tuple(replay.replay_row(row).net_bb) == tuple(first.net_bb)
    bad = dict(row, net_bb_llm_seat0=first.net_bb[0] + 1.0)
    with pytest.raises(bench.ReplayError):
        replay.replay_row(bad)


def test_supplement_bj7_the_inputs_of_the_decision_are_not_modified():
    """Supplement to BJ7. Mutation caught: an input modified in place, whatever the branch that fires."""
    inputs = {
        "d": {"S1": {"excess": 0.0, "ci_low": 0.0}, "S2": {"excess": 0.0, "ci_low": 0.0}, "S3": {"excess": 0.0, "ci_low": 0.0}},
        "c": {"coverage": 0.9, "rounding_p90": 0.1, "grid_p90": 0.1},
        "obj": {"preflop": 0.4, "flop": 0.4, "turn": 0.4, "river": 0.4},
    }
    snapshot = copy.deepcopy(inputs)
    decide.decide(inputs)
    assert inputs == snapshot
    sparse = {"d": {"S1": None}, "obj": {"flop": 0.4}}
    sparse_snapshot = copy.deepcopy(sparse)
    assert decide.decide(sparse).branch == "indeterminate"
    assert sparse == sparse_snapshot


def test_supplement_bj6_the_interval_of_the_excess_is_drawn_with_the_written_seed(monkeypatch):
    """Supplement to BJ6. Mutation caught: a seed other than `BENCH_BOOT` (on a tiny sample the interval is the same for
    every seed, so the seed itself is what the test reads)."""
    seen = []
    original = lots.cluster_bootstrap

    def spy(*args, **kwargs):
        seen.append(kwargs.get("seed"))
        return original(*args, **kwargs)

    monkeypatch.setattr(lots, "cluster_bootstrap", spy)
    rows = _hand("1", "3h Ad", "Qc 7d", "[PREFLOP] r 160 x f") + _hand("2", "8h 5c", "Js 2h", "[PREFLOP] r 200 x c")
    collide.measure(rows, "S1")
    assert seen == [collide.inventory.BENCH_BOOT]


def test_the_bootstrap_interval_of_the_excess_does_not_change_between_two_runs():
    rows = _hand("1", "3h Ad", "Qc 7d", "[PREFLOP] r 160 x f") + _hand("2", "8h 5c", "Js 2h", "[PREFLOP] r 200 x c") * 2
    assert collide.measure(rows, "S1").excess_ci == collide.measure(rows, "S1").excess_ci
    assert lots.cluster_bootstrap([1.0, 0.0], ["a", "b"], n_boot=50).tolist() == lots.cluster_bootstrap([1.0, 0.0], ["a", "b"], n_boot=50).tolist()
