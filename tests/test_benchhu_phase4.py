"""Tests of the instruments of phase 4 (new tests; no existing judge is modified).

Each docstring names the mutation the test must turn red: the audit of the duel folders, the populations of the gap with
the adverse review, the sizing of the roots, the reserved roots built from the splits of the campaign, the situation of the
fold-more witness, the duel replay that feeds D1, and the stage-0 inputs.
"""

from __future__ import annotations

import json
import math
import types

import pytest

from pokerlm.benchhu import collide, decide, duelfig, lots, roots, situations, sizes, stage0, verify
from pokerlm.distill import splits
from pokerlm.table.engine import Engine


# ── verify: the folder of the duels is audited, not skipped ──────────────────

def _duel(root, name, scores, *, claimed=None, meta=True, header="seed\tpair_bb"):
    folder = root / "duels" / name
    folder.mkdir(parents=True)
    rows = "\n".join(f"{70000 + i}\t{s!r}" for i, s in enumerate(scores))
    (folder / "pairs.tsv").write_text(f"{header}\n{rows}\n", encoding="utf-8")
    if meta:
        (folder / "meta.json").write_text(json.dumps({"pairs": len(scores) if claimed is None else claimed}), encoding="utf-8")


def _journal(root):
    folder = root / "vs-pilot-x-bot"
    folder.mkdir()
    return folder


def test_a_duels_directory_with_consistent_pairs_files_is_audited_without_replay(tmp_path):
    """Mutation caught: the `duels/` directory refused as an unknown folder (the pilot could never pass the audit), or
    skipped without being read."""
    out = verify.audit_directory(tmp_path)  # no vs-* folder at all: still a failure
    assert out.passed is False
    from tests.test_benchhu_reads import played, write_folder  # noqa: E402 - the helpers of the judges, imported only

    from pokerlm.benchhu import bots as bench_bots

    bot = bench_bots.make_bot("bluff-hi")
    write_folder(tmp_path, "vs-pilot-bluff-hi", played(bot, "bluff-hi", (70007,)), pairs=1, evaluator=bot.evaluator, bot="bluff-hi")
    _duel(tmp_path, "pilot-control-b", [0.0, -5.0, 2.5])
    result = verify.audit_directory(tmp_path)
    assert result.passed, result.failures
    assert "duels/pilot-control-b" in result.folders and result.folders["duels/pilot-control-b"].pairs == 3


@pytest.mark.parametrize("case", ["count", "meta", "header", "nan", "stray", "empty", "duplicate_seed"])
def test_a_broken_duel_folder_fails_the_audit(tmp_path, case):
    """Mutation caught: a duels audit that only checks the directory exists (a missing pair, a meta that claims another
    count, a non-finite score, a file where a folder is expected, an empty directory or a repeated seed all pass)."""
    from tests.test_benchhu_reads import played, write_folder

    from pokerlm.benchhu import bots as bench_bots

    bot = bench_bots.make_bot("bluff-hi")
    write_folder(tmp_path, "vs-pilot-bluff-hi", played(bot, "bluff-hi", (70007,)), pairs=1, evaluator=bot.evaluator, bot="bluff-hi")
    if case == "count":
        _duel(tmp_path, "d", [1.0, 2.0], claimed=3)
    elif case == "meta":
        _duel(tmp_path, "d", [1.0], meta=False)
    elif case == "header":
        _duel(tmp_path, "d", [1.0], header="seed,score")
    elif case == "nan":
        _duel(tmp_path, "d", [1.0, float("nan")])
    elif case == "stray":
        _duel(tmp_path, "d", [1.0])
        (tmp_path / "duels" / "notes.txt").write_text("x", encoding="utf-8")
    elif case == "empty":
        (tmp_path / "duels").mkdir()
    else:
        _duel(tmp_path, "d", [1.0, 2.0])
        text = (tmp_path / "duels" / "d" / "pairs.tsv").read_text(encoding="utf-8").replace("70001", "70000")
        (tmp_path / "duels" / "d" / "pairs.tsv").write_text(text, encoding="utf-8")
    assert verify.audit_directory(tmp_path).passed is False


# ── the gap with the adverse review: the population is the one parameter ─────

def _line(position, cards, raise_to):
    return f"[NLH] [CASH] [200BB] [HU] [HERO] {position} {cards} [PREFLOP] r {raise_to} x c [FLOP] 2c 3d 4h x x [SHOWDOWN] [WIN]"


GAP_ROWS = [
    # deal m1: both perspectives and a fwd / rev copy of the same raw history; deal m3: another size, same bucket;
    # deal m2: only the perspective of the raiser (the actor that responds, the big blind, is the hero of no line).
    {"text": _line("BB", "As Kd", 100), "src": "m1fwd.phhs", "hand_id": "1", "seat": 1},
    {"text": _line("SB", "Qc Qd", 100), "src": "m1fwd.phhs", "hand_id": "1", "seat": 0},
    {"text": _line("BB", "9s 9d", 100), "src": "m1rev.phhs", "hand_id": "1", "seat": 1},
    {"text": _line("BB", "7s 2d", 148), "src": "m3fwd.phhs", "hand_id": "1", "seat": 1},
    {"text": _line("SB", "Jc Jd", 100), "src": "m2fwd.phhs", "hand_id": "1", "seat": 0},
]


def test_the_review_gap_populations_differ_in_what_they_count_and_nothing_else():
    """Mutation caught: a population that ignores who the hero of the line is (all 3 decisions counted), that
    deduplicates the fwd / rev copies of `hero-lines` (2 instead of 3), or a threshold read as strict (the spread 100 - 52 = 48
    is far from 20: the strict reading must not change the counts)."""
    gap = collide.review_gap(GAP_ROWS)
    pops = gap["populations"]
    assert pops["unique-decisions"] == {"decisions": 3, "in_group": 3, "in_group_stack_spread_20": 3, "groups": 1}
    assert pops["acting-hand-known"] == {"decisions": 2, "in_group": 2, "in_group_stack_spread_20": 2, "groups": 1}
    assert pops["hero-lines"] == {"decisions": 3, "in_group": 3, "in_group_stack_spread_20": 3, "groups": 1}
    assert gap["other_parameters_on_hero_lines"]["strict-threshold(>20)"] == pops["hero-lines"]
    same = gap["other_parameters_on_hero_lines"]["same-cards-condition"]
    assert same["in_group"] == 0  # the three hero hands differ: the "same cards" condition measures rarity, not loss


def test_the_review_gap_report_names_the_populations_and_reads_every_figure_from_the_json():
    """Mutation caught: a section with figures typed by hand (the figures must change with the input)."""
    gap = {"command": "python -m pokerlm.benchhu diag review", "populations_order": ["unique-decisions", "acting-hand-known", "hero-lines"],
           "populations": {"unique-decisions": {"decisions": 9, "in_group": 5, "in_group_stack_spread_20": 3, "groups": 2},
                           "acting-hand-known": {"decisions": 7, "in_group": 4, "in_group_stack_spread_20": 2, "groups": 2},
                           "hero-lines": {"decisions": 8, "in_group": 4, "in_group_stack_spread_20": 2, "groups": 2}},
           "other_parameters_on_hero_lines": {"strict-threshold(>20)": {"decisions": 8, "in_group": 4, "in_group_stack_spread_20": 2}}}
    from pokerlm.benchhu import diag

    text = "\n".join(diag.render_review_gap(gap))
    assert "| unique-decisions | 9 | 5 | 3 | 2 |" in text and "2 decisions are dropped" in text and "gives 8 / 4 / 2" in text


# ── sizes and the reserved roots ─────────────────────────────────────────────

def test_the_number_of_roots_follows_the_written_rule_and_never_exceeds_the_cap():
    """Mutation caught: a cap forgotten, a target other than 0.15, a power other than 0.80 (the literal values are the
    rule applied by hand: ceil((3.0830 cv / 0.15)^2), 3.0830 = z(0.9875) + z(0.80))."""
    assert sizes.roots_count(0.26155999843006417) == 29
    assert sizes.roots_count(0.2) == 17
    assert sizes.roots_count(2.0) == 60


def test_the_roots_use_the_alpha_of_the_cells_and_the_law_gives_the_class_count_independently_of_the_constant():
    """Mutation caught: ROOTS_ALPHA back at 0.05 (BC4: the roots follow "the same rule" as the cells, alpha 0.025,
    two-sided). The LAW is pinned by values computed outside the code: z(0.9875) = 2.2414 and z(0.80) = 0.8416, so
    ceil(((2.2414 + 0.8416) * 0.26156 / 0.15)^2) = ceil(28.90) = 29 classes, a relative MDE of 0.1497; 28 classes
    would give 0.1524 (above the target); at alpha 0.05 the same cv would give 24 classes."""
    from statistics import NormalDist

    from pokerlm.benchhu import sizing

    assert sizes.ROOTS_ALPHA == sizing.SIZING_ALPHA == 0.025
    cv = 0.26155999843006417
    k = 2.2414 + 0.8416
    assert math.ceil((k * cv / 0.15) ** 2) == 29 == sizes.roots_count(cv)
    assert k * cv / math.sqrt(29) <= 0.15 < k * cv / math.sqrt(28)
    assert abs(sizes._roots_k() - k) < 1e-3
    assert math.ceil(((NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.80)) * cv / 0.15) ** 2) == 24


def test_the_flop_class_of_the_judges_agrees_with_the_one_of_the_campaign_on_every_class_of_t_and_v_and_a_slice_of_tr():
    """Mutation caught: a flop class that tells apart two suit-equivalent flops, or merges two different ones (the
    exclusion of the flops of T and V would then differ from AMENDMENT-3's)."""
    parts = splits.split_classes()
    classes = parts["T"] + parts["V"] + parts["Tr"][:1500]
    by_lots, by_campaign = {}, {}
    for cls in classes:
        flop = splits.instance(cls)[0]
        by_lots.setdefault(lots.flop_class(flop), set()).add(cls)
        by_campaign.setdefault(splits.flop_class(cls), set()).add(cls)
    assert sorted(map(sorted, by_lots.values())) == sorted(map(sorted, by_campaign.values()))


@pytest.fixture(scope="module")
def manifest():
    return roots.build_manifest(24, date="2026-12-10")


def test_the_reserved_roots_have_no_overlap_and_the_digest_is_the_one_of_the_list(manifest):
    """Mutation caught: a class of T or V, a tree of the largest tier, or a flop of T or V in the selection; a digest that
    does not follow the list."""
    assert manifest["n"] == 24 and len(manifest["trees"]) == 72
    assert set(manifest["overlaps"].values()) == {0}
    assert roots.classes_digest(manifest["classes"]) == manifest["classes_sha256"]
    tier = set(splits.tier_trees(roots.TIER_LARGEST))
    assert not tier & {tuple(t) for t in manifest["trees"]}
    assert not any(splits.tr_flop_excluded(cls) for cls in manifest["classes"])  # the campaign's own filter, not ours
    assert set(manifest["classes"]).isdisjoint(splits.split_classes()["T"] + splits.split_classes()["V"])


def test_a_positive_overlap_stops_the_selection():
    """Mutation caught: an overlap that is reported but not refused (a tier tree inside the selection)."""
    inputs = roots.splits_inputs()
    tier_class = inputs["tier"][0][0]
    forced = dict(inputs, ranked=[(tier_class, line, splits.instance(tier_class)[0]) for line in roots.LINES], tier=inputs["tier"])
    with pytest.raises(lots.OverlapError):
        lots.check_no_overlap([tier_class], forced["ranked"], forced["tier"], forced["forbidden"])


def test_the_generation_solves_three_lines_per_class_in_a_work_directory_of_its_own(manifest, monkeypatch, tmp_path):
    """Mutation caught: a selection that solves one line only, the campaign's work directory accepted, or a manifest whose
    classes were edited after its digest (the call is mocked: nothing is solved here)."""
    from pokerlm.distill import __main__ as campaign
    from pokerlm.distill import generate as gen

    seen = {}
    monkeypatch.setattr(campaign, "_context", lambda args, params: types.SimpleNamespace(work=args.work))
    monkeypatch.setattr(gen, "generate", lambda ctx, tier, trees, *, resume: seen.update(ctx=ctx, tier=tier, trees=list(trees), resume=resume) or {"done": len(trees)})
    args = types.SimpleNamespace(work=str(tmp_path / "roots-work"))
    assert roots.generate_roots(manifest, args) == {"done": 72}
    assert seen["tier"] == "tr" and seen["resume"] is True and seen["ctx"].work == args.work
    assert seen["trees"] == [(c, line) for c in manifest["classes"] for line in ("L1", "L2", "L3")]
    with pytest.raises(ValueError):
        roots.generate_roots(manifest, types.SimpleNamespace(work=str(tmp_path / "jbr-distill" / "x")))
    with pytest.raises(ValueError):
        roots.generate_roots({**manifest, "classes": manifest["classes"][:-1]}, args)


# ── the fold-more situation and the replay that feeds D1 ─────────────────────

def _big_raise_line(orientation):
    engine = Engine(seed=70000)
    engine.start_new_hand()
    big = next(t for t in engine.legal_actions(0) if t.startswith("r_") and float(t[2:-1]) > 30)
    return {"seed": 70000, "orientation": orientation, "actions": [[0, big], [1, "f"]]}, big


def test_the_situation_is_a_preflop_raise_above_30_bb_with_a_fold_available():
    """Mutation caught: the bound read as >= (30 BB exactly is not above), a postflop street, a spot with no fold."""
    assert situations.in_situation("PREFLOP", 30.5, ["f", "c"])
    assert not situations.in_situation("PREFLOP", 30.0, ["f", "c"])
    assert not situations.in_situation("FLOP", 80.0, ["f", "c"])
    assert not situations.in_situation("PREFLOP", 80.0, ["c", "r_2x"])
    assert not situations.in_situation("PREFLOP", None, ["f", "c"])


def test_the_candidate_seat_is_the_one_that_faces_the_raise():
    """Mutation caught: the two orientations swapped (the candidate is seat 1 when the bot is agent_a and `direct`)."""
    row, _ = _big_raise_line("direct")
    assert situations.faced_in_row(row) == 1
    row["orientation"] = "mirror"
    assert situations.faced_in_row(row) == 0


def test_the_duel_replay_writes_the_amounts_the_engine_applied_in_a_corpus_line_of_the_reference_only():
    """Mutation caught: a line that carries the token instead of the amount (every raw history would equal its token), or
    decisions of the other seat attributed to the reference."""
    row, token = _big_raise_line("direct")
    line = duelfig.replay_reference_line(row)
    amount = float(token[2:-1])
    parsed = collide.parse_line(line["text"])
    assert parsed is not None and [(e.kind, e.amount) for e in parsed[1]] == [("r", amount), ("f", None)]
    assert line["ref_pos"] == "BB" and [d["street"] for d in line["decisions"]] == ["PREFLOP"]
    assert line["decisions"][0]["context"] == ("BB", ((token, ),))


# ── stage 0 ──────────────────────────────────────────────────────────────────

def test_the_stage_zero_inputs_come_from_the_json_and_a_saturated_branch_decides_d():
    """Mutation caught: an input typed by hand, S3 left out, the coverage read from another field."""
    d1 = {"strata": {"S1": {"excess": 0.13, "excess_ci_low": 0.11}, "S2": {"excess": 0.16, "excess_ci_low": 0.15}},
          "rounding": {"all": {"p90": 0.148}, "grid_p90": 0.144}}
    duel = {"strata": {"S3_turn_river": {"excess": 0.0, "excess_ci_low": 0.0}}}
    cov = {"turn_river_all": {"share": 0.01}}
    d2 = {"hero_share": {"preflop": 0.47, "flop": 0.08, "turn": 0.16, "river": 0.18}}
    inputs = stage0.inputs_for(d1, duel, cov, d2, "S3_turn_river")
    assert inputs["c"] == {"coverage": 0.01, "rounding_p90": 0.148, "grid_p90": 0.144}
    assert decide.decide(inputs, {"tau_d": 0.05, "tau_c": 0.2, "tau_r": 0.03, "tau_obj": 0.15}).branch == "d"
    quiet = stage0.inputs_for({**d1, "strata": {"S1": {"excess": 0.01, "excess_ci_low": 0.0}, "S2": {"excess": 0.0, "excess_ci_low": 0.0}}},
                              duel, {"turn_river_all": {"share": 0.5}}, {"hero_share": {k: 0.5 for k in ("preflop", "flop", "turn", "river")}}, "S3_turn_river")
    assert decide.decide(quiet, {"tau_d": 0.05, "tau_c": 0.2, "tau_r": 0.03, "tau_obj": 0.15}).branch == "proceed"
