"""Judges of the descriptive tables (`pokerlm.distill.descriptive`): no test, no threshold, no effect on the verdict.

What is pinned is the arithmetic of the tables and the definition of "shared flop" (literal flop of a training class,
or any of the four three-card sub-boards), on hand-computed examples.

Classes used (the dealt flop of a class is its `splits.flop_class`; the tier flop is the flop `2c2d4c`):
* `2c2d4c7d`: dealt flop `2c2d4c`, shares it literally (and as a sub-board);
* `2c2d4cJh`: dealt flop `2c2dJh`, not literal, but its sub-board `2c2d4c` is the tier flop;
* `2c2d5hJh`: dealt flop `2c2dJh`, sub-boards `2c2d5h`, `2c2dJh`, `2c5dJd`: shares nothing.
"""

import json

import pytest

KEYS = ["2c2d4c7d", "2c2d4cJh", "2c2d5hJh"]
ROWS = {"keys": KEYS, "counts": [2, 2, 2], "ref": [4.0, 6.0, 8.0], "theta": [[1.0, 3.0, 2.0], [2.0, 4.0, 2.0]]}


def _mod():
    from pokerlm.distill import descriptive

    return descriptive


def _repo_with_rows(tmp_path):
    runs = tmp_path / "data/distill/runs"
    runs.mkdir(parents=True)
    (runs / "verdict-rows.json").write_text(json.dumps(ROWS), encoding="utf-8")
    return tmp_path


def test_novelty_literal_and_sub_board_groups_on_a_hand_computed_example(tmp_path, monkeypatch):
    """Mutation: the sub-board definition replaced by the literal one (or the reverse), `shared` and `novel` swapped,
    the per-seed R averaged on pooled sums, KL divided by the number of classes instead of the items.
    By hand (rows above, class order 7d, Jh, 5hJh): literal shared = {class 0}: n 2, KL_ref 2.0, KL_theta 0.5 and
    1.0, R = mean(0.75, 0.5) = 0.625; literal novel = {1, 2}: n 4, KL_ref 3.5, KL_theta 1.25 and 1.5, R =
    mean(0.642857, 0.571428) = 0.607143; sub-board shared = {0, 1}: n 4, KL_ref 2.5, KL_theta 1.0 and 1.5, R =
    mean(0.6, 0.4) = 0.5; sub-board novel = {2}: n 2, KL_ref 4.0, KL_theta 1.0 and 1.0, R = 0.75."""
    from pokerlm.distill import splits

    monkeypatch.setattr(splits, "tier_trees", lambda n: [("2c2d4c7d", "line")])
    got = _mod().novelty(_repo_with_rows(tmp_path), 1000)
    assert got["label"] == "descriptive, added after external review, not pre-registered"
    assert got["tier_flops"] == 1
    lit, sub = got["literal"], got["sub_board"]
    assert (lit["shared"]["classes"], lit["shared"]["items"]) == (1, 2)
    assert (lit["novel"]["classes"], lit["novel"]["items"]) == (2, 4)
    assert (sub["shared"]["classes"], sub["shared"]["items"]) == (2, 4)
    assert (sub["novel"]["classes"], sub["novel"]["items"]) == (1, 2)
    assert lit["shared"]["kl_ref"] == pytest.approx(2.0)
    assert lit["shared"]["kl_theta_mean"] == pytest.approx(0.75)
    assert lit["shared"]["R"] == pytest.approx(0.625)
    assert lit["novel"]["kl_ref"] == pytest.approx(3.5)
    assert lit["novel"]["R"] == pytest.approx((1 - 1.25 / 3.5 + 1 - 1.5 / 3.5) / 2)
    assert sub["shared"]["kl_ref"] == pytest.approx(2.5)
    assert sub["shared"]["R"] == pytest.approx(0.5)
    assert sub["novel"]["kl_ref"] == pytest.approx(4.0)
    assert sub["novel"]["R"] == pytest.approx(0.75)
    for group in (lit["shared"], lit["novel"], sub["shared"], sub["novel"]):
        low, high = group["R_ci95"]
        assert low <= high


def test_novelty_with_no_shared_class_reports_none(tmp_path, monkeypatch):
    """Mutation: an empty group bootstrapped (division by zero) instead of reported as `None`."""
    from pokerlm.distill import splits

    monkeypatch.setattr(splits, "tier_trees", lambda n: [("2c3c6d8d", "line")])
    got = _mod().novelty(_repo_with_rows(tmp_path), 1000)
    assert got["literal"]["shared"] is None
    assert got["sub_board"]["shared"] is None
    assert got["literal"]["novel"]["classes"] == 3


def test_duels_reads_the_last_json_line_of_each_file_in_name_order(tmp_path):
    """Mutation: the first line instead of the last, files not sorted, a non-`txt` file read."""
    d = tmp_path / "data/distill/duel"
    d.mkdir(parents=True)
    (d / "b.txt").write_text('noise\n{"net_bb100": 2.0, "pairs": 2000}\n\n', encoding="utf-8")
    (d / "a.txt").write_text('{"net_bb100": 9.0}\n{"net_bb100": 1.5, "pairs": 2000}\n', encoding="utf-8")
    (d / "c.json").write_text('{"net_bb100": 7.0}\n', encoding="utf-8")
    got = _mod().duels(tmp_path)
    assert list(got) == ["a", "b"]
    assert got["a"] == {"net_bb100": 1.5, "pairs": 2000}
    assert got["b"]["net_bb100"] == 2.0


def test_monitored_summarises_g3_g4_g5_g8(tmp_path):
    """Mutation: a G8 cell not ending in `premium` listed as premium, the maximum taken on signed instead of absolute
    differences, G5 rates swapped. Hand values: the largest absolute G8 difference is 0.07 (`river_free`, negative)."""
    m = tmp_path / "data/distill/monitored/theta-s0"
    m.mkdir(parents=True)
    (m / "measure.json").write_text(json.dumps({
        "G3": {"type_correct": 90, "exact_correct": 80, "total": 100},
        "G4": {"rho": 0.5, "anti_flush": {"overall_verdict": "ok"}},
        "G5": {"free": {"rate": 0.1}, "constrained": {"rate": 0.9}},
        "G8": {"flop_premium": {"diff": 0.02}, "turn_premium": {"diff": -0.01}, "river_free": {"diff": -0.07}},
    }), encoding="utf-8")
    got = _mod().monitored(tmp_path)["theta-s0"]
    assert (got["G3_type_correct"], got["G3_exact_correct"], got["G3_total"]) == (90, 80, 100)
    assert got["G4_rho"] == 0.5 and got["G4_anti_flush_verdict"] == "ok"
    assert (got["G5_free_rate"], got["G5_constrained_rate"]) == (0.1, 0.9)
    assert got["G8_premium_fold_diff"] == {"flop_premium": 0.02, "turn_premium": -0.01}
    assert got["G8_max_abs_diff"] == pytest.approx(0.07)


def test_main_prints_sorted_json(tmp_path, capsys):
    """Mutation: output not JSON, keys not sorted (reproducibility of the committed tables)."""
    d = tmp_path / "data/distill/duel"
    d.mkdir(parents=True)
    (d / "x.txt").write_text('{"pairs": 1, "net_bb100": 2.0}\n', encoding="utf-8")
    assert _mod().main(["duels", "--repo", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert json.loads(out) == {"x": {"net_bb100": 2.0, "pairs": 1}}
    assert out.index("net_bb100") < out.index("pairs")


# --- the bench tables (AMENDMENT-4): read from the compact `pairs.tsv` files ---------------------------------------

def _pairs(path, scores):
    path.mkdir(parents=True)
    (path / "pairs.tsv").write_text("seed\tpair_bb\n" + "".join(f"{s}\t{v!r}\n" for s, v in scores.items()), encoding="utf-8")


def _bench_dirs(tmp_path):
    runs, ref = tmp_path / "runs", tmp_path / "ref"
    ref_scores = {1: 4.0, 2: 20.0, 3: -2.0, 4: -12.0, 5: 100.0}
    _pairs(ref / "vs-follow-reference-maniac", ref_scores)
    _pairs(runs / "vs-follow-cand-s0-maniac", {1: 10.0, 2: 20.0, 3: 0.0, 4: -10.0})  # seed 5 missing on this side
    _pairs(runs / "vs-follow-cand-s1-maniac", {1: 14.0, 2: 20.0, 3: 0.0, 4: -10.0, 5: 100.0})
    _pairs(runs / "vs-follow-cand-s0-tight-aggressive", {1: 1.0, 2: 3.0})  # no reference cell: level only
    _pairs(runs / "duels" / "cand-s0-vs-reference", {1: 2.0, 2: 4.0, 3: 6.0})
    return runs, ref


def test_bench_gain_is_the_paired_difference_on_the_common_seeds(tmp_path):
    """Mutation: the gain computed on levels (unpaired), seeds held by one side only kept, `50` replaced by `100`,
    the reference cell looked up with the wrong role. By hand: candidate s0 against the reference on seeds 1-4,
    d = (6, 0, 2, 2), mean 2.5 pair BB, gain 125.0 BB/100, 1 seed excluded (the one the candidate lacks); level
    50 x mean(10, 20, 0, -10) = 250.0; a cell without reference has a level and no gain."""
    runs, ref = _bench_dirs(tmp_path)
    got = _mod().bench(runs, ref, "follow")
    cell = got["candidates"]["cand-s0"]["maniac"]
    assert cell["gain"]["gain_bb100"] == pytest.approx(125.0)
    assert cell["gain"]["n_pairs"] == 4 and cell["gain"]["excluded"] == 1
    assert cell["level"]["gain_bb100"] == pytest.approx(250.0)
    assert "gain" not in got["candidates"]["cand-s0"]["tight-aggressive"]
    assert got["candidates"]["cand-s0"]["tight-aggressive"]["level"]["gain_bb100"] == pytest.approx(100.0)
    assert got["role"] == "follow"


def test_bench_arm_is_the_gain_of_the_mean_of_the_seeds_and_duels_are_listed(tmp_path):
    """Mutation: mean of the per-seed gains computed on different seed sets, an arm of a single candidate reported,
    duels of another directory. By hand: on seeds 1-4 the mean candidate is (12, 20, 0, -10), the reference
    (4, 20, -2, -12): d = (8, 0, 2, 2), mean 3.0, gain 150.0 BB/100; the duel (2, 4, 6) is 50 x 4 = 200.0."""
    runs, ref = _bench_dirs(tmp_path)
    got = _mod().bench(runs, ref, "follow")
    arm = got["arms"]["cand"]["maniac"]
    assert arm["gain_bb100"] == pytest.approx(150.0)
    assert arm["members"] == 2 and arm["n_pairs"] == 4
    assert "tight-aggressive" not in got["arms"]["cand"]
    assert got["duels"]["cand-s0-vs-reference"]["gain_bb100"] == pytest.approx(200.0)


def test_lot_d_rows_class_the_oracle_and_carry_both_fold_probabilities():
    """Mutation: the oracle class inverted (equity below the requirement means fold), the reference and candidate
    fold probabilities swapped (the sign of `delta_continue` would flip), rows out of the root order."""
    roots = [{"stratum": "premium", "cluster": "c1", "raise_to": 40.0, "cards": ("As", "Ah")},
             {"stratum": "weak", "cluster": "c2", "raise_to": 40.0, "cards": ("7c", "2d")}]
    equity = {"AA": 0.85, "72o": 0.30}
    rows = _mod().lot_d_rows(roots, [{"f": 0.1}, {"f": 0.9}], [{"f": 0.2}, {"f": 0.8}], lambda r, inv: 0.5, equity,
                             lambda a, b: "AA" if a == "As" else "72o")
    assert [r["oracle"] for r in rows] == ["continue", "fold"]
    assert [(r["p_fold_ref"], r["p_fold_cand"]) for r in rows] == [(0.1, 0.2), (0.9, 0.8)]
    assert [r["stratum"] for r in rows] == ["premium", "weak"]


def test_categories_reduction_per_cell_from_the_committed_decision(tmp_path):
    """Mutation: `R` against the base instead of the reference (and the reverse), the seeds not averaged, a cell
    dropped. By hand: reference 2.0, base 1.0, students 0.9, 1.0, 1.1 (mean 1.0): R = 1 - 1.0/2.0 = 0.5, R_marg = 1 - 1.0/1.0 = 0.0;
    a cell where the student is worse than the reference: ref 0.5, theta mean 0.6, R = -0.2."""
    d = tmp_path / "data/distill"
    d.mkdir(parents=True)
    cells = {"turn|opens|20-35": {"M": 1.0, "n": 10, "ref": 2.0, "theta0": 0.9, "theta1": 1.0, "theta2": 1.1},
             "river|facing_raise|35-55": {"M": 0.4, "n": 3, "ref": 0.5, "theta0": 0.6, "theta1": 0.6, "theta2": 0.6}}
    (d / "decision.json").write_text(json.dumps({"reductions": {"by_category": cells}}), encoding="utf-8")
    got = _mod().categories(tmp_path)
    assert list(got) == ["river|facing_raise|35-55", "turn|opens|20-35"]
    assert got["turn|opens|20-35"]["R"] == pytest.approx(0.5)
    assert got["turn|opens|20-35"]["R_marg"] == pytest.approx(0.0)
    assert got["turn|opens|20-35"]["items"] == 10
    assert got["river|facing_raise|35-55"]["R"] == pytest.approx(-0.2)
    assert got["river|facing_raise|35-55"]["R_marg"] == pytest.approx(-0.5)


def _rows(*cells):
    return [{"cluster": c, "value": v, "weight": w} for c, v, w in cells]


def _veto_ref():
    return {"G0": _rows(("a", 0.6, 1), ("b", 0.4, 1)), "G0b": _rows(("a", 0.5, 1)), "G1": _rows(("a", 2.0, 1), ("b", 1.0, 3)),
            "G2_O": _rows(("a", 0.0, 1), ("b", 0.0, 1)), "G2_corpus": _rows(("a", 0.0, 1)), "G9": _rows(("a", 0.0, 1), ("b", 0.0, 3))}


def _veto_arm0():
    return {"G0": _rows(("a", 0.5, 1), ("b", 0.3, 1)), "G0b": _rows(("a", 0.52, 1)), "G1": _rows(("a", 2.2, 1), ("b", 1.2, 3)),
            "G2_O": _rows(("a", 0.02, 1), ("b", 0.06, 1)), "G2_corpus": _rows(("a", 0.08, 1)), "G9": _rows(("a", 0.1, 1), ("b", 0.3, 3))}


MARGIN = {"G0": 0.05, "G0b": 0.05, "G1": 0.02, "G2": 0.05, "G9": 0.05}


def test_vetoes_table_degradations_fractions_and_seed_mean_on_a_hand_computed_example():
    """Mutation: the sign of G0 or G0b flipped (a rise in continuing read as damage), G1 weighted by clusters instead of
    tokens, G2 taken as the sum of its two parts instead of their mean, the margin not read from the calibration, the seed
    mean taken as the maximum, a seed dropped, the label of the table lost.
    By hand, seed 0 against the reference: G0 0.5 - 0.4 = +0.10 (margin 0.05, fraction 2.0); G0b 0.50 - 0.52 = -0.02 (-0.4);
    G1 weighted by tokens (1.25 -> 1.45) +0.20 (fraction 10.0); G2 = 0.5 x (0.04 + 0.08) = 0.06 (1.2); G9 (0.1 + 0.9) / 4 = 0.25 (5.0).
    Seed 1 equals the reference (all zero); the mean of the two seeds is 0.05, -0.01, 0.10, 0.03, 0.125."""
    ref = _veto_ref()
    zero = {k: [dict(r) for r in v] for k, v in ref.items()}
    for k in ("G2_O", "G2_corpus", "G9"):
        zero[k] = [{**r, "value": 0.0} for r in ref[k]]
    got = _mod().vetoes_table(ref, {"X": {0: _veto_arm0(), 1: zero}}, MARGIN)
    assert got["label"] == "descriptive, measured after the decision, outside the family of tests, not a veto"
    assert got["half"] == "veto" and got["margins"] == MARGIN
    s0 = got["arms"]["X"]["seeds"]["0"]
    for guard, d, frac in (("G0", 0.10, 2.0), ("G0b", -0.02, -0.4), ("G1", 0.20, 10.0), ("G2", 0.06, 1.2), ("G9", 0.25, 5.0)):
        assert s0[guard]["degradation"] == pytest.approx(d)
        assert s0[guard]["margin"] == MARGIN[guard]
        assert s0[guard]["fraction_of_margin"] == pytest.approx(frac)
    assert list(got["arms"]["X"]["seeds"]) == ["0", "1"]
    assert got["arms"]["X"]["seeds"]["1"]["G1"]["degradation"] == pytest.approx(0.0)
    mean = got["arms"]["X"]["mean"]
    for guard, d in (("G0", 0.05), ("G0b", -0.01), ("G1", 0.10), ("G2", 0.03), ("G9", 0.125)):
        assert mean[guard]["degradation"] == pytest.approx(d)


def test_vetoes_measures_every_present_checkpoint_on_the_veto_half_and_never_reads_t(tmp_path, monkeypatch):
    """Mutation: the stage `grid` (selection half) instead of `verdict`, a checkpoint of the work directory skipped or an
    absent one invented, the margins not read from `calibration.toml`, the reference measured on another stage than the
    arms, a read of T (`reads.read_t` is replaced by a function that fails the test).
    A fake suite records its calls: the reference then the two present checkpoints (`theta-s0`, `NS-s2`), all on `verdict`."""
    from pokerlm.distill import reads

    def no_read(*a, **k):
        raise AssertionError("T must not be read by the descriptive vetoes")

    monkeypatch.setattr(reads, "read_t", no_read)
    repo = tmp_path / "repo"
    (repo / "data/distill").mkdir(parents=True)
    (repo / "data/distill/calibration.toml").write_text("[margins]\nG0 = 0.05\nG0b = 0.05\nG1 = 0.02\nG2 = 0.05\nG9 = 0.05\n", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    (work / "theta-s0.pt").write_bytes(b"a")
    (work / "NS-s2.pt").write_bytes(b"b")
    calls = []

    class FakeSuite:
        def measure(self, model, stage):
            calls.append((model, stage))
            return _veto_ref() if model == "REF" else _veto_arm0()

    got = _mod().vetoes(repo, work, "ckpt", suite_factory=lambda ref: FakeSuite(), load=lambda path: path.name, load_reference=lambda c: "REF")
    assert calls == [("REF", "verdict"), ("theta-s0.pt", "verdict"), ("NS-s2.pt", "verdict")]
    assert list(got["arms"]) == ["student", "NS"]
    assert list(got["arms"]["NS"]["seeds"]) == ["2"]
    assert got["arms"]["student"]["seeds"]["0"]["G1"]["degradation"] == pytest.approx(0.20)
    assert got["arms"]["student"]["seeds"]["0"]["G9"]["margin"] == 0.05
    import hashlib

    assert got["checkpoint_sha256"] == {"student-s0": hashlib.sha256(b"a").hexdigest(), "NS-s2": hashlib.sha256(b"b").hexdigest()}
