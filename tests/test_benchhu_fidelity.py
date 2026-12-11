"""Judges of the fidelity module of `pokerlm.benchhu`: imitation fidelity on the solver lot `S` (V and the reserved roots).

Contract BC1/BC3/BC4. `Delta_root = KL_ref - KL_cand` per root, the ratio `KL_cand / KL_ref` per class, bootstrap by
cluster (the board class: the three lines of a tree together) through `cluster_ratio_samples`, seed `BENCH_BOOT`.
V and the reserved roots are two lots that are never aggregated. The KL is `pokerlm.distill.metrics.kl` (T1).

Every judge names the mutation it must catch, in its docstring. Values are written by hand.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from pokerlm.benchhu import fidelity, inventory, lots, run
from pokerlm.lang.vocab import TOKEN_TO_ID, VOCAB_SIZE
from pokerlm.weightedit.metrics import cluster_ratio_samples

FidelityError, FidelityMixError = fidelity.FidelityError, fidelity.FidelityMixError
build_result, compare, dumps, item_kl = fidelity.build_result, fidelity.compare, fidelity.dumps, fidelity.item_kl
measure, pool, read_targets, summary = fidelity.measure, fidelity.pool, fidelity.read_targets, fidelity.summary
LN2 = math.log(2.0)
LINES = ("L1", "L2", "L3")


def row(f=0.0, c=0.0):
    """A full-vocabulary distribution: mass `f` on fold, `c` on call, the rest on the first token (illegal here)."""
    out = np.zeros(VOCAB_SIZE)
    out[TOKEN_TO_ID["f"]] = f
    out[TOKEN_TO_ID["c"]] = c
    out[0] = 1.0 - f - c
    return out


def tree_record(cls, line, items, converged=True):
    return {"tree": f"{cls}|{line}", "class": cls, "line": line, "converged": converged,
            "items": [{"prompt": prompt, "legal": ["f", "c"], "P": list(P), "cluster": cls} for prompt, P in items]}


def write_tree(directory, record):
    path = directory / f"{record['class']}_{record['line']}.json"
    path.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
    return path


def make_dir(directory, classes, *, prompts_per_tree=1):
    """`classes`: names; every tree holds one item `P = [1, 0]`; the prompt is the tree id. Returns the expected list."""
    directory.mkdir(parents=True, exist_ok=True)
    expected = []
    for cls in classes:
        for line in LINES:
            write_tree(directory, tree_record(cls, line, [(f"{cls}|{line}", [1.0, 0.0])]))
            expected.append((cls, line))
    return expected


def model_of(p_fold):
    """`prob_fn` of a stub model: the prompt `<tree id>` gets `p_fold[tree id]` on fold and the rest on call."""
    def prob_fn(texts):
        return np.stack([row(f=p_fold[t], c=1.0 - p_fold[t]) for t in texts])
    return prob_fn


def measured_of(values, items=1):
    """`measure`-shaped dict from `{tree id: mean KL}`."""
    out = {}
    for tid, v in values.items():
        cls, _, line = tid.partition("|")
        out[tid] = {"class": cls, "line": line, "n_items": items, "kl_sum": v * items, "converged": True}
    return out


# ── the KL: literal values ───────────────────────────────────────────────────

def test_item_kl_literal_values():
    """Mutation caught: KL with the arguments swapped (`KL(Q || P)`), or Q not renormalised on the legal tokens."""
    one_hot = {"legal": ["f", "c"], "P": [1.0, 0.0]}
    assert item_kl(one_hot, row(f=0.5, c=0.5), TOKEN_TO_ID) == pytest.approx(LN2, abs=1e-12)
    half = {"legal": ["f", "c"], "P": [0.5, 0.5]}
    assert item_kl(half, row(f=0.25, c=0.75), TOKEN_TO_ID) == pytest.approx(0.14384103622589045, abs=1e-12)
    # the mass on an illegal token (0.6) is dropped and the legal ones renormalised: Q = [0.25, 0.75]
    assert item_kl(half, row(f=0.1, c=0.3), TOKEN_TO_ID) == pytest.approx(0.14384103622589045, abs=1e-12)
    # P is zero where Q is large: nothing to pay for that token (0 ln 0 = 0)
    assert item_kl({"legal": ["f", "c"], "P": [0.0, 1.0]}, row(f=0.5, c=0.5), TOKEN_TO_ID) == pytest.approx(LN2, abs=1e-12)
    assert item_kl(half, row(f=0.5, c=0.5), TOKEN_TO_ID) == pytest.approx(0.0, abs=1e-12)


def test_the_measure_of_a_tree_is_the_sum_of_its_item_kl(tmp_path):
    """Mutation caught: a tree measure that keeps only the first item, or divides by the wrong count."""
    directory = tmp_path / "t"
    directory.mkdir()
    write_tree(directory, tree_record("AAAA", "L1", [("a", [1.0, 0.0]), ("b", [1.0, 0.0])]))
    targets = read_targets(directory, [("AAAA", "L1")])
    out = measure(targets, model_of({"a": 0.5, "b": 0.25}))
    assert out["AAAA|L1"]["n_items"] == 2
    assert out["AAAA|L1"]["kl_sum"] == pytest.approx(LN2 + 2 * LN2, abs=1e-12)


def test_the_class_value_is_the_mean_of_its_lines_and_the_summary_is_literal():
    """Mutation caught: a class value taken as a sum, a median or the first line; a count that mixes lines and classes."""
    values = {"AA|L1": LN2, "AA|L2": LN2, "AA|L3": LN2, "BB|L1": 2 * LN2, "BB|L2": 2 * LN2, "BB|L3": 3 * LN2}
    out = summary(measured_of(values), n_boot=200)
    assert out["counts"]["classes"] == 2 and out["counts"]["lines"] == 6 and out["counts"]["roots"] == 6
    assert out["counts"]["items"] == 6 and out["counts"]["non_converged_roots"] == 0
    assert out["per_class"]["AA"]["kl"] == pytest.approx(LN2, abs=1e-12)
    assert out["per_class"]["BB"]["kl"] == pytest.approx(7 / 3 * LN2, abs=1e-12)
    assert out["per_class"]["BB"]["lines"]["L3"] == pytest.approx(3 * LN2, abs=1e-12)
    assert out["kl"]["mean"] == pytest.approx(10 / 6 * LN2, abs=1e-12)
    assert out["kl"]["class_median"] == pytest.approx(5 / 3 * LN2, abs=1e-12)
    assert out["kl"]["class_min"] == pytest.approx(LN2, abs=1e-12)
    assert out["kl"]["class_max"] == pytest.approx(7 / 3 * LN2, abs=1e-12)
    assert out["bootstrap"]["seed"] == inventory.BENCH_BOOT


def test_a_tree_without_item_is_left_out_and_counted():
    """Mutation caught: an empty tree counted as KL 0 (it would pull the mean down) or dropped without a trace."""
    values = {"AA|L1": 2.0, "AA|L2": 2.0, "AA|L3": 2.0, "BB|L1": 4.0}
    measured = measured_of(values)
    measured["BB|L2"] = {"class": "BB", "line": "L2", "n_items": 0, "kl_sum": 0.0, "converged": False}
    out = summary(measured, n_boot=50)
    assert out["counts"]["roots"] == 5 and out["counts"]["roots_without_items"] == 1
    assert out["counts"]["non_converged_roots"] == 1 and out["counts"]["lines"] == 4
    assert out["kl"]["mean"] == pytest.approx(2.5, abs=1e-12)  # (2 + 2 + 2 + 4) / 4, not / 5
    assert out["per_class"]["BB"]["kl"] == pytest.approx(4.0, abs=1e-12)


# ── the bootstrap is by class: the three lines of a tree in the same cluster ──

def equal_class_means():
    """Four classes whose lines differ (1, 2, 3) but whose class means are all 2."""
    return measured_of({f"{c}|{line}": float(k + 1) for c in ("AA", "BB", "CC", "DD") for k, line in enumerate(LINES)})


def test_bootstrap_by_class_sees_no_variance_when_class_means_are_equal():
    """Mutation caught: a bootstrap by line (or by item). By class, every drawn class has the mean 2: the interval is
    the point 2; by line the draw would spread over 1..3."""
    out = summary(equal_class_means(), n_boot=500)
    assert out["kl"]["mean"] == pytest.approx(2.0, abs=1e-12)
    assert out["kl"]["ci_low"] == pytest.approx(2.0, abs=1e-12)
    assert out["kl"]["ci_high"] == pytest.approx(2.0, abs=1e-12)


def test_bootstrap_is_the_cluster_ratio_sampler_with_the_bench_seed():
    """Mutation caught: another seed than `BENCH_BOOT`; another sampler; per-line clusters (6x3 draws instead of 6)."""
    values = {f"{c}|{line}": v for c, vs in (("AA", (1, 1, 1)), ("BB", (2, 2, 3)), ("CC", (5, 6, 7)), ("DD", (1, 4, 4)),
                                             ("EE", (3, 3, 3)), ("FF", (9, 1, 2))) for line, v in zip(LINES, vs)}
    out = summary(measured_of(values), n_boot=1000)
    class_means = [np.mean(vs) for vs in ((1, 1, 1), (2, 2, 3), (5, 6, 7), (1, 4, 4), (3, 3, 3), (9, 1, 2))]
    low, high = np.percentile(cluster_ratio_samples(class_means, [3.0] * 6, 1000, inventory.BENCH_BOOT), [2.5, 97.5])
    assert out["kl"]["ci_low"] == pytest.approx(low, abs=1e-12)
    assert out["kl"]["ci_high"] == pytest.approx(high, abs=1e-12)
    assert inventory.BENCH_BOOT == 20270106 and out["bootstrap"]["seed"] == 20270106


def test_the_cluster_of_a_line_is_its_board_class():
    """Mutation caught: the three lines of a tree in three clusters (`grappe_s` fed the line instead of the class)."""
    assert {lots.grappe_s((c, line)) for c in ("AA",) for line in LINES} == {"AA"}


# ── Delta_root and the ratio ─────────────────────────────────────────────────

def test_delta_root_is_reference_minus_candidate_and_the_ratio_is_candidate_over_reference():
    """Mutation caught: the sign of the delta flipped (`KL_cand - KL_ref`); the ratio inverted (`KL_ref / KL_cand`)."""
    ref = measured_of({"AA|L1": 4.0, "AA|L2": 4.0, "AA|L3": 4.0, "BB|L1": 2.0, "BB|L2": 2.0, "BB|L3": 2.0})
    cand = measured_of({"AA|L1": 3.0, "AA|L2": 3.0, "AA|L3": 3.0, "BB|L1": 1.0, "BB|L2": 1.0, "BB|L3": 1.0})
    out = compare(ref, cand, n_boot=100)
    assert out["delta_root"]["mean"] == pytest.approx(1.0, abs=1e-12)
    assert out["delta_root"]["per_line"]["AA|L2"] == pytest.approx(1.0, abs=1e-12)
    assert out["ratio"]["per_class"]["AA"] == pytest.approx(0.75, abs=1e-12)
    assert out["ratio"]["per_class"]["BB"] == pytest.approx(0.5, abs=1e-12)
    assert out["ratio"]["per_class_delta"]["BB"] == pytest.approx(1.0, abs=1e-12)
    assert out["ratio"]["total"] == pytest.approx(4.0 / 6.0, abs=1e-12)  # 3 + 1 over 4 + 2: the ratio of the totals
    assert out["ratio"]["class_median"] == pytest.approx(0.625, abs=1e-12)
    worse = compare(cand, ref, n_boot=100)  # the candidate is the one that is worse: the delta is negative
    assert worse["delta_root"]["mean"] == pytest.approx(-1.0, abs=1e-12)


def test_the_ratio_interval_is_the_point_when_every_class_has_the_same_ratio():
    """Mutation caught: a ratio bootstrap that resamples the numerator and the denominator separately, or unweighted."""
    ref = measured_of({f"{c}|{line}": v for c, v in (("AA", 1.0), ("BB", 8.0), ("CC", 3.0)) for line in LINES})
    cand = measured_of({f"{c}|{line}": v / 2 for c, v in (("AA", 1.0), ("BB", 8.0), ("CC", 3.0)) for line in LINES})
    out = compare(ref, cand, n_boot=300)
    assert out["ratio"]["total"] == pytest.approx(0.5, abs=1e-12)
    assert out["ratio"]["ci_low"] == pytest.approx(0.5, abs=1e-12) and out["ratio"]["ci_high"] == pytest.approx(0.5, abs=1e-12)


def test_the_reference_and_the_candidate_must_be_measured_on_the_same_trees():
    """Mutation caught: a comparison that silently pairs the trees both hold."""
    ref = measured_of({"AA|L1": 1.0, "AA|L2": 1.0, "AA|L3": 1.0})
    with pytest.raises(FidelityError):
        compare(ref, measured_of({"AA|L1": 1.0, "AA|L2": 1.0}))
    with pytest.raises(FidelityError):  # a null reference KL: the ratio is undefined
        compare(measured_of({"AA|L1": 0.0, "AA|L2": 0.0, "AA|L3": 0.0}), ref)


# ── two lots are never aggregated ────────────────────────────────────────────

def test_two_lots_are_never_pooled():
    """Mutation caught: the guard removed (V and the reserved roots summed or merged into one number)."""
    one = {"classes": 67}
    assert pool({"v": one}) is one
    with pytest.raises(FidelityMixError):
        pool({"v": one, "roots": {"classes": 24}})
    with pytest.raises(lots.LotMixError):  # it is a lot mix error: the same family as `lots.aggregate`
        pool({"v": one, "roots": one})
    with pytest.raises(ValueError):
        pool({"R": one})
    with pytest.raises(ValueError):
        pool({})


def test_a_reference_of_another_lot_is_refused(tmp_path):
    """Mutation caught: a candidate of the reserved roots compared with the reference measured on V."""
    directory = tmp_path / "t"
    expected = make_dir(directory, ["AAAA"])
    targets = read_targets(directory, expected)
    measured = measure(targets, model_of({f"AAAA|{line}": 0.5 for line in LINES}))
    on_v = build_result(lot="v", targets=targets, measured=measured, checkpoint_sha256="a" * 64, n_boot=50)
    with pytest.raises(FidelityMixError):
        build_result(lot="roots", targets=targets, measured=measured, checkpoint_sha256="b" * 64, n_boot=50, reference=on_v)
    ok = build_result(lot="v", targets=targets, measured=measured, checkpoint_sha256="b" * 64, n_boot=50, reference=on_v)
    assert ok["role"] == "candidate" and ok["against_reference"]["delta_root"]["mean"] == pytest.approx(0.0, abs=1e-12)
    other = {**on_v, "targets": {**on_v["targets"], "sha256": "0" * 64}}
    with pytest.raises(FidelityError):
        build_result(lot="v", targets=targets, measured=measured, checkpoint_sha256="b" * 64, n_boot=50, reference=other)


# ── determinism ──────────────────────────────────────────────────────────────

def test_the_result_is_byte_identical_across_runs_and_orders(tmp_path):
    """Mutation caught: a clock, a path, a set order or an unseeded draw in the output."""
    directory = tmp_path / "t"
    expected = make_dir(directory, ["AAAA", "BBBB", "CCCC"])
    model = model_of({f"{c}|{line}": 0.1 + 0.07 * i for i, (c, line) in enumerate(expected)})
    texts = []
    for order in (expected, list(reversed(expected))):
        targets = read_targets(directory, order)
        texts.append(dumps(build_result(lot="roots", targets=targets, measured=measure(targets, model),
                                        checkpoint_sha256="c" * 64, n_boot=300)))
    assert texts[0] == texts[1]
    assert json.loads(texts[0])["kl"]["mean"] > 0 and texts[0].endswith("\n")
    assert '"seconds"' not in texts[0] and str(tmp_path) not in texts[0]


def test_the_result_carries_the_counts_the_checkpoint_and_the_list_of_targets(tmp_path):
    """Mutation caught: a result without the effectives or the fingerprints the freeze needs."""
    directory = tmp_path / "t"
    expected = make_dir(directory, ["AAAA", "BBBB"])
    targets = read_targets(directory, expected)
    result = build_result(lot="v", targets=targets, measured=measure(targets, model_of({f"{c}|{li}": 0.5 for c, li in expected})),
                          checkpoint_sha256="d" * 64, n_boot=50)
    assert result["checkpoint_sha256"] == "d" * 64 and result["lot"] == "v" and result["role"] == "reference"
    assert result["counts"]["classes"] == 2 and result["counts"]["roots"] == 6 and result["counts"]["items"] == 6
    assert result["targets"]["trees"] == 6 and result["targets"]["sha256"] == fidelity.targets_digest(targets.digests)
    assert result["kl"]["mean"] == pytest.approx(LN2, abs=1e-12)
    assert set(result["per_class"]) == {"AAAA", "BBBB"} and len(result["per_root"]) == 6
    changed = dict(targets.digests, **{"AAAA|L1": "0" * 64})
    assert fidelity.targets_digest(changed) != result["targets"]["sha256"]


# ── refusals on the targets ──────────────────────────────────────────────────

def test_an_empty_or_missing_directory_is_refused(tmp_path):
    """Mutation caught: an empty directory read as zero trees and a result of NaN or 0."""
    (tmp_path / "empty").mkdir()
    with pytest.raises(FidelityError, match="no tree file"):
        read_targets(tmp_path / "empty", [("AAAA", "L1")])
    (tmp_path / "only-manifest").mkdir()
    (tmp_path / "only-manifest" / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FidelityError, match="no tree file"):
        read_targets(tmp_path / "only-manifest", [("AAAA", "L1")])
    with pytest.raises(FidelityError, match="does not exist"):
        read_targets(tmp_path / "absent", [("AAAA", "L1")])


def test_an_incomplete_directory_is_refused(tmp_path):
    """Mutation caught: a directory that lacks a tree of the manifest measured anyway on the trees it holds."""
    directory = tmp_path / "t"
    expected = make_dir(directory, ["AAAA", "BBBB"])
    (directory / "BBBB_L3.json").unlink()
    with pytest.raises(FidelityError, match=r"incomplete.*1 of 6"):
        read_targets(directory, expected)


def test_a_tree_outside_the_expected_list_is_refused(tmp_path):
    """Mutation caught: the trees of another lot (e.g. V's) found in the directory of the reserved roots, measured too."""
    directory = tmp_path / "t"
    expected = make_dir(directory, ["AAAA", "BBBB"])
    write_tree(directory, tree_record("CCCC", "L1", [("x", [1.0, 0.0])]))
    with pytest.raises(FidelityError, match="unexpected"):
        read_targets(directory, expected)


def test_a_file_that_differs_from_the_manifest_of_the_directory_is_refused(tmp_path):
    """Mutation caught: the manifest of the directory (written by the generation) not checked against the files."""
    directory = tmp_path / "t"
    expected = make_dir(directory, ["AAAA"])
    good = {f"AAAA|{line}": fidelity.sha256_file(directory / f"AAAA_{line}.json") for line in LINES}
    (directory / "manifest.json").write_text(json.dumps(good), encoding="utf-8")
    assert len(read_targets(directory, expected).records) == 3
    (directory / "manifest.json").write_text(json.dumps({**good, "AAAA|L2": "0" * 64}), encoding="utf-8")
    with pytest.raises(FidelityError, match="manifest"):
        read_targets(directory, expected)


def test_a_file_holding_another_tree_than_its_name_is_refused(tmp_path):
    """Mutation caught: a renamed file read under the tree id of its name."""
    directory = tmp_path / "t"
    expected = make_dir(directory, ["AAAA"])
    write_tree(directory, {**tree_record("AAAA", "L1", [("x", [1.0, 0.0])]), "tree": "ZZZZ|L1"})
    with pytest.raises(FidelityError, match="holds tree"):
        read_targets(directory, expected)


def test_reading_the_targets_writes_nothing(tmp_path):
    """Mutation caught: a reader that creates or rewrites files in the (read-only) targets directory."""
    directory = tmp_path / "t"
    expected = make_dir(directory, ["AAAA"])
    before = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in directory.iterdir()}
    read_targets(directory, expected)
    assert {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in directory.iterdir()} == before


# ── reuse of T1 ──────────────────────────────────────────────────────────────

def test_the_item_values_are_those_of_the_feasibility_of_t1(tmp_path):
    """Mutation caught: a KL of its own (another floor, another renormalisation): on the same trees and the same model
    the pooled mean equals `report.feasibility`'s `kl_reference_mean`, which is the number of `feasibility.json`."""
    from pokerlm.distill import generate as gen
    from pokerlm.distill import report

    work = tmp_path / "work"
    directory = gen.tier_dir(work, "v")
    directory.mkdir(parents=True)
    p_fold, expected = {}, []
    for i, cls in enumerate(("AAAA", "BBBB", "CCCC")):
        for j, line in enumerate(LINES):
            items = [(f"{cls}|{line}|{k}", [0.2 + 0.1 * k, 0.8 - 0.1 * k]) for k in range(1 + j)]
            for prompt, _ in items:
                p_fold[prompt] = 0.15 + 0.05 * (len(p_fold) % 7)
            write_tree(directory, tree_record(cls, line, items))
            expected.append((cls, line))
    feas = report.feasibility(work, model_of(p_fold))
    targets = read_targets(directory, expected)
    out = summary(measure(targets, model_of(p_fold)), n_boot=50)
    assert out["counts"]["items"] == feas["items"] == 18
    assert out["kl"]["item_pooled_mean"] == pytest.approx(feas["kl_reference_mean"], abs=1e-12)


def test_the_file_spellings_are_those_of_the_generation():
    """Mutation caught: a tree id or a file stem spelled differently from `generate.tree_id` / `tree_stem`."""
    from pokerlm.distill import generate as gen

    assert fidelity.tree_id("2c3c7dTd", "L2") == gen.tree_id("2c3c7dTd", "L2") == "2c3c7dTd|L2"
    assert fidelity.tree_stem("2c3c7dTd", "L2") == gen.tree_stem("2c3c7dTd", "L2") == "2c3c7dTd_L2"


# ── command line ─────────────────────────────────────────────────────────────

def test_the_subcommand_is_registered_and_refuses_an_empty_directory(tmp_path, capsys):
    """Mutation caught: `fidelity` missing from the CLI ("not implemented"); an empty targets directory accepted."""
    targets = tmp_path / "targets"
    targets.mkdir()
    ckpt = tmp_path / "weights-file"
    ckpt.write_bytes(b"x")
    code = run.main(["fidelity", "--lot", "v", "--targets", str(targets), "--checkpoint", str(ckpt),
                     "--checkpoint-sha256", "0" * 64, "--out", str(tmp_path / "out.json")])
    err = capsys.readouterr().err
    assert code == 2 and "no tree file" in err and "not implemented" not in err
    assert not (tmp_path / "out.json").exists()


def test_the_roots_lot_is_refused_when_a_tree_of_the_manifest_is_missing(tmp_path, capsys):
    """Mutation caught: the completeness not checked against the manifest of the reserved roots."""
    targets = tmp_path / "targets"
    make_dir(targets, ["AAAA"])
    (targets / "AAAA_L3.json").unlink()
    manifest = tmp_path / "roots-manifest.json"
    manifest.write_text(json.dumps({"trees": [["AAAA", line] for line in LINES]}), encoding="utf-8")
    ckpt = tmp_path / "weights-file"
    ckpt.write_bytes(b"x")
    code = run.main(["fidelity", "--lot", "roots", "--targets", str(targets), "--manifest", str(manifest),
                     "--checkpoint", str(ckpt), "--checkpoint-sha256", "0" * 64, "--out", str(tmp_path / "out.json")])
    assert code == 2 and "incomplete" in capsys.readouterr().err


def test_a_wrong_checkpoint_digest_is_refused_before_the_model_is_loaded(tmp_path, capsys):
    """Mutation caught: `--checkpoint-sha256` not compared with the file (a model other than the pinned one measured)."""
    targets = tmp_path / "targets"
    expected = make_dir(targets, ["AAAA"])
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"trees": [list(t) for t in expected]}), encoding="utf-8")
    ckpt = tmp_path / "weights-file"
    ckpt.write_bytes(b"not a model")
    code = run.main(["fidelity", "--lot", "roots", "--targets", str(targets), "--manifest", str(manifest),
                     "--checkpoint", str(ckpt), "--checkpoint-sha256", "0" * 64, "--out", str(tmp_path / "out.json")])
    assert code == 2 and "differs from --checkpoint-sha256" in capsys.readouterr().err


def test_the_result_is_never_written_into_the_targets_or_the_campaign_work_directory(tmp_path):
    """Mutation caught: an `--out` inside the read-only targets directory (or under `jbr-distill`)."""
    targets = tmp_path / "bench-work" / "targets"
    targets.mkdir(parents=True)
    with pytest.raises(FidelityError):
        fidelity.check_out(targets / "result.json", targets)
    with pytest.raises(FidelityError):
        fidelity.check_out(tmp_path / "jbr-distill" / "x.json", targets)
    fidelity.check_out(tmp_path / "bench-work" / "fidelity.json", targets)
