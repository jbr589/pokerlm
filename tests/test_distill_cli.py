"""Tests of the generation and the command line of the solver-distillation experiment.

The solver is replaced by a FAKE program (a small script that reads the configuration file the adapter writes
and answers with a dump of the schema of the real console solver): the whole chain runs (ranges, the solver
process, the streaming read, the draw, the projection, the atomic files, the manifest, the resume, the
reports) without the real solver. No real output of the solver is used.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from pokerlm.distill import bench as bench_mod
from pokerlm.distill import generate as gen
from pokerlm.distill import report, solver_io, splits
from pokerlm.distill.__main__ import main
from pokerlm.lang.vocab import VOCAB_SIZE

FAKE = textwrap.dedent(
    """\
    #!{python}
    import json, os, sys
    args = sys.argv[1:]
    text = open(args[args.index("-i") + 1]).read().splitlines()
    cfg = {{}}
    for line in text:
        key, _, rest = line.partition(" ")
        cfg[key] = rest
    board = cfg["set_board"].split(",")
    pot = int(cfg["set_pot"]); stack = int(cfg["set_effective_stack"])
    def combos(key):
        return [c.split(":")[0] for c in cfg[key].split(",")]
    rng = {{0: combos("set_range_ip"), 1: combos("set_range_oop")}}
    def rows(player, blocked=None):
        cs = [c for c in rng[player] if blocked is None or blocked not in (c[:2], c[2:])]
        return cs
    def node(player, actions, children, blocked=None):
        cs = rows(player, blocked)
        p = 1.0 / len(actions)
        return {{"actions": actions, "childrens": children, "node_type": "action_node", "player": player,
                 "strategy": {{"actions": actions, "strategy": {{c: [p] * len(actions) for c in cs}}}}}}
    def river(card):
        return node(1, ["CHECK", "BET %d.000000" % round(0.5 * pot)], {{}}, blocked=card)
    deck = [r + s for r in "23456789TJQKA" for s in "cdhs"]
    chance = {{"deal_number": 0, "node_type": "chance_node",
              "dealcards": {{c: river(c) for c in deck if c not in board}}}}
    bet = "BET %d.000000" % round(0.33 * pot)
    facing = node(1, ["CALL", "FOLD"], {{"CALL": chance}})
    ip = node(0, ["CHECK", bet], {{"CHECK": chance, bet: facing}})
    root = node(1, ["CHECK", bet], {{"CHECK": ip}})
    out = cfg["dump_result"]
    json.dump(root, open(out, "w"), separators=(",", ":"))
    expl = os.environ.get("FAKE_EXPL", "0.4")
    open("tmp_log.txt", "w").write(json.dumps({{"exploitibility": float(expl), "iteration": 10, "time_ms": 5}}) + "\\n")
    print("fake solver done")
    """
)


@pytest.fixture
def fake_solver(tmp_path):
    path = tmp_path / "fake_solver"
    path.write_text(FAKE.format(python=sys.executable), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    (tmp_path / "resources").mkdir()
    return path


def uniform_probs(texts):
    return np.full((len(texts), VOCAB_SIZE), 1.0 / VOCAB_SIZE)


def make_ctx(tmp_path, fake_solver, **kw):
    digest = hashlib.sha256(fake_solver.read_bytes()).hexdigest()
    pin = {"solver": {"commit": "c"}, "patch": {"sha256": "p"}, "build": {"binary_sha256": digest}}
    return gen.Context(
        prob_fn=uniform_probs,
        binary=fake_solver,
        resources=tmp_path / "resources",
        work=tmp_path / "work",
        pin=pin,
        threads=1,
        nice=0,
        ulimit_kb=12_000_000,
        binary_sha256=digest,
        **kw,
    )


# ----------------------------------------------------------------------------------------------- the pin


def test_load_pin_refuses_a_placeholder_anywhere(tmp_path):
    """Mutation: a pin check that only looks at one key, or at none (generation with an unpinned solver)."""
    ok = tmp_path / "ok.toml"
    ok.write_text('[solver]\ncommit = "abc"\n[patch]\nsha256 = "d"\n[build]\nbinary_sha256 = "e"\n', encoding="utf-8")
    assert gen.load_pin(ok)["solver"]["commit"] == "abc"
    for key_section in ("solver", "patch", "build"):
        bad = tmp_path / f"bad_{key_section}.toml"
        text = ok.read_text(encoding="utf-8")
        bad.write_text(text.replace('"abc"', '"TBD-before-generation"') if key_section == "solver" else text + f'\n[{key_section}.extra]\nx = "TBD"\n', encoding="utf-8")
        with pytest.raises(gen.GenerateError, match="not filled"):
            gen.load_pin(bad)
    partial = tmp_path / "partial.toml"
    partial.write_text('[solver]\ncommit = "abc"\n', encoding="utf-8")
    with pytest.raises(gen.GenerateError, match="incomplete"):
        gen.load_pin(partial)


def test_the_committed_pin_is_filled_and_complete():
    """Mutation: committing the pin with a placeholder left (generation would be refused, or worse, allowed)."""
    pin = gen.load_pin()
    assert pin["solver"]["commit"] == "02c8021ee1307c18aa1e76b772c6ae1451601bc6"
    assert pin["solver"]["license"] == "AGPL-3.0" and pin["solver"]["console_branch"] == "console"
    assert len(pin["patch"]["sha256"]) == 64 and len(pin["build"]["binary_sha256"]) == 64
    assert pin["run"]["accuracy_pot_fraction"] == 0.005 and pin["run"]["max_iterations"] == 200


def test_check_binary_must_be_the_pinned_one(tmp_path, fake_solver):
    """Mutation: running whichever binary is at hand (a rebuilt or unpatched solver would change the trees)."""
    ctx = make_ctx(tmp_path, fake_solver)
    assert gen.check_binary(fake_solver, ctx.pin) == ctx.binary_sha256
    other = tmp_path / "other"
    other.write_bytes(b"not the solver")
    with pytest.raises(gen.GenerateError, match="not the pinned one"):
        gen.check_binary(other, ctx.pin)
    with pytest.raises(gen.GenerateError, match="not found"):
        gen.check_binary(tmp_path / "missing", ctx.pin)


# ------------------------------------------------------------------------------------------- tier choice


def test_trees_of_each_tier_and_the_bench_set_are_disjoint():
    """Mutation: bench trees inside a training tier, or in V or T (the bench would use data of the experiment)."""
    v, t = set(gen.trees_of("v")), set(gen.trees_of("te"))
    top = set(gen.trees_of("tr", 10000))
    bench = gen.bench_trees(20)
    assert len(v) == 201 and len(t) == 402 and len(top) == 10000 and len(bench) == 20
    # AMENDMENT-3: bench trees (unfiltered ranks 10000+) only served resource measurement; a 10000 tier is out of the ceiling
    assert not set(bench) & (v | t | set(gen.trees_of("tr", 1000)) | set(gen.trees_of("tr", 3000)))
    assert set(gen.trees_of("tr", 1000)) < set(gen.trees_of("tr", 3000)) < top  # nested tiers
    with pytest.raises(ValueError):
        gen.trees_of("tr")
    with pytest.raises(ValueError):
        gen.trees_of("x")


# ------------------------------------------------------------------------------------ the whole chain


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("distill")
    path = tmp / "fake_solver"
    path.write_text(FAKE.format(python=sys.executable), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    (tmp / "resources").mkdir()
    ctx = make_ctx(tmp, path)
    trees = [splits.trees("V")[0], splits.trees("V")[3]]  # two clusters
    messages = []
    summary = gen.generate(ctx, "v", trees, resume=False, log=messages.append)
    return ctx, trees, summary, messages


def test_generate_writes_one_atomic_file_per_tree_and_a_manifest(generated):
    """Mutation: a file that is not written, a manifest that does not match the file bytes, a tmp file left
    behind, or a raw dump left in the work directory."""
    ctx, trees, summary, _ = generated
    directory = gen.tier_dir(ctx.work, "v")
    assert summary["done"] == 2 and summary["skipped"] == 0
    names = sorted(p.name for p in directory.iterdir())
    assert names == sorted([gen.tree_stem(*t) + ".json" for t in trees] + ["manifest.json"])
    manifest = gen.read_manifest(directory)
    for cls, line in trees:
        data = (directory / (gen.tree_stem(cls, line) + ".json")).read_bytes()
        assert manifest[gen.tree_id(cls, line)] == hashlib.sha256(data).hexdigest()
    assert gen.scan_manifest(directory) == manifest
    assert not list((ctx.work / "run").rglob("dump.json")), "the raw dump must be deleted after adaptation"
    assert not list(ctx.work.rglob("*.tmp"))


def test_generated_items_have_the_contract_fields_and_valid_targets(generated):
    """Mutation: an item without its fields, probabilities that do not sum to 1, a mass on an illegal token,
    a category outside the closed table, or an item outside the pot window."""
    from pokerlm.distill import items as items_mod

    ctx, trees, _, _ = generated
    record = json.loads((gen.tier_dir(ctx.work, "v") / (gen.tree_stem(*trees[0]) + ".json")).read_text())
    assert record["set"] == "V" and record["converged"] is True and record["stats"]["items"] == len(record["items"]) <= 48
    assert len(record["items"]) > 20
    assert record["params"]["accuracy_pct"] == 0.5 and record["params"]["max_iteration"] == 200 and not record["params"]["smoke"]
    seen = set()
    for item in record["items"]:
        assert set(item) == {"id", "cluster", "tree", "prompt", "legal", "P", "category", "pot_bb"}
        assert item["cluster"] == trees[0][0] and item["tree"] == gen.tree_id(*trees[0])
        assert item["category"] in items_mod.CATEGORIES and 20.0 <= item["pot_bb"] <= 80.0
        assert len(item["P"]) == len(item["legal"]) and sum(item["P"]) == pytest.approx(1.0)
        assert min(item["P"]) >= 0.0 and not any(t.endswith("p") for t in item["legal"])
        assert item["prompt"].startswith("[NLH] [CASH] [200BB] [HU] [HERO]")
        assert item["id"] not in seen
        seen.add(item["id"])


def test_resume_is_idempotent_and_refuses_to_overwrite(generated):
    """Mutation: a resume that recomputes (the fingerprints of two runs would differ), that drops a tree, or a
    run without `--resume` that silently overwrites an existing directory."""
    ctx, trees, _, _ = generated
    directory = gen.tier_dir(ctx.work, "v")
    before = gen.read_manifest(directory)
    stamp = {p.name: p.stat().st_mtime_ns for p in directory.iterdir()}
    summary = gen.generate(ctx, "v", trees, resume=True, log=lambda m: None)
    assert summary["done"] == 0 and summary["skipped"] == 2
    assert gen.read_manifest(directory) == before and gen.scan_manifest(directory) == before
    assert all(stamp[p.name] == p.stat().st_mtime_ns for p in directory.iterdir() if p.name != "manifest.json")
    with pytest.raises(gen.GenerateError, match="--resume"):
        gen.generate(ctx, "v", trees, resume=False, log=lambda m: None)


def test_resume_adopts_a_file_missing_from_the_manifest_and_recomputes_a_corrupt_one(generated, tmp_path):
    """Mutation: a crash between the file and the manifest that loses the tree, or a corrupt file kept."""
    ctx, trees, _, _ = generated
    directory = gen.tier_dir(ctx.work, "v")
    snapshot = {p.name: p.read_bytes() for p in directory.iterdir()}
    try:
        manifest = gen.read_manifest(directory)
        del manifest[gen.tree_id(*trees[0])]
        gen.write_atomic(directory / "manifest.json", gen.dumps(manifest))
        gen.generate(ctx, "v", trees, resume=True, log=lambda m: None)
        assert gen.read_manifest(directory) == gen.scan_manifest(directory) and len(gen.read_manifest(directory)) == 2
        corrupt = directory / (gen.tree_stem(*trees[1]) + ".json")
        record = json.loads(corrupt.read_text())
        record["stats"]["items"] = 999
        corrupt.write_bytes(gen.dumps(record))
        messages = []
        summary = gen.generate(ctx, "v", trees, resume=True, log=messages.append)
        assert summary["done"] == 1 and any("mismatch" in m for m in messages)
        assert json.loads(corrupt.read_text())["stats"]["items"] != 999
    finally:
        for name, data in snapshot.items():
            (directory / name).write_bytes(data)


def test_limit_stops_after_new_trees_only(tmp_path, fake_solver):
    """Mutation: `--limit` that counts the skipped trees (a resumed run could never advance)."""
    ctx = make_ctx(tmp_path, fake_solver)
    trees = [splits.trees("V")[0], splits.trees("V")[3], splits.trees("V")[6]]
    first = gen.generate(ctx, "v", trees, resume=False, limit=1, log=lambda m: None)
    assert first["done"] == 1 and first["trees"] == 1
    second = gen.generate(ctx, "v", trees, resume=True, limit=1, log=lambda m: None)
    assert second["done"] == 1 and second["skipped"] == 1 and second["trees"] == 2


def test_a_non_converged_tree_is_discarded_and_counted(tmp_path, fake_solver, monkeypatch):
    """Mutation: keeping the targets of a tree whose exploitability is above 1 % of the pot (here 3.0)."""
    monkeypatch.setenv("FAKE_EXPL", "3.0")
    ctx = make_ctx(tmp_path, fake_solver)
    tree = splits.trees("V")[0]
    gen.generate(ctx, "v", [tree], resume=False, log=lambda m: None)
    record = json.loads((gen.tier_dir(ctx.work, "v") / (gen.tree_stem(*tree) + ".json")).read_text())
    assert record["converged"] is False and record["items"] == [] and record["exploitability_pct"] == 3.0
    result = report.stats(ctx.work, ["v"])
    assert result["non_converged_trees"] == 1 and result["non_converged_share"] == 1.0
    assert result["thresholds"]["non_converged_share_le_5pct"] is False and not result["all_thresholds_met"]


def test_a_failing_solver_is_an_error_not_a_silent_skip(tmp_path):
    """Mutation: a solver that exits non-zero and leaves a tree file anyway."""
    bad = tmp_path / "bad_solver"
    bad.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
    bad.chmod(bad.stat().st_mode | stat.S_IEXEC)
    (tmp_path / "resources").mkdir()
    ctx = make_ctx(tmp_path, bad)
    tree = splits.trees("V")[0]
    with pytest.raises(gen.GenerateError, match="solver failed"):
        gen.generate(ctx, "v", [tree], resume=False, log=lambda m: None)
    assert not list(gen.tier_dir(ctx.work, "v").glob("*_L*.json"))
    assert not (ctx.work / "run" / "v" / gen.tree_stem(*tree)).exists()


# -------------------------------------------------------------------------------------------- reports


def test_stats_counts_and_thresholds(generated):
    """Mutation: statistics that count the wrong tree set, a rounding error that is not relative to the
    amount, or thresholds that are not compared."""
    ctx, trees, _, _ = generated
    s = report.stats(ctx.work, ["v"])
    assert s["trees"] == 2 and s["non_converged_trees"] == 0 and s["collision_nodes"] == 0
    assert s["items"] == sum(s["items_by_category"].values()) > 40
    err = s["rounding_error"]
    assert 0.0 <= err["median"] <= err["p95"] <= err["max"] < 0.26 and err["max"] > 0.0
    assert s["items_drawn"] == 96 and s["outside_legal_share"] == 0.0 and s["river_items_dropped_by_anti_leak"] >= 0
    assert s["all_thresholds_met"] and s["raise_convention_gap_max_bb"] < 1e-9


def test_manifest_is_compact_and_stable(generated):
    """Mutation: a manifest that changes between two calls on the same files, or that keeps a full digest per
    tree (not compact)."""
    ctx, trees, _, _ = generated
    a = report.manifest(ctx.work, ["v"])
    b = report.manifest(ctx.work, ["v"])
    assert a == b and a["tiers"]["v"]["n"] == 2 and len(a["digest"]) == 64
    assert all(len(v) == 16 for v in a["tiers"]["v"]["trees"].values())
    full = gen.read_manifest(gen.tier_dir(ctx.work, "v"))
    assert all(full[k].startswith(a["tiers"]["v"]["trees"][k]) for k in full)


def test_feasibility_is_non_committing_and_needs_two_clusters(generated, tmp_path, fake_solver):
    """Mutation: a feasibility figure presented as the official calibration, or a coefficient of variation
    computed on a single cluster."""
    ctx, trees, _, _ = generated
    f = report.feasibility(ctx.work, uniform_probs)
    assert f["non_committing"] is True and f["clusters"] == 2 and f["items"] > 40
    assert f["kl_reference_mean"] >= 0.0 and f["cv_v"] >= 0.0 and f["n_t"] == 134 and f["r_min"] == 0.30
    assert f["mde"] == pytest.approx((1.645 + 0.842) * 0.7 * f["cv_v"] * 2**0.5 / 134**0.5)
    one = make_ctx(tmp_path, fake_solver)
    gen.generate(one, "v", [splits.trees("V")[0]], resume=False, log=lambda m: None)
    with pytest.raises(gen.GenerateError, match="at least two"):
        report.feasibility(one.work, uniform_probs)


def test_bench_summary_is_the_input_of_the_tier_rule(tmp_path, fake_solver):
    """Mutation: a bench that cannot be read by `tiers.plan_tiers` (keys, units), or a p90 that is not
    numpy's default."""
    from pokerlm.distill import tiers

    ctx = make_ctx(tmp_path, fake_solver)
    measures = [
        {"tree": f"t{i}", "seconds": 10.0 + i, "solve_seconds": 8.0, "dump_bytes": 2_000_000_000 + i, "peak_disk_bytes": 2_100_000_000,
         "solver_rss_kb": 3_000_000, "adapter_rss_kb": 1_000_000, "exploitability_pct": 0.4, "last_check_iteration": 90,
         "converged": True, "range_sizes": [1000, 900]}
        for i in range(20)
    ]
    summary = bench_mod.summarise(measures, ctx)
    assert summary["seconds_p90"] == pytest.approx(float(np.percentile([m["seconds"] for m in measures], 90)))
    assert summary["dump_gb"] == pytest.approx(2.000000019) and summary["rss_gb"] == pytest.approx(3_000_000 * 1024 / 1e9)
    plan = tiers.plan_tiers(summary, threads=10)
    # AMENDMENT-2: process RSS 3.07 GB <= 15 GB keeps the requested threads
    assert plan["status"] == "ok" and plan["threads"] == 10


def test_the_bench_runs_the_pipeline_and_keeps_no_target(tmp_path, fake_solver):
    """Mutation: a bench that keeps tree files or dumps (strategies must be thrown away)."""
    ctx = make_ctx(tmp_path, fake_solver)
    result = bench_mod.run_bench(ctx, gen.bench_trees(1), log=lambda m: None)
    assert len(result["seconds_per_tree"]) == 1 and result["converged"] == [True] and result["threads"] == 1
    assert result["solver_binary_sha256"] == ctx.binary_sha256
    assert not (ctx.work / "targets").exists() and not list((ctx.work / "bench").rglob("*"))
    assert json.dumps(result)  # plain data


# ----------------------------------------------------------------------------------------------- the CLI


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def unfrozen_repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "data" / "distill").mkdir(parents=True)
    (repo / "README").write_text("x")
    _git(repo, "init", "-q")
    for var in ("GIT_AUTHOR", "GIT_COMMITTER"):
        monkeypatch.setenv(f"{var}_NAME", "tester")
        monkeypatch.setenv(f"{var}_EMAIL", "tester@example.invalid")
    _git(repo, "add", "README")
    _git(repo, "commit", "-q", "-m", "init")
    monkeypatch.setattr(gen, "repo_root", lambda: repo)
    return repo


def test_generate_te_refuses_without_the_freeze(unfrozen_repo, tmp_path, capsys):
    """Mutation: `--tier te` that does not call the seal guard (T would be generated before the freeze)."""
    argv = ["generate", "--tier", "te", "--work", str(tmp_path / "w"), "--solver", str(tmp_path / "s"), "--ckpt", str(tmp_path / "c")]
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert "frozen.toml" in err and "T does not exist yet" in err
    assert not (tmp_path / "w").exists()


def test_generate_te_passes_the_guard_once_frozen_but_still_needs_its_inputs(unfrozen_repo, tmp_path, capsys):
    """Mutation: a guard that refuses always (the positive control: with a proved freeze the refusal is about
    the missing solver, not about the seal)."""
    d = unfrozen_repo / "data" / "distill"
    (d / "calibration.toml").write_text("a = 1\n")
    _git(unfrozen_repo, "add", "data/distill/calibration.toml")
    _git(unfrozen_repo, "commit", "-q", "-m", "calibration")
    (d / "frozen.toml").write_text("b = 1\n")
    _git(unfrozen_repo, "add", "data/distill/frozen.toml")
    _git(unfrozen_repo, "commit", "-q", "-m", "freeze")
    argv = ["generate", "--tier", "te", "--work", str(tmp_path / "w"), "--solver", str(tmp_path / "s"), "--ckpt", str(tmp_path / "c")]
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert "frozen.toml" not in err and ("solver binary not found" in err or "not the pinned" in err or "not found" in err)


def test_stats_and_manifest_of_te_are_sealed_too(unfrozen_repo, tmp_path, capsys):
    """Mutation: reading the fingerprints or statistics of T before the freeze."""
    assert main(["manifest", "--work", str(tmp_path), "--tiers", "te"]) == 2
    assert main(["stats", "--work", str(tmp_path), "--tiers", "te"]) == 2
    assert capsys.readouterr().err.count("T does not exist yet") == 2


def test_generate_requires_its_paths_and_caps_the_threads(tmp_path, capsys):
    """Mutation: a thread count above the pre-registered cap of 14, or a run with no work directory."""
    assert main(["generate", "--tier", "v", "--solver", "s", "--ckpt", "c"]) == 2
    assert "--work is required" in capsys.readouterr().err
    assert main(["generate", "--tier", "v", "--work", str(tmp_path), "--solver", "s", "--ckpt", "c", "--threads", "15"]) == 2
    assert "cap of 14" in capsys.readouterr().err
    assert main(["generate", "--tier", "tr", "--work", str(tmp_path), "--solver", "s", "--ckpt", "c"]) == 2
    assert "--n" in capsys.readouterr().err


def test_tiers_command_applies_the_pure_rule_and_keeps_the_threads(tmp_path, capsys):
    """AMENDMENT-2: the RSS of the one multithreaded solver process is not multiplied by the threads.
    Mutation: reintroducing the threads multiplication (RSS 4 GB x 10 would reduce to 3 threads and set
    `threads_reduced`), a command that re-implements the rule instead of calling `plan_tiers`, or one that
    exits 0 on a stop (a peak RSS above 15 GB, or 200 s per tree)."""
    bench = tmp_path / "bench.json"
    bench.write_text(json.dumps({"seconds_per_tree": [30.0] * 20, "dump_gb": 1.0, "rss_gb": 4.0}))
    out = tmp_path / "tiers.json"
    assert main(["tiers", "--bench", str(bench), "--threads", "10", "--out", str(out)]) == 0
    plan = json.loads(out.read_text())
    assert plan["status"] == "ok" and plan["tier"] == 3000 and plan["threads"] == 10
    assert plan["requested_threads"] == 10 and plan["threads_reduced"] is False
    assert plan["tier_hours"]["3000"] == pytest.approx(3603 * 30 / 3600)
    bench.write_text(json.dumps({"seconds_per_tree": [30.0] * 20, "dump_gb": 1.0, "rss_gb": 16.0}))
    assert main(["tiers", "--bench", str(bench), "--threads", "10"]) == 3
    capsys.readouterr()
    bench.write_text(json.dumps({"seconds_per_tree": [200.0] * 20, "dump_gb": 1.0, "rss_gb": 1.0}))
    assert main(["tiers", "--bench", str(bench), "--threads", "10"]) == 3
    assert json.loads(capsys.readouterr().out.split("\n}\n")[-2] + "\n}")["status"] == "stop"


def test_stats_command_exit_code_follows_the_thresholds(tmp_path, fake_solver, monkeypatch, capsys):
    """Mutation: a `stats` run that exits 0 when a threshold of the Contract is exceeded."""
    monkeypatch.setenv("FAKE_EXPL", "3.0")
    ctx = make_ctx(tmp_path, fake_solver)
    gen.generate(ctx, "v", [splits.trees("V")[0]], resume=False, log=lambda m: None)
    assert main(["stats", "--work", str(ctx.work), "--tiers", "v"]) == 4
    capsys.readouterr()


def test_only_a_refused_read_is_turned_into_a_refusal_not_every_runtime_error(monkeypatch, capsys):
    """Mutation: the `except` of `main` widened back to `RuntimeError` (a real torch or CUDA failure would then print
    `refused:` and exit 2 instead of surfacing), or `reads.ReadRefused` no longer caught (a refused read would be a traceback)."""
    from pokerlm.distill import __main__ as cli
    from pokerlm.distill import reads

    def boom(args):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    def refused(args):
        raise reads.ReadRefused("T was already read as a verdict for tier 1000, seed 0")

    monkeypatch.setattr(cli, "cmd_campaign", boom)
    with pytest.raises(RuntimeError, match="CUDA"):
        cli.main(["campaign", "verdict"])
    assert "refused:" not in capsys.readouterr().err
    monkeypatch.setattr(cli, "cmd_campaign", refused)
    assert cli.main(["campaign", "verdict"]) == 2
    assert "refused: T was already read" in capsys.readouterr().err
