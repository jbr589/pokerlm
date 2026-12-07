"""Tests of the campaign script of the weight-editing experiment (phase 4 code, not a judge).

The campaign is run here **blank**, on a fabricated data directory and a tiny model: nothing is
computed on the real sealed test set. What is checked: the refusals (a frozen file without both arms
stops everything before any job and before any read of `E`), the plan of the jobs and its idempotence,
and that the only job that reads `E` goes through `scores.read_E` and logs its read.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tomllib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "weight-edit"

E_CONFIG = {"rank": 8, "lam": 1.0}
F_CONFIG = {"lr": 3e-4, "replay_frac": 0.5}


@pytest.fixture
def data_dir(tmp_path) -> Path:
    """A fabricated data directory: the committed pre-registration and calibration, a fake sealed set of 3 items."""
    d = tmp_path / "data"
    (d / "splits").mkdir(parents=True)
    for name in ("preregistration.toml", "calibration.toml"):
        shutil.copy(DATA / name, d / name)
    prompts = [f"[NLH] [CASH] [200BB] [HU] [HERO] SB {c1} {c2} [PREFLOP]" for c1, c2 in
               (("Ah", "Kd"), ("7h", "2d"), ("Qs", "Jc"))]
    items = [{"id": f"e{i}", "cluster": f"k{i}", "family": "FA", "oracle": "continue", "prompt": p,
              "legal": ["f", "c", "r_2x", "a"]} for i, p in enumerate(prompts)]
    (d / "splits" / "E.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items), encoding="utf-8")
    return d


def _freeze(data_dir: Path, arms: dict) -> Path:
    from pokerlm.weightedit import arms as arms_module

    meta = {"preregistration": data_dir / "preregistration.toml", "calibration": data_dir / "calibration.toml"}
    for arm, config in arms.items():
        arms_module.freeze(data_dir / "arms" / "frozen.toml", arm, config, meta)
    return data_dir / "arms" / "frozen.toml"


def test_a_missing_frozen_file_is_refused(data_dir):
    from pokerlm.weightedit import campaign

    with pytest.raises(SystemExit) as exc:
        campaign.load_frozen(data_dir)
    assert exc.value.code == 2


@pytest.mark.parametrize("only", ["E", "F"])
def test_a_frozen_file_with_one_arm_only_is_refused_with_exit_code_2(only, data_dir, capsys):
    """The sealed set must not open on a half-frozen file."""
    from pokerlm.weightedit import campaign

    _freeze(data_dir, {only: E_CONFIG if only == "E" else F_CONFIG})
    with pytest.raises(SystemExit) as exc:
        campaign.load_frozen(data_dir)
    assert exc.value.code == 2
    assert "both arms" in capsys.readouterr().err


def test_a_frozen_file_written_from_other_files_is_refused(data_dir):
    from pokerlm.weightedit import campaign

    _freeze(data_dir, {"E": E_CONFIG, "F": F_CONFIG})
    (data_dir / "preregistration.toml").write_bytes((data_dir / "preregistration.toml").read_bytes() + b"# touched\n")
    with pytest.raises(SystemExit) as exc:
        campaign.load_frozen(data_dir)
    assert exc.value.code == 2


def test_the_run_command_refuses_before_any_job_and_never_reads_E(data_dir, tmp_path):
    from pokerlm.weightedit import campaign

    _freeze(data_dir, {"E": E_CONFIG})
    argv = ["run", "--checkpoint", str(tmp_path / "none.pt"), "--workdir", str(tmp_path / "work"),
            "--out", str(tmp_path / "runs"), "--data-dir", str(data_dir)]
    with pytest.raises(SystemExit) as exc:
        campaign.main(argv)
    assert exc.value.code == 2
    assert not (data_dir / "e-reads.jsonl").exists()
    assert not (tmp_path / "work").exists() and not (tmp_path / "runs").exists()


def test_the_plan_has_three_seeds_per_arm_and_the_reference(data_dir):
    from pokerlm.weightedit import campaign

    frozen = campaign.load_frozen(_freeze(data_dir, {"E": E_CONFIG, "F": F_CONFIG}).parents[1])
    stages = campaign.plan(frozen, [0, 1, 2])
    train = [j for j in stages["stage1"] if j["kind"] == "train"]
    assert sorted(j["name"] for j in train) == ["E-0", "E-1", "E-2", "F-0", "F-1", "F-2"]
    refs = [j for j in stages["stage1"] if j["name"] == "reference"]
    assert sorted(j["kind"] for j in refs) == ["guards", "score"]
    assert sorted((j["kind"], j["name"]) for j in stages["stage2"]) == sorted(
        (k, f"{a}-{s}") for a in "EF" for s in range(3) for k in ("score", "guards"))


def test_an_arm_frozen_as_failed_has_no_run(data_dir):
    from pokerlm.weightedit import campaign

    path = _freeze(data_dir, {"E": None, "F": F_CONFIG})
    stages = campaign.plan(campaign.load_frozen(path.parents[1]), [0, 1, 2])
    names = {j["name"] for s in stages.values() for j in s}
    assert names == {"reference", "F-0", "F-1", "F-2"}


def test_finished_jobs_are_skipped(data_dir, tmp_path):
    from pokerlm.weightedit import campaign

    frozen = campaign.load_frozen(_freeze(data_dir, {"E": E_CONFIG, "F": F_CONFIG}).parents[1])
    stages = campaign.plan(frozen, [0, 1, 2])
    out, work = tmp_path / "runs", tmp_path / "work"
    assert len(campaign.pending(stages["stage1"], out, work)) == len(stages["stage1"])
    (work / "runs" / "E-1").mkdir(parents=True)
    (work / "runs" / "E-1" / "train.json").write_text("{}", encoding="utf-8")
    left = campaign.pending(stages["stage1"], out, work)
    assert "E-1" not in {j["name"] for j in left if j["kind"] == "train"} and len(left) == len(stages["stage1"]) - 1


def test_the_scoring_job_reads_E_once_through_read_E_and_logs_it(data_dir, tmp_path):
    from dataclasses import asdict

    from pokerlm.model import build_model
    from pokerlm.weightedit import campaign, splits

    path = _freeze(data_dir, {"E": E_CONFIG, "F": F_CONFIG})
    work, out = tmp_path / "work", tmp_path / "runs"
    model = build_model(seed=0, dim=16, n_layers=2, n_heads=2, context_len=32, dropout=0.0)
    ckpt = work / "runs" / "E-0" / "model.ckpt"
    ckpt.parent.mkdir(parents=True)
    torch.save({"config": asdict(model.config), "model": model.state_dict()}, ckpt)
    args = argparse.Namespace(name="E-0", arm="E", seed=0, workdir=str(work), out=str(out), data_dir=str(data_dir),
                              checkpoint="unused", corpus_dir=None)
    cfg = splits.load_cfg(data_dir / "preregistration.toml")
    assert campaign._score_job(args, cfg) == 0
    lines = (out / "E-0" / "items.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "id,cluster,family,oracle,score_t08,score_t1" and len(lines) == 4
    logged = [json.loads(x) for x in (data_dir / "e-reads.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(logged) == 1 and logged[0]["command"] == "campaign score --name E-0"
    import hashlib

    assert logged[0]["frozen_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_campaign_module_has_no_other_door_to_E():
    """Static witness: the module never names the file of the sealed set; `scores.read_E` is its only door."""
    from pokerlm.weightedit import campaign

    text = Path(campaign.__file__).read_text(encoding="utf-8")
    assert "E.jsonl" not in text and "E_SET" not in text
    assert "read_E" in text


# ── exploratory variants: library functions only, never part of the verdict ──


def _tiny(**kw):
    from pokerlm.model import build_model

    params = dict(dim=16, n_layers=3, n_heads=2, context_len=32, dropout=0.1)
    params.update(kw)
    return build_model(seed=0, **params)


def _fold_items(n=8):
    ranks = "AKQJT98765432"
    return [{"id": f"i{i}", "cluster": f"k{i}", "oracle": "fold", "legal": ["f", "c", "r_2x", "a"],
             "prompt": f"[NLH] [CASH] [200BB] [HU] [HERO] SB {ranks[i % 13]}h {ranks[(i * 5 + 3) % 13]}d [PREFLOP]"}
            for i in range(n)]


def _ft_cfg():
    cfg = tomllib.loads((DATA / "preregistration.toml").read_text(encoding="utf-8"))
    cfg["recipe"]["ft"].update(epochs=2, batch=4, warmup_steps=1)
    return cfg


def test_finetune_of_one_fc2_changes_that_matrix_only_and_the_truncation_bounds_its_rank():
    from pokerlm.weightedit import arms
    from pokerlm.weightedit.meter import Meter

    cfg, model = _ft_cfg(), _tiny()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    draw = {"items": _fold_items()}
    tuned = arms.finetune_fc2(model, draw, cfg, {"lr": 3e-3, "replay_frac": 0.0}, 0, Meter(10**12), None, 1)
    changed = [k for k, v in tuned.state_dict().items() if not torch.equal(before[k], v)]
    assert changed == [arms.fc2_name(1)]
    cut = arms.truncate_fc2_update(model, tuned, 1, 2)
    delta = cut.state_dict()[arms.fc2_name(1)].double() - before[arms.fc2_name(1)].double()
    s = torch.linalg.svdvals(delta)
    assert s[0] > 0 and int((s > 1e-5 * s[0]).sum()) <= 2
    assert [k for k, v in cut.state_dict().items() if not torch.equal(before[k], v)] == [arms.fc2_name(1)]


def test_neighbour_layer_and_matched_epochs():
    from pokerlm.weightedit import arms

    assert arms.neighbour_layer(0, 6) == 1 and arms.neighbour_layer(5, 6) == 4
    assert arms.matched_epochs(1.0e12, 2.0e12, 20) == 10
    assert arms.matched_epochs(1.0, 2.0e12, 20) == 1


# ── closing the gaps found by the review: real code paths, seeds, the core of each arm ───────────────────────


def _arm_cfg():
    cfg = tomllib.loads((DATA / "preregistration.toml").read_text(encoding="utf-8"))
    cfg["recipe"]["ft"].update(epochs=2, batch=4, warmup_steps=1)
    return cfg


def test_the_arms_module_never_names_the_sealed_file_and_the_caps_are_wired():
    from pokerlm.weightedit import arms

    assert "E.jsonl" not in Path(arms.__file__).read_text(encoding="utf-8")
    cfg = _arm_cfg()
    assert arms._sub_meter(cfg).cap_flops == cfg["budget"]["b_run_flops"] != cfg["budget"]["b_grid_flops"]


def test_a_run_over_its_cap_is_a_failed_run_and_inside_it_is_not():
    from pokerlm.weightedit import arms

    cfg = _arm_cfg()
    model, failed_cfg = _tiny(), _arm_cfg()
    failed_cfg["budget"]["b_run_flops"] = 1000
    run = lambda m: arms.run_arm("F", model, {"items": _fold_items()}, [], cfg, {"lr": 3e-3, "replay_frac": 0.0}, 0, m)
    new, meter, failed = arms.run_capped(failed_cfg, run)
    assert new is None and failed and meter.cap_flops == 1000
    new, meter, failed = arms.run_capped(cfg, run)
    assert new is not None and not failed and 0 < meter.total <= cfg["budget"]["b_run_flops"]


def test_the_default_seeds_of_the_run_command_are_the_three_pre_registered_ones(data_dir, tmp_path, monkeypatch):
    from pokerlm.weightedit import campaign, measure

    _freeze(data_dir, {"E": E_CONFIG, "F": F_CONFIG})
    monkeypatch.setattr(measure, "verify_checkpoint", lambda *a, **k: None)
    seen = []
    monkeypatch.setattr(campaign, "_run_stage", lambda jobs, args: seen.extend(jobs) or [])
    argv = ["run", "--checkpoint", "x", "--workdir", str(tmp_path / "w"), "--out", str(tmp_path / "o"),
            "--data-dir", str(data_dir)]
    assert campaign.main(argv) == 0
    assert sorted({j["seed"] for j in seen if j["arm"]}) == [0, 1, 2]
    with pytest.raises(SystemExit) as exc:
        campaign.main(argv + ["--seeds", "0,1"])
    assert exc.value.code == 2


def _val_fake(n=6, length=12):
    import numpy as np

    hands = [[int(x) for x in np.random.default_rng(i).integers(5, 150, size=length)] for i in range(n)]
    return {"keys": [f"h{i}" for i in range(n)], "owner": list(range(n)), "hands": hands}


def _grid_sets(cfg):
    base = lambda name: [json.loads(l) for l in (DATA / "splits" / f"{name}.jsonl").read_text().splitlines() if l]
    return {"V": base("V")[:30], "V2": base("V2")[:10], "O": base("O")[:20], "val": _val_fake()}


def test_the_grid_measure_gives_the_four_hard_guards_and_g2_has_both_parts():
    from pokerlm.weightedit import arms

    cfg = _arm_cfg()
    ref, other = _tiny(dropout=0.0), _tiny(dropout=0.0)
    other.blocks[2].mlp.fc2.weight.data.normal_(0, 3.0)
    other.lm_head.weight.data.mul_(40.0)
    sets = _grid_sets(cfg)
    measure = arms.GridMeasure(ref, cfg)
    base = measure(ref, sets)
    got = measure(other, sets)
    assert set(base["guards"]) == set(got["guards"]) == {"G0", "G0b", "G1", "G2"}
    assert base["guards"]["G2"] == 0.0 and got["guards"]["G2"] > 0
    # G2 is the mean of the two parts, recomputed here independently
    import numpy as np

    from pokerlm.eval import model_prob_fn
    from pokerlm.weightedit.measure import _val_pass

    fam = cfg["default"]["family"]
    prompts = [it["prompt"] for it in sets["O"] if it["family"] != fam]
    p_ref, p_arm = model_prob_fn(ref)(prompts), model_prob_fn(other)(prompts)
    m_o = float((p_ref * (np.log(p_ref) - np.log(p_arm))).sum(axis=1).mean())
    vp = _val_pass(other, ref, sets["val"])
    m_c = float(vp["kl"].sum() / vp["pos"].sum())
    assert m_c > 0 and m_o > 0 and got["guards"]["G2"] == pytest.approx(0.5 * (m_o + m_c), rel=1e-6)
    assert got["guards"]["G1"] != base["guards"]["G1"]


def _batch_runs(monkeypatch, dropout, replay_frac, fixed_order):
    from pokerlm.weightedit import finetune
    from pokerlm.weightedit.meter import Meter

    if fixed_order:
        real = finetune.batch_order
        monkeypatch.setattr(finetune, "batch_order", lambda n, b, e, seed: real(n, b, e, 0))
    cfg = _arm_cfg()
    recipe = dict(cfg["recipe"]["ft"], lr=3e-3, replay_frac=replay_frac)
    seqs = [[1, 5 + i % 9, 6 + i % 5, 7, 8 + i % 3, 9, 10, 11] for i in range(30)]
    outs = []
    for seed in (3, 4):
        new = finetune.run(_tiny(dropout=dropout), _fold_items(), recipe, Meter(10**12), seed, seqs)
        outs.append(torch.cat([p.detach().flatten() for p in new.parameters()]))
    return torch.equal(outs[0], outs[1])


def test_the_seed_drives_each_source_of_randomness_on_its_own(monkeypatch):
    # dropout masks only (order fixed, no replay), order only (no dropout, no replay), replay only (no dropout)
    assert not _batch_runs(monkeypatch, dropout=0.3, replay_frac=0.0, fixed_order=True)
    monkeypatch.undo()
    assert not _batch_runs(monkeypatch, dropout=0.0, replay_frac=0.0, fixed_order=False)
    monkeypatch.undo()
    assert not _batch_runs(monkeypatch, dropout=0.0, replay_frac=0.5, fixed_order=True)


def test_the_covariance_sample_depends_on_the_seed_and_is_the_float64_mean_of_the_activations():
    from pokerlm.weightedit import arms

    model = _tiny(dropout=0.0)
    seqs = [[1] + [int(x) for x in torch.randint(5, 150, (11,), generator=torch.Generator().manual_seed(i))] for i in range(40)]
    a = arms.corpus_covariance(model, 1, seqs, 100, 1)
    assert a.dtype == torch.float64 and a.shape == (64, 64) and torch.allclose(a, a.T)
    assert not torch.equal(a, arms.corpus_covariance(model, 1, seqs, 100, 2))
    # all positions used: the trace is the mean squared norm of the post-GELU activations, computed here
    acts = []
    handle = model.blocks[1].mlp.fc2.register_forward_pre_hook(lambda m, i: acts.append(i[0].detach().double()))
    with torch.no_grad():
        model(torch.tensor(seqs))
    handle.remove()
    x = acts[0].reshape(-1, 64)
    full = arms.corpus_covariance(model, 1, seqs, 10**6, 1)
    torch.testing.assert_close(torch.trace(full), (x ** 2).sum() / x.shape[0], rtol=1e-6, atol=0)


def test_the_edit_applies_rank_and_lam_charges_the_solve_and_the_shift_knobs_matter():
    from pokerlm.weightedit import arms
    from pokerlm.weightedit.meter import Meter, solve_flops

    cfg = _arm_cfg()
    cfg["recipe"]["edit"].update(target_steps=3, cov_positions=40)
    model, items = _tiny(dropout=0.0), _fold_items(8)
    corpus = [[1] + [int(x) for x in torch.randint(5, 150, (11,), generator=torch.Generator().manual_seed(i))] for i in range(40)]
    meter = Meter(10**13)
    prep = arms.prepare_edit(model, {"items": items, "target": items}, items, cfg, 0, meter, corpus, layer=1)
    low = arms.apply_edit(model, prep, {"rank": 2, "lam": 1.0}, meter)
    assert meter.report()["by_name"]["solve"] >= solve_flops(64, 16)
    delta = low.blocks[1].mlp.fc2.weight.double() - model.blocks[1].mlp.fc2.weight.double()
    s = torch.linalg.svdvals(delta)
    assert int((s > 1e-5 * s[0]).sum()) <= 2
    other = arms.apply_edit(model, prep, {"rank": 2, "lam": 100.0}, Meter(10**13))
    assert not torch.equal(low.blocks[1].mlp.fc2.weight, other.blocks[1].mlp.fc2.weight)
    # the shifts: more steps move the oracle class further, a heavy l2 keeps them small
    def p_fold(steps, l2):
        e = dict(cfg["recipe"]["edit"], target_steps=steps, target_l2=l2)
        keys, shifts = arms.compute_shifts(model, items, 1, e)
        return float(shifts.norm())
    assert p_fold(8, 0.01) > p_fold(1, 0.01)
    assert p_fold(8, 10.0) < p_fold(8, 0.01)


def test_locate_pairs_take_the_nearest_equity_and_locate_uses_the_played_temperature():
    from pokerlm.eval import model_prob_fn
    from pokerlm.weightedit import arms, locate, metrics

    targets = [{"id": "t", "equity": 0.40, "prompt": "p"}]
    pool = [{"id": "b", "equity": 0.10, "prompt": "far"}, {"id": "a", "equity": 0.45, "prompt": "near"},
            {"id": "c", "equity": 0.35, "prompt": "tie"}]
    assert arms.locate_pairs(targets, pool) == [(targets[0], "near")]  # tie 0.05 / 0.05: smaller id
    model, items = _tiny(dropout=0.0), _fold_items(6)
    out = locate.locate(model, [(it, it["prompt"]) for it in items])
    assert out["baseline"] == pytest.approx(metrics.target_score(model_prob_fn(model), items, 0.8), abs=1e-9)


def test_the_class_loss_ignores_illegal_tokens_and_the_schedule_has_its_shape(monkeypatch):
    from pokerlm.lang.vocab import TOKEN_TO_ID, VOCAB_SIZE
    from pokerlm.weightedit import finetune
    from pokerlm.weightedit._common import class_nll
    from pokerlm.weightedit.meter import Meter

    logits = torch.zeros(1, VOCAB_SIZE)
    legal = torch.zeros(1, VOCAB_SIZE, dtype=torch.bool)
    for t in ("f", "c"):
        legal[0, TOKEN_TO_ID[t]] = True
    label = torch.zeros_like(legal)
    label[0, TOKEN_TO_ID["f"]] = True
    base = class_nll(logits, legal, label)
    logits[0, TOKEN_TO_ID["a"]] = 50.0  # an illegal token with a huge logit
    assert torch.allclose(class_nll(logits, legal, label), base) and float(base) == pytest.approx(0.6931, abs=1e-3)
    lr = [finetune.learning_rate(i, 200, 1.0, 10) for i in range(200)]
    assert lr[0] == pytest.approx(0.1) and lr[9] == pytest.approx(1.0)
    assert lr[-1] == pytest.approx(0.1) and all(a >= b - 1e-12 for a, b in zip(lr[9:], lr[10:]))
    # train mode and global clipping are really used
    modes, clips = [], []
    real_clone = finetune.clone_eval

    def spy(model):
        new = real_clone(model)
        new.register_forward_hook(lambda m, i, o: modes.append(m.training))
        return new

    monkeypatch.setattr(finetune, "clone_eval", spy)
    real_clip = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda p, m, *a, **k: clips.append(m) or real_clip(p, m, *a, **k))
    cfg = _arm_cfg()
    finetune.run(_tiny(), _fold_items(), dict(cfg["recipe"]["ft"], lr=3e-3, replay_frac=0.0), Meter(10**12), 0)
    assert modes and all(modes) and clips and set(clips) == {cfg["recipe"]["ft"]["grad_clip"]}
