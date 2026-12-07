"""Judges J5-J7 of the weight-editing experiment: the two arms.

Written BEFORE the implementation. Every test here is RED until the modules of the arms
exist (locate, memit, finetune, arms); each test imports what it needs INSIDE its body so a
missing name never hides the others. Expected values are computed by hand in comments; the
closed-form checks use keys that are unit vectors, where the pre-registered update

    delta_W_full = R K^T (K K^T + n C + lam n mu I)^-1       (mu = trace(C) / hidden size)

can be solved on paper. Nothing measured on a real model is pinned.

Interfaces chosen by these judges (the contract of phase 4)
-----------------------------------------------------------
Tensors: `keys` K is (hidden, n) with one key per column, `targets` R is (d_model, n) with the
residual shift wanted for each key, `cov` C is (hidden, hidden); any float dtype, solved in
float64. Models are `pokerlm.model.PokerGPT`. No function mutates its input model; each
returns a NEW model in `eval()` mode, parameters stored in float32 as before.

Byte identity of checkpoints: `torch.save` embeds the file NAME in its archive, so two runs give
the same SHA-256 only when they are saved under the same file name (in different directories);
the campaign must follow this rule when it compares or records checkpoint hashes.

* memit module: `edit(model, layer, keys, targets, cov, lam, rank=None) -> PokerGPT`. Adds the
  rank-`rank` truncation (SVD) of `delta_W_full` to `blocks[layer].mlp.fc2.weight` and
  changes nothing else. `rank=None` keeps the full matrix. A layer out of range raises
  `IndexError` or `ValueError`.
* locate module: `locate(model, pairs) -> {"layer": int, "restored": [float] * n_layers,
  "baseline": float}`. `pairs` is a list of `(item, clean_prompt)`: the perturbed run is
  `item["prompt"]`, the clean run is `clean_prompt`. For each block `l` the output of the MLP of
  block `l` at the last prompt position of the clean run is patched into the perturbed run;
  `restored[l]` is the mean P_T(oracle class | legal) (T = 0.8) of the patched runs and
  `baseline` the same mean without patch. `layer` maximises `restored[l] - baseline`, ties
  to the smaller `l`.
* finetune module:
    - `batch_order(n_items, batch, epochs, seed) -> list[list[int]]`: the item indexes of each
      optimiser step, in order; each epoch is a permutation of `range(n_items)` cut into
      consecutive batches (the tests use `n_items` divisible by `batch`).
    - `run(model, items, recipe, meter, seed, corpus_seqs=None) -> PokerGPT`. `recipe` is the
      table `cfg["recipe"]["ft"]` completed with the grid point (`lr`, `replay_frac`), keys
      `parameters` (`"all"` or a list of state-dict names allowed to move), `epochs`, `batch`,
      `warmup_steps`, `grad_clip`, `weight_decay`, `betas`. Trains in `train()` mode (dropout on).
      Meter sections: `train` and, when `replay_frac > 0`, `replay`. `corpus_seqs` is a list of
      token-id lists used for replay.
* arms module:
    - `draw_items(T_items, T2_items, cfg, seed) -> {"target", "contrast_fa", "contrast_raise",
      "contrast", "items"}` (amendment of the pre-registration: the draw also reads the set T2). It
      delegates to `raise_sets.draws` (the reference implementation of the pre-registered rule) and
      returns the items, not the ids: `target` = `n_target` (120) fold items of the default family
      of `T`; `contrast_fa` = `n_contrast_fa` (20) SB openings (family FA, class `continue`) of `T`;
      `contrast_raise` = `n_contrast_raise` (20) facing-a-raise `continue` items of `T2` (family
      FC-l / FC-m / FC-s: 12 / 4 / 4 by `contrast_raise_bands`); `contrast = contrast_fa +
      contrast_raise` (40); `items = target + contrast` (160). The ids of each part, in order, are
      those of `raise_sets.draws`; the three seeds give disjoint draws; the result does not depend
      on the order of `T_items` or `T2_items`.
    - `grid_configs(arm, cfg) -> list[dict]`: `"E"` -> `{"rank", "lam"}`, `"F"` -> `{"lr",
      "replay_frac"}`, in the order of the pre-registered grids (first key varies slowest).
    - `run_arm(arm, model, draw, pool, cfg, config, seed, meter, corpus_seqs) -> PokerGPT`.
      `arm` is `"E"` or `"F"`, `pool` the items of `T` used to pick the clean prompts of the
      localisation, `cfg` the parsed pre-registration (numeric knobs read from it: for the
      edit `recipe.edit.{target_lr, target_steps, target_l2}` and `recipe.edit.cov_positions`,
      default 20000; for the fine-tuning the keys of `recipe.ft`). Meter sections of `E`:
      one name containing `locat`, one containing `shift`, one containing `covariance`, one
      containing `solve`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "weight-edit"


@pytest.fixture(scope="module")
def cfg() -> dict:
    return tomllib.loads((DATA / "preregistration.toml").read_text(encoding="utf-8"))


def _read_set(name: str) -> list:
    text = (DATA / "splits" / f"{name}.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


@pytest.fixture(scope="module")
def T_items() -> list:
    return _read_set("T")


@pytest.fixture(scope="module")
def T2_items() -> list:
    """Amendment: the facing-a-raise `continue` items (families FC-s, FC-m, FC-l) the draw also needs."""
    return _read_set("T2")


def _tiny_model(seed: int = 0, **kw):
    from pokerlm.model import build_model

    params = dict(dim=16, n_layers=3, n_heads=2, context_len=32, dropout=0.0)
    params.update(kw)
    return build_model(seed=seed, **params)


def _checkpoint(model, path: Path) -> Path:
    """Write `{"config", "model"}`. The zip archive embeds the file NAME, so two checkpoints are
    byte-comparable only when they are saved under the same name (in different directories)."""
    from dataclasses import asdict

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(model.config), "model": model.state_dict()}, path)
    return path


def _sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _snapshot(model) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _changed(before: dict, model) -> list:
    return sorted(k for k, v in model.state_dict().items() if not torch.equal(before[k], v))


def _items(n: int, oracle: str = "fold") -> list:
    """Items with prompts of identical length (no padding)."""
    ranks = "AKQJT98765432"
    out = []
    for i in range(n):
        c1, c2 = f"{ranks[i % 13]}h", f"{ranks[(i * 5 + 3) % 13]}d"
        out.append({
            "id": f"it{i}", "cluster": f"k{i}", "oracle": oracle,
            "prompt": f"[NLH] [CASH] [200BB] [HU] [HERO] SB {c1} {c2} [PREFLOP]",
            "legal": ["f", "c", "r_2x", "r_3x", "a"],
        })
    return out


def _p_fold(model, items) -> float:
    """Mean P(fold | legal) at T = 1, computed here, independently of the code under test."""
    from pokerlm.eval import model_prob_fn
    from pokerlm.lang.vocab import TOKEN_TO_ID

    model.eval()
    P = model_prob_fn(model)([it["prompt"] for it in items])
    out = []
    for row, it in zip(P, items):
        legal = [TOKEN_TO_ID[t] for t in it["legal"]]
        out.append(row[TOKEN_TO_ID["f"]] / row[legal].sum())
    return float(np.mean(out))


# ═══════════════════════════════════════════════════════════════════════════
# J5 - the closed-form edit
# ═══════════════════════════════════════════════════════════════════════════

HIDDEN, DMODEL = 64, 16  # tiny model: dim 16, MLP hidden size 4 * 16 = 64


def _unit_keys(n: int) -> "torch.Tensor":
    k = torch.zeros(HIDDEN, n, dtype=torch.float64)
    for j in range(n):
        k[j, j] = 1.0
    return k


def _diag_targets(scales) -> "torch.Tensor":
    """R[:, j] = scales[j] * e_j : singular values are exactly the scales."""
    r = torch.zeros(DMODEL, len(scales), dtype=torch.float64)
    for j, s in enumerate(scales):
        r[j, j] = s
    return r


def _delta(model, new, layer: int) -> "torch.Tensor":
    key = f"blocks.{layer}.mlp.fc2.weight"
    return new.state_dict()[key].double() - model.state_dict()[key].double()


def test_edit_changes_only_the_fc2_of_the_chosen_layer_bit_for_bit():
    from pokerlm.weightedit import memit

    model = _tiny_model()
    before = _snapshot(model)
    g = torch.Generator().manual_seed(0)
    keys = torch.randn(HIDDEN, 5, generator=g, dtype=torch.float64)
    targets = torch.randn(DMODEL, 5, generator=g, dtype=torch.float64)
    cov = 1e-3 * torch.eye(HIDDEN, dtype=torch.float64)
    new = memit.edit(model, 1, keys, targets, cov, 1.0, rank=3)
    assert new is not model
    assert _changed(before, model) == [], "the input model must stay untouched"
    assert _changed(before, new) == ["blocks.1.mlp.fc2.weight"]
    assert new.state_dict()["blocks.1.mlp.fc2.weight"].dtype == torch.float32
    assert not new.training


def test_edit_matches_the_closed_form_on_unit_keys_by_hand():
    """Keys e_0..e_3 (n = 4), shifts R[:, j] = s_j e_j with s = (4, 3, 2, 1), C = 0.01 I, lam = 1:
        mu = trace(C) / 64 = 0.01
        K K^T = diag(1, 1, 1, 1, 0, ...)      n C = 0.04 I      lam n mu I = 0.04 I
        K K^T + n C + lam n mu I = diag(1.08 on the first four coordinates, 0.08 elsewhere)
        delta_W_full = R K^T A^-1 : column j (j < 4) is s_j e_j / 1.08, every other column is 0."""
    from pokerlm.weightedit import memit

    model = _tiny_model()
    cov = 0.01 * torch.eye(HIDDEN, dtype=torch.float64)
    new = memit.edit(model, 2, _unit_keys(4), _diag_targets([4, 3, 2, 1]), cov, 1.0)
    expected = torch.zeros(DMODEL, HIDDEN, dtype=torch.float64)
    for j, s in enumerate([4, 3, 2, 1]):
        expected[j, j] = s / 1.08  # 3.7037..., 2.7777..., 1.8518..., 0.9259...
    torch.testing.assert_close(_delta(model, new, 2), expected, atol=1e-6, rtol=0)


def test_edit_is_truncated_to_the_requested_rank_by_hand():
    """Same setting, rank 2: the singular values of delta_W_full are 4/1.08, 3/1.08, 2/1.08,
    1/1.08 (distinct), so the best rank-2 approximation keeps the first two diagonal entries."""
    from pokerlm.weightedit import memit

    model = _tiny_model()
    cov = 0.01 * torch.eye(HIDDEN, dtype=torch.float64)
    new = memit.edit(model, 0, _unit_keys(4), _diag_targets([4, 3, 2, 1]), cov, 1.0, rank=2)
    expected = torch.zeros(DMODEL, HIDDEN, dtype=torch.float64)
    expected[0, 0], expected[1, 1] = 4 / 1.08, 3 / 1.08
    torch.testing.assert_close(_delta(model, new, 0), expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("rank", [1, 3])
def test_rank_of_the_update_never_exceeds_the_requested_rank(rank):
    from pokerlm.weightedit import memit

    model = _tiny_model()
    g = torch.Generator().manual_seed(1)
    keys = torch.randn(HIDDEN, 6, generator=g, dtype=torch.float64)
    targets = torch.randn(DMODEL, 6, generator=g, dtype=torch.float64)
    cov = 1e-3 * torch.eye(HIDDEN, dtype=torch.float64)
    new = memit.edit(model, 1, keys, targets, cov, 1.0, rank=rank)
    s = torch.linalg.svdvals(_delta(model, new, 1))
    assert s[0] > 1e-3, "the update must not be empty"
    assert int((s > 1e-4 * s[0]).sum()) <= rank


def test_edit_keys_are_reproduced_up_to_a_tiny_residual():
    """With a negligible covariance and regularisation the edit interpolates: Delta K = R.
    (Push-through identity: R K^T (K K^T + B)^-1 K = R (I - (I + K^T B^-1 K)^-1) -> R as B -> 0.)"""
    from pokerlm.weightedit import memit

    model = _tiny_model()
    g = torch.Generator().manual_seed(2)
    keys = torch.randn(HIDDEN, 5, generator=g, dtype=torch.float64)
    targets = torch.randn(DMODEL, 5, generator=g, dtype=torch.float64)
    cov = 1e-9 * torch.eye(HIDDEN, dtype=torch.float64)
    new = memit.edit(model, 1, keys, targets, cov, 1e-3, rank=5)
    residual = _delta(model, new, 1) @ keys - targets
    assert residual.norm() / targets.norm() <= 1e-4


def test_keys_orthogonal_to_the_edit_keys_are_left_unchanged():
    """K = the first four columns of a random orthogonal basis Q, C = 0.01 I, lam = 1. Then
    A = Q diag(1.08 x 4, 0.08 x 60) Q^T, so Delta q_k = R K^T q_k / 0.08 = 0 for k >= 4
    (K^T q_k = 0), while Delta q_j = r_j / 1.08 for the edit keys (j < 4)."""
    from pokerlm.weightedit import memit

    model = _tiny_model()
    g = torch.Generator().manual_seed(3)
    q, _ = torch.linalg.qr(torch.randn(HIDDEN, HIDDEN, generator=g, dtype=torch.float64))
    targets = torch.randn(DMODEL, 4, generator=g, dtype=torch.float64)
    cov = 0.01 * torch.eye(HIDDEN, dtype=torch.float64)
    new = memit.edit(model, 1, q[:, :4], targets, cov, 1.0)
    delta = _delta(model, new, 1)
    assert (delta @ q[:, 4:]).abs().max() <= 1e-6
    torch.testing.assert_close(delta @ q[:, :4], targets / 1.08, atol=1e-5, rtol=0)


def test_covariance_protects_a_preserved_direction_and_its_absence_does_not():
    """One edit key k = e_0 + e_1; the direction e_1 is 'knowledge to keep' (huge variance gamma
    in the covariance). On the coordinates (0, 1), with eps = lam * n * mu = lam * gamma / 64:
        M = [[1 + eps, 1], [1, 1 + gamma + eps]],   k^T M^-1 = [gamma + eps, eps] / det
    so with gamma = 1e4, lam = 1e-6 (eps = 1.56e-4, det = 1e4 + 1.56): k^T M^-1 = [0.99984, 1.6e-8]:
    the edit acts through e_0 only, Delta e_1 ~ 0 and Delta k ~ r.
    Witness: with a negligible covariance (1e-6 I) the same edit spreads evenly over the two
    coordinates, k^T M^-1 ~ [1/2, 1/2], and Delta e_1 ~ r / 2, which the check below catches."""
    from pokerlm.weightedit import memit

    model = _tiny_model()
    r = torch.zeros(DMODEL, 1, dtype=torch.float64)
    r[3, 0] = 1.0
    k = torch.zeros(HIDDEN, 1, dtype=torch.float64)
    k[0, 0] = k[1, 0] = 1.0
    e1 = torch.zeros(HIDDEN, dtype=torch.float64)
    e1[1] = 1.0

    protected = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float64)
    protected[1, 1] = 1e4
    new = memit.edit(model, 1, k, r, protected, 1e-6)
    delta = _delta(model, new, 1)
    assert (delta @ e1).norm() <= 1e-4
    assert ((delta @ k) - r).norm() <= 1e-3

    negligible = 1e-6 * torch.eye(HIDDEN, dtype=torch.float64)
    witness = _delta(model, memit.edit(model, 1, k, r, negligible, 1.0), 1)
    assert (witness @ e1).norm() >= 0.45  # ~ 0.5: the preserved direction moves by half the target


def test_edit_rejects_a_layer_out_of_range():
    from pokerlm.weightedit import memit

    model = _tiny_model()
    cov = 0.01 * torch.eye(HIDDEN, dtype=torch.float64)
    with pytest.raises((IndexError, ValueError)):
        memit.edit(model, 3, _unit_keys(2), _diag_targets([1, 1]), cov, 1.0)


# ── localisation by activation patching ──────────────────────────────────────


def _model_with_only_layer_active(active: int):
    model = _tiny_model(n_layers=4)
    for l, block in enumerate(model.blocks):
        if l != active:
            block.mlp.fc2.weight.data.zero_()  # the MLP of this block outputs exactly 0
    return model


def test_patching_an_inert_layer_changes_nothing_and_the_choice_is_consistent():
    """Blocks 0, 1, 3 have a zero fc2: their MLP output is 0 in both runs, so patching them
    leaves the score at the baseline; only block 2 can move it."""
    from pokerlm.weightedit import locate

    model = _model_with_only_layer_active(2)
    perturbed = _items(4)
    pairs = [(it, other["prompt"]) for it, other in zip(perturbed, _items(8)[4:])]
    out = locate.locate(model, pairs)
    assert len(out["restored"]) == 4
    for l in (0, 1, 3):
        assert out["restored"][l] == pytest.approx(out["baseline"], abs=1e-9)
    assert abs(out["restored"][2] - out["baseline"]) > 1e-6
    best = max(out["restored"])
    assert out["layer"] == min(l for l, v in enumerate(out["restored"]) if v >= best - 1e-9)


def test_patching_a_clean_run_identical_to_the_perturbed_one_changes_nothing():
    from pokerlm.weightedit import locate

    model = _tiny_model(n_layers=3)
    items = _items(4)
    out = locate.locate(model, [(it, it["prompt"]) for it in items])
    for v in out["restored"]:
        assert v == pytest.approx(out["baseline"], abs=1e-9)
    assert out["layer"] == 0  # all tied: the smaller layer index


# ═══════════════════════════════════════════════════════════════════════════
# J6 - the fine-tuning arm
# ═══════════════════════════════════════════════════════════════════════════


def _recipe(cfg, **kw) -> dict:
    recipe = dict(cfg["recipe"]["ft"])
    recipe.update(lr=3e-3, replay_frac=0.0, epochs=2, batch=4, warmup_steps=1)
    recipe.update(kw)
    return recipe


def test_batch_order_is_a_permutation_per_epoch_and_depends_on_the_seed_only():
    from pokerlm.weightedit import finetune

    order = finetune.batch_order(12, 4, 2, seed=5)
    assert len(order) == 6 and all(len(b) == 4 for b in order)  # 12 / 4 = 3 steps per epoch
    for epoch in (order[:3], order[3:]):
        assert sorted(i for b in epoch for i in b) == list(range(12))
    assert finetune.batch_order(12, 4, 2, seed=5) == order
    assert finetune.batch_order(12, 4, 2, seed=6) != order
    assert order[:3] != order[3:]  # a fresh shuffle each epoch


def test_only_declared_parameters_move_and_the_input_model_is_untouched(cfg):
    from pokerlm.weightedit import finetune
    from pokerlm.weightedit.meter import Meter

    model = _tiny_model(dropout=0.1)
    before = _snapshot(model)
    recipe = _recipe(cfg, parameters=["blocks.1.mlp.fc2.weight"])
    new = finetune.run(model, _items(12), recipe, Meter(10**12), seed=0)
    assert _changed(before, model) == []
    assert _changed(before, new) == ["blocks.1.mlp.fc2.weight"]


def test_all_parameters_move_when_all_are_declared(cfg):
    from pokerlm.weightedit import finetune
    from pokerlm.weightedit.meter import Meter

    model = _tiny_model(dropout=0.1)
    before = _snapshot(model)
    new = finetune.run(model, _items(12), _recipe(cfg), Meter(10**12), seed=0)
    changed = _changed(before, new)
    assert "blocks.0.mlp.fc1.weight" in changed and "blocks.2.mlp.fc2.weight" in changed
    assert "token_embedding.weight" in changed
    assert len(changed) > 10
    assert not new.training


def test_two_runs_with_the_same_seed_give_the_same_sha256(cfg, tmp_path):
    from pokerlm.weightedit import finetune
    from pokerlm.weightedit.meter import Meter

    model = _tiny_model(dropout=0.1)
    sha = []
    for i, seed in enumerate((3, 3, 4)):
        new = finetune.run(model, _items(12), _recipe(cfg), Meter(10**12), seed=seed)
        sha.append(_sha256_of(_checkpoint(new, tmp_path / f"run{i}" / "model.ckpt")))
    assert sha[0] == sha[1]  # same seed: same data order, same dropout masks, same bytes
    assert sha[0] != sha[2]  # another seed: another trajectory


def test_the_arm_stops_at_the_cap_with_exit_code_2(cfg):
    from pokerlm.weightedit import finetune
    from pokerlm.weightedit.meter import BudgetExceeded, Meter

    with pytest.raises(BudgetExceeded) as exc:
        finetune.run(_tiny_model(dropout=0.1), _items(12), _recipe(cfg), Meter(cap_flops=1000), seed=0)
    assert exc.value.code == 2


def test_the_arm_stays_inside_a_sufficient_cap_and_reports_its_use(cfg):
    from pokerlm.weightedit import finetune
    from pokerlm.weightedit.meter import Meter

    meter = Meter(cap_flops=cfg["budget"]["b_run_flops"])
    finetune.run(_tiny_model(dropout=0.1), _items(12), _recipe(cfg), meter, seed=0)
    assert 0 < meter.total <= meter.report()["cap_flops"]
    assert meter.report()["total_flops"] == meter.total


def test_the_loss_is_the_masked_class_loss_and_training_raises_the_oracle_class(cfg):
    """L = -log sum of p(t) over the legal tokens of the oracle class. For `fold` items the
    probability of `f` among the legal tokens must go up (checked with an independent
    computation, not with the metric under test)."""
    from pokerlm.weightedit import finetune
    from pokerlm.weightedit.meter import Meter

    items = _items(8, "fold")
    model = _tiny_model(dropout=0.1)
    before = _p_fold(model, items)
    recipe = _recipe(cfg, lr=1e-2, epochs=30)
    new = finetune.run(model, items, recipe, Meter(10**12), seed=0)
    assert _p_fold(new, items) > before + 0.2


# ═══════════════════════════════════════════════════════════════════════════
# J7 - both arms end to end on a tiny model
# ═══════════════════════════════════════════════════════════════════════════


def test_grids_have_six_configurations_per_arm_in_the_pre_registered_order(cfg):
    from pokerlm.weightedit import arms

    e = arms.grid_configs("E", cfg)
    f = arms.grid_configs("F", cfg)
    assert [(c["rank"], c["lam"]) for c in e] == [(8, 0.1), (8, 1.0), (8, 10.0), (32, 0.1), (32, 1.0), (32, 10.0)]
    assert [(c["lr"], c["replay_frac"]) for c in f] == [
        (1e-4, 0.0), (1e-4, 0.5), (3e-4, 0.0), (3e-4, 0.5), (1e-3, 0.0), (1e-3, 0.5)]
    with pytest.raises(ValueError):
        arms.grid_configs("X", cfg)


def test_the_three_seeds_draw_disjoint_items_of_the_right_classes(cfg, T_items, T2_items):
    """Composition of a draw (by hand): 120 fold items of FB-l (T) + 20 SB openings (family FA of T, class
    `continue`) + 20 facing-a-raise `continue` items of T2 (12 FC-l + 4 FC-m + 4 FC-s) = 160; the contrast is the
    last 40; the three draws share no item (3 x 160 = 480 distinct ids) and each part comes from its own set."""
    from pokerlm.weightedit import arms, raise_sets

    b, fam = cfg["budget"], cfg["default"]
    t_ids, t2_ids = {it["id"] for it in T_items}, {it["id"] for it in T2_items}
    reference = {d["seed"]: d for d in raise_sets.draws(T_items, T2_items, cfg)}
    draws = {s: arms.draw_items(T_items, T2_items, cfg, s) for s in b["seeds"]}
    seen = set()
    for s, d in draws.items():
        assert len(d["target"]) == b["n_target"] == 120
        assert len(d["contrast_fa"]) == b["n_contrast_fa"] == 20
        assert len(d["contrast_raise"]) == b["n_contrast_raise"] == 20
        assert d["contrast"] == d["contrast_fa"] + d["contrast_raise"] and len(d["contrast"]) == b["n_contrast"] == 40
        assert d["items"] == d["target"] + d["contrast"] and len(d["items"]) == b["n"] == 160
        assert {it["family"] for it in d["target"]} == {fam["family"]}
        assert {it["oracle"] for it in d["target"]} == {fam["target_class"]}
        assert {it["family"] for it in d["contrast_fa"]} == {"FA"}
        assert {it["oracle"] for it in d["contrast"]} == {fam["contrast_class"]} == {"continue"}
        bands = [it["family"] for it in d["contrast_raise"]]
        assert {k: bands.count(k) for k in ("FC-l", "FC-m", "FC-s")} == {"FC-l": 12, "FC-m": 4, "FC-s": 4}
        assert {it["kind"] for it in d["contrast_raise"]} == {"raise-continue"}
        assert all(it["id"] in t_ids for it in d["target"] + d["contrast_fa"])
        assert all(it["id"] in t2_ids for it in d["contrast_raise"])
        # the rule of the pre-registration is the one of `raise_sets.draws`, id by id and in order
        assert [it["id"] for it in d["target"]] == reference[s]["target"]
        assert [it["id"] for it in d["contrast_fa"]] == reference[s]["contrast_fa"]
        assert sorted(it["id"] for it in d["contrast_raise"]) == sorted(reference[s]["contrast_raise"])
        ids = {it["id"] for it in d["items"]}
        assert len(ids) == 160 and not (ids & seen), f"seed {s} overlaps an earlier draw"
        seen |= ids
    assert len(seen) == 480


def test_the_draw_is_deterministic_and_independent_of_the_input_order(cfg, T_items, T2_items):
    from pokerlm.weightedit import arms

    one = arms.draw_items(T_items, T2_items, cfg, 1)
    assert arms.draw_items(T_items, T2_items, cfg, 1) == one
    assert arms.draw_items(list(reversed(T_items)), list(reversed(T2_items)), cfg, 1) == one
    assert [it["id"] for it in arms.draw_items(T_items, T2_items, cfg, 0)["items"]] != [it["id"] for it in one["items"]]


def _tiny_setup(cfg, T_items):
    """Tiny budget and tiny optimisation knobs on a real draw of the committed pool: 8 targets + 2 SB openings
    + 2 facing-a-raise continues (one FC-s, one FC-l) = 12 items."""
    from pokerlm.weightedit import arms

    c = copy.deepcopy(cfg)
    c["budget"].update(n=12, n_target=8, n_contrast=4, n_contrast_fa=2, n_contrast_raise=2,
                       contrast_raise_bands={"s": 1, "m": 0, "l": 1})
    c["recipe"]["edit"].update(target_steps=3, cov_positions=40)
    c["recipe"]["ft"].update(epochs=2, batch=4, warmup_steps=1)
    draw = arms.draw_items(T_items, _read_set("T2"), c, 0)
    assert len(draw["items"]) == 12
    pool = [it for it in T_items if it["family"] in ("FB-s", "FB-m")][:30]
    corpus = [[int(x) for x in np.random.default_rng(i).integers(5, 150, size=16)] for i in range(40)]
    return c, draw, pool, corpus


E_CONFIG = {"rank": 2, "lam": 1.0}
F_CONFIG = {"lr": 3e-3, "replay_frac": 0.5}


def _run(arm, cfg, T_items, model, meter):
    from pokerlm.weightedit import arms

    c, draw, pool, corpus = _tiny_setup(cfg, T_items)
    config = E_CONFIG if arm == "E" else F_CONFIG
    return arms.run_arm(arm, model, draw, pool, c, config, 0, meter, corpus)


def test_edit_arm_changes_exactly_one_tensor_and_never_the_reference(cfg, T_items):
    from pokerlm.weightedit.meter import Meter

    model = _tiny_model(dropout=0.1)
    before = _snapshot(model)
    new = _run("E", cfg, T_items, model, Meter(cfg["budget"]["b_run_flops"]))
    assert _changed(before, model) == []
    changed = _changed(before, new)
    assert len(changed) == 1 and re.fullmatch(r"blocks\.\d+\.mlp\.fc2\.weight", changed[0]), changed


def test_finetune_arm_changes_many_tensors_and_never_the_reference(cfg, T_items):
    from pokerlm.weightedit.meter import Meter

    model = _tiny_model(dropout=0.1)
    before = _snapshot(model)
    new = _run("F", cfg, T_items, model, Meter(cfg["budget"]["b_run_flops"]))
    assert _changed(before, model) == []
    assert len(_changed(before, new)) > 10


@pytest.mark.parametrize("arm", ["E", "F"])
def test_arm_is_deterministic_reloadable_and_playable_by_the_league(arm, cfg, T_items, tmp_path):
    """Two runs give the same checkpoint bytes; `load_model` reloads it; the league plays a
    duplicate pair with it, neither deal aborted."""
    from pokerlm.league.agents import AlwaysFoldAgent, PokerLMAgent
    from pokerlm.league.match import STATUS_OK, play_duplicate
    from pokerlm.model import load_model
    from pokerlm.weightedit.meter import Meter

    model = _tiny_model(dropout=0.1, context_len=256)
    paths = []
    for i in range(2):
        new = _run(arm, cfg, T_items, model, Meter(cfg["budget"]["b_run_flops"]))
        paths.append(_checkpoint(new, tmp_path / f"{arm}{i}" / "model.ckpt"))
    assert _sha256_of(paths[0]) == _sha256_of(paths[1])
    reloaded = load_model(paths[0])
    assert type(reloaded).__name__ == "PokerGPT"
    first, second = play_duplicate(7, PokerLMAgent(reloaded), AlwaysFoldAgent())
    assert first.status == STATUS_OK and second.status == STATUS_OK


def test_both_arms_run_inside_the_same_cap_and_report_what_they_spent(cfg, T_items):
    from pokerlm.weightedit.meter import Meter

    cap = cfg["budget"]["b_run_flops"]
    spent = {}
    for arm in ("E", "F"):
        meter = Meter(cap)
        _run(arm, cfg, T_items, _tiny_model(dropout=0.1), meter)
        assert 0 < meter.total <= cap
        spent[arm] = meter.report()["by_name"]
    names = " ".join(spent["E"])
    for part in ("locat", "shift", "covariance", "solve"):
        assert part in names, f"the edit arm does not charge its {part} step"
    assert sum(v for n, v in spent["E"].items() if "solve" in n) > 0
    assert "replay" in spent["F"] and "train" in spent["F"]


def test_the_edit_arm_exceeding_the_cap_exits_with_code_2(cfg, T_items):
    from pokerlm.weightedit.meter import BudgetExceeded, Meter

    with pytest.raises(BudgetExceeded) as exc:
        _run("E", cfg, T_items, _tiny_model(dropout=0.1), Meter(cap_flops=1000))
    assert exc.value.code == 2
