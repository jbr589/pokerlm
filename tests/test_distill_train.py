"""Judge K1 (part 2) of the solver-distillation experiment (tranche 2): the training loop.

Written BEFORE the implementation: RED until `pokerlm.distill.train` exists (each test imports it inside its
body). Rules (`[loss]`, `[training]`, `AMENDMENT-3` point 2):

* only `blocks.<l>.mlp.fc2.weight` learns: after a few steps every other tensor is identical to the byte;
* `pi_ref` is a frozen copy, ALWAYS in `eval()`; the student is trained in `train()` mode (dropout active);
* the replay is drawn from the complete hands of the training corpus: at most 256 tokens, `REPLAY_SEED`, and
  it NEVER meets a hand of `val-hands`;
* batch 128 items + 64 replay sequences per step; AdamW with `weight_decay = 0`; gradient clip 1.0; linear
  warm-up over 5 % of the steps, then cosine decay to 10 % of the peak; steps 3 000 / 4 500 / 7 500 at the tiers
  1 000 / 3 000 / 10 000 trees (8 / 4 / 2 epochs of 48 items per tree, batches of 128);
* determinism at equal seed; the cheap controls of `AMENDMENT-3`: D0 (`beta = 0`, `gamma = 0`: no replay, no
  anchor), D0' (`beta = 0`), NS (no solver: the item term removed), D-all (all parameters), same number of
  steps, each within the training compute (token counts) of the student.

Interfaces chosen by this judge (the contract of phase 2, `train` module):

* constants `BATCH_ITEMS = 128`, `BATCH_REPLAY = 64`, `GRAD_CLIP = 1.0`, `WEIGHT_DECAY = 0.0`,
  `WARMUP_FRACTION = 0.05`, `COSINE_FLOOR = 0.10`, `GAMMA = 1.0`, `MAX_REPLAY_TOKENS = 256`, and the same
  values as the defaults of `fit`;
* `steps_for_tier(n_trees) -> int` (1000 -> 3000, 3000 -> 4500, 10000 -> 7500; any other tier is a
  `ValueError`); `n_steps(n_items, epochs, batch) -> int` = `ceil(n_items / batch) x epochs`;
* `learning_rate(step, total, peak) -> float`: the rate used at the (0-based) optimiser step `step`;
* `set_trainable(model, layer) -> list[str]`: sets `requires_grad` and returns the trainable parameter names
  (`["blocks.<layer>.mlp.fc2.weight"]`; `layer=None` = every parameter);
* `select_replay(records, n, seed, exclude) -> list[dict]`: `records` are `{"hand_key", "tokens"}`, `exclude`
  a set of hand keys;
* `fit(model, ref, items, replay_seqs, *, layer, lr, beta, gamma=1.0, steps, seed, batch_items=128,
  batch_replay=64, parameters="fc2", use_items=True) -> FitResult` with `.model` (a NEW model in `eval()`;
  `model` and `ref` are never modified) and `.tokens`, a dict of the token counts processed by the training
  loop (`items`, `replay`, `anchor`: forward + backward tokens of each term, the FLOPs ceiling of
  `AMENDMENT-3`). `items` are `{"prompt", "legal", "P"}` (the item fields of tranche 1: `legal` token strings,
  `P` aligned with them); `replay_seqs` are token-id lists; `parameters="all"` trains every tensor (D-all).
"""

from __future__ import annotations

import copy
import inspect
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _t():
    from pokerlm.distill import train

    return train


def _flop() -> int:
    from pokerlm.lang.vocab import TOKEN_TO_ID

    return TOKEN_TO_ID["[FLOP]"]


# ---------------------------------------------------------------------------------------------- fixtures

LEGAL = ["f", "x", "b_2x", "b_3x", "a"]
CARDS = ["2c", "3c", "7d", "Td", "Kh", "9s", "Qd", "5h"]


def _items(n: int = 6):
    """Items with prompts of the same token length (no padding): only the cards change."""
    out = []
    for i in range(n):
        h1, h2 = CARDS[i % 8], CARDS[(i + 3) % 8]
        p = np.random.default_rng(i).dirichlet(np.ones(len(LEGAL)))
        out.append({
            "prompt": f"[NLH] [CASH] [200BB] [HU] [HERO] BB {h1} {h2} [PREFLOP] r_3x r_10x c [FLOP] 2c 3c 7d x x "
                      f"[TURN] Td b_15x c [RIVER] {CARDS[(i + 5) % 8]}",
            "legal": list(LEGAL),
            "P": [float(x) for x in p],
        })
    return out


def _hand(n: int, flop_at, seed: int):
    toks = [int(t) for t in np.random.default_rng(seed).integers(30, 100, size=n)]
    if flop_at is not None:
        toks[flop_at] = _flop()
    return toks


def _replay(n: int = 6):
    return [_hand(40, 25, 100 + i) for i in range(n)]


def _model(seed: int = 0, dropout: float = 0.1):
    from pokerlm.model import build_model

    return build_model(seed=seed, dim=16, n_layers=3, n_heads=2, context_len=128, dropout=dropout)


def _setup(dropout: float = 0.1):
    model = _model(dropout=dropout)
    ref = copy.deepcopy(model).eval()
    return model.eval(), ref


def _fit(model, ref, **kw):
    args = dict(items=_items(), replay_seqs=_replay(), layer=1, lr=1e-2, beta=0.5, steps=5, seed=0, batch_items=4,
                batch_replay=2)
    args.update(kw)
    items, replay = args.pop("items"), args.pop("replay_seqs")
    return _t().fit(model, ref, items, replay, **args)


def _snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _changed(before, model):
    return sorted(k for k, v in model.state_dict().items() if not torch.equal(before[k], v))


FC2 = "blocks.1.mlp.fc2.weight"


# ---------------------------------------------------------------------------------------------- the law of the recipe


def test_the_pre_registered_constants_and_the_defaults_of_fit():
    """Mutation: a batch of 64 items or 128 sequences, a clip other than 1.0, a weight decay, a warm-up of 10 %,
    a floor of 0 or 0.5, gamma other than 1, replay hands longer than 256 tokens. The values are the literals
    of `preregistration.toml`; the defaults of `fit` must be the same numbers (a default that drifts from its
    constant is the usual way for a recipe to change silently)."""
    t = _t()
    assert (t.BATCH_ITEMS, t.BATCH_REPLAY, t.GRAD_CLIP, t.WEIGHT_DECAY) == (128, 64, 1.0, 0.0)
    assert (t.WARMUP_FRACTION, t.COSINE_FLOOR, t.GAMMA, t.MAX_REPLAY_TOKENS) == (0.05, 0.10, 1.0, 256)
    params = inspect.signature(getattr(t, "fit")).parameters
    assert params["batch_items"].default == 128
    assert params["batch_replay"].default == 64
    assert params["gamma"].default == 1.0
    assert params["parameters"].default == "fc2"
    assert params["use_items"].default is True


@pytest.mark.parametrize("n_trees, steps", [(1000, 3000), (3000, 4500), (10000, 7500)])
def test_the_steps_of_a_tier_are_the_pre_registered_ones(n_trees, steps):
    """Mutation: another step count at a tier, a tier mapped to its neighbour's steps."""
    assert _t().steps_for_tier(n_trees) == steps


def test_an_unknown_tier_is_refused():
    """Mutation: a default step count for a tier the pre-registration does not know."""
    for tier in (0, 500, 2000, 5000):
        with pytest.raises(ValueError):
            _t().steps_for_tier(tier)


@pytest.mark.parametrize("n_items, epochs, expected", [(48000, 8, 3000), (144000, 4, 4500), (480000, 2, 7500),
                                                      (10, 2, 2), (128, 3, 3), (129, 3, 6)])
def test_the_steps_are_epochs_of_ceil_batches(n_items, epochs, expected):
    """Mutation: a floor instead of a ceiling (10 items in batches of 128 is one step per epoch, 10 // 128 = 0; 129 items need two),
    an epoch count ignored. By hand: 48 items x 1000 trees = 48 000 -> 375 batches x 8 = 3 000 steps."""
    assert _t().n_steps(n_items, epochs, 128) == expected


def test_the_learning_rate_warms_up_over_five_percent_then_decays_to_ten_percent():
    """Mutation: a warm-up of 10 % (step 25 of 1000 would be at 26 % of the peak, not 52 %), no warm-up, a floor
    of 0 (the last rate would be 0), a linear instead of cosine decay (the middle would be 0.55 either way, so
    the quarter point, 0.1 + 0.9 x 0.5 x (1 + cos(pi / 4)) = 0.8682, discriminates), a rate that overshoots
    the peak. 1000 steps -> 50 warm-up steps."""
    lr = _t().learning_rate
    peak = 1e-3
    assert lr(25, 1000, peak) / peak == pytest.approx(0.52, abs=0.03)
    assert lr(0, 1000, peak) / peak < 0.05
    assert lr(60, 1000, peak) / peak > 0.99
    assert max(lr(s, 1000, peak) for s in range(1000)) <= peak * (1 + 1e-9)
    assert lr(524, 1000, peak) / peak == pytest.approx(0.55, abs=0.01)
    assert lr(287, 1000, peak) / peak == pytest.approx(0.8682, abs=0.012)  # a quarter of the cosine
    assert lr(999, 1000, peak) / peak == pytest.approx(0.10, abs=1e-6)
    after = [lr(s, 1000, peak) for s in range(50, 1000)]
    assert all(a >= b - 1e-15 for a, b in zip(after, after[1:]))  # non-increasing after the warm-up


# ---------------------------------------------------------------------------------------------- the trainable tensor


def test_set_trainable_names_exactly_one_tensor_and_freezes_the_rest():
    """Mutation: a bias or the embedding left trainable, the wrong block, `fc1` instead of `fc2`."""
    model = _model()
    names = _t().set_trainable(model, 2)
    assert names == ["blocks.2.mlp.fc2.weight"]
    assert [n for n, p in model.named_parameters() if p.requires_grad] == names
    every = _t().set_trainable(model, None)
    assert len(every) == len(list(model.named_parameters())) and all(p.requires_grad for p in model.parameters())


def test_set_trainable_refuses_a_layer_out_of_range():
    """Mutation: a silent wrap-around or an empty trainable set for a layer that does not exist."""
    with pytest.raises((ValueError, IndexError)):
        _t().set_trainable(_model(), 3)
    with pytest.raises((ValueError, IndexError)):
        _t().set_trainable(_model(), -1)


# ---------------------------------------------------------------------------------------------- the replay draw


def _record(key, n):
    return {"hand_key": key, "tokens": list(range(10, 10 + n))}


def test_the_replay_draw_keeps_hands_of_at_most_256_tokens_and_never_a_val_hand():
    """Mutation: the length bound `<` (256 itself is kept) or `<=` 257, the exclusion not applied, a hand drawn
    twice. Five hands: A (256 tokens), B (257), C (excluded), D (10), E (100): the only three eligible ones
    are A, D, E, and asking for three returns exactly them."""
    records = [_record("A", 256), _record("B", 257), _record("C", 50), _record("D", 10), _record("E", 100)]
    got = _t().select_replay(records, 3, seed=20270105, exclude={"C"})
    assert sorted(r["hand_key"] for r in got) == ["A", "D", "E"]
    assert all(len(r["tokens"]) <= 256 for r in got)


def test_the_replay_draw_refuses_a_pool_too_small_instead_of_returning_fewer():
    """Mutation: a silent shortfall (the step count and the compute ceiling assume the full replay set)."""
    records = [_record("A", 256), _record("B", 257), _record("C", 50), _record("D", 10), _record("E", 100)]
    with pytest.raises(ValueError):
        _t().select_replay(records, 4, seed=20270105, exclude={"C"})


def test_the_replay_draw_is_seeded_distinct_and_excludes_whole_hands():
    """Mutation: an unseeded or fixed draw, duplicates, an exclusion that only drops ONE of the two seat records
    of a hand (both records of a val hand share its key), the draw dependent on the order of the records."""
    records = [_record(f"h{i % 40}", 20 + (i % 9)) for i in range(120)]  # 40 hands, 3 records each
    exclude = {f"h{i}" for i in range(0, 40, 3)}
    first = _t().select_replay(records, 30, seed=7, exclude=exclude)
    again = _t().select_replay(records, 30, seed=7, exclude=exclude)
    other = _t().select_replay(records, 30, seed=8, exclude=exclude)
    key = lambda rs: [(r["hand_key"], len(r["tokens"])) for r in rs]  # noqa: E731
    assert key(first) == key(again)
    assert key(first) != key(other)
    assert not {r["hand_key"] for r in first} & exclude
    assert len({id(r) for r in first}) == 30
    shuffled = list(reversed(records))
    assert sorted(key(_t().select_replay(shuffled, 30, seed=7, exclude=exclude))) == sorted(key(first))


# ---------------------------------------------------------------------------------------------- the training loop


def test_after_five_steps_only_the_fc2_of_the_chosen_layer_differs():
    """Mutation: another tensor trained (weight decay on the frozen ones, the embedding tied to the head, a bias,
    the final norm), the wrong layer, a model whose fc2 never moves (the step is then a no-op), the input
    model modified in place. Every other tensor is compared with `torch.equal` (bit for bit)."""
    model, ref = _setup()
    before = _snapshot(model)
    ref_before = _snapshot(ref)
    res = _fit(model, ref)
    assert _changed(before, res.model) == [FC2]
    assert _changed(before, model) == []  # the input is untouched
    assert _changed(ref_before, ref) == []
    assert getattr(res.model, "training") is False


def test_the_trained_matrix_is_the_one_of_the_requested_layer():
    """Mutation: the layer index ignored (always 0 or the last)."""
    model, ref = _setup()
    before = _snapshot(model)
    assert _changed(before, _fit(model, ref, layer=0).model) == ["blocks.0.mlp.fc2.weight"]
    assert _changed(before, _fit(model, ref, layer=2).model) == ["blocks.2.mlp.fc2.weight"]


def test_the_weight_decay_is_zero_even_on_a_huge_trained_matrix():
    """Mutation: the AdamW default weight decay (0.01) left in place. The trained matrix is set to values of
    order 1000, so a decay of `lr x wd x w` would be ten times the Adam step; with `weight_decay = 0` the
    first Adam step moves every element by at most the learning rate of that step (the update is normalised)."""
    model, ref = _setup(dropout=0.0)
    with torch.no_grad():
        w = model.blocks[1].mlp.fc2.weight
        w.copy_(1e3 * torch.randn(w.shape, generator=torch.Generator().manual_seed(2)))
    ref = copy.deepcopy(model).eval()
    before = model.state_dict()[FC2].clone()
    step_lr = _t().learning_rate(0, 1, 1e-2)
    res = _fit(model, ref, steps=1, lr=1e-2)
    moved = (res.model.state_dict()[FC2] - before).abs().max().item()
    assert 0.0 < moved <= 1.5 * step_lr


def test_the_all_parameters_arm_moves_many_tensors():
    """Mutation: `parameters="all"` ignored (D-all would then be the same arm as the student)."""
    model, ref = _setup()
    before = _snapshot(model)
    changed = _changed(before, _fit(model, ref, parameters="all").model)
    assert FC2 in changed and len(changed) > 5


def test_two_runs_with_the_same_seed_are_identical_and_another_seed_is_not():
    """Mutation: an unseeded batch order, dropout mask or replay draw (the grid and the three training seeds
    must be reproducible)."""
    model, ref = _setup()
    one, two = _fit(model, ref, seed=3).model, _fit(model, ref, seed=3).model
    assert _changed(_snapshot(one), two) == []
    other = _fit(model, ref, seed=4).model
    assert not torch.equal(one.state_dict()[FC2], other.state_dict()[FC2])


def test_the_reference_is_never_in_train_mode_and_the_student_is():
    """Mutation: `pi_ref` put in `train()` (its dropout would add noise to the anchor), or a student trained in
    `eval()` (no dropout). Forward hooks record the `training` flag of an MLP at every call, on the models
    given to `fit` (the hooks follow a copy)."""
    model, ref = _setup(dropout=0.5)
    seen_ref, seen_student = [], []

    def spy_ref(module, args, output):
        seen_ref.append(getattr(module, "training"))

    def spy_student(module, args, output):
        seen_student.append(getattr(module, "training"))

    ref.blocks[1].mlp.register_forward_hook(spy_ref)
    model.blocks[1].mlp.register_forward_hook(spy_student)
    _fit(model, ref)
    assert seen_ref and not any(seen_ref)
    assert seen_student and any(seen_student)


def test_the_item_term_alone_lowers_the_kl_to_the_targets():
    """Mutation: the item term missing or of the wrong sign, the KL taken in the wrong direction, the legal mask
    ignored. The D0 control (gamma = 0, beta = 0) on six items for 40 steps lowers their mean KL(P || Q);
    the KL is measured here with plain torch."""
    from pokerlm.lang.vocab import TOKEN_TO_ID
    from pokerlm.weightedit._common import at_last, encode_batch

    items = _items()

    def mean_kl(model):
        tokens, last = encode_batch([it["prompt"] for it in items])
        with torch.no_grad():
            logits = at_last(model.eval()(tokens)[0], last).double()
        total = 0.0
        for row, it in zip(logits, items):
            q = torch.softmax(row[[TOKEN_TO_ID[t] for t in it["legal"]]], dim=-1)
            p = torch.tensor(it["P"], dtype=torch.float64)
            total += float((p * (p.log() - q.log())).sum())
        return total / len(items)

    model, ref = _setup(dropout=0.0)
    before = mean_kl(model)
    res = _fit(model, ref, items=items, gamma=0.0, beta=0.0, steps=40, lr=3e-2, batch_items=6)
    assert mean_kl(res.model) < 0.9 * before


def test_the_replay_and_anchor_terms_keep_the_student_close_to_the_reference():
    """Mutation: the anchor weight `beta` ignored. The same item pressure with a large anchor (beta = 50) leaves
    the student closer to the reference (smaller anchor KL) than with no anchor (beta = 0). The anchor KL is
    measured with plain torch on the postflop positions of a held-out hand."""
    held = _hand(60, 30, 999)

    def anchor_kl(model, ref):
        x = torch.tensor([held[:-1]])
        with torch.no_grad():
            a = torch.log_softmax(ref.eval()(x)[0].double(), -1)[0, 30:]
            b = torch.log_softmax(model.eval()(x)[0].double(), -1)[0, 30:]
        return float((a.exp() * (a - b)).sum(-1).mean())

    model, ref = _setup(dropout=0.0)
    free = _fit(model, ref, beta=0.0, gamma=1.0, steps=40, lr=3e-2, batch_items=6, batch_replay=6).model
    tied = _fit(model, ref, beta=50.0, gamma=1.0, steps=40, lr=3e-2, batch_items=6, batch_replay=6).model
    assert anchor_kl(tied, ref) < anchor_kl(free, ref)


# ---------------------------------------------------------------------------------------------- the controls


def _tokens(**kw):
    model, ref = _setup()
    return _fit(model, ref, **kw).tokens


def test_the_controls_count_only_the_terms_they_use():
    """Mutation: a control that still computes the terms it must drop (D0 with replay or anchor, D0' with the
    anchor, NS with the item term), a student that omits one. Token counts of the training loop."""
    student = _tokens()
    d0 = _tokens(gamma=0.0, beta=0.0)
    d0_prime = _tokens(beta=0.0)
    ns = _tokens(use_items=False)
    assert student["items"] > 0 and student["replay"] > 0 and student["anchor"] > 0
    assert (d0["replay"], d0["anchor"]) == (0, 0) and d0["items"] > 0
    assert d0_prime["anchor"] == 0 and d0_prime["replay"] > 0 and d0_prime["items"] > 0
    assert ns["items"] == 0 and ns["replay"] > 0 and ns["anchor"] > 0


def test_the_controls_stay_within_the_compute_ceiling_of_the_student():
    """Mutation: a control given more steps or a bigger batch than the student (the declared ceiling of
    `AMENDMENT-3` is the student's own count): D0, D0' and NS never exceed it on any term, and with the same
    steps and equal-length items and hands they match it on the terms they share."""
    student = _tokens()
    for control in (_tokens(gamma=0.0, beta=0.0), _tokens(beta=0.0), _tokens(use_items=False)):
        assert all(control[k] <= student[k] for k in ("items", "replay", "anchor"))
    assert _tokens(gamma=0.0, beta=0.0)["items"] == student["items"]
    assert _tokens(use_items=False)["replay"] == student["replay"]
    assert _tokens(use_items=False)["anchor"] == student["anchor"]


def test_the_token_counts_grow_with_the_number_of_steps():
    """Mutation: counts that ignore the loop (a constant), or counted once per run instead of per step. With
    equal-length items and hands the count is linear in the steps: 10 steps = twice 5 steps."""
    five, ten = _tokens(steps=5), _tokens(steps=10)
    for key in ("items", "replay", "anchor"):
        assert ten[key] == 2 * five[key] and five[key] > 0
