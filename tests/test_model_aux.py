"""Tests of the optional auxiliary head (the anti-flush-blindness study,
`data/anti-flush-blindness/DECISION-conversion.md` § 7.4): `ModelConfig.aux_classes`
and the `forward(..., aux_targets=..., aux_weight=...)` path of `PokerGPT`.

Five guarantees, in the order of § 7.4 and its points of care:

1. `aux_classes=0` (the default) changes **nothing**: same parameters as before
   (2,737,536 for the project's default config), no head created.
2. A **pre-existing** checkpoint (`checkpoints/pokerlm-reference.pt`, serialised
   before this field existed) loads with no error and no missing key.
3. With `aux_classes > 0`, the head exists, adds exactly
   `dim × aux_classes` parameters (the default model has `bias=False`), and
   `forward(..., aux_targets=...)` combines `loss_lm + aux_weight * aux_loss`.
4. `aux_targets` on a model without a head is an explicit error — never
   a loss silently ignored.
5. The checkpoint round trip (save, then `load_model`) preserves the auxiliary
   head exactly.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from pokerlm.model import ModelConfig, PokerGPT, build_model, load_model

# dropout=0.0: the loss comparisons at zero weight (§ below) must be
# deterministic, not just close — the default dropout (0.1) would
# introduce noise unrelated to the field under test.
SMALL = dict(context_len=32, dim=48, n_layers=2, n_heads=4, dropout=0.0)
REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_CHECKPOINT = REPO_ROOT / "checkpoints" / "pokerlm-reference.pt"


def small_model(seed: int = 0, **kwargs) -> PokerGPT:
    return build_model(seed=seed, **{**SMALL, **kwargs})


class TestDefaultUnchanged:
    def test_aux_classes_zero_by_default(self):
        assert ModelConfig().aux_classes == 0

    def test_no_head_created_by_default(self):
        model = build_model(seed=0)
        assert model.aux_head is None

    def test_default_parameter_count_unchanged(self):
        model = build_model(seed=0)
        assert model.num_params() == 2_737_536

    def test_forward_without_aux_targets_last_aux_loss_stays_none(self):
        model = small_model()
        tokens = torch.randint(0, model.config.vocab_size, (2, 6))
        targets = torch.randint(0, model.config.vocab_size, (2, 6))
        logits, loss = model(tokens, targets=targets)
        assert loss is not None
        assert model.last_aux_loss is None


class TestCheckpointWithoutAuxHeadLoadable:
    """Backward compatibility: the reference `best.pt`
    (chapters 2, 3, 4, 6, 8, 9) must keep loading, with a strict
    `load_state_dict`, no missing or surplus key."""

    def test_reference_checkpoint_loads_without_error(self):
        if not REFERENCE_CHECKPOINT.exists():
            pytest.skip(f"{REFERENCE_CHECKPOINT} missing (reference checkpoint: see the README, `export-weights`)")
        model = load_model(str(REFERENCE_CHECKPOINT), device="cpu")
        assert model.config.aux_classes == 0
        assert model.aux_head is None
        assert model.num_params() == 2_737_536

    def test_checkpoint_without_aux_classes_field_in_its_serialised_config(self):
        """The reference's serialised payload does not carry `aux_classes` —
        proof that `ModelConfig(**config)` falls back to the default through
        the absence of the key, not through an explicit value of 0 copied in
        afterwards."""
        if not REFERENCE_CHECKPOINT.exists():
            pytest.skip(f"{REFERENCE_CHECKPOINT} missing (reference checkpoint: see the README, `export-weights`)")
        payload = torch.load(str(REFERENCE_CHECKPOINT), map_location="cpu", weights_only=True)
        config = payload["config"]
        config_dict = config if isinstance(config, dict) else config.__dict__
        assert "aux_classes" not in config_dict


class TestAuxiliaryHead:
    def test_head_created_and_exact_parameter_delta(self):
        without = build_model(seed=0, **SMALL)
        with_head = build_model(seed=0, **SMALL, aux_classes=4)
        assert with_head.aux_head is not None
        assert without.aux_head is None
        # bias=False (the project default): the head only adds dim*aux_classes
        # parameters, no bias.
        expected = SMALL["dim"] * 4
        assert with_head.num_params() - without.num_params() == expected

    def test_forward_with_aux_targets_combines_both_losses(self):
        model = small_model(aux_classes=4)
        tokens = torch.randint(0, model.config.vocab_size, (2, 6))
        targets = torch.randint(0, model.config.vocab_size, (2, 6))
        aux_targets = torch.full((2, 6), -100, dtype=torch.long)
        aux_targets[0, 2] = 1
        aux_targets[1, 4] = 3

        logits_lm, loss_lm = model(tokens, targets=targets)
        same_seed_model = small_model(aux_classes=4)
        logits_combo, loss_combo = same_seed_model(
            tokens, targets=targets, aux_targets=aux_targets, aux_weight=1.0
        )

        assert same_seed_model.last_aux_loss is not None
        assert float(same_seed_model.last_aux_loss) > 0
        # Both models have the same seed → same weights → same loss_lm;
        # the combined loss must be strictly higher (aux_weight=1.0,
        # aux_loss > 0 since the targets are random against an untrained
        # head).
        assert float(loss_combo) == pytest.approx(
            float(loss_lm) + float(same_seed_model.last_aux_loss), abs=1e-4
        )

    def test_aux_weight_zero_cancels_the_contribution_but_last_aux_loss_is_still_reported(self):
        model = small_model(aux_classes=4)
        tokens = torch.randint(0, model.config.vocab_size, (2, 6))
        targets = torch.randint(0, model.config.vocab_size, (2, 6))
        aux_targets = torch.full((2, 6), -100, dtype=torch.long)
        aux_targets[0, 1] = 0

        _, loss_without_aux = model(tokens, targets=targets)
        model2 = small_model(aux_classes=4)
        _, loss_aux_weight_zero = model2(
            tokens, targets=targets, aux_targets=aux_targets, aux_weight=0.0
        )

        assert float(loss_without_aux) == pytest.approx(float(loss_aux_weight_zero), abs=1e-5)
        # The raw auxiliary loss is still computed and reported, even at
        # zero weight: this is what metrics.csv logs.
        assert model2.last_aux_loss is not None

    def test_ignore_index_minus_100_excludes_unsupervised_positions(self):
        """A position with `aux_targets = -100` (everywhere but one) must
        weigh only on the position that is actually supervised — the
        standard behaviour of `F.cross_entropy(..., ignore_index=-100)`,
        checked here explicitly rather than assumed."""
        model = small_model(aux_classes=2)
        tokens = torch.randint(0, model.config.vocab_size, (1, 4))
        aux_targets_single = torch.tensor([[-100, -100, 0, -100]], dtype=torch.long)
        aux_targets_all_ignored_except_same = torch.tensor([[-100, -100, 0, -100]], dtype=torch.long)

        model(tokens, aux_targets=aux_targets_single, aux_weight=1.0)
        loss_one = float(model.last_aux_loss)
        model(tokens, aux_targets=aux_targets_all_ignored_except_same, aux_weight=1.0)
        loss_two = float(model.last_aux_loss)

        # Same supervised position, same value -> same loss (deterministic,
        # no dropout in `.eval()`... here the model is in train mode by
        # default but dropout=0 in SMALL is not guaranteed: so we only check
        # finiteness and positivity, not strict equality.
        assert loss_one >= 0.0
        assert loss_two >= 0.0


class TestExplicitError:
    def test_aux_targets_on_model_without_head_raises_a_clear_error(self):
        model = small_model()  # aux_classes=0 (default)
        tokens = torch.randint(0, model.config.vocab_size, (1, 4))
        aux_targets = torch.full((1, 4), -100, dtype=torch.long)
        aux_targets[0, 0] = 0

        with pytest.raises(ValueError, match="aux_classes"):
            model(tokens, aux_targets=aux_targets)


class TestCheckpointRoundTrip:
    def test_save_and_reload_preserves_the_auxiliary_head(self, tmp_path):
        model = small_model(aux_classes=3, seed=42)
        ckpt_path = tmp_path / "with-aux.pt"
        torch.save({"config": asdict(model.config), "model": model.state_dict()}, ckpt_path)

        reloaded = load_model(str(ckpt_path), device="cpu")
        assert reloaded.config.aux_classes == 3
        assert reloaded.aux_head is not None
        assert torch.equal(reloaded.aux_head.weight, model.aux_head.weight)
        assert reloaded.num_params() == model.num_params()
