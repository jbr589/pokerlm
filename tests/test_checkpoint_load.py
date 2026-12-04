"""Checkpoint loading: `weights_only=True`, no silent fallback.

`load_checkpoint_payload` (used by `load_model`, `export_weights` and by
training resumption) must never deserialise anything other than
tensors and dicts. Two facts are pinned:

- a **complete** training checkpoint (config, weights, real optimiser
  state, counters) can still be read back under this restricted mode;
- a file that contains an arbitrary object (here a class defined in the
  test) is **rejected** with an explicit `ValueError`, not loaded.
"""

from __future__ import annotations

import pytest
import torch

from pokerlm.model import build_model, load_checkpoint_payload, load_model
from pokerlm.train import save_checkpoint

SMALL = dict(dim=16, n_layers=1, n_heads=2, context_len=32)


class _ArbitraryObject:
    """Object not on the list: the restricted loading must not instantiate it."""


def test_complete_training_checkpoint_reloads_in_weights_only(tmp_path):
    model = build_model(seed=1, **SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # One step so that the optimiser state contains real moments.
    model(torch.zeros(1, 4, dtype=torch.long))[0].sum().backward()
    optimizer.step()
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, optimizer, step=7, best_val_loss=1.25)

    payload = load_checkpoint_payload(path)

    assert sorted(payload) == ["best_val_loss", "config", "model", "optimizer", "step"]
    assert payload["step"] == 7
    assert payload["optimizer"]["state"], "the optimiser state must be non-empty"
    reloaded = load_model(path)
    assert reloaded.num_params() == model.num_params()


def test_arbitrary_object_in_the_checkpoint_is_rejected(tmp_path):
    model = build_model(seed=1, **SMALL)
    path = tmp_path / "trap.pt"
    torch.save(
        {"config": model.config.__dict__, "model": model.state_dict(), "extra": _ArbitraryObject()},
        path,
    )

    with pytest.raises(ValueError, match="weights_only=True"):
        load_checkpoint_payload(path)
    with pytest.raises(ValueError, match="weights_only=True"):
        load_model(path)
