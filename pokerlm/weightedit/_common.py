"""Small helpers shared by the two arms: batching of prompts, masks, the class loss L.

The loss of the pre-registration, `L = -log sum over the legal tokens t of the oracle class of
p(t | prompt)`, is taken with `p` the softmax at T = 1 **renormalised over the legal tokens**
(the same quantity as the metric at T = 1), at the last prompt position.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import asdict
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import torch

from pokerlm.eval import encode_prompt

from .power import class_mask, legal_mask

PAD = 0  # right padding of the prompts, never read (the logits are taken at the last real position)


def encode_batch(prompts: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
    """`(tokens (B, W), last (B,))`: prompts with `[BOS]`, right padded; `last` = index of the last real token."""
    seqs = [encode_prompt(p) for p in prompts]
    width = max(len(s) for s in seqs)
    tokens = torch.full((len(seqs), width), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        tokens[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return tokens, torch.tensor([len(s) - 1 for s in seqs], dtype=torch.long)


def item_masks(items: Sequence[dict]) -> Tuple[torch.Tensor, torch.Tensor]:
    """`(legal (B, V), label (B, V))` boolean masks: the legal tokens and the legal tokens of the oracle class."""
    legal = torch.from_numpy(legal_mask(items))
    label = torch.from_numpy(np.stack([class_mask(it["oracle"]) for it in items]))
    return legal, label & legal


def class_nll(logits_last: torch.Tensor, legal: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """`L` per item: `-log P(oracle class | legal)` at T = 1, from the logits at the last position, `(B,)`."""
    z = logits_last.masked_fill(~legal, float("-inf"))
    zc = logits_last.masked_fill(~label, float("-inf"))
    return torch.logsumexp(z, dim=-1) - torch.logsumexp(zc, dim=-1)


def at_last(x: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
    """`x[b, last[b]]` for `x` of shape `(B, T, ...)`."""
    return x[torch.arange(x.shape[0]), last]


def clone_eval(model) -> torch.nn.Module:
    """A deep copy of `model` in `eval()` mode (the input is never touched)."""
    new = copy.deepcopy(model)
    new.eval()
    return new


def save_checkpoint(model, path) -> Path:
    """`{"config", "model"}` as read by `pokerlm.model.load_model`. `torch.save` embeds the file NAME in its
    archive: byte-comparable checkpoints must be saved under the same name (in different directories)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(model.config), "model": model.state_dict()}, path)
    return path


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


__all__ = ["encode_batch", "item_masks", "class_nll", "at_last", "clone_eval", "save_checkpoint",
           "sha256_file"]
