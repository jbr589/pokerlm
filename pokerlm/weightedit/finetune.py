"""The fine-tuning arm: AdamW on the class loss `L`, dropout on, with optional corpus replay.

`run(model, items, recipe, meter, seed, corpus_seqs=None)` returns a NEW model in `eval()` mode; the input
is never touched. One optimiser step per batch of items; with `replay_frac > 0` each step also sees
`round(replay_frac * batch)` corpus sequences (next-token cross-entropy averaged per token, added to the
mean of `L`). Training is charged to the meter under `train`, the replay under `replay`.
Everything that is random (batch order, dropout masks, replay choice) is seeded by `seed`.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np
import torch

from ._common import PAD, at_last, class_nll, clone_eval, encode_batch, item_masks


def batch_order(n_items: int, batch: int, epochs: int, seed: int) -> List[List[int]]:
    """Item indexes of each optimiser step: each epoch is a fresh permutation cut into consecutive batches."""
    rng = np.random.default_rng([seed, 1])
    steps: List[List[int]] = []
    for _ in range(epochs):
        perm = rng.permutation(n_items)
        for start in range(0, n_items, batch):
            steps.append([int(i) for i in perm[start:start + batch]])
    return steps


def learning_rate(step: int, total: int, peak: float, warmup: int, floor_frac: float = 0.1) -> float:
    """Linear warm-up from 0 to the peak, then cosine decay to `floor_frac` of it over the remaining steps."""
    if step < warmup:
        return peak * (step + 1) / warmup
    decay = max(total - warmup, 1)
    progress = min((step - warmup + 1) / decay, 1.0)
    return peak * (floor_frac + (1.0 - floor_frac) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _trainable(model, spec):
    named = dict(model.named_parameters())
    if spec == "all":
        return list(named.values())
    allowed = set(spec)
    if "lm_head.weight" in allowed:  # tied to the token embedding
        allowed.add("token_embedding.weight")
    missing = allowed - set(named) - {"lm_head.weight"}
    if missing:
        raise ValueError(f"unknown parameters: {sorted(missing)}")
    return [p for n, p in named.items() if n in allowed]


def _replay_batch(seqs: Sequence[Sequence[int]], pick: Sequence[int], max_len: int):
    chosen = [list(seqs[i])[:max_len] for i in pick]
    width = max(len(s) for s in chosen)
    tokens = torch.full((len(chosen), width), PAD, dtype=torch.long)
    targets = torch.full((len(chosen), width - 1), -100, dtype=torch.long)
    for i, s in enumerate(chosen):
        tokens[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        targets[i, : len(s) - 1] = torch.tensor(s[1:], dtype=torch.long)
    return tokens[:, :-1], targets


def run(model, items: Sequence[dict], recipe: dict, meter, seed: int,
        corpus_seqs: Optional[Sequence[Sequence[int]]] = None):
    batch, epochs = int(recipe["batch"]), int(recipe["epochs"])
    replay_frac = float(recipe.get("replay_frac", 0.0))
    n_replay = int(round(replay_frac * batch)) if replay_frac > 0 else 0
    if n_replay and not corpus_seqs:
        raise ValueError("replay_frac > 0 needs corpus_seqs")
    new = clone_eval(model)
    torch.manual_seed(seed)
    params = _trainable(new, recipe.get("parameters", "all"))
    for p in new.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=float(recipe["lr"]), betas=tuple(recipe.get("betas", (0.9, 0.999))),
                            weight_decay=float(recipe.get("weight_decay", 0.0)))
    tokens, last = encode_batch([it["prompt"] for it in items])
    legal, label = item_masks(items)
    order = batch_order(len(items), batch, epochs, seed)
    rng = np.random.default_rng([seed, 2])
    replay_perm: List[int] = []
    max_len = int(recipe.get("replay_len", 64))
    peak, warmup, clip = float(recipe["lr"]), int(recipe.get("warmup_steps", 0)), recipe.get("grad_clip")
    new.train()
    for step, idx in enumerate(order):
        for group in opt.param_groups:
            group["lr"] = learning_rate(step, len(order), peak, warmup)
        opt.zero_grad(set_to_none=True)
        sel = torch.tensor(idx, dtype=torch.long)
        width = int(last[sel].max()) + 1
        with meter.measure("train"):
            logits, _ = new(tokens[sel][:, :width])
            loss = class_nll(at_last(logits, last[sel]), legal[sel], label[sel]).mean()
            loss.backward()
        if n_replay:
            while len(replay_perm) < n_replay:
                replay_perm += [int(i) for i in rng.permutation(len(corpus_seqs))]
            pick, replay_perm = replay_perm[:n_replay], replay_perm[n_replay:]
            inputs, targets = _replay_batch(corpus_seqs, pick, max_len)
            with meter.measure("replay"):
                _, replay_loss = new(inputs, targets=targets)
                replay_loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(params, float(clip))
        opt.step()
    for p in new.parameters():
        p.requires_grad_(True)
    new.eval()
    return new
