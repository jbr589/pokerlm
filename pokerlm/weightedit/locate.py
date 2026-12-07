"""Localisation of the edit by activation patching (the edit arm, step 1).

For each block `l` the output of its MLP at the last prompt position of the **clean** run is patched
into the **perturbed** run (the target prompt); `restored[l]` is the mean `P_T(oracle class | legal)`
(T = 0.8, the played policy) of the patched runs, `baseline` the same mean without patch. The chosen
layer `l*` maximises `restored[l] - baseline`, ties to the smaller `l`. Pure computation on a model:
the model is never modified.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import torch

from ._common import at_last, encode_batch, item_masks
from .power import class_prob

TEMPERATURE = 0.8
CHUNK = 128


def _mlp_run(model, tokens, last, layer=None, patch=None):
    """Forward pass; returns `(probs (B, V) float64, mlp_out_at_last or None)`. With `patch` (B, d) the MLP
    output of block `layer` at the last position is replaced by it."""
    captured = {}
    handle = None
    if layer is not None:
        mlp = model.blocks[layer].mlp

        def hook(_module, _inputs, out):
            captured["out"] = at_last(out, last).detach()
            if patch is None:
                return None
            out = out.clone()
            out[torch.arange(out.shape[0]), last] = patch.to(out.dtype)
            return out

        handle = mlp.register_forward_hook(hook)
    try:
        logits, _ = model(tokens)
    finally:
        if handle is not None:
            handle.remove()
    probs = torch.softmax(at_last(logits, last).float(), dim=-1).double().cpu().numpy()
    return probs, captured.get("out")


def locate(model, pairs: Sequence[Tuple[dict, str]]) -> dict:
    """`{"layer", "restored": [per block], "baseline"}`; `pairs` = `(item, clean_prompt)`."""
    was_training = model.training
    model.eval()
    n_layers = len(model.blocks)
    items = [it for it, _ in pairs]
    legal, label = item_masks(items)
    legal_np, label_np = legal.numpy(), label.numpy()
    sums = np.zeros(n_layers)
    base_sum = 0.0
    try:
        with torch.no_grad():
            for start in range(0, len(pairs), CHUNK):
                part = pairs[start:start + CHUNK]
                sl = slice(start, start + len(part))
                tok_p, last_p = encode_batch([it["prompt"] for it, _ in part])
                tok_c, last_c = encode_batch([c for _, c in part])
                base, _ = _mlp_run(model, tok_p, last_p)
                base_sum += float(class_prob(base, legal_np[sl], label_np[sl], TEMPERATURE).sum())
                for l in range(n_layers):
                    _, clean_out = _mlp_run(model, tok_c, last_c, layer=l)
                    patched, _ = _mlp_run(model, tok_p, last_p, layer=l, patch=clean_out)
                    sums[l] += float(class_prob(patched, legal_np[sl], label_np[sl], TEMPERATURE).sum())
    finally:
        model.train(was_training)
    n = max(len(pairs), 1)
    restored: List[float] = [float(s / n) for s in sums]
    baseline = base_sum / n
    gain = [r - baseline for r in restored]
    best = max(gain)
    layer = next(l for l, g in enumerate(gain) if g >= best - 1e-12)
    return {"layer": layer, "restored": restored, "baseline": baseline}
