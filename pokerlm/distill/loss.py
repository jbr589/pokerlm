"""The three terms of the training loss (pre-registration `[loss]`), torch only, no disk.

    L = mean over items KL(P || Q) + gamma x mean over replay NLL + beta x mean over replay postflop positions KL(pi_ref || pi_theta)

`Q` is the softmax of the model at the last prompt position MASKED to the legal tokens and renormalised (T = 1);
the replay NLL is the token mean over complete hands; the anchor uses the FULL softmax (no legal mask) at T = 1 on
the postflop positions only (`guards.postflop_positions`, the same rule as the G9 guard).
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn.functional as F

from .guards import postflop_positions

PAD = 0
IGNORE = -100


def item_kl(logits_last: torch.Tensor, legal: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """`KL(P || Q)` per item, `(B,)`: `P` the solver target, `Q` the masked, renormalised softmax of the logits."""
    logq = F.log_softmax(logits_last.masked_fill(~legal, float("-inf")), dim=-1).masked_fill(~legal, 0.0)
    tiny = torch.finfo(target.dtype).tiny
    return (target * (target.clamp_min(tiny).log() - logq)).sum(dim=-1)


def _pad(seqs: Sequence[Sequence[int]], device=None):
    width = max(len(s) for s in seqs) - 1
    inputs = torch.full((len(seqs), width), PAD, dtype=torch.long)
    targets = torch.full((len(seqs), width), IGNORE, dtype=torch.long)
    for i, s in enumerate(seqs):
        n = len(s) - 1
        inputs[i, :n] = torch.tensor(list(s[:-1]), dtype=torch.long)
        targets[i, :n] = torch.tensor(list(s[1:]), dtype=torch.long)
    return inputs.to(device), targets.to(device)


def replay_terms(student, ref, seqs: Sequence[Sequence[int]], *, anchor: bool = True) -> Dict:
    """`nll` (token mean over every token of the hands), `anchor` (position mean of KL(ref || student) over the
    postflop positions, `0.0` when there is none or `anchor=False`), `n_tokens`, `n_anchor`. `ref` runs without gradient."""
    inputs, targets = _pad(seqs, next(student.parameters()).device)
    logits, _ = student(inputs)
    valid = targets != IGNORE
    n_tokens = int(valid.sum())
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=IGNORE, reduction="sum") / max(n_tokens, 1)
    mask = torch.zeros_like(valid)
    if anchor:
        for i, s in enumerate(seqs):
            for p in postflop_positions(list(s)):
                mask[i, p] = True
    n_anchor = int(mask.sum())
    if n_anchor == 0:
        return {"nll": nll, "anchor": torch.zeros((), dtype=nll.dtype, device=nll.device), "n_tokens": n_tokens, "n_anchor": 0}
    with torch.no_grad():
        lp_ref = F.log_softmax(ref(inputs)[0][mask].double(), dim=-1)
    lp_st = F.log_softmax(logits[mask].double(), dim=-1)
    kl = (lp_ref.exp() * (lp_ref - lp_st)).sum(dim=-1)
    return {"nll": nll, "anchor": kl.mean().to(nll.dtype), "n_tokens": n_tokens, "n_anchor": n_anchor}


def combine(item_term, replay_nll, anchor, *, gamma: float = 1.0, beta: float):
    """`items + gamma x replay NLL + beta x anchor`."""
    return item_term + gamma * replay_nll + beta * anchor
