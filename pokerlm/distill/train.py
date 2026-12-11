"""The training loop of the distillation (pre-registration `[loss]`, `[training]`, `AMENDMENT-3` point 2).

Only `blocks.<l>.mlp.fc2.weight` learns (every other tensor stays identical to the byte); `pi_ref` is a frozen copy
in `eval()`, the student trains in `train()` mode (dropout active). Per step: 128 items + 64 replay sequences;
AdamW with `weight_decay = 0`; gradient clip 1.0; linear warm-up over 5 % of the steps then cosine decay to 10 % of
the peak. The cheap controls are the same loop with fewer terms: D0 (`gamma = 0`, `beta = 0`), D0' (`beta = 0`),
NS (`use_items=False`) and D-all (`parameters="all"`); `FitResult.tokens` counts the tokens each term processed
(the compute ceiling of `AMENDMENT-3`).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from pokerlm.lang.vocab import TOKEN_TO_ID
from pokerlm.weightedit._common import at_last, clone_eval, encode_batch

from . import loss as loss_mod

BATCH_ITEMS = 128
BATCH_REPLAY = 64
GRAD_CLIP = 1.0
WEIGHT_DECAY = 0.0
WARMUP_FRACTION = 0.05
COSINE_FLOOR = 0.10
GAMMA = 1.0
MAX_REPLAY_TOKENS = 256
EPOCHS = {1000: 8, 3000: 4, 10000: 2}
ITEMS_PER_TREE = 48


def n_steps(n_items: int, epochs: int, batch: int) -> int:
    return math.ceil(n_items / batch) * epochs


def steps_for_tier(n_trees: int) -> int:
    if n_trees not in EPOCHS:
        raise ValueError(f"unknown tier {n_trees!r} (expected one of {sorted(EPOCHS)})")
    return n_steps(ITEMS_PER_TREE * n_trees, EPOCHS[n_trees], BATCH_ITEMS)


def learning_rate(step: int, total: int, peak: float) -> float:
    """Rate of the 0-based optimiser step `step`: linear warm-up over 5 % of `total`, then cosine to 10 % of the peak."""
    warmup = int(round(WARMUP_FRACTION * total))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min((step - warmup + 1) / max(total - warmup, 1), 1.0)
    return peak * (COSINE_FLOOR + (1.0 - COSINE_FLOOR) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def set_trainable(model, layer: Optional[int]) -> List[str]:
    """`requires_grad` on `blocks.<layer>.mlp.fc2.weight` only (`layer=None`: every parameter); returns the names."""
    if layer is None:
        for p in model.parameters():
            p.requires_grad_(True)
        return [n for n, _ in model.named_parameters()]
    if not 0 <= layer < len(model.blocks):
        raise ValueError(f"layer {layer} out of range (0..{len(model.blocks) - 1})")
    target = f"blocks.{layer}.mlp.fc2.weight"
    for n, p in model.named_parameters():
        p.requires_grad_(n == target)
    return [target]


def select_replay(records: Sequence[dict], n: int, seed: int, exclude) -> List[dict]:
    """`n` distinct records of at most 256 tokens whose hand key is not in `exclude`, drawn with `seed`, independent
    of the order of `records`; a pool too small is a `ValueError`."""
    eligible = [r for r in records if len(r["tokens"]) <= MAX_REPLAY_TOKENS and r["hand_key"] not in exclude]
    if len(eligible) < n:
        raise ValueError(f"only {len(eligible)} eligible replay hand(s) for {n} requested")
    eligible.sort(key=lambda r: (r["hand_key"], len(r["tokens"]), tuple(r["tokens"])))
    perm = np.random.default_rng(seed).permutation(len(eligible))[:n]
    return [eligible[int(i)] for i in perm]


class _Queue:
    def __init__(self, n: int, batch: int, rng):
        self.n, self.batch, self.rng, self.buf = n, batch, rng, []

    def next(self) -> List[int]:
        while len(self.buf) < self.batch:
            self.buf += [int(i) for i in self.rng.permutation(self.n)]
        out, self.buf = self.buf[: self.batch], self.buf[self.batch:]
        return out


@dataclass
class FitResult:
    model: torch.nn.Module
    tokens: Dict[str, int]
    diverged: bool = False
    steps_done: int = 0
    losses: List[float] = field(default_factory=list)


def _encode_items(items: Sequence[dict], vocab: int):
    tokens, last = encode_batch([it["prompt"] for it in items])
    legal = torch.zeros((len(items), vocab), dtype=torch.bool)
    target = torch.zeros((len(items), vocab), dtype=torch.float64)
    for i, it in enumerate(items):
        for tok, p in zip(it["legal"], it["P"]):
            legal[i, TOKEN_TO_ID[tok]] = True
            target[i, TOKEN_TO_ID[tok]] = float(p)
    return tokens, last, legal, target


def fit(model, ref, items: Sequence[dict], replay_seqs: Sequence[Sequence[int]], *, layer: Optional[int], lr: float, beta: float,
        gamma: float = GAMMA, steps: int, seed: int, batch_items: int = BATCH_ITEMS, batch_replay: int = BATCH_REPLAY,
        parameters: str = "fc2", use_items: bool = True, device: str = "cpu") -> FitResult:
    """Trains a NEW copy of `model` (returned on the CPU in `eval()`); `model` and `ref` are never modified.
    `device="cuda"` trains on the GPU (run-to-run determinism is the caller's: `campaign` sets the deterministic
    algorithms; the result is not bit-identical to the CPU one)."""
    need_replay = gamma > 0 or beta > 0
    if not use_items and not need_replay:
        raise ValueError("nothing to train on: no item term and no replay term")
    new = clone_eval(model).to(device)
    set_trainable(new, None if parameters == "all" else layer)
    params = [p for p in new.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY)
    torch.manual_seed(seed)
    rng_i, rng_r = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])
    vocab = model.token_embedding.weight.shape[0]
    if use_items:
        tokens, last, legal, target = (t.to(device) for t in _encode_items(items, vocab))
        q_items = _Queue(len(items), batch_items, rng_i)
    q_replay = _Queue(len(replay_seqs), batch_replay, rng_r) if need_replay else None
    ref = ref if device == "cpu" else copy.deepcopy(ref).to(device)
    ref.eval()
    new.train()
    counts = {"items": 0, "replay": 0, "anchor": 0}
    result = FitResult(model=new, tokens=counts)
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = learning_rate(step, steps, lr)
        opt.zero_grad(set_to_none=True)
        item_term, nll, anchor = (torch.zeros((), device=device) for _ in range(3))
        if use_items:
            sel = torch.tensor(q_items.next(), dtype=torch.long, device=device)
            width = int(last[sel].max()) + 1
            logits, _ = new(tokens[sel][:, :width])
            item_term = loss_mod.item_kl(at_last(logits, last[sel]), legal[sel], target[sel]).mean()
            counts["items"] += int((last[sel] + 1).sum())
        if need_replay:
            seqs = [replay_seqs[i] for i in q_replay.next()]
            terms = loss_mod.replay_terms(new, ref, seqs, anchor=beta > 0)
            nll, anchor = terms["nll"], terms["anchor"]
            counts["replay"] += sum(len(s) - 1 for s in seqs)
            if beta > 0:
                counts["anchor"] += sum(len(s) - 1 for s in seqs)
        total = loss_mod.combine(item_term, nll, anchor, gamma=gamma, beta=beta)
        if not torch.isfinite(total):
            result.diverged = True
            break
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        opt.step()
        result.steps_done += 1
        result.losses.append(float(total.detach()))
    for p in new.parameters():
        p.requires_grad_(True)
    new = new.cpu().eval()
    result.model = new
    if any(not torch.isfinite(p).all() for p in new.parameters()):
        result.diverged = True
    return result
