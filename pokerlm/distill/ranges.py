"""Ranges derived from the reference model.

The weight of a combo is the PRODUCT, over every decision of the player (preflop, flop), of
`P_ref(token played | prompt, combo)`: the softmax of the model at T = 1, MASKED to the legal tokens and
renormalised. Combos that share a card with the board weigh 0; the weights are normalised to sum 1, then
pruned below `RANGE_FLOOR` times the maximum weight. The ranges are therefore what the reference model
believes, not a global equilibrium range (written as a limit of the experiment).
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pokerlm.lang.tokenizer import BOS_ID
from pokerlm.lang.vocab import TOKEN_TO_ID

RANGE_FLOOR = 1e-3
BATCH = 256  # prompts per forward pass of the reference model
_RANKS = "23456789TJQKA"
_SUITS = "cdhs"


def all_combos() -> List[str]:
    """The 1 326 two-card combos, each unordered pair once (`"AhKd"`: the higher code first)."""
    cards = [r + s for r in _RANKS for s in _SUITS]
    return [cards[j] + cards[i] for i in range(52) for j in range(i + 1, 52)]


def range_weights(
    prob_fn: Callable[[List[str]], np.ndarray],
    prompts_of: Callable[[str, int], Tuple[str, Sequence[str]]],
    played: Sequence[str],
    board: Sequence[str],
    *,
    combos: Optional[Sequence[str]] = None,
    floor: float = RANGE_FLOOR,
) -> Dict[str, float]:
    """`{combo: weight}` of the player's range.

    `prob_fn(texts) -> (len(texts), VOCAB_SIZE)` full-vocabulary probabilities at T = 1;
    `prompts_of(combo, i) -> (text, legal)`: the prompt and legal tokens of the i-th decision when holding
    `combo`; `played[i]` is the token played there; `board` blocks the combos that share a card with it."""
    blocked = set(board)
    live = [c for c in (all_combos() if combos is None else combos) if c[:2] not in blocked and c[2:] not in blocked]
    if not live:
        return {}
    weight = np.ones(len(live))
    for i, token in enumerate(played):
        if token not in TOKEN_TO_ID:
            raise ValueError(f"unknown token played: {token!r}")
        asked = [prompts_of(c, i) for c in live]
        texts = [text for text, _ in asked]
        probs = np.concatenate(
            [np.asarray(prob_fn(texts[k : k + BATCH]), dtype=np.float64) for k in range(0, len(texts), BATCH)]
        )
        for j, (_, legal) in enumerate(asked):
            ids = [TOKEN_TO_ID[t] for t in legal]
            mass = probs[j, ids].sum()
            if token not in legal or mass <= 0.0:
                weight[j] = 0.0
            else:
                weight[j] *= probs[j, TOKEN_TO_ID[token]] / mass
    total = weight.sum()
    if total <= 0.0:
        return {}
    weight = weight / total
    cut = floor * weight.max()
    return {c: float(w) for c, w in zip(live, weight) if w > 0.0 and w >= cut}


def load_reference(checkpoint) -> Callable[[List[str]], np.ndarray]:
    """`prob_fn` of the reference checkpoint (CPU, no gradient): the only disk read of this module.

    Prompts are encoded as the league does (`[BOS]` + body, no `[EOS]`); the batch is right-padded, which a
    causal model does not see, and the distribution is read at the last real token of each prompt."""
    import torch

    from pokerlm.model import load_model
    from pokerlm.sample import encode_prefix_ids

    model = load_model(checkpoint, device="cpu")
    model.eval()
    limit = model.config.context_len

    def prob_fn(texts: List[str]) -> np.ndarray:
        ids = [encode_prefix_ids(t) for t in texts]
        if any(len(x) > limit for x in ids):
            raise ValueError(f"a prompt exceeds the context of the model ({limit} tokens)")
        width = max(len(x) for x in ids)
        batch = torch.full((len(ids), width), BOS_ID, dtype=torch.long)
        for k, x in enumerate(ids):
            batch[k, : len(x)] = torch.tensor(x, dtype=torch.long)
        with torch.no_grad():
            logits, _ = model(batch)
        last = torch.tensor([len(x) - 1 for x in ids])
        rows = logits[torch.arange(len(ids)), last]
        return torch.softmax(rows.double(), dim=-1).numpy()

    return prob_fn
