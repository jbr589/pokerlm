"""`pokerlm/ui/agent.py` — the seat driven by the model.

`ModelAgent.decide(engine, seat)` does exactly three things, in this
order:

1. **Encodes the seat's CPN prefix** with `pokerlm.sample.encode_prefix_ids`
   — the ONLY correct function: it
   prepends `[BOS]`, never `[EOS]`. An assertion (not a comment)
   checks `ids[0] == BOS_ID` before any call to the model — forgetting
   `[BOS]` pushes the val loss from 1.2506 up to 3.1801 nats without
   visibly breaking anything, which is the project's pitfall no. 1.
2. **A single forward pass**, via `pokerlm.sample.next_token_distribution` —
   softmax without temperature: this is the **raw** distribution, the one in
   the `BrainSnapshot` (full top-k, before any mask).
3. **Masks, then samples** among the engine's legal actions
   (`engine.legal_actions(seat)` — which never offers the `_*p` buckets,
   outside the training domain) and delegates the application to
   `engine.apply_action()`, which clamps and re-tokenises the amount
   **actually applied**. `ModelAgent` never translates an amount
   itself: the engine, never the seat, has the last word.

# The legality mask, without calling `generate_batch`

`sample.py::generate_batch` sets the logits of already-dealt cards to `-inf`
before its own tempered softmax. We imitate that PATTERN here — set to
`-inf` then softmax with temperature — but on a different mask (the legal
actions, not the cards): `generate_batch` cannot be called as is, its
internal mask is wired to the cards and accepts no external mask.

Since `next_token_distribution()` returns **probabilities** (post-softmax)
and not logits, we start again from `log(probs)` rather than redoing a
forward pass: a softmax is invariant to any constant additive shift applied
to all of its input logits, and `log(probs) = logits - logsumexp(logits)`
differs from the logits only by such a constant — so substituting it for
`logits` changes nothing downstream (mask, temperature,
`multinomial`). A single forward pass is thus enough for both the
`BrainSnapshot` and the masked sampling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
import torch.nn.functional as F

from pokerlm.lang.buckets import POT_BUCKETS
from pokerlm.lang.tokenizer import BOS_ID
from pokerlm.lang.vocab import ID_TO_TOKEN, TOKEN_TO_ID, VOCAB_SIZE
from pokerlm.sample import encode_prefix_ids, next_token_distribution
from pokerlm.table.engine import AppliedAction, Engine
from pokerlm.table.protocol import BrainEntry, BrainSnapshot

if TYPE_CHECKING:
    from pokerlm.model import PokerGPT

#: `_*p` buckets (pot fraction) — present in the vocabulary but never seen
#: during training: this is what `out_of_domain`
#: flags in a `BrainEntry`.
_POT_LABELS = frozenset(label for _, label in POT_BUCKETS)

DEFAULT_TEMPERATURE = 0.8
DEFAULT_BRAIN_TOPK = 8

#: Numerical floor before `log()` — avoids an exact `-inf` that would produce
#: a downstream `nan` (`-inf - (-inf)`) rather than a plain zero probability.
_LOG_EPS = 1e-30


class PrefixTooLongError(RuntimeError):
    """The seat's CPN prefix exceeds `model.config.context_len`. Never
    truncated silently: the hand is played by a model that physically
    cannot see a prefix that long, so it is better to fail loudly than to
    have it read a truncated hand without saying so."""


def _is_out_of_domain(token: str) -> bool:
    """`True` if `token` is a `_*p` bucket (bet/raise as a pot
    fraction) — outside the training domain, never offered by
    `engine.legal_actions()` but possibly visible in the raw top-k
    of the `BrainSnapshot`."""
    for prefix in ("b_", "r_"):
        if token.startswith(prefix) and token[len(prefix) :] in _POT_LABELS:
            return True
    return False


@dataclass
class ModelDecision:
    """The outcome of a decision by the model seat: the "brain" snapshot
    (before any mask) and the action actually applied by the engine
    (after clamping)."""

    seat: int
    snapshot: BrainSnapshot
    applied: AppliedAction


class ModelAgent:
    """The seat driven by the model — one per `Engine`, reusable hand
    after hand (its seeded generator is never reset between two calls to
    `decide()`: this is what makes a session replayable from the seed,
    see `tests/test_ui_agent.py::test_determinism_...`)."""

    def __init__(
        self,
        model: "PokerGPT",
        *,
        device: str,
        seed: int,
        temperature: float = DEFAULT_TEMPERATURE,
        topk: int = DEFAULT_BRAIN_TOPK,
    ) -> None:
        self.model = model
        self.device = device
        self.temperature = temperature
        self.topk = topk
        self._generator = torch.Generator(device=device).manual_seed(seed)

    def decide(self, engine: Engine, seat: int) -> ModelDecision:
        """Makes `seat` play (its turn in `engine`): encodes its own CPN
        prefix, computes the raw distribution, samples under the legality
        mask, applies through the engine — which clamps and writes the
        token of the amount actually applied."""
        prefix_text = " ".join(engine.cpn_view(seat))
        prefix_ids = encode_prefix_ids(prefix_text)
        assert prefix_ids[0] == BOS_ID, (
            "encode_prefix_ids() must ALWAYS prepend [BOS] (the project's "
            f"pitfall no. 1): got {prefix_ids[:1]!r}"
        )

        context_len = self.model.config.context_len
        if len(prefix_ids) > context_len:
            raise PrefixTooLongError(
                f"prefix of seat {seat}: {len(prefix_ids)} tokens > model context "
                f"({context_len}) — refusing rather than truncating silently"
            )

        probs = next_token_distribution(self.model, prefix_ids, self.device)

        legal_tokens = engine.legal_actions(seat)
        snapshot = self._brain_snapshot(seat, probs, legal_tokens)

        token = self._sample_legal(probs, legal_tokens)
        applied = engine.apply_action(token)

        return ModelDecision(seat=seat, snapshot=snapshot, applied=applied)

    # ── The "brain": full top-k, before any mask ────────────────────────────

    def _brain_snapshot(
        self, seat: int, probs: torch.Tensor, legal_tokens: List[str]
    ) -> BrainSnapshot:
        legal_set = set(legal_tokens)
        k = min(self.topk, probs.numel())
        top = torch.topk(probs, k=k)
        entries: List[BrainEntry] = []
        for prob, idx in zip(top.values.tolist(), top.indices.tolist()):
            token = ID_TO_TOKEN[idx]
            entries.append(
                BrainEntry(
                    token=token,
                    prob=prob,
                    legal=token in legal_set,
                    out_of_domain=_is_out_of_domain(token),
                )
            )
        return BrainSnapshot(seat=seat, entries=entries)

    # ── Legality mask + sampling (generate_batch pattern) ──────────────────

    def _sample_legal(self, probs: torch.Tensor, legal_tokens: List[str]) -> str:
        if not legal_tokens:
            raise RuntimeError("no legal action — inconsistent engine (to_act without legal_actions)")

        legal_ids = [TOKEN_TO_ID[t] for t in legal_tokens]
        # `log(probs)` ~= logits, up to an additive constant (see the module
        # docstring) — the -inf mask and the tempered softmax that follow
        # therefore behave exactly as on the raw logits.
        logits = torch.log(probs.clamp_min(_LOG_EPS))
        mask = torch.full((VOCAB_SIZE,), float("-inf"), dtype=logits.dtype, device=logits.device)
        mask[legal_ids] = 0.0
        masked_logits = (logits + mask) / max(self.temperature, 1e-6)
        sampled_probs = F.softmax(masked_logits, dim=-1)
        idx = int(torch.multinomial(sampled_probs, num_samples=1, generator=self._generator).item())
        return ID_TO_TOKEN[idx]


__all__ = ["ModelAgent", "ModelDecision", "PrefixTooLongError", "DEFAULT_TEMPERATURE"]
