"""Witness candidates (contract BC12): they need no training, they calibrate the instrument.

- `DrawOffsetAgent(model, offset=...)`: the reference with another draw stream. `PokerLMAgent` seeds the draw of a
  deal with the deal seed itself and exposes no parameter for it; this minimal SUBCLASS seeds it with `seed ^ offset`
  (`offset = 0` is exactly `PokerLMAgent`). `league/agents.py` is not touched.
- the proxy candidates `PROXIES`: `null` (the reference with the draw offset `BENCH_DRAW`), `t07` and `t09` (the
  reference at temperature 0.7 and 0.9: the noise floor of a difference), `fold-more-1` / `fold-more-2` (the reference
  with a logit bias on the fold token `f` facing a preflop raise above 30 BB in total, at two doses).
- `apply_fold_bias`: the bias itself, a pure function on a distribution over the legal tokens.
- `calibrate_dose`: the written rule that fixes the two doses: a bisection of an increasing function (the average
  fold probability of the weak stratum of the diagnostic lot `D`), tolerance 0.05, never on the pilot, the follow-up or
  the test.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Mapping, Optional, Sequence

from pokerlm.benchhu import inventory
from pokerlm.league.agents import PokerLMAgent

PROXIES = ("null", "t07", "t09", "fold-more-1", "fold-more-2")
FOLD_TOKEN = "f"
#: Total size (BB) a preflop raise must EXCEED for the bias to apply.
BIG_RAISE_BB = 30.0
BISECTION_STEPS = 40


class DrawOffsetAgent(PokerLMAgent):
    """`PokerLMAgent` whose draw stream is seeded with `seed ^ offset`."""

    def __init__(self, model, *, offset: int = 0, device: str = "cpu", temperature: Optional[float] = None) -> None:
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise ValueError(f"offset must be an integer: {offset!r}")
        super().__init__(model, device=device, temperature=temperature)
        self.offset = offset

    def reset_for_deal(self, seed: int) -> None:
        super().reset_for_deal(seed ^ self.offset)


# ── the fold-more bias ───────────────────────────────────────────────────────

def apply_fold_bias(
    probs: Mapping[str, float], delta: float, *, street: str, facing_raise_bb: Optional[float]
) -> Dict[str, float]:
    """`probs` maps the legal tokens to probabilities. Preflop and facing a raise above `BIG_RAISE_BB` in total, the
    weight of `f` is multiplied by `exp(delta)` and the vector renormalised; in every other situation (or without a
    `f`) the input is returned unchanged."""
    out = dict(probs)
    if street != "PREFLOP" or facing_raise_bb is None or not facing_raise_bb > BIG_RAISE_BB or FOLD_TOKEN not in out:
        return out
    out[FOLD_TOKEN] = out[FOLD_TOKEN] * math.exp(delta)
    total = sum(out.values())
    return {token: weight / total for token, weight in out.items()}


def facing_raise_total_bb(engine, seat: int) -> Optional[float]:
    """The total size (BB) of the raise `seat` faces, `None` when it faces no raise (the blind is no raise)."""
    snap = engine.snapshot(seat)
    if snap.to_call_bb > 0.0 and snap.call_target_bb > 1.0:
        return float(snap.call_target_bb)
    return None


_FOLD_AGENT_CLASS = None


def _fold_model_agent_class():
    """`ModelAgent` with the fold bias on its sampling distribution (built once, `torch` imported only here)."""
    global _FOLD_AGENT_CLASS
    if _FOLD_AGENT_CLASS is None:
        import torch
        import torch.nn.functional as F

        from pokerlm.lang.vocab import ID_TO_TOKEN, TOKEN_TO_ID, VOCAB_SIZE
        from pokerlm.ui.agent import ModelAgent

        class FoldMoreModelAgent(ModelAgent):
            delta = 0.0
            situation = ("", None)

            def _sample_legal(self, probs, legal_tokens):
                street, facing = self.situation
                if street != "PREFLOP" or facing is None or not facing > BIG_RAISE_BB or FOLD_TOKEN not in legal_tokens:
                    return super()._sample_legal(probs, legal_tokens)
                logits = torch.log(probs.clamp_min(1e-30))
                mask = torch.full((VOCAB_SIZE,), float("-inf"), dtype=logits.dtype, device=logits.device)
                mask[[TOKEN_TO_ID[t] for t in legal_tokens]] = 0.0
                tempered = F.softmax((logits + mask) / max(self.temperature, 1e-6), dim=-1)
                biased = apply_fold_bias(
                    {t: float(tempered[TOKEN_TO_ID[t]]) for t in legal_tokens}, self.delta,
                    street=street, facing_raise_bb=facing,
                )
                weights = torch.zeros(VOCAB_SIZE, dtype=tempered.dtype, device=tempered.device)
                for token, weight in biased.items():
                    weights[TOKEN_TO_ID[token]] = weight
                idx = int(torch.multinomial(weights, num_samples=1, generator=self._generator).item())
                return ID_TO_TOKEN[idx]

        _FOLD_AGENT_CLASS = FoldMoreModelAgent
    return _FOLD_AGENT_CLASS


class FoldMoreAgent(PokerLMAgent):
    """The reference plus the fold bias `delta` facing a big preflop raise (same draw stream as the reference)."""

    def __init__(self, model, *, delta: float, device: str = "cpu", temperature: Optional[float] = None) -> None:
        super().__init__(model, device=device, temperature=temperature)
        self.delta = float(delta)

    def reset_for_deal(self, seed: int) -> None:
        from pokerlm.ui.agent import DEFAULT_TEMPERATURE

        temperature = DEFAULT_TEMPERATURE if self._temperature is None else self._temperature
        agent = _fold_model_agent_class()(self._model, device=self._device, seed=seed, temperature=temperature)
        agent.delta = self.delta
        self._agent = agent

    def decide(self, engine, seat):
        if self._agent is not None:
            self._agent.situation = (engine.street, facing_raise_total_bb(engine, seat))
        return super().decide(engine, seat)


def make_reference(model, *, device: str = "cpu") -> PokerLMAgent:
    """The reference seat: `PokerLMAgent` at the default temperature."""
    return PokerLMAgent(model, device=device)


def make_proxy(name: str, model, *, deltas: Optional[Sequence[float]] = None, device: str = "cpu"):
    """The seat of a proxy candidate; `deltas = (delta1, delta2)` are the calibrated doses of `fold-more-*`."""
    if name == "null":
        return DrawOffsetAgent(model, offset=inventory.BENCH_DRAW, device=device)
    if name == "t07":
        return PokerLMAgent(model, device=device, temperature=0.7)
    if name == "t09":
        return PokerLMAgent(model, device=device, temperature=0.9)
    if name in ("fold-more-1", "fold-more-2"):
        if deltas is None or len(deltas) != 2:
            raise ValueError(f"{name} needs the two calibrated doses `deltas = (delta1, delta2)`")
        return FoldMoreAgent(model, delta=deltas[0] if name.endswith("1") else deltas[1], device=device)
    raise ValueError(f"unknown proxy: {name!r} (expected among {list(PROXIES)})")


# ── the written calibration rule of the doses ────────────────────────────────

def calibrate_dose(fn: Callable[[float], float], target: float, *, lo: float, hi: float, tol: float = 0.05) -> float:
    """Bisection of the increasing `fn` on `[lo, hi]`: a dose whose `fn` is within `tol` of `target`. Deterministic,
    at most `BISECTION_STEPS + 2` evaluations. `ValueError` when the target is not bracketed by `fn(lo)` and `fn(hi)`
    or when the tolerance is not reached."""
    low_value, high_value = fn(lo), fn(hi)
    if not low_value <= target <= high_value:
        raise ValueError(
            f"the target {target} is not bracketed: fn({lo}) = {low_value}, fn({hi}) = {high_value}"
        )
    a, b = lo, hi
    for _ in range(BISECTION_STEPS):
        mid = (a + b) / 2.0
        value = fn(mid)
        if abs(value - target) <= tol:
            return mid
        if value < target:
            a = mid
        else:
            b = mid
    raise ValueError(f"the bisection did not reach the tolerance {tol} on [{lo}, {hi}]")


__all__ = [
    "BIG_RAISE_BB", "DrawOffsetAgent", "FoldMoreAgent", "PROXIES", "apply_fold_bias", "calibrate_dose",
    "facing_raise_total_bb", "make_proxy", "make_reference",
]
