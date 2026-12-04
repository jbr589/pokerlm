"""Spending guard of the LLM league — the pattern of an API-loop budget
guard, transposed into plain Python for this
module. Two building blocks:

- `cost_usd(usage, pricing)` — a **pure** function, no I/O, which projects a
  normalised `usage` (the `Completion.usage` shape of `pokerlm/llm/client.py`)
  onto a cost in dollars through a `ModelPricing`
  (`pokerlm/llm/pricing.py`).
- `BudgetTracker(cap_usd)` — accumulates costs across calls and **freezes**
  a `stop_reason` (closed vocabulary: `"cap_usd" | "aborted" | None`) as soon
  as a limit is crossed, never leaving it: the FIRST DETECTED REASON stays the
  one reported, even if `abort()` is called afterwards
  (same rule as `shouldStop()` in `budget.mjs`: "no already frozen reason is
  overwritten").

No network I/O here, neither in `cost_usd` nor in `BudgetTracker` — it is up to the
clients (`pokerlm/llm/client.py`) and to the calling loop to
supply the measured `usage`.
"""

from __future__ import annotations

from typing import Literal, Mapping, Optional

from .pricing import ModelPricing

# Closed vocabulary of the stop reasons of THIS module — never extended without
# updating this tuple AND the two places that consult it
# (`BudgetTracker.record` / `BudgetTracker.abort`).
StopReason = Optional[Literal["cap_usd", "aborted"]]

_PER_MILLION = 1_000_000.0


def _number_or_0(value: object) -> float:
    """`value` if a finite number, else `0.0` — never a `NaN`/`None` that
    propagates into a sum (the `numberOr0` pattern of `budget.mjs`)."""
    if isinstance(value, bool):  # a bool is an int in Python — never counted as a counter.
        return 0.0
    if isinstance(value, (int, float)):
        f = float(value)
        return f if f == f and f not in (float("inf"), float("-inf")) else 0.0
    return 0.0


def cost_usd(usage: Mapping[str, object], pricing: ModelPricing) -> float:
    """Cost in dollars of a normalised `usage`, for the price `pricing`.

    `usage` carries at most 4 fields, all optional (missing ⇒ 0):
    `input_tokens`, `output_tokens`, `cache_creation_input_tokens`,
    `cache_read_input_tokens`.

    On the Anthropic side, `input_tokens` is already the **uncached remainder** (the
    Anthropic doc is explicit: this field does NOT include the cache tokens)
    — so the billed input total is indeed the sum of the 3 input fields,
    never `input_tokens` alone. On the OpenAI-compatible providers
    (DeepSeek, OpenRouter), the two cache fields stay at 0 (no notion of
    cache write exposed): the formula then degenerates into
    `input_tokens * input_per_m + output_tokens * output_per_m`, with no risk
    of double counting.

    A cache price absent from `pricing` (`cache_read_per_m` /
    `cache_write_per_m` being `None`) falls back on the `input_per_m` price —
    never on a zero cost: better to slightly overestimate a case outside the
    table than to hide a real spend.
    """
    input_tokens = _number_or_0(usage.get("input_tokens"))
    output_tokens = _number_or_0(usage.get("output_tokens"))
    cache_creation_tokens = _number_or_0(usage.get("cache_creation_input_tokens"))
    cache_read_tokens = _number_or_0(usage.get("cache_read_input_tokens"))

    cache_write_rate = pricing.cache_write_per_m
    if cache_write_rate is None:
        cache_write_rate = pricing.input_per_m
    cache_read_rate = pricing.cache_read_per_m
    if cache_read_rate is None:
        cache_read_rate = pricing.input_per_m

    total = (
        input_tokens * pricing.input_per_m
        + output_tokens * pricing.output_per_m
        + cache_creation_tokens * cache_write_rate
        + cache_read_tokens * cache_read_rate
    )
    return total / _PER_MILLION


class BudgetTracker:
    """Accumulates the cost of a run and freezes a `stop_reason` (`"cap_usd"` |
    `"aborted"` | `None`) as soon as a limit is crossed — never re-evaluated
    afterwards. `cap_usd` must be strictly positive (a zero or negative cap
    makes no sense: nothing could ever run).

    `record()` ALWAYS accumulates the cost it is given, even once
    `stop_reason` is frozen — it is up to the caller to stop calling `record()`
    once `should_stop()` is true (same contract as `shouldStop()` in
    `budget.mjs`: queried BEFORE the next turn, never mid-turn).
    The total therefore stays an honest history, never silently truncated.
    """

    def __init__(self, cap_usd: float) -> None:
        if not isinstance(cap_usd, (int, float)) or cap_usd <= 0:
            raise ValueError(f"cap_usd must be a strictly positive number, got {cap_usd!r}")
        self._cap_usd = float(cap_usd)
        self._total_usd = 0.0
        self._stop_reason: StopReason = None

    @property
    def cap_usd(self) -> float:
        return self._cap_usd

    @property
    def total_usd(self) -> float:
        return self._total_usd

    @property
    def stop_reason(self) -> StopReason:
        return self._stop_reason

    def record(self, usage: Mapping[str, object], pricing: ModelPricing) -> float:
        """Adds the cost of `usage` to the total and freezes `"cap_usd"` if the cap
        has just been crossed (strictly exceeded, like `budget.mjs`).
        Returns the cost of THIS call (not the total)."""
        cost = cost_usd(usage, pricing)
        self._total_usd += cost
        if self._stop_reason is None and self._total_usd > self._cap_usd:
            self._stop_reason = "cap_usd"
        return cost

    def abort(self) -> None:
        """External signal (interruption requested by the caller) — freezes
        `"aborted"` **only if no reason is already frozen**: a reason detected
        earlier (`"cap_usd"`) stays the one reported."""
        if self._stop_reason is None:
            self._stop_reason = "aborted"

    def should_stop(self) -> bool:
        return self._stop_reason is not None


__all__ = ["StopReason", "cost_usd", "BudgetTracker"]
