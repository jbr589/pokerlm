"""Frozen price table of the token-maxing experiment — taken on **2026-08-07**.
Dollars per **million** tokens. A frozen table, never queried over the
network: refreshing it from a more recent snapshot is an explicit human
choice (new date comment), never an automatic update.

The league's 8 models (7 via OpenAI-compatible OpenRouter + 1 native
Anthropic) and the 4 Anthropic cache fields (`cache_read` / `cache_write` —
`claude-haiku-4-5` only, see `pokerlm/llm/client.py`:
minimum cacheable size 4,096 tokens, default TTL 5 min, write at ×1.25 of the
input price).
"""

from __future__ import annotations

from typing import Dict, NamedTuple, Optional


class ModelPricing(NamedTuple):
    """Price of a model, in dollars per million tokens. `cache_read_per_m`
    and `cache_write_per_m` stay `None` for models without an exposed prompt
    cache (all of them, except `claude-haiku-4-5` here)."""

    input_per_m: float
    output_per_m: float
    cache_read_per_m: Optional[float] = None
    cache_write_per_m: Optional[float] = None


# claude-haiku-4-5: $1/M in, $5/M out, cache read ≈ $0.10/M, cache write ×1.25
# of the input price (i.e. $1.25/M).
_HAIKU_INPUT = 1.00
_HAIKU_CACHE_WRITE_MULTIPLIER = 1.25

PRICING: Dict[str, ModelPricing] = {
    "deepseek-v4-flash": ModelPricing(input_per_m=0.14, output_per_m=0.28),
    "claude-haiku-4-5": ModelPricing(
        input_per_m=_HAIKU_INPUT,
        output_per_m=5.00,
        cache_read_per_m=0.10,
        cache_write_per_m=_HAIKU_INPUT * _HAIKU_CACHE_WRITE_MULTIPLIER,
    ),
    "openai/gpt-oss-120b": ModelPricing(input_per_m=0.037, output_per_m=0.17),
    "qwen/qwen3.7-flash": ModelPricing(input_per_m=0.03, output_per_m=0.13),
    "mistralai/mistral-small-3.2-24b-instruct": ModelPricing(input_per_m=0.094, output_per_m=0.25),
    "z-ai/glm-4.7-flash": ModelPricing(input_per_m=0.06, output_per_m=0.40),
    "google/gemini-3-flash-preview": ModelPricing(input_per_m=0.50, output_per_m=3.00),
    "moonshotai/kimi-k2.5": ModelPricing(input_per_m=0.57, output_per_m=2.85),
}

# The 8 ids, in the order of the table above — this is the list that
# `pokerlm/llm/preflight.py` pings and that the league iterates over.
MODEL_IDS = tuple(PRICING.keys())

# Only `claude-haiku-4-5` goes through the native Anthropic SDK here —
# the other 7 are OpenRouter model ids (OpenAI-compatible) except
# `deepseek-v4-flash`, served directly by the DeepSeek API.
ANTHROPIC_MODEL_ID = "claude-haiku-4-5"
DEEPSEEK_MODEL_ID = "deepseek-v4-flash"


def get_pricing(model_id: str) -> ModelPricing:
    """Price of the model `model_id`. Raises `KeyError` if absent from the
    table — never an invented price: a key outside the table is a reported
    error, not a silent cast."""
    return PRICING[model_id]


__all__ = [
    "ModelPricing",
    "PRICING",
    "MODEL_IDS",
    "ANTHROPIC_MODEL_ID",
    "DEEPSEEK_MODEL_ID",
    "get_pricing",
]
