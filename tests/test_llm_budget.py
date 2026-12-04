"""Tests of `pokerlm.llm.budget` — spending guard
(token-maxing). No network: `cost_usd` is pure, `BudgetTracker`
only accumulates hand-made `usage` values.

Three families:

  (a) `cost_usd` on constructed cases, including a case with cache
      (`TestCostUsd`);
  (b) `BudgetTracker` freezes `"cap_usd"` as soon as the cap is crossed and never
      unfreezes, even against a later `abort()` — with an
      **inverted witness**: under the cap, `stop_reason` stays `None`, to
      prove that the test above really measures something (`TestBudgetTracker`);
  (c) construction validation (`cap_usd` must be strictly positive).
"""

from __future__ import annotations

import pytest

from pokerlm.llm.budget import BudgetTracker, cost_usd
from pokerlm.llm.pricing import PRICING, ModelPricing


class TestCostUsd:
    def test_input_and_output_only(self):
        pricing = ModelPricing(input_per_m=0.14, output_per_m=0.28)
        usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
        assert cost_usd(usage, pricing) == pytest.approx(0.14 + 0.28)

    def test_missing_fields_default_to_zero(self):
        pricing = ModelPricing(input_per_m=1.0, output_per_m=5.0)
        assert cost_usd({}, pricing) == pytest.approx(0.0)

    def test_anthropic_style_usage_with_cache(self):
        """Case with cache: `input_tokens` is the UNCACHED remainder on the
        Anthropic side — the billed total is the sum of the 3 input fields, not
        just `input_tokens`."""
        pricing = PRICING["claude-haiku-4-5"]
        usage = {
            "input_tokens": 100_000,  # uncached remainder
            "output_tokens": 50_000,
            "cache_creation_input_tokens": 200_000,
            "cache_read_input_tokens": 300_000,
        }
        expected = (
            100_000 * pricing.input_per_m
            + 50_000 * pricing.output_per_m
            + 200_000 * pricing.cache_write_per_m
            + 300_000 * pricing.cache_read_per_m
        ) / 1_000_000.0
        assert cost_usd(usage, pricing) == pytest.approx(expected)

    def test_cache_without_dedicated_rate_falls_back_to_input_rate(self):
        """A `pricing` without a cache rate (the league's 7 OpenRouter/DeepSeek
        models) must never return a zero cost for non-zero cache
        tokens — documented fallback on `input_per_m`."""
        pricing = ModelPricing(input_per_m=0.5, output_per_m=1.0)
        usage = {"cache_creation_input_tokens": 1_000_000, "cache_read_input_tokens": 1_000_000}
        assert cost_usd(usage, pricing) == pytest.approx(0.5 + 0.5)

    def test_non_numeric_and_negative_infinity_fields_are_ignored(self):
        pricing = ModelPricing(input_per_m=1.0, output_per_m=1.0)
        usage = {"input_tokens": "lots", "output_tokens": float("nan")}
        assert cost_usd(usage, pricing) == pytest.approx(0.0)

    def test_zero_usage_is_free(self):
        pricing = PRICING["moonshotai/kimi-k2.5"]
        usage = {"input_tokens": 0, "output_tokens": 0}
        assert cost_usd(usage, pricing) == 0.0


class TestBudgetTrackerConstruction:
    def test_rejects_non_positive_cap(self):
        with pytest.raises(ValueError):
            BudgetTracker(cap_usd=0.0)
        with pytest.raises(ValueError):
            BudgetTracker(cap_usd=-1.0)

    def test_accepts_positive_cap(self):
        tracker = BudgetTracker(cap_usd=0.01)
        assert tracker.cap_usd == 0.01
        assert tracker.stop_reason is None
        assert tracker.total_usd == 0.0


class TestBudgetTrackerFreezes:
    """The core of the contract: `stop_reason` freezes at the first crossing
    and never unfreezes — neither through new calls under the cap (already
    crossed, hence without effect), nor through an `abort()` arriving afterwards."""

    def _pricing(self) -> ModelPricing:
        return ModelPricing(input_per_m=1.0, output_per_m=1.0)

    def test_freezes_cap_usd_once_cap_is_exceeded(self):
        tracker = BudgetTracker(cap_usd=0.5)
        pricing = self._pricing()

        # 300k input tokens @ $1/M = $0.30 — under the cap, stop_reason stays None.
        tracker.record({"input_tokens": 300_000}, pricing)
        assert tracker.stop_reason is None

        # +300k -> total $0.60 > cap $0.50: crossed, freezes "cap_usd".
        tracker.record({"input_tokens": 300_000}, pricing)
        assert tracker.stop_reason == "cap_usd"
        assert tracker.should_stop() is True

    def test_does_not_unfreeze_on_further_records(self):
        tracker = BudgetTracker(cap_usd=0.1)
        pricing = self._pricing()
        tracker.record({"input_tokens": 1_000_000}, pricing)  # $1.00 > $0.10 -> frozen.
        assert tracker.stop_reason == "cap_usd"

        # Carrying on accumulating never changes the reason already frozen.
        tracker.record({"input_tokens": 1}, pricing)
        assert tracker.stop_reason == "cap_usd"

    def test_abort_after_cap_frozen_does_not_override_reason(self):
        tracker = BudgetTracker(cap_usd=0.1)
        pricing = self._pricing()
        tracker.record({"input_tokens": 1_000_000}, pricing)
        assert tracker.stop_reason == "cap_usd"

        tracker.abort()
        assert tracker.stop_reason == "cap_usd"  # never overwritten by "aborted".

    def test_abort_freezes_aborted_when_nothing_frozen_yet(self):
        tracker = BudgetTracker(cap_usd=1.0)
        tracker.abort()
        assert tracker.stop_reason == "aborted"
        assert tracker.should_stop() is True

    def test_witness_stays_unfrozen_under_the_cap(self):
        """Inverted witness: a usage that never crosses the cap leaves
        `stop_reason` at `None` — proof that the tests above really
        measure a trigger, not an always-true artefact."""
        tracker = BudgetTracker(cap_usd=10.0)
        pricing = self._pricing()
        for _ in range(5):
            tracker.record({"input_tokens": 100_000, "output_tokens": 50_000}, pricing)
        assert tracker.stop_reason is None
        assert tracker.should_stop() is False
        assert tracker.total_usd < tracker.cap_usd

    def test_record_keeps_accumulating_after_freeze(self):
        """`record()` never silently truncates the total, even when frozen — see
        the module's doctrine: it is up to the caller to stop calling."""
        tracker = BudgetTracker(cap_usd=0.1)
        pricing = self._pricing()
        tracker.record({"input_tokens": 1_000_000}, pricing)  # $1.00, freezes.
        total_after_freeze = tracker.total_usd
        tracker.record({"input_tokens": 1_000_000}, pricing)  # another $1.00.
        assert tracker.total_usd == pytest.approx(total_after_freeze + 1.0)
        assert tracker.stop_reason == "cap_usd"
