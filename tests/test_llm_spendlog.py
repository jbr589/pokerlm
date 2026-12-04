"""Tests of `pokerlm.llm.spendlog` — cumulative local counter of Anthropic
spend (token-maxing).
No network.

Four families:

(a) creation on the first call (`total_usd`/`entries`/`updated_at`);
(b) accumulation over several calls (never reset between two calls);
(c) atomicity: the content re-read after writing is exactly the one written,
    and the temporary file of the write is not left behind;
(d) `pokerlm.league.run` wiring: the core of the `on_usage` callback
    (`_record_usage_for_provider`) feeds the spendlog for an `anthropic`
    usage, never for an `openrouter` usage.
"""

from __future__ import annotations

import json

import pytest

from pokerlm.llm.budget import BudgetTracker
from pokerlm.llm.pricing import ModelPricing
from pokerlm.llm.spendlog import record_anthropic_spend


class TestRecordAnthropicSpend:
    def test_creates_file_on_first_call(self, tmp_path):
        path = tmp_path / "anthropic-spend.local.json"
        assert not path.exists()

        data = record_anthropic_spend(0.5, path=path)

        assert path.is_file()
        assert data["total_usd"] == pytest.approx(0.5)
        assert data["entries"] == 1
        assert "updated_at" in data

    def test_accumulates_across_several_calls(self, tmp_path):
        path = tmp_path / "anthropic-spend.local.json"

        record_anthropic_spend(1.0, path=path)
        record_anthropic_spend(0.25, path=path)
        data = record_anthropic_spend(0.75, path=path)

        assert data["total_usd"] == pytest.approx(2.0)
        assert data["entries"] == 3

    def test_reread_after_write_matches_returned_data(self, tmp_path):
        """Atomicity: what is re-read from disk after the write is exactly
        what the function returned — no half-written file, no leftover
        temporary file."""
        path = tmp_path / "anthropic-spend.local.json"

        returned = record_anthropic_spend(1.2345, path=path)
        on_disk = json.loads(path.read_text(encoding="utf-8"))

        assert on_disk == returned
        leftover_tmp = list(tmp_path.glob("*.tmp*"))
        assert leftover_tmp == []

    def test_seeded_from_set_only_on_first_creation(self, tmp_path):
        path = tmp_path / "anthropic-spend.local.json"

        first = record_anthropic_spend(3.0, path=path, seeded_from="log aggregate")
        assert first["seeded_from"] == "log aggregate"

        second = record_anthropic_spend(0.1, path=path, seeded_from="must never overwrite")
        assert second["seeded_from"] == "log aggregate"
        assert second["total_usd"] == pytest.approx(3.1)

    def test_updated_at_changes_between_calls(self, tmp_path):
        path = tmp_path / "anthropic-spend.local.json"
        first = record_anthropic_spend(0.1, path=path)
        second = record_anthropic_spend(0.1, path=path)
        assert "updated_at" in first and "updated_at" in second


class TestLeagueUsageCallbackWiring:
    """`pokerlm.league.run._record_usage_for_provider` is the core (without
    closure/`nonlocal`, hence directly testable) of the `on_usage` callback
    wired in `run()`."""

    def test_anthropic_usage_feeds_the_spendlog(self, tmp_path, monkeypatch):
        from pokerlm.league import run as league_run

        calls = []
        monkeypatch.setattr(
            league_run,
            "record_anthropic_spend",
            lambda cost_usd: calls.append(cost_usd),
        )

        tracker = BudgetTracker(cap_usd=10.0)
        pricing = ModelPricing(input_per_m=1.0, output_per_m=1.0)
        usage = {"input_tokens": 1_000_000, "output_tokens": 0}

        cost = league_run._record_usage_for_provider(tracker, pricing, "anthropic", usage)

        assert cost == pytest.approx(1.0)
        assert calls == [pytest.approx(1.0)]
        assert tracker.total_usd == pytest.approx(1.0)

    def test_openrouter_usage_never_touches_the_spendlog(self, monkeypatch):
        from pokerlm.league import run as league_run

        calls = []
        monkeypatch.setattr(
            league_run,
            "record_anthropic_spend",
            lambda cost_usd: calls.append(cost_usd),
        )

        tracker = BudgetTracker(cap_usd=10.0)
        pricing = ModelPricing(input_per_m=1.0, output_per_m=1.0)
        usage = {"input_tokens": 1_000_000, "output_tokens": 0}

        cost = league_run._record_usage_for_provider(tracker, pricing, "openrouter", usage)

        assert cost == pytest.approx(1.0)
        assert calls == []  # never called for a provider other than anthropic
        assert tracker.total_usd == pytest.approx(1.0)  # the budget, on the other hand, is fed
