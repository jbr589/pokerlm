"""Tests of `pokerlm.flushcorpus.generate` — the coverage schedule, the
tolerant JSON parsing, the `--stats` report (all pure, no network), and the
full generation loop with a fake transport (pattern of
`tests/test_llm_client.py`: `OpenAICompatClient` receives `transport=`,
never an open socket).

The full-loop tests (`TestGenerateCorpusOffline`) label every accepted
situation via `pokerlm.flushcorpus.label` — so they skip if
`libpokereval.so` is missing, like `tests/test_flushcorpus_label.py`.
"""

from __future__ import annotations

import json

import pytest

from pokerlm import eval7_c
from pokerlm.flushcorpus import generate as generate_module
from pokerlm.flushcorpus.generate import (
    DEFAULT_BATCH_SIZE,
    board_texture,
    compute_stats,
    coverage_batches,
    format_stats,
    generate_corpus,
    parse_json_array,
)
from pokerlm.flushcorpus.schema import STREETS
from pokerlm.llm.client import OpenAICompatClient
from pokerlm.llm.pricing import DEEPSEEK_MODEL_ID

FAKE_KEY_VALUE = "FAKEKEY-abcdEFGH12345678-do-not-leak"


class TestCoverageBatches:
    def test_batch_sizes_sum_to_requested_total(self):
        batches = coverage_batches(37, seed=1)
        assert sum(n for _, _, n in batches) == 37

    def test_no_batch_exceeds_max_batch_size(self):
        batches = coverage_batches(100, seed=1, batch_size=20)
        assert all(n <= 20 for _, _, n in batches)

    def test_zero_situations_gives_empty_plan(self):
        assert coverage_batches(0, seed=1) == []

    def test_every_street_is_covered_over_enough_situations(self):
        batches = coverage_batches(9 * DEFAULT_BATCH_SIZE, seed=7, batch_size=DEFAULT_BATCH_SIZE)
        streets_seen = {street for street, _, _ in batches}
        assert streets_seen == set(STREETS)

    def test_deterministic_for_same_seed(self):
        assert coverage_batches(50, seed=3) == coverage_batches(50, seed=3)

    def test_different_seeds_can_change_the_order(self):
        a = coverage_batches(50, seed=1)
        b = coverage_batches(50, seed=2)
        assert a != b


class TestParseJsonArray:
    def test_bare_array(self):
        items = parse_json_array('[{"hero": ["Ah", "Kh"]}, {"hero": ["2c", "3c"]}]')
        assert len(items) == 2

    def test_array_wrapped_in_markdown_fence(self):
        text = '```json\n[{"hero": ["Ah", "Kh"]}]\n```'
        items = parse_json_array(text)
        assert items == [{"hero": ["Ah", "Kh"]}]

    def test_prose_before_and_after_the_array_is_tolerated(self):
        text = 'Here is the requested batch:\n[{"hero": ["Ah", "Kh"]}]\nEnd.'
        items = parse_json_array(text)
        assert items == [{"hero": ["Ah", "Kh"]}]

    def test_garbage_returns_empty_list_never_raises(self):
        assert parse_json_array("this is not JSON") == []

    def test_non_list_json_returns_empty_list(self):
        assert parse_json_array('{"hero": ["Ah", "Kh"]}') == []


class TestBoardTexture:
    def test_monotone(self):
        assert board_texture(["2h", "5h", "9h"]) == "monotone"

    def test_two_tone(self):
        assert board_texture(["2h", "5h", "9c"]) == "two-tone"

    def test_rainbow(self):
        assert board_texture(["2h", "5c", "9d"]) == "rainbow"


class TestComputeStats:
    def test_reads_situations_and_summary_rows(self, tmp_path):
        path = tmp_path / "corpus.jsonl"
        rows = [
            {
                "hero": ["2h", "4h"], "board": ["7h", "9h", "2c"], "street": "FLOP",
                "intent": "flush_draw", "note": "", "llm_label": "flush_draw",
                "class_7462": 500, "category": "couleur", "taxonomy": "flush_draw",
                "intent_matches_truth": True, "llm_label_matches_truth": True,
                "canonical_key": "2c,2h,4h,7h,9h",
            },
            {
                "hero": ["Ah", "Kh"], "board": ["Qh", "Jh", "Th", "2c", "3d"], "street": "RIVER",
                "intent": "flush_made", "note": "", "llm_label": "flush_made",
                "class_7462": 1, "category": "quinte flush", "taxonomy": "flush_made",
                "intent_matches_truth": True, "llm_label_matches_truth": True,
                "canonical_key": "2c,3d,Ah,Jh,Kh,Qh,Th",
            },
            {"_summary": True, "rejected_duplicates": 3, "rejected_invalid": 1},
        ]
        with open(path, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")

        stats = compute_stats(path)
        assert stats.total_situations == 2
        assert stats.by_street == {"FLOP": 1, "RIVER": 1}
        assert stats.by_taxonomy == {"flush_draw": 1, "flush_made": 1}
        assert stats.rejected_duplicates_total == 3
        assert stats.rejected_invalid_total == 1
        assert stats.runs_summarized == 1
        assert stats.llm_label_present == 2
        assert stats.llm_label_disagreements == 0
        # Never raises and returns a usable string.
        assert "duplicates rejected" in format_stats(stats)

    def test_malformed_line_is_skipped_with_warning(self, tmp_path):
        path = tmp_path / "corpus.jsonl"
        path.write_text('not json\n{"street": "FLOP", "taxonomy": "none", "board": []}\n', encoding="utf-8")
        with pytest.warns(RuntimeWarning):
            stats = compute_stats(path)
        assert stats.total_situations == 1

    def test_empty_file_gives_zeroed_stats(self, tmp_path):
        path = tmp_path / "empty.jsonl"
        path.write_text("", encoding="utf-8")
        stats = compute_stats(path)
        assert stats.total_situations == 0
        assert stats.runs_summarized == 0


AVAILABLE = eval7_c.is_available()

_skip_no_binary = pytest.mark.skipif(
    not AVAILABLE,
    reason=(
        f"{eval7_c.library_path()} missing — run `make -C eval libpokereval.so` "
        "(or set POKER_EVAL_DIR) before running this test."
    ),
)


def _fake_client(monkeypatch, responses):
    """Injected DeepSeek client, fake transport that returns `responses` (a
    list of texts) in a loop — never any network, pattern of
    `tests/test_llm_client.py`."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", FAKE_KEY_VALUE)
    calls = {"n": 0}

    def transport(url, headers, body, timeout_s):
        text = responses[min(calls["n"], len(responses) - 1)]
        calls["n"] += 1
        payload = {
            "model": "deepseek-v4-flash",
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 50},
        }
        return json.dumps(payload).encode("utf-8")

    client = OpenAICompatClient(
        base_url="http://example.invalid/chat",
        model="deepseek-v4-flash",
        api_key_env_var="DEEPSEEK_API_KEY",
        transport=transport,
        sleep_fn=lambda _s: None,
    )
    return client, calls


_BOARD_LEN_BY_STREET = {"FLOP": 3, "TURN": 4, "RIVER": 5}


def _board_for_street(street: str) -> list:
    """A board of the right length for `street`, always with 3 hearts
    first (hence `flush_made` with the hero `2h/4h`, whatever the
    street) — the filler cards (`2c`, `3d`) are neither hearts nor
    duplicates."""
    hearts = ["7h", "9h", "Jh"]
    fillers = ["2c", "3d"]
    n = _BOARD_LEN_BY_STREET[street]
    return (hearts + fillers)[:n]


def _flush_made_client(monkeypatch):
    """Fake client whose response adapts to the street **actually
    requested** in the user prompt — avoids depending on the order
    (shuffled by the seed) in which `coverage_batches()` picks its
    first street × target cell."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", FAKE_KEY_VALUE)
    calls = {"n": 0}

    def transport(url, headers, body, timeout_s):
        calls["n"] += 1
        request = json.loads(body)
        user_prompt = request["messages"][1]["content"]
        street = next(s for s in STREETS if s in user_prompt)
        item = {
            "hero": ["2h", "4h"],
            "board": _board_for_street(street),
            "label": "flush_made",
            "note": "heart flush made",
        }
        payload = {
            "model": "deepseek-v4-flash",
            "choices": [{"message": {"role": "assistant", "content": json.dumps([item])}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 50},
        }
        return json.dumps(payload).encode("utf-8")

    client = OpenAICompatClient(
        base_url="http://example.invalid/chat",
        model="deepseek-v4-flash",
        api_key_env_var="DEEPSEEK_API_KEY",
        transport=transport,
        sleep_fn=lambda _s: None,
    )
    return client, calls


_FLUSH_MADE_BATCH = json.dumps(
    [
        {
            "hero": ["2h", "4h"],
            "board": ["7h", "9h", "Jh", "2c", "3d"],
            "label": "flush_made",
            "note": "heart flush made",
        }
    ]
)


@_skip_no_binary
class TestGenerateCorpusOffline:
    def test_accepts_a_valid_situation_and_writes_a_summary_line(self, tmp_path, monkeypatch):
        client, _ = _flush_made_client(monkeypatch)
        out_path = tmp_path / "out.jsonl"

        summary = generate_corpus(
            n_situations=1,
            cap_usd=10.0,
            out_path=out_path,
            seed=0,
            run_dir=tmp_path / "runs",
            run_id="test-run",
            client=client,
        )

        assert summary.produced == 1
        lines = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines()]
        situations = [l for l in lines if not l.get("_summary")]
        summaries = [l for l in lines if l.get("_summary")]
        assert len(situations) == 1
        assert len(summaries) == 1
        assert situations[0]["taxonomy"] == "flush_made"
        assert situations[0]["intent"] in ("flush_made", "flush_draw", "none")  # imposed by the code, never by the LLM
        assert situations[0]["llm_label"] == "flush_made"

    def test_duplicate_situations_across_batches_are_rejected(self, tmp_path, monkeypatch):
        # The same batch repeated: the 2nd occurrence of the same situation
        # must be counted as a duplicate, never rewritten.
        client, calls = _fake_client(monkeypatch, [_FLUSH_MADE_BATCH])
        out_path = tmp_path / "out.jsonl"

        summary = generate_corpus(
            n_situations=5,
            cap_usd=10.0,
            out_path=out_path,
            seed=0,
            run_dir=tmp_path / "runs",
            run_id="test-run-dup",
            client=client,
            batch_size=1,
        )

        # Only one distinct situation exists in the fake responses: we can
        # never produce more than one, the rest is rejected as a
        # duplicate (never an infinite loop, thanks to the safety bound).
        assert summary.produced == 1
        assert summary.rejected_duplicates >= 1

    def test_resuming_with_existing_output_tops_up_instead_of_duplicating(self, tmp_path, monkeypatch):
        client, _ = _flush_made_client(monkeypatch)
        out_path = tmp_path / "out.jsonl"

        first = generate_corpus(
            n_situations=1, cap_usd=10.0, out_path=out_path, seed=0,
            run_dir=tmp_path / "runs", run_id="resume-run", client=client,
        )
        assert first.produced == 1

        # Re-running with the same `n_situations` must find that the target
        # is already reached (counted from the existing file) and generate
        # nothing again: no batch attempted, `produced` stays at the total
        # already met.
        second = generate_corpus(
            n_situations=1, cap_usd=10.0, out_path=out_path, seed=0,
            run_dir=tmp_path / "runs", run_id="resume-run", client=client,
        )
        assert second.produced == 1
        assert second.batches_attempted == 0

    def test_invalid_json_response_produces_no_situation_but_never_raises(self, tmp_path, monkeypatch):
        client, _ = _fake_client(monkeypatch, ["this is not JSON"])
        out_path = tmp_path / "out.jsonl"

        summary = generate_corpus(
            n_situations=1, cap_usd=1.0, out_path=out_path, seed=0,
            run_dir=tmp_path / "runs", run_id="invalid-run", client=client,
        )
        assert summary.produced == 0


@_skip_no_binary
class TestGenerateCorpusDefaultClient:
    """`generate_corpus(client=None)` builds its own DeepSeek client —
    "reasoning off" wiring + raised read timeout (30% of the batches of the
    mass run ended in `TimeoutError` with the 30 s default, measured
    on the mass run of the flush strand). No network: `n_situations=0` makes
    the loop exit before the first `client.complete()` (`produced >= 0`
    from the first iteration), so the default client never needs to
    answer — only its construction is under test."""

    def test_default_client_carries_documented_extra_body_and_raised_timeout(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", FAKE_KEY_VALUE)
        out_path = tmp_path / "out.jsonl"

        captured: dict = {}
        real_make_deepseek_client = generate_module.make_deepseek_client

        def spying_make_deepseek_client(model, **kwargs):
            captured["model"] = model
            captured["kwargs"] = kwargs
            return real_make_deepseek_client(model, **kwargs)

        monkeypatch.setattr(generate_module, "make_deepseek_client", spying_make_deepseek_client)

        generate_corpus(
            n_situations=0,
            cap_usd=1.0,
            out_path=out_path,
            seed=0,
            run_dir=tmp_path / "runs",
            run_id="default-client-run",
        )

        assert captured["model"] == DEEPSEEK_MODEL_ID
        assert captured["kwargs"]["reasoning_off"] is True
        assert captured["kwargs"]["timeout_s"] == 60.0
