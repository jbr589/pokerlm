"""Tests of `pokerlm.llm.runlog` — append-only log + status
(token-maxing). No network.

Three families:

(a) log hygiene: no secret and no full prompt in a line (only the prompt's
    `sha256`, response truncated to 500 characters);
(b) idempotent resume: write N lines, "kill" (close) the log, reopen a fresh
    instance on the same `(dir, run_id)`, check that `already_done()`
    returns exactly the N keys, that a second pass rewrites none of them,
    and that a truncated last line is ignored with a `RuntimeWarning`
    rather than crashing the read;
(c) atomic status: `write_status` rewrites the whole file on every call, and
    `marker` is strictly increasing (liveness probe).
"""

from __future__ import annotations

import json

import pytest

from pokerlm.llm.runlog import RunLog

FAKE_KEY_LOOKING_VALUE = "FAKEKEY-should-never-appear-anywhere-abcdEFGH12345678"


def _record_n(run_log: RunLog, n: int, *, key_prefix: str = "seed") -> list:
    keys = []
    for i in range(n):
        key = f"{key_prefix}|{i}"
        run_log.record(
            key,
            model="deepseek-v4-flash",
            prompt=f"full prompt number {i} — {FAKE_KEY_LOOKING_VALUE}",
            response_text=f"model response number {i}",
            usage={"input_tokens": 10, "output_tokens": 5},
            cost_usd=0.0001,
        )
        keys.append(key)
    return keys


class TestHygiene:
    def test_no_secret_and_no_full_prompt_in_jsonl(self, tmp_path):
        run_log = RunLog(tmp_path, "run-1")
        run_log.record(
            "k1",
            model="deepseek-v4-flash",
            prompt=f"contains a fake key {FAKE_KEY_LOOKING_VALUE} and lots of text",
            response_text="x" * 1000,
            usage={"input_tokens": 1, "output_tokens": 1},
            cost_usd=0.0,
        )
        run_log.close()

        raw = run_log.paths.jsonl.read_text(encoding="utf-8")
        assert FAKE_KEY_LOOKING_VALUE not in raw
        assert "contains a fake key" not in raw  # no plain-text fragment of the prompt

        line = json.loads(raw.strip().splitlines()[0])
        assert "prompt" not in line
        assert len(line["prompt_sha256"]) == 64  # sha256 hex
        assert len(line["response_excerpt"]) == 500  # truncated

    def test_manifest_written_once(self, tmp_path):
        run_log = RunLog(tmp_path, "run-1")
        run_log.write_manifest("template v1", extra_field="a")
        run_log.write_manifest("template v2 — must never appear", extra_field="b")
        run_log.close()

        data = json.loads(run_log.paths.manifest.read_text(encoding="utf-8"))
        assert data["prompt_template"] == "template v1"
        assert data["extra_field"] == "a"


class TestResume:
    def test_already_done_returns_exactly_the_written_keys(self, tmp_path):
        run_log = RunLog(tmp_path, "run-resume")
        keys = _record_n(run_log, 20)
        run_log.close()  # "kill" the run

        reopened = RunLog(tmp_path, "run-resume")  # fresh instance, same run_id
        assert reopened.already_done() == set(keys)
        reopened.close()

    def test_resume_never_rewrites_an_already_done_key(self, tmp_path):
        run_log = RunLog(tmp_path, "run-resume-2")
        keys = _record_n(run_log, 10)
        run_log.close()

        resumed = RunLog(tmp_path, "run-resume-2")
        done = resumed.already_done()
        # The caller skips the keys already done — here we simulate a run that
        # replays ONLY the keys not done (none in this case).
        remaining = [k for k in [f"seed|{i}" for i in range(10)] if k not in done]
        assert remaining == []

        line_count_before = len(resumed.paths.jsonl.read_text(encoding="utf-8").splitlines())
        # Nothing to replay: no new line must be written for the keys already
        # done.
        assert line_count_before == 10
        resumed.close()

    def test_truncated_last_line_is_ignored_with_warning(self, tmp_path):
        run_log = RunLog(tmp_path, "run-truncation")
        keys = _record_n(run_log, 5)
        run_log.close()

        # Simulates a cut in the middle of a `write`: we append an incomplete
        # JSON fragment at the very end of the file, by hand (never via `record`).
        with open(run_log.paths.jsonl, "a", encoding="utf-8") as fh:
            fh.write('{"idempotency_key": "seed|5", "model": "deep')  # truncated, no final \n

        reopened = RunLog(tmp_path, "run-truncation")
        with pytest.warns(RuntimeWarning):
            done = reopened.already_done()

        assert done == set(keys)  # the 5 valid lines, never the truncated 6th
        assert "seed|5" not in done
        reopened.close()

    def test_empty_trailing_lines_are_silently_ignored(self, tmp_path):
        """An empty line (normal end of file, `\\n\\n`) is NOT a
        truncation — it must emit no warning."""
        run_log = RunLog(tmp_path, "run-empty")
        keys = _record_n(run_log, 3)
        with open(run_log.paths.jsonl, "a", encoding="utf-8") as fh:
            fh.write("\n")
        run_log.close()

        reopened = RunLog(tmp_path, "run-empty")
        import warnings as warnings_module

        with warnings_module.catch_warnings():
            warnings_module.simplefilter("error")  # any warning fails the test
            done = reopened.already_done()
        assert done == set(keys)
        reopened.close()


class TestStatus:
    def test_write_status_is_atomic_and_readable(self, tmp_path):
        run_log = RunLog(tmp_path, "run-status")
        run_log.write_status(done=1, total=10, cost_usd_by_key={"deepseek-v4-flash": 0.01}, stop_reason=None, last_error=None)

        status = run_log.read_status()
        assert status["done"] == 1
        assert status["total"] == 10
        assert status["stop_reason"] is None
        assert status["cost_usd_by_key"] == {"deepseek-v4-flash": 0.01}
        assert "updated_at" in status
        run_log.close()

    def test_marker_is_monotonically_increasing(self, tmp_path):
        run_log = RunLog(tmp_path, "run-marker")
        markers = []
        for i in range(5):
            run_log.write_status(done=i, total=10, cost_usd_by_key={}, stop_reason=None, last_error=None)
            markers.append(run_log.read_status()["marker"])
        run_log.close()

        assert markers == sorted(markers)
        assert len(set(markers)) == len(markers)  # strictly increasing, never stagnant

    def test_stop_reason_and_last_error_round_trip(self, tmp_path):
        run_log = RunLog(tmp_path, "run-stop")
        run_log.write_status(
            done=3, total=3, cost_usd_by_key={"claude-haiku-4-5": 0.5},
            stop_reason="cap_usd", last_error="PrefixTooLongError on deal 42",
        )
        status = run_log.read_status()
        assert status["stop_reason"] == "cap_usd"
        assert "42" in status["last_error"]
        run_log.close()


class TestNoRunLogFileIsMissing:
    def test_already_done_on_fresh_run_is_empty(self, tmp_path):
        run_log = RunLog(tmp_path, "run-new")
        assert run_log.already_done() == set()
        run_log.close()

    def test_read_status_before_any_write_is_none(self, tmp_path):
        run_log = RunLog(tmp_path, "run-new-2")
        assert run_log.read_status() is None
        run_log.close()
