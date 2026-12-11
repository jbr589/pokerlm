"""Judge DJ12 (D5, hours ledger and contention) of `pokerlm.betenc.d5.ledger` (contract DC9).

6 wall-clock hours of solver in all (smoke, pilot, witnesses, main read, extreme), tracked by role in `WORKD/ledger.jsonl`.
The run takes at most 10 threads, at most 4 when a distillation process runs (`pgrep -af` on the pattern below, anchored on the
START of the command line: the old pattern `x|pokerlm.distill` matched the calling shell and the session itself, so it was never
empty), at least 12 GB of RAM available BEFORE EACH BATCH, and the evaluator caps BLAS / OpenMP at the threads it was given.

API pinned by these judges (module `pokerlm.betenc.d5.ledger`):

- `HOURS_CAP == 6.0`; `hours_by_role(entries) -> {role: hours}` (entries `{"role", "hours"}`); `hours_total(entries)`;
  `cap_reached(entries)` (`total >= 6.0`);
- `CONTENTION_PATTERN` (the extended regex of the protocol, as a string), `is_contention(cmdline)`,
  `threads_allowed(process_list)` over lines of `pgrep -af` (with or without the leading PID): `THREADS_DISTILL == 4` when a line
  matches, `THREADS_MAX == 10` otherwise;
- `RAM_NEED_GB == 12`, `ram_ok(available_gb, need_gb=12)`, `run_batches(batches, free_gb, run)`: before EACH batch calls `free_gb()`
  and raises `RamLow` (running nothing more) when it is below the need, else `run(batch)`;
- `blas_env(threads) -> {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"}` as strings, `ValueError` outside 1..10;
- `work_dir(env) -> Path`: `env["POKERLM_BETENC_WORK"]` or `~/.local/share/pokerlm-betenc` (`expanduser`).

Mutations these judges must catch: the cap ignored, the old pattern accepted, the RAM checked once, the thread ceiling ignored.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from pokerlm.betenc.d5 import ledger as L


def test_hours_are_summed_by_role():
    entries = [{"role": "pilot", "hours": 1.5}, {"role": "pilot", "hours": 2.0}, {"role": "main", "hours": 2.0},
               {"role": "witness", "hours": 0.5}]
    assert L.hours_by_role(entries) == {"pilot": 3.5, "main": 2.0, "witness": 0.5}
    assert L.hours_total(entries) == pytest.approx(6.0)


def test_cap_stops_at_six_hours():
    """Exactly 6.0 h is the cap (reached); 5.99 h is not. Mutation: the cap ignored or `>`."""
    assert L.HOURS_CAP == 6.0
    assert L.cap_reached([{"role": "main", "hours": 6.0}]) is True
    assert L.cap_reached([{"role": "main", "hours": 5.99}]) is False
    assert L.cap_reached([{"role": "pilot", "hours": 3.0}, {"role": "main", "hours": 3.0}]) is True
    assert L.cap_reached([]) is False


def test_pattern_matches_distillation_and_solver_command_lines():
    assert L.is_contention("/x/python3 -m pokerlm.distill generate") is True
    assert L.is_contention("/home/u/.venv/bin/python -m pokerlm.distill generate --tier tr") is True
    assert L.is_contention("/x/console_solver --a") is True


def test_pattern_rejects_the_shell_and_the_session_that_merely_mention_it():
    """The cause of the old pattern's flaw: the calling shell and the agent session carry the words in their arguments."""
    assert L.is_contention("""bash -c "pgrep -af 'x|pokerlm.distill'" """) is False
    assert L.is_contention("claude --add-dir /w -p run pokerlm.distill later") is False
    assert L.is_contention("pgrep -af ^[^ ]*python[^ ]* -m pokerlm.distill") is False
    assert L.is_contention("vim pokerlm/distill/notes") is False
    assert re.findall("x|pokerlm.distill", """bash -c "pgrep -af 'x|pokerlm.distill'" """)  # the old pattern would have matched


def test_threads_allowed_by_contention():
    """`pgrep -af` prints `PID command`. Distillation running: 4 threads; nothing: 10. Mutation: the ceiling ignored."""
    assert L.THREADS_MAX == 10 and L.THREADS_DISTILL == 4
    assert L.threads_allowed([]) == 10
    assert L.threads_allowed(["4242 /x/python3 -m pokerlm.distill generate --tier tr"]) == 4
    assert L.threads_allowed(["4243 /w/console_solver.distill input.txt"]) == 4
    assert L.threads_allowed(["77 bash -c pgrep -af 'x|pokerlm.distill'", "78 claude -p pokerlm.distill"]) == 10
    assert L.threads_allowed(["1 /x/python3 -m pokerlm.distill generate", "2 vim x"]) == 4


def test_ram_is_a_per_batch_condition():
    assert L.RAM_NEED_GB == 12
    assert L.ram_ok(12, 12) is True and L.ram_ok(11, 12) is False and L.ram_ok(17) is True


def test_ram_is_checked_before_every_batch_not_once():
    """Free memory by batch: 20, 20, 8, 20: batches 0 and 1 run, batch 2 is refused and nothing runs after. Mutation: the RAM read
    once at the start (all four batches would run)."""
    free = iter([20, 20, 8, 20])
    ran = []
    with pytest.raises(L.RamLow):
        L.run_batches(["b0", "b1", "b2", "b3"], lambda: next(free), ran.append)
    assert ran == ["b0", "b1"]
    ran.clear()
    assert L.run_batches(["a", "b"], lambda: 16, ran.append) is None and ran == ["a", "b"]


def test_blas_env_caps_the_evaluator_threads():
    assert L.blas_env(4) == {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    assert L.blas_env(10)["OMP_NUM_THREADS"] == "10"
    for bad in (0, 11, -1):
        with pytest.raises(ValueError):
            L.blas_env(bad)


def test_work_dir_comes_from_the_environment_with_a_home_relative_default(monkeypatch):
    """No personal path in the code: the variable, else `~/.local/share/pokerlm-betenc` through `expanduser`."""
    assert L.work_dir({"POKERLM_BETENC_WORK": "/x/w"}) == Path("/x/w")
    monkeypatch.setenv("HOME", "/h")
    assert L.work_dir({}) == Path("/h/.local/share/pokerlm-betenc")
