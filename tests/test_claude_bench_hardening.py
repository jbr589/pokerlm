"""Hardening judges of the "Claude bench" campaign mode, added after the review
of its first implementation. They complement `tests/test_claude_bench.py`
(whose assertions they never touch) and go through the same seams: the fake
client factory and the real parser/`run`; the ledger is also exercised directly.
No network, no key, no checkpoint.

What they pin, and the mutation that turns each one red:

  - unknown configuration key refused (exit 2, key named)      <- drop `_reject_unknown_keys`
  - a `reserve` left without `settle` (SIGKILL) is settled      <- neutralise `Ledger.settle_orphans`
  - another fragment's open `reserve` is NOT settled at start   <- drop the `pair_keys` restriction
  - the same pair of two runs never cancels out in the ledger   <- drop the `run_id` from `pair_key`
  - every ledger operation holds an exclusive `flock` around
    its read-modify-append, and 4 processes sharing one ledger
    never overspend the cap                                     <- remove the `flock(LOCK_EX)` call
  - a torn tail of the journal / an unreadable ledger line in the middle
    are healed / reported
"""

from __future__ import annotations

import fcntl
import json
import multiprocessing
import time
from pathlib import Path

import pytest

pytest.importorskip("torch")  # same convention as tests/test_claude_bench.py

from test_claude_bench import (  # noqa: E402  (the helpers of the acceptance judges)
    SMALL,
    _argv,
    _Factory,
    _invoke,
    _ledger_rows,
    _line_cost,
    _model_entry,
    _never_factory,
    _rows,
    _settled,
    _std_models,
    _write_config,
)

OPPONENT = "always-fold"
CELL = f"{SMALL}|{OPPONENT}"


def _play(tmp_path, cfg, *, run_id="bench", deals=2, seed_base=1000, budget=100.0, out=None, ledger=None, resume=False,
          factory=None):
    argv = _argv(tmp_path, config=cfg, models=SMALL, opponent=OPPONENT, deals=deals, run_id=run_id,
                 seed_base=seed_base, budget=budget, out=out, ledger=ledger, extra=["--resume"] if resume else [])
    return _invoke(argv, client_factory=factory or _Factory())


def _write_ledger(path, rows):
    Path(path).write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def _cell_run_id(run_id):
    """The run id of a cell's journal: `<--run-id>-<model>`."""
    return f"{run_id}-{SMALL}"


# ── Closed vocabulary of the configuration keys ───────────────────────────────


@pytest.mark.parametrize("where", ["campaign", "model", "analysis", "top"])
def test_h2_unknown_configuration_key_is_refused_with_exit_2_naming_it(tmp_path, where, capsys):
    models = [_model_entry(SMALL, size="small", reservation=0.25)]
    good = _write_config(tmp_path, models, name="good.toml")
    # Control: the same configuration without the typo runs, else "exit 2" proves nothing.
    assert _play(tmp_path, good, out=tmp_path / "ctrl", ledger=tmp_path / "ctrl.jsonl") == 0
    capsys.readouterr()

    if where == "model":
        models[0]["cell_cap_usdd"] = 1.0  # the typo of `cell_cap_usd`
        bad = _write_config(tmp_path, models, name="bad.toml")
        typo = "cell_cap_usdd"
    elif where == "campaign":
        bad = _write_config(tmp_path, models, name="bad.toml", pair_count=3)
        typo = "pair_count"
    elif where == "analysis":
        text = good.read_text(encoding="utf-8").replace("alpha = 0.05", "alpha = 0.05\nalphaa = 0.01")
        bad = tmp_path / "bad.toml"
        bad.write_text(text, encoding="utf-8")
        typo = "alphaa"
    else:
        bad = tmp_path / "bad.toml"
        bad.write_text(good.read_text(encoding="utf-8") + "\n[extra]\nx = 1\n", encoding="utf-8")
        typo = "extra"

    code = _play(tmp_path, bad, factory=_never_factory, out=tmp_path / "out", ledger=tmp_path / "bad-ledger.jsonl")
    assert code == 2
    assert typo in capsys.readouterr().err
    assert not (tmp_path / "out").exists(), "nothing may be written when the configuration is refused"


# ── --budget-usd with --config (review item I1) ───────────────────────────────


def test_h1_config_without_budget_is_refused_with_exit_2_before_any_client(tmp_path, capsys):
    cfg = _write_config(tmp_path, [_model_entry(SMALL, size="small", reservation=0.25)])
    code = _play(tmp_path, cfg, budget=None, factory=_never_factory)
    assert code == 2
    assert "--budget-usd" in capsys.readouterr().err


# ── Orphan reservations (a SIGKILL between `reserve` and `settle`) ────────────


def test_h3_a_reserve_left_without_settle_is_settled_at_the_journal_cost_on_resumption(tmp_path):
    cfg = _write_config(tmp_path, _std_models(reservation=0.25))
    out, ledger = tmp_path / "out", tmp_path / "ledger.jsonl"
    assert _play(tmp_path, cfg, deals=2, out=out, ledger=ledger) == 0
    cost = _line_cost(_rows(out, OPPONENT, SMALL))
    assert cost > 0

    # What a SIGKILL right after the last pair was journaled leaves behind: its `settle` is missing.
    kept = [row for row in _ledger_rows(ledger) if not (row["kind"] == "settle" and "|1001|" in row["pair_key"])]
    assert len(kept) == len(_ledger_rows(ledger)) - 1
    _write_ledger(ledger, kept)
    from pokerlm.league.campaign import Ledger

    assert len(Ledger(ledger).state(CELL).open_reserves) == 1

    assert _play(tmp_path, cfg, deals=2, out=out, ledger=ledger, resume=True) == 0
    state = Ledger(ledger).state(CELL)
    assert state.open_reserves == {}, "the orphan reservation must be settled on resumption"
    assert _settled(ledger) == pytest.approx(cost), "settled at what the journal says the pair cost"
    assert state.campaign_spent == pytest.approx(cost)


def test_h4_an_open_reserve_of_another_fragment_is_not_settled_at_start(tmp_path):
    from pokerlm.league.campaign import Ledger, pair_key

    cfg = _write_config(tmp_path, _std_models(reservation=0.25))
    out, ledger = tmp_path / "out", tmp_path / "ledger.jsonl"
    # Live reservations of the cell that this run (run-id `bench`, seeds 1000-1001) does NOT own:
    #   - the other fragment (`bench-b`), seeds far from this run's;
    #   - a pair of this run's own id but outside its seeds (the pilot of another size of campaign).
    other_fragment = pair_key(_cell_run_id("bench-b"), SMALL, 1375, OPPONENT)
    same_run_other_seed = pair_key(_cell_run_id("bench"), SMALL, 5000, OPPONENT)
    _write_ledger(ledger, [
        {"kind": "reserve", "cell": CELL, "pair_key": other_fragment, "usd": 0.25},
        {"kind": "reserve", "cell": CELL, "pair_key": same_run_other_seed, "usd": 0.25},
    ])

    assert _play(tmp_path, cfg, deals=2, out=out, ledger=ledger) == 0
    state = Ledger(ledger).state(CELL)
    assert set(state.open_reserves) == {(CELL, other_fragment), (CELL, same_run_other_seed)}, \
        "a reservation of a live fragment must stay open"
    cost = _line_cost(_rows(out, OPPONENT, SMALL))
    assert _settled(ledger) == pytest.approx(cost), "only this run's own pairs are settled"
    assert not [r for r in _ledger_rows(ledger) if r["kind"] == "settle" and r["pair_key"] in (other_fragment, same_run_other_seed)]


def test_h5_the_same_pair_of_two_runs_never_cancels_out_in_the_ledger():
    from pokerlm.league.campaign import pair_key

    pilot = pair_key(_cell_run_id("claude-bench-pilot"), SMALL, 1000, OPPONENT)
    main = pair_key(_cell_run_id("claude-bench-a"), SMALL, 1000, OPPONENT)
    assert pilot != main


def test_h5_a_settlement_of_the_pilot_does_not_close_the_reservation_of_the_main_run(tmp_path):
    from pokerlm.league.campaign import Ledger, pair_key

    pilot = pair_key(_cell_run_id("pilot"), SMALL, 1000, OPPONENT)
    main = pair_key(_cell_run_id("main"), SMALL, 1000, OPPONENT)
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ok, _ = ledger.try_reserve(CELL, main, 0.25, campaign_cap_usd=None, cell_cap_usd=None)
    assert ok
    ledger.settle(CELL, pilot, 0.1)  # the pilot finishes the same pair while the main run is mid-pair
    state = ledger.state(CELL)
    assert state.open_reserves == {(CELL, main): 0.25}
    assert state.campaign_spent == pytest.approx(0.35)


# ── Ledger concurrency: the exclusive lock ────────────────────────────────────


def test_h6_every_ledger_operation_holds_an_exclusive_flock_around_its_read_modify_append(tmp_path, monkeypatch):
    """Deterministic witness of the lock (the race itself is exercised by the multi-process test below):
    the spy sees LOCK_EX BEFORE the read, the append BEFORE the unlock, for each of the four operations."""
    from pokerlm.league import campaign
    from pokerlm.league.campaign import Ledger

    events = []
    real_flock, real_append, real_read = fcntl.flock, Ledger._append, Ledger._read

    def spy_flock(fd, op):
        events.append({fcntl.LOCK_EX: "EX", fcntl.LOCK_UN: "UN"}.get(op, str(op)))
        return real_flock(fd, op)

    def spy_append(self, fh, row):
        events.append("append")
        return real_append(self, fh, row)

    def spy_read(self, fh):
        events.append("read")
        return real_read(self, fh)

    monkeypatch.setattr(campaign.fcntl, "flock", spy_flock)
    monkeypatch.setattr(Ledger, "_append", spy_append)
    monkeypatch.setattr(Ledger, "_read", spy_read)

    ledger = Ledger(tmp_path / "ledger.jsonl")
    operations = {
        "state": lambda: ledger.state(CELL),
        "try_reserve": lambda: ledger.try_reserve(CELL, "k1", 0.25, campaign_cap_usd=10.0, cell_cap_usd=None),
        "settle": lambda: ledger.settle(CELL, "k1", 0.2),
        "settle_orphans": lambda: (ledger.try_reserve(CELL, "k2", 0.25, campaign_cap_usd=None, cell_cap_usd=None),
                                   events.clear(), ledger.settle_orphans(CELL, {"k2": 0.1}, ["k2"])),
    }
    expected = {
        "state": ["EX", "read", "UN"],
        "try_reserve": ["EX", "read", "append", "UN"],
        "settle": ["EX", "append", "UN"],
        "settle_orphans": ["EX", "read", "append", "UN"],
    }
    for name, operation in operations.items():
        events.clear()
        operation()
        assert events == expected[name], f"{name}: {events}"


def _hammer(path, cap, attempts, start, slow_s):
    """Worker process: gate a 1.0 USD pair, settle it, until the gate refuses `attempts` times in a row."""
    import pokerlm.league.campaign as campaign_module

    real_fold = campaign_module._fold

    def slow_fold(rows, cell):  # widens the read-modify-append window: without the lock, every process overspends
        state = real_fold(rows, cell)
        time.sleep(slow_s)
        return state

    campaign_module._fold = slow_fold
    ledger = campaign_module.Ledger(Path(path))
    start.wait()
    pid = multiprocessing.current_process().name
    for index in range(attempts):
        key = f"{pid}|{index}"
        admitted, _ = ledger.try_reserve("c|o", key, 1.0, campaign_cap_usd=cap, cell_cap_usd=None)
        if admitted:
            ledger.settle("c|o", key, 1.0)


def test_h7_four_processes_on_one_ledger_never_overspend_the_cap_nor_corrupt_a_line(tmp_path):
    path = tmp_path / "ledger.jsonl"
    cap, attempts, workers = 10.0, 12, 4
    context = multiprocessing.get_context("fork")
    start = context.Barrier(workers)
    processes = [context.Process(target=_hammer, args=(str(path), cap, attempts, start, 0.003), name=f"p{i}")
                 for i in range(workers)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=120)
        assert process.exitcode == 0

    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [json.loads(line) for line in lines]  # a corrupted / interleaved line raises here
    settled = sum(row["usd"] for row in rows if row["kind"] == "settle")
    reserved = [row for row in rows if row["kind"] == "reserve"]
    assert settled <= cap + 1e-9, f"{settled} USD settled under a cap of {cap}"
    assert len(reserved) == len([r for r in rows if r["kind"] == "settle"])
    # 48 attempts for 10 slots: an atomic gate admits exactly the cap, no less.
    assert settled == pytest.approx(cap)


# ── Torn journal tail, unreadable ledger line ─────────────────────────────────


def test_h8_a_journal_tail_without_newline_is_healed_before_the_next_append(tmp_path):
    from pokerlm.llm.runlog import RunLog

    log = RunLog(tmp_path, "run")
    log.record("k1", model="m", prompt="p", response_text="r", usage={}, cost_usd=0.1)
    log.close()
    with open(tmp_path / "run.jsonl", "a", encoding="utf-8") as fh:
        fh.write('{"idempotency_key": "torn", "cost')  # killed mid-write: no newline

    log = RunLog(tmp_path, "run")
    log.record("k2", model="m", prompt="p", response_text="r", usage={}, cost_usd=0.2)
    log.close()
    with pytest.warns(RuntimeWarning):  # the torn fragment alone is skipped...
        rows = RunLog(tmp_path, "run").read_rows()
    assert [row["idempotency_key"] for row in rows] == ["k1", "k2"]  # ...and the new row did not fuse with it


def test_h9_an_unreadable_ledger_line_in_the_middle_is_reported_but_a_torn_tail_is_tolerated(tmp_path, capsys):
    from pokerlm.league.campaign import Ledger

    path = tmp_path / "ledger.jsonl"
    path.write_text(
        json.dumps({"kind": "settle", "cell": CELL, "pair_key": "a", "usd": 0.5}) + "\n"
        + '{"kind": "settle", "ce\n'  # unreadable, in the middle
        + json.dumps({"kind": "settle", "cell": CELL, "pair_key": "b", "usd": 0.25}) + "\n"
        + '{"kind": "reserve", "ce',  # torn tail: tolerated, silent
        encoding="utf-8",
    )
    ledger = Ledger(path)
    state = ledger.state(CELL)
    assert state.campaign_spent == pytest.approx(0.75)
    err = capsys.readouterr().err
    assert "WARN" in err and ":2:" in err, err
    assert ":4:" not in err, "the torn last line is expected after a kill, not worth a warning"
    ledger.state(CELL)
    assert capsys.readouterr().err == "", "reported once per process, not at every ledger call"


# ── Checkpoint given as a directory; model id returned ≠ requested ────────────


def test_h10_a_checkpoint_directory_is_refused_with_an_explicit_message(tmp_path, capsys):
    cfg = _write_config(tmp_path, [_model_entry(SMALL, size="small", reservation=0.25)])
    folder = tmp_path / "ckpt-dir"
    folder.mkdir()
    code = _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="pokerlm", deals=1, budget=100.0,
                         extra=["--checkpoint", str(folder)]), client_factory=_never_factory)
    assert code == 2
    assert ".pt file" in capsys.readouterr().err


def test_h11_a_returned_model_id_that_differs_from_the_requested_one_warns_once_per_run(tmp_path, capsys):
    cfg = _write_config(tmp_path, [_model_entry(SMALL, size="small", reservation=0.25)])
    assert _play(tmp_path, cfg, deals=3) == 0  # the fake client answers `<id>-served`
    err = capsys.readouterr().err
    assert err.count("WARN the provider answered with model") == 1
    assert f"{SMALL}-served" in err
