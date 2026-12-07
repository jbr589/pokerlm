"""Acceptance judges of the "Claude bench" extension of `pokerlm league`
(`--config`, `--opponent`, `--ledger`, `--budget-usd`, `--stop-at`, `--estimate`).

Written BEFORE the implementation, from the bench contract only (never from
code to come), by an author distinct from the implementer: the judge must not
share the blind spots of the code it judges. They go through the named seams
only:

  - `pokerlm.league.run.run(args, *, client_factory=..., clock=...)` — the fake
    client and the fake clock are injected, nothing ever touches a network;
  - `pokerlm.league.bench.estimate` / `estimate_from_pilot` (pure module);
  - `pokerlm.llm.client.AnthropicClient(..., sdk_client=None)` with the SDK class
    replaced by a recording fake.

Every id, price and key below is FABRICATED (`bench-small-1`, 1000 USD per
million tokens...): nothing here is a real model, a real price or a real secret.

Hand-computed values (the expected numbers are never derived from the code):

  - one fake call = 100 input + 50 output tokens at 1000 / 2000 USD per Mtok:
    (100*1000 + 50*2000) / 1e6 = 0.2 USD;
  - `always-fold` in a duplicate pair, LLM answering `c` at its first decision:
    direct (LLM = seat 0 = small blind): the LLM limps, the big blind folds ->
    nets [+1.0, -1.0]; mirror (LLM = seat 1): the always-fold small blind folds
    first -> nets [-0.5, +0.5] (the LLM's own net is +0.5). Pair = +1.5 BB;
  - with `f` as the LLM's answer: direct [-0.5, +0.5], mirror [-0.5, +0.5]
    (LLM at seat 1 wins the small blind): pair = 0.0.

Failure witnesses (a judge never seen to bite protects nothing):

  - `test_j1_...` / `test_j2_...`: every refusal is paired with a control run
    that MUST succeed (a guard that always refuses would otherwise pass);
  - `test_j4_generous_cap_witness_plays_every_pair`: the same run without cap
    plays everything, so the cap tests really measure the cap;
  - `test_j6_no_deadline_witness_plays_every_pair`;
  - `test_j8_hygiene_scanner_detects_planted_leaks`: the hygiene scanner is
    proven to flag each family it claims to flag;
  - `test_j9_random_legal_stream_checker_bites_on_a_wrong_seed_rule`;
  - `test_j14_non_consecutive_aborts_never_trip_the_breaker`.

Imports of the code under judgement are deferred INSIDE the tests: a missing
module or function turns that test red, never the collection of the suite.
"""

from __future__ import annotations

import hashlib
import json
import re
import socket
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")  # same convention as tests/test_league_integrity.py

from pokerlm.llm.client import Completion

REPO_ROOT = Path(__file__).resolve().parents[1]

SMALL, MEDIUM, LARGE, ANCHOR = "bench-small-1", "bench-medium-1", "bench-large-1", "bench-anchor-1"
FAKE_KEY = "FAKEKEY-0123456789abcdef-do-not-leak"
UNUSED_SHA = "ab" * 32  # checkpoint_sha256 of configs whose runs never load a checkpoint

CALL_COST_USD = 0.2  # 100 in + 50 out at 1000 / 2000 USD per Mtok, see the module docstring


# ── Fabricated configuration ──────────────────────────────────────────────────


def _toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    return json.dumps(str(value))


def _model_entry(model_id, *, size, inp=1000.0, out=2000.0, reservation=None, cap=None, provider="anthropic"):
    entry = {
        "id": model_id,
        "size": size,
        "provider": provider,
        "input_usd_per_mtok": inp,
        "output_usd_per_mtok": out,
        "priced_on": "2099-01-01",
        "source_note": "fabricated test price",
        "default_thinking": "off",
        "default_effort": "none",
    }
    if reservation is not None:
        entry["reservation_pair_usd"] = reservation
    if cap is not None:
        entry["cell_cap_usd"] = cap
    return entry


def _config_text(models, *, sha=UNUSED_SHA, **campaign) -> str:
    values = {
        "seed_base": 1000,
        "pairs": 20,
        "max_tokens": 10,
        "pokerlm_temperature": 0.8,
        "api_temperature_default": 1.0,
        "checkpoint_sha256": sha,
        "prompt_label": "league-v1",
        "decisions_max_per_deal": 3,
        "input_tokens_max_per_call": 1000,
        "call_timeout_s": 60,
        "client_max_retries": 3,
        "circuit_breaker_k": 5,
    }
    values.update(campaign)
    lines = ["[campaign]"] + [f"{k} = {_toml_value(v)}" for k, v in values.items()]
    for model in models:
        lines += ["", "[[models]]"] + [f"{k} = {_toml_value(v)}" for k, v in model.items()]
    lines += ["", "[analysis]", f"primary = {_toml_value(['C1', 'C2', 'C3', 'C4'])}", "alpha = 0.05"]
    return "\n".join(lines) + "\n"


def _write_config(directory, models, *, name="campaign.toml", **kwargs) -> Path:
    path = Path(directory) / name
    path.write_text(_config_text(models, **kwargs), encoding="utf-8")
    return path


def _std_models(reservation=0.25):
    return [
        _model_entry(SMALL, size="small", reservation=reservation),
        _model_entry(LARGE, size="large", reservation=reservation),
    ]


# ── Fake LLM client and factory (no network, ever) ────────────────────────────


class _Crash(BaseException):
    """Simulated hard crash of the process (SIGKILL-like): not an `Exception`."""


def _zero_usage():
    return {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}


class _ScriptedClient:
    """`reply(n)` -> text, or `(text, stop_reason, block_types)`, `n` = 1-based call index."""

    def __init__(
        self,
        reply,
        *,
        returned_model,
        usage=None,
        latency=None,
        fail_calls=(),
        error_all=False,
        crash_after=None,
    ):
        self._reply = reply
        self._returned = returned_model
        self._usage = usage or (lambda n: {"input_tokens": 100, "output_tokens": 50,
                                            "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0})
        self._latency = latency or (lambda n: 0.5)
        self._fail_calls = set(fail_calls)
        self._error_all = error_all
        self._crash_after = crash_after
        self.n = 0

    def complete(self, prompt_system, prompt_user, *, max_tokens, stop=None):
        self.n += 1
        if self._crash_after is not None and self.n > self._crash_after:
            raise _Crash()
        if self._error_all or self.n in self._fail_calls:
            return Completion(
                text="", usage=_zero_usage(), model=self._returned, latency_s=self._latency(self.n),
                raw_error="simulated provider failure", stop_reason=None, block_types=[],
            )
        reply = self._reply(self.n)
        text, stop_reason, block_types = (reply, "end_turn", ["text"]) if isinstance(reply, str) else reply
        return Completion(
            text=text, usage=self._usage(self.n), model=self._returned, latency_s=self._latency(self.n),
            raw_error=None, stop_reason=stop_reason, block_types=list(block_types),
        )


def _always(text):
    return lambda n: text


def _model_id(model_cfg) -> str:
    return model_cfg["id"] if isinstance(model_cfg, dict) else model_cfg.id


class _Factory:
    """`client_factory(model_cfg)` recording what is built; one client per model id,
    shared by every construction (so call counters survive a re-construction)."""

    def __init__(self, reply=None, **client_kwargs):
        self._reply = reply or _always("c")
        self._kwargs = client_kwargs
        self.made = []
        self.clients = {}

    def __call__(self, model_cfg):
        model_id = _model_id(model_cfg)
        self.made.append(model_id)
        if model_id not in self.clients:
            self.clients[model_id] = _ScriptedClient(
                self._reply, returned_model=f"{model_id}-served", **self._kwargs
            )
        return self.clients[model_id]

    def total_calls(self) -> int:
        return sum(client.n for client in self.clients.values())


def _never_factory(model_cfg):
    raise AssertionError(f"client_factory must not be called here (asked for {model_cfg!r})")


# ── Invocation and reading helpers ────────────────────────────────────────────

REQUIRED_FLAGS = ("--config", "--opponent", "--ledger", "--budget-usd", "--stop-at", "--estimate", "--from-pilot")


def _invoke(argv, *, client_factory=None, clock=None):
    """Parses `argv` with the league's own parser, then calls `run` through its seams.
    A flag missing from the parser is a FAILURE here (never a silent argparse exit 2
    that a refusal test could mistake for the expected refusal)."""
    import argparse

    from pokerlm.league.run import add_league_arguments, run

    parser = argparse.ArgumentParser(prog="pokerlm league")
    add_league_arguments(parser)
    missing = [flag for flag in REQUIRED_FLAGS if flag not in parser._option_string_actions]
    assert not missing, f"`pokerlm league` does not know the flag(s) {missing}"
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # argparse-level rejection (e.g. a `choices=` violation)
        return exc.code
    kwargs = {}
    if client_factory is not None:
        kwargs["client_factory"] = client_factory
    if clock is not None:
        kwargs["clock"] = clock
    return run(args, **kwargs)


def _argv(tmp_path, *, config, models, opponent, deals, run_id="bench", seed_base=1000,
          budget=1000.0, out=None, ledger=None, extra=()):
    # A run with --config needs --budget-usd (review item I1): judges that do not
    # test the cap get a generous one; budget=None omits the flag.
    argv = [
        "--config", str(config), "--models", models, "--opponent", opponent,
        "--deals", str(deals), "--seed-base", str(seed_base),
        "--out", str(out or Path(tmp_path) / "out"), "--run-id", run_id,
        "--ledger", str(ledger or Path(tmp_path) / "ledger.jsonl"),
        "--env-path", str(Path(tmp_path) / "absent.env"),
    ]
    if budget is not None:
        argv += ["--budget-usd", str(budget)]
    return argv + list(extra)


def _cell_dir(out, opponent) -> Path:
    return Path(out) / f"vs-{opponent}"


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _rows(out, opponent, model, run_id=None):
    pattern = f"{run_id}-{model}.jsonl" if run_id else f"*{model}*.jsonl"
    rows = []
    for path in sorted(_cell_dir(out, opponent).glob(pattern)):
        rows += _read_jsonl(path)
    return rows


def _all_rows(out):
    return [row for path in sorted(Path(out).rglob("*.jsonl")) for row in _read_jsonl(path)] if Path(out).exists() else []


def _seeds(rows):
    return sorted({row["seed"] for row in rows})


def _last_by_key(rows):
    last = {}
    for row in rows:
        last[row["idempotency_key"]] = row
    return last


def _canonical(value):
    """Row without any latency field (the only legitimately non-reproducible content)."""
    if isinstance(value, dict):
        return {k: _canonical(v) for k, v in value.items() if k != "latency_s"}
    if isinstance(value, list):
        return [_canonical(v) for v in value]
    return value


def _json_file(out, opponent, model, suffix, run_id=None):
    pattern = f"{run_id}-{model}{suffix}" if run_id else f"*{model}*{suffix}"
    found = sorted(_cell_dir(out, opponent).glob(pattern))
    assert len(found) == 1, f"expected exactly one {pattern} under vs-{opponent}, found {found}"
    return json.loads(found[0].read_text(encoding="utf-8"))


def _meta(out, opponent, model, run_id=None):
    return _json_file(out, opponent, model, ".meta.json", run_id)


def _status(out, opponent, model, run_id=None):
    return _json_file(out, opponent, model, ".status.json", run_id)


def _first_key(mapping, names, what):
    for name in names:
        if name in mapping:
            return mapping[name]
    raise AssertionError(f"{what}: none of the keys {names} in {sorted(mapping)}")


def _meta_cost(meta):
    return _first_key(meta, ("cost_usd", "cost_usd_total", "total_cost_usd"), "meta cost")


def _meta_calls(meta):
    return _first_key(meta, ("calls", "n_calls", "api_calls"), "meta calls")


def _meta_pairs(meta):
    return _first_key(meta, ("pairs", "n_pairs", "pairs_done"), "meta pairs")


def _ledger_rows(path):
    path = Path(path)
    return _read_jsonl(path) if path.exists() else []


def _ledger_kind(row):
    for key in ("kind", "type", "op", "event", "action"):
        if key in row:
            return row[key]
    raise AssertionError(f"ledger row without a kind field: {row}")


def _settled(path, cell=None):
    return sum(r["usd"] for r in _ledger_rows(path) if _ledger_kind(r) == "settle" and (cell is None or r["cell"] == cell))


def _line_cost(rows):
    return sum(row["cost_usd"] for row in rows)


def _make_tiny_checkpoint(directory) -> tuple:
    """A tiny random-weight PokerLM checkpoint (never the real one) and its SHA-256."""
    from pokerlm.model import build_model

    model = build_model(seed=3, dim=16, n_layers=1, n_heads=2)
    path = Path(directory) / "tiny.pt"
    torch.save({"config": asdict(model.config), "model": model.state_dict()}, path)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


# ── J1. Closed vocabularies and option conflicts: exit 2 ──────────────────────

J1_CASES = ["bad_opponent", "unknown_model", "model_only_in_repo_table", "cap_flag_with_config",
            "bad_size", "bad_provider"]


@pytest.mark.parametrize("case", J1_CASES)
def test_j1_closed_vocabulary_and_conflicts_exit_2(case, tmp_path, capsys):
    good_cfg = _write_config(tmp_path, [_model_entry(SMALL, size="small")])
    # Control: the same invocation, valid, must succeed — else "exit 2" proves nothing.
    ok = _invoke(_argv(tmp_path, config=good_cfg, models=SMALL, opponent="always-fold", deals=1,
                       out=tmp_path / "ctrl", ledger=tmp_path / "ctrl-ledger.jsonl"),
                 client_factory=_Factory())
    assert ok == 0
    capsys.readouterr()

    cfg, models, opponent, extra, needle = good_cfg, SMALL, "always-fold", [], None
    if case == "bad_opponent":
        opponent, needle = "robot", "robot"
    elif case == "unknown_model":
        models, needle = "bench-unknown-9", "bench-unknown-9"
    elif case == "model_only_in_repo_table":
        # A real id of the repository's league table, absent from the config: no OpenRouter-style fallback.
        models, needle = "deepseek-v4-flash", "deepseek-v4-flash"
    elif case == "cap_flag_with_config":
        extra, needle = ["--cap-usd-anthropic", "1.0"], "cap-usd"
    elif case == "bad_size":
        cfg = _write_config(tmp_path, [_model_entry(SMALL, size="huge")], name="bad-size.toml")
        needle = "huge"
    elif case == "bad_provider":
        cfg = _write_config(tmp_path, [_model_entry(SMALL, size="small", provider="elsewhere")], name="bad-provider.toml")
        needle = "elsewhere"

    factory = _Factory()
    code = _invoke(_argv(tmp_path, config=cfg, models=models, opponent=opponent, deals=1,
                         out=tmp_path / "bad", ledger=tmp_path / "bad-ledger.jsonl", extra=extra),
                   client_factory=factory)
    err = capsys.readouterr().err

    assert code == 2
    assert needle in err, f"the message must name the offending value {needle!r}: {err!r}"
    assert factory.made == []
    assert _all_rows(tmp_path / "bad") == []


# ── J2. The checkpoint is mandatory when pokerlm plays, and verified by SHA-256 ─


def test_j2_pokerlm_without_checkpoint_is_refused_even_with_a_runs_dir_in_the_cwd(tmp_path, monkeypatch, capsys):
    ckpt, sha = _make_tiny_checkpoint(tmp_path)
    cfg = _write_config(tmp_path, [_model_entry(SMALL, size="small")], sha=sha)
    # A decoy that the legacy fallback of `resolve_model` would happily load.
    decoy = tmp_path / "runs" / "20990101-000000"
    decoy.mkdir(parents=True)
    (decoy / "best.pt").write_bytes(ckpt.read_bytes())
    monkeypatch.chdir(tmp_path)

    for label, out in (("with-runs-dir", tmp_path / "o1"), ("random-weights", tmp_path / "o2")):
        if label == "random-weights":
            (decoy / "best.pt").unlink()  # nothing left: the legacy code would build RANDOM weights
        factory = _Factory()
        code = _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="pokerlm", deals=1, out=out),
                       client_factory=factory)
        err = capsys.readouterr().err
        assert code == 2, label
        assert "--checkpoint" in err, label
        assert factory.made == [] and _all_rows(out) == [], label


def test_j2_missing_file_and_sha_mismatch_are_refused_but_the_right_sha_is_accepted(tmp_path, capsys):
    ckpt, sha = _make_tiny_checkpoint(tmp_path)
    good_cfg = _write_config(tmp_path, [_model_entry(SMALL, size="small")], sha=sha)
    wrong = ("0" if sha[0] != "0" else "1") + sha[1:]  # one hex digit off
    bad_cfg = _write_config(tmp_path, [_model_entry(SMALL, size="small")], sha=wrong, name="wrong-sha.toml")

    # Witness: the very same checkpoint with the matching SHA is accepted.
    code_ok = _invoke(_argv(tmp_path, config=good_cfg, models=SMALL, opponent="pokerlm", deals=1,
                            out=tmp_path / "ok", extra=["--checkpoint", str(ckpt)]),
                      client_factory=_Factory())
    assert code_ok == 0
    ok_rows = _rows(tmp_path / "ok", "pokerlm", SMALL)
    assert ok_rows and all(row["opponent"] == "pokerlm" for row in ok_rows)
    capsys.readouterr()

    factory = _Factory()
    code_bad = _invoke(_argv(tmp_path, config=bad_cfg, models=SMALL, opponent="pokerlm", deals=1,
                             out=tmp_path / "bad-sha", extra=["--checkpoint", str(ckpt)]),
                       client_factory=factory)
    assert code_bad == 2
    assert factory.made == [] and _all_rows(tmp_path / "bad-sha") == []
    capsys.readouterr()

    code_missing = _invoke(_argv(tmp_path, config=good_cfg, models=SMALL, opponent="pokerlm", deals=1,
                                 out=tmp_path / "missing",
                                 extra=["--checkpoint", str(tmp_path / "does-not-exist.pt")]),
                           client_factory=_Factory())
    assert code_missing == 2


def test_j2_checkpoint_is_not_required_when_pokerlm_does_not_play(tmp_path, monkeypatch):
    # Counter-witness: a guard that refused everything would fail here.
    monkeypatch.chdir(tmp_path)
    cfg = _write_config(tmp_path, [_model_entry(SMALL, size="small")])
    code = _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="always-fold", deals=1),
                   client_factory=_Factory())
    assert code == 0


# ── J3. Illegal outputs are counted, never applied ────────────────────────────


def test_j3_call_records_carry_usage_cost_latency_model_and_outcome(tmp_path):
    cfg = _write_config(tmp_path, _std_models())
    assert _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="always-fold", deals=2),
                   client_factory=_Factory()) == 0
    rows = _rows(tmp_path / "out", "always-fold", SMALL)
    direct = [r for r in rows if r["orientation"] == "direct"]
    assert len(direct) == 2
    for row in direct:
        assert len(row["calls"]) == 1
        call = row["calls"][0]
        assert call["seat"] == 0 and call["street"] == "PREFLOP"
        assert set(call["usage"]) == set(_zero_usage())
        assert call["usage"]["input_tokens"] == 100 and call["usage"]["output_tokens"] == 50
        assert call["cost_usd"] == pytest.approx(CALL_COST_USD)
        assert call["latency_s"] == pytest.approx(0.5)
        assert call["model"] == f"{SMALL}-served"
        assert call["stop_reason"] == "end_turn" and call["block_types"] == ["text"]
        assert call["outcome"] == "ok"
        assert call["raw_text"] == "c"
        assert row["cost_usd"] == pytest.approx(CALL_COST_USD)


@pytest.mark.parametrize(
    "reply, stop_reason, block_types",
    [("banana", "end_turn", ["text"]), ("", "max_tokens", ["thinking"])],
    ids=["banana", "empty"],
)
def test_j3_persistent_illegal_output_is_counted_then_falls_back_never_applied(
    tmp_path, reply, stop_reason, block_types
):
    cfg = _write_config(tmp_path, _std_models())
    factory = _Factory(lambda n: (reply, stop_reason, block_types))
    assert _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="always-fold", deals=2),
                   client_factory=factory) == 0
    rows = _rows(tmp_path / "out", "always-fold", SMALL)
    direct = [r for r in rows if r["orientation"] == "direct"]
    assert len(direct) == 2
    for row in direct:
        # Two illegal answers (first try + reminder retry), then the documented fallback x -> c -> f:
        # `x` is illegal against the blind, so `c` is applied; the big blind (always-fold) then folds.
        assert [c["outcome"] for c in row["calls"]] == ["off_format", "fallback"]
        assert all(c["stop_reason"] == stop_reason and c["block_types"] == block_types for c in row["calls"])
        # The raw answer is journaled verbatim (empty string when there is no text) while never being applied.
        assert [c["raw_text"] for c in row["calls"]] == [reply, reply]
        assert row["illegal_response_count"] == 2 and row["retry_count"] == 1 and row["fallback_count"] == 1
        assert row["actions"] == [[0, "c"], [1, "f"]]
        assert row["net_bb_llm_seat0"] == 1.0 and row["net_bb_llm_seat1"] == -1.0
    for row in rows:  # the raw answer is never an applied action
        assert all(token in {"f", "c", "x"} or token.startswith(("r_", "b_")) or token == "a"
                   for _, token in row["actions"])
        assert reply == "" or all(reply not in token for _, token in row["actions"])


def test_j3_raw_text_is_truncated_to_200_characters_and_the_answer_is_still_not_applied(tmp_path):
    long_reply = "".join(chr(ord("a") + i % 26) for i in range(350))  # 350 chars, never a legal token
    cfg = _write_config(tmp_path, _std_models())
    assert _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="always-fold", deals=1),
                   client_factory=_Factory(_always(long_reply))) == 0
    direct = [r for r in _rows(tmp_path / "out", "always-fold", SMALL) if r["orientation"] == "direct"][0]
    assert [c["raw_text"] for c in direct["calls"]] == [long_reply[:200]] * 2
    assert len(direct["calls"][0]["raw_text"]) == 200
    assert [c["outcome"] for c in direct["calls"]] == ["off_format", "fallback"]
    assert direct["actions"] == [[0, "c"], [1, "f"]]
    # A text of exactly 200 characters is kept whole (boundary).
    exact = long_reply[:200]
    assert _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="always-fold", deals=1, out=tmp_path / "o2",
                         ledger=tmp_path / "l2.jsonl"),
                   client_factory=_Factory(_always(exact))) == 0
    row2 = [r for r in _rows(tmp_path / "o2", "always-fold", SMALL) if r["orientation"] == "direct"][0]
    assert row2["calls"][0]["raw_text"] == exact


def test_j3_one_illegal_answer_then_a_legal_retry_is_off_format_then_ok(tmp_path):
    cfg = _write_config(tmp_path, _std_models())
    factory = _Factory(lambda n: "banana" if n == 1 else "c")
    assert _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="always-fold", deals=1),
                   client_factory=factory) == 0
    direct = [r for r in _rows(tmp_path / "out", "always-fold", SMALL) if r["orientation"] == "direct"][0]
    assert [c["outcome"] for c in direct["calls"]] == ["off_format", "ok"]
    assert direct["retry_count"] == 1 and direct["fallback_count"] == 0
    assert direct["actions"] == [[0, "c"], [1, "f"]]


# ── J4. The cumulative campaign cap ───────────────────────────────────────────


def _run_small(tmp_path, cfg, *, budget, deals=10, resume=False, run_id="bench", model=SMALL,
               opponent="always-fold", factory=None, ledger=None, out=None, extra=()):
    argv = _argv(tmp_path, config=cfg, models=model, opponent=opponent, deals=deals, run_id=run_id,
                 budget=budget, ledger=ledger, out=out, extra=list(extra) + (["--resume"] if resume else []))
    return _invoke(argv, client_factory=factory or _Factory())


def test_j4_cap_holds_across_two_executions_with_resume(tmp_path):
    cfg = _write_config(tmp_path, _std_models(reservation=0.25))
    ledger = tmp_path / "ledger.jsonl"
    out = tmp_path / "out"

    # Gate (hand): before pair k, refuse when spent + 0.25 > 1.0; one pair costs 0.2.
    # spent: 0 -> .2 -> .4 -> .6 -> .8 ; at 0.8, 0.8 + 0.25 = 1.05 > 1.0: refused after pair 4.
    assert _run_small(tmp_path, cfg, budget=1.0) == 0
    rows = _rows(out, "always-fold", SMALL)
    assert _seeds(rows) == [1000, 1001, 1002, 1003]
    assert len(rows) == 8
    assert all(isinstance(r["cost_usd"], float) for r in rows)  # no pair thrown away: every line carries its cost
    assert _line_cost(rows) == pytest.approx(0.8)
    assert _meta(out, "always-fold", SMALL)["stop_reason"] == "cap_usd"

    # Second process, same campaign cap, `--resume`: the ledger remembers, nothing more is spent.
    assert _run_small(tmp_path, cfg, budget=1.0, resume=True) == 0
    rows_after = _rows(out, "always-fold", SMALL)
    assert len(rows_after) == 8, "a process-local counter would replay seeds 1004-1007 and overspend"
    assert _line_cost(rows_after) == pytest.approx(0.8)
    assert _line_cost(rows_after) <= 1.0
    assert _settled(ledger) == pytest.approx(0.8)
    assert _meta(out, "always-fold", SMALL)["stop_reason"] == "cap_usd"


def test_j4_two_cells_share_one_ledger(tmp_path):
    cfg = _write_config(tmp_path, _std_models(reservation=0.25))
    ledger = tmp_path / "ledger.jsonl"
    out = tmp_path / "out"

    assert _run_small(tmp_path, cfg, budget=1.0, model=SMALL) == 0
    assert _line_cost(_rows(out, "always-fold", SMALL)) == pytest.approx(0.8)

    # The second cell finds 0.8 already spent on the campaign ledger: 0.8 + 0.25 > 1.0, no pair at all.
    assert _run_small(tmp_path, cfg, budget=1.0, model=LARGE) == 0
    assert _rows(out, "always-fold", LARGE) == []
    assert _meta(out, "always-fold", LARGE)["stop_reason"] == "cap_usd"
    assert _settled(ledger) == pytest.approx(0.8)
    assert _settled(ledger) <= 1.0


def test_j4_cell_cap_stops_a_cell_below_the_campaign_cap(tmp_path):
    models = [_model_entry(SMALL, size="small", reservation=0.25, cap=0.5)]
    cfg = _write_config(tmp_path, models)
    # Cell gate (hand): .2 after pair 1 (0+.25 <= .5), .4 after pair 2 (.2+.25 = .45 <= .5), then .4+.25 = .65 > .5.
    assert _run_small(tmp_path, cfg, budget=100.0) == 0
    rows = _rows(tmp_path / "out", "always-fold", SMALL)
    assert _seeds(rows) == [1000, 1001]
    assert _line_cost(rows) == pytest.approx(0.4)
    assert _meta(tmp_path / "out", "always-fold", SMALL)["stop_reason"] == "cap_usd"


@pytest.mark.parametrize("budget, expected_pairs", [(6.0, 0), (6.4, 2)])
def test_j4_default_reservation_is_the_documented_upper_bound(tmp_path, budget, expected_pairs):
    # No `reservation_pair_usd`: reservation = 2 * decisions_max * (input_max*p_in + max_tokens*p_out) / 1e6
    #   = 2 * 3 * (1000*1000 + 10*2000) / 1e6 = 6 * 1.02 = 6.12 USD per pair.
    # budget 6.0: 0 + 6.12 > 6.0 -> no pair.  budget 6.4: pair 1 (6.12 <= 6.4), spent .2; pair 2 (.2 + 6.12 = 6.32 <= 6.4),
    # spent .4; pair 3 (.4 + 6.12 = 6.52 > 6.4) refused -> 2 pairs.
    cfg = _write_config(tmp_path, [_model_entry(SMALL, size="small")])
    assert _run_small(tmp_path, cfg, budget=budget) == 0
    rows = _rows(tmp_path / "out", "always-fold", SMALL)
    assert len(_seeds(rows)) == expected_pairs
    assert _meta(tmp_path / "out", "always-fold", SMALL)["stop_reason"] == "cap_usd"


def test_j4_a_settlement_over_the_cap_aborts_the_pair_but_keeps_its_real_cost(tmp_path):
    # Reservation understated on purpose (0.05 < 0.2 real): the gate lets pair 3 start (.4 + .05 = .45 <= .5)
    # and its settlement (.6 > .5) overshoots: the pair stops, its lines are `aborted` WITH their real cost.
    cfg = _write_config(tmp_path, _std_models(reservation=0.05))
    assert _run_small(tmp_path, cfg, budget=0.5, deals=6) == 0
    out = tmp_path / "out"
    rows = _rows(out, "always-fold", SMALL)
    assert _seeds(rows) == [1000, 1001, 1002]
    last_pair = [r for r in rows if r["seed"] == 1002]
    assert last_pair and all(r["status"] == "aborted" for r in last_pair)
    assert _line_cost(last_pair) == pytest.approx(CALL_COST_USD)  # the money was spent: never dropped
    assert _line_cost(rows) == pytest.approx(0.6)
    assert _settled(tmp_path / "ledger.jsonl") == pytest.approx(0.6)
    assert _meta(out, "always-fold", SMALL)["stop_reason"] == "cap_usd"


def test_j4_generous_cap_witness_plays_every_pair(tmp_path):
    cfg = _write_config(tmp_path, _std_models(reservation=0.25))
    assert _run_small(tmp_path, cfg, budget=100.0) == 0
    rows = _rows(tmp_path / "out", "always-fold", SMALL)
    assert len(_seeds(rows)) == 10 and len(rows) == 20
    assert _line_cost(rows) == pytest.approx(2.0)
    assert _meta(tmp_path / "out", "always-fold", SMALL)["stop_reason"] != "cap_usd"


# ── J5. Resume: identical canonical lines, aborted keys replayed ──────────────


def _random_legal_run(tmp_path, cfg, *, resume=False, factory=None, out, ledger, deals=6):
    argv = _argv(tmp_path, config=cfg, models=SMALL, opponent="random-legal", deals=deals,
                 budget=1000.0, out=out, ledger=ledger, extra=["--resume"] if resume else [])
    return _invoke(argv, client_factory=factory or _Factory())


def test_j5_crash_then_resume_equals_the_uninterrupted_run(tmp_path):
    cfg = _write_config(tmp_path, _std_models())
    full = _Factory()
    assert _random_legal_run(tmp_path, cfg, factory=full, out=tmp_path / "full", ledger=tmp_path / "full.jsonl") == 0
    full_rows = _rows(tmp_path / "full", "random-legal", SMALL)
    total_calls = full.clients[SMALL].n
    assert total_calls >= 4 and len(_seeds(full_rows)) == 6

    crash_after = total_calls // 2
    crashing = _Factory(crash_after=crash_after)
    try:
        _random_legal_run(tmp_path, cfg, factory=crashing, out=tmp_path / "cut", ledger=tmp_path / "cut.jsonl")
    except BaseException:  # the simulated crash (or whatever clean exit the implementation chooses)
        pass
    assert crashing.clients[SMALL].n == crash_after + 1, "the crash must really have happened mid-run"
    assert len(_last_by_key(_rows(tmp_path / "cut", "random-legal", SMALL))) < len(_last_by_key(full_rows))

    assert _random_legal_run(tmp_path, cfg, resume=True, factory=_Factory(),
                             out=tmp_path / "cut", ledger=tmp_path / "cut.jsonl") == 0
    cut_rows = _rows(tmp_path / "cut", "random-legal", SMALL)

    done = [r for r in cut_rows if r["status"] != "aborted"]
    keys = [r["idempotency_key"] for r in done]
    assert len(keys) == len(set(keys)), "a key was played twice"
    assert {k: _canonical(r) for k, r in _last_by_key(cut_rows).items()} == \
           {k: _canonical(r) for k, r in _last_by_key(full_rows).items()}
    assert _line_cost([r for r in _last_by_key(cut_rows).values()]) == pytest.approx(_line_cost(full_rows))


def test_j5_a_key_whose_last_line_is_aborted_is_replayed_and_the_last_line_wins(tmp_path):
    cfg = _write_config(tmp_path, _std_models())
    out = tmp_path / "out"
    # Call 2 fails: the direct deal of pair 2 (seed 1001) is journaled `aborted`; the others complete.
    broken = _Factory(fail_calls={2})
    assert _run_small(tmp_path, cfg, budget=100.0, deals=4, factory=broken) == 0
    rows = _rows(out, "always-fold", SMALL)
    aborted_keys = [r["idempotency_key"] for r in rows if r["status"] == "aborted"]
    assert aborted_keys == [f"{SMALL}|1001|direct"], "precondition: exactly one aborted line"
    assert len(rows) == 8

    assert _run_small(tmp_path, cfg, budget=100.0, deals=4, resume=True, factory=_Factory()) == 0
    rows = _rows(out, "always-fold", SMALL)
    assert len(rows) == 9, "only the aborted key is replayed: one extra line, no other duplicate"
    last = _last_by_key(rows)
    assert last[f"{SMALL}|1001|direct"]["status"] == "ok"
    assert last[f"{SMALL}|1001|direct"]["net_bb_llm_seat0"] == 1.0
    assert len(last) == 8 and all(r["status"] == "ok" for r in last.values())
    ok_lines = [r for r in rows if r["status"] != "aborted"]
    assert len({r["idempotency_key"] for r in ok_lines}) == len(ok_lines) == 8


# ── J6. --stop-at, read through the injected clock ────────────────────────────

BASE_EPOCH = datetime.fromisoformat("2030-01-01T10:00:00+00:00").timestamp()


def test_j6_stop_at_stops_between_two_pairs_with_the_injected_clock(tmp_path):
    cfg = _write_config(tmp_path, _std_models())
    factory = _Factory()
    # The fake time advances 60 s per LLM call. Deadline = 10:02:10Z written with a +01:00 offset (11:02:10+01:00).
    # Pair starts at t = 0, 60, 120 (< 130) are played, the pair starting at t = 180 is not.
    clock = lambda: BASE_EPOCH + 60 * factory.total_calls()
    code = _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="always-fold", deals=10, budget=100.0,
                         extra=["--stop-at", "2030-01-01T11:02:10+01:00"]),
                   client_factory=factory, clock=clock)
    assert code == 0
    rows = _rows(tmp_path / "out", "always-fold", SMALL)
    assert _seeds(rows) == [1000, 1001, 1002]
    assert all(r["status"] == "ok" for r in rows), "the deadline stops BETWEEN pairs, never inside one"
    assert _meta(tmp_path / "out", "always-fold", SMALL)["stop_reason"] == "deadline"


def test_j6_deadline_already_passed_plays_nothing(tmp_path):
    cfg = _write_config(tmp_path, _std_models())
    factory = _Factory()
    code = _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="always-fold", deals=5, budget=100.0,
                         extra=["--stop-at", "2030-01-01T09:00:00+00:00"]),
                   client_factory=factory, clock=lambda: BASE_EPOCH)
    assert code == 0
    assert _rows(tmp_path / "out", "always-fold", SMALL) == []
    assert factory.total_calls() == 0
    assert _meta(tmp_path / "out", "always-fold", SMALL)["stop_reason"] == "deadline"


def test_j6_no_deadline_witness_plays_every_pair(tmp_path):
    cfg = _write_config(tmp_path, _std_models())
    code = _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="always-fold", deals=10, budget=100.0),
                   client_factory=_Factory(), clock=lambda: BASE_EPOCH)
    assert code == 0
    assert len(_seeds(_rows(tmp_path / "out", "always-fold", SMALL))) == 10


def test_j6_stop_at_without_an_offset_is_refused(tmp_path, capsys):
    cfg = _write_config(tmp_path, _std_models())
    code = _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="always-fold", deals=1,
                         extra=["--stop-at", "2030-01-01T11:02:10"]),
                   client_factory=_never_factory, clock=lambda: BASE_EPOCH)
    assert code == 2
    assert "--stop-at" in capsys.readouterr().err


# ── J7. The estimate: pure, deterministic, an upper bound ─────────────────────

EST_MODELS = [
    _model_entry(SMALL, size="small", inp=100.0, out=500.0),
    _model_entry(MEDIUM, size="medium", inp=200.0, out=1000.0),
    _model_entry(LARGE, size="large", inp=300.0, out=1500.0, cap=12.5),
    _model_entry(ANCHOR, size="anchor", inp=400.0, out=2000.0),
]
EST_CAMPAIGN = dict(decisions_max_per_deal=4, input_tokens_max_per_call=2000, max_tokens=8, pairs=20)


def _est_cfg(tmp_path):
    path = _write_config(tmp_path, EST_MODELS, **EST_CAMPAIGN)
    import tomllib

    return path, tomllib.loads(path.read_text(encoding="utf-8"))


def _cell(estimate, model, opponent):
    found = [c for c in estimate["cells"] if c["model"] == model and c["opponent"] == opponent]
    assert len(found) == 1, f"cell ({model}, {opponent}) not found exactly once in {estimate['cells']}"
    return found[0]


def test_j7_estimate_lists_the_ten_cells_with_hand_computed_upper_bounds(tmp_path):
    from pokerlm.league import bench

    _, cfg = _est_cfg(tmp_path)
    est = bench.estimate(cfg, 20)

    expected = {(m, o) for m in (SMALL, MEDIUM, LARGE) for o in ("pokerlm", "always-fold", "random-legal")}
    expected.add((ANCHOR, "pokerlm"))
    assert {(c["model"], c["opponent"]) for c in est["cells"]} == expected and len(est["cells"]) == 10
    assert all(c["pairs"] == 20 for c in est["cells"])

    # Per pair, small: 2 * 4 * (2000*100 + 8*500) / 1e6 = 8 * 0.204 = 1.632 USD  -> 20 pairs: 32.64.
    assert _cell(est, SMALL, "always-fold")["upper_bound_usd"] == pytest.approx(32.64)
    # Per pair, medium: 8 * (2000*200 + 8*1000) / 1e6 = 8 * 0.408 = 3.264 -> 65.28.
    assert _cell(est, MEDIUM, "pokerlm")["upper_bound_usd"] == pytest.approx(65.28)
    # Per pair, anchor: 8 * (2000*400 + 8*2000) / 1e6 = 8 * 0.816 = 6.528 -> 130.56.
    assert _cell(est, ANCHOR, "pokerlm")["upper_bound_usd"] == pytest.approx(130.56)
    assert est["total_upper_bound_usd"] == pytest.approx(sum(c["upper_bound_usd"] for c in est["cells"]))

    assert _cell(est, LARGE, "pokerlm")["cell_cap_usd"] == 12.5
    assert _cell(est, SMALL, "pokerlm")["cell_cap_usd"] is None
    command = _cell(est, SMALL, "random-legal")["command"]
    assert f"--models {SMALL}" in command and "--opponent random-legal" in command


def test_j7_estimate_is_deterministic_and_never_builds_a_client(tmp_path, capsys):
    from pokerlm.league import bench

    cfg_path, cfg = _est_cfg(tmp_path)
    first = json.dumps(bench.estimate(cfg, 20), sort_keys=True)
    second = json.dumps(bench.estimate(cfg, 20), sort_keys=True)
    assert first == second

    argv = ["--config", str(cfg_path), "--estimate", "--deals", "20", "--ledger", str(tmp_path / "ledger.jsonl"),
            "--out", str(tmp_path / "out"), "--env-path", str(tmp_path / "absent.env")]
    assert _invoke(argv, client_factory=_never_factory) == 0
    out1 = capsys.readouterr().out
    assert _invoke(argv, client_factory=_never_factory) == 0
    out2 = capsys.readouterr().out
    assert out1 == out2
    assert json.loads(out1) == json.loads(first)  # the CLI prints exactly the function's result, as JSON


def test_j7_bench_module_is_pure_no_torch_no_network_client(tmp_path):
    cfg_path, _ = _est_cfg(tmp_path)
    code = (
        "import sys, tomllib\n"
        "from pokerlm.league import bench\n"
        f"cfg = tomllib.loads(open({str(cfg_path)!r}, encoding='utf-8').read())\n"
        "bench.estimate(cfg, 5)\n"
        "bad = [m for m in ('torch', 'anthropic') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr


def test_j7_upper_bound_is_not_below_what_a_fake_run_of_the_same_parameters_costs(tmp_path):
    from pokerlm.league import bench

    cfg_path, cfg = _est_cfg(tmp_path)
    assert _run_small(tmp_path, cfg_path, budget=1000.0, deals=5) == 0
    spent = _line_cost(_rows(tmp_path / "out", "always-fold", SMALL))
    # Hand: 5 pairs * one call * (100*100 + 50*500) / 1e6 = 5 * 0.035 = 0.175 USD.
    assert spent == pytest.approx(0.175)
    assert bench.estimate(cfg, 5)["cells"] is not None
    assert _cell(bench.estimate(cfg, 5), SMALL, "always-fold")["upper_bound_usd"] >= spent


def _pilot(tmp_path, cfg):
    """A genuine 3-pair pilot (no hand-written meta: their key names are not part of the contract).
    Calls, in order: #1 `c` | #2 `banana` (illegal) | #3 `c` (retry) | #4 `c`.
      pair 1 = call 1, pair 2 = calls 2-3, pair 3 = call 4.  output tokens = 10 * call index.
      cost per call at 1000 / 2000 USD per Mtok with 100 input tokens: 0.1 + out * 2e-3 USD (see the test)."""
    reply = lambda n: "banana" if n == 2 else "c"
    usage = lambda n: {"input_tokens": 100, "output_tokens": 10 * n,
                       "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    factory = _Factory(reply, usage=usage, latency=lambda n: float(n))
    assert _run_small(tmp_path, cfg, budget=100.0, deals=3, factory=factory, out=tmp_path / "pilot",
                      ledger=tmp_path / "pilot-ledger.jsonl") == 0
    return tmp_path / "pilot"


def _find(result, cell, name):
    for scope in (cell, result):
        if name in scope:
            return scope[name]
    raise AssertionError(f"`{name}` found neither in the cell nor at the top level of the estimate")


def test_j7_estimate_from_pilot_matches_the_hand_computed_projection(tmp_path):
    from pokerlm.league import bench

    cfg_path = _write_config(tmp_path, [_model_entry(SMALL, size="small", reservation=0.25)], pairs=100)
    import tomllib

    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    pilot_dir = _pilot(tmp_path, cfg_path)

    # Hand: per call, cost = (100*1000 + out*2000) / 1e6 = 0.1 + 0.002 * out; with out = 10, 20, 30, 40 tokens:
    #   0.1 + 0.02, 0.1 + 0.04, 0.1 + 0.06, 0.1 + 0.08
    #   = 0.12, 0.14, 0.16, 0.18 -> total 0.60 over 3 pairs, mean 0.20 per pair.
    #   projected_usd   = 100 pairs * 0.20 * 1.25 = 25.0
    # Latency (call index in seconds): 1 + (2 + 3) + 4 = 10 s over 3 pairs.
    #   projected_hours = 100 * (10 / 3) / 3600 = 0.0925925...
    result = bench.estimate_from_pilot(cfg, pilot_dir, 100)
    cell = _cell(result, SMALL, "always-fold")
    assert cell["projected_usd"] == pytest.approx(25.0)
    assert cell["projected_hours"] == pytest.approx(100 * (10 / 3) / 3600)


def test_j7_estimate_from_pilot_reports_format_tokens_and_rate_limit_figures(tmp_path):
    from pokerlm.league import bench

    cfg_path = _write_config(tmp_path, [_model_entry(SMALL, size="small", reservation=0.25)], pairs=100)
    import tomllib

    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    pilot_dir = _pilot(tmp_path, cfg_path)
    result = bench.estimate_from_pilot(cfg, pilot_dir, 100)
    cell = _cell(result, SMALL, "always-fold")

    # 4 calls: outcomes [ok, off_format, ok, ok] -> 1/4; mean output tokens (10+20+30+40)/4 = 25; no 429.
    assert _find(result, cell, "off_format_rate") == pytest.approx(0.25)
    assert _find(result, cell, "mean_output_tokens") == pytest.approx(25.0)
    assert _find(result, cell, "rate_limit_429") == 0


# ── J8. meta.json fields and the hygiene of every produced file ───────────────

LEAK_PATTERNS = {
    "absolute-path": re.compile(r"(?<![A-Za-z0-9_.\-])/(?:home|tmp|Users|var|usr|mnt|root|opt|etc|proc)/"),
    "url": re.compile(r"://"),
    "pass-entry": re.compile(r"pass show"),
    "internal-group": re.compile(r"\bjbr/"),
    "git-sha": re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{40}(?![0-9a-fA-F])"),
}


def _hygiene_findings(text, literals):
    found = [name for name, pattern in LEAK_PATTERNS.items() if pattern.search(text)]
    found += [f"literal:{lit}" for lit in literals if lit and lit in text]
    return found


def _git_head():
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        return out.stdout.strip() if out.returncode == 0 else ""
    except OSError:
        return ""


def _walk_values(obj):
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _walk_values(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _walk_values(value)
    else:
        yield obj


def _walk_keys(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield key
            yield from _walk_keys(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _walk_keys(value)


def test_j8_hygiene_scanner_detects_planted_leaks():
    """Failure witness: each leak family is flagged, a clean line is not."""
    host = "build-host-7"
    assert _hygiene_findings('{"model": "bench-small-1", "cost_usd": 0.2}', [host, FAKE_KEY]) == []
    for planted, expected in [
        ('{"p": "/home/someone/data"}', "absolute-path"),
        ('{"u": "https://example.invalid/x"}', "url"),
        ("run `pass show some/entry`", "pass-entry"),
        ('{"g": "jbr/project"}', "internal-group"),
        ('{"sha": "' + "a1" * 20 + '"}', "git-sha"),
        (f'{{"h": "{host}"}}', f"literal:{host}"),
        (f'{{"k": "{FAKE_KEY}"}}', f"literal:{FAKE_KEY}"),
    ]:
        assert expected in _hygiene_findings(planted, [host, FAKE_KEY]), planted
    # A 64-hex SHA-256 is NOT a git SHA.
    assert "git-sha" not in _hygiene_findings('{"sha256": "' + "ab" * 32 + '"}', [])


def test_j8_meta_and_status_carry_the_contract_fields_and_every_produced_file_is_clean(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    ckpt, sha = _make_tiny_checkpoint(tmp_path)
    cfg = _write_config(tmp_path, _std_models(), sha=sha)
    factory = _Factory()
    code = _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="pokerlm", deals=2, budget=100.0,
                         out=tmp_path / "data" / "bench", extra=["--checkpoint", str(ckpt)]),
                   client_factory=factory)
    assert code == 0
    captured = capsys.readouterr()
    assert FAKE_KEY not in captured.out + captured.err

    out = tmp_path / "data" / "bench"
    meta = _meta(out, "pokerlm", SMALL)
    import pokerlm
    from pokerlm.league.prompt import SYSTEM_PROMPT

    assert meta["size"] == "small"
    assert meta["priced_on"] == "2099-01-01"
    assert meta["package_version"] == pokerlm.__version__
    assert re.fullmatch(r"[0-9a-f]{64}", meta["code_sha256"])
    assert meta["stop_reason"] in (None, "completed", "done") or isinstance(meta["stop_reason"], str)
    values = list(_walk_values(meta))
    assert SMALL in values, "requested id"
    assert f"{SMALL}-served" in values, "id returned by the (fake) provider"
    assert sha in values, "checkpoint SHA-256"
    assert hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest() in values, "prompt SHA-256"
    assert 1000.0 in values and 2000.0 in values, "prices"
    keys = [str(k).lower() for k in _walk_keys(meta)]
    for needle in ("p50", "p95", "429"):
        assert any(needle in k for k in keys), f"meta carries no `{needle}` figure: {sorted(set(keys))}"
    assert _meta_calls(meta) == sum(len(r["calls"]) for r in _rows(out, "pokerlm", SMALL)) > 0
    assert _meta_pairs(meta) == 2
    assert "cost_usd_by_key" in _status(out, "pokerlm", SMALL)

    # Same code, same hash: `code_sha256` is a function of the sources, never of the run.
    other = _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="pokerlm", deals=1, budget=100.0,
                          out=tmp_path / "data2", ledger=tmp_path / "ledger2.jsonl",
                          extra=["--checkpoint", str(ckpt)]),
                    client_factory=_Factory())
    assert other == 0
    assert _meta(tmp_path / "data2", "pokerlm", SMALL)["code_sha256"] == meta["code_sha256"]

    literals = [FAKE_KEY, str(tmp_path), str(ckpt), "tiny.pt", socket.gethostname(), str(Path.home()), _git_head()]
    scanned = [p for p in sorted((tmp_path / "data").rglob("*")) if p.is_file()] + [tmp_path / "ledger.jsonl"]
    assert scanned and any(p.suffix == ".jsonl" for p in scanned)
    for path in scanned:
        findings = _hygiene_findings(path.read_text(encoding="utf-8"), literals)
        assert findings == [], f"{path.name}: {findings}"


# ── J9. The controls: exact hand-computed values, seeded determinism ──────────


@pytest.mark.parametrize(
    "reply, direct_nets, mirror_nets, direct_actions, mirror_actions",
    [
        ("c", [1.0, -1.0], [-0.5, 0.5], [[0, "c"], [1, "f"]], [[0, "f"]]),
        ("f", [-0.5, 0.5], [-0.5, 0.5], [[0, "f"]], [[0, "f"]]),
    ],
    ids=["llm-calls", "llm-folds"],
)
def test_j9_always_fold_gives_the_hand_computed_nets(tmp_path, reply, direct_nets, mirror_nets,
                                                     direct_actions, mirror_actions):
    cfg = _write_config(tmp_path, _std_models())
    assert _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="always-fold", deals=3),
                   client_factory=_Factory(_always(reply))) == 0
    rows = _rows(tmp_path / "out", "always-fold", SMALL)
    assert len(rows) == 6
    for row in rows:
        assert row["opponent"] == "always-fold"
        expected_nets, expected_actions = (
            (direct_nets, direct_actions) if row["orientation"] == "direct" else (mirror_nets, mirror_actions)
        )
        assert [row["net_bb_llm_seat0"], row["net_bb_llm_seat1"]] == expected_nets
        assert row["actions"] == expected_actions
    pair_scores = {}
    for row in rows:  # LLM's own net: seat 0 when direct, seat 1 when mirror
        pair_scores[row["seed"]] = pair_scores.get(row["seed"], 0.0) + (
            row["net_bb_llm_seat0"] if row["orientation"] == "direct" else row["net_bb_llm_seat1"]
        )
    assert set(pair_scores.values()) == {1.5 if reply == "c" else 0.0}


def _opponent_stream_ok(row, seed_of):
    """Replays the logged actions on the engine and checks that EVERY action of the
    opponent seat is the next `random.Random(seed_of(row)).choice(legal)` draw."""
    import random

    from pokerlm.table.engine import Engine

    opp_seat = 1 if row["orientation"] == "direct" else 0
    rng = random.Random(seed_of(row))
    engine = Engine(seed=row["seed"])
    engine.start_new_hand()
    for seat, token in row["actions"]:
        assert engine.to_act == seat, f"seed {row['seed']}: the logged actions do not replay on the engine"
        if seat == opp_seat and token != rng.choice(engine.legal_actions(seat)):
            return False
        engine.apply_action(token)
    return True


def _contract_seed(row):
    return 2 * row["seed"] + (0 if row["orientation"] == "direct" else 1)


def test_j9_random_legal_is_seeded_by_seed_and_orientation_and_deterministic(tmp_path):
    cfg = _write_config(tmp_path, _std_models())
    runs = []
    for name in ("a", "b"):
        assert _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="random-legal", deals=6, budget=100.0,
                             out=tmp_path / name, ledger=tmp_path / f"{name}.jsonl"),
                       client_factory=_Factory()) == 0
        runs.append({r["idempotency_key"]: r for r in _rows(tmp_path / name, "random-legal", SMALL)})
    assert runs[0].keys() == runs[1].keys() and len(runs[0]) == 12
    assert {k: r["actions"] for k, r in runs[0].items()} == {k: r["actions"] for k, r in runs[1].items()}
    assert all(r["opponent"] == "random-legal" for r in runs[0].values())
    assert all(_opponent_stream_ok(r, _contract_seed) for r in runs[0].values() if r["status"] == "ok")


def test_j9_random_legal_stream_checker_bites_on_a_wrong_seed_rule(tmp_path):
    """Failure witness: if the orientation were ignored (seed 2*s for both), the checker must object."""
    cfg = _write_config(tmp_path, _std_models())
    assert _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="random-legal", deals=8, budget=100.0),
                   client_factory=_Factory()) == 0
    rows = [r for r in _rows(tmp_path / "out", "random-legal", SMALL) if r["status"] == "ok"]
    ignore_orientation = lambda row: 2 * row["seed"]
    mirror = [r for r in rows if r["orientation"] == "mirror"]
    assert mirror
    assert any(not _opponent_stream_ok(r, ignore_orientation) for r in mirror)
    assert all(_opponent_stream_ok(r, _contract_seed) for r in rows)


# ── J11. The Anthropic client: explicit timeout / retries, never an exception ─


class _Block:
    def __init__(self, type_, text=""):
        self.type, self.text = type_, text


class _Usage:
    input_tokens, output_tokens = 100, 50
    cache_creation_input_tokens = cache_read_input_tokens = 0


class _Message:
    def __init__(self, blocks, stop_reason="end_turn", model="served-model"):
        self.content, self.stop_reason, self.model, self.usage = blocks, stop_reason, model, _Usage()


def _recording_sdk(monkeypatch, *, reply=None, error=None):
    anthropic = pytest.importorskip("anthropic")
    log = {"init": [], "create": []}

    class _Messages:
        def create(self, **kwargs):
            log["create"].append(kwargs)
            if error is not None:
                raise error
            return reply or _Message([_Block("text", "c")])

    class _FakeAnthropic:
        def __init__(self, **kwargs):
            log["init"].append(kwargs)
            self.messages = _Messages()

    monkeypatch.setattr(anthropic, "Anthropic", _FakeAnthropic)
    return log


def test_j11_client_is_built_with_explicit_timeout_and_retries(monkeypatch):
    from pokerlm.llm.client import AnthropicClient

    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    log = _recording_sdk(monkeypatch)
    AnthropicClient(model="bench-small-1", timeout=17.0, max_retries=4)
    assert len(log["init"]) == 1
    assert log["init"][0]["timeout"] == 17.0 and log["init"][0]["max_retries"] == 4


def test_j11_the_campaign_config_values_reach_the_sdk_client_and_no_thinking_effort_or_temperature(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    log = _recording_sdk(monkeypatch)
    cfg = _write_config(tmp_path, _std_models(), call_timeout_s=17, client_max_retries=4)
    # The DEFAULT client factory (no injection): the real construction path, with a fake SDK class.
    assert _invoke(_argv(tmp_path, config=cfg, models=SMALL, opponent="always-fold", deals=1, budget=100.0)) == 0
    assert log["init"], "the SDK client was never constructed"
    assert all(kw["timeout"] == 17 and kw["max_retries"] == 4 for kw in log["init"])
    assert log["create"], "no call went through the SDK client"
    for kwargs in log["create"]:
        assert "thinking" not in kwargs and "output_config" not in kwargs
        assert "temperature" not in kwargs, "the default API temperature is recorded, never sent"


def test_j11_completion_carries_stop_reason_and_block_types(monkeypatch):
    from pokerlm.llm.client import AnthropicClient

    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    _recording_sdk(monkeypatch, reply=_Message([_Block("thinking"), _Block("text", "c")], stop_reason="max_tokens"))
    completion = AnthropicClient(model="bench-small-1", timeout=17.0, max_retries=4).complete(
        "system", "user", max_tokens=10)
    assert completion.text == "c"
    assert completion.stop_reason == "max_tokens"
    assert completion.block_types == ["thinking", "text"]


def test_j11_persistent_failure_returns_raw_error_and_never_raises(monkeypatch):
    from pokerlm.llm.client import AnthropicClient

    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    _recording_sdk(monkeypatch, error=RuntimeError("rate limited, again"))
    completion = AnthropicClient(model="bench-small-1", timeout=17.0, max_retries=4).complete(
        "system", "user", max_tokens=10)
    assert completion.raw_error is not None and "rate limited" in completion.raw_error
    assert completion.text == "" and completion.usage == _zero_usage()


# ── J14. The circuit breaker ──────────────────────────────────────────────────


def test_j14_k_consecutive_aborts_trip_the_breaker_with_exit_3_and_a_resumable_journal(tmp_path):
    cfg = _write_config(tmp_path, _std_models(), circuit_breaker_k=3)
    out = tmp_path / "out"
    code = _run_small(tmp_path, cfg, budget=100.0, deals=10, factory=_Factory(error_all=True))
    assert code == 3
    rows = _rows(out, "always-fold", SMALL)
    assert _seeds(rows) == [1000, 1001, 1002], "stops after K=3 consecutive aborted pairs (a started pair is finished)"
    assert [r["status"] for r in rows if r["orientation"] == "direct"] == ["aborted"] * 3
    assert all(isinstance(r["cost_usd"], float) for r in rows)  # every line parses and carries a cost
    assert _meta(out, "always-fold", SMALL)["stop_reason"] == "provider_error"

    # The journal is sane: a healthy resume replays the three aborted keys and completes the campaign.
    assert _run_small(tmp_path, cfg, budget=100.0, deals=10, resume=True, factory=_Factory()) == 0
    last = _last_by_key(_rows(out, "always-fold", SMALL))
    assert len(last) == 20 and all(r["status"] == "ok" for r in last.values())


def test_j14_non_consecutive_aborts_never_trip_the_breaker(tmp_path):
    # Witness: a breaker counting TOTAL aborts would trip (4 > K=3); only consecutive ones count.
    cfg = _write_config(tmp_path, _std_models(), circuit_breaker_k=3)
    code = _run_small(tmp_path, cfg, budget=100.0, deals=8, factory=_Factory(fail_calls={1, 3, 5, 7}))
    assert code == 0
    rows = _rows(tmp_path / "out", "always-fold", SMALL)
    assert len(_seeds(rows)) == 8
    assert sum(1 for r in rows if r["status"] == "aborted") == 4
    assert _meta(tmp_path / "out", "always-fold", SMALL)["stop_reason"] != "provider_error"


# ── J15. After a cut then resumed run, meta / status / ledger = sum of the lines ─


def test_j15_meta_status_and_ledger_are_recomputed_from_the_journal_after_a_resume(tmp_path):
    cfg = _write_config(tmp_path, _std_models())
    out, ledger = tmp_path / "out", tmp_path / "ledger.jsonl"
    probe = _Factory()
    assert _random_legal_run(tmp_path, cfg, factory=probe, out=tmp_path / "probe", ledger=tmp_path / "probe.jsonl") == 0
    crash_after = probe.clients[SMALL].n // 2

    try:
        _random_legal_run(tmp_path, cfg, factory=_Factory(crash_after=crash_after), out=out, ledger=ledger)
    except BaseException:
        pass
    partial_calls = _meta_calls(_meta(out, "random-legal", SMALL)) if list(_cell_dir(out, "random-legal").glob("*.meta.json")) else 0
    assert _random_legal_run(tmp_path, cfg, resume=True, factory=_Factory(), out=out, ledger=ledger) == 0

    rows = _rows(out, "random-legal", SMALL)
    meta = _meta(out, "random-legal", SMALL)
    status = _status(out, "random-legal", SMALL)
    total = _line_cost(rows)
    assert total > 0
    assert _meta_cost(meta) == pytest.approx(total), "meta must cover the whole journal, not only this process"
    assert status["cost_usd_by_key"][SMALL] == pytest.approx(total)
    assert _settled(ledger) == pytest.approx(total)
    assert _meta_calls(meta) == sum(len(r["calls"]) for r in rows) > partial_calls
    assert _meta_pairs(meta) == len(_seeds(rows)) == 6
