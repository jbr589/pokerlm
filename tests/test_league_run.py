"""Tests of `pokerlm.league.run._make_client` — wiring of the
"reasoning off" setting: the client built for a model listed in
`REASONING_OFF_EXTRA_BODY` (the single registry of `pokerlm.llm.client`) must
carry the documented `extra_body`; that of a model missing from the registry
(Haiku, Gemini) carries none. No network — we inspect the `extra_body`
attribute of the built client, without ever calling `.complete()`.
"""

from __future__ import annotations

import pytest

from pokerlm.league.run import _make_client
from pokerlm.llm.client import REASONING_OFF_EXTRA_BODY

FAKE_KEY_VALUE = "FAKEKEY-abcdEFGH12345678-do-not-leak"


def test_make_client_sets_documented_extra_body_for_deepseek(monkeypatch):
    """`deepseek-v4-flash` is listed in `REASONING_OFF_EXTRA_BODY` — the client
    built by `_make_client` must carry this setting without the caller
    having to ask for it explicitly."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", FAKE_KEY_VALUE)

    client = _make_client("deepseek-v4-flash")

    assert client._extra_body == REASONING_OFF_EXTRA_BODY["deepseek-v4-flash"]


def test_make_client_sets_documented_extra_body_for_openrouter_reasoning_model(monkeypatch):
    """Same on the OpenRouter side, for a model of the registry (`qwen/qwen3.7-flash`)."""
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY_VALUE)

    client = _make_client("qwen/qwen3.7-flash")

    assert client._extra_body == REASONING_OFF_EXTRA_BODY["qwen/qwen3.7-flash"]


def test_make_client_leaves_anthropic_client_without_extra_body(monkeypatch):
    """`claude-haiku-4-5` is not in the registry (and `AnthropicClient` has
    no notion of `extra_body` anyway) — no wiring to do here."""
    pytest.importorskip("anthropic", reason="`llm` extra missing — `uv sync --extra llm`")
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY_VALUE)

    client = _make_client("claude-haiku-4-5")

    assert not hasattr(client, "extra_body")


def test_make_client_leaves_unflagged_openrouter_model_without_extra_body(monkeypatch):
    """An OpenRouter model missing from the registry (e.g. Gemini) must receive
    NOTHING in `extra_body` — the wiring must never flag an undocumented
    model."""
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY_VALUE)
    assert "google/gemini-3-flash-preview" not in REASONING_OFF_EXTRA_BODY

    client = _make_client("google/gemini-3-flash-preview")

    assert client._extra_body is None


# ── Rule-based seats in `--play-witnesses` (J8) ───────────────────────────────
#
# `--witnesses <list>` picks the local seats played against PokerLM among the two free controls
# and the three rule-based profiles; with `--checkpoint-sha256` the run also writes a
# `<run_id>-witness-<name>.meta.json` per seat. PokerLM is replaced by a seeded fake and
# `resolve_model` by a stub, so nothing here loads a checkpoint, reads a key or touches a network.
# Every usage error is a `return 2` of `run` (never an argparse exit, never the network league):
# the tests build the namespace with the real parser, so an unknown option is a red test, not a pass.
# The error message names the option (or the value) at fault.

import argparse
import hashlib
import itertools
import json
import os
import random
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

J8_SEED_BASE, J8_DEALS = 5, 3
J8_PROFILES = ("tight-passive", "tight-aggressive", "maniac")
J8_COMMIT = "a" * 40
J8_REPO_ROOT = Path(__file__).resolve().parents[1]

J8_CONTROL_META_KEYS = {
    "started_at", "finished_at", "checkpoint_sha256", "code_sha256", "equity_sha256", "package_version",
    "numpy_version", "preregistration_sha256", "preregistration_commit", "seed_base", "deals", "temperature",
    "pairs_ok", "aborted_lines",
}
J8_PROFILE_META_KEYS = J8_CONTROL_META_KEYS | {"evaluator", "profile", "params", "params_sha256"}


class _J8FakePokerLM:
    """Deterministic stand-in for `PokerLMAgent`: uniform among the legal tokens, reseeded on every deal."""

    def __init__(self, model, *, device="cpu", temperature=None):
        self._rng = None

    def reset_for_deal(self, seed):
        self._rng = random.Random(seed * 7919 + 13)

    def decide(self, engine, seat):
        from pokerlm.league.agents import SimpleDecision

        legal = sorted(engine.legal_actions(seat))
        return SimpleDecision(seat=seat, applied=engine.apply_action(self._rng.choice(legal)))


def _j8_forbidden_client(model):
    raise AssertionError("the network league was reached")


def _j8_resolve_forbidden(checkpoint, seed, device):
    raise AssertionError("the network league was reached")


def _j8_patch(monkeypatch, origin="fake pokerlm"):
    import pokerlm.league.run as run_module
    import pokerlm.sample as sample_module

    monkeypatch.setattr(sample_module, "resolve_model", lambda checkpoint, seed, device: (object(), origin))
    monkeypatch.setattr(run_module, "PokerLMAgent", _J8FakePokerLM)
    return run_module


def _j8_args(*argv):
    import pokerlm.league.run as run_module

    parser = argparse.ArgumentParser(prog="pokerlm league")
    run_module.add_league_arguments(parser)
    return parser.parse_args(list(argv))


def _j8_clock():
    ticks = itertools.count(1_700_000_000, 10)
    return lambda: float(next(ticks))


def _j8_files(tmp_path):
    ckpt = tmp_path / "fake-checkpoint.pt"
    ckpt.write_bytes(b"fake checkpoint bytes")
    prereg = tmp_path / "PRE-REGISTERED.md"
    prereg.write_text("pre-registration text\n", encoding="utf-8")
    return ckpt, prereg, hashlib.sha256(ckpt.read_bytes()).hexdigest(), hashlib.sha256(prereg.read_bytes()).hexdigest()


def _j8_argv(tmp_path, witnesses, *, drop=(), checkpoint_sha=None):
    ckpt, prereg, ckpt_sha, _ = _j8_files(tmp_path)
    options = {
        "--checkpoint": str(ckpt),
        "--checkpoint-sha256": checkpoint_sha or ckpt_sha,
        "--preregistration": str(prereg),
        "--preregistration-commit": J8_COMMIT,
    }
    argv = [
        "--play-witnesses", "--witnesses", witnesses, "--seed-base", str(J8_SEED_BASE), "--deals", str(J8_DEALS),
        "--out", str(tmp_path / "out"), "--run-id", "w", "--env-path", "/nonexistent.env",
    ]
    for name, value in options.items():
        if name not in drop:
            argv += [name, value]
    return argv


def _j8_rows(out, name):
    path = out / f"w-witness-{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _j8_meta(out, name):
    return json.loads((out / f"w-witness-{name}.meta.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "argv, option",
    [
        (["--witnesses", "maniac"], "--witnesses"),
        (["--checkpoint-sha256", "0" * 64], "--checkpoint-sha256"),
        (["--preregistration", "PRE-REGISTERED.md"], "--preregistration"),
        (["--preregistration-commit", J8_COMMIT], "--preregistration-commit"),
        (["--vs-pokerlm"], "--vs-pokerlm"),
    ],
)
def test_j8_a_rule_bot_option_alone_is_a_usage_error_never_the_network_league(
    tmp_path, monkeypatch, capsys, argv, option
):
    pytest.importorskip("torch")
    import pokerlm.sample as sample_module

    run_module = _j8_patch(monkeypatch)
    monkeypatch.setattr(sample_module, "resolve_model", _j8_resolve_forbidden)
    args = _j8_args("--out", str(tmp_path / "out"), "--env-path", "/nonexistent.env", *argv)
    assert run_module.run(args, client_factory=_j8_forbidden_client) == 2
    assert option in capsys.readouterr().err


@pytest.mark.parametrize("extra", [["--witnesses", "always-fold"], ["--checkpoint-sha256", "0" * 64], ["--preregistration-commit", J8_COMMIT]])
def test_j8_rule_bot_options_with_a_campaign_config_are_a_usage_error(tmp_path, monkeypatch, capsys, extra):
    pytest.importorskip("torch")
    run_module = _j8_patch(monkeypatch)
    config = tmp_path / "campaign.toml"
    for with_witnesses in (True, False):
        argv = (["--play-witnesses"] if with_witnesses else []) + ["--config", str(config), *extra]
        args = _j8_args("--out", str(tmp_path / "out"), "--env-path", "/nonexistent.env", *argv)
        assert run_module.run(args, client_factory=_j8_forbidden_client) == 2, argv
        assert extra[0] in capsys.readouterr().err


def test_j8_a_witness_outside_the_table_is_a_usage_error(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    run_module = _j8_patch(monkeypatch)
    for witnesses in ("bogus", "always-fold,bogus", "Maniac"):
        args = _j8_args(*_j8_argv(tmp_path, witnesses))
        assert run_module.run(args, clock=_j8_clock()) == 2, witnesses
        assert witnesses.split(",")[-1] in capsys.readouterr().err
    assert not list((tmp_path / "out").glob("*.jsonl"))


@pytest.mark.parametrize("missing", ["--checkpoint", "--checkpoint-sha256", "--preregistration", "--preregistration-commit"])
def test_j8_a_profile_without_its_checkpoint_hash_and_pre_registration_is_a_usage_error(
    tmp_path, monkeypatch, capsys, missing
):
    pytest.importorskip("torch")
    run_module = _j8_patch(monkeypatch)
    args = _j8_args(*_j8_argv(tmp_path, "maniac", drop=(missing,)))
    assert run_module.run(args, clock=_j8_clock()) == 2
    assert missing in capsys.readouterr().err
    assert not list((tmp_path / "out").glob("*.jsonl"))


def test_j8_a_checkpoint_with_another_hash_is_a_usage_error(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    run_module = _j8_patch(monkeypatch)
    args = _j8_args(*_j8_argv(tmp_path, "maniac", checkpoint_sha="0" * 64))
    assert run_module.run(args, clock=_j8_clock()) == 2
    assert "sha256" in capsys.readouterr().err.lower()
    assert not list((tmp_path / "out").glob("*.jsonl"))


def test_j8_random_weights_are_refused(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    run_module = _j8_patch(monkeypatch, origin="RANDOM weights, UNTRAINED model (seed 5) — no checkpoint under runs/")
    args = _j8_args(*_j8_argv(tmp_path, "maniac"))
    assert run_module.run(args, clock=_j8_clock()) == 2
    assert "random" in capsys.readouterr().err.lower()
    assert not list((tmp_path / "out").glob("*.jsonl"))


def test_j8_option_errors_come_before_torch_is_imported():
    script = (
        "import argparse, sys\n"
        "from pokerlm.league import run as league_run\n"
        "parser = argparse.ArgumentParser(prog='pokerlm league')\n"
        "league_run.add_league_arguments(parser)\n"
        "args = parser.parse_args(['--play-witnesses', '--witnesses', 'bogus', '--env-path', '/nonexistent.env'])\n"
        "code = getattr(league_run, 'run')(args)\n"
        "assert 'torch' not in sys.modules, 'torch was loaded before the options were checked'\n"
        "sys.exit(code)\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(J8_REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    done = subprocess.run(
        [sys.executable, "-c", script], cwd=J8_REPO_ROOT, env=env, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 2, (done.stdout, done.stderr[-2000:])
    assert "bogus" in done.stderr and "unrecognized" not in done.stderr, "a usage error of `run`, not an argparse rejection"


def test_j8_default_witnesses_are_unchanged_and_write_no_meta(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    run_module = _j8_patch(monkeypatch)
    summaries = []
    for label, extra in (("default", []), ("explicit", ["--witnesses", "always-fold,random-legal"])):
        out = tmp_path / label
        args = _j8_args(
            "--play-witnesses", "--seed-base", str(J8_SEED_BASE), "--deals", str(J8_DEALS), "--out", str(out),
            "--run-id", "w", "--env-path", "/nonexistent.env", *extra,
        )
        assert run_module.run(args) == 0
        assert not list(out.glob("*.meta.json")), "no hash given: no meta.json"
        rows = {name: _j8_rows(out, name) for name in ("always-fold", "random-legal")}
        assert sorted(p.name for p in out.glob("*.jsonl")) == ["w-witness-always-fold.jsonl", "w-witness-random-legal.jsonl"]
        summaries.append({
            name: [(r["model"], r["seed"], r["orientation"], r["actions"], r["net_bb_llm_seat0"]) for r in rs]
            for name, rs in rows.items()
        })
    assert summaries[0] == summaries[1]
    assert all(len(rs) == 2 * J8_DEALS for rs in summaries[0].values())


def test_j8_profiles_and_controls_write_journals_and_a_complete_meta(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    import numpy

    import pokerlm
    from pokerlm import eval7_c
    from pokerlm.league import rulebots
    from pokerlm.league.bench import verify_journals
    from pokerlm.league.campaign import code_sha256

    run_module = _j8_patch(monkeypatch)
    _, _, ckpt_sha, prereg_sha = _j8_files(tmp_path)
    names = ("maniac", "always-fold", "tight-passive")
    args = _j8_args(*_j8_argv(tmp_path, ",".join(names)))
    assert run_module.run(args, clock=_j8_clock()) == 0
    out = tmp_path / "out"

    for name in names:
        rows = _j8_rows(out, name)
        assert len(rows) == 2 * J8_DEALS
        assert {r["model"] for r in rows} == {name}
        assert {r["opponent"] for r in rows} == {"pokerlm"}
        assert all(r["actions"] for r in rows)
        meta = _j8_meta(out, name)
        expected_keys = J8_PROFILE_META_KEYS if name in J8_PROFILES else J8_CONTROL_META_KEYS
        assert expected_keys <= set(meta), sorted(expected_keys - set(meta))
        assert meta["checkpoint_sha256"] == ckpt_sha
        assert meta["preregistration_sha256"] == prereg_sha
        assert meta["preregistration_commit"] == J8_COMMIT
        assert meta["code_sha256"] == code_sha256()
        assert len(meta["equity_sha256"]) == 64 and int(meta["equity_sha256"], 16) >= 0
        assert meta["package_version"] == pokerlm.__version__
        assert meta["numpy_version"] == numpy.__version__
        assert (meta["seed_base"], meta["deals"], meta["temperature"]) == (J8_SEED_BASE, J8_DEALS, 0.8)
        assert (meta["pairs_ok"], meta["aborted_lines"]) == (J8_DEALS, 0)
        started, finished = (datetime.fromisoformat(meta[k]) for k in ("started_at", "finished_at"))
        assert started.utcoffset() == timedelta(0) and finished.utcoffset() == timedelta(0)
        assert 1_700_000_000 <= started.timestamp() < finished.timestamp() <= 1_700_100_000, "from the injected clock"
        if name in J8_PROFILES:
            assert meta["profile"] == name
            assert meta["params"] == rulebots.PROFILE_PARAMS[name]
            assert meta["params_sha256"] == rulebots.params_sha256()
            assert meta["evaluator"] == ("c" if eval7_c.is_available() else "numpy")

    assert {_j8_meta(out, n)["equity_sha256"] for n in names} == {_j8_meta(out, names[0])["equity_sha256"]}
    result = verify_journals(out)
    assert (result.ok, result.ko) == (len(names) * 2 * J8_DEALS, 0), result.failures


def test_j8_evaluator_in_the_meta_follows_availability_of_the_c_library(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    from pokerlm import eval7_c

    run_module = _j8_patch(monkeypatch)
    monkeypatch.setattr(eval7_c, "is_available", lambda: False)
    args = _j8_args(*_j8_argv(tmp_path, "tight-aggressive"))
    assert run_module.run(args, clock=_j8_clock()) == 0
    assert _j8_meta(tmp_path / "out", "tight-aggressive")["evaluator"] == "numpy"


def test_j8_two_runs_give_the_same_journals_and_the_same_meta(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    run_module = _j8_patch(monkeypatch)
    seen = []
    for label in ("a", "b"):
        base = tmp_path / label
        base.mkdir()
        args = _j8_args(*_j8_argv(base, "maniac,tight-passive"))
        assert run_module.run(args, clock=_j8_clock()) == 0
        out = base / "out"
        seen.append({
            name: (
                [(r["seed"], r["orientation"], r["actions"], r["net_bb_llm_seat0"], r["net_bb_llm_seat1"]) for r in _j8_rows(out, name)],
                _j8_meta(out, name),
            )
            for name in ("maniac", "tight-passive")
        })
    assert seen[0] == seen[1]
