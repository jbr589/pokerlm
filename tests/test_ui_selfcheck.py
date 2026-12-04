"""Tests for `pokerlm.ui.selfcheck` — the verifiable headless mode.

Two families:

  (a) **determinism, end to end, via subprocess**: `python -m pokerlm ui
      --self-check --hands 5 --seed 0` run twice produces BYTE-IDENTICAL
      output, a 10/10 validity (5 hands × 2 seats), and exit code 0 —
      exactly the mode's verification protocol;
  (b) **the exit code becomes 1 if a view is invalid**: injected via
      `monkeypatch` on `validate_hand` (as imported INSIDE
      `pokerlm.ui.selfcheck`, the real call site) — never taken on trust.
      The nominal path (100% valid, exit 0)
      is structurally guaranteed by the engine (see the docstring of
      `pokerlm/ui/selfcheck.py`): without this injection, this module could
      never observe the failure path in practice.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from pokerlm.model import build_model
from pokerlm.ui.selfcheck import (
    ACTION_KIND_ORDER,
    DEFAULT_HANDS,
    format_report,
    run_self_check,
    simulate,
)
from pokerlm.validity import ValidationResult

REPO_ROOT = Path(__file__).resolve().parent.parent


def _tiny_model(seed: int = 0):
    """Same pattern as `tests/test_ui_agent.py::_tiny_model`: tiny and
    untrained — the CPN validity this module measures does not depend on the
    quality of the weights (see the docstring of `pokerlm/ui/selfcheck.py`)."""
    model = build_model(seed=seed, context_len=64, dim=32, n_layers=2, n_heads=2)
    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════
# (a) Byte-level determinism — end to end, via subprocess
# ══════════════════════════════════════════════════════════════════════════


def _run_self_check_cli(hands: int, seed: int) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable, "-m", "pokerlm", "ui", "--self-check",
            "--hands", str(hands), "--seed", str(seed),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_self_check_two_runs_produce_identical_output():
    result1 = _run_self_check_cli(hands=5, seed=0)
    result2 = _run_self_check_cli(hands=5, seed=0)

    assert result1.returncode == 0, result1.stderr
    assert result2.returncode == 0, result2.stderr
    assert result1.stdout == result2.stdout, (
        "two runs of --self-check --hands 5 --seed 0 must produce "
        "byte-identical output"
    )


def test_self_check_cli_reports_full_validity_on_five_hands():
    result = _run_self_check_cli(hands=5, seed=0)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "CPN validity: 10 / 10 views" in result.stdout, result.stdout


def test_self_check_cli_defaults_device_to_cpu_even_without_explicit_flag():
    """`--device` is never passed here: the subcommand must switch `auto` to
    `cpu` by itself (hard requirement — never GPU auto-detection in
    self-check). The chosen device cannot be observed directly from the
    output, but a successful + deterministic run (already proved above) is
    indirect proof that the 'cpu' path was taken without raising or
    requiring CUDA."""
    result = _run_self_check_cli(hands=1, seed=0)
    assert result.returncode == 0, result.stdout + result.stderr


# ══════════════════════════════════════════════════════════════════════════
# (b) The exit code becomes 1 if a view is invalid — injected, not assumed
# ══════════════════════════════════════════════════════════════════════════


def test_run_self_check_returns_0_and_all_valid_on_the_nominal_path():
    model = _tiny_model(seed=0)
    code = run_self_check(
        model,
        hands=3,
        seed=0,
        device="cpu",
        checkpoint_origin="RANDOM weights (test)",
    )
    assert code == 0


def test_run_self_check_returns_1_when_a_view_is_forced_invalid(monkeypatch):
    """Injects a failure: the 3rd judged view is declared invalid, whatever
    its real content. Proof that the safeguard BITES — not merely that it
    stays silent on the nominal path."""
    import pokerlm.ui.selfcheck as selfcheck_module

    real_validate_hand = selfcheck_module.validate_hand
    calls = {"n": 0}

    def _flaky_validate_hand(tokens):
        calls["n"] += 1
        if calls["n"] == 3:
            return ValidationResult(valid=False, category="grammar", reason="injected_for_the_test", detail="failure injected by the test")
        return real_validate_hand(tokens)

    monkeypatch.setattr(selfcheck_module, "validate_hand", _flaky_validate_hand)

    model = _tiny_model(seed=0)
    code = run_self_check(
        model,
        hands=3,
        seed=0,
        device="cpu",
        checkpoint_origin="RANDOM weights (test)",
    )
    assert code == 1
    assert calls["n"] >= 3, "the injection must have been reached at least once"


def test_simulate_report_reflects_the_injected_invalid_view(monkeypatch):
    """Same injection as above, but on `simulate()` directly: the aggregated
    `ValidityReport` must reflect exactly ONE invalid view out of the total,
    and `invalid_views` must carry the injected reason."""
    import pokerlm.ui.selfcheck as selfcheck_module

    real_validate_hand = selfcheck_module.validate_hand
    calls = {"n": 0}

    def _flaky_validate_hand(tokens):
        calls["n"] += 1
        if calls["n"] == 1:
            return ValidationResult(valid=False, category="grammar", reason="injected_for_the_test", detail="injected failure")
        return real_validate_hand(tokens)

    monkeypatch.setattr(selfcheck_module, "validate_hand", _flaky_validate_hand)

    model = _tiny_model(seed=1)
    report = simulate(model, hands=2, seed=1, device="cpu", checkpoint_origin="test")

    assert report.validity.total == 4  # 2 hands x 2 seats
    assert report.validity.valid == 3
    assert len(report.invalid_views) == 1
    _, _, result = report.invalid_views[0]
    assert result.reason == "injected_for_the_test"

    text = format_report(report)
    assert "3 / 4 views" in text
    assert "injected_for_the_test" in text


# ══════════════════════════════════════════════════════════════════════════
# Report: expected content, without depending on the exact content of the hands
# ══════════════════════════════════════════════════════════════════════════


def test_simulate_nominal_path_is_100_percent_valid_and_deterministic():
    model = _tiny_model(seed=7)
    report1 = simulate(model, hands=4, seed=7, device="cpu", checkpoint_origin="x")
    report2 = simulate(model, hands=4, seed=7, device="cpu", checkpoint_origin="x")

    assert report1.validity.total == 8
    assert report1.validity.valid == 8
    assert format_report(report1) == format_report(report2)


def test_report_lists_action_histogram_in_the_fixed_order():
    model = _tiny_model(seed=2)
    report = simulate(model, hands=DEFAULT_HANDS // 4 or 1, seed=2, device="cpu", checkpoint_origin="x")
    text = format_report(report)
    positions = [text.index(f"  {kind:<6} ") for kind in ACTION_KIND_ORDER]
    assert positions == sorted(positions), "the histogram must follow ACTION_KIND_ORDER, always in the same order"
    assert sum(report.action_kind_counts.values()) > 0
