"""Tests for `python -m pokerlm export-weights` (`pokerlm/export.py`).

A training checkpoint built here (small model, fake optimiser state)
is exported: the weights file must contain exactly `config` and `model`,
reload with `load_model`, give the same logits again, and be identical
byte for byte from one export to the next, whatever its name.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import pytest
import torch

from pokerlm.export import add_export_weights_arguments, export_weights, run, sha256_of
from pokerlm.model import build_model, load_model

SMALL = dict(dim=16, n_layers=1, n_heads=2, context_len=32)


@pytest.fixture()
def training_checkpoint(tmp_path):
    model = build_model(seed=3, **SMALL)
    path = tmp_path / "best.pt"
    torch.save(
        {
            "config": asdict(model.config),
            "model": model.state_dict(),
            "step": 12,
            "optimizer": {"state": {0: {"exp_avg": torch.zeros(4)}}, "param_groups": []},
            "best_val_loss": 1.5,
        },
        path,
    )
    return path, model


def test_export_keeps_only_config_and_model(training_checkpoint, tmp_path):
    src, _ = training_checkpoint
    out = tmp_path / "w" / "weights.pt"
    summary = export_weights(src, out)

    payload = torch.load(out, map_location="cpu", weights_only=True)
    assert sorted(payload) == ["config", "model"]
    assert summary["dropped"] == ["best_val_loss", "optimizer", "step"]
    assert summary["out_bytes"] == out.stat().st_size < summary["source_bytes"]


def test_exported_weights_reload_to_the_same_logits(training_checkpoint, tmp_path):
    src, model = training_checkpoint
    out = tmp_path / "weights.pt"
    export_weights(src, out)

    reloaded = load_model(out)
    ids = torch.arange(10).unsqueeze(0)
    with torch.no_grad():
        expected, _ = model.eval()(ids)
        actual, _ = reloaded(ids)
    assert torch.equal(expected, actual)


def test_export_is_byte_identical_whatever_the_output_name(training_checkpoint, tmp_path):
    src, _ = training_checkpoint
    a, b = tmp_path / "a.pt", tmp_path / "another-name.pt"
    sa = export_weights(src, a)
    sb = export_weights(src, b)
    assert a.read_bytes() == b.read_bytes()
    assert sa["sha256"] == sb["sha256"] == sha256_of(a)


def test_export_rejects_a_file_without_config_and_model(tmp_path):
    bad = tmp_path / "bad.pt"
    torch.save({"weights": 1}, bad)
    with pytest.raises(ValueError, match="config"):
        export_weights(bad, tmp_path / "out.pt")


def test_cli_run_reports_hash_and_missing_checkpoint(training_checkpoint, tmp_path, capsys):
    src, _ = training_checkpoint
    parser = argparse.ArgumentParser()
    add_export_weights_arguments(parser)

    out = tmp_path / "weights.pt"
    assert run(parser.parse_args(["--checkpoint", str(src), "--out", str(out)])) == 0
    assert f"SHA-256:         {sha256_of(out)}" in capsys.readouterr().out

    missing = parser.parse_args(["--checkpoint", str(tmp_path / "nope.pt"), "--out", str(out)])
    assert run(missing) == 1
