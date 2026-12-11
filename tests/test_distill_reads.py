"""Judge K5 of the solver-distillation experiment (tranche 2): the reads of the sealed test set T.

Written BEFORE the implementation: RED until `pokerlm.distill.reads` and `pokerlm.distill.evaluate` exist
(each test imports them inside its body). Rules (pre-registration `[seal_guard]`, `[exploratory]`,
`[decision]`; Contract of tranche 2):

* T is read only after `data/distill/frozen.toml` (tracked in `HEAD`, equal to its `HEAD` version, with
  `calibration.toml` among the ancestors of the commit that froze it): `evaluate --tier te` refuses otherwise,
  and so does the LIBRARY entry point of a read (point left open by tranche 1: the seal was only in the CLI,
  which let a library caller read T unsealed; the new reader carries it without touching a judge of tranche 1);
* every read appends one line to `data/distill/t-reads.jsonl`: tier, seed, SHA-256 of `frozen.toml`, of the
  pre-registration and of the manifest of T, the command, and a label `verdict` | `exploratory`;
* an `exploratory` read is refused before `decision.json` is committed (tracked in `HEAD`, equal to its
  `HEAD` version); a `verdict` read of a given (tier, seed) happens once.

Interfaces chosen by this judge (the contract of phase 2):

* `reads.JOURNAL = "data/distill/t-reads.jsonl"`; `reads.ReadRefused`, a `RuntimeError` (the seal itself still
  raises `guard.SealRefused`);
* `reads.read_t(repo, *, tier, seed, label, command, manifest_sha256, reader)`: checks the seal, then (label
  `exploratory`) the committed `decision.json`, then (label `verdict`) that the (tier, seed) was not read as a
  verdict yet, then calls `reader()` and, only if it returned, appends the line and returns its value. A refusal
  never calls `reader` and never writes the journal; an unknown label is a `ValueError`. Line fields: `tier`,
  `seed`, `frozen_sha256`, `prereg_sha256` (of `data/distill/preregistration.toml`), `manifest_sha256`,
  `command`, `label`; one JSON object per line, keys sorted;
* `evaluate.load_items(work, tier, repo) -> list[dict]`: the items of every tree file of the tier directory
  (`<work>/targets/<tier>/*.json`, files in ascending name order, items in file order); the tier `te` calls the
  seal BEFORE touching the directory;
* the CLI `python -m pokerlm.distill evaluate --tier te --work <dir>` checks the seal before anything else
  (every other option is optional or validated after the seal) and returns 2 with `refused: ...` on stderr.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

FROZEN = "data/distill/frozen.toml"
CALIBRATION = "data/distill/calibration.toml"
PREREG = "data/distill/preregistration.toml"
DECISION = "data/distill/decision.json"
ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "judge",
    "GIT_AUTHOR_EMAIL": "judge@example.invalid",
    "GIT_COMMITTER_NAME": "judge",
    "GIT_COMMITTER_EMAIL": "judge@example.invalid",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
}
MANIFEST_SHA = "ab" * 32


def _reads():
    from pokerlm.distill import reads

    return reads


def _guard():
    from pokerlm.distill import guard

    return guard


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "-c", "commit.gpgsign=false", *args], env=ENV, text=True)


def _commit(repo: Path, files: dict, message: str) -> None:
    for rel, text in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _git(repo, "add", *files)
    _git(repo, "commit", "-q", "-m", message)


def _sha(repo: Path, rel: str) -> str:
    return hashlib.sha256((repo / rel).read_bytes()).hexdigest()


@pytest.fixture()
def unfrozen(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _commit(root, {PREREG: "name = 'prereg'\n"}, "prereg")
    return root


@pytest.fixture()
def frozen(unfrozen):
    _commit(unfrozen, {CALIBRATION: "a = 1\n"}, "calibration")
    _commit(unfrozen, {FROZEN: "layer = 3\n"}, "freeze")
    return unfrozen


def _call(repo, *, seed=0, label="verdict", tier=1000, command="campaign verdict", reader=lambda: "payload"):
    return _reads().read_t(repo, tier=tier, seed=seed, label=label, command=command, manifest_sha256=MANIFEST_SHA,
                           reader=reader)


def _lines(repo: Path):
    path = repo / "data" / "distill" / "t-reads.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class _Spy:
    def __init__(self, value="payload"):
        self.calls = 0
        self.value = value

    def __call__(self):
        self.calls += 1
        return self.value


# ---------------------------------------------------------------------------------------------- the seal


def test_the_library_read_refuses_without_the_freeze_and_leaves_no_trace(unfrozen):
    """Mutation: the library entry point that does not call the seal (only the CLI did), a reader called before
    the check, a journal line written before the refusal. The test set must stay unread AND unlogged."""
    spy = _Spy()
    with pytest.raises(_guard().SealRefused):
        _call(unfrozen, reader=spy)
    assert spy.calls == 0
    assert not (unfrozen / "data" / "distill" / "t-reads.jsonl").exists()


def test_the_library_read_refuses_when_frozen_toml_was_edited_after_the_freeze(frozen):
    """Mutation: a seal that only checks the presence of the file (the freeze must equal its HEAD version)."""
    (frozen / FROZEN).write_text("layer = 4\n", encoding="utf-8")
    spy = _Spy()
    with pytest.raises(_guard().SealRefused):
        _call(frozen, reader=spy)
    assert spy.calls == 0


def test_the_library_read_refuses_when_the_calibration_does_not_precede_the_freeze(unfrozen):
    """Mutation: the ancestor condition dropped from the library path (both files added in one commit)."""
    _commit(unfrozen, {CALIBRATION: "a = 1\n", FROZEN: "layer = 3\n"}, "both at once")
    with pytest.raises(_guard().SealRefused):
        _call(unfrozen)


# ---------------------------------------------------------------------------------------------- the journal


def test_a_sealed_read_appends_one_line_with_the_three_hashes_the_command_and_the_label(frozen):
    """Mutation: a read that leaves no line, a hash taken from the wrong file (the three SHA-256 are computed here
    from the bytes of the files), a label other than the one given, the reader's value swallowed."""
    got = _call(frozen, seed=1, command="campaign verdict --tier 1000", reader=lambda: {"kl": 0.5})
    assert got == {"kl": 0.5}
    (line,) = _lines(frozen)
    assert line == {
        "tier": 1000,
        "seed": 1,
        "frozen_sha256": _sha(frozen, FROZEN),
        "prereg_sha256": _sha(frozen, PREREG),
        "manifest_sha256": MANIFEST_SHA,
        "command": "campaign verdict --tier 1000",
        "label": "verdict",
    }
    raw = (frozen / "data" / "distill" / "t-reads.jsonl").read_text(encoding="utf-8")
    assert raw.endswith("\n") and raw.count("\n") == 1
    assert list(json.loads(raw)) == sorted(json.loads(raw))  # keys written in sorted order


def test_every_read_adds_a_line_and_the_earlier_lines_are_kept_byte_for_byte(frozen):
    """Mutation: the journal rewritten (opened in `w` mode) instead of appended: the first line would vanish or
    change. Three reads (three seeds) -> three lines, in order."""
    path = frozen / "data" / "distill" / "t-reads.jsonl"
    _call(frozen, seed=0)
    first = path.read_bytes()
    _call(frozen, seed=1)
    second = path.read_bytes()
    assert second.startswith(first) and len(second) > len(first)
    _call(frozen, seed=2)
    assert [row["seed"] for row in _lines(frozen)] == [0, 1, 2]
    assert path.read_bytes().startswith(second)


def test_a_reader_that_fails_leaves_no_line_and_the_error_is_not_swallowed(frozen):
    """Mutation: the line written BEFORE the read succeeds (a crashed read would be counted as the one read of
    its seed, and the retry refused), or an exception turned into a return value."""
    def boom():
        raise RuntimeError("targets unreadable")

    with pytest.raises(RuntimeError, match="targets unreadable"):
        _call(frozen, reader=boom)
    assert not (frozen / "data" / "distill" / "t-reads.jsonl").exists()
    assert _call(frozen) == "payload"  # the retry is allowed
    assert len(_lines(frozen)) == 1


def test_a_verdict_read_of_the_same_tier_and_seed_is_refused_the_second_time(frozen):
    """Mutation: no once-only rule ('one read of T per tier and per seed'). A different seed or tier is another
    read; the refusal neither calls the reader nor adds a line."""
    reads = _reads()
    _call(frozen, seed=0)
    spy = _Spy()
    with pytest.raises(reads.ReadRefused):
        _call(frozen, seed=0, reader=spy)
    assert spy.calls == 0 and len(_lines(frozen)) == 1
    _call(frozen, seed=1)
    _call(frozen, seed=0, tier=3000)
    assert len(_lines(frozen)) == 3


def test_an_unknown_label_is_refused(frozen):
    """Mutation: a free-text label (a typo such as `verdic` would silently escape the exploratory rule)."""
    spy = _Spy()
    with pytest.raises(ValueError):
        _call(frozen, label="verdic", reader=spy)
    with pytest.raises(ValueError):
        _call(frozen, label="", reader=spy)
    assert spy.calls == 0 and not (frozen / "data" / "distill" / "t-reads.jsonl").exists()


# ---------------------------------------------------------------------------------------------- exploratory


def test_an_exploratory_read_is_refused_before_decision_json_is_committed(frozen):
    """Mutation: the exploratory arms readable before the verdict (they could then steer it), a check on the
    working tree only (an UNTRACKED `decision.json` is not a committed decision), or a dirty copy accepted."""
    reads = _reads()
    spy = _Spy()
    with pytest.raises(reads.ReadRefused):
        _call(frozen, label="exploratory", reader=spy)
    (frozen / DECISION).write_text('{"verdict": "pass"}\n', encoding="utf-8")  # present, not committed
    with pytest.raises(reads.ReadRefused):
        _call(frozen, label="exploratory", reader=spy)
    assert spy.calls == 0 and not (frozen / "data" / "distill" / "t-reads.jsonl").exists()


def test_an_exploratory_read_is_refused_when_decision_json_differs_from_its_committed_version(frozen):
    """Mutation: only the presence in HEAD checked (the decision edited after its commit)."""
    _commit(frozen, {DECISION: '{"verdict": "below_threshold"}\n'}, "decision")
    (frozen / DECISION).write_text('{"verdict": "pass"}\n', encoding="utf-8")
    with pytest.raises(_reads().ReadRefused):
        _call(frozen, label="exploratory")


def test_an_exploratory_read_is_accepted_once_the_decision_is_committed_and_is_labelled(frozen):
    """Mutation: a refusal that never lifts (positive control), a wrong label in the line, or the once-only rule
    wrongly applied to exploratory reads (D0, D0' and D-all read the same tier and seed 0)."""
    _commit(frozen, {DECISION: '{"verdict": "below_threshold"}\n'}, "decision")
    _call(frozen, label="exploratory", command="campaign exploratory --arm D0")
    _call(frozen, label="exploratory", command="campaign exploratory --arm D0prime")
    rows = _lines(frozen)
    assert [r["label"] for r in rows] == ["exploratory", "exploratory"]
    assert [r["command"] for r in rows] == ["campaign exploratory --arm D0", "campaign exploratory --arm D0prime"]
    assert all(r["frozen_sha256"] == _sha(frozen, FROZEN) for r in rows)


def test_a_verdict_read_does_not_need_decision_json(frozen):
    """Mutation: the decision demanded for every read (the verdict read is the one that PRODUCES the decision)."""
    assert not (frozen / DECISION).exists()
    assert _call(frozen, label="verdict") == "payload"


# ---------------------------------------------------------------------------------------------- the items of T


def _write_tree(work: Path, tier: str, name: str, ids) -> None:
    folder = work / "targets" / tier
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps({"items": [{"id": i, "P": [1.0], "legal": ["f"]} for i in ids]}), encoding="utf-8")


def test_loading_the_items_of_te_is_sealed_before_the_directory_is_touched(unfrozen, tmp_path):
    """Mutation: `load_items` without the seal for `te` (the library read of T tranche 1 left open). The work
    directory does not even exist: the refusal must be the seal's, not a missing-directory error."""
    from pokerlm.distill import evaluate

    with pytest.raises(_guard().SealRefused):
        evaluate.load_items(tmp_path / "no-such-work", "te", unfrozen)


def test_loading_the_items_of_te_once_frozen_returns_them_in_file_then_item_order(frozen, tmp_path):
    """Mutation: a seal that refuses always (positive control), files read in directory order instead of name
    order, items re-sorted."""
    from pokerlm.distill import evaluate

    work = tmp_path / "work"
    _write_tree(work, "te", "b_L1.json", ["b2", "b1"])
    _write_tree(work, "te", "a_L1.json", ["a1", "a2"])
    got = evaluate.load_items(work, "te", frozen)
    assert [it["id"] for it in got] == ["a1", "a2", "b2", "b1"]


@pytest.mark.parametrize("tier", ["v", "tr"])
def test_loading_v_or_tr_needs_no_seal(unfrozen, tmp_path, tier):
    """Mutation: the seal applied to every tier (calibration and the grid read V before the freeze)."""
    from pokerlm.distill import evaluate

    work = tmp_path / "work"
    _write_tree(work, tier, "a_L1.json", ["x1"])
    assert [it["id"] for it in evaluate.load_items(work, tier, unfrozen)] == ["x1"]


def test_loading_an_unknown_tier_is_a_value_error(frozen, tmp_path):
    """Mutation: an unknown tier falling through to a directory read."""
    from pokerlm.distill import evaluate

    with pytest.raises(ValueError):
        evaluate.load_items(tmp_path, "test", frozen)


# ---------------------------------------------------------------------------------------------- the CLI


def test_evaluate_te_cli_refuses_without_the_freeze(unfrozen, tmp_path, monkeypatch, capsys):
    """Mutation: `evaluate --tier te` that does not call the seal guard (named in the pre-registration), or that
    validates its other options first. The refusal must be the seal's message, not an argument error."""
    from pokerlm.distill import generate as gen
    from pokerlm.distill.__main__ import main

    monkeypatch.setattr(gen, "repo_root", lambda: unfrozen)
    assert main(["evaluate", "--tier", "te", "--work", str(tmp_path / "w")]) == 2
    err = capsys.readouterr().err
    assert "refused" in err and "frozen.toml" in err and "T does not exist yet" in err
    assert not (unfrozen / "data" / "distill" / "t-reads.jsonl").exists()
