"""Judge J7 of the solver-distillation experiment: the seal of the test set T.

Written BEFORE the implementation: RED until `pokerlm.distill.guard` exists (each test imports it
inside its body). This is the sealing-guard test announced by the pre-registration (`[seal_guard]`):
T does not exist before `data/distill/frozen.toml`; `generate --tier te` and `evaluate --tier te`
REFUSE unless `frozen.toml` is tracked in `HEAD`, equals its `HEAD` version, and has
`calibration.toml` among its ancestors in the history.

Each case runs on a throw-away git repository (a temporary directory, `git -C <path>` everywhere, no
global configuration). The mutation each test must catch is named in its docstring (for
instance: the guard removed).

Interfaces chosen by this judge (the contract of phase 3, `guard` part):

* `SealRefused`, a `RuntimeError`;
* `require_frozen(repo)`: returns `None` when T may be read, raises `SealRefused` otherwise (also
  when `repo` is not a git repository: a seal that cannot be proved is a refusal);
* `require_for_tier(tier, repo)`: tier `"v"` and `"tr"` never need the seal, `"te"` calls
  `require_frozen`, any other tier is a `ValueError`.

Not pinned (left to the implementation, and reported): `frozen.toml` and `calibration.toml` added in
the SAME commit.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

FROZEN = "data/distill/frozen.toml"
CALIBRATION = "data/distill/calibration.toml"
ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "judge",
    "GIT_AUTHOR_EMAIL": "judge@example.invalid",
    "GIT_COMMITTER_NAME": "judge",
    "GIT_COMMITTER_EMAIL": "judge@example.invalid",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
}


def _guard():
    from pokerlm.distill import guard

    return guard


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), "-c", "commit.gpgsign=false", *args],
        env=ENV,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout


def _write(repo: Path, rel: str, text: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _commit(repo: Path, files: dict, message: str) -> None:
    for rel, text in files.items():
        _write(repo, rel, text)
    _git(repo, "add", *files)
    _git(repo, "commit", "-q", "-m", message)


@pytest.fixture()
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _commit(root, {"README.md": "seed\n"}, "init")
    return root


@pytest.fixture()
def sealed(repo):
    """calibration.toml committed first, grid output in between, frozen.toml committed after."""
    _commit(repo, {CALIBRATION: "kl_ref = 1.0\n"}, "calibration")
    _commit(repo, {"data/distill/grid.json": "{}\n"}, "grid")
    _commit(repo, {FROZEN: "layer = 3\n"}, "freeze")
    return repo


def test_j7_accepts_a_clean_frozen_file_whose_ancestor_is_the_calibration(sealed):
    """calibration -> grid -> frozen, all committed, nothing modified: T may be read. A guard that
    always refuses (or demands more than the pre-registration) fails here."""
    assert _guard().require_frozen(sealed) is None
    assert _guard().require_for_tier("te", sealed) is None


def test_j7_refuses_when_frozen_toml_does_not_exist(repo):
    """No `frozen.toml` anywhere (even with a committed calibration): refusal, and the message names
    the file. M9 (guard removed) lets the read through."""
    _commit(repo, {CALIBRATION: "kl_ref = 1.0\n"}, "calibration")
    g = _guard()
    with pytest.raises(g.SealRefused, match="frozen.toml"):
        g.require_frozen(repo)
    with pytest.raises(g.SealRefused):
        g.require_for_tier("te", repo)


def test_j7_refuses_an_untracked_frozen_file(repo):
    """`frozen.toml` exists in the working tree but is not in `HEAD` (untracked): refusal. A guard
    that tests the existence of the FILE instead of its presence in `HEAD` lets it through."""
    _commit(repo, {CALIBRATION: "kl_ref = 1.0\n"}, "calibration")
    _write(repo, FROZEN, "layer = 3\n")
    assert (repo / FROZEN).exists()
    with pytest.raises(_guard().SealRefused):
        _guard().require_frozen(repo)


def test_j7_refuses_a_staged_but_uncommitted_frozen_file(repo):
    """`git add` without commit: not in `HEAD`, refusal."""
    _commit(repo, {CALIBRATION: "kl_ref = 1.0\n"}, "calibration")
    _write(repo, FROZEN, "layer = 3\n")
    _git(repo, "add", FROZEN)
    with pytest.raises(_guard().SealRefused):
        _guard().require_frozen(repo)


def test_j7_refuses_a_frozen_file_modified_after_the_commit(sealed):
    """The working copy differs from `HEAD` (unstaged edit): refusal; the same edit staged:
    refusal; the original text written back: accepted again (the comparison is on the content).
    A guard that checks only that the file is tracked misses the edit."""
    g = _guard()
    original = (sealed / FROZEN).read_text(encoding="utf-8")
    _write(sealed, FROZEN, "layer = 4\n")
    with pytest.raises(g.SealRefused):
        g.require_frozen(sealed)
    _git(sealed, "add", FROZEN)
    with pytest.raises(g.SealRefused):
        g.require_frozen(sealed)
    _write(sealed, FROZEN, original)
    _git(sealed, "add", FROZEN)
    assert g.require_frozen(sealed) is None


def test_j7_refuses_when_the_calibration_is_not_an_ancestor_of_the_freeze(repo):
    """`frozen.toml` committed FIRST, `calibration.toml` committed afterwards (so it is in the tree
    at `HEAD` but not among the ancestors of the freeze): refusal. A guard that only checks that
    both files exist at `HEAD` accepts it."""
    _commit(repo, {FROZEN: "layer = 3\n"}, "freeze")
    _commit(repo, {CALIBRATION: "kl_ref = 1.0\n"}, "calibration, too late")
    assert (repo / CALIBRATION).exists() and (repo / FROZEN).exists()
    with pytest.raises(_guard().SealRefused):
        _guard().require_frozen(repo)


def test_j7_refuses_when_the_calibration_was_never_committed(repo):
    """A frozen file with no calibration in the history at all: refusal."""
    _commit(repo, {FROZEN: "layer = 3\n"}, "freeze")
    with pytest.raises(_guard().SealRefused):
        _guard().require_frozen(repo)


def test_j7_refuses_a_calibration_that_lives_on_another_branch(repo):
    """The calibration is committed on a side branch that the freeze does not descend from: refusal
    (an ancestor test, not a search through all the refs)."""
    _git(repo, "checkout", "-q", "-b", "side")
    _commit(repo, {CALIBRATION: "kl_ref = 1.0\n"}, "calibration on a side branch")
    _git(repo, "checkout", "-q", "main")
    _commit(repo, {FROZEN: "layer = 3\n"}, "freeze on main")
    with pytest.raises(_guard().SealRefused):
        _guard().require_frozen(repo)


def test_j7_a_directory_that_is_not_a_repository_is_a_refusal(tmp_path):
    """A seal that cannot be proved is refused: `SealRefused`, not a crash of `git`."""
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(_guard().SealRefused):
        _guard().require_frozen(plain)


def test_j7_only_the_test_tier_needs_the_seal(repo):
    """Tiers `v` and `tr` run without any `frozen.toml` (V is generated first, Tr after); `te` is
    refused on the same repository; an unknown tier is a `ValueError`, never a pass. A guard that
    seals every tier blocks the generation of V and Tr."""
    g = _guard()
    assert g.require_for_tier("v", repo) is None
    assert g.require_for_tier("tr", repo) is None
    with pytest.raises(g.SealRefused):
        g.require_for_tier("te", repo)
    with pytest.raises(ValueError):
        g.require_for_tier("test", repo)


def _remove_and_commit(repo: Path, rel: str, message: str) -> None:
    _git(repo, "rm", "-q", rel)
    _git(repo, "commit", "-q", "-m", message)


def test_j7_refuses_a_calibration_committed_in_the_freeze_commit_itself(repo):
    """`frozen.toml` and `calibration.toml` added in ONE commit: the calibration did not PRECEDE the
    freeze (strict ancestor, `[seal_guard]`: the order of operations is calibration, grid, frozen).
    Mutation M9g (a commit counts as its own ancestor) accepts it."""
    _commit(repo, {CALIBRATION: "kl_ref = 1.0\n", FROZEN: "layer = 3\n"}, "calibration and freeze together")
    with pytest.raises(_guard().SealRefused, match="calibration.toml"):
        _guard().require_frozen(repo)
    with pytest.raises(_guard().SealRefused):
        _guard().require_for_tier("te", repo)


def test_j7_refuses_a_frozen_file_deleted_in_head_and_recreated_untracked(sealed):
    """The freeze is committed, then removed by a later commit, then the same text is written back
    WITHOUT being committed: the working copy is identical to the original, the history still holds the
    commit that added it, but `HEAD` does not track it any more: refusal. Mutation M9b (existence of the
    file instead of its presence in `HEAD`) accepts it."""
    original = (sealed / FROZEN).read_text(encoding="utf-8")
    _remove_and_commit(sealed, FROZEN, "unfreeze")
    _write(sealed, FROZEN, original)
    assert (sealed / FROZEN).read_text(encoding="utf-8") == original
    with pytest.raises(_guard().SealRefused, match="frozen.toml"):
        _guard().require_frozen(sealed)


def test_j7_a_directory_that_is_not_a_repository_is_refused_for_that_reason(tmp_path):
    """The refusal outside a repository names the cause (`not a git repository`), not a missing
    `frozen.toml`: a user who runs it in the wrong directory is told so. Mutation M9k (the check
    removed, left to the next `git` call to fail) still refuses but blames `frozen.toml`."""
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(_guard().SealRefused, match="not a git repository"):
        _guard().require_frozen(plain)


def test_j7_the_freeze_is_the_latest_commit_that_added_frozen_toml(repo):
    """Semantics of the implementation, consistent with `[seal_guard]` (the file of `HEAD` must have
    the calibration among the ancestors of its own commit): `frozen.toml` committed, removed, the
    calibration committed, then `frozen.toml` committed again. The `frozen.toml` of `HEAD` comes from the
    LAST addition, which follows the calibration: accepted. Mutation M9l (the FIRST addition is the freeze)
    sees a freeze that precedes the calibration and refuses."""
    _commit(repo, {FROZEN: "layer = 3\n"}, "first freeze")
    _remove_and_commit(repo, FROZEN, "unfreeze")
    _commit(repo, {CALIBRATION: "kl_ref = 1.0\n"}, "calibration")
    _commit(repo, {FROZEN: "layer = 4\n"}, "second freeze")
    assert _guard().require_frozen(repo) is None


def test_j7_the_calibration_is_the_oldest_commit_that_added_calibration_toml(repo):
    """Semantics of the implementation: `calibration.toml` committed, removed, `frozen.toml` committed,
    then `calibration.toml` committed again. The calibration entered the history BEFORE the freeze (its
    oldest addition counts): accepted. Mutation M9n (the LATEST addition is the calibration) sees a
    calibration after the freeze and refuses."""
    _commit(repo, {CALIBRATION: "kl_ref = 1.0\n"}, "calibration")
    _remove_and_commit(repo, CALIBRATION, "drop the calibration")
    _commit(repo, {FROZEN: "layer = 3\n"}, "freeze")
    _commit(repo, {CALIBRATION: "kl_ref = 2.0\n"}, "calibration re-added after the freeze")
    assert _guard().require_frozen(repo) is None
