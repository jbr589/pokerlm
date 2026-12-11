"""AMENDMENT-4: `frozen.toml` carries the commit the tag `bench-hu-v1` points at, read with git.

* `campaign.bench_tag_commit(repo)` returns the 40-hex commit of the tag (an annotated tag resolves to its commit,
  not to the tag object) and raises `RuntimeError` when the tag is missing, so that no freeze can omit the bench.
"""

from __future__ import annotations

import os
import subprocess

import pytest

ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "judge",
    "GIT_AUTHOR_EMAIL": "judge@localhost",
    "GIT_COMMITTER_NAME": "judge",
    "GIT_COMMITTER_EMAIL": "judge@localhost",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
}


def _git(repo, *args):
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=ENV, check=True)
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "first")
    return tmp_path


def test_the_lightweight_tag_gives_its_commit(repo):
    from pokerlm.distill import campaign

    _git(repo, "tag", "bench-hu-v1")
    assert campaign.bench_tag_commit(repo) == _git(repo, "rev-parse", "HEAD")


def test_an_annotated_tag_gives_the_commit_not_the_tag_object(repo):
    from pokerlm.distill import campaign

    _git(repo, "tag", "-a", "bench-hu-v1", "-m", "bench")
    sha = campaign.bench_tag_commit(repo)
    assert sha == _git(repo, "rev-parse", "HEAD")
    assert sha != _git(repo, "rev-parse", "bench-hu-v1")


def test_a_missing_tag_is_an_error_not_an_empty_value(repo):
    from pokerlm.distill import campaign

    with pytest.raises(RuntimeError, match="bench-hu-v1"):
        campaign.bench_tag_commit(repo)
