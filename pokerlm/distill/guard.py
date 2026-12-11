"""The seal of the test set T.

T does not exist before `data/distill/frozen.toml`: `generate --tier te` and `evaluate --tier te` refuse
unless that file is tracked in `HEAD`, equals its `HEAD` version, and was committed after
`data/distill/calibration.toml` had entered the history of its own commit.

Semantics chosen where the pre-registration is silent: the "freeze" is the most recent commit of the
history of `HEAD` that ADDED `frozen.toml`; the calibration is the oldest commit of that history that
ADDED `calibration.toml`, and it must be a STRICT ancestor of the freeze (both files added in the same
commit are refused: the calibration did not precede the freeze). A commit on a side branch is not an
ancestor of the freeze.
"""

from __future__ import annotations

from subprocess import CompletedProcess, run as _run_process
from pathlib import Path

FROZEN = "data/distill/frozen.toml"
CALIBRATION = "data/distill/calibration.toml"


class SealRefused(RuntimeError):
    """T may not be read: the seal cannot be proved."""


def _git(repo, *args: str) -> CompletedProcess:
    try:
        return _run_process(["git", "-C", str(Path(repo)), *args], capture_output=True, text=True, check=False)
    except OSError as exc:
        raise SealRefused(f"git cannot be run on {repo}: {exc}") from exc


def _ok(repo, *args: str) -> bool:
    return _git(repo, *args).returncode == 0


def require_frozen(repo) -> None:
    """Returns `None` when T may be read, raises `SealRefused` otherwise (also outside a repository)."""
    if not _ok(repo, "rev-parse", "--git-dir"):
        raise SealRefused(f"{repo} is not a git repository: the seal of T cannot be proved")
    if not _ok(repo, "cat-file", "-e", f"HEAD:{FROZEN}"):
        raise SealRefused(f"{FROZEN} is not tracked in HEAD: T does not exist yet")
    if not _ok(repo, "diff", "--quiet", "HEAD", "--", FROZEN):
        raise SealRefused(f"{FROZEN} differs from its HEAD version: commit the freeze before reading T")
    freeze = _git(repo, "log", "-1", "--diff-filter=A", "--format=%H", "HEAD", "--", FROZEN).stdout.strip()
    if not freeze:
        raise SealRefused(f"the commit that added {FROZEN} cannot be found in the history of HEAD")
    adds = _git(repo, "log", "--reverse", "--diff-filter=A", "--format=%H", "HEAD", "--", CALIBRATION).stdout.split()
    if not adds:
        raise SealRefused(f"{CALIBRATION} was never committed in the history of HEAD")
    calibration = adds[0]
    if calibration == freeze or not _ok(repo, "merge-base", "--is-ancestor", calibration, freeze):
        raise SealRefused(f"{CALIBRATION} is not among the ancestors of the commit that froze {FROZEN}")


def require_for_tier(tier: str, repo) -> None:
    """`v` and `tr` never need the seal; `te` calls `require_frozen`; anything else is a `ValueError`."""
    if tier in ("v", "tr"):
        return None
    if tier == "te":
        return require_frozen(repo)
    raise ValueError(f"unknown tier {tier!r} (expected 'v', 'tr' or 'te')")
