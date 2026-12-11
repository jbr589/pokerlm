"""Judge BJ1 (seed inventory, role guard, seal of the reserved test) of `pokerlm.benchhu.inventory`.

Phase 1 of the plan `plan-pokerlm-banc-hu-v1` writes these judges BEFORE the implementation: they are red
because `pokerlm.benchhu` does not exist yet. The values are literal (contract BC2); none is derived from a
constant of the code under test.

API pinned by these judges (module `pokerlm.benchhu.inventory`):

- `ROLE_RANGES`: role -> `range` (inclusive bounds in the contract): `pilot` 70000-70999, `follow`
  71000-79999, `test` 160000-169999; `SPARE_RANGE` 170000-179999 (the spare lot); `FOLLOW_EXT_RANGE`
  200000-329999 and `TEST_EXT_RANGE` 400000-529999 (primary cells of the final candidates only);
- `BENCH_BOOT == 20270106`, `BENCH_HASH == 20270107`, `BENCH_DRAW == 20270108`;
- `SEAL_TAG == "bench-hu-v1"`; `GuardError(ValueError)`, `SealError(GuardError)`;
- `require_seal(repo_root)`: the local tag `SEAL_TAG` exists and its commit is an ancestor of (or is) `HEAD`;
  anything git cannot read is no seal (fails closed);
- `check_run(role, *, seeds, repo_root, extended=False, spare=False)`: unknown role or empty `seeds` or a seed
  outside the allowed range -> `GuardError`; `extended=True` swaps the range of `follow` / `test` for the
  extension range; `spare=True` swaps the range of `test` for `SPARE_RANGE`; `follow` and `pilot` need no seal,
  `test` requires it (`SealError`).

The seal is judged on throw-away git repositories in `tmp_path`.
"""

from __future__ import annotations

import itertools
import os
import re
import subprocess
from pathlib import Path

import pytest

from pokerlm.benchhu import inventory
from pokerlm.benchhu.inventory import GuardError, SealError, check_run, require_seal

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Inclusive bounds, written here from the contract (BC2).
NEW = {
    "pilot": (70000, 70999),
    "follow": (71000, 79999),
    "test": (160000, 169999),
    "spare": (170000, 179999),
    "follow-ext": (200000, 329999),
    "test-ext": (400000, 529999),
}
#: Ranges and constants already spent by the data of the repository and the earlier campaigns.
OLD = {
    "data": (1, 3249),
    "rule-bots": (20000, 21999),
    "duel": (40000, 41999),
    "exploit-dev": (50000, 51999),
    "weight-edit": (60000, 61999),
    "exploit-measure": (100000, 119999),
    "exploit-safety": (130000, 149999),
    "constants": (20270101, 20270108),
}

GIT = ["git", "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
GIT_ENV = {"GIT_AUTHOR_NAME": "judge", "GIT_AUTHOR_EMAIL": "judge@localhost",
           "GIT_COMMITTER_NAME": "judge", "GIT_COMMITTER_EMAIL": "judge@localhost"}


def git(repo: Path, *args: str) -> str:
    done = subprocess.run([*GIT, "-C", str(repo), *args], check=True, capture_output=True, text=True,
                          env={**os.environ, **GIT_ENV})
    return done.stdout.strip()


def make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True, text=True)
    (repo / "README.md").write_text("judge repo\n", encoding="utf-8")
    git(repo, "add", "README.md")
    git(repo, "commit", "-q", "-m", "root")
    return repo


def commit(repo: Path, name: str) -> str:
    (repo / name).write_text(name + "\n", encoding="utf-8")
    git(repo, "add", name)
    git(repo, "commit", "-q", "-m", name)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture()
def sealed(tmp_path) -> Path:
    repo = make_repo(tmp_path)
    git(repo, "tag", "-a", "bench-hu-v1", "-m", "freeze")
    commit(repo, "later.txt")
    return repo


@pytest.fixture()
def unsealed(tmp_path) -> Path:
    return make_repo(tmp_path)


# ══════════════════════════════════════════════════════════════════════════
# BJ1 - the inventory of the ranges
# ══════════════════════════════════════════════════════════════════════════


def test_bj1_ranges_match_the_contract_literally():
    """BJ1. Mutation caught: a bound shifted by one, a range swapped with another, the extension ranges of the
    primary cells moved or dropped."""
    assert {r: (v.start, v.stop - 1) for r, v in inventory.ROLE_RANGES.items()} == {
        "pilot": NEW["pilot"], "follow": NEW["follow"], "test": NEW["test"],
    }
    assert (inventory.SPARE_RANGE.start, inventory.SPARE_RANGE.stop - 1) == NEW["spare"]
    assert (inventory.FOLLOW_EXT_RANGE.start, inventory.FOLLOW_EXT_RANGE.stop - 1) == NEW["follow-ext"]
    assert (inventory.TEST_EXT_RANGE.start, inventory.TEST_EXT_RANGE.stop - 1) == NEW["test-ext"]


def test_bj1_new_ranges_are_pairwise_disjoint_and_disjoint_from_the_spent_ones():
    """BJ1. Mutation caught: a new range that overlaps another new range (the follow-up seeds reused by the
    test) or a range already spent by a previous campaign (1-3249, 20000-21999, 40000-41999, 50000-51999,
    60000-61999, 100000-119999, 130000-149999, 20270101-20270108)."""
    everything = list(NEW.items()) + list(OLD.items())
    for (name_a, (lo_a, hi_a)), (name_b, (lo_b, hi_b)) in itertools.combinations(everything, 2):
        if name_a in OLD and name_b in OLD:
            continue
        assert hi_a < lo_b or hi_b < lo_a, f"{name_a} overlaps {name_b}"


def test_bj1_constants_are_the_three_new_literals_and_are_new():
    """BJ1. Mutation caught: a constant equal to an existing one (a stream shared with an earlier campaign), two
    constants equal to each other, or a constant that already appears elsewhere in the package."""
    assert (inventory.BENCH_BOOT, inventory.BENCH_HASH, inventory.BENCH_DRAW) == (20270106, 20270107, 20270108)
    assert len({inventory.BENCH_BOOT, inventory.BENCH_HASH, inventory.BENCH_DRAW}) == 3
    elsewhere = []
    for path in sorted((REPO_ROOT / "pokerlm").rglob("*.py")):
        if path.relative_to(REPO_ROOT / "pokerlm").parts[0] == "benchhu":
            continue
        text = path.read_text(encoding="utf-8")
        elsewhere += [(path.name, n) for n in ("20270106", "20270107", "20270108") if n in text]
    assert elsewhere == []


def _data_seeds():
    data = REPO_ROOT / "data"
    if not data.is_dir():
        pytest.skip("data/ is absent from this checkout: the seeds of the committed journals cannot be read")
    seeds, files = set(), 0
    pattern = re.compile(r'"seed":\s*(\d+)')
    for path in sorted(data.rglob("*.jsonl")):
        if path.relative_to(data).parts[0] == "bench-hu-v1":
            continue
        files += 1
        seeds.update(int(m) for m in pattern.findall(path.read_text(encoding="utf-8")))
    if files == 0:
        pytest.skip("no committed journal under data/: nothing to partition against")
    return seeds


def test_bj1_no_new_range_touches_a_seed_of_the_committed_journals():
    """BJ1. Mutation caught: a new range that overlaps seeds already spent by a committed journal. The journals of
    `data/bench-hu-v1/**` are excluded: they legitimately hold the new ranges."""
    seeds = _data_seeds()
    assert seeds, "the committed journals carry no seed: the scan would be vacuous"
    for name, (low, high) in NEW.items():
        offenders = sorted(s for s in seeds if low <= s <= high)
        assert not offenders, f"{name}: committed seeds inside {low}-{high}: {offenders[:5]}"


# ══════════════════════════════════════════════════════════════════════════
# BJ1 - the role guard
# ══════════════════════════════════════════════════════════════════════════


def test_bj1_each_role_accepts_exactly_its_range(sealed):
    """BJ1. Mutation caught: an off-by-one at either end of a role, a role that accepts the range of another,
    a smoke seed of the pilot (the 20-pair control (a) is 70000-70019) refused."""
    check_run("pilot", seeds=[70000, 70019, 70999], repo_root=sealed)
    check_run("follow", seeds=[71000, 75000, 79999], repo_root=sealed)
    check_run("test", seeds=[160000, 169999], repo_root=sealed)
    for bad in (69999, 71000, 20000, 160000, 0):
        with pytest.raises(GuardError):
            check_run("pilot", seeds=[70000, bad], repo_root=sealed)
    for bad in (70999, 80000, 160000, 200000):
        with pytest.raises(GuardError):
            check_run("follow", seeds=[71000, bad], repo_root=sealed)
    for bad in (159999, 170000, 71000, 400000):
        with pytest.raises(GuardError):
            check_run("test", seeds=[160000, bad], repo_root=sealed)


def test_bj1_extension_ranges_open_only_with_the_extended_flag(sealed):
    """BJ1. Mutation caught: the extension of the primary cells (200000-329999 follow, 400000-529999 test) open
    by default, or refused when asked for; the spare lot reachable without `spare=True`."""
    check_run("follow", seeds=[200000, 329999], repo_root=sealed, extended=True)
    check_run("test", seeds=[400000, 529999], repo_root=sealed, extended=True)
    check_run("test", seeds=[170000, 179999], repo_root=sealed, spare=True)
    for bad in (199999, 330000, 71000):
        with pytest.raises(GuardError):
            check_run("follow", seeds=[200000, bad], repo_root=sealed, extended=True)
    for bad in (399999, 530000, 160000):
        with pytest.raises(GuardError):
            check_run("test", seeds=[400000, bad], repo_root=sealed, extended=True)
    with pytest.raises(GuardError):
        check_run("follow", seeds=[200000], repo_root=sealed)
    with pytest.raises(GuardError):
        check_run("test", seeds=[400000], repo_root=sealed)
    with pytest.raises(GuardError):
        check_run("test", seeds=[170000], repo_root=sealed)
    with pytest.raises(GuardError):
        check_run("test", seeds=[160000], repo_root=sealed, spare=True)


def test_bj1_unknown_role_and_degenerate_seeds_are_refused(sealed):
    """BJ1. Mutation caught: an unknown role treated as `pilot`; an empty seed list (a run that plays nothing and
    passes); a boolean, a float or a string accepted as a seed."""
    for role in ("dev", "Pilot", "", "measure", "spare"):
        with pytest.raises(GuardError):
            check_run(role, seeds=[70000], repo_root=sealed)
    with pytest.raises(GuardError):
        check_run("pilot", seeds=[], repo_root=sealed)
    for bad in (True, 70000.0, "70000"):
        with pytest.raises(GuardError):
            check_run("pilot", seeds=[bad], repo_root=sealed)


# ══════════════════════════════════════════════════════════════════════════
# BJ1 - the seal of the reserved test
# ══════════════════════════════════════════════════════════════════════════


def test_bj1_test_role_requires_the_seal_other_roles_do_not(unsealed):
    """BJ1. Mutation caught: a `test` run that goes through without the tag `bench-hu-v1` (the reserved test
    read before the freeze); a seal required of the pilot or the follow-up (they run before it)."""
    check_run("pilot", seeds=[70000], repo_root=unsealed)
    check_run("follow", seeds=[71000], repo_root=unsealed)
    with pytest.raises(SealError):
        check_run("test", seeds=[160000], repo_root=unsealed)
    with pytest.raises(SealError):
        require_seal(unsealed)
    assert issubclass(SealError, GuardError)


def test_bj1_a_tag_that_is_an_ancestor_of_head_is_a_seal(sealed):
    """BJ1. Mutation caught: a seal that refuses a correct repository (the guard would be unusable); the tag on
    `HEAD` itself is also a seal."""
    require_seal(sealed)
    check_run("test", seeds=[160000, 169999], repo_root=sealed)
    git(sealed, "tag", "-d", "bench-hu-v1")
    git(sealed, "tag", "-a", "bench-hu-v1", "-m", "freeze at head")
    require_seal(sealed)


def test_bj1_a_tag_that_is_not_an_ancestor_of_head_is_no_seal(unsealed):
    """BJ1. Mutation caught: the check on the existence of the tag only (a tag on another branch would seal a
    tree that was never frozen)."""
    repo = unsealed
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "-b", "other")
    commit(repo, "other.txt")
    git(repo, "tag", "-a", "bench-hu-v1", "-m", "freeze elsewhere")
    git(repo, "checkout", "-q", "--detach", base)
    commit(repo, "main-line.txt")
    with pytest.raises(SealError):
        require_seal(repo)


def test_bj1_a_lightweight_tag_is_a_seal_and_a_deleted_tag_is_not(unsealed):
    """BJ1. Mutation caught: a lightweight tag refused, an annotated tag compared by the tag object instead of the
    commit it peels to, a seal remembered after the tag is gone."""
    repo = unsealed
    git(repo, "tag", "bench-hu-v1")
    require_seal(repo)
    git(repo, "tag", "-d", "bench-hu-v1")
    with pytest.raises(SealError):
        require_seal(repo)


def test_bj1_the_seal_fails_closed_outside_a_repository(tmp_path):
    """BJ1. Mutation caught: a directory git cannot read taken for 'nothing to check' (fail-open)."""
    plain = tmp_path / "not-a-repo"
    plain.mkdir()
    with pytest.raises(SealError):
        require_seal(plain)
    with pytest.raises(SealError):
        check_run("test", seeds=[160000], repo_root=plain)
