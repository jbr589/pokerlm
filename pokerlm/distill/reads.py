"""Journal of the reads of the sealed test set T (`data/distill/t-reads.jsonl`).

A read happens only behind the seal (`guard.require_frozen`); an `exploratory` read also needs `decision.json`
committed and unmodified; a `verdict` read of a given (tier, seed) happens once. A refusal never calls the
reader and never writes; a failing reader leaves no line.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

from . import guard

JOURNAL = "data/distill/t-reads.jsonl"
PREREG = "data/distill/preregistration.toml"
DECISION = "data/distill/decision.json"
LABELS = ("verdict", "exploratory")


class ReadRefused(RuntimeError):
    """A read of T that the rules forbid."""


def _sha(repo: Path, rel: str) -> str:
    return hashlib.sha256((repo / rel).read_bytes()).hexdigest()


def _lines(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_t(repo, *, tier: int, seed: int, label: str, command: str, manifest_sha256: str, reader: Callable):
    if label not in LABELS:
        raise ValueError(f"unknown label {label!r} (expected one of {LABELS})")
    repo = Path(repo)
    guard.require_frozen(repo)
    if label == "exploratory":
        if not guard._ok(repo, "cat-file", "-e", f"HEAD:{DECISION}") or not guard._ok(repo, "diff", "--quiet", "HEAD", "--", DECISION):
            raise ReadRefused(f"exploratory reads need {DECISION} committed and unmodified: the verdict comes first")
    journal = repo / JOURNAL
    if label == "verdict" and any(r["label"] == "verdict" and r["tier"] == tier and r["seed"] == seed for r in _lines(journal)):
        raise ReadRefused(f"T was already read as a verdict for tier {tier}, seed {seed}: one read per tier and seed")
    value = reader()
    row = {"tier": tier, "seed": seed, "frozen_sha256": _sha(repo, guard.FROZEN), "prereg_sha256": _sha(repo, PREREG),
           "manifest_sha256": manifest_sha256, "command": command, "label": label}
    journal.parent.mkdir(parents=True, exist_ok=True)
    with journal.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
    return value
