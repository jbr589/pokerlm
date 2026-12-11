"""Seed inventory, role guard, seal of the reserved test, and the schema of the audit of the sources.

Contract BC2: the benchmark owns seed ranges that no committed journal and no earlier campaign has spent. A run names
a role (`pilot`, `follow`, `test`) and the guard refuses any seed outside the range of that role. The `test` role
also requires the seal: the local tag `bench-hu-v1` must exist and its commit must be `HEAD` or one of its
ancestors; anything git cannot read is no seal (the guard fails closed).

Contract BC9: `validate_sources_audit` checks the audit of the external sources. Its `decision` is a closed
vocabulary: a value outside it is never cast silently, it falls back to `to-clarify` and a WARN is raised. No
external sample may enter the document: unknown keys are refused, quotes are capped at three lines, a sample at 5 MB
and the whole transfer at 100 MB.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from subprocess import SubprocessError, run as run_command
from typing import Iterable, List, Mapping, Optional, Sequence

#: Role -> allowed seeds (`range`, upper bound excluded). Inclusive bounds in the contract.
ROLE_RANGES = {
    "pilot": range(70000, 71000),
    "follow": range(71000, 80000),
    "test": range(160000, 170000),
}
#: The spare lot that takes over when the reserved test is declassified.
SPARE_RANGE = range(170000, 180000)
#: Extension of the primary cells of the final candidates only (BC4).
FOLLOW_EXT_RANGE = range(200000, 330000)
TEST_EXT_RANGE = range(400000, 530000)

BENCH_BOOT = 20270106
BENCH_HASH = 20270107
BENCH_DRAW = 20270108

SEAL_TAG = "bench-hu-v1"
PROTOCOL_TAG = "bench-hu-protocol"

#: Ranges already spent by the data of the repository and the earlier campaigns (inclusive bounds).
SPENT_RANGES = {
    "data": (1, 3249),
    "rule-bots": (20000, 21999),
    "duel": (40000, 41999),
    "exploit-dev": (50000, 51999),
    "weight-edit": (60000, 61999),
    "exploit-measure": (100000, 119999),
    "exploit-safety": (130000, 149999),
    "constants": (20270101, 20270105),
}


class GuardError(ValueError):
    """A run that the partition of the seeds forbids."""


class SealError(GuardError):
    """The reserved test is not sealed by the tag `bench-hu-v1`."""


def _git(repo_root: Path, *args: str) -> str:
    try:
        done = run_command(
            ["git", "-C", str(repo_root), *args], capture_output=True, text=True, check=False, timeout=60
        )
    except (OSError, SubprocessError) as exc:
        raise SealError(f"git cannot be run: {exc}") from exc
    if done.returncode != 0:
        raise SealError(f"`git {' '.join(args)}` failed: {done.stderr.strip() or done.returncode}")
    return done.stdout.strip()


def require_seal(repo_root) -> str:
    """The commit of the tag `bench-hu-v1` (peeled), once it is `HEAD` or an ancestor of `HEAD`; `SealError`
    otherwise (no tag, a tag on another line of history, a repository git cannot read)."""
    root = Path(repo_root)
    try:
        commit = _git(root, "rev-parse", "--verify", "--quiet", f"refs/tags/{SEAL_TAG}^{{commit}}")
    except SealError as exc:
        raise SealError(f"the tag {SEAL_TAG} cannot be read: the benchmark is not frozen ({exc})") from exc
    if not commit:
        raise SealError(f"the tag {SEAL_TAG} cannot be read: the benchmark is not frozen")
    try:
        _git(root, "merge-base", "--is-ancestor", commit, "HEAD")
    except SealError as exc:
        raise SealError(f"the tag {SEAL_TAG} ({commit[:12]}) is not an ancestor of HEAD: it seals another tree") from exc
    return commit


def allowed_range(role: str, *, extended: bool = False, spare: bool = False) -> range:
    """The seeds `role` may play, with the extension or the spare lot when asked for."""
    if not isinstance(role, str) or role not in ROLE_RANGES:
        raise GuardError(f"unknown role: {role!r} (expected among {sorted(ROLE_RANGES)})")
    if extended and spare:
        raise GuardError("the extension of the primary cells and the spare lot are exclusive")
    if extended:
        if role == "pilot":
            raise GuardError("role 'pilot' has no extension range")
        return FOLLOW_EXT_RANGE if role == "follow" else TEST_EXT_RANGE
    if spare:
        if role != "test":
            raise GuardError(f"role {role!r} has no spare lot (only 'test' has)")
        return SPARE_RANGE
    return ROLE_RANGES[role]


def check_run(role: str, *, seeds: Iterable[int], repo_root, extended: bool = False, spare: bool = False) -> None:
    """Refuses a run: unknown role, no seed, a seed that is not an integer or outside the range of the role, and
    (role `test`) a missing seal. `follow` and `pilot` run before the freeze and need no seal."""
    allowed = allowed_range(role, extended=extended, spare=spare)
    seeds = list(seeds)
    if not seeds:
        raise GuardError(f"role {role!r}: no seed")
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed not in allowed:
            raise GuardError(f"role {role!r}: seed {seed!r} is outside {allowed.start}-{allowed.stop - 1}")
    if role == "test":
        require_seal(repo_root)


# ── audit of the sources (BC9) ───────────────────────────────────────────────

DECISIONS = ("integrate", "reserve-for-test", "duplicate", "to-clarify")
FALLBACK_DECISION = "to-clarify"
MAX_TRANSFER_MB = 100.0
MAX_SAMPLE_MB = 5.0
MAX_QUOTES = 3
REQUIRED_KEYS = ("id", "license_version", "revision", "decision")
OPTIONAL_KEYS = (
    "provenance", "duplicate_of", "separation_unit", "f1", "notes", "quotes", "sample_mb", "used_for_tuning",
)


class SchemaError(ValueError):
    """An audit of sources that breaks the schema (missing field, smuggled content, over a cap)."""


@dataclass
class AuditCheck:
    sources: List[dict] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _number(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        raise SchemaError(f"{what} is not a number: {value!r}")
    return float(value)


def validate_sources_audit(doc: Mapping) -> AuditCheck:
    """The cleaned entries and the WARNs of `doc = {"sources": [...], "transfer_mb": x}`. The input is never
    modified. A decision outside `DECISIONS` becomes `to-clarify` with a WARN naming the value and the source."""
    if not isinstance(doc, Mapping) or not isinstance(doc.get("sources"), list):
        raise SchemaError("the audit is an object with a `sources` list")
    extra = set(doc) - {"sources", "transfer_mb"}
    if extra:
        raise SchemaError(f"unknown key(s) in the audit: {sorted(extra)}")
    transfer = _number(doc.get("transfer_mb", 0.0), "transfer_mb")
    if transfer > MAX_TRANSFER_MB:
        raise SchemaError(f"transfer_mb {transfer} is above the {MAX_TRANSFER_MB} MB cap")
    out = AuditCheck()
    seen = set()
    for raw in doc["sources"]:
        if not isinstance(raw, Mapping):
            raise SchemaError(f"a source is not an object: {raw!r}")
        entry = copy.deepcopy(dict(raw))
        for key in REQUIRED_KEYS:
            value = entry.get(key)
            if not isinstance(value, str) or not value.strip():
                raise SchemaError(f"source {entry.get('id')!r}: required field {key!r} is missing or empty")
        unknown = set(entry) - set(REQUIRED_KEYS) - set(OPTIONAL_KEYS)
        if unknown:
            raise SchemaError(f"source {entry['id']!r}: unknown key(s) {sorted(unknown)} (no external content here)")
        if entry["id"] in seen:
            raise SchemaError(f"source {entry['id']!r} appears twice")
        seen.add(entry["id"])
        quotes = entry.get("quotes", [])
        if not isinstance(quotes, list) or len(quotes) > MAX_QUOTES or not all(isinstance(q, str) for q in quotes):
            raise SchemaError(f"source {entry['id']!r}: `quotes` is at most {MAX_QUOTES} lines of text")
        if "sample_mb" in entry and _number(entry["sample_mb"], "sample_mb") > MAX_SAMPLE_MB:
            raise SchemaError(f"source {entry['id']!r}: sample_mb {entry['sample_mb']} is above {MAX_SAMPLE_MB} MB")
        tuning = entry.get("used_for_tuning", False)
        if not isinstance(tuning, bool):
            raise SchemaError(f"source {entry['id']!r}: used_for_tuning must be a boolean")
        if entry["decision"] not in DECISIONS:
            out.warnings.append(
                f"WARN sources-audit: source {entry['id']!r}: decision {entry['decision']!r} is outside the closed "
                f"vocabulary {list(DECISIONS)}; it falls back to {FALLBACK_DECISION!r}"
            )
            entry["decision"] = FALLBACK_DECISION
        if entry["decision"] == "reserve-for-test" and tuning:
            raise SchemaError(f"source {entry['id']!r} is reserved for the test and cannot be used for tuning")
        out.sources.append(entry)
    return out


# ── the statuses of the ranges (`inventory.json`) ────────────────────────────

STATUSES = ("tuning", "consulted", "reserved", "virgin")


def build_inventory() -> dict:
    """The status of every range and lot, with the file that sources each line. Pure, deterministic."""
    def row(low: int, high: int, status: str, source: str) -> dict:
        return {"first": low, "last": high, "status": status, "source": source}

    return {
        "version": 1,
        "ranges": {
            "pilot": row(70000, 70999, "tuning", "data/bench-hu-v1/protocol.toml [seeds]"),
            "follow": row(71000, 79999, "tuning", "data/bench-hu-v1/protocol.toml [seeds]"),
            "test": row(160000, 169999, "reserved", "data/bench-hu-v1/protocol.toml [seeds]"),
            "spare": row(170000, 179999, "virgin", "data/bench-hu-v1/protocol.toml [seeds]"),
            "follow-ext": row(200000, 329999, "virgin", "data/bench-hu-v1/protocol.toml [seeds]"),
            "test-ext": row(400000, 529999, "virgin", "data/bench-hu-v1/protocol.toml [seeds]"),
            "data": row(1, 3249, "consulted", "data/claude-bench, data/claude-bench-x (committed journals)"),
            "rule-bots": row(20000, 21999, "consulted", "data/rule-bots"),
            "duel": row(40000, 41999, "consulted", "duel seeds of the weight-edit campaign (no committed journal)"),
            "exploit-dev": row(50000, 51999, "consulted", "dev seeds of the exploit campaign (no committed journal)"),
            "weight-edit": row(60000, 61999, "consulted", "weight-edit campaign (no committed journal)"),
            "exploit-measure": row(100000, 119999, "consulted", "data/exploit/measure"),
            "exploit-safety": row(130000, 149999, "consulted", "data/exploit/safety"),
        },
        "constants": {
            "BENCH_BOOT": BENCH_BOOT, "BENCH_HASH": BENCH_HASH, "BENCH_DRAW": BENCH_DRAW,
            "status": "virgin", "source": "pokerlm/benchhu/inventory.py",
        },
    }


def new_ranges() -> dict:
    """Role / lot -> inclusive `(first, last)` of the ranges the benchmark owns."""
    out = {role: (r.start, r.stop - 1) for role, r in ROLE_RANGES.items()}
    out["spare"] = (SPARE_RANGE.start, SPARE_RANGE.stop - 1)
    out["follow-ext"] = (FOLLOW_EXT_RANGE.start, FOLLOW_EXT_RANGE.stop - 1)
    out["test-ext"] = (TEST_EXT_RANGE.start, TEST_EXT_RANGE.stop - 1)
    return out


__all__ = [
    "BENCH_BOOT", "BENCH_DRAW", "BENCH_HASH", "DECISIONS", "FOLLOW_EXT_RANGE", "GuardError", "PROTOCOL_TAG",
    "ROLE_RANGES", "SEAL_TAG", "SPARE_RANGE", "SPENT_RANGES", "SchemaError", "SealError", "TEST_EXT_RANGE",
    "allowed_range", "build_inventory", "check_run", "new_ranges", "require_seal", "validate_sources_audit",
]
