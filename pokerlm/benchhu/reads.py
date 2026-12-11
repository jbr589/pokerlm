"""`bench-reads.jsonl`: the append-only journal of the reads and of the versions compared (contracts BC2 and BC10).

One JSON object per line, `kind` in `follow`, `test`, `declassify`, `duel`. The state is always re-read from the
file: nothing is kept only in memory, so a fresh process refuses what the previous one refused.

- the reserved test is read ONCE per candidate and per active lot (`ReadRefused` on a second read);
- a change made after a read of the lot DECLASSIFIES it (`modify_after_read`): the lot is no longer a test, the spare
  lot takes over, and the declassification is a line of the journal;
- every duel between two versions leaves a `kind: duel` line (the registry of the versions compared).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import List, Optional, Sequence

from pokerlm.benchhu import inventory

KINDS = ("follow", "test", "declassify", "duel")
DUEL_ROLES = ("pilot", "follow", "test")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ReadRefused(RuntimeError):
    """A read of the reserved test that the protocol forbids."""


def _seeds_pair(seeds) -> List[int]:
    if not isinstance(seeds, (tuple, list)) or len(seeds) != 2:
        raise ValueError(f"seeds must be (first, last): {seeds!r}")
    first, last = seeds
    for value in (first, last):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"a seed must be an integer: {value!r}")
    if first > last:
        raise ValueError(f"seeds (first, last) are reversed: {seeds!r}")
    return [first, last]


def _inside(seeds: Sequence[int], allowed: range) -> bool:
    return all(s in allowed for s in seeds)


class ReadsLog:
    def __init__(self, path) -> None:
        self.path = Path(path)

    # ── file access ─────────────────────────────────────────────────────────
    def lines(self) -> List[dict]:
        if not self.path.is_file():
            return []
        out = []
        for number, raw in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except ValueError as exc:
                raise ValueError(f"{self.path}:{number}: not a JSON line ({exc})") from exc
            if not isinstance(row, dict) or row.get("kind") not in KINDS:
                raise ValueError(f"{self.path}:{number}: not a line of the registry of reads")
            out.append(row)
        return out

    def _append(self, row: dict) -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return row

    # ── lots ────────────────────────────────────────────────────────────────
    def active_lot(self, lot: str = "test") -> str:
        if lot != "test":
            raise ValueError(f"only the 'test' lot has a spare: {lot!r}")
        declassified = [row for row in self.lines() if row["kind"] == "declassify"]
        return "spare" if declassified else "test"

    def has_test_read(self, candidate: str, lot: Optional[str] = None) -> bool:
        lot = lot or self.active_lot("test")
        return any(
            r["kind"] == "test" and r["candidate"] == candidate and r.get("lot") == lot and r.get("part") != "extension"
            for r in self.lines()
        )

    # ── reads ───────────────────────────────────────────────────────────────
    def record_follow_read(self, candidate: str, *, seeds, n: int, date: str) -> dict:
        return self._append({
            "kind": "follow", "candidate": candidate, "seeds": _seeds_pair(seeds), "n": int(n), "date": date,
        })

    def record_test_read(self, candidate: str, *, seeds, n: int, date: str) -> dict:
        """One read of the reserved (or spare) lot per candidate, all its cells."""
        lot = self.active_lot("test")
        pair = _seeds_pair(seeds)
        allowed = inventory.ROLE_RANGES["test"] if lot == "test" else inventory.SPARE_RANGE
        if not _inside(pair, allowed):
            raise ReadRefused(f"seeds {pair} are outside the active lot {lot!r} ({allowed.start}-{allowed.stop - 1})")
        if self.has_test_read(candidate, lot):
            raise ReadRefused(f"candidate {candidate!r} has already read the lot {lot!r}: one read per candidate")
        return self._append({"kind": "test", "candidate": candidate, "lot": lot, "seeds": pair, "n": int(n), "date": date})

    def record_test_extension(self, candidate: str, *, seeds, n: int, date: str) -> dict:
        """The extended primary cells of the SAME read (BC4): needs the main read, and happens once."""
        lot = self.active_lot("test")
        pair = _seeds_pair(seeds)
        if not _inside(pair, inventory.TEST_EXT_RANGE):
            raise ReadRefused(f"extension seeds {pair} are outside the extension range")
        if not self.has_test_read(candidate, lot):
            raise ReadRefused(f"candidate {candidate!r} has no read of the lot {lot!r}: the extension belongs to it")
        if any(r["kind"] == "test" and r["candidate"] == candidate and r.get("lot") == lot and r.get("part") == "extension"
               for r in self.lines()):
            raise ReadRefused(f"candidate {candidate!r} has already read the extension of the lot {lot!r}")
        return self._append({
            "kind": "test", "part": "extension", "candidate": candidate, "lot": lot, "seeds": pair, "n": int(n),
            "date": date,
        })

    def modify_after_read(self, lot: str, *, note: str) -> str:
        """Declassifies the active test lot when it has been read; returns the active lot afterwards."""
        active = self.active_lot(lot)
        if not any(r["kind"] == "test" and r.get("lot") == active for r in self.lines()):
            return active
        if active == "spare":
            raise ReadRefused("the spare lot has been read as well: there is no lot left to take over")
        self._append({"kind": "declassify", "lot": active, "note": note})
        return "spare"

    # ── registry of the versions compared ───────────────────────────────────
    def record_duel(
        self, sha256_a: str, sha256_b: str, *, temperature_a: float, temperature_b: float, offset_a: int,
        offset_b: int, seeds, n: int, role: str, date: str,
    ) -> dict:
        for digest in (sha256_a, sha256_b):
            if not isinstance(digest, str) or not _SHA256.match(digest):
                raise ValueError(f"not a SHA-256 (64 lowercase hex characters): {digest!r}")
        if role not in DUEL_ROLES:
            raise ValueError(f"unknown role: {role!r} (expected among {list(DUEL_ROLES)})")
        return self._append({
            "kind": "duel", "sha256_a": sha256_a, "sha256_b": sha256_b, "temperature_a": temperature_a,
            "temperature_b": temperature_b, "offset_a": int(offset_a), "offset_b": int(offset_b),
            "seeds": _seeds_pair(seeds), "n": int(n), "role": role, "date": date,
        })

    def versions(self) -> List[dict]:
        return [row for row in self.lines() if row["kind"] == "duel"]


__all__ = ["DUEL_ROLES", "KINDS", "ReadRefused", "ReadsLog"]
