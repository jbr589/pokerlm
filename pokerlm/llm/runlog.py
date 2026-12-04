"""Append-only log + status file of the token-maxing experiment.

Two files per run, both in `<dir>/`:

- `<run_id>.jsonl` — one JSON line per unit of work (a league decision, a
  corpus situation…), written in append mode (`open(..., "a")`),
  `flush()` + `os.fsync()` on every line. **No secret, no complete prompt**:
  only the prompt's `sha256` is stored, and the model's raw response is
  truncated to 500 characters.
- `<run_id>.status.json` — rewritten **atomically** (temporary file +
  `os.replace`) on every call to `write_status()`.
- `<run_id>.manifest.json` — the prompt template, written **only once**
  (`write_manifest()` is a no-op if the file already exists).

**Idempotent resumption**: `already_done()` re-reads the JSONL and returns the
set of idempotency keys already logged. The caller supplies the key (league:
`f"{model}|{seed}|{orientation}"`; corpus: `f"{batch_id}|{index}"`) and
skips any unit of work whose key is already there. A truncated line
(cut in the middle of a `write`, typically the last line of a file after a
crash) is **ignored with a `RuntimeWarning`**, never fatal — a run of several
hours must never crash on resumption over a single corrupted line.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Optional, Set

_RESPONSE_EXCERPT_MAX_CHARS = 500


def _atomic_write_json(path: Path, data: dict) -> None:
    """Writes `data` as JSON to `path` atomically: a temporary file in the
    same directory (hence the same filesystem, so that `os.replace` is
    atomic) then `os.replace`. A concurrent reader sees either the old
    content or the new one — never a half-written file."""
    tmp_path = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, sort_keys=True, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RunLogPaths:
    jsonl: Path
    status: Path
    manifest: Path


class RunLog:
    """Append-only log + atomic status for a run identified by `run_id`, in
    the directory `directory` (created if missing).

    An instance can be closed (`close()`) then rebuilt later on the same
    `(directory, run_id)` — the JSONL is reopened in append mode, nothing is
    truncated: this is what makes resumption possible after an interruption.
    """

    def __init__(self, directory, run_id: str) -> None:
        self._dir = Path(directory)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._run_id = run_id
        self._paths = RunLogPaths(
            jsonl=self._dir / f"{run_id}.jsonl",
            status=self._dir / f"{run_id}.status.json",
            manifest=self._dir / f"{run_id}.manifest.json",
        )
        # Mode "a": never truncated on reopening — this is what guarantees
        # that resumption loses no line already written.
        self._fh = open(self._paths.jsonl, "a", encoding="utf-8")
        self._marker = 0

    @property
    def paths(self) -> RunLogPaths:
        return self._paths

    @property
    def run_id(self) -> str:
        return self._run_id

    def write_manifest(self, prompt_template: str, **extra: object) -> None:
        """Writes `<run_id>.manifest.json` only once — a later call (even with
        a different template) is a no-op, so the manifest of a run already
        started never drifts."""
        if self._paths.manifest.exists():
            return
        data: dict = {"run_id": self._run_id, "prompt_template": prompt_template}
        data.update(extra)
        _atomic_write_json(self._paths.manifest, data)

    def record(
        self,
        idempotency_key: str,
        *,
        model: str,
        prompt: str,
        response_text: str,
        usage: Mapping[str, object],
        cost_usd: float,
        extra: Optional[Mapping[str, object]] = None,
    ) -> None:
        """Appends a JSON line to the log. `prompt` is **never** stored in
        clear — only its `sha256` is. `response_text` is truncated to 500
        characters. `flush()` + `os.fsync()` before returning: an
        interruption right after this call does not lose the line."""
        entry = {
            "idempotency_key": idempotency_key,
            "model": model,
            "prompt_sha256": _sha256_hex(prompt),
            "response_excerpt": (response_text or "")[:_RESPONSE_EXCERPT_MAX_CHARS],
            "usage": dict(usage),
            "cost_usd": cost_usd,
        }
        if extra:
            entry.update(dict(extra))
        self._fh.write(json.dumps(entry, sort_keys=True) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def already_done(self) -> Set[str]:
        """Re-reads `<run_id>.jsonl` from the start and returns the set of
        `idempotency_key` already logged. An empty line is silently ignored
        (normal end of file); a non-empty line that is invalid JSON (cut in
        the middle of a `write`) is ignored with a `RuntimeWarning` — never
        fatal. Does not depend on this instance's write handle: always
        re-reads the file on disk, so it works equally well right after a
        crash and on a fresh instance."""
        keys: Set[str] = set()
        if not self._paths.jsonl.exists():
            return keys
        with open(self._paths.jsonl, "r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except ValueError:
                    warnings.warn(
                        f"{self._paths.jsonl}:{line_no}: truncated/invalid JSONL line ignored "
                        "(resumption after an interruption) — the data it described will be replayed.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                key = entry.get("idempotency_key")
                if isinstance(key, str) and key:
                    keys.add(key)
        return keys

    def write_status(
        self,
        *,
        done: int,
        total: int,
        cost_usd_by_key: Mapping[str, float],
        stop_reason: Optional[str],
        last_error: Optional[str],
    ) -> None:
        """Rewrites `<run_id>.status.json` atomically. `marker` is a monotonic
        counter incremented on **every** call — a liveness probe: an external
        supervisor that sees `marker` stall knows the run is stuck, even if
        `done`/`total` have not moved (e.g. between two very slow model
        calls)."""
        self._marker += 1
        status = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "done": done,
            "total": total,
            "cost_usd_by_key": dict(cost_usd_by_key),
            "stop_reason": stop_reason,
            "last_error": last_error,
            "marker": self._marker,
        }
        _atomic_write_json(self._paths.status, status)

    def read_status(self) -> Optional[dict]:
        """Re-reads `<run_id>.status.json` if it exists — useful to a
        supervisor or a test. Returns `None` if the file is missing."""
        if not self._paths.status.exists():
            return None
        return json.loads(self._paths.status.read_text(encoding="utf-8"))

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "RunLog":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


__all__ = ["RunLog", "RunLogPaths"]
