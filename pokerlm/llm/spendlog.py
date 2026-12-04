"""CUMULATIVE local counter of Anthropic spend — token-maxing experiment.

Anthropic exposes no balance API: `pokerlm llm-preflight`
(`pokerlm/llm/preflight.py`) reads `LOCAL_SPEND_COUNTER_PATH`
(`data/token-maxing/anthropic-spend.local.json`) and presents it as "the
only independent source of truth" next to the application logs — yet nothing
wrote it before this module. `record_anthropic_spend()` fills that gap.

Deliberately a different contract from `runlog.py`: this file is NOT a
per-run log, it is a **workstation** counter that survives across runs (each
run has its own `<run_id>.jsonl`/`.status.json` in `data/token-maxing/**`,
which ARE recreated per run). Its whole purpose is to cross-check several
successive runs over time — never cleaned, never reset automatically. A
workstation counter is not committed (see `.gitignore`, rule
`*.local.json`).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Union

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPEND_COUNTER_PATH = REPO_ROOT / "data" / "token-maxing" / "anthropic-spend.local.json"


def _atomic_write_json(path: Path, data: dict) -> None:
    """Same pattern as `runlog._atomic_write_json`: a temporary file in the
    same directory (same filesystem ⇒ atomic `os.replace`) then a
    replacement. A concurrent reader (e.g. a running `llm-preflight`) sees
    either the old content or the new one, never a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, sort_keys=True, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def record_anthropic_spend(
    cost_usd: float,
    *,
    path: Union[str, Path] = DEFAULT_SPEND_COUNTER_PATH,
    seeded_from: object = None,
) -> dict:
    """Increments the cumulative counter in `path` by `cost_usd` and
    rewrites it atomically. Creates the file on the first call
    (`total_usd=0` before the increment). Returns the final content.

    `seeded_from`: if given and the file does not exist yet, stored as is in
    the created document (retroactive seeding — see
    `scripts/seed_anthropic_spend.py`); ignored for an already existing file
    (the provenance of a live counter is not rewritten).
    """
    path = Path(path)
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
    else:
        data = {}

    total_usd = data.get("total_usd")
    if not isinstance(total_usd, (int, float)) or isinstance(total_usd, bool):
        total_usd = 0.0
    entries = data.get("entries")
    if not isinstance(entries, int) or isinstance(entries, bool):
        entries = 0

    data["total_usd"] = float(total_usd) + float(cost_usd)
    data["entries"] = entries + 1
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    if seeded_from is not None and "seeded_from" not in data:
        data["seeded_from"] = seeded_from

    _atomic_write_json(path, data)
    return data


__all__ = ["DEFAULT_SPEND_COUNTER_PATH", "record_anthropic_spend"]
