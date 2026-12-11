"""D5 hours ledger and contention (contract DC9).

6 wall-clock hours of solver in all (smoke, pilot, witnesses, main read, extreme), by role, in `WORKD/ledger.jsonl`. At most 10
threads, at most 4 while a distillation (or its solver) runs, at least 12 GB of RAM available BEFORE EACH BATCH; the evaluator
caps BLAS / OpenMP at the threads it was given.

`pgrep -af` prints `PID command line`; the pattern is anchored on the START of the command line: the unanchored `x|pokerlm.distill`
matched the calling shell and the agent session (both carry the words in their arguments), so it was never empty.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from pokerlm.betenc.d5.constants import HOURS_CAP  # noqa: F401  (the cap lives with the constants; re-exported)

THREADS_MAX = 10
THREADS_DISTILL = 4
RAM_NEED_GB = 12
ENV_WORK = "POKERLM_BETENC_WORK"
DEFAULT_WORK = "~/.local/share/pokerlm-betenc"
#: The extended regex given to `pgrep -af` (anchored on the start of the command line).
CONTENTION_PATTERN = r"^[^ ]*python[^ ]* -m pokerlm\.distill|^[^ ]*console_solver"
_PID = re.compile(r"^\d+\s+")
_CONTENTION = re.compile(CONTENTION_PATTERN)
ROLES = ("smoke", "pilot", "witness", "main", "extreme")


class RamLow(RuntimeError):
    """The memory available is below the need before a batch."""


def hours_by_role(entries: Iterable[Mapping]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for e in entries:
        out[e["role"]] = out.get(e["role"], 0.0) + float(e["hours"])
    return out


def hours_total(entries: Iterable[Mapping], exclude_roles: Iterable[str] = ()) -> float:
    """Hours of the ledger; `exclude_roles` leaves some roles out (the verdict's `hours-cap` leaves the descriptive `extreme` out)."""
    skip = set(exclude_roles)
    return sum(float(e["hours"]) for e in entries if e["role"] not in skip)


def cap_reached(entries: Iterable[Mapping]) -> bool:
    return hours_total(entries) >= HOURS_CAP


def is_contention(cmdline: str) -> bool:
    """True when a command line (without PID) starts a distillation or the solver."""
    return _CONTENTION.search(cmdline) is not None


def threads_allowed(process_list: Iterable[str]) -> int:
    for line in process_list:
        if is_contention(_PID.sub("", line.strip(), count=1)):
            return THREADS_DISTILL
    return THREADS_MAX


def running_contention() -> List[str]:
    """The processes `pgrep -af CONTENTION_PATTERN` finds now (empty when none). `pgrep` exits 1 on no match."""
    proc = subprocess.run(["pgrep", "-af", CONTENTION_PATTERN], capture_output=True, text=True)
    return [line for line in proc.stdout.splitlines() if line.strip()]


def ram_ok(available_gb: float, need_gb: float = RAM_NEED_GB) -> bool:
    return available_gb >= need_gb


def available_gb() -> float:
    """`MemAvailable` of `/proc/meminfo`, in GB (1 GB = 2^30 bytes)."""
    with open("/proc/meminfo", encoding="ascii") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    raise RuntimeError("MemAvailable not found in /proc/meminfo")


def run_batches(batches: Sequence, free_gb: Callable[[], float], run: Callable) -> None:
    """Before EACH batch: `free_gb()` below the need raises `RamLow` (nothing more runs), else `run(batch)`."""
    for batch in batches:
        free = free_gb()
        if not ram_ok(free):
            raise RamLow(f"{free:.1f} GB available, {RAM_NEED_GB} GB needed before a batch")
        run(batch)


def blas_env(threads: int) -> Dict[str, str]:
    if not 1 <= int(threads) <= THREADS_MAX:
        raise ValueError(f"threads must be in 1..{THREADS_MAX}, got {threads}")
    n = str(int(threads))
    return {"OMP_NUM_THREADS": n, "OPENBLAS_NUM_THREADS": n, "MKL_NUM_THREADS": n}


def work_dir(env: Optional[Mapping[str, str]] = None) -> Path:
    """`$POKERLM_BETENC_WORK`, else `~/.local/share/pokerlm-betenc` through `expanduser` (no personal path in the code)."""
    env = os.environ if env is None else env
    value = env.get(ENV_WORK)
    return Path(value) if value else Path(DEFAULT_WORK).expanduser()


# ── the ledger file ──────────────────────────────────────────────────────────

def ledger_path(work: Path) -> Path:
    return Path(work) / "ledger.jsonl"


def read_ledger(work: Path) -> List[dict]:
    path = ledger_path(work)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_entry(work: Path, role: str, hours: float, **detail) -> dict:
    """Appends `{role, hours, at, ...detail}` (one line, flushed) and returns it."""
    if role not in ROLES:
        raise ValueError(f"unknown ledger role {role!r} (expected among {list(ROLES)})")
    entry = {"role": role, "hours": float(hours), "at": time.time(), **detail}
    Path(work).mkdir(parents=True, exist_ok=True)
    with ledger_path(work).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return entry
