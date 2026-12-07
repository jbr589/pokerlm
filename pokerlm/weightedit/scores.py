"""Item scores, the sealed test set `E`, and the CSV form of score tables.

`read_E` is the only door to the items of `E`: it refuses (exit code 2) unless the frozen
configuration file exists, and it logs every read, with the SHA-256 of the frozen file at that
moment, in `e-reads.jsonl`. Nothing here computes a model output on `E`: the function returns
the items (prompts) and the caller decides what to do with them.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import metrics

FROZEN = Path("arms") / "frozen.toml"
E_SET = Path("splits") / "E.jsonl"
READ_LOG = "e-reads.jsonl"


def read_E(data_dir, command: str) -> List[dict]:
    """Items of `E`, after a logged read; `SystemExit(2)` and no log line without the frozen file."""
    base = Path(data_dir)
    frozen = base / FROZEN
    if not frozen.is_file():
        print("refused: the frozen configuration file is absent, the sealed test set stays closed",
              file=sys.stderr)
        raise SystemExit(2)
    entry = {"command": command, "frozen_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest()}
    with (base / READ_LOG).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    text = (base / E_SET).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


def load_set(path) -> List[dict]:
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


def score_rows(prob_fn: Callable[[Sequence[str]], np.ndarray], items: Sequence[dict],
               temperature: float = 0.8) -> List[Dict[str, object]]:
    """One row per item: the score at the playing temperature and at T = 1."""
    P = prob_fn([it["prompt"] for it in items])
    masks = metrics.legal_mask(items)
    own = np.stack([metrics.class_mask(it["oracle"]) for it in items])
    s_play = metrics.class_prob(P, masks, own, temperature)
    s_one = metrics.class_prob(P, masks, own, 1.0)
    return [
        {"id": it["id"], "cluster": it["cluster"], "family": it["family"], "oracle": it["oracle"],
         "score_t08": float(a), "score_t1": float(b)}
        for it, a, b in zip(items, s_play, s_one)
    ]


def write_csv(path, rows: Sequence[Dict[str, object]], columns: Optional[Sequence[str]] = None) -> None:
    """Deterministic CSV: fixed column order, shortest round-trip float format, LF line ends."""
    rows = list(rows)
    cols = list(columns) if columns else (list(rows[0]) if rows else [])
    with Path(path).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(cols)
        for r in rows:
            writer.writerow([repr(r[c]) if isinstance(r[c], float) else r[c] for c in cols])


def read_csv(path) -> List[Dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))
