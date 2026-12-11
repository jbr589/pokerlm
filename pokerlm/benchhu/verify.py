"""Verification of the journals of the benchmark: every line replays, with nothing skipped.

Completes `pokerlm.league.bench.verify_journals` for the opponents OUTSIDE `rulebots.PROFILES`, on the pattern of
`pokerlm.exploit.audit` (which it does not modify). The contract of `audit_directory(root)` is the same: every
sub-directory is a `vs-<run>` folder with `*.jsonl` lines and a `meta.json` whose `pairs` is the number of duplicate
pairs it claims; the folder replays with `ok == 2 * pairs` and `ko == 0`; a half pair, a duplicate key, an unknown
folder is a failure, never "0 KO".

What a line is replayed as depends on its `model`:

- a profile of the league (`PROFILES`): `bench.replay_deal` (the league replays the rule bot decision by decision);
- one of the opponents of the benchmark (`bots.BOT_PARAMS`): the bot plays its seat again on the engine and its
  decision must be the logged token;
- any other `model` is a KO, except in the duel folders `vs-duel-*` (two versions of the model play each other:
  legality and nets are replayed, no bot decision exists to compare);
- the directory `duels/` (duels between versions or proxies, pair scores only) is checked for coherence, see `DUELS_DIR`.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import List

from pokerlm.benchhu import bots, replay
from pokerlm.exploit.audit import AuditResult, FolderResult
from pokerlm.league import bench
from pokerlm.league.rulebots import PROFILES

EVALUATORS = ("c", "numpy")
DUEL_PREFIX = "vs-duel-"
#: The directory of the duels between two versions of the model (pilot duels of proxies, `duel` runs). A duel stores
#: the pair scores of `weightedit.duel.duel_agents` and no journal of actions, so no line can be replayed: it is
#: audited for COHERENCE (the pairs file parses, one finite score per seed, as many pairs as `meta.json` claims) and
#: every duel folder must hold both files. It is reported next to the journals as `duels/<name>`, with `ok 0, ko 0`.
DUELS_DIR = "duels"


def _leaf(path: Path) -> str:
    return os.path.basename(str(path))


def _replay_line(row: dict, *, duel_folder: bool) -> None:
    model = row.get("model")
    if model in bots.BOT_PARAMS:
        seat = {"direct": 0, "mirror": 1}.get(row.get("orientation"))
        if seat is None:
            raise bench.ReplayError(f"unknown orientation: {row.get('orientation')!r}")
        replay.replay_bot_row(row, bots.make_bot(model), seat)
    elif model in PROFILES or duel_folder:
        bench.replay_deal(row)
    else:
        raise bench.ReplayError(f"model {model!r} is neither a league profile nor an opponent of the benchmark")


def _identity_failures(folder: Path, meta: dict, models: set) -> List[str]:
    name = _leaf(folder)
    if not models:
        return []
    if len(models) > 1:
        return [f"{name}: the journal mixes several models: {sorted(map(str, models))}"]
    (model,) = models
    if name.startswith(DUEL_PREFIX):
        return []
    out = []
    if not isinstance(model, str) or not name.endswith(f"-{model}"):
        out.append(f"{name}: the lines play {model!r}, which is not the bot this folder is named after")
    if "bot" in meta and meta["bot"] != model:
        out.append(f"{name}: meta.json says bot {meta['bot']!r}, the lines play {model!r}")
    return out


def _audit_folder(folder: Path) -> tuple:
    result, failures = FolderResult(), []
    try:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        pairs = meta.get("pairs")
    except (OSError, ValueError, AttributeError):
        meta, pairs = {}, None
    if isinstance(pairs, bool) or not isinstance(pairs, int) or pairs < 1:
        failures.append(f"{_leaf(folder)}: meta.json missing or without a positive `pairs`")
        return result, failures
    result.pairs = pairs
    evaluator = meta.get("evaluator")
    if not isinstance(evaluator, str) or evaluator not in EVALUATORS:
        failures.append(f"{_leaf(folder)}: meta.json `evaluator` is {evaluator!r}, expected one of {list(EVALUATORS)}")
    duel_folder = _leaf(folder).startswith(DUEL_PREFIX)
    lines, keys, models, orientations = 0, set(), set(), {}
    for path in sorted(folder.glob("*.jsonl")):
        for number, row in bench.read_journal(path):
            lines += 1
            where = f"{_leaf(folder)}/{_leaf(path)}:{number}"
            if row is None or not isinstance(row.get("seed"), int) or "actions" not in row:
                result.ko += 1
                failures.append(f"{where}: not a replayable deal line")
                continue
            key = row.get("idempotency_key")
            if key in keys:
                result.ko += 1
                failures.append(f"{where}: duplicate idempotency key {key!r}")
                continue
            keys.add(key)
            models.add(row.get("model"))
            orientations.setdefault(row["seed"], set()).add(row.get("orientation"))
            try:
                if row.get("status") != "ok":
                    raise bench.ReplayError(f"status {row.get('status')!r} is not 'ok'")
                _replay_line(row, duel_folder=duel_folder)
                result.ok += 1
            except bench.ReplayError as exc:
                result.ko += 1
                failures.append(f"{where} {key}: {exc}")
    if lines == 0:
        failures.append(f"{_leaf(folder)}: no journal line")
    elif result.ko:
        failures.append(f"{_leaf(folder)}: {result.ko} KO line(s)")
    failures.extend(_identity_failures(folder, meta, models))
    half = sorted(seed for seed, seen in orientations.items() if seen != {"direct", "mirror"})
    if half:
        failures.append(f"{_leaf(folder)}: incomplete pair(s) on seed(s) {half[:5]}: a pair has a direct and a mirror line")
    if lines and result.ok != 2 * pairs:
        failures.append(f"{_leaf(folder)}: replayed ok = {result.ok}, expected 2 x {pairs} = {2 * pairs}")
    return result, failures


def _audit_duels(duels_dir: Path) -> tuple:
    """`({name: FolderResult}, failures)` of the duel folders (pairs files and metas, no journal)."""
    results, failures = {}, []
    folders = sorted(p for p in duels_dir.iterdir() if p.is_dir())
    for stray in sorted(p for p in duels_dir.iterdir() if not p.is_dir()):
        failures.append(f"{DUELS_DIR}/{_leaf(stray)}: a file where a duel folder is expected (it would escape the audit)")
    if not folders:
        failures.append(f"{DUELS_DIR}: no duel folder")
    for folder in folders:
        name = f"{DUELS_DIR}/{_leaf(folder)}"
        result = FolderResult()
        results[name] = result
        try:
            claimed = json.loads((folder / "meta.json").read_text(encoding="utf-8")).get("pairs")
        except (OSError, ValueError, AttributeError):
            claimed = None
        if isinstance(claimed, bool) or not isinstance(claimed, int) or claimed < 1:
            failures.append(f"{name}: meta.json missing or without a positive `pairs`")
            continue
        result.pairs = claimed
        try:
            lines = (folder / "pairs.tsv").read_text(encoding="utf-8").splitlines()
            if not lines or lines[0] != "seed\tpair_bb":
                raise ValueError("not a pairs file")
            seeds = []
            for line in lines[1:]:
                seed, score = line.split("\t")
                seeds.append(int(seed))
                if not math.isfinite(float(score)):
                    raise ValueError(f"non-finite score for seed {seed}")
        except (OSError, ValueError) as exc:
            failures.append(f"{name}: pairs.tsv unreadable ({exc})")
            continue
        if len(set(seeds)) != len(seeds):
            failures.append(f"{name}: duplicate seed in pairs.tsv")
        if len(seeds) != claimed:
            failures.append(f"{name}: pairs.tsv holds {len(seeds)} pair(s), meta.json claims {claimed}")
    return results, failures


def audit_directory(root) -> AuditResult:
    root = Path(root)
    out = AuditResult(passed=False)
    if not root.is_dir():
        out.failures.append(f"{root}: not a directory")
        return out
    folders = sorted(p for p in root.iterdir() if p.is_dir())
    if not any(_leaf(p).startswith("vs-") for p in folders):
        out.failures.append(f"{root}: no vs-* journal folder")
    for folder in folders:
        if _leaf(folder) == DUELS_DIR:
            results, failures = _audit_duels(folder)
            out.folders.update(results)
            out.failures.extend(failures)
            continue
        if not _leaf(folder).startswith("vs-"):
            out.failures.append(f"{_leaf(folder)}: not a vs-* journal folder (it would escape the audit)")
            continue
        result, failures = _audit_folder(folder)
        out.folders[_leaf(folder)] = result
        out.failures.extend(failures)
    out.passed = not out.failures
    return out


__all__ = ["audit_directory"]
