"""D5 run outputs (contract DC10): the three documents of the tranche-2 interface that come from the work directory, written byte-for-byte
reproducibly from `WORK/results.jsonl`, the population and the hours ledger.

- `pairs.json`: `{"version": 1, "pairs": [...]}`, one entry per pair of the main read and of the descriptive extreme run, sorted by pair id;
  each entry is a `prereg.validate_pair` document (group, raw histories of A and B in BB WITHOUT cards, board, class, estimator weight,
  stratum, `identical`, projected tokens) plus `id`, `role`, `status` (`ok` / `failed` / `discarded`) and the numeric summaries. The weight is
  the MASS of the pair (`run.masses`: `n_g / k` in a census group of `k` entries, `n_g N_S / n_S` in the sampled stratum; the extreme pairs
  weigh 0, they never enter the estimator). The pairs of the pilot are not listed (no estimator weight); their trees are in the manifest.
- `nodes-manifest.json`: SHA-256 of the compact record of EVERY tree (pilot, witnesses, main, extreme), keyed `<id>|A` / `<id>|B`.
- `hours.json`: the hours of the ledger by role, the hours of the verdict (the extreme run left out) and the status of the extreme run.

Every document is checked against its schema (`prereg`) before it is rendered; the text is `json.dumps(indent=2, sort_keys=True,
allow_nan=False)` so that a NaN can never be written.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

from pokerlm.betenc.d5 import ledger, prereg, run
from pokerlm.betenc.d5.constants import HOURS_CAP

FILES = ("pairs.json", "nodes-manifest.json", "hours.json")


def dumps(doc) -> str:
    return json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"


def _status(result: Mapping) -> str:
    return "discarded" if result.get("discarded") else "failed" if result.get("failed") else "ok"


def pair_document(result: Mapping, weight: float) -> dict:
    """One entry of `pairs.json` from a result of role `main` or `extreme`; no cost for a pair that failed or was refused."""
    ok = _status(result) == "ok"
    return {
        "id": result["id"], "role": result["role"], "group": result["gid"], "raw_a": result["raw_a"], "raw_b": result["raw_b"],
        "board": list(result["board"]), "class": result["class"], "weight": float(weight), "stratum": result["stratum"],
        "identical": bool(result["identical"]), "tokens": list(result.get("token_line") or result["tokens"]), "status": _status(result),
        "cost_floor": result["cost_floor"] if ok else None, "cost_cross": result["cost_cross"] if ok else None,
    }


def pairs_document(pop, results: Mapping[str, dict]) -> dict:
    main = run.main_results(results)
    weight = run.masses(pop, main)
    entries = [pair_document(r, weight[r["id"]]) for r in main]
    entries += [pair_document(r, 0.0) for r in results.values() if r.get("role") == "extreme"]
    entries.sort(key=lambda e: e["id"])
    for entry in entries:
        prereg.validate_pair(entry)
    return {"version": 1, "pairs": entries}


def nodes_document(results: Mapping[str, dict]) -> dict:
    nodes: Dict[str, str] = {}
    for r in results.values():
        for name, sha in (r.get("nodes") or {}).items():
            nodes[f"{r['id']}|{name}"] = sha
    doc = {"version": 1, "nodes": dict(sorted(nodes.items()))}
    prereg.validate_nodes_manifest(doc)
    return doc


def hours_document(work: Path) -> dict:
    entries = ledger.read_ledger(work)
    path = Path(work) / "extreme.json"
    extreme = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"status": "not-run"}
    return {
        "version": 1, "cap": HOURS_CAP, "total": round(ledger.hours_total(entries), 6),
        "verdict_hours": round(ledger.hours_total(entries, exclude_roles=("extreme",)), 6),
        "by_role": {role: round(h, 6) for role, h in sorted(ledger.hours_by_role(entries).items())},
        "ledger_entries": len(entries), "extreme": extreme,
    }


def render_all(pop, results: Mapping[str, dict], work: Path) -> Dict[str, str]:
    """`{file name: text}` of the three documents."""
    return {
        "pairs.json": dumps(pairs_document(pop, results)),
        "nodes-manifest.json": dumps(nodes_document(results)),
        "hours.json": dumps(hours_document(work)),
    }


def write_all(pop, results: Mapping[str, dict], work: Path, out_dir: Path) -> List[str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered = render_all(pop, results, work)
    for name, text in rendered.items():
        (out_dir / name).write_text(text, encoding="utf-8")
    return list(rendered)


def check_all(pop, results: Mapping[str, dict], work: Path, out_dir: Path) -> List[str]:
    """The names of the committed documents that differ (or are missing) from what the work directory regenerates; empty = reproducible."""
    drift = []
    for name, text in render_all(pop, results, work).items():
        path = Path(out_dir) / name
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            drift.append(name)
    return drift
