"""D5 schemas of the tranche-2 interface and chronology (contract DC10, RC10).

The four documents are CLOSED: a missing or an extra key is refused (`ValueError`). `check_chronology(log)` is pure: `log` is a
list of `(unix_time, event)`, the events `smoke`, `tag`, `pilot`, `sizes`, `main-read`, `prereg-modified`; the contract order is
smoke, tag, pilot, sizes, main read; the pre-registration is never modified after the tag (an AMENDMENT is committed BEFORE the main
read) and nothing of the population is resolved before the tag.
"""

from __future__ import annotations

import math
import re
from typing import Iterable, List, Mapping, Sequence, Tuple

from pokerlm.betenc.d5.constants import E1_TABLE, SCOPES
from pokerlm.betenc.d5.decide import ALL_CAUSES

VERDICTS = ("go", "no-go", "indeterminate")
STRATA = ("certainty-turn", "certainty-river", "sampled-turn", "sampled-river", "extreme-turn", "extreme-river")
EVENT_KINDS = ("f", "c", "x", "b", "r")
STREETS = ("PREFLOP", "FLOP", "TURN", "RIVER")
_CARD = re.compile(r"^[2-9TJQKA][cdhs]$")
_HEX = {64: re.compile(r"^[0-9a-f]{64}$"), 40: re.compile(r"^[0-9a-f]{40}$")}
PAIR_KEYS = ("group", "raw_a", "raw_b", "board", "class", "weight", "stratum", "identical", "tokens")
#: Keys of a pair the writer adds (run outputs): the pair id, its role, its status and its numeric summaries (a pair that failed or was
#: refused carries no cost: `null`).
PAIR_OPTIONAL = ("id", "role", "status", "cost_floor", "cost_cross")
PAIR_STATUSES = ("ok", "failed", "discarded")
PAIR_ROLES = ("main", "extreme")
DECISION_KEYS = (
    "verdict", "scope", "K_floor", "K_cross", "tau", "f_joueur", "nu", "witnesses", "breakdown", "share_removed_by_x2", "e1_table",
    "population", "strata", "unconverged_share", "hours", "causes", "prereg_sha256", "tag_sha", "code_sha", "solver_sha256", "ckpt_sha256",
)
COMPACT_KEYS = ("board", "bet_bb", "pot_bb", "actions", "ranges", "w", "Q", "strategy")
#: Keys a document MAY carry beyond the required ones: `Q_game` = the `Q` of the real game (chance divisor 44), descriptive (I1);
#: `failed_share` / `discarded_share` of `decision.json` (I5).
COMPACT_OPTIONAL = ("Q_game",)
#: `failed_share` / `discarded_share` (I5); `evaluator_valid_by_street`, `stop` (`pilot-noise` | `sizes` | null: why the run ended early), `extreme`
#: (the descriptive run) and `nonfinite` (path -> cause) are written by the run: a value that is not finite is written `null` and its path
#: is named in `nonfinite` with its cause, never as a NaN.
DECISION_OPTIONAL = ("failed_share", "discarded_share", "evaluator_valid_by_street", "stop", "extreme", "nonfinite")
WITNESS_OPTIONAL = ("nu_ci", "medians")
STOPS = (None, "pilot-noise", "sizes")


def _keys(doc, expected: Sequence[str], what: str, optional: Sequence[str] = ()) -> None:
    if not isinstance(doc, Mapping):
        raise ValueError(f"{what}: an object is expected")
    missing, extra = set(expected) - set(doc), set(doc) - set(expected) - set(optional)
    if missing or extra:
        raise ValueError(f"{what}: missing keys {sorted(missing)}, extra keys {sorted(extra)}")


def _number(value, what: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError(f"{what}: a finite number is expected, got {value!r}")


def _hex(value, size: int, what: str) -> None:
    if not isinstance(value, str) or not _HEX[size].match(value):
        raise ValueError(f"{what}: {size} lowercase hex digits expected")


def _board(board, what: str) -> None:
    if not isinstance(board, list) or len(board) not in (4, 5) or not all(isinstance(c, str) and _CARD.match(c) for c in board):
        raise ValueError(f"{what}: 4 or 5 cards expected")
    if len(set(board)) != len(board):
        raise ValueError(f"{what}: duplicate card")


def _raw(history, what: str) -> None:
    """A raw history in BB, WITHOUT cards: `[street, kind, amount or null]`."""
    if not isinstance(history, list) or not history:
        raise ValueError(f"{what}: a non-empty list of events is expected")
    for event in history:
        if not (isinstance(event, list) and len(event) == 3 and event[0] in STREETS and event[1] in EVENT_KINDS):
            raise ValueError(f"{what}: bad event {event!r}")
        if event[2] is not None:
            _number(event[2], what)


def validate_pair(doc) -> None:
    _keys(doc, PAIR_KEYS, "pair", PAIR_OPTIONAL)
    _number(doc["group"], "pair.group")
    _number(doc["weight"], "pair.weight")
    _raw(doc["raw_a"], "pair.raw_a")
    _raw(doc["raw_b"], "pair.raw_b")
    _board(doc["board"], "pair.board")
    if not isinstance(doc["class"], str) or doc["stratum"] not in STRATA or not isinstance(doc["identical"], bool):
        raise ValueError("pair: class, stratum or identical is invalid")
    if not isinstance(doc["tokens"], list) or not all(isinstance(t, str) for t in doc["tokens"]):
        raise ValueError("pair.tokens: a list of tokens is expected")
    if "id" in doc and not isinstance(doc["id"], str):
        raise ValueError("pair.id: a string is expected")
    if doc.get("role", "main") not in PAIR_ROLES or doc.get("status", "ok") not in PAIR_STATUSES:
        raise ValueError("pair: role or status is invalid")
    for key in ("cost_floor", "cost_cross"):
        if key in doc and not (doc[key] is None and doc.get("status", "ok") != "ok"):
            _number(doc[key], f"pair.{key}")


def validate_nodes_manifest(doc) -> None:
    _keys(doc, ("version", "nodes"), "nodes-manifest")
    if doc["version"] != 1 or not isinstance(doc["nodes"], Mapping):
        raise ValueError("nodes-manifest: version 1 and a mapping of nodes expected")
    for key, digest in doc["nodes"].items():
        _hex(digest, 64, f"nodes-manifest[{key}]")


def _interval(doc, what: str, nonfinite: Mapping, path: str) -> None:
    """`{point, ci}` of finite numbers, or `{point: null, ci: null}` when `nonfinite` names `path` with its cause."""
    _keys(doc, ("point", "ci"), what)
    if doc["point"] is None and doc["ci"] is None:
        _named(nonfinite, path, what)
        return
    _number(doc["point"], what)
    if not (isinstance(doc["ci"], list) and len(doc["ci"]) == 2):
        raise ValueError(f"{what}.ci: [low, high] expected")
    for v in doc["ci"]:
        _number(v, what)


def _named(nonfinite: Mapping, path: str, what: str) -> None:
    cause = nonfinite.get(path)
    if not isinstance(cause, str) or not cause:
        raise ValueError(f"{what}: a null value needs its cause in decision.nonfinite[{path!r}]")


def _number_or_null(value, what: str, nonfinite: Mapping, path: str) -> None:
    if value is None:
        _named(nonfinite, path, what)
    else:
        _number(value, what)


def validate_decision(doc) -> None:
    _keys(doc, DECISION_KEYS, "decision", DECISION_OPTIONAL)
    nonfinite = doc.get("nonfinite", {})
    if not isinstance(nonfinite, Mapping) or not all(isinstance(k, str) and isinstance(v, str) for k, v in nonfinite.items()):
        raise ValueError("decision.nonfinite: an object path -> cause is expected")
    if doc["verdict"] not in VERDICTS:
        raise ValueError(f"decision.verdict: expected among {list(VERDICTS)}")
    if doc["scope"] not in SCOPES:
        raise ValueError(f"decision.scope: expected among {list(SCOPES)}")
    _interval(doc["K_floor"], "decision.K_floor", nonfinite, "K_floor")
    _interval(doc["K_cross"], "decision.K_cross", nonfinite, "K_cross")
    for key in ("tau", "f_joueur", "share_removed_by_x2", "unconverged_share", "hours", *(k for k in ("failed_share", "discarded_share") if k in doc)):
        _number(doc[key], f"decision.{key}")
    _number_or_null(doc["nu"], "decision['nu']", nonfinite, "nu")
    if not 0.0 <= doc["share_removed_by_x2"] <= 1.0:
        raise ValueError("decision.share_removed_by_x2: in [0, 1]")
    if list(doc["e1_table"]) != list(E1_TABLE):
        raise ValueError("decision.e1_table: the exact table E1 (31 levels) is required")
    _keys(doc["witnesses"], ("null", "intermediate", "strong", "monotone"), "decision.witnesses", WITNESS_OPTIONAL)
    if "nu_ci" in doc["witnesses"]:
        ci = doc["witnesses"]["nu_ci"]
        if not (isinstance(ci, list) and len(ci) == 2):
            raise ValueError("decision.witnesses.nu_ci: [low, high] expected")
        for v in ci:
            _number_or_null(v, "decision.witnesses.nu_ci", nonfinite, "witnesses.nu_ci")
    if "medians" in doc["witnesses"]:
        med = doc["witnesses"]["medians"]
        if not (isinstance(med, list) and len(med) == 3):
            raise ValueError("decision.witnesses.medians: three medians expected")
        for v in med:
            _number_or_null(v, "decision.witnesses.medians", nonfinite, "witnesses.medians")
    for key in ("breakdown", "population", "strata", *(k for k in ("evaluator_valid_by_street", "extreme") if k in doc)):
        if not isinstance(doc[key], Mapping):
            raise ValueError(f"decision.{key}: an object is expected")
    if "stop" in doc and doc["stop"] not in STOPS:
        raise ValueError(f"decision.stop: expected among {list(STOPS)}")
    if not isinstance(doc["causes"], list) or any(c not in ALL_CAUSES for c in doc["causes"]):
        raise ValueError("decision.causes: names of ALL_CAUSES expected")
    for key, size in (("prereg_sha256", 64), ("tag_sha", 40), ("code_sha", 40), ("solver_sha256", 64), ("ckpt_sha256", 64)):
        _hex(doc[key], size, f"decision.{key}")


def validate_compact_record(doc) -> None:
    _keys(doc, COMPACT_KEYS, "compact record", COMPACT_OPTIONAL)
    _board(doc["board"], "record.board")
    _number(doc["bet_bb"], "record.bet_bb")
    _number(doc["pot_bb"], "record.pot_bb")
    _keys(doc["ranges"], ("ip", "oop"), "record.ranges")
    if not isinstance(doc["actions"], list) or not doc["actions"]:
        raise ValueError("record.actions: a non-empty list is expected")
    for key in ("w", "Q", "strategy", *(k for k in COMPACT_OPTIONAL if k in doc)):
        if not isinstance(doc[key], Mapping):
            raise ValueError(f"record.{key}: an object is expected")


def check_chronology(log: Iterable[Tuple[float, str]]) -> List[str]:
    """The violations of the contract order, in the order of time (empty list: conform)."""
    seen: set = set()
    out: List[str] = []
    for when, event in sorted(log, key=lambda item: item[0]):
        if event == "smoke" and "tag" in seen:
            out.append(f"smoke at {when} after the tag: the instrument would have been tuned on the population")
        elif event == "prereg-modified" and "tag" in seen:
            out.append(f"prereg-modified at {when} after the tag: an AMENDMENT committed before the main read is required")
        elif event == "pilot" and "tag" not in seen:
            out.append(f"pilot at {when} before the tag: no tree of the population precedes the tag")
        elif event == "sizes" and "pilot" not in seen:
            out.append(f"sizes at {when} before the pilot")
        elif event == "main-read" and "sizes" not in seen:
            out.append(f"main-read at {when} before sizes")
        seen.add(event)
    return out
