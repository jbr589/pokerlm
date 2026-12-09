"""The cost estimate and the journal replay of the "Claude bench" campaign — PURE: no network, no
`torch`, no client, no clock. `python -m pokerlm league --config <toml>
--estimate` prints exactly what `estimate` returns, as JSON, and the output is
identical from one call to the next.

# `estimate(cfg, pairs)`

One cell per (model, opponent): every size against the three opponents, the
anchor against pokerlm only (9 cells for the reference config). The
`upper_bound_usd` of a cell is `pairs` times what the ledger would reserve for
one pair (`pokerlm.league.campaign.pair_reservation_usd`: the model's
`reservation_pair_usd` when set after the pilot, else the documented upper
bound), hence a CEILING on the spend, never a forecast.

# `estimate_from_pilot(cfg, pilot_dir, pairs)`

The same cells, plus a PROJECTION read from the `*.meta.json` files that a
pilot run left under `pilot_dir`:
`projected_usd = pairs * mean pair cost * 1.25` and
`projected_hours = pairs * mean total call latency per pair / 3600`, with the
pilot's `off_format_rate` (calls whose answer was not a legal token, over the
calls that got an answer), `mean_output_tokens` per call and `rate_limit_429`.
A cell the pilot did not play carries `null` projections.

# `replay_deal(row)` and `verify_journals(directory)` (phase 4)

A journal line carries the `actions` ([seat, token] pairs, BOTH seats) of its
deal. `replay_deal` feeds them to a FRESH `Engine(seed=row["seed"])` — no agent,
no API, no checkpoint — and demands that every action is the seat's turn and is
applied exactly as logged (the logged token is the one the engine ACTUALLY
applied, so applying it again must give it back unchanged), that the hand is
over once the list is exhausted, and that the replayed net BB equals the line's
own. Anything else raises `ReplayError`: a falsified or corrupted line is a KO,
never silently accepted. `verify_journals` replays every line of every journal
under a directory and counts OK / KO.

The directory layout read here and by `pokerlm.league.report` is the one the
campaign writes: `*.jsonl` directly under the directory (the free controls
played by `--play-witnesses`) and under its `vs-<opponent>/` sub-directories.

# Rule-based seats

A line whose `model` is a rule-based profile (`pokerlm.league.rulebots.PROFILES`) is replayed
one step further: the profile is the `agent_a` of the pair (seat 0 of a `direct` line, seat 1 of a
`mirror` one), and at each of its turns `RuleBotAgent(model)` — `reset_for_deal(seed)` called once,
the engine rebuilt action by action — must play exactly the logged token, otherwise the line is a
KO (`bot decision mismatch`). No `torch` is needed. The replay must run on the machine of the
campaign: the order inside `numpy.argpartition` is not guaranteed across CPUs and numpy builds.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

from pokerlm.table.engine import Engine

from .campaign import cell_opponents, pair_reservation_usd, validate_config

#: Safety margin of the projection over the pilot's mean pair cost.
PROJECTION_MARGIN = 1.25


def _command(model_id: str, opponent: str, pairs: int, campaign_cap_usd: Optional[float]) -> str:
    cap = "<campaign-cap-usd>" if campaign_cap_usd is None else repr(float(campaign_cap_usd))
    parts = [
        "python -m pokerlm league",
        "--config <campaign.toml>",
        f"--models {model_id}",
        f"--opponent {opponent}",
        f"--deals {pairs}",
        "--ledger <ledger.jsonl>",
        f"--budget-usd {cap}",
        "--stop-at <iso-8601-with-offset>",
        "--out <out-dir>",
    ]
    if opponent == "pokerlm":
        parts.append("--checkpoint <checkpoint.pt>")
    return " ".join(parts)


def estimate(cfg: Mapping[str, object], pairs: int) -> Dict[str, object]:
    """Upper-bound estimate of every cell of the campaign. `cfg` is the dict of
    `tomllib.loads` on the campaign file."""
    if pairs < 1:
        raise ValueError(f"pairs must be >= 1 (got {pairs})")
    cfg = validate_config(cfg)
    cells: List[Dict[str, object]] = []
    for model in cfg["models"]:
        per_pair = pair_reservation_usd(cfg["campaign"], model)
        for opponent in cell_opponents(model):
            cells.append(
                {
                    "model": model["id"],
                    "size": model["size"],
                    "opponent": opponent,
                    "pairs": pairs,
                    "upper_bound_usd": pairs * per_pair,
                    "cell_cap_usd": model.get("cell_cap_usd"),
                    "command": _command(model["id"], opponent, pairs, None),
                }
            )
    return {"cells": cells, "total_upper_bound_usd": sum(c["upper_bound_usd"] for c in cells)}


def _pilot_metas(pilot_dir: Path) -> Dict[tuple, dict]:
    found: Dict[tuple, dict] = {}
    for path in sorted(Path(pilot_dir).rglob("*.meta.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if "model" in meta and "opponent" in meta:
            found[(meta["model"], meta["opponent"])] = meta
    return found


def estimate_from_pilot(cfg: Mapping[str, object], pilot_dir, pairs: int) -> Dict[str, object]:
    """`estimate` plus the projection read from the pilot's `meta.json` files
    (module docstring §)."""
    result = estimate(cfg, pairs)
    metas = _pilot_metas(Path(pilot_dir))
    total_projected = 0.0
    total_hours = 0.0
    for cell in result["cells"]:
        meta = metas.get((cell["model"], cell["opponent"]))
        pilot_pairs = int(meta["pairs"]) if meta else 0
        if not meta or pilot_pairs < 1:
            cell.update(
                {"projected_usd": None, "projected_hours": None, "off_format_rate": None,
                 "mean_output_tokens": None, "rate_limit_429": None}
            )
            continue
        calls = int(meta["calls"])
        answered = int(meta.get("answered_calls", calls))
        cell["projected_usd"] = pairs * (float(meta["cost_usd"]) / pilot_pairs) * PROJECTION_MARGIN
        cell["projected_hours"] = pairs * (float(meta["latency_total_s"]) / pilot_pairs) / 3600.0
        cell["off_format_rate"] = (int(meta.get("off_format_calls", 0)) / answered) if answered else 0.0
        cell["mean_output_tokens"] = (int(meta["usage"]["output_tokens"]) / calls) if calls else 0.0
        cell["rate_limit_429"] = int(meta.get("rate_limit_429", 0))
        total_projected += cell["projected_usd"]
        total_hours += cell["projected_hours"]
    result["total_projected_usd"] = total_projected
    result["total_projected_hours_sequential"] = total_hours
    return result


# ── Journal files ─────────────────────────────────────────────────────────────


def journal_files(directory) -> List[Path]:
    """The journals of a campaign directory, in a deterministic order: the
    `*.jsonl` directly under it, then those of each `vs-<opponent>/` sub-directory
    (all sorted by name). Nothing else is read: a pilot sitting in another
    sub-directory is never mixed into the campaign."""
    root = Path(directory)
    files = sorted(root.glob("*.jsonl"))
    for sub in sorted(root.glob("vs-*")):
        if sub.is_dir():
            files.extend(sorted(sub.glob("*.jsonl")))
    return files


def read_journal(path: Path) -> Iterator[Tuple[int, Optional[dict]]]:
    """`(line number, row)` for every non-empty line of a journal; `row` is
    `None` for a line that is not a JSON object (a torn tail after a crash)."""
    with open(path, "r", encoding="utf-8") as fh:
        for number, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                yield number, None
                continue
            yield number, entry if isinstance(entry, dict) else None


# ── Replay ────────────────────────────────────────────────────────────────────

#: Tolerance when comparing a replayed net BB with the logged one (JSON keeps
#: floats exactly; this only absorbs a hand-edited decimal).
_NET_TOLERANCE = 1e-9


class ReplayError(ValueError):
    """A journal line that does not replay on the engine."""


def _rule_bot_of(row: Mapping[str, Any]) -> Optional[Tuple[Any, int]]:
    """`(agent, seat)` of the rule-based seat a line names, `None` for any other line. The bot is
    `agent_a` of the pair: seat 0 when the line is `direct`, seat 1 when it is `mirror`."""
    from .rulebots import PROFILES, RuleBotAgent

    model = row.get("model")
    if not isinstance(model, str) or model not in PROFILES:
        return None
    seat = {"direct": 0, "mirror": 1}.get(row.get("orientation"))
    if seat is None:
        raise ReplayError(f"rule-based line with an unknown orientation: {row.get('orientation')!r}")
    return RuleBotAgent(model), seat


def _play_actions(seed: object, actions: object, *, complete: bool, bot: Optional[Tuple[Any, int]] = None) -> Engine:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ReplayError(f"seed is not an integer: {seed!r}")
    if not isinstance(actions, list):
        raise ReplayError("the line has no `actions` list")
    engine = Engine(seed=seed)
    engine.start_new_hand()
    if bot is not None:
        bot[0].reset_for_deal(seed)
    for index, entry in enumerate(actions):
        if not (isinstance(entry, (list, tuple)) and len(entry) == 2):
            raise ReplayError(f"action #{index} is not a [seat, token] pair: {entry!r}")
        seat, token = entry
        if isinstance(seat, bool) or not isinstance(seat, int) or not isinstance(token, str):
            raise ReplayError(f"action #{index} is not a [seat, token] pair: {entry!r}")
        if engine.to_act is None:
            raise ReplayError(f"action #{index} {token!r} comes after the end of the hand")
        if engine.to_act != seat:
            raise ReplayError(f"action #{index}: seat {seat} acts but it is seat {engine.to_act}'s turn")
        try:
            if bot is not None and seat == bot[1]:
                # The bot plays on the engine itself: its token, once applied, must be the logged one.
                applied = bot[0].decide(engine, seat).applied
                if applied.token != token:
                    raise ReplayError(
                        f"action #{index}: bot decision mismatch — logged {token!r}, {bot[0].profile} plays "
                        f"{applied.token!r}"
                    )
            else:
                applied = engine.apply_action(token)
        except ReplayError:
            raise
        except Exception as exc:  # noqa: BLE001 — any refusal of the engine is a KO
            raise ReplayError(f"action #{index} {token!r} is illegal: {exc}") from exc
        if applied.token != token:
            raise ReplayError(f"action #{index} {token!r} was not applied as logged (engine applied {applied.token!r})")
    if complete and not engine.is_hand_over:
        raise ReplayError("the hand is not over after the last logged action")
    return engine


def _same_net(logged: object, replayed: float) -> bool:
    return (
        isinstance(logged, (int, float))
        and not isinstance(logged, bool)
        and math.isclose(float(logged), replayed, rel_tol=0.0, abs_tol=_NET_TOLERANCE)
    )


def replay_deal(row: Mapping[str, Any]) -> Tuple[float, float]:
    """Replays the logged actions of both seats on a fresh engine seeded with
    `row["seed"]` and returns `(net_bb_seat0, net_bb_seat1)`. Raises
    `ReplayError` on an illegal or out-of-turn action, a hand that does not end
    with the last action, or a replayed net BB that differs from the line's
    `net_bb_llm_seat0` / `net_bb_llm_seat1` (and `net_bb`, when present)."""
    if row.get("status") == "aborted":
        raise ReplayError("an aborted line has no finished hand to replay")
    engine = _play_actions(row.get("seed"), row.get("actions"), complete=True, bot=_rule_bot_of(row))
    net = engine.net_bb
    replayed = (float(net[0]), float(net[1]))
    logged = (row.get("net_bb_llm_seat0"), row.get("net_bb_llm_seat1"))
    for seat in (0, 1):
        if not _same_net(logged[seat], replayed[seat]):
            raise ReplayError(f"net BB of seat {seat}: logged {logged[seat]!r}, replayed {replayed[seat]!r}")
    both = row.get("net_bb")
    if both is not None and not (
        isinstance(both, list) and len(both) == 2 and all(_same_net(both[s], replayed[s]) for s in (0, 1))
    ):
        raise ReplayError(f"`net_bb` {both!r} differs from the replayed {list(replayed)!r}")
    return replayed


def replay_prefix(row: Mapping[str, Any]) -> None:
    """For an `aborted` line: the logged actions (a prefix of a hand that never
    finished) must at least be legal and in turn. Raises `ReplayError` otherwise."""
    _play_actions(row.get("seed"), row.get("actions"), complete=False, bot=_rule_bot_of(row))


@dataclass
class VerifyResult:
    files: int = 0
    lines: int = 0
    ok: int = 0
    ko: int = 0
    aborted_prefix_ok: int = 0
    skipped_no_actions: int = 0
    skipped_other: int = 0
    failures: List[str] = field(default_factory=list)


def verify_journals(directory) -> VerifyResult:
    """Replays every line of every journal under `directory` (see `journal_files`).
    A finished line is OK if `replay_deal` accepts it, KO otherwise; an `aborted`
    line has its logged prefix checked; a line without `actions` (a journal
    written before `--play-witnesses` logged them) or that is not a deal line is
    counted as skipped, never as OK."""
    root = Path(directory)
    result = VerifyResult()
    for path in journal_files(root):
        result.files += 1
        label = path.relative_to(root).as_posix()
        for number, row in read_journal(path):
            result.lines += 1
            where = f"{label}:{number}"
            if row is None or not isinstance(row.get("seed"), int):
                result.skipped_other += 1
                continue
            key = row.get("idempotency_key", "?")
            if "actions" not in row:
                result.skipped_no_actions += 1
                continue
            try:
                if row.get("status") == "aborted":
                    replay_prefix(row)
                    result.aborted_prefix_ok += 1
                else:
                    replay_deal(row)
                    result.ok += 1
            except ReplayError as exc:
                result.ko += 1
                result.failures.append(f"{where} {key}: {exc}")
    return result


def format_verify(result: VerifyResult) -> str:
    lines = [
        f"Replayed {result.lines} journal line(s) in {result.files} file(s) (no agent, no API, no checkpoint)",
        f"OK: {result.ok}",
        f"KO: {result.ko}",
        f"Aborted lines, logged prefix legal: {result.aborted_prefix_ok}",
        f"Skipped, no logged actions: {result.skipped_no_actions}",
        f"Skipped, not a deal line: {result.skipped_other}",
    ]
    shown = result.failures[:50]
    lines.extend(f"KO {failure}" for failure in shown)
    if len(result.failures) > len(shown):
        lines.append(f"... {len(result.failures) - len(shown)} more KO line(s)")
    return "\n".join(lines)


__all__ = [
    "PROJECTION_MARGIN",
    "ReplayError",
    "VerifyResult",
    "estimate",
    "estimate_from_pilot",
    "format_verify",
    "journal_files",
    "read_journal",
    "replay_deal",
    "replay_prefix",
    "verify_journals",
]
