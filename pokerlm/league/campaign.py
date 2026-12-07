"""Campaign configuration, the cumulative spend ledger and the cell summary of
the "Claude bench" extension of `python -m pokerlm league`.

PURE module: no network, no `torch`, no model loaded. It only reads and writes
small text files that its caller names (the campaign config, the ledger, the
package sources it hashes), so that `pokerlm.league.bench` (the estimate) and
the tests can use it offline.

# The configuration (`--config <toml>`)

`[campaign]`, one `[[models]]` table per measured model and `[analysis]` — see
`data/claude-bench/campaign.toml` for the reference file and the meaning of
every field. Every closed-vocabulary field (`size`, `provider`, the primary
comparisons) is validated at load time: a value outside its table is reported
(`ConfigError`, the CLI exits 2), never cast silently.

# The ledger (`--ledger <jsonl>`)

An append-only JSONL file shared by every process, resumption and fragment of
a campaign, guarded by `fcntl.flock`. Two kinds of line:
`{"kind": "reserve", "cell", "pair_key", "usd"}` written BEFORE a pair is
played (the gate), and `{"kind": "settle", ...}` written AFTER it with the
real cost. What is spent is `Σ settle + Σ reserve not settled yet`. The gate
(`Ledger.try_reserve`) reads the file and appends the reservation under ONE
exclusive lock, so two cells running in parallel cannot both pass a gate that
only one of them fits under.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: Closed vocabularies — a value outside is a `ConfigError`, never a cast.
SIZES: Tuple[str, ...] = ("small", "medium", "large", "anchor")
PROVIDERS: Tuple[str, ...] = ("anthropic",)
OPPONENTS: Tuple[str, ...] = ("pokerlm", "always-fold", "random-legal")
PRIMARY_COMPARISONS: Tuple[str, ...] = ("C1", "C2", "C3", "C4")

#: Cells of the campaign matrix: every size against every opponent, except the
#: anchor (the model measured in August), which only plays against pokerlm.
ANCHOR_OPPONENTS: Tuple[str, ...] = ("pokerlm",)

LEDGER_RESERVE = "reserve"
LEDGER_SETTLE = "settle"

_PER_MILLION = 1_000_000.0

_CAMPAIGN_INT_FIELDS = (
    "seed_base",
    "pairs",
    "max_tokens",
    "decisions_max_per_deal",
    "input_tokens_max_per_call",
    "client_max_retries",
    "circuit_breaker_k",
)
_MODEL_STR_FIELDS = ("id", "size", "provider", "priced_on", "source_note", "default_thinking", "default_effort")

#: The closed vocabulary of the configuration keys, per table: a key outside is a
#: `ConfigError` (a typo such as `cell_cap_usdd` must never be accepted in silence).
_TOP_LEVEL_KEYS = ("campaign", "models", "analysis")
_CAMPAIGN_KEYS = _CAMPAIGN_INT_FIELDS + (
    "pokerlm_temperature", "api_temperature_default", "call_timeout_s", "checkpoint_sha256", "prompt_label",
)
_MODEL_KEYS = _MODEL_STR_FIELDS + ("input_usd_per_mtok", "output_usd_per_mtok", "cell_cap_usd", "reservation_pair_usd")
_ANALYSIS_KEYS = ("primary", "alpha")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class ConfigError(ValueError):
    """A campaign configuration problem — the CLI prints it and exits 2."""


# ── Configuration ─────────────────────────────────────────────────────────────


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ConfigError(message)


def _reject_unknown_keys(table: Mapping[str, object], allowed: Sequence[str], where: str) -> None:
    unknown = sorted(str(key) for key in table if key not in allowed)
    if unknown:
        raise ConfigError(f"config: {where}: unknown key {unknown[0]!r} (expected among {list(allowed)})")


def validate_config(cfg: Mapping[str, object]) -> Dict[str, object]:
    """Validates the parsed TOML (`tomllib.loads`) and returns it normalised
    (`priced_on` as an ISO string). Raises `ConfigError` naming the offending
    field and value — an unknown key included."""
    _reject_unknown_keys(cfg, _TOP_LEVEL_KEYS, "top level")
    campaign = cfg.get("campaign")
    _require(isinstance(campaign, dict), "config: missing [campaign] table")
    _reject_unknown_keys(campaign, _CAMPAIGN_KEYS, "[campaign]")
    for name in _CAMPAIGN_INT_FIELDS:
        value = campaign.get(name)
        _require(isinstance(value, int) and not isinstance(value, bool), f"config: [campaign].{name} must be an integer (got {value!r})")
    for name in ("seed_base", "client_max_retries"):
        _require(campaign[name] >= 0, f"config: [campaign].{name} must be >= 0 (got {campaign[name]!r})")
    for name in ("pairs", "max_tokens", "decisions_max_per_deal", "input_tokens_max_per_call", "circuit_breaker_k"):
        _require(campaign[name] >= 1, f"config: [campaign].{name} must be >= 1 (got {campaign[name]!r})")
    for name in ("pokerlm_temperature", "api_temperature_default", "call_timeout_s"):
        _require(_is_number(campaign.get(name)), f"config: [campaign].{name} must be a number (got {campaign.get(name)!r})")
    _require(campaign["call_timeout_s"] > 0, f"config: [campaign].call_timeout_s must be > 0 (got {campaign['call_timeout_s']!r})")
    sha = campaign.get("checkpoint_sha256")
    _require(isinstance(sha, str) and _SHA256_RE.fullmatch(sha) is not None,
             f"config: [campaign].checkpoint_sha256 must be 64 lowercase hex digits (got {sha!r})")
    _require(isinstance(campaign.get("prompt_label"), str) and campaign["prompt_label"],
             f"config: [campaign].prompt_label must be a non-empty string (got {campaign.get('prompt_label')!r})")

    models = cfg.get("models")
    _require(isinstance(models, list) and models, "config: at least one [[models]] table is required")
    seen: set = set()
    normalised_models: List[Dict[str, object]] = []
    for index, model in enumerate(models):
        _require(isinstance(model, dict), f"config: [[models]] #{index} is not a table")
        model = dict(model)
        _reject_unknown_keys(model, _MODEL_KEYS, f"[[models]] #{index}")
        if isinstance(model.get("priced_on"), date):
            model["priced_on"] = model["priced_on"].isoformat()
        for name in _MODEL_STR_FIELDS:
            _require(isinstance(model.get(name), str) and model[name],
                     f"config: [[models]] #{index}: `{name}` must be a non-empty string (got {model.get(name)!r})")
        _require(model["id"] not in seen, f"config: duplicate model id {model['id']!r}")
        seen.add(model["id"])
        _require(model["size"] in SIZES, f"config: model {model['id']!r}: unknown size {model['size']!r} (expected among {list(SIZES)})")
        _require(model["provider"] in PROVIDERS,
                 f"config: model {model['id']!r}: unknown provider {model['provider']!r} (expected among {list(PROVIDERS)})")
        for name in ("input_usd_per_mtok", "output_usd_per_mtok"):
            _require(_is_number(model.get(name)) and model[name] >= 0,
                     f"config: model {model['id']!r}: `{name}` must be a number >= 0 (got {model.get(name)!r})")
        for name in ("cell_cap_usd", "reservation_pair_usd"):
            if name in model:
                _require(_is_number(model[name]) and model[name] > 0,
                         f"config: model {model['id']!r}: `{name}` must be a number > 0 (got {model[name]!r})")
        normalised_models.append(model)

    analysis = cfg.get("analysis")
    _require(isinstance(analysis, dict), "config: missing [analysis] table")
    _reject_unknown_keys(analysis, _ANALYSIS_KEYS, "[analysis]")
    primary = analysis.get("primary")
    _require(isinstance(primary, list) and primary, "config: [analysis].primary must be a non-empty list")
    for item in primary:
        _require(item in PRIMARY_COMPARISONS,
                 f"config: [analysis].primary: unknown comparison {item!r} (expected among {list(PRIMARY_COMPARISONS)})")
    alpha = analysis.get("alpha")
    _require(_is_number(alpha) and 0 < alpha < 1, f"config: [analysis].alpha must be in (0, 1) (got {alpha!r})")

    return {"campaign": dict(campaign), "models": normalised_models, "analysis": dict(analysis)}


def model_by_id(cfg: Mapping[str, object], model_id: str) -> Dict[str, object]:
    for model in cfg["models"]:
        if model["id"] == model_id:
            return model
    raise KeyError(model_id)


def cell_opponents(model: Mapping[str, object]) -> Tuple[str, ...]:
    """The opponents a model's cells are played against (the anchor only plays pokerlm)."""
    return ANCHOR_OPPONENTS if model["size"] == "anchor" else OPPONENTS


def reservation_bound_usd(campaign: Mapping[str, object], model: Mapping[str, object]) -> float:
    """Documented UPPER bound of what one duplicate pair can cost:
    `2 * decisions_max_per_deal * (input_tokens_max_per_call * p_in + max_tokens * p_out) / 1e6`
    (two deals, each at most `decisions_max_per_deal` LLM decisions, each decision
    at most one call here — the retry is a second call, covered by the
    `decisions_max_per_deal` measure, see the config file)."""
    per_call = (
        campaign["input_tokens_max_per_call"] * model["input_usd_per_mtok"]
        + campaign["max_tokens"] * model["output_usd_per_mtok"]
    ) / _PER_MILLION
    return 2 * campaign["decisions_max_per_deal"] * per_call


def pair_reservation_usd(campaign: Mapping[str, object], model: Mapping[str, object]) -> float:
    """What the gate reserves before a pair: the model's `reservation_pair_usd`
    (set after the pilot) when present, else the documented upper bound."""
    if "reservation_pair_usd" in model:
        return float(model["reservation_pair_usd"])
    return reservation_bound_usd(campaign, model)


def cell_id(model_id: str, opponent: str) -> str:
    return f"{model_id}|{opponent}"


def pair_key(run_id: str, model_id: str, seed: int, opponent: str) -> str:
    """The ledger key of one duplicate pair. It carries the `run_id` of the
    fragment, so that the same pair played by two runs (the pilot, then the main
    run, on seeds that overlap) never cancels out in the ledger."""
    return f"{run_id}|{model_id}|{seed}|{opponent}"


# ── Hashes recorded with every cell ───────────────────────────────────────────


def code_sha256() -> str:
    """SHA-256 of the sources that decide what a cell measures —
    `pokerlm/league/*.py` and `pokerlm/llm/*.py`, hashed in name order — never
    a VCS revision (a dirty tree would then lie)."""
    root = Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()
    for package in ("league", "llm"):
        for path in sorted((root / package).glob("*.py")):
            digest.update(f"{package}/{path.name}\n".encode("utf-8"))
            digest.update(path.read_bytes())
            digest.update(b"\n")
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ── Ledger ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class LedgerState:
    """What the ledger says at one instant."""

    campaign_spent: float
    cell_spent: float
    open_reserves: Dict[Tuple[str, str], float]
    settled_by_pair: Dict[Tuple[str, str], float]


def _fold(rows: Iterable[Mapping[str, object]], cell: str) -> LedgerState:
    settled_total = 0.0
    cell_settled = 0.0
    open_reserves: Dict[Tuple[str, str], float] = {}
    settled_by_pair: Dict[Tuple[str, str], float] = {}
    for row in rows:
        key = (str(row.get("cell")), str(row.get("pair_key")))
        usd = float(row.get("usd", 0.0))
        if row.get("kind") == LEDGER_RESERVE:
            open_reserves[key] = open_reserves.get(key, 0.0) + usd
        elif row.get("kind") == LEDGER_SETTLE:
            settled_total += usd
            settled_by_pair[key] = settled_by_pair.get(key, 0.0) + usd
            if key[0] == cell:
                cell_settled += usd
            open_reserves.pop(key, None)
    campaign_spent = settled_total + sum(open_reserves.values())
    cell_spent = cell_settled + sum(v for (c, _), v in open_reserves.items() if c == cell)
    return LedgerState(campaign_spent, cell_spent, open_reserves, settled_by_pair)


class Ledger:
    """The cumulative spend ledger (module docstring §). One instance per
    process; every operation re-reads the file under the lock, so concurrent
    processes see each other."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.touch(exist_ok=True)
        self._warned_lines: set = set()

    @property
    def path(self) -> Path:
        return self._path

    def _read(self, fh) -> List[dict]:
        fh.seek(0)
        rows: List[dict] = []
        lines = fh.read().splitlines()
        for number, raw in enumerate(lines, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except ValueError:
                if number != len(lines) and number not in self._warned_lines:  # a torn LAST line is expected
                    self._warned_lines.add(number)  # once per process: every ledger call re-reads the file
                    print(f"pokerlm league: WARN {self._path}:{number}: unreadable ledger line ignored "
                          "(its spend, if any, is NOT counted)", file=sys.stderr)
                continue  # never fatal
            if isinstance(row, dict):
                rows.append(row)
        return rows

    def _append(self, fh, row: Mapping[str, object]) -> None:
        fh.seek(0, 2)
        if fh.tell() > 0:
            fh.seek(fh.tell() - 1)
            if fh.read(1) != "\n":  # heal a torn last line so the new row starts on its own line
                fh.write("\n")
        fh.seek(0, 2)
        fh.write(json.dumps(dict(row), sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())

    def _locked(self):
        fh = open(self._path, "r+", encoding="utf-8")
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        return fh

    def state(self, cell: str) -> LedgerState:
        fh = self._locked()
        try:
            return _fold(self._read(fh), cell)
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            fh.close()

    def try_reserve(
        self,
        cell: str,
        pair_key: str,
        usd: float,
        *,
        campaign_cap_usd: Optional[float],
        cell_cap_usd: Optional[float],
    ) -> Tuple[bool, LedgerState]:
        """The gate: atomically refuse (`False`) when `spent + usd` exceeds the
        campaign cap or the cell cap, else append the reservation. Returns the
        state BEFORE the reservation (what the pair itself must stay under)."""
        fh = self._locked()
        try:
            state = _fold(self._read(fh), cell)
            if campaign_cap_usd is not None and state.campaign_spent + usd > campaign_cap_usd:
                return False, state
            if cell_cap_usd is not None and state.cell_spent + usd > cell_cap_usd:
                return False, state
            self._append(fh, {"kind": LEDGER_RESERVE, "cell": cell, "pair_key": pair_key, "usd": usd})
            return True, state
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            fh.close()

    def settle(self, cell: str, pair_key: str, usd: float) -> None:
        fh = self._locked()
        try:
            self._append(fh, {"kind": LEDGER_SETTLE, "cell": cell, "pair_key": pair_key, "usd": float(usd)})
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            fh.close()

    def settle_orphans(
        self, cell: str, journal_cost_by_pair: Mapping[str, float], pair_keys: Iterable[str]
    ) -> List[str]:
        """On resumption of a cell: every reservation of `cell` without a
        settlement (the process died mid-pair) is settled at what the journal
        says that pair cost, minus what was already settled for the same pair
        (a replayed pair). ONLY the reservations whose `pair_key` is in
        `pair_keys` (the pairs of the calling run) are touched: the open
        reservation of another fragment of the same cell may belong to a live
        process. Returns the pair keys settled."""
        mine = set(pair_keys)
        fh = self._locked()
        try:
            state = _fold(self._read(fh), cell)
            done: List[str] = []
            for (row_cell, pair_key) in sorted(state.open_reserves):
                if row_cell != cell or pair_key not in mine:
                    continue
                already = state.settled_by_pair.get((row_cell, pair_key), 0.0)
                usd = max(0.0, float(journal_cost_by_pair.get(pair_key, 0.0)) - already)
                self._append(fh, {"kind": LEDGER_SETTLE, "cell": cell, "pair_key": pair_key, "usd": usd})
                done.append(pair_key)
            return done
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            fh.close()


# ── Cell summary (always recomputed from the whole journal) ───────────────────


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (deterministic, no interpolation)."""
    if not sorted_values:
        return 0.0
    rank = max(1, -(-len(sorted_values) * q // 100))  # ceil
    return float(sorted_values[int(rank) - 1])


def summarise_rows(rows: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    """Counters of a cell, computed from EVERY line of its journal — superseded
    `aborted` lines included, because their cost was really spent — never from
    process-local counters. Used for `meta.json`, `status.json` and the pilot
    projection alike."""
    calls = [call for row in rows for call in row.get("calls", [])]
    latencies = sorted(float(call.get("latency_s", 0.0)) for call in calls)
    usage_total = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    for call in calls:
        for key in usage_total:
            usage_total[key] += int(call.get("usage", {}).get(key, 0) or 0)
    answered = [c for c in calls if c.get("outcome") != "error"]
    last: Dict[str, Mapping[str, object]] = {}
    for row in rows:
        last[row["idempotency_key"]] = row
    by_seed: Dict[int, List[str]] = {}
    for row in last.values():
        by_seed.setdefault(row["seed"], []).append(row["status"])
    return {
        "pairs": len({row["seed"] for row in rows}),
        "pairs_ok": sum(1 for statuses in by_seed.values() if all(s == "ok" for s in statuses)),
        "lines": len(rows),
        "aborted_lines": sum(1 for row in rows if row.get("status") == "aborted"),
        "calls": len(calls),
        "returned_models": sorted({str(c["model"]) for c in calls if c.get("model")}),
        "usage": usage_total,
        "cost_usd": float(sum((float(row.get("cost_usd", 0.0)) for row in rows), 0.0)),
        "latency_total_s": float(sum(latencies)),
        "latency_p50_s": _percentile(latencies, 50),
        "latency_p95_s": _percentile(latencies, 95),
        "rate_limit_429": sum(1 for c in calls if c.get("http_status") == 429),
        "off_format_calls": sum(1 for c in answered if c.get("outcome") in ("off_format", "fallback")),
        "answered_calls": len(answered),
        "error_calls": len(calls) - len(answered),
    }


__all__ = [
    "SIZES",
    "PROVIDERS",
    "OPPONENTS",
    "PRIMARY_COMPARISONS",
    "ConfigError",
    "validate_config",
    "model_by_id",
    "cell_opponents",
    "reservation_bound_usd",
    "pair_reservation_usd",
    "cell_id",
    "pair_key",
    "code_sha256",
    "file_sha256",
    "LedgerState",
    "Ledger",
    "summarise_rows",
]
