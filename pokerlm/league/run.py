"""Subcommand `python -m pokerlm league` — PokerLM (the common opponent)
against each of the remote models, on duplicate deals, with shared and
frozen seeds, capped by 3 `BudgetTracker`s (one per provider) and
logged/resumable through `pokerlm.llm.runlog.RunLog`.

# The seed order is frozen and common to all models

`seeds = [seed_base, seed_base + 1, ...]`, in that order, for ALL the
models. A model that reaches its spending cap stops on a
**prefix** of this list: the comparison between models remains valid on
the intersection played, never biased by seeds that differ from one
model to another.

# The cost is tracked outside `pokerlm.league.match` — deliberately

`pokerlm.league.match.DealResult` carries no `usage` nor cost (it stays
free of any network dependency, see its docstring). Spend tracking goes through
`LLMAgent(..., on_usage=...)`: a callback called after EVERY network call,
which feeds the `BudgetTracker` of the provider concerned. `play_deal` ignores
this mechanism entirely — it only calls `agent.decide(engine, seat)`.

# `--report <dir>`: PURE mode

No network, no `torch`, no model loaded on this path — see
`pokerlm.league.report` for the computation of the ranking itself; this module
merely delegates to it.

# `--play-witnesses`: the free controls, LOCALLY — never any network

The controls (`AlwaysFoldAgent`, `RandomLegalAgent`) have no LLM
provider: this mode plays them directly against PokerLM, on the SAME seeds as
the network run (`--seed-base`/`--deals`), so that `pokerlm.league.report` can
include them in the ranking (`_run_witnesses`). A mode separate from
`--report`: the latter remains a pure JSONL reader, never a launcher of
games. Logged in the same format as the network run (`idempotency_key =
"{model}|{seed}|{orientation}"`, `net_bb_llm_seat0/1`), with `model` set to
`"always-fold"` or `"random-legal"` — a vocabulary that never collides
with `pokerlm.llm.pricing.MODEL_IDS`. Every line also carries `opponent`
(`"pokerlm"`) and `actions` (`[[seat, token], ...]` of both seats), like a bench
row, so that `--verify-journals` replays it.

# `--witnesses`: the rule-based opponents

`--witnesses <list>` picks the local seats played against PokerLM among the two free controls
and the three rule-based profiles of `pokerlm.league.rulebots` (default: the two controls, whose
journals stay exactly as they were). Given a `--checkpoint-sha256`, every seat also writes
`<run_id>-witness-<name>.meta.json` (clock, hashes of the checkpoint / code / evaluator /
pre-registration, parameters and counts); a profile requires it, together with `--checkpoint` and the
pre-registration (`--preregistration`, `--preregistration-commit`). Every usage error is a
`return 2` that names the option or the value at fault, and comes before anything is imported
from `torch` or opened. `--report <dir> --vs-pokerlm` is the matching PURE report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy

from pokerlm import __version__ as PACKAGE_VERSION
from pokerlm.llm.budget import BudgetTracker, cost_usd
from pokerlm.llm.client import (
    REASONING_OFF_EXTRA_BODY,
    AnthropicClient,
    make_deepseek_client,
    make_openrouter_client,
)
from pokerlm.llm.keys import default_env_path, load_dotenv
from pokerlm.llm.pricing import ANTHROPIC_MODEL_ID, DEEPSEEK_MODEL_ID, MODEL_IDS, ModelPricing, get_pricing
from pokerlm.llm.runlog import RunLog
from pokerlm.llm.spendlog import record_anthropic_spend

from . import bench
from .agents import AlwaysFoldAgent, LLMAgent, LLMUnavailableError, PokerLMAgent, RandomLegalAgent
from .campaign import (
    OPPONENTS,
    ConfigError,
    Ledger,
    cell_id,
    code_sha256,
    file_sha256,
    model_by_id,
    pair_key as ledger_pair_key,
    pair_reservation_usd,
    summarise_rows,
    validate_config,
)
from .match import (
    ORIENTATION_DIRECT,
    ORIENTATION_MIRROR,
    STATUS_ABORTED,
    play_deal,
    play_duplicate,
)
from .prompt import SYSTEM_PROMPT
from .rulebots import PROFILE_PARAMS, PROFILES, RuleBotAgent, params_sha256

DEFAULT_OUT_DIR = Path("data/token-maxing/league")
DEFAULT_RUN_ID = "league"
DEFAULT_DEALS = 20
DEFAULT_SEED_BASE = 0
DEFAULT_CAP_USD_DEEPSEEK = 1.0
DEFAULT_CAP_USD_OPENROUTER = 5.0
DEFAULT_CAP_USD_ANTHROPIC = 4.0

#: Closed vocabulary of the league's 3 providers — see
#: `pokerlm.llm.keys.KEY_NAMES` / `pokerlm.llm.pricing.MODEL_IDS`.
PROVIDERS = ("deepseek", "openrouter", "anthropic")

#: Closed vocabulary of the free controls playable by `--play-witnesses` —
#: never in `pokerlm.llm.pricing.MODEL_IDS` (no network provider).
WITNESS_ALWAYS_FOLD = "always-fold"
WITNESS_RANDOM_LEGAL = "random-legal"
WITNESS_MODELS = (WITNESS_ALWAYS_FOLD, WITNESS_RANDOM_LEGAL)

#: Everything `--witnesses` accepts: the free controls and the rule-based profiles.
WITNESS_CHOICES = WITNESS_MODELS + PROFILES


def _provider_for_model(model_id: str) -> str:
    if model_id == DEEPSEEK_MODEL_ID:
        return "deepseek"
    if model_id == ANTHROPIC_MODEL_ID:
        return "anthropic"
    return "openrouter"


def _record_usage_for_provider(
    tracker: BudgetTracker, pricing, provider: str, usage: dict
) -> float:
    """Core (testable without network) of the `on_usage` callback of `run()`:
    feeds the provider's `BudgetTracker` then, only for
    `provider == "anthropic"`, also feeds the local spend counter
    (`pokerlm/llm/spendlog.py`) — the only provider without a balance API.
    Returns the cost of THIS call."""
    cost = tracker.record(usage, pricing)
    if provider == "anthropic":
        record_anthropic_spend(cost)
    return cost


def _make_client(model):
    """Builds the model's client. `model` is a model id (legacy league) or a
    `[[models]]` entry of a campaign config (a dict, which also carries the
    campaign's `call_timeout_s` / `client_max_retries`).

    Legacy: `reasoning_off=True` as soon as `model_id` is in
    `REASONING_OFF_EXTRA_BODY` (single registry, see `pokerlm/llm/client.py`) —
    never a second list duplicated here. `openai/gpt-oss-120b` is not in it: it
    is recovered through `--max-tokens` alone.

    Campaign: Anthropic only, built with the explicit timeout and retries, and
    with neither `thinking` nor effort (see `AnthropicClient`)."""
    if isinstance(model, dict):
        return AnthropicClient(
            model=model["id"],
            timeout=model["call_timeout_s"],
            max_retries=model["client_max_retries"],
        )
    model_id = model
    provider = _provider_for_model(model_id)
    reasoning_off = model_id in REASONING_OFF_EXTRA_BODY
    if provider == "deepseek":
        return make_deepseek_client(model_id, reasoning_off=reasoning_off)
    if provider == "anthropic":
        return AnthropicClient(model=model_id)
    return make_openrouter_client(model_id, reasoning_off=reasoning_off)


def add_league_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help=f"comma-separated ids, among {', '.join(MODEL_IDS)} (default: all 8)",
    )
    parser.add_argument(
        "--deals",
        type=int,
        default=None,
        help=f"number of duplicate PAIRS per model (2 hands/pair) — default: {DEFAULT_DEALS} "
        "(with --config: [campaign].pairs)",
    )
    parser.add_argument(
        "--seed-base",
        type=int,
        default=None,
        help=f"first seed of the common, frozen list of seeds — default: {DEFAULT_SEED_BASE} "
        "(with --config: [campaign].seed_base)",
    )
    parser.add_argument("--cap-usd-deepseek", type=float, default=None,
                        help=f"per-process cap, legacy league only — default: {DEFAULT_CAP_USD_DEEPSEEK}")
    parser.add_argument("--cap-usd-openrouter", type=float, default=None,
                        help=f"per-process cap, legacy league only — default: {DEFAULT_CAP_USD_OPENROUTER}")
    parser.add_argument("--cap-usd-anthropic", type=float, default=None,
                        help=f"per-process cap, legacy league only — default: {DEFAULT_CAP_USD_ANTHROPIC}")
    parser.add_argument(
        "--out",
        type=str,
        default=str(DEFAULT_OUT_DIR),
        help=f"directory of the logs — default: {DEFAULT_OUT_DIR}",
    )
    parser.add_argument("--run-id", type=str, default=DEFAULT_RUN_ID)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resumes an existing run under --out (idempotent via pokerlm.llm.runlog.already_done)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="PokerLM checkpoint — default: the most recent under runs/*/best.pt",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="PokerLM sampling temperature (default: 0.8)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16,
        help="max_tokens of the LLM calls — PARAMETER to calibrate on a real measurement (two of the 8 models "
        "return an empty text below a certain threshold)",
    )
    parser.add_argument("--env-path", type=str, default=str(default_env_path()))
    parser.add_argument(
        "--report",
        type=str,
        default=None,
        metavar="DIR",
        help="PURE mode (no network, no model loaded): reads the logs under DIR and prints "
        "the ranking (see pokerlm.league.report)",
    )
    parser.add_argument(
        "--matrix",
        action="store_true",
        help="with --report and --config: the Claude bench matrix report (player x opponent BB/100, paired "
        "comparisons, Holm-corrected primary comparisons); still PURE",
    )
    parser.add_argument(
        "--verify-journals",
        type=str,
        default=None,
        metavar="DIR",
        help="replays every journal line under DIR on the engine from its logged actions (no agent, no API, no "
        "checkpoint) and prints the OK/KO counts; exit 1 if any KO",
    )
    parser.add_argument(
        "--play-witnesses",
        action="store_true",
        help="plays the free controls (always-fold, random-legal) against PokerLM LOCALLY "
        "(zero network, zero cost), on the same --seed-base/--deals as the network run — "
        "mode separate from --report",
    )
    parser.add_argument(
        "--witnesses",
        type=str,
        default=None,
        metavar="LIST",
        help="with --play-witnesses: comma-separated seats to play against PokerLM, among "
        f"{', '.join(WITNESS_CHOICES)} (default: {', '.join(WITNESS_MODELS)}); a rule-based profile "
        "needs --checkpoint, --checkpoint-sha256 and the pre-registration options",
    )
    parser.add_argument(
        "--checkpoint-sha256",
        type=str,
        default=None,
        metavar="HEX",
        help="with --play-witnesses: the SHA-256 the --checkpoint must have; also writes one meta.json per seat",
    )
    parser.add_argument(
        "--preregistration",
        type=str,
        default=None,
        metavar="PATH",
        help="with --play-witnesses: the committed pre-registration file, hashed into the meta.json",
    )
    parser.add_argument(
        "--preregistration-commit",
        type=str,
        default=None,
        metavar="SHA40",
        help="with --play-witnesses: the 40-hex commit that holds the pre-registration",
    )
    parser.add_argument(
        "--vs-pokerlm",
        action="store_true",
        help="with --report: the rule-based opponents' report, from PokerLM's side (Holm over the profiles, "
        "chain control, sensitivity to excluded seeds); still PURE",
    )
    bench_group = parser.add_argument_group(
        "campaign mode (Claude bench)",
        "Everything below needs --config. Without it the league behaves exactly as before.",
    )
    bench_group.add_argument(
        "--config",
        type=str,
        default=None,
        metavar="TOML",
        help="campaign configuration (models, prices, caps, frozen parameters); enables the campaign mode",
    )
    bench_group.add_argument(
        "--opponent",
        choices=OPPONENTS,
        default=None,
        help="seat facing the LLM: pokerlm (default), always-fold or random-legal; cells are written "
        "under <out>/vs-<opponent>/",
    )
    bench_group.add_argument(
        "--ledger",
        type=str,
        default=None,
        metavar="JSONL",
        help="cumulative spend ledger shared by every process, resumption and cell of the campaign "
        "(required with --config unless --estimate)",
    )
    bench_group.add_argument(
        "--budget-usd",
        type=float,
        default=None,
        help="CAMPAIGN spending cap in USD, checked against the ledger before every pair",
    )
    bench_group.add_argument(
        "--stop-at",
        type=str,
        default=None,
        metavar="ISO8601",
        help="stop cleanly between two pairs once this instant has passed; must carry a UTC offset "
        "(e.g. 2030-01-01T22:30:00+01:00)",
    )
    bench_group.add_argument(
        "--estimate",
        action="store_true",
        help="print the per-cell cost upper bounds as JSON and exit (no client, no torch, no network)",
    )
    bench_group.add_argument(
        "--from-pilot",
        type=str,
        default=None,
        metavar="DIR",
        help="with --estimate: add the projection read from the meta.json files of a pilot run under DIR",
    )


def _apply_legacy_defaults(args: argparse.Namespace) -> None:
    """The options whose parser default is `None` (so that the campaign mode can
    tell "not given" from "given") take their historical league default here."""
    for name, default in (
        ("deals", DEFAULT_DEALS),
        ("seed_base", DEFAULT_SEED_BASE),
        ("cap_usd_deepseek", DEFAULT_CAP_USD_DEEPSEEK),
        ("cap_usd_openrouter", DEFAULT_CAP_USD_OPENROUTER),
        ("cap_usd_anthropic", DEFAULT_CAP_USD_ANTHROPIC),
    ):
        if getattr(args, name, None) is None:
            setattr(args, name, default)


def _run_report(args: argparse.Namespace) -> int:
    """PURE mode — see the module docstring §. Imports neither `torch` nor the
    network clients: callable even without a checkpoint, without a key, offline.
    Delegates the computation to `pokerlm.league.report`."""
    from .report import build_report, format_report_table

    report_dir = Path(args.report)
    if getattr(args, "matrix", False):
        return _run_matrix_report(args, report_dir)
    if getattr(args, "vs_pokerlm", False):
        return _run_vs_pokerlm_report(report_dir)
    if not report_dir.is_dir():
        print(f"(directory missing: {report_dir})")
        return 0
    report = build_report(report_dir)
    print(format_report_table(report))
    return 0


def _run_vs_pokerlm_report(report_dir: Path) -> int:
    """`--report DIR --vs-pokerlm` — PURE like `--report`: the rule-based opponents against PokerLM."""
    from .report import VsPokerLMError, format_vs_pokerlm_report

    if not report_dir.is_dir():
        return _fail(f"--report: directory missing: {report_dir}")
    try:
        text = format_vs_pokerlm_report(report_dir)
    except VsPokerLMError as exc:
        return _fail(f"--vs-pokerlm: {exc}")
    print(text)
    return 0


def _run_matrix_report(args: argparse.Namespace, report_dir: Path) -> int:
    """`--report DIR --matrix` — PURE like `--report`: reads the journals and the
    campaign configuration, prints the matrix and the pre-registered comparisons."""
    from .bench import journal_files
    from .report import format_matrix_report, load_analysis_config

    if getattr(args, "config", None) is None:
        return _fail("--matrix needs --config (the registered models, sizes and primary comparisons)")
    try:
        config = load_analysis_config(Path(args.config).read_text(encoding="utf-8"))
    except (OSError, ConfigError) as exc:
        return _fail(f"--config: {exc}")
    if not report_dir.is_dir() or not journal_files(report_dir):
        return _fail(f"--report: no journal found under {report_dir}")
    print(format_matrix_report(report_dir, config))
    return 0


def _run_verify_journals(args: argparse.Namespace) -> int:
    """`--verify-journals DIR` — replays every line on the engine (no agent, no
    API, no checkpoint); exit 1 if one line does not replay."""
    from .bench import format_verify, journal_files, verify_journals

    verify_dir = Path(args.verify_journals)
    if not verify_dir.is_dir() or not journal_files(verify_dir):
        return _fail(f"--verify-journals: no journal found under {verify_dir}")
    result = verify_journals(verify_dir)
    print(format_verify(result))
    return 1 if result.ko else 0


def _make_witness_agent(name: str, seed: int):
    if name == WITNESS_ALWAYS_FOLD:
        return AlwaysFoldAgent()
    if name == WITNESS_RANDOM_LEGAL:
        return RandomLegalAgent(seed)
    if name in PROFILES:
        return RuleBotAgent(name)
    raise ValueError(f"unknown witness: {name!r} (expected among {WITNESS_CHOICES})")


_SHA40 = re.compile(r"[0-9a-f]{40}")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


def _check_rule_bot_options(args: argparse.Namespace) -> Optional[int]:
    """The usage rules of `--witnesses`, the provenance options and `--vs-pokerlm` that depend on the mode
    alone. Returns `2` (message printed) or `None`. Run first, before any dispatch: an option that would
    otherwise be ignored must never fall through to the network league."""
    if getattr(args, "vs_pokerlm", False):
        if args.report is None:
            return _fail("--vs-pokerlm needs --report <dir>")
        if getattr(args, "matrix", False):
            return _fail("--vs-pokerlm cannot be combined with --matrix")
        for flag, value in (
            ("--verify-journals", args.verify_journals), ("--play-witnesses", args.play_witnesses or None),
            ("--config", getattr(args, "config", None)),
        ):
            if value is not None:
                return _fail(f"--vs-pokerlm cannot be combined with {flag}")
    given = [
        flag
        for flag, value in (
            ("--witnesses", args.witnesses),
            ("--checkpoint-sha256", args.checkpoint_sha256),
            ("--preregistration", args.preregistration),
            ("--preregistration-commit", args.preregistration_commit),
        )
        if value is not None
    ]
    if given and not args.play_witnesses:
        return _fail(f"{', '.join(given)} need(s) --play-witnesses")
    if given and getattr(args, "config", None) is not None:
        return _fail(f"{', '.join(given)} cannot be combined with --config")
    return None


def _witness_names(args: argparse.Namespace) -> Tuple[Optional[List[str]], Optional[int]]:
    """`(names, None)` from `--witnesses`, or `(None, 2)` after the message of the first fault."""
    if args.witnesses is None:
        return list(WITNESS_MODELS), None
    names = [name.strip() for name in args.witnesses.split(",")]
    for name in names:
        if name not in WITNESS_CHOICES:
            return None, _fail(f"--witnesses: unknown witness {name!r} (expected among {list(WITNESS_CHOICES)})")
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        return None, _fail(f"--witnesses: duplicate witness {repeated} (each seat is played once)")
    return names, None


def _check_provenance(args: argparse.Namespace, names: List[str]) -> Tuple[bool, Optional[int]]:
    """`(provenance, None)`: whether the run carries a provenance (meta.json), with the options it needs
    checked; or `(False, 2)` after the message of the first fault. A rule-based profile, or any
    provenance option, requires all four: the checkpoint and its hash, the pre-registration and its commit."""
    options = (
        ("--checkpoint", args.checkpoint),
        ("--checkpoint-sha256", args.checkpoint_sha256),
        ("--preregistration", args.preregistration),
        ("--preregistration-commit", args.preregistration_commit),
    )
    asked = any(name in PROFILES for name in names) or any(value is not None for _flag, value in options[1:])
    if not asked:
        return False, None
    missing = [flag for flag, value in options if value is None]
    if missing:
        return False, _fail(
            f"{', '.join(missing)} required: a rule-based profile (or any provenance option) needs "
            "--checkpoint, --checkpoint-sha256, --preregistration and --preregistration-commit"
        )
    if not _SHA256_HEX.fullmatch(args.checkpoint_sha256):
        return False, _fail("--checkpoint-sha256 must be 64 lowercase hex characters")
    if not _SHA40.fullmatch(args.preregistration_commit):
        return False, _fail("--preregistration-commit must be a 40-hex commit")
    for flag, value in (("--checkpoint", args.checkpoint), ("--preregistration", args.preregistration)):
        if not Path(value).is_file():
            return False, _fail(f"{flag}: no such file: {value}")
    actual = file_sha256(Path(args.checkpoint))
    if actual != args.checkpoint_sha256:
        return False, _fail(
            f"--checkpoint-sha256 {args.checkpoint_sha256} is not the SHA-256 of --checkpoint ({actual})"
        )
    return True, None


def _utc_iso(epoch_seconds: float) -> str:
    return datetime.fromtimestamp(epoch_seconds, tz=timezone.utc).isoformat()


def _equity_sha256() -> str:
    """SHA-256 of the sources of the equity measure (`equity.py` and `eval7_c.py`), in name order."""
    root = Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()
    for name in ("equity.py", "eval7_c.py"):
        digest.update(f"{name}\n".encode("utf-8"))
        digest.update((root / name).read_bytes())
        digest.update(b"\n")
    return digest.hexdigest()


def _witness_counts(rows: List[dict]) -> Tuple[int, int]:
    """`(pairs_ok, aborted_lines)` of a journal: the last line of each key is its state."""
    last: Dict[str, dict] = {}
    for row in rows:
        key = row.get("idempotency_key")
        if isinstance(key, str):
            last[key] = row
    statuses: Dict[object, Dict[str, str]] = {}
    for row in last.values():
        statuses.setdefault(row.get("seed"), {})[row.get("orientation")] = row.get("status")
    pairs_ok = sum(
        1 for by_orientation in statuses.values()
        if by_orientation.get(ORIENTATION_DIRECT) == "ok" and by_orientation.get(ORIENTATION_MIRROR) == "ok"
    )
    return pairs_ok, sum(1 for row in last.values() if row.get("status") == STATUS_ABORTED)


def _run_witnesses(args: argparse.Namespace, clock: Callable[[], float] = time.time) -> int:
    """`--play-witnesses` — see the module docstring §. Zero network, zero
    cost: only `torch` (PokerLM) is loaded."""
    _apply_legacy_defaults(args)
    if args.deals < 1:
        print(f"pokerlm league: --deals must be >= 1 (got {args.deals})", file=sys.stderr)
        return 2
    names, failure = _witness_names(args)
    if failure is not None:
        return failure
    provenance, failure = _check_provenance(args, names)
    if failure is not None:
        return failure

    from pokerlm.sample import resolve_model  # deferred import: torch only here

    device = "cpu"
    model, origin = resolve_model(args.checkpoint, args.seed_base, device)
    if provenance and "RANDOM weights" in str(origin):
        return _fail(f"--checkpoint resolved to random weights ({origin}): a campaign never plays them")
    print(f"PokerLM : {origin}", flush=True)

    seeds = [args.seed_base + i for i in range(args.deals)]
    out_dir = Path(args.out)

    for witness_name in names:
        run_log = RunLog(out_dir, f"{args.run_id}-witness-{witness_name}")
        run_log.write_manifest("", model=witness_name, provider="local")
        done_keys = run_log.already_done() if args.resume else set()
        started_at = _utc_iso(clock())
        if args.resume and run_log.paths.meta.exists():
            started_at = json.loads(run_log.paths.meta.read_text(encoding="utf-8")).get("started_at", started_at)

        pokerlm_agent = PokerLMAgent(model, device=device, temperature=args.temperature)
        # A rule-based seat is rebuilt by nobody: `play_deal` resets it on every deal.
        profile_agent = RuleBotAgent(witness_name) if witness_name in PROFILES else None

        played = 0
        for seed in seeds:
            direct_key = f"{witness_name}|{seed}|{ORIENTATION_DIRECT}"
            mirror_key = f"{witness_name}|{seed}|{ORIENTATION_MIRROR}"
            if direct_key in done_keys and mirror_key in done_keys:
                played += 1
                continue

            # A FRESH `RandomLegalAgent` per pair, seeded on `seed` — the same
            # seed on every execution of the mode, hence the same stream of draws
            # for this pair whatever the order of the preceding pairs
            # (see the module docstring §: determinism between two runs).
            witness_agent = profile_agent if profile_agent is not None else _make_witness_agent(witness_name, seed)
            first, second = play_duplicate(seed, witness_agent, pokerlm_agent)

            for deal, key in ((first, direct_key), (second, mirror_key)):
                if key in done_keys:
                    continue
                aborted = deal.status == STATUS_ABORTED
                run_log.record(
                    key,
                    model=witness_name,
                    prompt="",
                    response_text=deal.status,
                    usage={},
                    cost_usd=0.0,
                    extra={
                        "seed": deal.seed,
                        "orientation": deal.orientation,
                        # Same fields as a bench row, so `--verify-journals` replays
                        # the line and the head-to-head comparison is auditable.
                        "opponent": "pokerlm",
                        "status": deal.status,
                        "abort_reason": deal.abort_reason,
                        "net_bb_llm_seat0": None if aborted else deal.net_bb[0],
                        "net_bb_llm_seat1": None if aborted else deal.net_bb[1],
                        "illegal_response_count": 0,
                        "retry_count": 0,
                        "fallback_count": 0,
                        "actions": [[entry.seat, entry.token] for entry in deal.action_log],
                    },
                )
            played += 1
            run_log.write_status(
                done=played,
                total=len(seeds),
                cost_usd_by_key={witness_name: 0.0},
                stop_reason=None,
                last_error=None,
            )

        run_log.write_status(
            done=played,
            total=len(seeds),
            cost_usd_by_key={witness_name: 0.0},
            stop_reason=None,
            last_error=None,
        )
        if provenance:
            pairs_ok, aborted_lines = _witness_counts(run_log.read_rows())
            meta = {
                "witness": witness_name,
                "opponent": "pokerlm",
                "started_at": started_at,
                "finished_at": _utc_iso(clock()),
                "checkpoint_sha256": args.checkpoint_sha256,
                "code_sha256": code_sha256(),
                "equity_sha256": _equity_sha256(),
                "package_version": PACKAGE_VERSION,
                "numpy_version": numpy.__version__,
                "preregistration_sha256": file_sha256(Path(args.preregistration)),
                "preregistration_commit": args.preregistration_commit,
                "seed_base": args.seed_base,
                "deals": args.deals,
                "temperature": args.temperature,
                "pairs_ok": pairs_ok,
                "aborted_lines": aborted_lines,
            }
            if profile_agent is not None:
                meta.update(
                    profile=witness_name,
                    params=dict(PROFILE_PARAMS[witness_name]),
                    params_sha256=params_sha256(),
                    evaluator=profile_agent.evaluator,
                )
            run_log.write_meta(meta)
        run_log.close()
        print(f"[{witness_name}] {played}/{len(seeds)} pair(s) played (local, 0 cost)")

    return 0


def run(
    args: argparse.Namespace,
    *,
    client_factory: Callable = _make_client,
    clock: Callable[[], float] = time.time,
) -> int:
    """Subcommand `python -m pokerlm league`.

    `client_factory(model)` builds the client of a model (the model id in the
    legacy league, its `[[models]]` entry in the campaign mode) and `clock()`
    returns epoch seconds (read for `--stop-at` only): the two seams the tests
    inject, so that nothing ever touches a network or the wall clock."""
    failure = _check_rule_bot_options(args)
    if failure is not None:
        return failure

    if getattr(args, "verify_journals", None) is not None:
        return _run_verify_journals(args)

    if getattr(args, "matrix", False) and args.report is None:
        return _fail("--matrix needs --report <dir>")

    if args.report is not None:
        return _run_report(args)

    if args.play_witnesses:
        return _run_witnesses(args, clock)

    if getattr(args, "config", None) is not None:
        return _run_campaign(args, client_factory, clock)

    campaign_only = [
        flag
        for flag, value in (
            ("--opponent", getattr(args, "opponent", None)),
            ("--ledger", getattr(args, "ledger", None)),
            ("--budget-usd", getattr(args, "budget_usd", None)),
            ("--stop-at", getattr(args, "stop_at", None)),
            ("--estimate", getattr(args, "estimate", False) or None),
            ("--from-pilot", getattr(args, "from_pilot", None)),
        )
        if value is not None
    ]
    if campaign_only:
        print(f"pokerlm league: {', '.join(campaign_only)} need(s) --config", file=sys.stderr)
        return 2

    _apply_legacy_defaults(args)

    load_dotenv(Path(args.env_path))

    model_ids: List[str] = (
        list(MODEL_IDS)
        if not args.models
        else [m.strip() for m in args.models.split(",") if m.strip()]
    )
    unknown = [m for m in model_ids if m not in MODEL_IDS]
    if unknown:
        print(
            f"pokerlm league: unknown model(s): {unknown} (expected among {list(MODEL_IDS)})",
            file=sys.stderr,
        )
        return 2
    if args.deals < 1:
        print(f"pokerlm league: --deals must be >= 1 (got {args.deals})", file=sys.stderr)
        return 2

    from pokerlm.sample import resolve_model  # deferred import: torch only here

    #: `device="cpu"` always — same reason as `pokerlm/ui/selfcheck.py`:
    #: the determinism of PokerLM's sampling stream only holds on CPU.
    device = "cpu"
    model, origin = resolve_model(args.checkpoint, args.seed_base, device)
    print(f"PokerLM : {origin}", flush=True)

    seeds = [args.seed_base + i for i in range(args.deals)]

    trackers: Dict[str, BudgetTracker] = {
        "deepseek": BudgetTracker(args.cap_usd_deepseek),
        "openrouter": BudgetTracker(args.cap_usd_openrouter),
        "anthropic": BudgetTracker(args.cap_usd_anthropic),
    }

    out_dir = Path(args.out)
    exit_code = 0

    for model_id in model_ids:
        provider = _provider_for_model(model_id)
        tracker = trackers[provider]
        pricing = get_pricing(model_id)

        run_log = RunLog(out_dir, f"{args.run_id}-{model_id.replace('/', '_')}")
        run_log.write_manifest(SYSTEM_PROMPT, model=model_id, provider=provider)
        done_keys = run_log.already_done() if args.resume else set()

        if tracker.should_stop():
            print(
                f"[{model_id}] provider {provider} already at the cap ({tracker.stop_reason}) — "
                "model skipped, common seed prefix kept for the others."
            )
            run_log.close()
            continue

        try:
            client = client_factory(model_id)
        except ValueError as exc:
            print(f"[{model_id}] {exc}", file=sys.stderr)
            run_log.close()
            exit_code = 1
            continue

        cost_this_model = 0.0

        def _on_usage(usage: dict, _tracker=tracker, _pricing=pricing, _provider=provider) -> None:
            nonlocal cost_this_model
            cost_this_model += _record_usage_for_provider(_tracker, _pricing, _provider, usage)

        llm_agent = LLMAgent(client, model_id, max_tokens=args.max_tokens, on_usage=_on_usage)
        pokerlm_agent = PokerLMAgent(model, device=device, temperature=args.temperature)

        played = 0
        stop_reason: Optional[str] = None
        last_error: Optional[str] = None

        for seed in seeds:
            if tracker.should_stop():
                stop_reason = tracker.stop_reason
                break

            direct_key = f"{model_id}|{seed}|{ORIENTATION_DIRECT}"
            mirror_key = f"{model_id}|{seed}|{ORIENTATION_MIRROR}"
            if direct_key in done_keys and mirror_key in done_keys:
                played += 1
                continue

            first = play_deal(seed, {0: llm_agent, 1: pokerlm_agent}, orientation=ORIENTATION_DIRECT)
            second = play_deal(seed, {0: pokerlm_agent, 1: llm_agent}, orientation=ORIENTATION_MIRROR)

            for deal, key in ((first, direct_key), (second, mirror_key)):
                if key in done_keys:
                    continue
                aborted = deal.status == STATUS_ABORTED
                if aborted:
                    last_error = deal.abort_reason
                # `deal.orientation` carries the seat of the AGENT of seat 0
                # in THIS orientation, never that of the LLM in particular
                # — it is `key` (which embeds the model) that identifies
                # the agent, `deal.action_log` that identifies the seat.
                run_log.record(
                    key,
                    model=model_id,
                    prompt=SYSTEM_PROMPT,
                    response_text=deal.status,
                    usage={},
                    cost_usd=0.0,
                    extra={
                        "seed": deal.seed,
                        "orientation": deal.orientation,
                        "status": deal.status,
                        "abort_reason": deal.abort_reason,
                        "net_bb_llm_seat0": None if aborted else deal.net_bb[0],
                        "net_bb_llm_seat1": None if aborted else deal.net_bb[1],
                        "illegal_response_count": deal.illegal_response_count,
                        "retry_count": deal.retry_count,
                        "fallback_count": deal.fallback_count,
                    },
                )
            played += 1
            run_log.write_status(
                done=played,
                total=len(seeds),
                cost_usd_by_key={model_id: cost_this_model},
                stop_reason=stop_reason,
                last_error=last_error,
            )

        run_log.write_status(
            done=played,
            total=len(seeds),
            cost_usd_by_key={model_id: cost_this_model},
            stop_reason=stop_reason,
            last_error=last_error,
        )
        run_log.close()
        suffix = f" — stopped ({stop_reason})" if stop_reason else ""
        print(f"[{model_id}] {played}/{len(seeds)} pair(s) played, {cost_this_model:.4f} USD{suffix}")

    return exit_code


# ── Campaign mode (`--config`) ─────────────────────────────────────────────────

#: Slack of the spend comparisons: a float sum such as 0.4 + 0.2 must not trip a
#: cap of 0.6.
_EPS = 1e-9


class PairCapExceeded(LLMUnavailableError):
    """Raised by the spend callback when a call's real cost pushes the pair past
    a cap its reservation did not cover. It aborts the deal like any
    unavailability (`pokerlm.league.match` absorbs `LLMUnavailableError`), and
    the cell then stops with `stop_reason="cap_usd"`."""


class _PairGuard:
    """Per-pair spend watcher fed by the `on_usage` callback."""

    def __init__(self, campaign_cap: Optional[float], cell_cap: Optional[float]) -> None:
        self.campaign_cap = campaign_cap
        self.cell_cap = cell_cap
        self.base_campaign = 0.0
        self.base_cell = 0.0
        self.cost = 0.0
        self.cap_hit = False

    def begin(self, state) -> None:
        self.base_campaign = state.campaign_spent
        self.base_cell = state.cell_spent
        self.cost = 0.0
        self.cap_hit = False

    def exceeded(self) -> bool:
        if self.campaign_cap is not None and self.base_campaign + self.cost > self.campaign_cap + _EPS:
            return True
        return self.cell_cap is not None and self.base_cell + self.cost > self.cell_cap + _EPS


def _fail(message: str) -> int:
    print(f"pokerlm league: {message}", file=sys.stderr)
    return 2


def _abort_reason(deal, calls: List[dict], cap_hit: bool) -> Optional[str]:
    """The abort reason that is journaled: a short closed token, never the
    provider's message (which may echo request details)."""
    if deal.status != STATUS_ABORTED:
        return None
    if cap_hit:
        return "cap_usd"
    reason = deal.abort_reason or ""
    if reason.startswith("PrefixTooLongError"):
        return "prefix_too_long"
    if reason.startswith("LLMUnavailableError"):
        status = calls[-1].get("http_status") if calls else None
        return f"provider_error http_{status}" if status else "provider_error"
    return "aborted"


def _make_opponent(opponent: str, seed: int, orientation: str, pokerlm_agent):
    if opponent == "pokerlm":
        return pokerlm_agent
    if opponent == WITNESS_ALWAYS_FOLD:
        return AlwaysFoldAgent()
    # `random-legal`: one generator per DEAL, seeded by (seed, orientation).
    return RandomLegalAgent(2 * seed + (0 if orientation == ORIENTATION_DIRECT else 1))


def _cell_meta(*, cfg, model_cfg, opponent, args_seed_base, seeds, summary, stop_reason, ckpt_sha, prompt_sha, code_sha, run_id):
    campaign = cfg["campaign"]
    return {
        "run_id": run_id,
        "model": model_cfg["id"],
        "opponent": opponent,
        "cell": cell_id(model_cfg["id"], opponent),
        "size": model_cfg["size"],
        "provider": model_cfg["provider"],
        "returned_models": summary["returned_models"],
        "input_usd_per_mtok": float(model_cfg["input_usd_per_mtok"]),
        "output_usd_per_mtok": float(model_cfg["output_usd_per_mtok"]),
        "priced_on": model_cfg["priced_on"],
        "source_note": model_cfg["source_note"],
        "default_thinking": model_cfg["default_thinking"],
        "default_effort": model_cfg["default_effort"],
        "checkpoint_sha256": ckpt_sha if opponent == "pokerlm" else None,
        "prompt_sha256": prompt_sha,
        "prompt_label": campaign["prompt_label"],
        "package_version": PACKAGE_VERSION,
        "code_sha256": code_sha,
        "seed_base": args_seed_base,
        "pairs_planned": len(seeds),
        "max_tokens": campaign["max_tokens"],
        "api_temperature_default": campaign["api_temperature_default"],
        "pokerlm_temperature": campaign["pokerlm_temperature"] if opponent == "pokerlm" else None,
        "pairs": summary["pairs"],
        "pairs_ok": summary["pairs_ok"],
        "lines": summary["lines"],
        "aborted_lines": summary["aborted_lines"],
        "calls": summary["calls"],
        "answered_calls": summary["answered_calls"],
        "error_calls": summary["error_calls"],
        "off_format_calls": summary["off_format_calls"],
        "usage": summary["usage"],
        "cost_usd": summary["cost_usd"],
        "latency_total_s": summary["latency_total_s"],
        "latency_p50_s": summary["latency_p50_s"],
        "latency_p95_s": summary["latency_p95_s"],
        "rate_limit_429": summary["rate_limit_429"],
        "stop_reason": stop_reason,
    }


def _run_campaign(args: argparse.Namespace, client_factory: Callable, clock: Callable[[], float]) -> int:
    """The campaign mode (`--config`) — see `pokerlm.league.campaign` for the
    ledger and the configuration. Everything is validated BEFORE any client,
    checkpoint or journal is touched."""
    load_dotenv(Path(args.env_path))

    for flag in ("cap_usd_deepseek", "cap_usd_openrouter", "cap_usd_anthropic"):
        if getattr(args, flag, None) is not None:
            return _fail("--cap-usd-* cannot be combined with --config: the one spending cap is --budget-usd")

    try:
        cfg = validate_config(tomllib.loads(Path(args.config).read_text(encoding="utf-8")))
    except (OSError, tomllib.TOMLDecodeError, ConfigError) as exc:
        return _fail(f"--config: {exc}")
    campaign = cfg["campaign"]

    opponent = getattr(args, "opponent", None) or "pokerlm"
    if opponent not in OPPONENTS:
        return _fail(f"unknown --opponent {opponent!r} (expected among {list(OPPONENTS)})")
    pairs = args.deals if args.deals is not None else campaign["pairs"]
    seed_base = args.seed_base if args.seed_base is not None else campaign["seed_base"]
    if pairs < 1:
        return _fail(f"--deals must be >= 1 (got {pairs})")

    if getattr(args, "estimate", False):
        if getattr(args, "from_pilot", None):
            result = bench.estimate_from_pilot(cfg, Path(args.from_pilot), pairs)
        else:
            result = bench.estimate(cfg, pairs)
        print(json.dumps(result, sort_keys=True, indent=2))
        return 0
    if getattr(args, "from_pilot", None):
        return _fail("--from-pilot needs --estimate")

    config_ids = [m["id"] for m in cfg["models"]]
    model_ids = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else list(config_ids)
    unknown = [m for m in model_ids if m not in config_ids]
    if unknown:
        return _fail(f"unknown model(s) {unknown}: not in the campaign config (expected among {config_ids})")

    deadline: Optional[float] = None
    if args.stop_at is not None:
        try:
            stop_at = datetime.fromisoformat(args.stop_at)
        except ValueError:
            return _fail(f"--stop-at {args.stop_at!r} is not an ISO-8601 instant")
        if stop_at.tzinfo is None:
            return _fail(f"--stop-at {args.stop_at!r} has no UTC offset (write e.g. 2030-01-01T22:30:00+01:00)")
        deadline = stop_at.timestamp()

    campaign_cap = getattr(args, "budget_usd", None)
    if campaign_cap is not None and not campaign_cap > 0:
        return _fail(f"--budget-usd must be > 0 (got {campaign_cap})")
    if getattr(args, "ledger", None) is None:
        return _fail("--ledger is required with --config (the cumulative spend ledger)")
    if campaign_cap is None:
        return _fail("--budget-usd is required with --config (the campaign spending cap); --estimate alone needs none")

    ckpt_sha: Optional[str] = None
    pokerlm_model = None
    if opponent == "pokerlm":
        if args.checkpoint is None:
            return _fail("--checkpoint is required when pokerlm plays (no fallback to untrained weights or to runs/)")
        ckpt_path = Path(args.checkpoint)
        if ckpt_path.is_dir():
            return _fail("--checkpoint is a directory: it expects the .pt file itself")
        if not ckpt_path.is_file():
            return _fail("--checkpoint does not name an existing file")
        ckpt_sha = file_sha256(ckpt_path)
        if ckpt_sha != campaign["checkpoint_sha256"]:
            return _fail(
                f"--checkpoint SHA-256 {ckpt_sha[:12]}… differs from [campaign].checkpoint_sha256 "
                f"{campaign['checkpoint_sha256'][:12]}…"
            )

    out_dir = Path(args.out)
    cell_dir = out_dir / f"vs-{opponent}"
    if not args.resume:
        for model_id in model_ids:
            existing = cell_dir / f"{args.run_id}-{model_id.replace('/', '_')}.jsonl"
            if existing.exists() and existing.stat().st_size > 0:
                return _fail(f"a journal already exists for {model_id} under this --run-id: use --resume, or another --run-id/--out")

    if opponent == "pokerlm":
        from pokerlm.sample import resolve_model  # deferred import: torch only here

        pokerlm_model, _origin = resolve_model(str(ckpt_path), seed_base, "cpu")
        print(f"PokerLM : checkpoint sha256 {ckpt_sha[:12]}…", flush=True)

    ledger = Ledger(Path(args.ledger))
    seeds = [seed_base + i for i in range(pairs)]
    prompt_sha = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    code_sha = code_sha256()

    for model_id in model_ids:
        model_cfg = model_by_id(cfg, model_id)
        stop_reason, code = _run_cell(
            args=args, cfg=cfg, model_cfg=model_cfg, opponent=opponent, seeds=seeds, seed_base=seed_base,
            pokerlm_model=pokerlm_model, ledger=ledger, deadline=deadline, clock=clock,
            client_factory=client_factory, campaign_cap=campaign_cap, ckpt_sha=ckpt_sha,
            prompt_sha=prompt_sha, code_sha=code_sha, cell_dir=cell_dir,
        )
        if stop_reason == "provider_error":
            print(f"pokerlm league: circuit breaker tripped on {model_id}: stopping the whole run", file=sys.stderr)
            return 3
        if code:
            return code
    return 0


def _run_cell(*, args, cfg, model_cfg, opponent, seeds, seed_base, pokerlm_model, ledger, deadline, clock,
              client_factory, campaign_cap, ckpt_sha, prompt_sha, code_sha, cell_dir):
    """Plays one cell (a model against an opponent) pair by pair. Returns
    `(stop_reason, exit_code)`. Per pair, in this order: skip it if its keys are
    already done; stop if the deadline passed; pass the ledger gate (reserve);
    play the deals not yet journaled, journaling each as it ends; settle the
    ledger with the cost really journaled; refresh `status`/`meta` from the whole
    journal; apply the circuit breaker."""
    campaign = cfg["campaign"]
    model_id = model_cfg["id"]
    cell = cell_id(model_id, opponent)
    cell_cap = model_cfg.get("cell_cap_usd")
    reservation = pair_reservation_usd(campaign, model_cfg)
    pricing = ModelPricing(float(model_cfg["input_usd_per_mtok"]), float(model_cfg["output_usd_per_mtok"]))
    run_id = f"{args.run_id}-{model_id.replace('/', '_')}"

    run_log = RunLog(cell_dir, run_id)
    try:
        run_log.write_manifest(SYSTEM_PROMPT, model=model_id, provider=model_cfg["provider"], opponent=opponent)
        journal: List[dict] = run_log.read_rows()
        done_keys = run_log.already_done(replay_aborted=True) if args.resume else set()

        # A previous process that died mid-pair left reservations without settlement:
        # settle them at what the journal says those pairs cost.
        # Only the pairs of THIS run: the open reservation of another fragment of the
        # same cell (or of the pilot) may belong to a live process.
        cost_by_pair: Dict[str, float] = {}
        for row in journal:
            key_of_pair = ledger_pair_key(run_id, model_id, row["seed"], opponent)
            cost_by_pair[key_of_pair] = cost_by_pair.get(key_of_pair, 0.0) + float(row.get("cost_usd", 0.0))
        ledger.settle_orphans(cell, cost_by_pair, [ledger_pair_key(run_id, model_id, seed, opponent) for seed in seeds])

        try:
            client = client_factory({**model_cfg, "call_timeout_s": campaign["call_timeout_s"],
                                     "client_max_retries": campaign["client_max_retries"]})
        except (ValueError, ImportError) as exc:
            print(f"[{model_id}] {exc}", file=sys.stderr)
            return None, 1

        guard = _PairGuard(campaign_cap, cell_cap)

        def _on_usage(usage: dict) -> None:
            guard.cost += cost_usd(usage, pricing)
            if guard.exceeded():
                guard.cap_hit = True
                raise PairCapExceeded("the pair's real cost passed a spending cap")

        llm_agent = LLMAgent(client, model_id, max_tokens=campaign["max_tokens"], on_usage=_on_usage, record_calls=True)
        pokerlm_agent = (
            PokerLMAgent(pokerlm_model, device="cpu", temperature=campaign["pokerlm_temperature"])
            if opponent == "pokerlm"
            else None
        )

        stop_reason: Optional[str] = None
        last_error: Optional[str] = None
        consecutive_provider_aborts = 0

        def _write_outputs(final_reason: Optional[str]) -> None:
            summary = summarise_rows(journal)
            run_log.write_status(
                done=summary["pairs_ok"], total=len(seeds),
                cost_usd_by_key={model_id: summary["cost_usd"]}, stop_reason=final_reason, last_error=last_error,
            )
            run_log.write_meta(_cell_meta(
                cfg=cfg, model_cfg=model_cfg, opponent=opponent, args_seed_base=seed_base, seeds=seeds,
                summary=summary, stop_reason=final_reason, ckpt_sha=ckpt_sha, prompt_sha=prompt_sha,
                code_sha=code_sha, run_id=run_id,
            ))

        model_mismatch_warned = False

        def _journal_deal(key: str, deal, calls: List[dict], cap_hit: bool) -> dict:
            nonlocal model_mismatch_warned
            for call in calls:
                call["cost_usd"] = cost_usd(call["usage"], pricing)
                returned = call.get("model")
                if returned and returned != model_id and not model_mismatch_warned:
                    model_mismatch_warned = True  # once per run
                    print(f"[{model_id}] WARN the provider answered with model {returned!r}, not the requested "
                          f"{model_id!r} (recorded per call in the journal; the run continues)", file=sys.stderr)
            usage = {k: sum(int(c["usage"].get(k, 0) or 0) for c in calls)
                     for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
            cost = float(sum((c["cost_usd"] for c in calls), 0.0))
            aborted = deal.status == STATUS_ABORTED
            reason = _abort_reason(deal, calls, cap_hit)
            extra = {
                "seed": deal.seed,
                "orientation": deal.orientation,
                "opponent": opponent,
                "status": deal.status,
                "abort_reason": reason,
                "net_bb_llm_seat0": None if aborted else deal.net_bb[0],
                "net_bb_llm_seat1": None if aborted else deal.net_bb[1],
                "illegal_response_count": deal.illegal_response_count,
                "retry_count": deal.retry_count,
                "fallback_count": deal.fallback_count,
                "actions": [[entry.seat, entry.token] for entry in deal.action_log],
                "calls": calls,
            }
            run_log.record(key, model=model_id, prompt=SYSTEM_PROMPT, response_text=deal.status,
                           usage=usage, cost_usd=cost, extra=extra)
            row = {"idempotency_key": key, "model": model_id, "usage": usage, "cost_usd": cost, **extra}
            journal.append(row)
            return row

        for seed in seeds:
            direct_key = f"{model_id}|{seed}|{ORIENTATION_DIRECT}"
            mirror_key = f"{model_id}|{seed}|{ORIENTATION_MIRROR}"
            todo = [(o, k) for o, k in ((ORIENTATION_DIRECT, direct_key), (ORIENTATION_MIRROR, mirror_key))
                    if k not in done_keys]
            if not todo:
                continue
            if deadline is not None and clock() >= deadline:
                stop_reason = "deadline"
                break
            pair_key = ledger_pair_key(run_id, model_id, seed, opponent)
            admitted, state = ledger.try_reserve(
                cell, pair_key, reservation, campaign_cap_usd=campaign_cap, cell_cap_usd=cell_cap)
            if not admitted:
                stop_reason = "cap_usd"
                break
            guard.begin(state)
            written: List[dict] = []
            try:
                for orientation, key in todo:
                    if guard.cap_hit:  # the pair stopped on a cap: its remaining deals are journaled, not played
                        from .match import DealResult

                        skipped = DealResult(seed=seed, orientation=orientation, hole_cards=[], board=[], action_log=[],
                                             net_bb=[0.0, 0.0], winner_seat=None, went_to_showdown=False, cpn_lines=[],
                                             status=STATUS_ABORTED, abort_reason="not played")
                        written.append(_journal_deal(key, skipped, [], True))
                        continue
                    llm_agent.drain_calls()
                    opp = _make_opponent(opponent, seed, orientation, pokerlm_agent)
                    seats = {0: llm_agent, 1: opp} if orientation == ORIENTATION_DIRECT else {0: opp, 1: llm_agent}
                    deal = play_deal(seed, seats, orientation=orientation)
                    written.append(_journal_deal(key, deal, llm_agent.drain_calls(), guard.cap_hit))
            except BaseException:
                ledger.settle(cell, pair_key, sum((r["cost_usd"] for r in written), 0.0))
                raise
            ledger.settle(cell, pair_key, float(sum((r["cost_usd"] for r in written), 0.0)))

            reasons = [r["abort_reason"] for r in written if r["status"] == STATUS_ABORTED]
            if reasons:
                last_error = reasons[-1]
            if guard.cap_hit:
                stop_reason = "cap_usd"
            elif any(str(reason).startswith("provider_error") for reason in reasons):
                consecutive_provider_aborts += 1
                if consecutive_provider_aborts >= campaign["circuit_breaker_k"]:
                    stop_reason = "provider_error"
            else:
                consecutive_provider_aborts = 0
            _write_outputs(None if stop_reason is None else stop_reason)
            if stop_reason is not None:
                break

        final_reason = stop_reason or "completed"
        _write_outputs(final_reason)
        summary = summarise_rows(journal)
        print(f"[{model_id}] vs {opponent}: {summary['pairs']}/{len(seeds)} pair(s) journaled, "
              f"{summary['cost_usd']:.4f} USD — {final_reason}")
        return stop_reason, 0
    finally:
        run_log.close()


__all__ = [
    "PROVIDERS",
    "WITNESS_ALWAYS_FOLD",
    "WITNESS_RANDOM_LEGAL",
    "WITNESS_MODELS",
    "add_league_arguments",
    "run",
]
