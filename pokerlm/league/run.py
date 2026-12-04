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
with `pokerlm.llm.pricing.MODEL_IDS`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

from pokerlm.llm.budget import BudgetTracker
from pokerlm.llm.client import (
    REASONING_OFF_EXTRA_BODY,
    AnthropicClient,
    make_deepseek_client,
    make_openrouter_client,
)
from pokerlm.llm.keys import default_env_path, load_dotenv
from pokerlm.llm.pricing import ANTHROPIC_MODEL_ID, DEEPSEEK_MODEL_ID, MODEL_IDS, get_pricing
from pokerlm.llm.runlog import RunLog
from pokerlm.llm.spendlog import record_anthropic_spend

from .agents import AlwaysFoldAgent, LLMAgent, PokerLMAgent, RandomLegalAgent
from .match import (
    ORIENTATION_DIRECT,
    ORIENTATION_MIRROR,
    STATUS_ABORTED,
    play_deal,
    play_duplicate,
)
from .prompt import SYSTEM_PROMPT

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


def _make_client(model_id: str):
    """Builds the model's client. `reasoning_off=True` as soon as `model_id`
    is in `REASONING_OFF_EXTRA_BODY` (single registry, see
    `pokerlm/llm/client.py`) — never a second list duplicated
    here. `openai/gpt-oss-120b` is not in it: it is recovered through
    `--max-tokens` alone."""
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
        default=DEFAULT_DEALS,
        help=f"number of duplicate PAIRS per model (2 hands/pair) — default: {DEFAULT_DEALS}",
    )
    parser.add_argument(
        "--seed-base",
        type=int,
        default=DEFAULT_SEED_BASE,
        help=f"first seed of the common, frozen list of seeds — default: {DEFAULT_SEED_BASE}",
    )
    parser.add_argument("--cap-usd-deepseek", type=float, default=DEFAULT_CAP_USD_DEEPSEEK)
    parser.add_argument("--cap-usd-openrouter", type=float, default=DEFAULT_CAP_USD_OPENROUTER)
    parser.add_argument("--cap-usd-anthropic", type=float, default=DEFAULT_CAP_USD_ANTHROPIC)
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
        "--play-witnesses",
        action="store_true",
        help="plays the free controls (always-fold, random-legal) against PokerLM LOCALLY "
        "(zero network, zero cost), on the same --seed-base/--deals as the network run — "
        "mode separate from --report",
    )


def _run_report(args: argparse.Namespace) -> int:
    """PURE mode — see the module docstring §. Imports neither `torch` nor the
    network clients: callable even without a checkpoint, without a key, offline.
    Delegates the computation to `pokerlm.league.report`."""
    from .report import build_report, format_report_table

    report_dir = Path(args.report)
    if not report_dir.is_dir():
        print(f"(directory missing: {report_dir})")
        return 0
    report = build_report(report_dir)
    print(format_report_table(report))
    return 0


def _make_witness_agent(name: str, seed: int):
    if name == WITNESS_ALWAYS_FOLD:
        return AlwaysFoldAgent()
    if name == WITNESS_RANDOM_LEGAL:
        return RandomLegalAgent(seed)
    raise ValueError(f"unknown control: {name!r} (expected among {WITNESS_MODELS})")


def _run_witnesses(args: argparse.Namespace) -> int:
    """`--play-witnesses` — see the module docstring §. Zero network, zero
    cost: only `torch` (PokerLM) is loaded."""
    if args.deals < 1:
        print(f"pokerlm league: --deals must be >= 1 (got {args.deals})", file=sys.stderr)
        return 2

    from pokerlm.sample import resolve_model  # deferred import: torch only here

    device = "cpu"
    model, origin = resolve_model(args.checkpoint, args.seed_base, device)
    print(f"PokerLM : {origin}", flush=True)

    seeds = [args.seed_base + i for i in range(args.deals)]
    out_dir = Path(args.out)

    for witness_name in WITNESS_MODELS:
        run_log = RunLog(out_dir, f"{args.run_id}-witness-{witness_name}")
        run_log.write_manifest("", model=witness_name, provider="local")
        done_keys = run_log.already_done() if args.resume else set()

        pokerlm_agent = PokerLMAgent(model, device=device, temperature=args.temperature)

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
            witness_agent = _make_witness_agent(witness_name, seed)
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
                        "status": deal.status,
                        "abort_reason": deal.abort_reason,
                        "net_bb_llm_seat0": None if aborted else deal.net_bb[0],
                        "net_bb_llm_seat1": None if aborted else deal.net_bb[1],
                        "illegal_response_count": 0,
                        "retry_count": 0,
                        "fallback_count": 0,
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
        run_log.close()
        print(f"[{witness_name}] {played}/{len(seeds)} pair(s) played (local, 0 cost)")

    return 0


def run(args: argparse.Namespace) -> int:
    """Subcommand `python -m pokerlm league`."""
    if args.report is not None:
        return _run_report(args)

    if args.play_witnesses:
        return _run_witnesses(args)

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
            client = _make_client(model_id)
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


__all__ = [
    "PROVIDERS",
    "WITNESS_ALWAYS_FOLD",
    "WITNESS_RANDOM_LEGAL",
    "WITNESS_MODELS",
    "add_league_arguments",
    "run",
]
