"""Subcommand `python -m pokerlm llm-preflight` — the ONLY place in the
"token-maxing" module that is allowed to touch the network while no league
is running: it checks that the 3 keys are set, reads the 2 balances
available through an API (DeepSeek, OpenRouter — Anthropic exposes none)
and pings the 8 model ids with a
one-word message and a minimal `max_tokens` (cost of the order of a
thousandth of a cent, never a volume run).

Absolute rule held here: **no network call is made for a missing key** —
neither the balance of its provider nor the ping of its models. A missing
key is reported in the table, full stop.

Output: a `key | present? | balance/credits | models OK` table (one row per
key) + a detail section per model. Exit 1 if a key is missing OR if an
expected model does not answer; exit 0 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from .keys import KEY_NAMES, default_env_path, describe_all_keys, format_key_status, get_key, load_dotenv
from .pricing import ANTHROPIC_MODEL_ID, DEEPSEEK_MODEL_ID, MODEL_IDS
from .spendlog import DEFAULT_SPEND_COUNTER_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]
#: Canonical path defined in `spendlog.py` (the module that WRITES this counter) —
#: reused here as is so that reading and writing can never diverge.
LOCAL_SPEND_COUNTER_PATH = DEFAULT_SPEND_COUNTER_PATH

_DEEPSEEK_BALANCE_URL = "https://api.deepseek.com/user/balance"
_OPENROUTER_CREDITS_URL = "https://openrouter.ai/api/v1/credits"
_DEEPSEEK_CHAT_URL = "https://api.deepseek.com/chat/completions"
_OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

_PING_MESSAGE = "ping"
_PING_MAX_TOKENS = 4
_HTTP_TIMEOUT_S = 20


@dataclass
class ModelPingResult:
    model_id: str
    ok: bool
    detail: str


def _http_get_json(url: str, *, headers: dict) -> dict:
    request = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(request, timeout=_HTTP_TIMEOUT_S) as response:
        return json.loads(response.read().decode("utf-8"))


def _http_post_json(url: str, *, headers: dict, payload: dict) -> dict:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=_HTTP_TIMEOUT_S) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_deepseek_balance(api_key: str) -> str:
    """`"X USD"` or `"balance unreadable (<reason>)"` — NEVER called if
    `api_key` is missing (contract held by the caller, not here)."""
    try:
        data = _http_get_json(
            _DEEPSEEK_BALANCE_URL,
            headers={"Authorization": f"Bearer {api_key}"},
        )
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        return f"balance unreadable ({exc.__class__.__name__})"

    infos = data.get("balance_infos") or []
    for info in infos:
        if info.get("currency") == "USD":
            return f"{info.get('total_balance', '?')} USD"
    if infos:
        first = infos[0]
        return f"{first.get('total_balance', '?')} {first.get('currency', '?')}"
    return "balance unreadable (empty response)"


def fetch_openrouter_credits(api_key: str) -> str:
    """`"X$ remaining (Y$ credited, Z$ used)"` or a failure message — NEVER
    called if `api_key` is missing."""
    try:
        data = _http_get_json(
            _OPENROUTER_CREDITS_URL,
            headers={"Authorization": f"Bearer {api_key}"},
        )
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        return f"credits unreadable ({exc.__class__.__name__})"

    payload = data.get("data") or {}
    total_credits = payload.get("total_credits")
    total_usage = payload.get("total_usage")
    if total_credits is None:
        return "credits unreadable (unexpected response)"
    remaining = total_credits - (total_usage or 0)
    return f"{remaining:.2f}$ remaining ({total_credits:.2f}$ credited, {total_usage or 0:.2f}$ used)"


def _read_local_anthropic_spend() -> Optional[str]:
    """LOCAL counter of Anthropic spend — this provider
    has NO balance API, the only source of truth is what THIS repository
    itself logged (`pokerlm/llm/runlog.py`). Absent as long as no league
    has run: returns `None`, never an invented
    value."""
    if not LOCAL_SPEND_COUNTER_PATH.is_file():
        return None
    try:
        data = json.loads(LOCAL_SPEND_COUNTER_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    spent = data.get("total_usd")
    if spent is None:
        return None
    return f"{spent:.4f} USD cumulated (local counter, {LOCAL_SPEND_COUNTER_PATH.name})"


def ping_deepseek_model(model_id: str, api_key: str) -> ModelPingResult:
    try:
        _http_post_json(
            _DEEPSEEK_CHAT_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            payload={
                "model": model_id,
                "messages": [{"role": "user", "content": _PING_MESSAGE}],
                "max_tokens": _PING_MAX_TOKENS,
            },
        )
        return ModelPingResult(model_id=model_id, ok=True, detail="OK")
    except urllib.error.HTTPError as exc:
        return ModelPingResult(model_id=model_id, ok=False, detail=f"HTTP {exc.code}")
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        return ModelPingResult(model_id=model_id, ok=False, detail=exc.__class__.__name__)


def ping_openrouter_model(model_id: str, api_key: str) -> ModelPingResult:
    try:
        data = _http_post_json(
            _OPENROUTER_CHAT_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            payload={
                "model": model_id,
                "messages": [{"role": "user", "content": _PING_MESSAGE}],
                "max_tokens": _PING_MAX_TOKENS,
            },
        )
        if isinstance(data, dict) and data.get("error"):
            return ModelPingResult(model_id=model_id, ok=False, detail=str(data["error"])[:80])
        return ModelPingResult(model_id=model_id, ok=True, detail="OK")
    except urllib.error.HTTPError as exc:
        return ModelPingResult(model_id=model_id, ok=False, detail=f"HTTP {exc.code}")
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        return ModelPingResult(model_id=model_id, ok=False, detail=exc.__class__.__name__)


def ping_anthropic_model(model_id: str, api_key: str) -> ModelPingResult:
    """Official `anthropic` Python SDK only (never an OpenAI-compatible shim
    to the Anthropic API). NEVER sends
    `output_config.effort` (error on Haiku 4.5) and omits `thinking`."""
    try:
        from anthropic import Anthropic  # deferred import: network only if the key is there.

        client = Anthropic(api_key=api_key)
        client.messages.create(
            model=model_id,
            max_tokens=_PING_MAX_TOKENS,
            messages=[{"role": "user", "content": _PING_MESSAGE}],
        )
        return ModelPingResult(model_id=model_id, ok=True, detail="OK")
    except Exception as exc:  # noqa: BLE001 — a best-effort ping must never crash the preflight.
        return ModelPingResult(model_id=model_id, ok=False, detail=exc.__class__.__name__)


def ping_all_models(*, deepseek_key: Optional[str], openrouter_key: Optional[str], anthropic_key: Optional[str]) -> List[ModelPingResult]:
    """Pings the 8 ids of `pokerlm.llm.pricing.MODEL_IDS`, routed to their
    provider (native DeepSeek / native Anthropic / OpenRouter for the
    rest). A model whose provider key is missing is reported
    `ok=False` **without a network call**."""
    results: List[ModelPingResult] = []
    for model_id in MODEL_IDS:
        if model_id == DEEPSEEK_MODEL_ID:
            if not deepseek_key:
                results.append(ModelPingResult(model_id=model_id, ok=False, detail="key DEEPSEEK_API_KEY missing"))
                continue
            results.append(ping_deepseek_model(model_id, deepseek_key))
        elif model_id == ANTHROPIC_MODEL_ID:
            if not anthropic_key:
                results.append(ModelPingResult(model_id=model_id, ok=False, detail="key ANTHROPIC_API_KEY missing"))
                continue
            results.append(ping_anthropic_model(model_id, anthropic_key))
        else:
            if not openrouter_key:
                results.append(ModelPingResult(model_id=model_id, ok=False, detail="key OPENROUTER_API_KEY missing"))
                continue
            results.append(ping_openrouter_model(model_id, openrouter_key))
    return results


def add_llm_preflight_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--env-path",
        type=str,
        default=str(default_env_path()),
        help="path of the local .env file (default: .env of the current directory, "
        "otherwise the one at the repository root)",
    )
    parser.add_argument(
        "--skip-ping",
        action="store_true",
        help="calls no model (useful in CI without network) — balances/credits still read if the key is there",
    )


def run(args) -> int:
    """`python -m pokerlm llm-preflight` subcommand."""
    load_dotenv(Path(args.env_path))

    statuses = describe_all_keys()
    deepseek_key = get_key("DEEPSEEK_API_KEY")
    openrouter_key = get_key("OPENROUTER_API_KEY")
    anthropic_key = get_key("ANTHROPIC_API_KEY")

    missing = [name for name in KEY_NAMES if not statuses[name].present]

    print(f"pokerlm llm-preflight — {len(KEY_NAMES)} keys expected")
    print()

    balance: dict = {}
    started = time.monotonic()
    if deepseek_key:
        balance["DEEPSEEK_API_KEY"] = fetch_deepseek_balance(deepseek_key)
    else:
        balance["DEEPSEEK_API_KEY"] = "(key missing — no network call)"

    if openrouter_key:
        balance["OPENROUTER_API_KEY"] = fetch_openrouter_credits(openrouter_key)
    else:
        balance["OPENROUTER_API_KEY"] = "(key missing — no network call)"

    if anthropic_key:
        local_spend = _read_local_anthropic_spend()
        balance["ANTHROPIC_API_KEY"] = (
            "no balance API at Anthropic — "
            + (local_spend if local_spend else "no local counter yet")
        )
    else:
        balance["ANTHROPIC_API_KEY"] = "(key missing — no network call)"

    ping_results: List[ModelPingResult] = []
    if not args.skip_ping:
        ping_results = ping_all_models(
            deepseek_key=deepseek_key,
            openrouter_key=openrouter_key,
            anthropic_key=anthropic_key,
        )
    elapsed = time.monotonic() - started

    def _models_ok_for(prefix_models: List[str]) -> str:
        if args.skip_ping:
            return "(ping skipped)"
        relevant = [r for r in ping_results if r.model_id in prefix_models]
        ok_count = sum(1 for r in relevant if r.ok)
        return f"{ok_count}/{len(relevant)}"

    deepseek_models = [m for m in MODEL_IDS if m == DEEPSEEK_MODEL_ID]
    anthropic_models = [m for m in MODEL_IDS if m == ANTHROPIC_MODEL_ID]
    openrouter_models = [m for m in MODEL_IDS if m not in (DEEPSEEK_MODEL_ID, ANTHROPIC_MODEL_ID)]

    rows = [
        ("DEEPSEEK_API_KEY", statuses["DEEPSEEK_API_KEY"], balance["DEEPSEEK_API_KEY"], _models_ok_for(deepseek_models)),
        ("OPENROUTER_API_KEY", statuses["OPENROUTER_API_KEY"], balance["OPENROUTER_API_KEY"], _models_ok_for(openrouter_models)),
        ("ANTHROPIC_API_KEY", statuses["ANTHROPIC_API_KEY"], balance["ANTHROPIC_API_KEY"], _models_ok_for(anthropic_models)),
    ]

    col_key = max(len("key"), max(len(r[0]) for r in rows))
    col_present = max(len("present?"), max(len(format_key_status(r[1])) for r in rows))
    col_balance = max(len("balance/credits"), max(len(r[2]) for r in rows))
    col_models = max(len("models OK"), max(len(r[3]) for r in rows))

    header = f"{'key':<{col_key}}  {'present?':<{col_present}}  {'balance/credits':<{col_balance}}  {'models OK':<{col_models}}"
    print(header)
    print("-" * len(header))
    for name, status, balance_str, models_str in rows:
        print(
            f"{name:<{col_key}}  {format_key_status(status):<{col_present}}  "
            f"{balance_str:<{col_balance}}  {models_str:<{col_models}}"
        )
    print()

    if missing:
        print(f"Missing key(s): {', '.join(missing)} — no network call was made for them.")
    else:
        print("All 3 keys are present.")

    if not args.skip_ping:
        print()
        print(f"Detail of the {len(ping_results)} models pinged ({elapsed:.1f}s):")
        failed = [r for r in ping_results if not r.ok]
        for result in ping_results:
            marker = "OK" if result.ok else "FAIL"
            print(f"  [{marker:<5}] {result.model_id:<45} {result.detail}")
        if failed:
            print()
            print(f"{len(failed)}/{len(ping_results)} model(s) not answering.")

    print()
    print(
        "Reminder: Anthropic exposes no balance API — spend tracking "
        "for this provider is exclusively the local counter "
        f"({LOCAL_SPEND_COUNTER_PATH})."
    )

    if missing:
        return 1
    if not args.skip_ping and any(not r.ok for r in ping_results):
        return 1
    return 0


__all__ = [
    "ModelPingResult",
    "fetch_deepseek_balance",
    "fetch_openrouter_credits",
    "ping_deepseek_model",
    "ping_openrouter_model",
    "ping_anthropic_model",
    "ping_all_models",
    "add_llm_preflight_arguments",
    "run",
]
