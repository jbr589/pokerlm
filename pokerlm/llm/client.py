"""Transport layer of the token-maxing experiment — **a single** interface
`complete(prompt_system, prompt_user, *, max_tokens, stop=None) -> Completion`
behind two clients:

- `OpenAICompatClient`: DeepSeek and OpenRouter (OpenAI-compatible), via the
  **stdlib `urllib.request`** — no dependency added for them.
  Retries with exponential backoff + jitter on 429/5xx/timeout
  (3 attempts max), hard timeout per call.
- `AnthropicClient`: the official `anthropic` Python SDK, model
  `claude-haiku-4-5`. **Never** sends `output_config.effort` (error on
  Haiku 4.5) and **omits** `thinking` (⇒ no thinking, the intended
  behaviour). `cache_system` is **disabled by default** — the decision to
  enable it is made on a real measurement of the prompt (Haiku 4.5
  minimum cacheable size: 4,096 tokens).

Common contract: **an unrecoverable error never raises** — it returns a
`Completion` with `raw_error` filled in. It is up to the caller (the league
or corpus-generation loop) to decide whether to abandon the deal/the call.

Both clients accept an injection point (`transport=` /
`sdk_client=`) for tests **without network** — see `tests/test_llm_client.py`.

# Disabling hidden reasoning (token-maxing)

`OpenAICompatClient` accepts `extra_body: dict | None`: fields merged as is
into the JSON payload, on top of `model`/`messages`/`max_tokens`/
`stop`. Absent (`None`, the default), **no change of behaviour** —
this is the injection point that makes it possible to switch off the hidden
reasoning of some models (measured: `deepseek-v4-flash`, `qwen/qwen3.7-flash`,
`z-ai/glm-4.7-flash` spend all of `max_tokens` on invisible reasoning
and return an empty `text`, see the league probe of 2026-08-07). `REASONING_OFF_EXTRA_BODY`
and `make_deepseek_client(..., reasoning_off=True)` /
`make_openrouter_client(..., reasoning_off=True)` expose the setting
documented per provider, without duplicating that knowledge on the caller's
side.
"""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .keys import get_key
from .pricing import ANTHROPIC_MODEL_ID

DEEPSEEK_CHAT_URL = "https://api.deepseek.com/chat/completions"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

# Injectable fake transport: (url, headers, body_bytes, timeout_s) -> bytes.
# Must raise `urllib.error.HTTPError` (non-2xx status, with `.code`) or
# `urllib.error.URLError`/`TimeoutError` (network failure/timeout) on failure —
# exactly the semantics of `urllib.request.urlopen`, so that a test transport
# can replay the same exceptions without opening a socket.
Transport = Callable[[str, Dict[str, str], bytes, float], bytes]


@dataclass
class Completion:
    """Normalised response of a completion call — the same shape, whatever
    the provider. `usage` always carries the 4 keys
    `input_tokens` / `output_tokens` / `cache_creation_input_tokens` /
    `cache_read_input_tokens` (0 for fields with no equivalent at the
    provider — never a missing key). `raw_error` is `None` on success;
    filled in on failure, in which case `text` is `""` and `usage` is zero
    everywhere — but the object is always returned, never an exception.

    `stop_reason` and `block_types` are optional, additive diagnostics (the
    Anthropic stop reason, and the type of each content block of the response
    in order, e.g. `["thinking", "text"]`); other providers leave them empty."""

    text: str
    usage: Dict[str, int]
    model: str
    latency_s: float
    raw_error: Optional[str] = None
    stop_reason: Optional[str] = None
    block_types: List[str] = field(default_factory=list)


def _empty_usage() -> Dict[str, int]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }


def _default_transport(url: str, headers: Dict[str, str], body: bytes, timeout_s: float) -> bytes:
    """Real transport — the stdlib's `urllib.request`, JSON `POST`. Lets the
    `urlopen` exceptions through as they are (see the `Transport` type
    above): it is the caller (`OpenAICompatClient.complete`) that
    interprets them."""
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310 — fixed URL, not user input.
        return response.read()


class OpenAICompatClient:
    """Client for an OpenAI-compatible provider (DeepSeek, OpenRouter).
    A client is bound to **one** model (to fit the common interface
    `complete(prompt_system, prompt_user, *, max_tokens, stop=None)`, which
    takes no `model` parameter) — build one client per model for the
    multi-model OpenRouter league.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env_var: str,
        extra_body: Optional[Dict[str, object]] = None,
        transport: Optional[Transport] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
        timeout_s: float = 30.0,
        max_retries: int = 3,
        base_backoff_s: float = 0.5,
        jitter_s: float = 0.25,
        rng: Optional[random.Random] = None,
    ) -> None:
        api_key = get_key(api_key_env_var)
        if not api_key:
            raise ValueError(
                f"key missing for {api_key_env_var} — put it in .env or the environment "
                "before building this client (see pokerlm.llm.keys)"
            )
        self._api_key = api_key
        self._base_url = base_url
        self._model = model
        # Extra fields merged into the POST payload — never interpreted
        # here, merely passed on (see the module docstring, § disabling the
        # hidden reasoning). `None`/`{}` ⇒ payload strictly unchanged.
        self._extra_body = dict(extra_body) if extra_body else None
        self._transport = transport or _default_transport
        self._sleep = sleep_fn or time.sleep
        self._timeout_s = timeout_s
        self._max_retries = max(1, max_retries)
        self._base_backoff_s = base_backoff_s
        self._jitter_s = jitter_s
        self._rng = rng or random.Random()

    @property
    def model(self) -> str:
        return self._model

    def _backoff_delay(self, attempt: int) -> float:
        return self._base_backoff_s * (2 ** (attempt - 1)) + self._rng.uniform(0, self._jitter_s)

    def complete(self, prompt_system: str, prompt_user: str, *, max_tokens: int, stop: Optional[List[str]] = None) -> Completion:
        payload: Dict[str, object] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": prompt_system},
                {"role": "user", "content": prompt_user},
            ],
            "max_tokens": max_tokens,
        }
        if stop is not None:
            payload["stop"] = stop
        if self._extra_body:
            payload.update(self._extra_body)
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        started = time.monotonic()
        last_error = "unknown error"
        for attempt in range(1, self._max_retries + 1):
            try:
                raw = self._transport(self._base_url, headers, body, self._timeout_s)
            except urllib.error.HTTPError as exc:
                last_error = f"HTTP {exc.code}"
                if exc.code == 429 or 500 <= exc.code < 600:
                    if attempt < self._max_retries:
                        self._sleep(self._backoff_delay(attempt))
                        continue
                return Completion(
                    text="", usage=_empty_usage(), model=self._model,
                    latency_s=time.monotonic() - started, raw_error=last_error,
                )
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                # Timeout, DNS, connection refused, etc. — always retried.
                last_error = f"{exc.__class__.__name__}: {exc}"
                if attempt < self._max_retries:
                    self._sleep(self._backoff_delay(attempt))
                    continue
                return Completion(
                    text="", usage=_empty_usage(), model=self._model,
                    latency_s=time.monotonic() - started, raw_error=last_error,
                )
            else:
                latency = time.monotonic() - started
                try:
                    data = json.loads(raw)
                except ValueError as exc:
                    # Malformed JSON is never a retryable case — the response
                    # will not change by retrying the same call.
                    return Completion(
                        text="", usage=_empty_usage(), model=self._model,
                        latency_s=latency, raw_error=f"malformed JSON: {exc}",
                    )
                if isinstance(data, dict) and data.get("error"):
                    return Completion(
                        text="", usage=_empty_usage(), model=self._model,
                        latency_s=latency, raw_error=str(data["error"])[:200],
                    )
                return Completion(
                    text=_extract_text(data), usage=_extract_usage(data),
                    model=str(data.get("model") or self._model), latency_s=latency, raw_error=None,
                )

        # Safety net — the loop above always returns on every iteration;
        # this path is only reached if `max_retries` was forced to 0.
        return Completion(
            text="", usage=_empty_usage(), model=self._model,
            latency_s=time.monotonic() - started, raw_error=last_error,
        )


def _extract_text(data: dict) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return message.get("content") or ""


def _extract_usage(data: dict) -> Dict[str, int]:
    raw = data.get("usage") or {}
    return {
        "input_tokens": raw.get("prompt_tokens", 0) or 0,
        "output_tokens": raw.get("completion_tokens", 0) or 0,
        # OpenAI-compatible providers expose no notion of cache here —
        # always 0, never a missing key (see
        # `pokerlm.llm.budget.cost_usd`, which handles them safely).
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }


# Documented "reasoning off" setting, per model id
# (probe of 2026-08-07: these 3 models spend all of `max_tokens` on hidden
# reasoning and return an empty `text` on the real league prompt). Closed
# vocabulary: `_extra_body_for_reasoning_off` raises rather than ignoring a
# model absent from this table.
REASONING_OFF_EXTRA_BODY: Dict[str, Dict[str, object]] = {
    # DeepSeek v4-flash — "Thinking Mode", non-thinking mode in the
    # OpenAI-compatible form (thinking enabled by default, effort "high"):
    # https://api-docs.deepseek.com/guides/thinking_mode
    #   {"thinking": {"type": "enabled" | "disabled"}}
    "deepseek-v4-flash": {"thinking": {"type": "disabled"}},
    # OpenRouter — unified `reasoning` parameter, `enabled` field (symmetric
    # with the documented example `reasoning: {"enabled": true}` = reasoning
    # on at "medium" effort): https://openrouter.ai/docs/use-cases/reasoning-tokens
    # NB: `reasoning.exclude: true` is NOT enough here — for a model that
    # always reasons, `exclude` hides the reasoning from the response but
    # still GENERATES it (and counts it in `max_tokens`, see "Models
    # that always reason" on the same page); `enabled: false` switches off the
    # generation itself.
    "qwen/qwen3.7-flash": {"reasoning": {"enabled": False}},
    "z-ai/glm-4.7-flash": {"reasoning": {"enabled": False}},
}


def _extra_body_for_reasoning_off(model: str) -> Dict[str, object]:
    try:
        return REASONING_OFF_EXTRA_BODY[model]
    except KeyError as exc:
        raise ValueError(
            f"no documented \"reasoning off\" setting for {model!r} — "
            "add it to REASONING_OFF_EXTRA_BODY (pokerlm/llm/client.py) "
            "before enabling it; never a silent absence"
        ) from exc


def _with_reasoning_off(model: str, reasoning_off: bool, kwargs: Dict[str, object]) -> Dict[str, object]:
    """Merges the documented setting of `model` into `kwargs["extra_body"]`
    when `reasoning_off=True` — without overwriting an `extra_body` already
    supplied by the caller (its fields win on collision)."""
    if not reasoning_off:
        return kwargs
    caller_extra_body = kwargs.get("extra_body") or {}
    kwargs["extra_body"] = {**_extra_body_for_reasoning_off(model), **caller_extra_body}
    return kwargs


def make_deepseek_client(model: str, *, reasoning_off: bool = False, **kwargs) -> OpenAICompatClient:
    """DeepSeek client for `model` (typically `pricing.DEEPSEEK_MODEL_ID`).
    `reasoning_off=True`: switches off the hidden reasoning via the setting
    documented in `REASONING_OFF_EXTRA_BODY` (`ValueError` if `model` is not
    in it)."""
    kwargs = _with_reasoning_off(model, reasoning_off, kwargs)
    return OpenAICompatClient(base_url=DEEPSEEK_CHAT_URL, model=model, api_key_env_var="DEEPSEEK_API_KEY", **kwargs)


def make_openrouter_client(model: str, *, reasoning_off: bool = False, **kwargs) -> OpenAICompatClient:
    """OpenRouter client for `model` — one per league model.
    `reasoning_off=True`: see `make_deepseek_client`."""
    kwargs = _with_reasoning_off(model, reasoning_off, kwargs)
    return OpenAICompatClient(base_url=OPENROUTER_CHAT_URL, model=model, api_key_env_var="OPENROUTER_API_KEY", **kwargs)


class AnthropicClient:
    """Anthropic client — official `anthropic` Python SDK only (never an
    OpenAI-compatible shim).

    `cache_system=True` sets `cache_control={"type": "ephemeral"}` on the
    system block — **disabled by default**. Below the minimum cacheable size
    of Haiku 4.5 (4,096 tokens), enabling it breaks nothing but caches
    nothing either, silently (`cache_creation_input_tokens: 0`): the decision
    to enable it is made on a real measurement from
    `count_tokens()`, never by padding the prompt to reach the
    threshold.
    """

    def __init__(
        self,
        *,
        model: str = ANTHROPIC_MODEL_ID,
        api_key_env_var: str = "ANTHROPIC_API_KEY",
        cache_system: bool = False,
        sdk_client=None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
    ) -> None:
        """`timeout` (seconds, per attempt) and `max_retries` are handed to the
        SDK client **explicitly** when given (the SDK defaults are a 600 s read
        timeout and 2 retries: a hung call would outlive any deadline). `None`
        keeps the SDK default. Ignored when `sdk_client` is injected."""
        self._model = model
        self._cache_system = cache_system
        if sdk_client is not None:
            self._client = sdk_client
        else:
            api_key = get_key(api_key_env_var)
            if not api_key:
                raise ValueError(
                    f"key missing for {api_key_env_var} — put it in .env or the environment "
                    "before building this client (see pokerlm.llm.keys)"
                )
            try:
                from anthropic import Anthropic  # deferred import: the SDK is only required here.
            except ImportError as exc:  # optional extra `llm`
                raise ImportError(
                    "the `anthropic` SDK is required for this client: "
                    "`pip install 'pokerlm[llm]'` (or `uv sync --extra llm`)"
                ) from exc

            sdk_kwargs: Dict[str, object] = {"api_key": api_key}
            if timeout is not None:
                sdk_kwargs["timeout"] = timeout
            if max_retries is not None:
                sdk_kwargs["max_retries"] = max_retries
            self._client = Anthropic(**sdk_kwargs)

    @property
    def model(self) -> str:
        return self._model

    def _system_param(self, prompt_system: str):
        if self._cache_system:
            return [{"type": "text", "text": prompt_system, "cache_control": {"type": "ephemeral"}}]
        return prompt_system

    def complete(self, prompt_system: str, prompt_user: str, *, max_tokens: int, stop: Optional[List[str]] = None) -> Completion:
        started = time.monotonic()
        kwargs: Dict[str, object] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "system": self._system_param(prompt_system),
            "messages": [{"role": "user", "content": prompt_user}],
            # Neither `thinking` nor `output_config`: Haiku 4.5 rejects
            # `output_config.effort`, and omitting `thinking` is the
            # intended behaviour (no thinking).
        }
        if stop is not None:
            kwargs["stop_sequences"] = stop

        try:
            response = self._client.messages.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 — `complete` contract: never raise.
            return Completion(
                text="", usage=_empty_usage(), model=self._model,
                latency_s=time.monotonic() - started, raw_error=f"{exc.__class__.__name__}: {exc}",
            )

        latency = time.monotonic() - started
        blocks = list(getattr(response, "content", None) or [])
        text = "".join(getattr(block, "text", "") for block in blocks if getattr(block, "type", None) == "text")
        block_types = [str(getattr(block, "type", "")) for block in blocks]
        stop_reason = getattr(response, "stop_reason", None)
        usage_obj = getattr(response, "usage", None)
        usage = {
            "input_tokens": getattr(usage_obj, "input_tokens", 0) or 0,
            "output_tokens": getattr(usage_obj, "output_tokens", 0) or 0,
            "cache_creation_input_tokens": getattr(usage_obj, "cache_creation_input_tokens", 0) or 0,
            "cache_read_input_tokens": getattr(usage_obj, "cache_read_input_tokens", 0) or 0,
        }
        return Completion(
            text=text, usage=usage, model=str(getattr(response, "model", None) or self._model),
            latency_s=latency, raw_error=None,
            stop_reason=str(stop_reason) if stop_reason is not None else None, block_types=block_types,
        )

    def count_tokens(self, prompt_system: str, prompt_user: str) -> int:
        """Estimated token count of the prompt (system + one user turn) via
        `client.messages.count_tokens` — useful to measure the real size of
        the system prompt and decide whether to enable the cache."""
        response = self._client.messages.count_tokens(
            model=self._model,
            system=self._system_param(prompt_system),
            messages=[{"role": "user", "content": prompt_user}],
        )
        return response.input_tokens


__all__ = [
    "Completion",
    "Transport",
    "OpenAICompatClient",
    "AnthropicClient",
    "DEEPSEEK_CHAT_URL",
    "OPENROUTER_CHAT_URL",
    "make_deepseek_client",
    "make_openrouter_client",
    "REASONING_OFF_EXTRA_BODY",
]
