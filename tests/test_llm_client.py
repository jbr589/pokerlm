"""Tests of `pokerlm.llm.client` — transport layer (token-maxing).
No network: `OpenAICompatClient` receives a fake transport
(`transport=`), `AnthropicClient` receives a fake SDK client (`sdk_client=`).

Five transport error cases for `OpenAICompatClient`:
nominal response, 429 then success, persistent 500, malformed JSON,
timeout — plus the proof that none of the five ever raises (the contract of
`complete` is to return a `Completion`, never an exception).
"""

from __future__ import annotations

import json
import urllib.error

import pytest

from pokerlm.llm.client import (
    REASONING_OFF_EXTRA_BODY,
    AnthropicClient,
    Completion,
    OpenAICompatClient,
    make_deepseek_client,
    make_openrouter_client,
)

FAKE_KEY_VALUE = "FAKEKEY-abcdEFGH12345678-do-not-leak"


def _no_sleep(_seconds: float) -> None:
    """Fake `sleep_fn` — the tests must never actually wait for the
    exponential backoff."""
    return None


def _http_error(code: int, msg: str = "error") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url="http://example.invalid", code=code, msg=msg, hdrs=None, fp=None)  # type: ignore[arg-type]


def _openai_success_body(text: str = "response", prompt_tokens: int = 12, completion_tokens: int = 3, model: str = "some-model") -> bytes:
    payload = {
        "model": model,
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }
    return json.dumps(payload).encode("utf-8")


def _make_client(monkeypatch, transport, **kwargs) -> OpenAICompatClient:
    monkeypatch.setenv("DEEPSEEK_API_KEY", FAKE_KEY_VALUE)
    return OpenAICompatClient(
        base_url="http://example.invalid/chat",
        model="deepseek-v4-flash",
        api_key_env_var="DEEPSEEK_API_KEY",
        transport=transport,
        sleep_fn=_no_sleep,
        **kwargs,
    )


class TestOpenAICompatClientNominal:
    def test_success_parses_text_and_usage(self, monkeypatch):
        def transport(url, headers, body, timeout_s):
            assert headers["Authorization"] == f"Bearer {FAKE_KEY_VALUE}"
            return _openai_success_body(text="42", prompt_tokens=10, completion_tokens=2, model="deepseek-v4-flash")

        client = _make_client(monkeypatch, transport)
        completion = client.complete("system", "user", max_tokens=16)

        assert isinstance(completion, Completion)
        assert completion.raw_error is None
        assert completion.text == "42"
        assert completion.model == "deepseek-v4-flash"
        assert completion.usage == {
            "input_tokens": 10,
            "output_tokens": 2,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }
        assert completion.latency_s >= 0.0

    def test_stop_sequences_are_forwarded(self, monkeypatch):
        captured = {}

        def transport(url, headers, body, timeout_s):
            captured["payload"] = json.loads(body)
            return _openai_success_body()

        client = _make_client(monkeypatch, transport)
        client.complete("system", "user", max_tokens=16, stop=["\n", "STOP"])
        assert captured["payload"]["stop"] == ["\n", "STOP"]


class TestOpenAICompatClientRetries:
    def test_429_then_success_is_retried_and_succeeds(self, monkeypatch):
        calls = {"n": 0}

        def transport(url, headers, body, timeout_s):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _http_error(429)
            return _openai_success_body(text="ok after retry")

        client = _make_client(monkeypatch, transport, max_retries=3)
        completion = client.complete("system", "user", max_tokens=16)

        assert calls["n"] == 2
        assert completion.raw_error is None
        assert completion.text == "ok after retry"

    def test_500_persistent_exhausts_retries_and_never_raises(self, monkeypatch):
        calls = {"n": 0}

        def transport(url, headers, body, timeout_s):
            calls["n"] += 1
            raise _http_error(500)

        client = _make_client(monkeypatch, transport, max_retries=3)
        completion = client.complete("system", "user", max_tokens=16)

        assert calls["n"] == 3
        assert completion.raw_error is not None
        assert "500" in completion.raw_error
        assert completion.text == ""
        assert completion.usage == {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }

    def test_timeout_persistent_exhausts_retries_and_never_raises(self, monkeypatch):
        calls = {"n": 0}

        def transport(url, headers, body, timeout_s):
            calls["n"] += 1
            raise TimeoutError("timed out")

        client = _make_client(monkeypatch, transport, max_retries=3)
        completion = client.complete("system", "user", max_tokens=16)

        assert calls["n"] == 3
        assert completion.raw_error is not None
        assert "Timeout" in completion.raw_error
        assert completion.text == ""

    def test_json_malformed_is_never_retried(self, monkeypatch):
        """An unreadable response is not a network case: replaying the same
        call would change nothing, hence no retry — a single transport call."""
        calls = {"n": 0}

        def transport(url, headers, body, timeout_s):
            calls["n"] += 1
            return b"this is not json{{{"

        client = _make_client(monkeypatch, transport, max_retries=3)
        completion = client.complete("system", "user", max_tokens=16)

        assert calls["n"] == 1
        assert completion.raw_error is not None
        assert "JSON" in completion.raw_error
        assert completion.text == ""

    def test_400_is_not_retried(self, monkeypatch):
        """A 4xx (other than 429) is a request error, not a transient
        error: no retry."""
        calls = {"n": 0}

        def transport(url, headers, body, timeout_s):
            calls["n"] += 1
            raise _http_error(400)

        client = _make_client(monkeypatch, transport, max_retries=3)
        completion = client.complete("system", "user", max_tokens=16)

        assert calls["n"] == 1
        assert "400" in completion.raw_error

    def test_provider_level_error_payload_is_reported(self, monkeypatch):
        """OpenRouter can return a 200 with `{"error": {...}}` in the
        body (see `pokerlm/llm/preflight.py::ping_openrouter_model`)."""

        def transport(url, headers, body, timeout_s):
            return json.dumps({"error": {"message": "unknown model"}}).encode("utf-8")

        client = _make_client(monkeypatch, transport)
        completion = client.complete("system", "user", max_tokens=16)

        assert completion.raw_error is not None
        assert "unknown model" in completion.raw_error


class TestOpenAICompatClientConstruction:
    def test_missing_key_raises_at_construction(self, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with pytest.raises(ValueError):
            OpenAICompatClient(
                base_url="http://example.invalid",
                model="some/model",
                api_key_env_var="OPENROUTER_API_KEY",
                transport=lambda *a, **k: b"{}",
            )


class TestExtraBodyAndReasoningOff:
    """Reasoning disabled (token-maxing): `extra_body` on `OpenAICompatClient`
    + the `REASONING_OFF_EXTRA_BODY` registry exposed by the factories."""

    def test_extra_body_absent_leaves_payload_unchanged(self, monkeypatch):
        """The default case (`extra_body=None`) must add NOTHING to the
        payload — non-regression of the existing behaviour."""
        captured = {}

        def transport(url, headers, body, timeout_s):
            captured["payload"] = json.loads(body)
            return _openai_success_body()

        client = _make_client(monkeypatch, transport)
        client.complete("system", "user", max_tokens=16)

        assert set(captured["payload"].keys()) == {"model", "messages", "max_tokens"}

    def test_extra_body_is_merged_into_payload(self, monkeypatch):
        captured = {}

        def transport(url, headers, body, timeout_s):
            captured["payload"] = json.loads(body)
            return _openai_success_body()

        client = _make_client(monkeypatch, transport, extra_body={"thinking": {"type": "disabled"}})
        client.complete("system", "user", max_tokens=16)

        assert captured["payload"]["thinking"] == {"type": "disabled"}
        # Nothing else has moved.
        assert captured["payload"]["model"] == "deepseek-v4-flash"
        assert captured["payload"]["max_tokens"] == 16

    def test_make_deepseek_client_reasoning_off_sets_documented_thinking_field(self, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", FAKE_KEY_VALUE)
        captured = {}

        def transport(url, headers, body, timeout_s):
            captured["payload"] = json.loads(body)
            return _openai_success_body(model="deepseek-v4-flash")

        client = make_deepseek_client(
            "deepseek-v4-flash", reasoning_off=True, transport=transport, sleep_fn=_no_sleep
        )
        client.complete("system", "user", max_tokens=1024)

        assert captured["payload"]["thinking"] == REASONING_OFF_EXTRA_BODY["deepseek-v4-flash"]["thinking"]
        assert "reasoning" not in captured["payload"]

    def test_make_openrouter_client_reasoning_off_sets_documented_reasoning_field(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY_VALUE)
        captured = {}

        def transport(url, headers, body, timeout_s):
            captured["payload"] = json.loads(body)
            return _openai_success_body(model="qwen/qwen3.7-flash")

        client = make_openrouter_client(
            "qwen/qwen3.7-flash", reasoning_off=True, transport=transport, sleep_fn=_no_sleep
        )
        client.complete("system", "user", max_tokens=1024)

        assert captured["payload"]["reasoning"] == REASONING_OFF_EXTRA_BODY["qwen/qwen3.7-flash"]["reasoning"]
        assert "thinking" not in captured["payload"]

    def test_reasoning_off_without_registry_entry_raises(self, monkeypatch):
        """Closed vocabulary: a model missing from `REASONING_OFF_EXTRA_BODY`
        is never silently ignored — `reasoning_off=True` must raise."""
        monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY_VALUE)
        with pytest.raises(ValueError):
            make_openrouter_client("openai/gpt-oss-120b", reasoning_off=True, transport=lambda *a, **k: b"{}")

    def test_make_openrouter_client_without_reasoning_off_is_unaffected(self, monkeypatch):
        """A model that is not flagged (`reasoning_off` defaulting to `False`)
        receives NO extra field, even if it is in the registry."""
        monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY_VALUE)
        captured = {}

        def transport(url, headers, body, timeout_s):
            captured["payload"] = json.loads(body)
            return _openai_success_body(model="qwen/qwen3.7-flash")

        client = make_openrouter_client("qwen/qwen3.7-flash", transport=transport, sleep_fn=_no_sleep)
        client.complete("system", "user", max_tokens=16)

        assert set(captured["payload"].keys()) == {"model", "messages", "max_tokens"}


# ---------------------------------------------------------------------------
# AnthropicClient — fake SDK, no network.
# ---------------------------------------------------------------------------


class _FakeBlock:
    def __init__(self, type_: str, text: str = "") -> None:
        self.type = type_
        self.text = text


class _FakeUsage:
    def __init__(self, **kwargs) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)


class _FakeAnthropicMessage:
    def __init__(self, content, usage, model) -> None:
        self.content = content
        self.usage = usage
        self.model = model


class _FakeCountTokensResponse:
    def __init__(self, input_tokens: int) -> None:
        self.input_tokens = input_tokens


class _FakeMessagesAPI:
    def __init__(self, response=None, error: Exception | None = None, count_tokens_input_tokens: int | None = None) -> None:
        self._response = response
        self._error = error
        self._count_tokens_input_tokens = count_tokens_input_tokens
        self.last_create_kwargs: dict = {}

    def create(self, **kwargs):
        self.last_create_kwargs = kwargs
        if self._error is not None:
            raise self._error
        return self._response

    def count_tokens(self, **kwargs):
        return _FakeCountTokensResponse(input_tokens=self._count_tokens_input_tokens)


class _FakeAnthropicSDKClient:
    def __init__(self, messages: _FakeMessagesAPI) -> None:
        self.messages = messages


class TestAnthropicClient:
    def test_complete_success_extracts_text_and_usage(self):
        usage = _FakeUsage(input_tokens=100, output_tokens=20, cache_creation_input_tokens=0, cache_read_input_tokens=0)
        response = _FakeAnthropicMessage(content=[_FakeBlock("text", "haiku response")], usage=usage, model="claude-haiku-4-5")
        messages = _FakeMessagesAPI(response=response)
        client = AnthropicClient(sdk_client=_FakeAnthropicSDKClient(messages))

        completion = client.complete("system", "user", max_tokens=64)

        assert completion.raw_error is None
        assert completion.text == "haiku response"
        assert completion.model == "claude-haiku-4-5"
        assert completion.usage == {
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }

    def test_never_sends_effort_or_thinking(self):
        usage = _FakeUsage(input_tokens=1, output_tokens=1, cache_creation_input_tokens=0, cache_read_input_tokens=0)
        response = _FakeAnthropicMessage(content=[_FakeBlock("text", "x")], usage=usage, model="claude-haiku-4-5")
        messages = _FakeMessagesAPI(response=response)
        client = AnthropicClient(sdk_client=_FakeAnthropicSDKClient(messages))

        client.complete("system", "user", max_tokens=64)

        assert "thinking" not in messages.last_create_kwargs
        assert "output_config" not in messages.last_create_kwargs

    def test_cache_system_false_by_default_sends_plain_string_system(self):
        usage = _FakeUsage(input_tokens=1, output_tokens=1, cache_creation_input_tokens=0, cache_read_input_tokens=0)
        response = _FakeAnthropicMessage(content=[_FakeBlock("text", "x")], usage=usage, model="claude-haiku-4-5")
        messages = _FakeMessagesAPI(response=response)
        client = AnthropicClient(sdk_client=_FakeAnthropicSDKClient(messages))

        client.complete("the system", "user", max_tokens=64)

        assert messages.last_create_kwargs["system"] == "the system"

    def test_cache_system_true_wraps_system_with_cache_control(self):
        usage = _FakeUsage(input_tokens=1, output_tokens=1, cache_creation_input_tokens=0, cache_read_input_tokens=0)
        response = _FakeAnthropicMessage(content=[_FakeBlock("text", "x")], usage=usage, model="claude-haiku-4-5")
        messages = _FakeMessagesAPI(response=response)
        client = AnthropicClient(sdk_client=_FakeAnthropicSDKClient(messages), cache_system=True)

        client.complete("the system", "user", max_tokens=64)

        system_param = messages.last_create_kwargs["system"]
        assert system_param == [{"type": "text", "text": "the system", "cache_control": {"type": "ephemeral"}}]

    def test_sdk_error_never_raises_and_is_reported(self):
        messages = _FakeMessagesAPI(error=RuntimeError("network boom"))
        client = AnthropicClient(sdk_client=_FakeAnthropicSDKClient(messages))

        completion = client.complete("system", "user", max_tokens=64)

        assert completion.raw_error is not None
        assert "network boom" in completion.raw_error
        assert completion.text == ""
        assert completion.usage == {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }

    def test_count_tokens_returns_input_tokens(self):
        messages = _FakeMessagesAPI(count_tokens_input_tokens=1234)
        client = AnthropicClient(sdk_client=_FakeAnthropicSDKClient(messages))

        assert client.count_tokens("system", "user") == 1234

    def test_missing_key_raises_at_construction_without_sdk_client(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        with pytest.raises(ValueError):
            AnthropicClient()
