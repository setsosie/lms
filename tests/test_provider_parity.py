"""The hosted providers do what the config says, or the run can tell they didn't.

The Anthropic and Google providers waited a fixed 600 s, whatever
`request_timeout_s` said, and Google never retried, while metadata.json
recorded the config's 300 s and 2 retries for both. Neither sends the run's
seed or its thinking budget, yet nothing said so. A
blocked Gemini reply came back as the text `[Gemini error: ...]`, which an
agent's parser read as the model's answer.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import httpx
import pytest
from anthropic import AsyncAnthropic
from google.ai import generativelanguage as glm
from google.api_core import exceptions as google_exceptions
from google.generativeai.types import generation_types

from lms.config import Config, ProviderConfig
from lms.providers.anthropic import AnthropicProvider
from lms.providers.base import Message
from lms.providers.google import GoogleProvider
from lms.providers.openai import OpenAIProvider

# --- Anthropic ------------------------------------------------------------------


def test_anthropic_takes_timeout_and_retries_from_the_config() -> None:
    cfg = ProviderConfig("k", "m", request_timeout_s=45.0, max_retries=0)
    client = AnthropicProvider(cfg).client
    assert (client.timeout.read, client.timeout.connect, client.max_retries) == (  # type: ignore[union-attr]
        45.0,
        30.0,
        0,
    )
    assert AnthropicProvider(cfg, timeout=7.0).client.timeout.read == 7.0  # type: ignore[union-attr]


def _sse(*events: dict[str, Any]) -> bytes:
    return b"".join(
        f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events
    )


def _thinking_stream() -> bytes:
    """A streamed reply as the Messages API sends one: thinking, then text."""
    message: dict[str, Any] = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 1},
    }
    thinking = {"type": "thinking", "thinking": "", "signature": ""}
    return _sse(
        {"type": "message_start", "message": message},
        {"type": "content_block_start", "index": 0, "content_block": thinking},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "SCRATCH"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "sig"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": "the answer"},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 20},
        },
        {"type": "message_stop"},
    )


async def _claude(
    budget: int | None, max_tokens: int | None = 4096
) -> tuple[dict[str, Any], Any]:
    """One request through the real SDK: the body it sent, and the result."""
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_thinking_stream(),
        )

    provider = AnthropicProvider(ProviderConfig("k", "m", thinking_budget=budget))
    provider.client = AsyncAnthropic(
        api_key="k",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    result = await provider.generate(
        [Message(role="user", content="Hi")], max_tokens=max_tokens
    )
    return bodies[0], result


async def test_claude_thinks_within_the_run_budget() -> None:
    body, result = await _claude(2048)
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert result.content == "the answer"
    assert result.thinking == "SCRATCH"
    assert (result.usage.input_tokens, result.usage.output_tokens) == (10, 20)


@pytest.mark.parametrize("budget", [None, 0])
async def test_claude_without_a_budget_does_not_think(budget: int | None) -> None:
    """Claude thinks only when asked. A local model with no budget thinks
    unbounded; Claude has no unbounded mode, so no budget means no thinking."""
    body, result = await _claude(budget)
    assert "thinking" not in body
    assert result.content == "the answer"


@pytest.mark.parametrize("budget", [1, 512, 1023])
def test_a_budget_claude_cannot_take_stops_the_run_first(budget: int) -> None:
    # The API refuses an extended-thinking budget under 1024 tokens; refusing
    # it here stops the run before its first request.
    with pytest.raises(ValueError, match="1024"):
        AnthropicProvider(ProviderConfig("k", "m", thinking_budget=budget))


@pytest.mark.parametrize("budget", [8192, 9000])
def test_a_budget_that_fills_max_tokens_stops_the_run_first(budget: int) -> None:
    # Thinking counts against max_tokens, and the API wants room left for the
    # answer.
    with pytest.raises(ValueError, match="max_tokens"):
        AnthropicProvider(
            ProviderConfig("k", "m", max_tokens=8192, thinking_budget=budget)
        )


async def test_a_call_cap_at_or_under_the_budget_is_refused() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        await _claude(2048, max_tokens=2048)


# --- Google ---------------------------------------------------------------------


def _gemini_reply(text: str = "ok", prompt: Any = 3, completion: Any = 4) -> Any:
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt, candidates_token_count=completion
        ),
    )


def _gemini(*replies: Any, **cfg: Any) -> GoogleProvider:
    """A provider whose SDK call answers or raises with `replies`, in order."""
    provider = GoogleProvider(ProviderConfig("k", "m", **cfg))
    provider.model.generate_content_async = mock.AsyncMock(side_effect=list(replies))  # type: ignore[method-assign]
    return provider


def _calls(provider: GoogleProvider) -> list[Any]:
    return provider.model.generate_content_async.call_args_list  # type: ignore[attr-defined]


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> mock.AsyncMock:
    sleep = mock.AsyncMock()
    monkeypatch.setattr("lms.providers.google.asyncio.sleep", sleep)
    return sleep


async def test_gemini_takes_its_timeout_from_the_config() -> None:
    provider = _gemini(_gemini_reply(), request_timeout_s=45.0)
    await provider.generate([Message(role="user", content="Hi")])
    options = _calls(provider)[0].kwargs["request_options"]
    assert (options.timeout, options.retry) == (45.0, None)
    assert GoogleProvider(ProviderConfig("k", "m"), timeout=7.0).timeout == 7.0


async def test_gemini_retries_a_transient_error_max_retries_times() -> None:
    provider = _gemini(
        google_exceptions.ServiceUnavailable("busy"),
        google_exceptions.ResourceExhausted("rate limited"),
        _gemini_reply("answer"),
        max_retries=2,
    )
    result = await provider.generate([Message(role="user", content="Hi")])
    assert result.content == "answer"
    assert len(_calls(provider)) == 3


@pytest.mark.parametrize("retries", [0, 1])
async def test_gemini_gives_up_after_its_retries(retries: int) -> None:
    timeouts = [google_exceptions.DeadlineExceeded("slow")] * (retries + 1)
    provider = _gemini(*timeouts, _gemini_reply(), max_retries=retries)
    with pytest.raises(google_exceptions.DeadlineExceeded):
        await provider.generate([Message(role="user", content="Hi")])
    assert len(_calls(provider)) == retries + 1


async def test_gemini_does_not_retry_a_request_that_would_fail_again() -> None:
    provider = _gemini(google_exceptions.InvalidArgument("bad"), max_retries=2)
    with pytest.raises(google_exceptions.InvalidArgument):
        await provider.generate([Message(role="user", content="Hi")])
    assert len(_calls(provider)) == 1


async def test_a_reply_gemini_did_not_finish_is_no_answer() -> None:
    """The SDK's own response for a reply with no candidate: `text` raises."""
    blocked = generation_types.AsyncGenerateContentResponse.from_response(
        glm.GenerateContentResponse()
    )
    with pytest.raises(ValueError):
        blocked.text
    provider = _gemini(blocked)
    result = await provider.generate([Message(role="user", content="Hi")])
    assert result.content == ""
    assert result.usage.total_tokens == 0


@pytest.mark.parametrize(
    "reply",
    [
        _gemini_reply(prompt=None, completion=None),
        SimpleNamespace(text="ok", usage_metadata=None),
    ],
)
async def test_unset_gemini_token_counts_read_as_zero(reply: Any) -> None:
    provider = _gemini(reply)
    result = await provider.generate([Message(role="user", content="Hi")])
    assert (result.usage.input_tokens, result.usage.output_tokens) == (0, 0)
    assert provider.total_tokens_used == 0


# --- What a provider cannot send ------------------------------------------------


@pytest.mark.parametrize(
    "provider,expected",
    [
        (OpenAIProvider, []),
        (AnthropicProvider, ["seed"]),
        (GoogleProvider, ["seed", "thinking_budget"]),
    ],
)
def test_a_provider_names_the_settings_its_requests_ignore(provider, expected) -> None:
    run = ProviderConfig("k", "m", seed=7, thinking_budget=2048)
    assert provider(run).settings_not_sent() == expected
    assert provider(ProviderConfig("k", "m")).settings_not_sent() == []


# --- The environment ------------------------------------------------------------


def _from_env(tmp_path: Path, provider: str, **env: str) -> ProviderConfig:
    (tmp_path / "empty.env").write_text("")  # keeps the repo's own .env out
    key = f"{provider.upper()}_API_KEY"
    with mock.patch.dict(os.environ, {key: "k", **env}, clear=True):
        config = Config.from_env(env_path=tmp_path / "empty.env")
    return config.get_provider_config(provider)


@pytest.mark.parametrize("provider", ["anthropic", "google"])
def test_the_environment_sets_a_hosted_provider_s_timeout_and_retries(
    tmp_path: Path, provider: str
) -> None:
    unset = _from_env(tmp_path, provider)
    assert (unset.request_timeout_s, unset.max_retries) == (600.0, 2)
    prefix = f"LMS_{provider.upper()}"
    cfg = _from_env(
        tmp_path, provider, **{f"{prefix}_TIMEOUT": "45", f"{prefix}_MAX_RETRIES": "0"}
    )
    assert (cfg.request_timeout_s, cfg.max_retries) == (45.0, 0)
    with pytest.raises(ValueError, match=f"{prefix}_TIMEOUT"):
        _from_env(tmp_path, provider, **{f"{prefix}_TIMEOUT": "0"})
