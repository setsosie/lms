"""Google Gemini provider."""

import asyncio
from typing import Any, cast

import google.generativeai as genai
from google.api_core import exceptions as google_exceptions
from google.generativeai.types import RequestOptions

from lms.config import ProviderConfig
from lms.providers.base import BaseLLMProvider, GenerationResponse, Message, TokenUsage

# What the OpenAI SDK sends again: a conflict, a rate limit, a server error or
# a timeout (DeadlineExceeded is a 504). Anything else would fail the same way
# twice.
_TRANSIENT = (
    google_exceptions.Conflict,
    google_exceptions.TooManyRequests,
    google_exceptions.ServerError,
)
# The OpenAI and Anthropic SDKs' own backoff: half a second, doubling to 8 s.
_RETRY_BASE_S = 0.5
_RETRY_MAX_S = 8.0


class GoogleProvider(BaseLLMProvider):
    """Provider for Google Gemini models."""

    name: str = "google"

    # google-generativeai's GenerationConfig has fields for neither.
    unsupported_settings = ("seed", "thinking_budget")

    def __init__(self, config: ProviderConfig, timeout: float | None = None) -> None:
        """Initialize the Google provider.

        Args:
            config: Provider configuration with API key and model
            timeout: Request timeout in seconds; None takes
                `config.request_timeout_s`. A reply arrives whole, so this
                caps how long one can take
        """
        super().__init__(config)
        genai.configure(api_key=config.api_key)
        self.model = genai.GenerativeModel(config.model)
        self.timeout = config.request_timeout_s if timeout is None else timeout

    async def generate(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
        max_tokens: int | None = None,
    ) -> GenerationResponse:
        """Generate a response using Gemini.

        Args:
            messages: Conversation history
            system_prompt: Optional system prompt
            max_tokens: Maximum tokens in response (defaults to config.max_tokens)

        Returns:
            GenerationResponse with content and token usage

        Raises:
            google.api_core.exceptions.GoogleAPICallError: If the request
                fails, after `config.max_retries` retries of a transient error
        """
        effective_max_tokens = (
            max_tokens if max_tokens is not None else self.config.max_tokens
        )

        # Build conversation content
        contents = []

        if system_prompt:
            contents.append({"role": "user", "parts": [f"System: {system_prompt}"]})
            contents.append({"role": "model", "parts": ["Understood."]})

        for msg in messages:
            role = "model" if msg.role == "assistant" else "user"
            contents.append({"role": role, "parts": [msg.content]})

        response = await self._generate_with_retries(contents, effective_max_tokens)

        # Extract token counts from Gemini response. A count can come back
        # unset; a hole in accounting must not take down the agent loop.
        usage_metadata = getattr(response, "usage_metadata", None)
        usage = TokenUsage(
            input_tokens=getattr(usage_metadata, "prompt_token_count", 0) or 0,
            output_tokens=getattr(usage_metadata, "candidates_token_count", 0) or 0,
        )
        self._track_usage(usage)

        # `text` raises when the reply has no text part: blocked, cut off
        # before any text, or a malformed function call. That is no answer, as
        # an OpenAI refusal's missing content is; the message must not reach
        # an agent's parser as if the model had said it.
        try:
            content = response.text
        except ValueError:
            content = ""

        return GenerationResponse(
            content=content,
            usage=usage,
            provider=self.name,
        )

    async def _generate_with_retries(self, contents: list[Any], max_tokens: int) -> Any:
        """Send the request, retrying a transient error `max_retries` times."""
        attempt = 0
        while True:
            try:
                return await self.model.generate_content_async(
                    contents,
                    generation_config=genai.types.GenerationConfig(
                        max_output_tokens=max_tokens
                    ),
                    # The SDK's own retry is time-based, with no count to
                    # set, so it stays off and the loop here does the count.
                    request_options=RequestOptions(timeout=self.timeout, retry=None),
                    # Disable function calling. The SDK's ToolConfigDict wants
                    # its own enum for mode, but accepts the string form at
                    # runtime.
                    tool_config=cast(
                        Any, {"function_calling_config": {"mode": "NONE"}}
                    ),
                )
            except _TRANSIENT:
                if attempt >= self.config.max_retries:
                    raise
                await asyncio.sleep(min(_RETRY_BASE_S * 2**attempt, _RETRY_MAX_S))
                attempt += 1
