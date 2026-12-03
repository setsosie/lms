"""Anthropic Claude provider."""

from typing import cast

import httpx
from anthropic import AsyncAnthropic, Omit, omit
from anthropic.types import MessageParam, ThinkingConfigParam

from lms.config import ProviderConfig
from lms.providers.base import BaseLLMProvider, GenerationResponse, Message, TokenUsage

#: The API refuses an extended-thinking budget below this.
MIN_THINKING_BUDGET = 1024


class AnthropicProvider(BaseLLMProvider):
    """Provider for Anthropic Claude models."""

    name: str = "anthropic"

    # The Messages API has no seed parameter.
    unsupported_settings = ("seed",)

    def __init__(self, config: ProviderConfig, timeout: float | None = None) -> None:
        """Initialize the Anthropic provider.

        Args:
            config: Provider configuration with API key and model
            timeout: Request timeout in seconds; None takes
                `config.request_timeout_s`. Replies stream, so it bounds the
                wait for each chunk, not for the whole reply

        Raises:
            ValueError: If `config.thinking_budget` is one the API would
                refuse: under 1024, or not below `config.max_tokens`. Raised
                here so the run stops before its first request
        """
        super().__init__(config)
        budget = config.thinking_budget
        if budget and budget < MIN_THINKING_BUDGET:
            raise ValueError(
                f"Claude's thinking budget must be 0 (off) or at least "
                f"{MIN_THINKING_BUDGET}, got {budget}"
            )
        if budget:
            _check_room_to_answer(budget, config.max_tokens)
        if timeout is None:
            timeout = config.request_timeout_s
        # Use explicit timeout to prevent infinite hangs
        self.client = AsyncAnthropic(
            api_key=config.api_key,
            timeout=httpx.Timeout(timeout, connect=30.0),
            max_retries=config.max_retries,
        )

    async def generate(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
        max_tokens: int | None = None,
    ) -> GenerationResponse:
        """Generate a response using Claude.

        Uses async streaming to handle large max_tokens values and
        allow proper concurrency with asyncio.gather.

        Args:
            messages: Conversation history
            system_prompt: Optional system prompt
            max_tokens: Maximum tokens in response (defaults to config.max_tokens)

        Returns:
            GenerationResponse with content and token usage
        """
        api_messages = cast(
            "list[MessageParam]",
            [{"role": m.role, "content": m.content} for m in messages],
        )
        effective_max_tokens = (
            max_tokens if max_tokens is not None else self.config.max_tokens
        )
        # Claude thinks only when asked: no budget, or 0, sends the request as
        # it always was. The budget counts against max_tokens.
        thinking: ThinkingConfigParam | Omit = omit
        budget = self.config.thinking_budget
        if budget:
            _check_room_to_answer(budget, effective_max_tokens)
            thinking = {"type": "enabled", "budget_tokens": budget}

        # Use async streaming for proper concurrency
        content_parts = []
        input_tokens = 0
        output_tokens = 0

        async with self.client.messages.stream(
            model=self.config.model,
            messages=api_messages,
            max_tokens=effective_max_tokens,
            system=system_prompt if system_prompt else omit,
            thinking=thinking,
        ) as stream:
            # Text deltas only: thinking streams as its own block type.
            async for text in stream.text_stream:
                content_parts.append(text)
            # Get final message for usage stats
            final_message = await stream.get_final_message()
            input_tokens = final_message.usage.input_tokens
            output_tokens = final_message.usage.output_tokens
            # Cache tokens (if available)
            cache_read = getattr(final_message.usage, "cache_read_input_tokens", 0) or 0
            cache_write = (
                getattr(final_message.usage, "cache_creation_input_tokens", 0) or 0
            )

        content = "".join(content_parts)
        # Kept beside the answer, as for a local thinking model; a redacted
        # block has no text to keep.
        thinking_text = "\n\n".join(
            block.thinking
            for block in final_message.content
            if block.type == "thinking"
        )

        usage = TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
        )
        self._track_usage(usage)

        return GenerationResponse(
            content=content,
            usage=usage,
            provider=self.name,
            thinking=thinking_text,
        )


def _check_room_to_answer(budget: int, max_tokens: int) -> None:
    """Refuse a thinking budget that leaves no room under `max_tokens`."""
    if budget >= max_tokens:
        raise ValueError(
            f"Claude's thinking budget ({budget}) must be below max_tokens "
            f"({max_tokens}), which it counts against"
        )
