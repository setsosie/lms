"""LLM Provider abstraction for LMS."""

from typing import Callable

from lms.config import ProviderConfig
from lms.providers.base import (
    BaseLLMProvider,
    GenerationResponse,
    Message,
    TokenUsage,
    request_scope,
    scoped,
)
from lms.providers.anthropic import AnthropicProvider
from lms.providers.openai import OpenAIProvider
from lms.providers.google import GoogleProvider

__all__ = [
    "BaseLLMProvider",
    "GenerationResponse",
    "Message",
    "TokenUsage",
    "request_scope",
    "scoped",
    "AnthropicProvider",
    "OpenAIProvider",
    "GoogleProvider",
    "create_provider",
]


def create_provider(name: str, config: ProviderConfig) -> BaseLLMProvider:
    """Create an LLM provider by name.

    Args:
        name: Provider name ('anthropic', 'openai', or 'google')
        config: Provider configuration with API key and model

    Returns:
        Configured provider instance

    Raises:
        ValueError: If provider name is unknown
    """
    # Typed as constructors rather than classes: the abstract base cannot be
    # instantiated, and a `type[BaseLLMProvider]` value would let mypy think
    # that is what happens here.
    providers: dict[str, Callable[[ProviderConfig], BaseLLMProvider]] = {
        "anthropic": AnthropicProvider,
        "openai": OpenAIProvider,
        "google": GoogleProvider,
    }

    provider_class = providers.get(name)
    if provider_class is None:
        raise ValueError(f"Unknown provider: {name}")

    return provider_class(config)
