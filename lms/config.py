"""Configuration management for LMS."""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Per-request completion cap when LMS_<PROVIDER>_MAX_TOKENS is unset. 64k
# matches the hosted Claude Opus 4.5 output limit; a self-hosted endpoint
# should set the env var to fit its served context window instead (issue #17:
# vLLM 400s any request where prompt_tokens + max_tokens > max_model_len).
DEFAULT_MAX_TOKENS = 64_000


def _max_tokens_from_env(var: str) -> int:
    """Read a per-request completion cap from the environment.

    Blank is treated as unset, matching every other read in `Config.from_env`.
    Anything else must parse as a positive integer: a bad value raises here,
    at config load, rather than surfacing generations later as an HTTP 400
    that reads like a malformed request.
    """
    raw = os.getenv(var) or None
    if raw is None:
        return DEFAULT_MAX_TOKENS
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{var} must be an integer, got {raw!r}") from None
    if value <= 0:
        raise ValueError(f"{var} must be positive, got {value}")
    return value


#: How long one request may wait for its reply, in seconds. The server sends
#: nothing until a non-streamed reply is finished, so this caps how long a
#: reply can be: at about 100 tokens/s, 300 s is about 30,000 tokens.
DEFAULT_REQUEST_TIMEOUT_S = 300.0

#: The hosted Anthropic and Google APIs' timeout when their env var is unset.
#: Anthropic streams, so its timeout bounds a silence between chunks rather
#: than a reply; a Gemini reply arrives whole, and one near the 64k-token cap
#: takes longer than 300 s.
HOSTED_REQUEST_TIMEOUT_S = 600.0

#: The OpenAI SDK's own default. A timed-out request is sent again this many
#: times, each one waiting the full timeout, before the error reaches the run.
DEFAULT_MAX_RETRIES = 2


def _timeout_from_env(var: str, default: float = DEFAULT_REQUEST_TIMEOUT_S) -> float:
    """Read a request timeout in seconds; blank is unset, as for max tokens."""
    raw = os.getenv(var) or None
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{var} must be a number of seconds, got {raw!r}") from None
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{var} must be positive and finite, got {raw!r}")
    return value


def _retries_from_env(var: str) -> int:
    """Read a retry count; blank is unset. 0 means one attempt only."""
    raw = os.getenv(var) or None
    if raw is None:
        return DEFAULT_MAX_RETRIES
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{var} must be an integer, got {raw!r}") from None
    if value < 0:
        raise ValueError(f"{var} must be 0 or more, got {value}")
    return value


#: Seeds are drawn from, and wrap within, [0, SEED_SPACE): what a 32-bit signed
#: integer holds, which every OpenAI-compatible server accepts.
SEED_SPACE = 2**31


@dataclass
class ProviderConfig:
    """Configuration for an LLM provider."""

    api_key: str
    model: str
    max_tokens: int = DEFAULT_MAX_TOKENS
    # OpenAI-compatible endpoint (vLLM, SGLang, Ollama). None = the hosted API.
    base_url: str | None = None
    # The run's sampling seed. Set, every request carries a seed derived from
    # it; None sends none. A local server otherwise samples from its own engine
    # seed, so two runs against freshly started servers come out identical.
    # The Anthropic and Google APIs take no seed (`settings_not_sent`).
    seed: int | None = None
    # Most thinking tokens a reply may spend before the model must answer.
    # A local server needs a reasoning parser to take it, and refuses every
    # request that carries it without one; None leaves thinking unbounded.
    # Claude gets it as its extended-thinking budget (1024 or more, below
    # max_tokens); None or 0 means Claude does not think. Not sent to the
    # Google API (`settings_not_sent`).
    thinking_budget: int | None = None
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S
    max_retries: int = DEFAULT_MAX_RETRIES


@dataclass
class Config:
    """Main configuration for LMS experiments."""

    # Provider settings
    anthropic: Optional[ProviderConfig] = None
    openai: Optional[ProviderConfig] = None
    google: Optional[ProviderConfig] = None
    default_provider: str = "anthropic"

    # Experiment settings
    n_agents: int = 3
    n_generations: int = 6
    experiments_dir: Path = field(default_factory=lambda: Path("experiments"))

    # Working Group settings
    use_working_groups: bool = False  # Enable working group mode
    n_working_groups: int = 3  # Number of parallel groups per generation
    group_size: int = 3  # Members per group (1 chair + 1 scribe + N-2 researchers)
    max_turns_per_group: int = 5  # Max conversation turns per group
    max_repair_attempts: int = 2  # Scribe repair turns after a failed verify
    use_planning_panel: bool = True  # Use planning panel for task allocation

    @classmethod
    def from_env(cls, env_path: Optional[Path] = None) -> "Config":
        """Load configuration from environment variables."""
        if env_path:
            load_dotenv(env_path)
        else:
            load_dotenv()

        config = cls()

        # Every read below uses `or`, not os.getenv's default argument: a `.env`
        # copied from `.env.example` leaves keys bare, which yields "" rather
        # than an unset variable. An empty string is never a valid model name,
        # provider name, or URL, so treat blank as absent throughout.

        # Load Anthropic config
        anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        if anthropic_key:
            config.anthropic = ProviderConfig(
                api_key=anthropic_key,
                model=os.getenv("LMS_ANTHROPIC_MODEL") or "claude-opus-4-5-20251101",
                max_tokens=_max_tokens_from_env("LMS_ANTHROPIC_MAX_TOKENS"),
                request_timeout_s=_timeout_from_env(
                    "LMS_ANTHROPIC_TIMEOUT", HOSTED_REQUEST_TIMEOUT_S
                ),
                max_retries=_retries_from_env("LMS_ANTHROPIC_MAX_RETRIES"),
            )

        # Load OpenAI config
        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            config.openai = ProviderConfig(
                api_key=openai_key,
                model=os.getenv("LMS_OPENAI_MODEL") or "gpt-5.2",
                max_tokens=_max_tokens_from_env("LMS_OPENAI_MAX_TOKENS"),
                # Blank here would hand the SDK a relative URL.
                base_url=os.getenv("LMS_OPENAI_BASE_URL") or None,
                request_timeout_s=_timeout_from_env("LMS_OPENAI_TIMEOUT"),
                max_retries=_retries_from_env("LMS_OPENAI_MAX_RETRIES"),
            )

        # Load Google config
        google_key = os.getenv("GOOGLE_API_KEY")
        if google_key:
            config.google = ProviderConfig(
                api_key=google_key,
                model=os.getenv("LMS_GOOGLE_MODEL") or "gemini-3",
                max_tokens=_max_tokens_from_env("LMS_GOOGLE_MAX_TOKENS"),
                request_timeout_s=_timeout_from_env(
                    "LMS_GOOGLE_TIMEOUT", HOSTED_REQUEST_TIMEOUT_S
                ),
                max_retries=_retries_from_env("LMS_GOOGLE_MAX_RETRIES"),
            )

        config.default_provider = os.getenv("LMS_DEFAULT_PROVIDER") or "anthropic"

        return config

    def get_provider_config(self, provider: str) -> ProviderConfig:
        """Get configuration for a specific provider."""
        configs = {
            "anthropic": self.anthropic,
            "openai": self.openai,
            "google": self.google,
        }

        provider_config = configs.get(provider)
        if provider_config is None:
            raise ValueError(
                f"Provider '{provider}' not configured. "
                f"Set {provider.upper()}_API_KEY in .env"
            )
        return provider_config

    def available_providers(self) -> list[str]:
        """List providers that have API keys configured."""
        providers = []
        if self.anthropic:
            providers.append("anthropic")
        if self.openai:
            providers.append("openai")
        if self.google:
            providers.append("google")
        return providers
