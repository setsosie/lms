"""Base class for LLM providers."""

import contextvars
import hashlib
import itertools
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Awaitable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TypeVar

from lms.config import SEED_SPACE, ProviderConfig

T = TypeVar("T")


@dataclass
class Message:
    """A message in a conversation."""

    role: str  # 'user', 'assistant', or 'system'
    content: str


@dataclass
class TokenUsage:
    """Token usage statistics from an API call."""

    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0  # Tokens read from cache (cheaper)
    cache_write_tokens: int = 0  # Tokens written to cache (Anthropic)

    @property
    def total_tokens(self) -> int:
        """Total tokens used."""
        return self.input_tokens + self.output_tokens

    @property
    def effective_input_tokens(self) -> int:
        """Non-cached input tokens (the expensive ones)."""
        return self.input_tokens - self.cache_read_tokens


# What ends a thinking block. Models that think (Qwen3, DeepSeek-R1 and others)
# emit their scratch work first, then this tag, then the answer.
_THINKING_END = "</think>"
_THINKING_START = "<think>"


def split_thinking(text: str) -> tuple[str, str]:
    """Split a reply into (thinking, answer).

    Some chat templates supply the opening tag themselves, so the reply starts
    inside the thinking block and only the closing tag appears in it. The
    answer is what follows the last closing tag: thinking may quote the tag,
    and a model's own reference parser splits there too.

    A reply with no closing tag is all answer, which is every model that does
    not think and also a thinking reply cut off before it finished when the
    template supplied the opening tag. The two cannot be told apart here. A
    reply that opens with the tag itself and never closes it can: a model that
    does not think does not start its answer with `<think>`, so that reply is
    all thinking, cut off at the token cap, and its answer is empty.

    Args:
        text: The reply exactly as the server returned it.

    Returns:
        The thinking, stripped, and the answer with only the newlines that
        separated it from the tag removed.
    """
    thinking, tag, answer = text.rpartition(_THINKING_END)
    if not tag:
        opened = text.lstrip()
        if opened.startswith(_THINKING_START):
            return opened.removeprefix(_THINKING_START).strip(), ""
        return "", text
    return thinking.strip().removeprefix(_THINKING_START).strip(), answer.lstrip("\n")


# --- Request scopes -------------------------------------------------------------
#
# Requests that run concurrently under `asyncio.gather` reach the provider in
# whatever order their replies come back, so a seed drawn from one process-wide
# count goes to whichever coroutine asks first and a re-run at the same seed
# samples differently. A scope names the task a request belongs to; inside one,
# a request's seed depends on the run's seed, the scope and how many requests
# the scope made before it, and on nothing about the other tasks.
#
# Each task under `gather` runs in a copy of the context it was created in, so
# a scope entered inside a task is seen by that task alone.

_SCOPE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "lms_request_scope", default=None
)

# Keyed by scope, for the whole process: a scope entered a second time (another
# phase, another session of the same group) carries on from where it stopped
# rather than repeating its seeds.
_SCOPE_TURNS: defaultdict[str, "itertools.count[int]"] = defaultdict(itertools.count)


@contextmanager
def request_scope(name: str) -> Iterator[str]:
    """Derive the seeds of the requests made inside from `name`.

    Give each task that runs concurrently with others its own name, such as
    `"g3:agent-2"`: tasks that share one share its count, and their seeds again
    depend on which asks first. Inside another scope the name is appended to
    the outer one, `"g3:group-1/researcher-0"`, so a name need only be unique
    among its siblings.

    Args:
        name: The task's name within the enclosing scope, if any.

    Yields:
        The full scope, outer names included.
    """
    if not name:
        raise ValueError("a request scope needs a name")
    outer = _SCOPE.get()
    scope = f"{outer}/{name}" if outer else name
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SCOPE.reset(token)


async def scoped(name: str, awaitable: Awaitable[T]) -> T:
    """Await `awaitable` inside `request_scope(name)`.

    For wrapping each task handed to `asyncio.gather`:
    `gather(*(scoped(f"g{gen}:{a.id}", a.propose(...)) for a in agents))`.
    """
    with request_scope(name):
        return await awaitable


def scoped_seed(run_seed: int) -> int | None:
    """The next request's seed in the current scope, or None outside any.

    sha256 rather than `hash`, which Python salts per process for strings: the
    same run seed, scope and turn give the same seed in every process.
    Distinct requests collide with probability 2**-31 per pair.
    """
    scope = _SCOPE.get()
    if scope is None:
        return None
    turn = next(_SCOPE_TURNS[scope])
    digest = hashlib.sha256(f"{run_seed}:{scope}:{turn}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % SEED_SPACE


@dataclass
class GenerationResponse:
    """Response from an LLM generation call.

    Like a letter received from a mathematician - contains the content
    and a record of the correspondence cost.

    `content` is the answer only. `thinking` is the scratch work a thinking
    model produced before it, which nothing downstream may parse, quote back
    to the model or count as a proposal. Its tokens are in `usage` all the
    same: the model spent them.
    """

    content: str
    usage: TokenUsage
    provider: str
    thinking: str = ""


class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers."""

    name: str = "base"

    #: `ProviderConfig` fields this provider's API has no way to carry. A run
    #: that sets one sends the same requests as a run that does not, so its
    #: record must not read as if the setting took effect.
    unsupported_settings: tuple[str, ...] = ()

    def __init__(self, config: ProviderConfig) -> None:
        """Initialize the provider with configuration.

        Args:
            config: Provider configuration with API key and model
        """
        self.config = config
        self.total_tokens_used = 0

    @abstractmethod
    async def generate(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
        max_tokens: int | None = None,
    ) -> GenerationResponse:
        """Generate a response from the LLM.

        Args:
            messages: Conversation history
            system_prompt: Optional system prompt
            max_tokens: Maximum tokens in response (defaults to config.max_tokens)

        Returns:
            GenerationResponse with content and token usage
        """
        pass

    def settings_not_sent(self) -> list[str]:
        """The config fields set for this provider that its requests ignore."""
        return [
            field
            for field in self.unsupported_settings
            if getattr(self.config, field) is not None
        ]

    def _track_usage(self, usage: TokenUsage) -> None:
        """Track cumulative token usage."""
        self.total_tokens_used += usage.total_tokens
