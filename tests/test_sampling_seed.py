"""Each run samples from its own seed.

Batch q1's arms rehearsal ran nine single-agent I9 runs, each against a freshly
started vLLM server. Eight finished, and all eight were the same run token for
token: 11 calls, 294,028 prompt and 51,529 completion tokens each. Requests
carried no seed, so every fresh server sampled from its engine seed (0) in the
same order. The arm meant to be nine independent agents was one agent, counted
eight times.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

import lms.providers.base as base
import lms.providers.openai as openai_provider
import lms.run
from lms.config import SEED_SPACE, Config, ProviderConfig
from lms.providers.base import Message, request_scope, scoped, scoped_seed
from lms.providers.openai import OpenAIProvider
from lms.society import GenerationResult, Society
from tests.test_society import MockProvider


def _reply() -> SimpleNamespace:
    return SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=1, completion_tokens=1, prompt_tokens_details=None
        ),
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
    )


def _provider(seed: int | None) -> OpenAIProvider:
    provider = OpenAIProvider(
        ProviderConfig(api_key="EMPTY", model="lms-generalist", seed=seed)
    )
    provider.client.chat.completions.create = mock.AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda **_: _reply()
    )
    return provider


def _seeds(provider: OpenAIProvider) -> list[object]:
    calls = provider.client.chat.completions.create.call_args_list  # type: ignore[attr-defined]
    return [call.kwargs.get("seed", "absent") for call in calls]


# --- The provider ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_seeded_provider_sends_a_seed_with_every_request() -> None:
    provider = _provider(seed=1234)
    for _ in range(3):
        await provider.generate([])
    seeds = _seeds(provider)
    assert all(isinstance(s, int) for s in seeds)
    assert len(set(seeds)) == 3, "the same seed twice repeats a sample"


@pytest.mark.asyncio
async def test_no_two_requests_in_a_run_share_a_seed() -> None:
    """A society can hold one provider per agent, all from the run's seed.
    Agents with the same prompt and the same seed would answer alike."""
    first, second = _provider(seed=1234), _provider(seed=1234)
    for _ in range(3):
        await first.generate([])
        await second.generate([])
    seeds = _seeds(first) + _seeds(second)
    assert len(set(seeds)) == 6


@pytest.mark.asyncio
async def test_different_runs_get_different_seeds() -> None:
    a, b = _provider(seed=1), _provider(seed=2_000_000_000)
    await a.generate([])
    await b.generate([])
    assert _seeds(a) != _seeds(b)


@pytest.mark.asyncio
async def test_an_unseeded_provider_sends_no_seed() -> None:
    """The hosted API path is unchanged unless a seed is configured."""
    provider = _provider(seed=None)
    await provider.generate([])
    assert _seeds(provider) == ["absent"]


@pytest.mark.asyncio
async def test_seeds_stay_in_range() -> None:
    provider = _provider(seed=2**31 - 1)
    for _ in range(3):
        await provider.generate([])
    assert all(0 <= s < 2**31 for s in _seeds(provider))  # type: ignore[operator]


@pytest.mark.asyncio
async def test_outside_a_scope_seeds_count_up_from_the_run_seed() -> None:
    """With no request scope, a request's seed is what it always was."""
    provider = _provider(seed=1234)
    start = next(openai_provider._REQUESTS)
    for _ in range(3):
        await provider.generate([])
    assert _seeds(provider) == [(1234 + start + k) % SEED_SPACE for k in (1, 2, 3)]


# --- Request scopes -------------------------------------------------------------
#
# Agents and working groups run under `asyncio.gather`, so which one asks for
# the process's next seed depends on whose reply came back first. Inside a
# scope a request's seed depends on the run seed, the scope and its turn.


@pytest.fixture
def fresh_scopes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scope turns start at zero, as in a new process."""
    monkeypatch.setattr(base, "_SCOPE_TURNS", defaultdict(itertools.count))


def _jittery(seed: int, delays: random.Random) -> tuple[OpenAIProvider, list]:
    """One provider shared by every task, whose replies take random times.

    Returns the provider and, in the order requests were sent, each one's
    prompt (the task that sent it) and seed.
    """
    provider = OpenAIProvider(ProviderConfig(api_key="EMPTY", model="m", seed=seed))
    sent: list[tuple[str, int]] = []

    async def _create(**kwargs: object) -> SimpleNamespace:
        messages = kwargs["messages"]
        sent.append((messages[0]["content"], kwargs["seed"]))  # type: ignore[index,arg-type]
        await asyncio.sleep(delays.random() / 200)
        return _reply()

    provider.client.chat.completions.create = _create  # type: ignore[method-assign,assignment]
    return provider, sent


async def _agent(provider: OpenAIProvider, name: str) -> None:
    for _ in range(4):
        await provider.generate([Message(role="user", content=name)])


async def _generation(
    order: int, *, scope: bool
) -> tuple[dict[str, list[int]], list[str]]:
    """Three agents at once: each one's seeds, and the order they were sent in."""
    base._SCOPE_TURNS.clear()
    provider, sent = _jittery(seed=1234, delays=random.Random(order))
    names = ["agent-0", "agent-1", "agent-2"]
    if scope:
        await asyncio.gather(*(scoped(f"g3:{n}", _agent(provider, n)) for n in names))
    else:
        await asyncio.gather(*(_agent(provider, n) for n in names))
    seeds: dict[str, list[int]] = defaultdict(list)
    for name, seed in sent:
        seeds[name].append(seed)
    return dict(seeds), [name for name, _ in sent]


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_scopes")
async def test_in_a_scope_seeds_do_not_depend_on_reply_order() -> None:
    trials = [await _generation(order, scope=True) for order in range(6)]
    orders = {tuple(sent) for _, sent in trials}
    assert len(orders) > 1, "the replies never came back in a different order"
    first, _ = trials[0]
    assert all(seeds == first for seeds, _ in trials)
    every = [s for seeds in first.values() for s in seeds]
    assert len(set(every)) == len(every) == 12


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_scopes")
async def test_outside_a_scope_seeds_follow_reply_order() -> None:
    """Why scopes exist: the same run, replies reordered, samples differently.

    The process count runs on between trials, so compare each agent's seeds
    as offsets from the trial's first.
    """
    trials = [await _generation(order, scope=False) for order in range(6)]
    offsets = set()
    for seeds, _ in trials:
        first = min(s for agent in seeds.values() for s in agent)
        offsets.add(
            tuple(
                (name, tuple(s - first for s in agent))
                for name, agent in sorted(seeds.items())
            )
        )
    assert len(offsets) > 1


@pytest.mark.usefixtures("fresh_scopes")
def test_a_scoped_seed_is_the_same_in_every_process() -> None:
    """sha256 of (run seed, scope, turn), not Python's per-process `hash`."""
    with request_scope("g3:agent-2"):
        assert [scoped_seed(1234), scoped_seed(1234)] == [1267279882, 82309316]


@pytest.mark.usefixtures("fresh_scopes")
def test_scoped_seeds_differ_by_scope_run_and_turn() -> None:
    def three(run_seed: int, name: str) -> list[int | None]:
        with request_scope(name):
            return [scoped_seed(run_seed) for _ in range(3)]

    a, b = three(1234, "g3:agent-0"), three(1234, "g3:agent-1")
    other_run = three(99, "g3:agent-2")
    again = three(1234, "g3:agent-0")  # a scope entered twice carries on
    every = a + b + other_run + again
    assert len(set(every)) == 12
    assert all(s is not None and 0 <= s < SEED_SPACE for s in every)


@pytest.mark.usefixtures("fresh_scopes")
def test_scopes_nest_and_end_with_their_block() -> None:
    assert scoped_seed(1) is None
    with request_scope("g3:group-1") as outer:
        with request_scope("researcher-0") as inner:
            assert inner == "g3:group-1/researcher-0"
        assert outer == "g3:group-1"
    assert scoped_seed(1) is None


@pytest.mark.asyncio
async def test_a_scope_is_seen_only_by_its_own_task() -> None:
    async def outside() -> int | None:
        await asyncio.sleep(0)
        return scoped_seed(1)

    async def inside() -> int | None:
        await asyncio.sleep(0)
        return scoped_seed(1)

    unscoped, in_scope = await asyncio.gather(outside(), scoped("g0:a", inside()))
    assert unscoped is None and in_scope is not None


@pytest.mark.asyncio
async def test_scoped_returns_the_result_and_ends_the_scope_on_error() -> None:
    async def value() -> int:
        return 7

    async def fails() -> None:
        raise RuntimeError("boom")

    assert await scoped("g0:a", value()) == 7
    with pytest.raises(RuntimeError):
        await scoped("g0:a", fails())
    assert scoped_seed(1) is None


def test_a_scope_needs_a_name() -> None:
    with pytest.raises(ValueError):
        with request_scope(""):
            pass


@pytest.mark.asyncio
async def test_scoped_requests_leave_the_process_count_alone() -> None:
    """Requests outside every scope keep the seeds they would have had."""
    provider = _provider(seed=1234)
    start = next(openai_provider._REQUESTS)
    with request_scope("g0:agent-0"):
        await provider.generate([])
        await provider.generate([])
    await provider.generate([])
    assert _seeds(provider)[-1] == (1234 + start + 1) % SEED_SPACE


# --- The run --------------------------------------------------------------------


@pytest.fixture
def quiet_run(monkeypatch: pytest.MonkeyPatch) -> list[ProviderConfig]:
    """Runs that build their providers and stop: the configs they were given."""
    made: list[ProviderConfig] = []

    def _create(name: str, cfg: ProviderConfig) -> MockProvider:
        made.append(cfg)
        return MockProvider(cfg)

    async def _generation(self: Society, generation: int) -> GenerationResult:
        self.current_generation = generation + 1
        return GenerationResult(
            generation=generation,
            artifacts_created=0,
            artifacts_verified=0,
            artifacts_referenced=0,
            fresh_creations=0,
        )

    monkeypatch.setattr("lms.run.create_provider", _create)
    monkeypatch.setattr(Society, "run_generation", _generation)
    return made


async def _run(tmp_path: Path, name: str, **kwargs: object) -> dict:
    out = tmp_path / name
    await lms.run.run_experiment(
        n_agents=1,
        n_generations=1,
        provider_name="openai",
        output_dir=out,
        config=Config(openai=ProviderConfig(api_key="k", model="m")),
        verifier_type="mock",
        **kwargs,  # type: ignore[arg-type]
    )
    return json.loads((out / "metadata.json").read_text())


@pytest.mark.asyncio
async def test_a_run_without_a_seed_draws_one_and_records_it(
    tmp_path: Path, quiet_run: list[ProviderConfig]
) -> None:
    first = await _run(tmp_path, "a")
    second = await _run(tmp_path, "b")
    assert isinstance(first["sampling_seed"], int)
    assert first["sampling_seed"] != second["sampling_seed"]
    assert [c.seed for c in quiet_run] == [
        first["sampling_seed"],
        second["sampling_seed"],
    ]


@pytest.mark.asyncio
async def test_a_given_seed_reaches_the_provider_and_the_record(
    tmp_path: Path, quiet_run: list[ProviderConfig]
) -> None:
    metadata = await _run(tmp_path, "a", sampling_seed=7)
    assert metadata["sampling_seed"] == 7
    assert [c.seed for c in quiet_run] == [7]


@pytest.mark.asyncio
async def test_a_resumed_run_samples_afresh_and_records_it(
    tmp_path: Path, quiet_run: list[ProviderConfig]
) -> None:
    """Under its own key, like the other `_resume` fields: the original run's
    seed stays as it was."""
    await _run(tmp_path, "a", sampling_seed=7)
    await lms.run.resume_experiment(
        checkpoint_dir=tmp_path / "a",
        target_generations=2,
        config=Config(openai=ProviderConfig(api_key="k", model="m")),
        verifier_type="mock",
        sampling_seed=9,
    )
    metadata = json.loads((tmp_path / "a" / "metadata.json").read_text())
    assert metadata["sampling_seed"] == 7
    assert metadata["sampling_seed_resume"] == 9
    assert [c.seed for c in quiet_run] == [7, 9]


# --- The command line -----------------------------------------------------------


def _main_kwargs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> dict[str, object]:
    config = Config(openai=ProviderConfig(api_key="k", model="m"))
    monkeypatch.setattr(
        lms.run.Config, "from_env", classmethod(lambda cls, path=None: config)
    )
    calls: list[dict[str, object]] = []

    async def _fake(**kwargs: object) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(lms.run, "run_experiment", _fake)
    monkeypatch.setattr(lms.run, "resume_experiment", _fake)
    monkeypatch.setattr(
        sys,
        "argv",
        ["lms.run", "--provider", "openai", "--output", str(tmp_path), *argv],
    )
    lms.run.main()
    (kwargs,) = calls
    return kwargs


@pytest.mark.parametrize("resume", [False, True])
def test_the_seed_flag_reaches_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume: bool
) -> None:
    monkeypatch.delenv("LMS_SEED", raising=False)
    argv = ["--seed", "42"] + (["--resume", str(tmp_path)] if resume else [])
    assert _main_kwargs(tmp_path, monkeypatch, argv)["sampling_seed"] == 42


def test_the_environment_can_set_the_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batch job sets it without touching the run script."""
    monkeypatch.setenv("LMS_SEED", "43")
    assert _main_kwargs(tmp_path, monkeypatch, [])["sampling_seed"] == 43


def test_the_flag_wins_over_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LMS_SEED", "43")
    assert _main_kwargs(tmp_path, monkeypatch, ["--seed", "44"])["sampling_seed"] == 44


def test_no_seed_anywhere_leaves_the_run_to_draw_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LMS_SEED", raising=False)
    assert _main_kwargs(tmp_path, monkeypatch, [])["sampling_seed"] is None


@pytest.mark.parametrize("raw", ["x", "-1", str(2**31)])
def test_a_bad_seed_in_the_environment_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("LMS_SEED", raw)
    with pytest.raises(SystemExit):
        _main_kwargs(tmp_path, monkeypatch, [])


# --- The society's concurrent tasks run in their own scopes ---------------------


class _ScopeRecorder(MockProvider):
    """Notes the request scope of every call, replying in a shuffled order."""

    def __init__(self, config: ProviderConfig, order_seed: int) -> None:
        super().__init__(config)
        self.scopes: list[str | None] = []
        self._delays = random.Random(order_seed)

    async def generate(self, messages, system_prompt=None, max_tokens=None):
        self.scopes.append(base._SCOPE.get())
        await asyncio.sleep(self._delays.random() / 100)
        return await super().generate(messages, system_prompt, max_tokens)


@pytest.mark.parametrize("iterative", [False, True])
async def test_each_agent_s_requests_run_in_a_scope_of_its_own(iterative: bool) -> None:
    from lms.lean.mock import MockLeanVerifier

    provider = _ScopeRecorder(ProviderConfig("k", "m", seed=7), order_seed=1)
    society = Society(n_agents=3, provider=provider, verifier=MockLeanVerifier())
    society.iterative_mode = iterative

    await society.run_generation(0)

    mode = "iterative" if iterative else "propose"
    assert set(provider.scopes) == {f"g0:{mode}:{a.id}" for a in society.agents}


def test_peer_review_assignment_follows_the_run_seed() -> None:
    def order(seed: int | None) -> list[float]:
        provider = MockProvider(ProviderConfig("k", "m", seed=seed))
        society = Society(n_agents=1, provider=provider)
        return [society._review_rng(3).random() for _ in range(3)]

    assert order(7) == order(7)
    assert order(7) != order(8)
    assert order(None) != order(None)
