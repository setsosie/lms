"""How a run ends: its exit status, a signal's checkpoint, and files a kill can't tear.

`lms_run.sbatch` and `lms_q_pack.sh` tell a crashed run from a finished one by
the exit status alone. Every refusal used to print "Error: ..." and return,
and a run that raised mid-way checkpointed and returned too, so both exited 0.

The SIGINT/SIGTERM handler wrote the checkpoint from inside the signal frame,
which can open anywhere, including inside the periodic checkpoint itself.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest

import lms.run
from lms.config import Config, ProviderConfig
from lms.crash_log import CrashRecoveryLog
from lms.goals import Goal
from lms.run import resume_experiment, run_experiment
from lms.society import FOUNDATION_SNAPSHOT, BudgetExceeded, GenerationResult, Society
from tests.test_resume_foundation import _checkpoint
from tests.test_society import MockProvider

CONFIG = Config(anthropic=ProviderConfig(api_key="k", model="m"))


def _done(society: Society, generation: int) -> GenerationResult:
    """What a generation that finished hands back."""
    society.current_generation = generation + 1
    return GenerationResult(
        generation=generation,
        artifacts_created=0,
        artifacts_verified=0,
        artifacts_referenced=0,
        fresh_creations=0,
    )


@pytest.fixture
def mock_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("lms.run.create_provider", lambda name, cfg: MockProvider(cfg))


async def _run(out: Path, n_generations: int = 3, **kwargs: object) -> None:
    await run_experiment(
        n_agents=1,
        n_generations=n_generations,
        provider_name="anthropic",
        output_dir=out,
        config=CONFIG,
        verifier_type="mock",
        **kwargs,  # type: ignore[arg-type]
    )


def _write_resume_metadata(run_dir: Path) -> None:
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "provider": "anthropic",
                "n_agents": 1,
                "generations_completed": 1,
                "total_tokens_used": 0,
            }
        )
    )


# --- Exit status ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "config"),
    [
        (["--groups"], CONFIG),
        (["--groups", "--goal", "stacks-ch4-phase1", "--iterative"], CONFIG),
        (["--prompt-file", "{tmp}/missing.json"], CONFIG),
        (["--prompt-file", "{tmp}/bad.json"], CONFIG),
        (["--resume", "{tmp}/no-such-run"], CONFIG),
        ([], Config()),
        (["--provider", "google"], CONFIG),
        (["--mixed", "--agents", "2"], CONFIG),
        (["--goal", "no-such-goal"], CONFIG),
    ],
    ids=[
        "groups-without-goal",
        "groups-and-iterative",
        "prompt-file-missing",
        "prompt-file-invalid",
        "resume-dir-missing",
        "no-api-keys",
        "provider-not-configured",
        "mixed-short-of-providers",
        "unknown-goal",
    ],
)
def test_a_refusal_exits_1_with_its_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    config: Config,
) -> None:
    (tmp_path / "bad.json").write_text("not json")
    monkeypatch.delenv("LMS_PROMPT_FILE", raising=False)
    monkeypatch.setattr(
        lms.run.Config, "from_env", classmethod(lambda cls, path=None: config)
    )

    async def _never(**kwargs: object) -> None:
        raise AssertionError("a refused run must not start")

    monkeypatch.setattr(lms.run, "run_experiment", _never)
    monkeypatch.setattr(lms.run, "resume_experiment", _never)
    monkeypatch.setattr(
        sys,
        "argv",
        ["lms.run", "--output", str(tmp_path / "out")]
        + [a.format(tmp=tmp_path) for a in argv],
    )

    with pytest.raises(SystemExit) as exc:
        lms.run.main()

    assert exc.value.code == 1
    assert "Error:" in capsys.readouterr().out


def test_listing_goals_is_not_a_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["lms.run", "--list-goals"])
    lms.run.main()


async def test_a_seed_that_does_not_build_stops_the_run_before_it_spends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mock_provider: None
) -> None:
    """`restore_foundation`'s result already stopped a resume; the reset's was dropped."""

    async def _broken(self: Society) -> bool:
        return False

    generated: list[int] = []

    async def _generation(self: Society, generation: int) -> GenerationResult:
        generated.append(generation)
        return _done(self, generation)

    monkeypatch.setattr(Society, "reset_foundation", _broken)
    monkeypatch.setattr(Society, "run_generation", _generation)

    with pytest.raises(SystemExit) as exc:
        await _run(tmp_path / "out")

    assert exc.value.code == 1
    assert generated == []


async def test_a_run_that_raises_checkpoints_and_then_exits_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mock_provider: None
) -> None:
    async def _generation(self: Society, generation: int) -> GenerationResult:
        if generation == 1:
            raise RuntimeError("the server went away")
        return _done(self, generation)

    monkeypatch.setattr(Society, "run_generation", _generation)
    out = tmp_path / "out"

    with pytest.raises(RuntimeError, match="the server went away"):
        await _run(out, checkpoint_interval=10)

    # Everything the crash path wrote before is still written.
    results = json.loads((out / "results.json").read_text())
    assert results["checkpoint"]["current_generation"] == 1
    assert json.loads((out / "metadata.json").read_text())["generations_completed"] == 1
    errors = [e for e in CrashRecoveryLog(out).read_events() if e["event"] == "error"]
    assert errors[0]["data"]["message"] == "the server went away"


async def test_a_budget_stop_is_a_normal_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mock_provider: None
) -> None:
    """An exhausted budget is a result, not a crash (calibration program, Phase C)."""

    async def _generation(self: Society, generation: int) -> GenerationResult:
        if generation == 1:
            raise BudgetExceeded("over budget")
        return _done(self, generation)

    monkeypatch.setattr(Society, "run_generation", _generation)
    await _run(tmp_path / "out")


@pytest.mark.parametrize(
    "break_it", ["no-foundation-snapshot", "groups-without-goal", "foundation-fails"]
)
async def test_a_resume_that_refuses_exits_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mock_provider: None,
    break_it: str,
) -> None:
    run_dir = tmp_path / "run"
    await _checkpoint(run_dir)
    _write_resume_metadata(run_dir)
    if break_it == "no-foundation-snapshot":
        (run_dir / FOUNDATION_SNAPSHOT).unlink()
    if break_it == "foundation-fails":

        async def _fails(self: Society) -> bool:
            return False

        monkeypatch.setattr(Society, "restore_foundation", _fails)

    async def _never(self: Society, generation: int) -> GenerationResult:
        raise AssertionError("a refused resume must not generate")

    monkeypatch.setattr(Society, "run_generation", _never)

    with pytest.raises(SystemExit) as exc:
        await resume_experiment(
            checkpoint_dir=run_dir,
            target_generations=3,
            config=CONFIG,
            verifier_type="mock",
            use_working_groups=break_it == "groups-without-goal",
        )
    assert exc.value.code == 1


# --- Signals ----------------------------------------------------------------------


async def test_a_signal_during_a_checkpoint_waits_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mock_provider: None
) -> None:
    """The old handler saved from inside the signal frame, so a SIGTERM landing in
    the periodic checkpoint wrote a second checkpoint inside the first."""
    depth = 0
    deepest = 0
    saves = 0
    original_save = Society.save

    def _save(self: Society, output_dir: Path) -> None:
        nonlocal depth, deepest, saves
        depth += 1
        deepest = max(deepest, depth)
        saves += 1
        try:
            if saves == 1:
                os.kill(os.getpid(), signal.SIGTERM)
            original_save(self, output_dir)
        finally:
            depth -= 1

    async def _generation(self: Society, generation: int) -> GenerationResult:
        if generation > 0:
            await asyncio.sleep(3600)
        return _done(self, generation)

    monkeypatch.setattr(Society, "save", _save)
    monkeypatch.setattr(Society, "run_generation", _generation)
    out = tmp_path / "out"

    with pytest.raises(SystemExit) as exc:
        await _run(out, checkpoint_interval=1)

    assert exc.value.code == 0
    assert deepest == 1, "a checkpoint was written inside another"
    assert saves == 2, "the periodic checkpoint, then the signal's"
    # Nothing after generation 0 finished.
    results = json.loads((out / "results.json").read_text())
    assert results["checkpoint"]["current_generation"] == 1


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
async def test_a_signal_mid_generation_checkpoints_without_waiting_for_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mock_provider: None,
    sig: signal.Signals,
) -> None:
    """A generation can outlast Slurm's grace between SIGTERM and SIGKILL."""

    async def _generation(self: Society, generation: int) -> GenerationResult:
        if generation == 1:
            os.kill(os.getpid(), sig)
            await asyncio.sleep(3600)
        return _done(self, generation)

    monkeypatch.setattr(Society, "run_generation", _generation)
    out = tmp_path / "out"
    goal = Goal(name="t", description="d", source="s", seed="")

    start = time.monotonic()
    with pytest.raises(SystemExit) as exc:
        await _run(out, checkpoint_interval=10, goal=goal)

    assert exc.value.code == 0
    assert time.monotonic() - start < lms.run.SHUTDOWN_UNWIND_S
    results = json.loads((out / "results.json").read_text())
    assert results["checkpoint"]["current_generation"] == 1
    assert (out / "goal.json").exists()
    shutdowns = [
        e for e in CrashRecoveryLog(out).read_events() if e["event"] == "shutdown"
    ]
    assert shutdowns == [
        {
            "timestamp": shutdowns[0]["timestamp"],
            "event": "shutdown",
            "data": {"reason": f"signal {sig.name}", "last_generation": 0},
        }
    ]


async def test_a_resumed_run_checkpoints_on_a_signal_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mock_provider: None
) -> None:
    run_dir = tmp_path / "run"
    await _checkpoint(run_dir)  # one generation in
    _write_resume_metadata(run_dir)

    async def _generation(self: Society, generation: int) -> GenerationResult:
        if generation == 2:
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.sleep(3600)
        return _done(self, generation)

    monkeypatch.setattr(Society, "run_generation", _generation)

    with pytest.raises(SystemExit) as exc:
        await resume_experiment(
            checkpoint_dir=run_dir,
            target_generations=5,
            config=CONFIG,
            verifier_type="mock",
            checkpoint_interval=10,
        )

    assert exc.value.code == 0
    results = json.loads((run_dir / "results.json").read_text())
    assert results["checkpoint"]["current_generation"] == 2


# --- Files a kill can't tear ------------------------------------------------------


async def test_the_run_replaces_metadata_and_status_rather_than_rewriting_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mock_provider: None
) -> None:
    """`--resume` reads metadata.json first; one torn by a kill ends the run."""
    out = tmp_path / "out"
    inodes: list[tuple[int, int]] = []

    async def _generation(self: Society, generation: int) -> GenerationResult:
        if generation > 0:
            inodes.append(
                (
                    (out / "metadata.json").stat().st_ino,
                    (out / "status.json").stat().st_ino,
                )
            )
        return _done(self, generation)

    monkeypatch.setattr(Society, "run_generation", _generation)
    await _run(out, checkpoint_interval=1)

    (metadata_1, status_1), (metadata_2, status_2) = inodes
    assert metadata_1 != metadata_2
    assert status_1 != status_2
