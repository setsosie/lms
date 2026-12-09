"""How the harness runs Lean: timeouts, toolchain lookup, scratch files, `sorry`.

`lake env lean` and `lake build` run `lean` as a child of `lake`. Killing only
the process the harness started, on a timeout, left that child running: an
orphaned `lean` holding the output pipes, and the memory of every module it
imported. Every test here stands a shell script or a patched subprocess call
in for `lake`/`lean`, so none needs a toolchain.
"""

import asyncio
import os
import signal
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from lms.lean.mcp import MCPLeanVerifier
from lms.lean.project import LeanProject
from lms.lean.real import RealLeanVerifier
from lms.gates.base import LeanProbeRunner
from lms.novelty.mathlib_search import ExactProbeBackend, StatementQuery

# Records how it was called, then either hangs with a child of its own, as
# `lake env lean` does, or prints $FAKE_OUTPUT and exits with $FAKE_RC. Only
# shell builtins outside `hang`, so it runs with an empty PATH.
FAKE_TOOL = """#!/bin/bash
echo "$*" >> "$FAKE_DIR/calls"
echo $$ > "$FAKE_DIR/parent"
for arg in "$@"; do last="$arg"; done
echo "$last" > "$FAKE_DIR/last_arg"
if [ "$FAKE_MODE" = hang ]; then
  sleep 60 &
  echo $! > "$FAKE_DIR/child"
  wait
fi
echo "$FAKE_OUTPUT"
exit "${FAKE_RC:-0}"
"""

THEOREM = "theorem t : True := trivial"


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """A fake `lake`/`lean` on PATH, and the directory it reports into."""
    bin_dir = tmp_path / "fake-bin"
    bin_dir.mkdir()
    tool = bin_dir / "lake"
    tool.write_text(FAKE_TOOL)
    tool.chmod(0o755)
    report = tmp_path / "fake-report"
    report.mkdir()
    monkeypatch.setenv("FAKE_DIR", str(report))
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    yield tool, report
    for name in ("child", "parent"):
        pid_file = report / name
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


def _pid(report: Path, name: str, within: float = 5.0) -> int:
    deadline = time.monotonic() + within
    path = report / name
    while not path.exists() or not path.read_text().strip():
        assert time.monotonic() < deadline, f"fake tool never wrote {name}"
        time.sleep(0.02)
    return int(path.read_text())


def _gone(pid: int, within: float = 5.0) -> bool:
    """True once `pid` has exited (a zombie counts: it runs nothing)."""
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        try:
            if Path(f"/proc/{pid}/stat").read_text().split()[2] == "Z":
                return True
        # Reaped after the kill check: /proc answers ESRCH, not ENOENT.
        except (FileNotFoundError, ProcessLookupError, IndexError):
            pass
        time.sleep(0.05)
    return False


def _mathlib_project(path: Path) -> Path:
    """A directory `ExactProbeBackend.is_available` accepts."""
    path.mkdir()
    (path / "lakefile.toml").write_text('name = "probe"\n')
    (path / ".lake" / "packages" / "mathlib").mkdir(parents=True)
    return path


class TestTimeoutKillsTheWholeGroup:
    async def test_verifier(self, fake, monkeypatch):
        tool, report = fake
        monkeypatch.setenv("FAKE_MODE", "hang")
        verifier = RealLeanVerifier(lean_path=str(tool), timeout=0.5)

        result = await verifier.verify(THEOREM)

        assert result.success is False
        assert "timed out" in (result.error or "")
        assert _gone(_pid(report, "child")), "lean's child outlived the timeout"
        assert _gone(_pid(report, "parent"))

    async def test_probe_runner(self, fake, monkeypatch, tmp_path):
        tool, report = fake
        monkeypatch.setenv("FAKE_MODE", "hang")
        runner = LeanProbeRunner(
            command_prefix=(str(tool),), cwd=None, temp_dir=tmp_path, timeout=0.5
        )

        with pytest.raises(TimeoutError):
            await runner.run(THEOREM)

        assert _gone(_pid(report, "child")), "lean's child outlived the timeout"
        assert list(tmp_path.glob("gate_probe_*.lean")) == []

    async def test_build(self, fake, monkeypatch, tmp_path):
        _tool, report = fake
        monkeypatch.setenv("FAKE_MODE", "hang")
        project = LeanProject(tmp_path / "proj")

        assert await project.build(timeout=0.5) is False

        assert _gone(_pid(report, "child")), "lake's child outlived the timeout"

    def test_build_timeout_has_a_default(self):
        """An unbounded `lake build` holds the run until walltime."""
        assert LeanProject.BUILD_TIMEOUT_S > RealLeanVerifier.RUN_TIMEOUT_S

    def test_exact_probe(self, fake, monkeypatch, tmp_path):
        _tool, report = fake
        monkeypatch.setenv("FAKE_MODE", "hang")
        backend = ExactProbeBackend(_mathlib_project(tmp_path / "proj"), timeout=0.5)

        outcome = backend.search(StatementQuery.from_lean(THEOREM))

        assert outcome.available is False
        assert outcome.error == "probe timed out"
        assert _gone(_pid(report, "child")), "lean's child outlived the timeout"

    async def test_a_cancelled_verify_stops_lean(self, fake, monkeypatch):
        """Its own session no longer sees the terminal's Ctrl-C."""
        tool, report = fake
        monkeypatch.setenv("FAKE_MODE", "hang")
        verifier = RealLeanVerifier(lean_path=str(tool), timeout=30.0)

        task = asyncio.create_task(verifier.verify(THEOREM))
        deadline = time.monotonic() + 5.0
        while not (report / "child").exists():
            assert time.monotonic() < deadline, "fake tool never started its child"
            await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert _gone(_pid(report, "child"))
        assert _gone(_pid(report, "parent"))


class TestLakeIsFoundUnderElanHome:
    """`lake` off PATH but under `$ELAN_HOME/bin`, as on the cluster."""

    @pytest.fixture
    def elan_lake(self, fake, monkeypatch, tmp_path):
        tool, report = fake
        elan_bin = tmp_path / "elan" / "bin"
        elan_bin.mkdir(parents=True)
        lake = elan_bin / "lake"
        lake.write_text(tool.read_text())
        lake.chmod(0o755)
        empty = tmp_path / "empty-path"
        empty.mkdir()
        monkeypatch.setenv("PATH", str(empty))
        monkeypatch.setenv("ELAN_HOME", str(tmp_path / "elan"))
        monkeypatch.setenv("HOME", str(empty))
        return lake, report

    async def test_build(self, elan_lake, tmp_path):
        _lake, report = elan_lake
        assert await LeanProject(tmp_path / "proj").build() is True
        assert (report / "calls").read_text().split() == ["build"]

    def test_exact_probe(self, elan_lake, tmp_path):
        lake, _report = elan_lake
        backend = ExactProbeBackend(_mathlib_project(tmp_path / "proj"))
        assert backend._lake == str(lake)
        assert backend.is_available()


class _Recorder:
    """Stands in for `asyncio.create_subprocess_exec`; Lean always succeeds."""

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.files: list[Path] = []

    async def __call__(self, *args, **kwargs):
        path = Path(args[-1])
        assert path.exists(), "the file Lean is handed must exist"
        self.files.append(path)
        delay = self.delay

        class _Proc:
            returncode = 0
            pid = -1

            async def communicate(self) -> tuple[bytes, bytes]:
                await asyncio.sleep(delay)
                return (b"", b"")

        return _Proc()


class TestScratchFiles:
    async def test_parallel_identical_verifies_get_their_own_files(self, tmp_path):
        """Two agents verifying the same code at once wrote, compiled and
        deleted one shared `verify_<hash>.lean`."""
        verifier = RealLeanVerifier(lean_path="/fake/lean", project_dir=tmp_path)
        recorder = _Recorder(delay=0.1)

        with patch("asyncio.create_subprocess_exec", new=recorder):
            results = await asyncio.gather(
                verifier.verify(THEOREM), verifier.verify(THEOREM)
            )

        assert all(r.success for r in results)
        assert len(set(recorder.files)) == 2

    async def test_verify_removes_its_file(self, tmp_path):
        verifier = RealLeanVerifier(lean_path="/fake/lean", project_dir=tmp_path)
        recorder = _Recorder()

        with patch("asyncio.create_subprocess_exec", new=recorder):
            await verifier.verify(THEOREM)

        assert recorder.files
        assert verifier.project is not None
        assert list(verifier.project.temp_dir.iterdir()) == []

    def test_exact_probe_writes_under_verify_temp(self, fake, monkeypatch, tmp_path):
        """Not the tracked project root, where a killed probe's file stays."""
        _tool, report = fake
        monkeypatch.setenv("FAKE_OUTPUT", "error: `exact?` could not close the goal")
        project_dir = _mathlib_project(tmp_path / "proj")

        ExactProbeBackend(project_dir).search(StatementQuery.from_lean(THEOREM))

        probe_file = Path((report / "last_arg").read_text().strip())
        assert probe_file.parent == project_dir.resolve() / ".lake" / "verify-temp"
        assert not probe_file.exists()
        assert list(project_dir.glob("*.lean")) == []

    async def test_mcp_scratch_is_outside_the_library_tree(self, tmp_path):
        """`globs = ["LMS.+"]` builds whatever sits under LMS/."""
        verifier = MCPLeanVerifier(project_path=tmp_path)
        recorder = _Recorder()

        with patch("asyncio.create_subprocess_exec", new=recorder):
            await verifier.verify(THEOREM)

        (scratch,) = recorder.files
        assert "LMS" not in scratch.relative_to(tmp_path).parts
        assert not scratch.exists()


class TestSorryTokens:
    """`sorry` and its alias `admit` are rejected; a comment mentioning them isn't."""

    @pytest.mark.parametrize("kind", ["real", "mcp"])
    async def test_comment_mentioning_sorry_reaches_lean(self, tmp_path, kind):
        verifier = (
            RealLeanVerifier(lean_path="/fake/lean", project_dir=tmp_path)
            if kind == "real"
            else MCPLeanVerifier(project_path=tmp_path)
        )
        recorder = _Recorder()

        with patch("asyncio.create_subprocess_exec", new=recorder):
            result = await verifier.verify(f"-- no sorry needed here\n{THEOREM}")

        assert result.success is True, result.error
        assert recorder.files

    @pytest.mark.parametrize("kind", ["real", "mcp"])
    async def test_admit_is_rejected_before_lean(self, tmp_path, kind):
        verifier = (
            RealLeanVerifier(lean_path="/fake/lean", project_dir=tmp_path)
            if kind == "real"
            else MCPLeanVerifier(project_path=tmp_path)
        )
        recorder = _Recorder()

        with patch("asyncio.create_subprocess_exec", new=recorder):
            result = await verifier.verify("theorem t : 1 = 1 := by admit")

        assert result.success is False
        assert "admit" in (result.error or "")
        assert recorder.files == []
