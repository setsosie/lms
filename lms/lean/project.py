"""Lean project management for LMS.

Handles project building, import tracking, and cache management to avoid
.olean file errors when new imports are added.
"""

import asyncio
import hashlib
import os
import re
import shutil
import signal
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

#: A Lean error at a source position, as Lake prints it (`error: F.lean:3:4: …`)
#: or as Lean does (`F.lean:3:4: error: …`).
_LEAN_ERROR = re.compile(r"^(?:error: \S+\.lean:\d+:\d+:|\S+\.lean:\d+:\d+: error)")

#: A line that starts a message of its own rather than continuing the one above.
_NEW_MESSAGE = re.compile(
    r"^(?:(?:error|warning|info|trace|note):|\S+\.lean:\d+:\d+:|[✖⚠✔ℹ]|Some required)"
)


def lean_error_lines(output: str, limit: int = 20) -> list[str]:
    """What Lean rejected, from a build's output: at most `limit` lines of 300 chars.

    Lake's last line, `error: build failed`, says nothing about why. Each error
    at a file position comes with the lines continuing its message; when there
    are none, Lake's other `error:` lines stand in.
    """
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    picked: list[str] = []
    in_error = False
    for line in lines:
        in_error = bool(_LEAN_ERROR.match(line)) or (
            in_error and not _NEW_MESSAGE.match(line)
        )
        if in_error:
            picked.append(line)
    if not picked:
        picked = [
            line
            for line in lines
            if line.startswith("error:") and line != "error: build failed"
        ]
    shown = [line[:300] for line in picked[:limit]]
    if len(picked) > limit:
        shown.append(f"... ({len(picked) - limit} more lines)")
    return shown


def toolchain_candidates(exe: str) -> list[Path]:
    """Elan bin locations to search, most specific first.

    `ELAN_HOME` is honored by elan at runtime but is undocumented, and on a
    cluster it routinely points somewhere other than `~/.elan` to keep
    multi-GB toolchains off the home quota.
    """
    roots = []
    elan_home = os.environ.get("ELAN_HOME")
    if elan_home:
        roots.append(Path(elan_home))
    roots.append(Path.home() / ".elan")
    return [root / "bin" / exe for root in roots]


def find_toolchain_exe(exe: str) -> str | None:
    """`exe` from PATH, else from an elan bin directory; None when neither has it."""
    found = shutil.which(exe)
    if found:
        return found
    for candidate in toolchain_candidates(exe):
        if candidate.exists():
            return str(candidate)
    return None


def find_lake() -> str:
    """The `lake` to run, or the bare name so a missing one fails at exec time."""
    return find_toolchain_exe("lake") or "lake"


def verify_temp_dir(project_dir: Path | str) -> Path:
    """Where scratch Lean files for `project_dir` go.

    Deliberately OUTSIDE the library source tree. The lean_lib globs `LMS.+`,
    so a scratch file under LMS/ becomes build input and `lake build` starts
    compiling whatever an agent last emitted. Not the project root either,
    which is tracked: a run killed mid-probe leaves its file behind.
    """
    return Path(project_dir).resolve() / ".lake" / "verify-temp"


def _kill_group(pid: int) -> None:
    """SIGKILL the process group `pid` leads, if anything in it is left."""
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


async def run_lean_process(
    command: Sequence[str], cwd: Path | None, timeout: float
) -> tuple[int, bytes, bytes]:
    """Run `command` to completion; return (returncode, stdout, stderr).

    The process starts in a session of its own, so its process group holds it
    and everything it starts. `lake` runs `lean` as a child: killing `lake`
    alone on a timeout leaves `lean` running, still holding the output pipes
    that `proc.wait()` waits to see closed. On timeout the whole group is
    killed and reaped before TimeoutError reaches the caller. A cancelled
    caller kills the group too, since a process in its own session no longer
    gets the terminal's Ctrl-C.

    Raises OSError (FileNotFoundError included) when `command` cannot start.
    """
    proc = await asyncio.create_subprocess_exec(
        *command,
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        _kill_group(proc.pid)
        await proc.wait()
        raise
    except asyncio.CancelledError:
        _kill_group(proc.pid)
        raise
    returncode = proc.returncode if proc.returncode is not None else -1
    return returncode, stdout, stderr


def run_lean_process_sync(
    command: Sequence[str], cwd: Path | None, timeout: float
) -> subprocess.CompletedProcess[str]:
    """`run_lean_process` for synchronous callers, with text output.

    `subprocess.run` kills only the process it started on a timeout, so a
    timed-out `lake env lean` leaves `lean` behind; this kills the group.
    Raises subprocess.TimeoutExpired after the kill.
    """
    with subprocess.Popen(
        command,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except BaseException:
            _kill_group(proc.pid)
            raise
    return subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)


class LeanProject:
    """Manages the Lean project and ensures build consistency.

    Tracks imports across verification attempts and triggers rebuilds
    when new imports are detected, preventing 'object file does not exist'
    errors that plagued earlier experiments.
    """

    def __init__(self, project_dir: Path | str) -> None:
        """Initialize the Lean project manager.

        Args:
            project_dir: Path to the Lean project root (contains lakefile.toml)
        """
        # Resolved, not stored as given. `RealLeanVerifier` runs Lean with
        # `cwd=project_dir` (so `lake env` finds the package) while passing the
        # temp file path derived from this attribute. If both stay relative,
        # Lean is handed `lean/.lake/verify-temp/x.lean` *from inside* `lean/`
        # and reports `no such file or directory` — which is indistinguishable
        # in the result from a genuine proof failure.
        self.project_dir = Path(project_dir).resolve()
        self.temp_dir = verify_temp_dir(self.project_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

        # Track imports we've seen to detect when rebuild is needed
        self._seen_imports: set[str] = set()
        self._last_build_hash: str | None = None

    def _extract_imports(self, code: str) -> set[str]:
        """Extract import statements from Lean code.

        Args:
            code: Lean source code

        Returns:
            Set of import paths (e.g., {"Mathlib.CategoryTheory.Yoneda"})
        """
        # Match: import Foo.Bar.Baz
        pattern = r"^\s*import\s+([A-Za-z][A-Za-z0-9_.]*)"
        imports = set()
        for match in re.finditer(pattern, code, re.MULTILINE):
            imports.add(match.group(1))
        return imports

    def _compute_import_hash(self, imports: set[str]) -> str:
        """Compute hash of current import set for change detection."""
        sorted_imports = sorted(imports)
        return hashlib.md5("|".join(sorted_imports).encode()).hexdigest()

    async def ensure_built(self, code: str) -> bool:
        """Ensure the project is built with all required imports.

        Detects new imports and triggers a rebuild if necessary.

        Args:
            code: Lean code about to be verified

        Returns:
            True if project is ready, False if build failed
        """
        imports = self._extract_imports(code)
        new_imports = imports - self._seen_imports

        if new_imports:
            # New imports detected - need to rebuild
            self._seen_imports.update(imports)
            current_hash = self._compute_import_hash(self._seen_imports)

            if current_hash != self._last_build_hash:
                success = await self.build()
                if success:
                    self._last_build_hash = current_hash
                return success

        return True

    async def rebuild_changed_sources(self) -> bool:
        """Rebuild unconditionally, bypassing the import-change heuristic.

        `ensure_built` rebuilds only when a *new* import name appears, which is
        the wrong test for `LMS.Foundation`: its name never changes while its
        contents change every generation. Left to that heuristic the stale
        `.olean` is reused for the whole run, so `import LMS.Foundation`
        resolves to a module that predates every artifact in it.

        Returns:
            True if the build succeeded.
        """
        success = await self.build()
        if success:
            # Let the import heuristic re-evaluate from scratch: the tree it
            # last built against no longer exists.
            self._last_build_hash = None
        return success

    #: Seconds one `lake build` (or `lake clean`) may take before it is killed.
    #: Rebuilding the library over prebuilt Mathlib takes seconds (about 2s an
    #: artifact, measured in batch q4); a build still going after half an hour
    #: is compiling Mathlib itself, or hung, and an unbounded one holds the run
    #: until walltime. Lake keeps whatever modules finished, so a later build
    #: picks up where a killed one stopped.
    BUILD_TIMEOUT_S: float = 1800.0

    async def build(
        self, clean: bool = False, timeout: float = BUILD_TIMEOUT_S
    ) -> bool:
        """Run lake build in the project directory.

        Args:
            clean: If True, run lake clean first (slower but more thorough)
            timeout: Seconds each lake command may take; on expiry it and its
                children are killed and the build counts as failed

        Returns:
            True if build succeeded, False otherwise
        """
        lake = find_lake()
        # A box without a Lean toolchain has no `lake` on PATH, and
        # create_subprocess_exec then raises instead of returning a status.
        # That is a failed build, not a crash worth taking the harness down:
        # callers read a False return as "the project is not built", while
        # letting the error escape breaks every environment without elan on
        # PATH -- CI, and a box between provisioning and `elan default stable`.
        try:
            if clean:
                await run_lean_process(
                    (lake, "clean"), cwd=self.project_dir, timeout=timeout
                )
            returncode, stdout, stderr = await run_lean_process(
                (lake, "build"), cwd=self.project_dir, timeout=timeout
            )
        except FileNotFoundError:
            print("Lake build warning: `lake` not found on PATH")
            return False
        except TimeoutError:
            print(f"Lake build warning: killed after {timeout:.0f}s")
            return False

        if returncode != 0:
            # Log build error but don't fail - verification will catch it
            error_msg = stderr.decode("utf-8") if stderr else stdout.decode("utf-8")
            print(f"Lake build warning: {error_msg[:200]}")
            # Lean's errors arrive on stdout, and stderr can hold nothing but
            # Lake's summary, so the line above need not say why.
            output = (stdout + b"\n" + stderr).decode("utf-8", errors="replace")
            for line in lean_error_lines(output):
                print(f"  {line}")

        return returncode == 0

    def get_temp_file(self, code: str) -> Path:
        """Create an empty scratch file for verifying `code`; return its path.

        Unique to this call: parallel agents verifying identical code at once
        would otherwise write, compile and delete the same file. The caller
        removes it once Lean is done with it.

        Args:
            code: Lean code to verify

        Returns:
            Path to a new, empty file under `temp_dir`
        """
        # The hash is only there to tell files apart by eye while debugging.
        code_hash = hashlib.md5(code.encode()).hexdigest()[:8]
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(
            prefix=f"verify_{code_hash}_", suffix=".lean", dir=self.temp_dir
        )
        os.close(fd)
        return Path(name)

    def cleanup_temp_files(self, max_age_hours: int = 24) -> int:
        """Clean up old temp files.

        Args:
            max_age_hours: Remove files older than this

        Returns:
            Number of files removed
        """
        import time

        count = 0
        cutoff = time.time() - (max_age_hours * 3600)

        for f in self.temp_dir.glob("verify_*.lean"):
            if f.stat().st_mtime < cutoff:
                f.unlink()
                count += 1

        return count
