"""Search services that fail read as unavailable, and are rate-limited across threads.

The novelty gate runs in `asyncio.to_thread`, so several artifacts can be
classified at once against one shared backend and its `RateLimiter`. And a
reset connection or a cut-off response used to escape the HTTP backends
instead of reading as a search that did not run (26Q4-HARN-20).
"""

import http.client
import subprocess
import threading
from collections import Counter

import pytest

from lms.novelty.mathlib_search import (
    LeanSearchBackend,
    LoogleBackend,
    MathlibNameSearch,
    RateLimiter,
    StatementQuery,
)

QUERY = StatementQuery.from_lean("theorem foo_bar (n : Nat) : n = n := rfl")


class TestRateLimiterAcrossThreads:
    def test_two_threads_cannot_share_the_last_slot(self):
        """Both read a free slot, then both take it: two calls, limit one.

        The clock parks each thread right after it has seen the free slot and
        before it records its call, until the other arrives (or 0.5s pass).
        """
        now = [0.0]
        waits: list[float] = []
        clock_calls: Counter[int] = Counter()
        barrier = threading.Barrier(2)

        def clock() -> float:
            me = threading.get_ident()
            clock_calls[me] += 1
            if clock_calls[me] == 2:
                try:
                    barrier.wait(timeout=0.5)
                except threading.BrokenBarrierError:
                    pass
            return now[0]

        def sleep(seconds: float) -> None:
            waits.append(seconds)
            now[0] += seconds

        limiter = RateLimiter(1, 30.0, clock=clock, sleep=sleep)
        threads = [threading.Thread(target=limiter.acquire) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert waits == [pytest.approx(30.0)]


class _Response:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


def _raising(exc: BaseException):
    def urlopen(*args, **kwargs):
        raise exc

    return urlopen


FAILURES = {
    "reset": _raising(ConnectionResetError(104, "Connection reset by peer")),
    "disconnected": _raising(http.client.RemoteDisconnected("closed")),
    "cut off": _raising(http.client.IncompleteRead(b"")),
    "not utf-8": lambda *args, **kwargs: _Response(b"\xff\xfe"),
}


@pytest.mark.parametrize("failure", FAILURES.values(), ids=FAILURES.keys())
@pytest.mark.parametrize("backend_type", [LoogleBackend, LeanSearchBackend])
def test_a_failed_request_reads_as_unavailable(monkeypatch, backend_type, failure):
    monkeypatch.setattr("urllib.request.urlopen", failure)
    backend = backend_type(limiter=RateLimiter(100, 1.0))

    outcome = backend.search(QUERY)

    assert outcome.available is False
    assert outcome.error


GREP_FAILURES = {
    "timed out": subprocess.TimeoutExpired(cmd="grep", timeout=120),
    "not utf-8": UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
    "grep is gone": FileNotFoundError(2, "No such file or directory", "grep"),
}


@pytest.mark.parametrize("failure", GREP_FAILURES.values(), ids=GREP_FAILURES.keys())
def test_a_failed_grep_reads_as_unavailable(monkeypatch, tmp_path, failure):
    (tmp_path / ".lake" / "packages" / "mathlib" / "Mathlib").mkdir(parents=True)
    backend = MathlibNameSearch(tmp_path)
    monkeypatch.setattr("subprocess.run", _raising(failure))

    outcome = backend.search(QUERY)

    assert outcome.available is False
    # The reason names the grep: "no local Mathlib source" would pass too.
    assert outcome.error and outcome.error.startswith("grep failed")


def test_a_grep_killed_without_a_message_still_gives_a_reason(monkeypatch, tmp_path):
    (tmp_path / ".lake" / "packages" / "mathlib" / "Mathlib").mkdir(parents=True)
    backend = MathlibNameSearch(tmp_path)
    killed = subprocess.CompletedProcess(
        args=["grep"], returncode=-9, stdout="", stderr=""
    )
    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: killed)

    outcome = backend.search(QUERY)

    assert outcome.available is False
    assert outcome.error == "grep exited -9"
