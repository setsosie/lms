"""What an agent is shown of a failed Lean verification.

Lean starts each message with the absolute path of the temp file it checked,
`<project>/.lake/verify-temp/verify_<hex>.lean`, about 65 characters on the
box. That path tells an agent nothing, and repeated on every error line it
crowds out the errors themselves.
"""

from __future__ import annotations

import re

# The temp file's path at the start of a line, up to its `line:col`. Matches
# the laptop's paths, every lane's and slot's on the box, and the collect's
# `$HOME/...` form, and no other file Lean reports from.
_TEMP_PATH = re.compile(r"^\S*verify-temp/[^\s/:]+\.lean:(?=\d+:\d+)", re.MULTILINE)

# Long enough for the median failing artifact's errors several times over (q5:
# median 664 characters), short next to the failed code the prompt also shows.
ERROR_LIMIT = 2000

# The one-line hint Society._verify_admissible puts after Lean's own errors. It
# names the fix, so a cut keeps it even when it drops errors above it.
_NOTATION_HINT = re.compile(r"\nHint: [^\n]*\Z")


def format_lean_error(error: str, limit: int = ERROR_LIMIT) -> str:
    """Return a verification error as an agent should see it.

    The verify-temp path is stripped from the start of each line, leaving
    `line:col: error: ...`; every other line is kept as it is. A text longer
    than `limit` is cut at the last line boundary within it (mid-line only
    when the last boundary would keep less than half of it), and a line says
    how many characters were left out. A trailing notation hint is kept after
    that line. The text shown and the hint fit in `limit` together, unless the
    hint is longer than half of it; the note adds about 35 characters.
    """
    text = _TEMP_PATH.sub("", error)
    if len(text) <= limit:
        return text
    hint = _NOTATION_HINT.search(text)
    tail = text[hint.start() :] if hint else ""
    body = text[: hint.start()] if hint else text
    room = max(limit - len(tail), limit // 2)
    cut = body.rfind("\n", 0, room + 1)
    shown = body[:cut] if cut >= room // 2 else body[:room]
    # A cut at a line boundary drops that newline; the note's own line break
    # stands in for it, so it is not counted as left out.
    hidden = len(body) - len(shown) - int(body[len(shown) :].startswith("\n"))
    noun = "character" if hidden == 1 else "characters"
    return f"{shown}\n... {hidden} more {noun} not shown{tail}"
