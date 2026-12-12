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


def format_lean_error(error: str, limit: int = ERROR_LIMIT) -> str:
    """Return a verification error as an agent should see it.

    The verify-temp path is stripped from the start of each line, leaving
    `line:col: error: ...`; every other line is kept as it is. A text longer
    than `limit` is cut at the last line boundary within it (mid-line only
    when its first line alone is longer), and a last line says how many
    characters were left out.
    """
    text = _TEMP_PATH.sub("", error)
    if len(text) <= limit:
        return text
    cut = text.rfind("\n", 0, limit + 1)
    shown = text[:cut] if cut > 0 else text[:limit]
    return f"{shown}\n... {len(text) - len(shown)} more characters not shown"
