"""Reading a verified artifact against its statement, part by part.

A statement's parts are its opening, each top-level condition of its first
list, and whatever follows that list. A reviewer says of each part whether the
artifact's Lean code covers it. This module splits the statement and reads the
reviewer's reply. It records one boolean per part and nothing else: what a
partly covered statement means for its tag is decided elsewhere.
"""

import re

_LIST_TOKEN = re.compile(r"\\(begin|end)\{(enumerate|itemize|description)\}|\\item\b")
# Goal statements end with a bracketed note naming their source.
_SOURCE_NOTE = re.compile(r"^\[[^\]\n]*\]\s*\Z", re.MULTILINE)
_PART_LABEL = re.compile(r"opening|closing|whole|\(\d+\)")
_VERDICTS = {"covered": True, "missing": False}


def statement_parts(content: str) -> list[tuple[str, str]]:
    """Split a goal statement into labelled parts.

    The parts are ``opening`` (the text before the first top-level
    ``enumerate``), ``(1)``, ``(2)``, … (one per top-level ``\\item`` of that
    list) and ``closing`` (the text after the list, when there is any besides
    the source note). A nested list stays inside its item. A statement with no
    top-level ``enumerate`` is one part, ``whole``.

    Args:
        content: The statement's LaTeX, as the goal file holds it.

    Returns:
        ``(label, text)`` pairs in reading order.
    """
    open_lists: list[str] = []
    begin = end = None
    items: list[re.Match[str]] = []
    for token in _LIST_TOKEN.finditer(content):
        kind, env = token.group(1), token.group(2)
        if kind == "begin":
            if begin is None and not open_lists and env == "enumerate":
                begin = token
            open_lists.append(env)
        elif kind == "end":
            if open_lists:
                open_lists.pop()
            if begin is not None and not open_lists:
                end = token
                break
        elif begin is not None and len(open_lists) == 1:
            items.append(token)
    if begin is None or not items:
        return [("whole", content)]

    stops = [item.start() for item in items[1:]]
    stops.append(end.start() if end else len(content))
    parts = [("opening", content[: begin.start()].strip())]
    parts += [
        (f"({number})", content[item.end() : stop].strip())
        for number, (item, stop) in enumerate(zip(items, stops), start=1)
    ]
    if end:
        parts.append(("closing", _SOURCE_NOTE.sub("", content[end.end() :]).strip()))
    return [(label, text) for label, text in parts if text]


def coverage_marks(coverage: dict[str, bool]) -> str:
    """One mark per part, as summaries print it: ``opening ✓ (1) ✗ (2) ✓``."""
    return " ".join(
        f"{label} {'✓' if covered else '✗'}" for label, covered in coverage.items()
    )


def parse_coverage_reply(reply: str, labels: list[str]) -> dict[str, bool] | None:
    """Read a reviewer's ``<label>: covered|missing`` lines.

    Lines that do not start with a part label, such as a reason, are skipped.

    Args:
        reply: The reviewer's reply.
        labels: The statement's part labels, from `statement_parts`.

    Returns:
        Whether each part is covered, in the order of ``labels``. None when
        the reply cannot be read as one answer per part: a part unanswered or
        answered twice, a label the statement lacks, or a verdict that is
        neither word. A reply that is not read is never turned into a guess.
    """
    read: dict[str, bool] = {}
    for line in reply.splitlines():
        label, colon, verdict = line.partition(":")
        label = label.strip(" \t*`-")
        if not colon or not _PART_LABEL.fullmatch(label):
            continue
        verdict = verdict.strip(" \t*`.").lower()
        if label not in labels or label in read or verdict not in _VERDICTS:
            return None
        read[label] = _VERDICTS[verdict]
    if len(read) != len(labels):
        return None
    return {label: read[label] for label in labels}
