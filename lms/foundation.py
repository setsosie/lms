"""Foundation file management - accumulated verified Lean code.

The foundation file is the collective memory of verified definitions that
agents can import and build upon. Each generation adds verified artifacts
to this shared foundation, allowing subsequent generations to reuse them
via `import LMS.Foundation` instead of re-implementing from scratch.

This implements the "collective brain" vision: knowledge accumulates across
generations, with each agent building on the verified work of predecessors.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from lms.crash_log import atomic_write_text

if TYPE_CHECKING:
    from lms.artifacts import Artifact

#: A `by` ending a line opens a tactic block, whether written `:= by`,
#: `(by`, or bare `by`.
_BY_TAIL = re.compile(r"\bby$")

#: The namespace every foundation entry is stored inside. The verifier
#: (`lms/lean/real.py`) elaborates candidates inside this same namespace so
#: the oracle and the store agree on what a name collides with -- two string
#: literals that had to agree is how the verify/store asymmetry arose
#: (26Q3-HARN-13).
FOUNDATION_NAMESPACE = "LMS.Foundation"

#: Universe names every candidate verifies with in scope. The verifier binds
#: the ones a candidate doesn't declare, above the candidate's own `universe`
#: lines, and `FoundationFile.save` writes that same binding in the artifact's
#: section. Lean orders a declaration's levels by binding order, so one
#: file-level line for everyone would change what `f.{0, 1}` means.
FOUNDATION_UNIVERSES: tuple[str, ...] = ("u", "v", "w")


_UNIVERSE_NAME = re.compile(r"[^\W\d][\w'!?]*")

#: An attribute list, with brackets one level deep inside it.
_ATTRIBUTE = r"@\[(?:[^\[\]]|\[[^\]]*\])*\]"


def _universe_line_names(stripped: str) -> list[str]:
    """The names a stripped `universe ...` line binds, in order.

    Reading stops at the first token that isn't a name: a trailing comment, or
    the `in` of `universe u in`, which scopes the line to one command.
    """
    names: list[str] = []
    rest = re.sub(r"/-.*?-/", " ", stripped[len("universe ") :])
    for token in rest.split():
        if token == "in" or not _UNIVERSE_NAME.fullmatch(token):
            break
        names.append(token)
    return names


def declared_universe_order(lines: Iterable[str]) -> list[str]:
    """Universe names that `universe ...` lines bind, first-declared first.

    Order is meaning: Lean orders a declaration's level parameters by it, so a
    different order changes what `f.{0, 1}` refers to and can still compile.
    """
    names: dict[str, None] = {}
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("universe "):
            names.update(dict.fromkeys(_universe_line_names(stripped)))
    return list(names)


#: A Lean block comment, docstrings included. Not nested: see `FoundationEntry._code`.
_BLOCK_COMMENT = re.compile(r"/-.*?-/", re.DOTALL)


def declared_universes(code: str) -> list[str]:
    """Universe names `code` binds, first-declared first, its comments ignored.

    The verifier and the merge both read a candidate's names with this, so a
    docstring line that begins `universe u` can't count for one and not the other.
    """
    blanked = _BLOCK_COMMENT.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), code)
    return declared_universe_order(blanked.splitlines())


def shared_universes_to_bind(declared: Iterable[str]) -> list[str]:
    """The `FOUNDATION_UNIVERSES` the verifier binds for a candidate declaring `declared`."""
    own = set(declared)
    return [name for name in FOUNDATION_UNIVERSES if name not in own]


def split_imports(code: str) -> tuple[list[str], list[str]]:
    """Partition Lean source lines into `import` lines and everything else.

    Lean rejects an `import` inside a `namespace`, so any wrapper must keep
    imports above the `namespace` line. Both `FoundationFile.add_artifact`
    and `RealLeanVerifier` need this exact split; a second copy of it is the
    kind of divergence 26Q3-HARN-13 exists to remove.
    """
    import_lines: list[str] = []
    body_lines: list[str] = []
    for line in code.split("\n"):
        if line.strip().startswith("import "):
            import_lines.append(line)
        else:
            body_lines.append(line)
    return import_lines, body_lines


@dataclass(frozen=True)
class FoundationSnapshot:
    """The foundation's full mutable state at a point in time.

    Taken after every successful build so a generation whose additions break
    the merged module can be undone (26Q3-HARN-22). Every set is copied on
    capture and on restore: sharing them would let a later `add_artifact`
    mutate the snapshot that is supposed to be the way back.
    """

    entries: tuple[FoundationEntry, ...]
    artifact_ids: frozenset[str]
    definition_names: frozenset[str]
    claimed_concepts: frozenset[str]


@dataclass
class FoundationEntry:
    """A single definition/theorem in the foundation file.

    Attributes:
        artifact_id: ID of the artifact that contributed this entry
        name: Name of the definition (e.g., "Category", "CFunctor")
        entry_type: Type of entry (structure, def, theorem, lemma, etc.)
        signature: The type signature line
        lean_code: Full Lean code for this entry
        generation: Generation when this was added
        author: Agent that created this
        universes: Universe names its artifact declared, first-declared first.
            On the entry so a rollback or a checkpoint keeps them with what
            uses them. `save` binds the shared names that aren't among them.
        universes_in_code: Whether its artifact's `universe` lines are still
            where it wrote them, in `context` and the entries' `lean_code`.
            Entries saved before this field had them stripped, and `save`
            binds `universes` at the top of their section instead.
        imports: Modules its artifact verified with beyond the header's, for
            the same reason. The saved file imports the union of these.
        context: Its artifact's lines above the artifact's first declaration,
            such as `open` and `variable`. The saved file writes them in a
            section with the artifact's entries.
    """

    artifact_id: str
    name: str
    entry_type: str  # structure, def, theorem, lemma, etc.
    signature: str
    lean_code: str
    generation: int
    author: str
    universes: tuple[str, ...] = ()
    universes_in_code: bool = False
    imports: tuple[str, ...] = ()
    context: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "artifact_id": self.artifact_id,
            "name": self.name,
            "entry_type": self.entry_type,
            "signature": self.signature,
            "lean_code": self.lean_code,
            "generation": self.generation,
            "author": self.author,
            "universes": list(self.universes),
            "universes_in_code": self.universes_in_code,
            "imports": list(self.imports),
            "context": list(self.context),
        }

    #: Declarations whose indented body *is* the API an agent needs. An
    #: `instance ... where` qualifies too; that is decided by the `where`
    #: suffix in `body_is_api()`, not by the keyword.
    BODY_IS_API = frozenset({"structure", "class", "inductive"})

    #: Declarations whose body is a proof or a value -- signature only.
    SIGNATURE_ONLY = frozenset({"theorem", "lemma", "def", "abbrev", "instance"})

    #: Keywords that begin a *new* declaration or command. `_extract_entries`
    #: slices to the next `DEFINITION_PATTERN` match, and that pattern misses
    #: these -- so without this stop list they render as fields of whatever
    #: entry precedes them.
    FOREIGN_TOKENS = frozenset(
        {
            "section",
            "end",
            "variable",
            "variables",
            "open",
            "namespace",
            "example",
            "noncomputable",
            "private",
            "protected",
            "partial",
            "mutual",
            "attribute",
            "deriving",
            "macro",
            "notation",
            "syntax",
            # The notation family. These carry a precedence suffix
            # (`infixr:80`, `notation:max`) or a scope modifier
            # (`scoped notation`, `local infixl`), so a whole-token match
            # walked straight past them -- see `_is_foreign`.
            "infix",
            "infixl",
            "infixr",
            "prefix",
            "postfix",
            "scoped",
            "local",
            "set_option",
            "universe",
            "universes",
            "elab",
            "initialize",
            # Declaration keywords too: `DEFINITION_PATTERN` can't read every
            # form, such as a nested attribute (`@[to_additive [x]]`), and an
            # unread declaration is not extracted as its own entry.
            "theorem",
            "lemma",
            "def",
            "structure",
            "class",
            "instance",
            "abbrev",
            "inductive",
        }
    )

    #: Binders that consume a `:=` inside a *type*. ART/CNF-style Lean opens a
    #: return type with `letI := toMathlib C; …`, and cutting the statement at
    #: that `:=` left the return type as the bare token `letI`.
    _BINDER_TOKENS = frozenset({"let", "letI", "have", "haveI", "suffices"})

    #: Bracket pairs `:=` can hide inside. Lean 4 named arguments (`(f := f)`)
    #: and autoparams (`(h : P := by simp)` ) sit at depth > 0.
    _OPEN_BRACKETS = "([{⟨"
    _CLOSE_BRACKETS = ")]}⟩"

    #: Brackets, `:=`, and identifiers -- the only tokens `_scan_for_assign`
    #: needs to distinguish. Scanning raw characters could not tell a binder
    #: keyword from a fragment of one.
    _TOKENS = re.compile(r"[([{⟨)\]}⟩]|:=|[A-Za-z_][A-Za-z_0-9'!?]*")

    @classmethod
    def _strip_line_comment(cls, text: str) -> str:
        """Drop a trailing `--` comment, respecting string literals.

        Only whole-line comments were dropped before, so a trailing comment
        stayed in the text that `_scan_for_assign`, `body_is_api` and
        `_BY_TAIL` all read. One `(` inside such a comment held bracket depth
        above zero for the rest of the declaration, and the top-level `:=` was
        then never found -- the entire proof body rendered as the API.
        """
        in_string = False
        i = 0
        while i < len(text):
            char = text[i]
            if char == '"' and (i == 0 or text[i - 1] != "\\"):
                in_string = not in_string
            elif not in_string and text.startswith("--", i):
                return text[:i].rstrip()
            i += 1
        return text

    @classmethod
    def _is_foreign(cls, text: str) -> bool:
        """Whether `text` begins a new declaration or command.

        Matching the whole first token missed every precedence-suffixed and
        `#`-prefixed command: `infixr:80`, `notation:max`, `#check`. Those
        rendered as fields of the preceding structure, and an agent that reads
        them as fields writes `{ Hom := …, infixr := … }`, which Lean rejects.
        """
        if text.startswith(("@[", "#")):
            return True
        first = text.split(maxsplit=1)[0]
        return (
            first in cls.FOREIGN_TOKENS or first.split(":", 1)[0] in cls.FOREIGN_TOKENS
        )

    @staticmethod
    def is_scope_line(text: str) -> bool:
        """Whether `text` only scopes or binds levels: `section`, `end`, `universe`.

        The merge writes these to keep what an artifact scoped as it was. They
        declare nothing, so an agent shown one as context, or as the line a
        code entry begins with, learns nothing it can use.
        """
        return bool(
            re.match(r"(?:(?:noncomputable\s+)?section|end|universe)(?:\s|$)", text)
        )

    def shown_context(self) -> list[str]:
        """The artifact's lines above its declarations that an agent is shown."""
        return [line for line in self.context if not self.is_scope_line(line.strip())]

    def _code(self) -> str:
        """`lean_code` with leading comments and own-line attributes removed.

        `lean_code` does not begin at the declaration. `_strip_block_comments`
        blanks `/-- ... -/` to spaces before matching, and
        `DEFINITION_PATTERN`'s leading `^\\s*` then reaches back across the
        blanked region -- but `_extract_entries` slices the *original* source
        from that offset. So every doc-commented declaration carries its
        comment as line 1, and roughly half the corpus is doc-commented.

        Fixing the slice boundary instead would change what `save()` writes
        into `Foundation.lean`, which the accumulated corpus cannot absorb.

        Like `_strip_block_comments`, this does not handle *nested* block
        comments. The two agree by construction: a nested comment leaves
        residual non-whitespace that stops `DEFINITION_PATTERN` reaching back,
        so `lean_code` starts at the declaration and this method is not
        needed. Make one of them nest and the other must follow.
        """
        text = self.lean_code
        while True:
            stripped = text.lstrip()
            if stripped.startswith("/-"):
                close = stripped.find("-/")
                if close == -1:
                    return ""
                text = stripped[close + 2 :]
                continue
            if stripped.startswith("--"):
                newline = stripped.find("\n")
                if newline == -1:
                    return ""
                text = stripped[newline + 1 :]
                continue
            first = stripped.split("\n", 1)[0].strip()
            if "\n" in stripped and re.fullmatch(_ATTRIBUTE, first):
                text = stripped.split("\n", 1)[1]
                continue
            return stripped

    def declaration_header(self) -> str:
        """The declaration line as LEAN accepted it.

        Read from `lean_code`, never from `signature`. `signature` is a lossy
        reconstruction: `_extract_entries` strips the whitespace between the
        name and its parameters, so `Category (obj : Type u)` comes back as
        `Category(obj : Type u)`. `lean_code` is what was verified and what
        `save()` writes, so it cannot drift from the file agents are told to
        import.

        The header stops at the first top-level `:=`. 18 corpus entries write
        the proof on the declaration line, and returning that line raw handed
        agents `lemma mem_span_singleton … :=` -- a declaration with no body,
        which does not compile if copied.
        """
        for line in self._code().splitlines():
            text = self._strip_line_comment(line.strip())
            if not text or self.is_scope_line(text):
                continue
            _, assign = self._scan_for_assign(text, 0)
            if assign is not None:
                return self._trim_unbalanced(text[:assign])
            return text
        return ""

    def body_is_api(self) -> bool:
        """Whether the indented body is the declaration's API surface.

        Keyed on the `where` suffix as well as the keyword: an
        `instance TypeCat : Category (Type u) where` has fields exactly like a
        structure, and classifying it as signature-only rendered one bare
        field name and silently dropped the other five.

        The exception is keyed on `where`, not on the keyword: a
        `theorem … where` or `def … where` builds a structure term, and its
        fields are as much the API as a structure's. What the review caught was
        not the routing but the *output* -- `_continuation_lines` fell back to
        the raw source line whenever its trim came back empty, so a wrapped
        field value like `{ app := by` reached agents with an unclosed brace.
        That fallback is gone; an unrenderable line is dropped instead.

        The suffix is looked for across the whole header *region*, not just
        line 1. When the binders wrap, `where` lands on line 2 -- checking
        only the first line reintroduced the same one-bare-field bug on 10.6%
        of corpus entries. The region ends at the first top-level `:=`, which
        is where a proof or value body begins.
        """
        if self.entry_type in self.BODY_IS_API:
            return True
        depth = 0
        in_comment = False
        for line in self._code().splitlines():
            text = line.strip()
            if in_comment:
                if "-/" in text:
                    in_comment = False
                continue
            if text.startswith("/-"):
                # Only the *first* line of a block comment was skipped before,
                # so interior lines were scanned for brackets as if code.
                in_comment = "-/" not in text[2:]
                continue
            text = self._strip_line_comment(text)
            if not text:
                continue
            depth, assign = self._scan_for_assign(text, depth)
            if assign is not None:
                return False
            if depth == 0 and text.endswith("where"):
                return True
        return False

    @classmethod
    def _trim_unbalanced(cls, text: str) -> str:
        """Drop a trailing unclosed bracket group.

        Cutting a line at its proof can leave `... → map (` behind. An
        unbalanced fragment presented as the API is worse than a shorter one.
        """
        while True:
            depth = 0
            last_open = -1
            for i, char in enumerate(text):
                if char in cls._OPEN_BRACKETS:
                    if depth == 0:
                        last_open = i
                    depth += 1
                elif char in cls._CLOSE_BRACKETS:
                    depth = max(0, depth - 1)
            if depth == 0 or last_open == -1:
                return text.rstrip(" \t:=,→⟶")
            text = text[:last_open]

    @classmethod
    def _bracket_delta(cls, text: str) -> int:
        """Net bracket depth change across `text`, trailing comment ignored."""
        text = cls._strip_line_comment(text)
        delta = 0
        for char in text:
            if char in cls._OPEN_BRACKETS:
                delta += 1
            elif char in cls._CLOSE_BRACKETS:
                delta -= 1
        return delta

    @classmethod
    def _scan_for_assign(cls, text: str, depth: int) -> tuple[int, int | None]:
        """Track bracket depth across `text`, returning the top-level `:=`.

        A blind `find(":=")` cuts inside Lean 4 named arguments -- it turned
        `pullback.fst (f := f) (g := g) ≫ f = pullback.snd ≫ g` into
        `pullback.fst (f`, an unbalanced fragment presented as the API.

        A `:=` claimed by a `letI`/`have` binder in the *type* is skipped for
        the same reason: `… : letI := toMathlib C; CategoryTheory.Functor …`
        is one return type, not a type and a body, and cutting at the binder
        rendered six shipped `Compat.lean` entries as `… : letI`.

        The trailing `--` comment is dropped first. `assign` indexes into
        `text`, and stripping only truncates the tail, so callers slicing the
        original line with the returned index stay correct.
        """
        text = cls._strip_line_comment(text)
        pending_binders = 0
        for match in cls._TOKENS.finditer(text):
            token = match.group()
            if token in cls._OPEN_BRACKETS:
                depth += 1
            elif token in cls._CLOSE_BRACKETS:
                depth = max(0, depth - 1)
            elif token == ":=":
                if depth != 0:
                    continue
                if pending_binders:
                    pending_binders -= 1
                    continue
                return depth, match.start()
            elif depth == 0 and token in cls._BINDER_TOKENS:
                pending_binders += 1
        return depth, None

    def _continuation_lines(self, *, stop_at_body: bool) -> list[str]:
        """Indented lines belonging to the declaration, comments dropped.

        Relative indentation is preserved: a wrapped field type flattened to
        the same column reads as a separate field.
        """
        lines = self._code().splitlines()
        if not lines:
            return []

        depth, header_assign = self._scan_for_assign(lines[0], 0)
        if stop_at_body and header_assign is not None:
            # `:= by` on the declaration line: the body starts there, so no
            # continuation line carries a `:=` to stop at and the whole proof
            # would otherwise render.
            return []

        kept: list[str] = []
        in_comment = False
        proof_indent: int | None = None
        skip_depth = 0
        for line in lines[1:]:
            text = line.strip()
            if in_comment:
                if "-/" in text:
                    in_comment = False
                continue
            if not text or text.startswith("--"):
                continue
            if text.startswith("/-"):
                in_comment = "-/" not in text[2:]
                continue
            if not line[0].isspace():
                break
            indent = len(line) - len(line.lstrip())
            if skip_depth > 0:
                # Inside a bracket group whose opening line was cut. Its
                # closers sit at the field's own indent, so `proof_indent`
                # cannot see them; count brackets until the group closes.
                skip_depth = max(0, skip_depth + self._bracket_delta(line.strip()))
                if skip_depth == 0:
                    proof_indent = None
                continue
            if proof_indent is not None:
                # Inside a field's tactic proof. Anything indented deeper than
                # the `:= by` line belongs to the proof, not to the API. A line
                # that simply *wrapped* is not deeper than its own field.
                if indent > proof_indent:
                    continue
                proof_indent = None
            text = self._strip_line_comment(text)
            if not text:
                continue
            if self._is_foreign(text):
                break
            if stop_at_body:
                if text == "by" or text.startswith("by "):
                    break
                # `def f : Nat → Nat` / `| 0 => 1` -- an equation-style def has
                # no top-level `:=` to stop at, so its whole value body used to
                # render as the statement.
                if text.startswith("|"):
                    break
                depth, assign = self._scan_for_assign(text, depth)
                if assign is not None:
                    head = line[: len(line) - len(line.lstrip()) + assign].rstrip()
                    if head.strip():
                        kept.append(head)
                    break
            # A field whose value is a tactic proof: keep the field's own
            # signature, drop the proof under it.
            proof_start = _BY_TAIL.search(text)
            if proof_start:
                _, assign = self._scan_for_assign(text, 0)
                cut = assign if assign is not None else proof_start.start()
                head = self._trim_unbalanced(text[:cut])
                # Falling back to the raw line here is what put `{ app := by`
                # -- an unclosed brace and a bare `by` -- in front of agents.
                # If nothing balanced survives the trim, there is no API line
                # to show, and a fragment is worse than nothing.
                if head:
                    kept.append(" " * indent + head)
                # The unclosed group can sit on either side of the cut:
                # `map (by` leaves it in the head, `:= funext (λ g => by`
                # leaves it in the dropped tail. The head is balanced after
                # the trim, so the whole line's delta is what stays open.
                skip_depth = max(0, self._bracket_delta(text))
                proof_indent = indent
                continue

            # Never emit a line that leaves a bracket group open. `map_id :
            # (x : C.Obj) → map (by` cut to `... → map`, and the group's
            # closing `)` sat on a later line at this same indent -- an indent
            # test cannot see it, so it rendered as a bare `)` "field". 22 of
            # the 23 remaining unbalanced corpus blocks were this.
            delta = self._bracket_delta(text)
            if delta > 0:
                head = self._trim_unbalanced(text)
                if head:
                    kept.append(" " * indent + head)
                skip_depth = delta
                proof_indent = indent
                continue
            kept.append(line.rstrip())

        if not kept:
            return []
        base = min(len(k) - len(k.lstrip()) for k in kept)
        return [k[base:] for k in kept]

    def field_lines(self) -> list[str]:
        """Fields of a structure/class, or constructors of an inductive.

        A bare `Hom` does not tell an agent the arity or the argument order;
        `Hom : obj → obj → Type v` does. That gap is what let a generation-2
        agent treat `Category` as a bare type and fail to elaborate. In source
        order, none elided -- a silent cap here is the bug, not the fix.
        """
        return self._continuation_lines(stop_at_body=False)

    def statement_lines(self) -> list[str]:
        """The rest of a theorem or def signature, without its proof or value.

        For a theorem the *statement* is the API, and it routinely wraps:
        rendering line 1 alone leaves an agent half the binders and no
        conclusion. The proof below it is noise that grows without bound.
        """
        return self._continuation_lines(stop_at_body=True)

    @classmethod
    def from_dict(cls, d: dict) -> FoundationEntry:
        """Create from dictionary."""
        return cls(
            artifact_id=d["artifact_id"],
            name=d["name"],
            entry_type=d["entry_type"],
            signature=d["signature"],
            lean_code=d["lean_code"],
            generation=d["generation"],
            author=d["author"],
            universes=tuple(d.get("universes", ())),
            universes_in_code=d.get("universes_in_code", False),
            imports=tuple(d.get("imports", ())),
            context=tuple(d.get("context", ())),
        )


class FoundationFile:
    """Manages the accumulated foundation of verified Lean definitions.

    The foundation file grows across generations:
    - Gen 0: Agent defines Category → saved to Foundation.lean
    - Gen 1: Agent imports Foundation, defines Functor → appended
    - Gen 2: Agent imports Foundation (has Cat, Functor), defines NatTrans → appended
    - ...

    Agents receive context about what's available for import, encouraging
    reuse over re-implementation.

    CONFLICT RESOLUTION:
    When multiple agents define the same core concept (Category, Functor, etc.)
    with incompatible structures, only the FIRST verified definition is kept.
    This "first-mover wins" rule prevents compilation errors from incompatible
    definitions. Future: implement voting on conflicts.

    The same goes for any name declared twice, and the later artifact contributes
    nothing at all: its other entries were verified against its own declaration,
    not the one they would bind to here. An identical declaration is refused too.
    Whether two texts mean the same depends on the universes, the commands after
    them and what's in scope, so comparing them let statements land meaning
    something else. An artifact importing the foundation can't redeclare a name
    anyway, so a copy only comes from agents in one generation, and the next
    generation can import it.
    """

    # Core concepts that should only have one definition
    # Different naming conventions map to the same concept
    CORE_CONCEPTS = {
        "Category": "category",
        "Cat": "category",
        "Functor": "functor",
        "CFunctor": "functor",
        "Fun": "functor",
        "Funct": "functor",
        "NatTrans": "nattrans",
        "NaturalTransformation": "nattrans",
    }

    # Patterns to extract definitions from Lean code
    # Matches: structure Name, def Name, theorem Name, lemma Name, etc.
    # Allows leading whitespace for indented code
    DEFINITION_PATTERN = re.compile(
        rf"^\s*(?:{_ATTRIBUTE}\s*"
        r"|(?:private|protected|noncomputable|partial|unsafe|nonrec|scoped|local)\s+)*"
        r"(class\s+inductive|class\s+abbrev|structure|def|theorem|lemma|abbrev|instance|class|inductive)\s+"
        r"(?:\(\s*priority\s*:=[^)]*\)\s*)?"
        r"([^\W\d][\w.'!?]*)"
        r"([^\n]*)",
        re.MULTILINE,
    )

    # Standard imports for the foundation file. The namespace line comes from
    # FOUNDATION_NAMESPACE -- the same constant the verifier wraps with.
    FOUNDATION_HEADER = f"""/-
LMS Foundation - Accumulated Verified Definitions
This file is auto-generated by the LLM Mathematical Society.
Each section was verified by LEAN before being added.

Usage: import {FOUNDATION_NAMESPACE}
-/

import Mathlib.Tactic.Common
import Mathlib.Logic.Basic
import Mathlib.Logic.Function.Basic
import Mathlib.Data.Nat.Basic
import Mathlib.Algebra.Ring.Basic

-- Matches the flags RealLeanVerifier passes to `lean` (STRICTNESS_FLAGS).
-- An entry is verified standalone and then recompiled here as part of the
-- library; if the two disagree on autoImplicit, code can pass verification
-- and then fail the foundation build, or vice versa.
set_option autoImplicit false
set_option relaxedAutoImplicit false

namespace {FOUNDATION_NAMESPACE}

"""

    #: The header's modules, read from it so the two can't disagree.
    FOUNDATION_IMPORTS: tuple[str, ...] = tuple(
        line.split()[1] for line in split_imports(FOUNDATION_HEADER)[0]
    )

    FOUNDATION_FOOTER = f"""
end {FOUNDATION_NAMESPACE}
"""

    def __init__(self, path: Path) -> None:
        """Initialize foundation file manager.

        Args:
            path: Path to the Foundation.lean file
        """
        self.path = Path(path)
        #: Hand-written generation-0 Lean, written verbatim below the header
        #: and above every agent entry (26Q3-HARN-23). Verbatim rather than
        #: parsed into entries because `save()` only writes entry bodies, and
        #: the seed's `scoped notation` lines are not declarations -- routing
        #: them through `_extract_entries` would silently drop `⟶`, `𝟙`, `≫`.
        self.seed_source: str = ""
        #: Modules the seed imports beyond the header's. Kept apart from
        #: `seed_source` because Lean takes imports only at the top of a file.
        self.seed_imports: tuple[str, ...] = ()
        #: The seed's declarations, for agent context and name-claiming only.
        self.seed_entries: list[FoundationEntry] = []
        self.entries: list[FoundationEntry] = []
        self._artifact_ids: set[str] = set()  # Track added artifacts
        self._definition_names: set[str] = (
            set()
        )  # Track defined names to avoid duplicates
        self._claimed_concepts: set[str] = (
            set()
        )  # Track which core concepts have definitions
        #: Why an artifact was refused, by id, so a caller can report it.
        self._rejections: dict[str, str] = {}

    def __len__(self) -> int:
        """Return number of entries in foundation."""
        return len(self.entries)

    def set_seed(self, source: str) -> list[str]:
        """Install the generation-0 axiom layer; return the names it claims.

        The seed is the one part of the foundation no agent wrote. Its names
        are registered in `_definition_names` so an agent redefining `Category`
        contributes nothing rather than shadowing the layer everything else is
        built on -- which is how `committee_fix_c` ended up with four mutually
        incompatible `Functor`s.
        """
        # The seed keeps its own `universe` line: `save` writes it in a section
        # of its own, so it binds its levels in the order it was written in.
        _, body = split_imports(source.strip())
        self.seed_imports = self._own_imports(source)
        self.seed_source = "\n".join(body).strip()
        # `_extract_entries` invents a placeholder entry for code that
        # declares nothing, and a seed of imports alone is no entry.
        self.seed_entries = (
            self._extract_entries(
                self.seed_source, artifact_id="seed", generation=0, author="seed"
            )
            if self.seed_source
            else []
        )
        for entry in self.seed_entries:
            self._definition_names.add(entry.name)
            concept = self._core_concept(entry)
            if concept:
                self._claimed_concepts.add(concept)
        return [entry.name for entry in self.seed_entries]

    @classmethod
    def _core_concept(cls, entry: FoundationEntry) -> str | None:
        """The core concept `entry` defines, if any.

        A `class` counts as much as a `structure`: the shipped seed's
        `Category` is a class, and an agent's `structure Cat` beside it is the
        second, incompatible `Category` that `CORE_CONCEPTS` exists to refuse.
        """
        if entry.entry_type in ("structure", "class"):
            return cls.CORE_CONCEPTS.get(entry.name)
        return None

    def snapshot(self) -> FoundationSnapshot:
        """Capture the current state so a bad generation can be undone."""
        return FoundationSnapshot(
            entries=tuple(self.entries),
            artifact_ids=frozenset(self._artifact_ids),
            definition_names=frozenset(self._definition_names),
            claimed_concepts=frozenset(self._claimed_concepts),
        )

    def snapshot_before(self, generation: int) -> FoundationSnapshot:
        """The state before `generation` added anything to it.

        A checkpoint taken mid-generation (a walltime kill) holds that
        generation's entries, which never went through a build together. A
        resume treats this boundary state as the one known to compile, so a
        build those entries break rolls back to it like any failed generation.
        """
        kept = tuple(e for e in self.entries if e.generation < generation)
        later_ids = {e.artifact_id for e in self.entries if e.generation >= generation}
        concepts = {
            concept
            for e in (*self.seed_entries, *kept)
            if (concept := self._core_concept(e))
        }
        return FoundationSnapshot(
            entries=kept,
            artifact_ids=frozenset(self._artifact_ids - later_ids),
            definition_names=frozenset(
                {e.name for e in self.seed_entries} | {e.name for e in kept}
            ),
            claimed_concepts=frozenset(concepts),
        )

    def restore(self, snapshot: FoundationSnapshot) -> list[str]:
        """Roll back to `snapshot`; return the names of the dropped entries.

        The names are returned rather than logged so the caller can report
        exactly what a failed build cost -- a rollback that silently discards a
        generation's verified work is the kind of thing that makes a run's
        numbers untraceable afterwards.

        `_artifact_ids` is restored too, so a dropped artifact is genuinely
        forgotten: leaving its id behind would make `add_artifact` skip it as a
        duplicate if a later generation resubmitted the same work.
        """
        kept = {id(entry) for entry in snapshot.entries}
        dropped = [entry.name for entry in self.entries if id(entry) not in kept]
        self.entries = list(snapshot.entries)
        self._artifact_ids = set(snapshot.artifact_ids)
        self._definition_names = set(snapshot.definition_names)
        self._claimed_concepts = set(snapshot.claimed_concepts)
        return dropped

    def add_artifact(self, artifact: Artifact) -> bool:
        """Add a verified artifact to the foundation.

        Args:
            artifact: The artifact to add (must be verified with Lean code)

        Returns:
            True if this call added the artifact. False means it contributed
            nothing -- an id already seen, or a refusal, which `rejection_reason`
            explains: a conflicting core concept, or a name already declared.

            Returning nothing made those three outcomes indistinguishable from
            success at the call site, so a caller reported a promotion while
            the foundation gained nothing (26Q3-HARN-22).

        Raises:
            ValueError: If artifact is not verified or has no Lean code
        """
        if not artifact.verified:
            raise ValueError("Foundation accepts only verified artifacts")
        if not artifact.lean_code:
            raise ValueError("Artifact has no Lean code")

        # Skip duplicates
        if artifact.id in self._artifact_ids:
            return False
        self._rejections.pop(artifact.id, None)

        # Clean the lean code (remove YAML multiline markers and embedded imports)
        clean_code = artifact.lean_code
        if clean_code.startswith("|"):
            clean_code = clean_code[1:].lstrip("\n")

        # Imports go: Lean takes them only at the top of the file, where `save`
        # writes each entry's.
        # `universe` lines stay where they are, as in the verifier's wrapper:
        # Lean orders a declaration's levels by binding order, and a line moved
        # above a scoped `universe u in` or out of an inner section changes it.
        _, body_lines = split_imports(clean_code)
        own_imports = self._own_imports(clean_code)
        own_universes = tuple(declared_universes("\n".join(body_lines)))
        # Commands are recognised with block comments blanked, so a comment
        # line that happens to begin with `end` or `namespace` stays a comment.
        bare_lines = self._mask_block_comments("\n".join(body_lines)).split("\n")
        clean_lines: list[str] = []
        # The scopes open at this line, innermost last, as (is_namespace, name).
        # Lean opens one per part of a dotted name, and `end A.B` closes as
        # many. Entries live in the foundation's namespace, so each part of an
        # artifact's own namespace is written as an anonymous `section`, and its
        # `end` as `end`: a `universe`, `variable` or `open` inside it still
        # ends there, as it did alone. Anonymous, because the prompt teaches
        # `namespace LMS.Foundation`, and its `end` would read as the footer.
        # Sections stay as written, with their `end`s.
        scopes: list[tuple[bool, str]] = []

        def end_of(scope: tuple[bool, str]) -> str:
            is_namespace, name = scope
            return "end" if is_namespace else f"end {name}".rstrip()

        for line, bare in zip(body_lines, bare_lines, strict=True):
            stripped = FoundationEntry._strip_line_comment(bare.strip())
            if stripped.startswith("universe "):
                # `universe u in def f ...` on one line still holds a
                # declaration. On a line of its own it is read as an entry, and
                # `in` scopes the next command either way.
                scoped = re.match(
                    r"(universe\s+(?:[^\W\d][\w'!?]*\s+)*?in)\s+(\S.*)",
                    FoundationEntry._strip_line_comment(line.strip()),
                )
                if scoped:
                    clean_lines.extend(scoped.groups())
                    continue
            indent = line[: len(line) - len(line.lstrip())]
            namespace = re.match(r"namespace\s+(\S+)$", stripped)
            if namespace:
                parts = namespace.group(1).split(".")
                scopes.extend((True, "") for _ in parts)
                clean_lines.extend(f"{indent}section" for _ in parts)
                continue
            section = re.match(r"(?:noncomputable\s+)?section(?:\s+(\S+))?$", stripped)
            if section:
                scopes.extend(
                    (False, part) for part in (section.group(1) or "").split(".")
                )
            elif end := re.match(r"end(?:\s+(\S+))?$", stripped):
                named = (end.group(1) or "").split(".")
                closed = [scopes.pop() for _ in range(min(len(named), len(scopes)))]
                # Sections only, all of them the artifact's: the line stays as
                # written. Otherwise one `end` per scope it opened; closing one
                # more would close the foundation's own namespace.
                if len(closed) < len(named) or any(ns for ns, _ in closed):
                    clean_lines.extend(f"{indent}{end_of(scope)}" for scope in closed)
                    continue
            clean_lines.append(line)
        # Lean closes what a file leaves open. Here the file goes on.
        clean_lines.extend(end_of(scope) for scope in reversed(scopes))
        clean_code = "\n".join(clean_lines).strip()

        # Extract definitions from the code
        new_entries = self._extract_entries(
            clean_code,
            artifact.id,
            artifact.generation,
            artifact.created_by,
        )
        context = self._preamble(clean_code)
        for entry in new_entries:
            entry.universes = own_universes
            entry.universes_in_code = True
            entry.imports = own_imports
            entry.context = context

        # Check for INCOMPATIBLE concept conflicts (different names, same concept)
        # e.g., Foundation has "Category", artifact defines "Cat" → reject entire artifact
        # This is different from DUPLICATE definitions (same name) which are just skipped
        for entry in new_entries:
            concept = self._core_concept(entry)
            if concept is not None and concept in self._claimed_concepts:
                # Check if it's a true conflict (different name) or just a duplicate (same name)
                # Find the existing definition of this concept, the seed's included
                existing_name = None
                for existing in (*self.seed_entries, *self.entries):
                    if self._core_concept(existing) == concept:
                        existing_name = existing.name
                        break

                if existing_name and existing_name != entry.name:
                    # TRUE CONFLICT: Different names for same concept (e.g., Category vs Cat)
                    # Reject entire artifact to avoid incompatible definitions
                    return self._refuse(
                        artifact.id,
                        f"it declares `{entry.name}`, but the foundation "
                        f"already has `{existing_name}` for that concept",
                    )
                # If same name, the check below refuses it

        # A name that already exists refuses the whole artifact, because its other
        # entries were verified against its own declaration.
        own: set[str] = set()
        for entry in new_entries:
            if entry.name in self._definition_names:
                return self._refuse(
                    artifact.id,
                    f"it declares `{entry.name}`, which the foundation already has",
                )
            if entry.name in own:
                return self._refuse(artifact.id, f"it declares `{entry.name}` twice")
            own.add(entry.name)

        for entry in new_entries:
            self._admit(entry)
        self.entries.extend(new_entries)
        self._artifact_ids.add(artifact.id)
        return True

    def _refuse(self, artifact_id: str, reason: str) -> bool:
        """Record why an artifact contributes nothing. Always False, for `add_artifact`.

        Its id isn't recorded as seen, so the same work can land once the name is
        gone: committee ids hash the code, so it comes back under the same id.
        """
        self._rejections[artifact_id] = reason
        return False

    def _admit(self, entry: FoundationEntry) -> None:
        """Record the name and any core concept that `entry` claims."""
        concept = self._core_concept(entry)
        if concept:
            self._claimed_concepts.add(concept)
        self._definition_names.add(entry.name)

    def holds(self, artifact_id: str) -> bool:
        """Whether this artifact's work is in the foundation."""
        return any(entry.artifact_id == artifact_id for entry in self.entries)

    def rejection_reason(self, artifact_id: str) -> str | None:
        """Why `add_artifact` refused this artifact, or None if it didn't."""
        return self._rejections.get(artifact_id)

    def artifacts_since(
        self, snapshot: FoundationSnapshot
    ) -> list[list[FoundationEntry]]:
        """Entries added after `snapshot`, one list per artifact, in order."""
        kept = {id(entry) for entry in snapshot.entries}
        by_artifact: dict[str, list[FoundationEntry]] = {}
        for entry in self.entries:
            if id(entry) not in kept:
                by_artifact.setdefault(entry.artifact_id, []).append(entry)
        return list(by_artifact.values())

    def reinstate(self, entries: list[FoundationEntry]) -> None:
        """Put back one artifact's entries after `restore` removed them."""
        for entry in entries:
            self._admit(entry)
            self._artifact_ids.add(entry.artifact_id)
        self.entries.extend(entries)

    # Pattern to match block comments /- ... -/
    BLOCK_COMMENT_PATTERN = _BLOCK_COMMENT

    def _strip_block_comments(self, code: str) -> str:
        """Remove block comments from code for definition detection.

        Block comments are replaced with whitespace of the same length
        to preserve character positions for slicing original code.

        Args:
            code: Lean source code

        Returns:
            Code with block comments replaced by spaces
        """
        result = code
        for match in self.BLOCK_COMMENT_PATTERN.finditer(code):
            # Replace with spaces to preserve positions
            replacement = " " * len(match.group())
            result = result[: match.start()] + replacement + result[match.end() :]
        return result

    def _mask_block_comments(self, code: str) -> str:
        """Blank block comments like `_strip_block_comments`, keeping their line breaks.

        Line for line with `code`, so a line can be read without its comments
        and still be written as it was.
        """
        return self.BLOCK_COMMENT_PATTERN.sub(
            lambda match: re.sub(r"[^\n]", " ", match.group()), code
        )

    def _preamble(self, code: str) -> tuple[str, ...]:
        """The lines above the first declaration, without comments or blank lines.

        `_extract_entries` slices from each declaration to the next, so these
        are the only lines of an artifact that no entry holds. In practice they
        are its `open` and `variable` lines, which its declarations verified
        under and which `save` writes above them.
        """
        first = self.DEFINITION_PATTERN.search(self._strip_block_comments(code))
        if first is None:
            return ()
        return tuple(
            line.rstrip()
            for line in self._mask_block_comments(code[: first.start()]).split("\n")
            if FoundationEntry._strip_line_comment(line.strip())
        )

    def _own_imports(self, code: str) -> tuple[str, ...]:
        """The modules `code` imports beyond the header's, first-seen first.

        An `import` line in a comment imports nothing; written into the header
        it would name a module that may not exist. The foundation's own module,
        named after its namespace, would import itself.
        """
        modules: dict[str, None] = {}
        for line in split_imports(self._strip_block_comments(code))[0]:
            modules.update(dict.fromkeys(line.split("--", 1)[0].split()[1:]))
        return tuple(
            module
            for module in modules
            if module != self.NAMESPACE and module not in self.FOUNDATION_IMPORTS
        )

    def extra_imports(self) -> list[str]:
        """What the seed and the entries import beyond the header, sorted.

        Derived from the entries, not kept beside them, so a rollback, a reset
        to the seed or a resume keeps exactly the imports of what is left.
        """
        modules = set(self.seed_imports)
        for entry in self.entries:
            modules.update(entry.imports)
        return sorted(modules)

    def imports(self) -> list[str]:
        """Every module the foundation imports, so `import LMS.Foundation` brings."""
        return [*self.FOUNDATION_IMPORTS, *self.extra_imports()]

    def _extract_entries(
        self,
        code: str,
        artifact_id: str,
        generation: int,
        author: str,
    ) -> list[FoundationEntry]:
        """Extract definition entries from Lean code.

        Args:
            code: Lean source code
            artifact_id: ID of the source artifact
            generation: Generation number
            author: Agent ID

        Returns:
            List of extracted FoundationEntry objects
        """
        entries = []

        # Strip block comments to avoid matching definitions inside comments
        code_without_comments = self._strip_block_comments(code)

        # Find all definition positions (using comment-stripped code)
        matches = list(self.DEFINITION_PATTERN.finditer(code_without_comments))

        for i, match in enumerate(matches):
            # `class inductive P` is an inductive named `P`, not a class named
            # `inductive`.
            entry_type = match.group(1).split()[-1]  # structure, def, theorem, etc.
            # `f.{u}` reads as `f.`: the universe list isn't part of the name.
            name = match.group(2).rstrip(".")  # Name of the definition
            rest = match.group(3).strip()  # Rest of signature line

            signature = f"{entry_type} {name}{rest}"

            # Extract just this definition's code
            # From this match's start to the next match's start (or end of code)
            start = match.start()
            if i + 1 < len(matches):
                end = matches[i + 1].start()
            else:
                end = len(code)

            definition_code = code[start:end].strip()

            entries.append(
                FoundationEntry(
                    artifact_id=artifact_id,
                    name=name,
                    entry_type=entry_type,
                    signature=signature,
                    lean_code=definition_code,  # Store only this definition's code
                    generation=generation,
                    author=author,
                )
            )

        # If no definitions found, create a single entry for the whole artifact
        if not entries:
            # Use last 12 chars of artifact_id to avoid collisions
            # (all artifacts start with "definition-" so first chars collide)
            unique_suffix = artifact_id[-12:] if len(artifact_id) >= 12 else artifact_id
            entries.append(
                FoundationEntry(
                    artifact_id=artifact_id,
                    name=f"artifact_{unique_suffix}",
                    entry_type="code",
                    signature="",
                    lean_code=code,
                    generation=generation,
                    author=author,
                )
            )

        return entries

    #: Namespace every foundation entry is written inside (FOUNDATION_HEADER).
    NAMESPACE = FOUNDATION_NAMESPACE

    def get_import_statement(self) -> str:
        """Return the import statement agents should use.

        Returns:
            Import statement string
        """
        return f"import {self.NAMESPACE}"

    def get_preamble(self) -> str:
        """Return the lines agents need to actually *use* the foundation.

        Importing alone is not enough, and that was the whole failure. Entries
        are written inside `namespace LMS.Foundation`, so a verified `Category`
        is `LMS.Foundation.Category`. An agent that imports and then writes
        `Category` gets `unknown identifier` -- the module resolved, the name
        never did.

        This was invisible until `autoImplicit` was turned off in
        26Q3-HARN-09: before that the unresolved name was silently auto-bound
        as an implicit variable, and the error surfaced somewhere else entirely
        as a type mismatch.

        Returns:
            The import and open lines, newline separated.
        """
        return f"{self.get_import_statement()}\nopen {self.NAMESPACE}"

    def get_available_definitions(self) -> str:
        """Return a summary of available definitions.

        Returns:
            Human-readable summary of what's in the foundation
        """
        if not self.entries:
            return "No definitions available yet."

        lines = []
        # Group by type
        by_type: dict[str, list[FoundationEntry]] = {}
        for entry in self.entries:
            if entry.entry_type not in by_type:
                by_type[entry.entry_type] = []
            by_type[entry.entry_type].append(entry)

        for entry_type, type_entries in sorted(by_type.items()):
            lines.append(f"\n{entry_type.upper()}S:")
            for entry in type_entries:
                lines.append(f"  - {entry.name} (gen {entry.generation})")
                # The declaration, not a `signature[:80]` amputated mid-token.
                # Same renderer *and the same continuation lines* as the
                # agent-facing context: the header alone is one physical line,
                # so on the 10.6% of entries whose binders wrap this printed a
                # dangling binder list -- no better than the cut it replaced.
                header = entry.declaration_header()
                if header:
                    lines.append(f"    {header}")
                    lines.extend(f"      {rest}" for rest in self._api_lines(entry))

        return "\n".join(lines)

    @staticmethod
    def _api_lines(entry: FoundationEntry) -> list[str]:
        """The entry's API surface below its declaration line.

        One helper for both renderers. Two copies of this decision is how they
        came to disagree about what the foundation contains.
        """
        if entry.body_is_api():
            return entry.field_lines()
        if entry.entry_type in FoundationEntry.SIGNATURE_ONLY:
            return entry.statement_lines()
        return []

    def _seed_context_lines(self) -> list[str]:
        """Render the generation-0 axiom layer, verbatim, above agent entries.

        Verbatim and unabridged on purpose. This is the layer every later
        artifact is typed against, and a truncated or paraphrased rendering of
        it is exactly what produced five generations of `invalid binder
        annotation` -- agents were shown a signature line and guessed the rest
        from their Mathlib prior.
        """
        return [
            "── GENERATION-0 SEED (hand-written; NEVER redefine these) ──",
            "",
            *self.seed_source.split("\n"),
            "",
            "The seed is already compiled and imported. Use it directly:",
            "  `[Category C]` as an instance binder, `X ⟶ Y` for morphisms,",
            "  `𝟙 X` for identities, `f ≫ g` for diagrammatic composition.",
            "Redefining any seed name contributes nothing and will be dropped.",
            "",
        ]

    def get_context_for_agent(self, max_entries: int | None = None) -> str:
        """Get full context string for agent prompts.

        This tells agents what's available for import and how to use it.

        Args:
            max_entries: Render at most this many entries, then say how many
                were left out. Agents get the whole foundation (`None`); the
                committee prompts that embed this string alongside much else
                pass a bound. Unbounded, this section alone outgrows the
                served `max_model_len` on the corpora this program targets.

        Returns:
            Context string to include in agent prompts
        """
        if not self.entries and not self.seed_entries and not self.seed_imports:
            return """═══════════════════════════════════════════════════════════════════════════════
                            FOUNDATION: EMPTY
═══════════════════════════════════════════════════════════════════════════════
No verified definitions yet. You are starting from scratch.
Create foundational definitions that future generations can build upon.
═══════════════════════════════════════════════════════════════════════════════"""

        lines = [
            "═══════════════════════════════════════════════════════════════════════════════",
            "                    VERIFIED FOUNDATION (import LMS.Foundation)",
            "═══════════════════════════════════════════════════════════════════════════════",
            "",
            "The following definitions are VERIFIED and available for import.",
            "USE THEM! Do not redefine what already exists.",
            "",
            "To use, put BOTH of these at the top of your code:",
            "",
            f"    {self.get_preamble()}",
            "",
            f"The `open` is required. Every definition below lives inside the "
            f"`{self.NAMESPACE}` namespace, so with only the import you must "
            f"write `{self.NAMESPACE}.Category` in full; a bare `Category` is "
            f"an unknown identifier.",
            "",
            f"`{self.get_import_statement()}` brings these imports with it; "
            "you do not need to repeat them:",
            "",
            *(f"    import {module}" for module in self.imports()),
            "",
        ]
        # True only of a seed with its own `Category` and no Mathlib category
        # import. A goal built on Mathlib's `Category` needs that API.
        if any(
            self.CORE_CONCEPTS.get(entry.name) == "category"
            for entry in self.seed_entries
        ) and not any(m.startswith("Mathlib.CategoryTheory") for m in self.imports()):
            lines += [
                "⚠ Mathlib's own category API does NOT exist here — no "
                "`Mathlib.CategoryTheory` import, and none of its lemmas. The "
                "ONLY fields and constants available are the ones printed below. "
                "Writing Mathlib lemma names against these definitions is the "
                "single most common verification failure. Read the declarations "
                "below and use exactly those.",
                "",
            ]

        if any(entry.shown_context() for entry in self.entries):
            lines += [
                "Some definitions are listed `under:` the `open` and `variable` "
                "lines they were written with. Each `variable` binder a "
                "definition uses becomes one of its leading arguments: pass "
                "the `( )` ones yourself; Lean fills in the `{ }` and `[ ]` ones.",
                "",
            ]

        if self.seed_entries:
            lines.extend(self._seed_context_lines())

        # Group entries by generation for clarity
        by_gen: dict[int, list[FoundationEntry]] = {}
        for entry in self.entries:
            if entry.generation not in by_gen:
                by_gen[entry.generation] = []
            by_gen[entry.generation].append(entry)

        omitted = 0
        rendered = 0
        truncated = 0
        # An artifact's context is shown once, above its first entry shown.
        context_shown_for: set[str] = set()
        for gen in sorted(by_gen.keys()):
            gen_entries = by_gen[gen]
            lines.append(f"── Generation {gen} ──")
            for entry in gen_entries:
                if max_entries is not None and rendered >= max_entries:
                    truncated += 1
                    continue
                # The declaration exactly as verified. The previous rendering
                # concatenated `entry_type`, `name` and `signature`, but
                # `signature` already begins with the first two -- so agents
                # were handed `structure Categorystructure Category(obj :
                # Type u) where`, which is not valid Lean and appears nowhere
                # in Foundation.lean. An agent cannot use what it cannot see
                # the shape of.
                header = entry.declaration_header()
                if not header:
                    omitted += 1
                    continue
                rendered += 1

                # A fallback `code` entry has no parsed declaration, so its
                # header is just whatever line the artifact happens to open
                # with. Without its name the agent cannot cite the artifact at
                # all -- and if it recreates that name, `add_artifact` drops
                # the new verified work as a duplicate.
                if entry.entry_type == "code":
                    lines.append(f"  {entry.name} (no declaration parsed)")
                    lines.append(f"    begins: {header}")
                    continue

                # Without its `variable` lines a signature names binders that
                # appear nowhere, such as `S` and `p` in `{X Y : S}`.
                context = entry.shown_context()
                if context and entry.artifact_id not in context_shown_for:
                    context_shown_for.add(entry.artifact_id)
                    lines.append("  under:")
                    lines.extend(f"    {line.strip()}" for line in context)
                lines.append(f"  {header}")

                # The rest of the API surface, with types. Names alone hide
                # arity and argument order, and the old `[:5]` dropped the
                # sixth field onward behind a bare `...`.
                lines.extend(f"    {rest}" for rest in self._api_lines(entry))
            lines.append("")

        if truncated:
            plural = "definition" if truncated == 1 else "definitions"
            lines.append(f"(... and {truncated} more {plural} not shown here)")
            lines.append("")

        # An elision the agent cannot see is the bug this card exists to
        # remove, so say how many rather than quietly shortening the list.
        if omitted:
            plural = "entry" if omitted == 1 else "entries"
            lines.append(
                f"({omitted} {plural} omitted: no declaration found in the code)"
            )
            lines.append("")

        lines.append(
            "═══════════════════════════════════════════════════════════════════════════════"
        )

        return "\n".join(lines)

    def save(self) -> None:
        """Save foundation to Lean file and metadata JSON."""
        # Ensure directory exists
        self.path.parent.mkdir(parents=True, exist_ok=True)

        # Build Lean file content. Lean takes imports only at the top, so the
        # entries' go right after the header's own.
        last = f"import {self.FOUNDATION_IMPORTS[-1]}\n"
        extra = "".join(f"import {module}\n" for module in self.extra_imports())
        lean_content = self.FOUNDATION_HEADER.replace(last, last + extra, 1)

        # The seed goes verbatim, above every agent entry: later entries are
        # written in insertion order and may depend on it. Its section scopes
        # its universes and `open`s as its own file would; a `scoped` notation
        # stays active for the namespace after the section ends.
        if self.seed_source:
            seed_universes = declared_universes(self.seed_source)
            lean_content += (
                "-- ===== Generation-0 seed (hand-written, not agent output) =====\n"
                "section\n"
                f"{self._universe_line(shared_universes_to_bind(seed_universes))}"
                f"{self.seed_source}\n"
                "end\n"
                "-- ===== End seed =====\n"
            )

        # Each artifact gets a section laid out as the verifier's wrapper: the
        # shared names it didn't declare at the top, then its own lines where
        # it wrote them. The section also ends its `variable` and `open` lines,
        # wherever they stood, so none reaches the next artifact.
        seen_artifacts: set[str] = set()
        written_names: set[str] = set()

        for entry in self.entries:
            # Skip if this definition name was already written
            if entry.name in written_names:
                continue

            if entry.artifact_id not in seen_artifacts:
                if seen_artifacts:
                    lean_content += "end\n"
                seen_artifacts.add(entry.artifact_id)
                lean_content += f"\n-- From {entry.artifact_id} (gen {entry.generation}, {entry.author})\n"
                lean_content += "section\n"
                lean_content += self._universe_line(
                    shared_universes_to_bind(entry.universes)
                )
                if not entry.universes_in_code:
                    lean_content += self._universe_line(entry.universes)
                lean_content += "".join(f"{line}\n" for line in entry.context)

            # Write only this entry's code
            lean_content += entry.lean_code
            lean_content += "\n"
            written_names.add(entry.name)

        if seen_artifacts:
            lean_content += "end\n"

        lean_content += self.FOUNDATION_FOOTER

        # Write Lean file
        atomic_write_text(self.path, lean_content)
        self.save_metadata(self.path.with_suffix(".json"))

    @staticmethod
    def _universe_line(names: Iterable[str]) -> str:
        """`universe` binding `names` in order, as a line; nothing for no names."""
        names = list(names)
        return f"universe {' '.join(names)}\n" if names else ""

    def save_metadata(self, metadata_path: Path) -> None:
        """Write the state `load` rebuilds from: entries, ids and the seed.

        Callable on its own so a checkpoint can keep a copy in the run
        directory. The Lean file has to live in the project, where each job's
        cleanup and the next run's reset overwrite it.
        """
        metadata = {
            "entries": [e.to_dict() for e in self.entries],
            "artifact_ids": list(self._artifact_ids),
            # Persisted so a resumed run rebuilds the same axiom layer rather
            # than silently dropping it and letting agents redefine `Category`.
            "seed_source": self.seed_source,
            "seed_imports": list(self.seed_imports),
        }
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(metadata_path, json.dumps(metadata, indent=2))

    @classmethod
    def load(cls, path: Path, metadata_path: Path | None = None) -> FoundationFile:
        """Load foundation from saved metadata.

        Args:
            path: Path to Foundation.lean file
            metadata_path: Metadata to rebuild from, when it is not the
                sidecar next to `path` (a checkpoint's copy)

        Returns:
            Loaded FoundationFile
        """
        foundation = cls(path)

        if metadata_path is None:
            metadata_path = path.with_suffix(".json")
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            foundation.entries = [
                FoundationEntry.from_dict(e) for e in metadata.get("entries", [])
            ]
            foundation._artifact_ids = set(metadata.get("artifact_ids", []))
            # Rebuild definition names from loaded entries
            foundation._definition_names = {e.name for e in foundation.entries}
            # Rebuild claimed concepts from loaded entries
            for entry in foundation.entries:
                concept = cls._core_concept(entry)
                if concept:
                    foundation._claimed_concepts.add(concept)
            # Reinstall the seed last: it claims its own names on top of the
            # rebuilt sets, so a resumed run protects the axiom layer exactly
            # as the original run did. A seed may be imports alone.
            seed_imports = metadata.get("seed_imports", [])
            if metadata.get("seed_source") or seed_imports:
                foundation.set_seed(
                    "".join(f"import {module}\n" for module in seed_imports)
                    + metadata.get("seed_source", "")
                )

        return foundation
