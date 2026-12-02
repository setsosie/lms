"""What a candidate imports and opens, read before Lean runs and after it fails.

Two error classes reach Lean only to come back with a message that doesn't
name the fix. An import of a module the pinned Mathlib doesn't have costs a
Lean start-up and reads "object file ... does not exist". Mathlib's category
notation used without `open CategoryTheory` reads as a parse error at the
symbol. In batch q5 the two were 39% of all failed artifacts.
"""

from __future__ import annotations

import difflib
import functools
import json
import os
import re
from collections.abc import Callable
from pathlib import Path

from lms.foundation import FOUNDATION_NAMESPACE, split_imports

#: Roots the Lean toolchain ships rather than a package. Their `.olean`s live
#: in the toolchain, which is not searched here.
_TOOLCHAIN_ROOTS = frozenset({"Init", "Lean", "Std", "Lake"})

#: Where Lake puts a package's `.olean`s, relative to the package: the current
#: layout, then the one before it.
_BUILD_LIBS = (Path(".lake", "build", "lib", "lean"), Path(".lake", "build", "lib"))

#: A module name this module can turn into a path. Anything else (`«…»`, a
#: trailing dot) is left for Lean to judge.
_MODULE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*")

#: A name component in `«»` that is a plain identifier without them.
_GUILLEMETS = re.compile(r"«([A-Za-z_][A-Za-z0-9_']*)»")


def strip_comments(code: str) -> str:
    """`code` with `--` and (nested) `/- -/` comments removed, line breaks kept.

    String literals are skipped over, so `notation "--"` is not a comment.
    """
    out: list[str] = []
    i, n, depth = 0, len(code), 0
    while i < n:
        two = code[i : i + 2]
        if depth:
            if two == "/-":
                depth, i = depth + 1, i + 2
            elif two == "-/":
                depth, i = depth - 1, i + 2
            else:
                if code[i] == "\n":
                    out.append("\n")
                i += 1
        elif two == "/-":
            depth, i = 1, i + 2
        elif two == "--":
            end = code.find("\n", i)
            i = n if end == -1 else end
        elif code[i] == '"':
            end = i + 1
            while end < n and code[end] != '"' and code[end] != "\n":
                end += 2 if code[end] == "\\" else 1
            out.append(code[i : end + 1])
            i = end + 1
        else:
            out.append(code[i])
            i += 1
    return "".join(out)


def imported_modules(code: str) -> list[str]:
    """Every module named on an `import` line of `code`, first-seen first.

    The lines are the ones `split_imports` hoists above the verifier's
    namespace wrapper, because those are the imports Lean is given. That
    includes an `import` line inside a block comment: hoisted, it is no longer
    in the comment. Every name on a line counts, though Lean 4 takes one per
    `import` and fails on the rest: either way that name is in the code.
    """
    modules: dict[str, None] = {}
    for line in split_imports(code)[0]:
        words = strip_comments(line).split()
        if words[:1] == ["import"]:
            # `«Mathlib».Logic` is `Mathlib.Logic` to Lean.
            modules.update(
                dict.fromkeys(_GUILLEMETS.sub(r"\1", word) for word in words[1:])
            )
    return list(modules)


def _package_dirs(project_dir: Path) -> list[Path] | None:
    """The package checkouts the project's Lake manifest names, or None if unreadable."""
    try:
        manifest = json.loads((project_dir / "lake-manifest.json").read_text())
        packages_dir = project_dir / manifest.get("packagesDir", ".lake/packages")
        dirs = []
        for package in manifest.get("packages", []):
            if package.get("type") == "path":
                base = project_dir / package["dir"]
            else:
                base = packages_dir / package["name"]
            dirs.append(base / package["subDir"] if package.get("subDir") else base)
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return dirs


class ModuleResolver:
    """Whether a module exists in a Lean project's packages, where that can be known.

    It answers "does not exist" only for a module under a root some package
    holds the source tree of (`Mathlib`), when no source and no `.olean` of
    it is anywhere Lean could look. Anything else is "can't tell", and Lean
    decides: refusing code that would compile is worse than a slow failure.

    The project's own roots (`LMS`) are never judged, since the run writes
    and builds `LMS.Foundation` itself. Nothing here is cached except the
    module list behind suggestions, so a module built mid-run is seen.
    """

    def __init__(self, project_dir: Path, packages: list[Path]) -> None:
        self.project_dir = project_dir
        self.packages = packages
        lean_path = os.environ.get("LEAN_PATH", "")
        self._olean_dirs = [
            base / lib for base in (project_dir, *packages) for lib in _BUILD_LIBS
        ] + [Path(entry) for entry in lean_path.split(os.pathsep) if entry]
        self._source_dirs = [project_dir, *packages]

    @classmethod
    def for_project(cls, project_dir: Path) -> ModuleResolver | None:
        """A resolver for `project_dir`, or None if its packages can't be located."""
        packages = _package_dirs(project_dir)
        if not packages:
            return None
        return cls(project_dir, packages)

    def _package_for(self, root: str) -> Path | None:
        """The package whose source tree is `root`, if the answer can be trusted."""
        if root in _TOOLCHAIN_ROOTS:
            return None
        if (self.project_dir / f"{root}.lean").exists() or (
            self.project_dir / root
        ).exists():
            return None
        for package in self.packages:
            if not ((package / f"{root}.lean").is_file() and (package / root).is_dir()):
                continue
            # A build tree in a layout not listed above could hold an `.olean`
            # this search can't see, such as a stale one Lean would still load.
            build = package / ".lake" / "build"
            if build.exists() and not any(
                (package / lib / root).is_dir() for lib in _BUILD_LIBS
            ):
                return None
            return package
        return None

    def exists(self, module: str) -> bool | None:
        """True or False when known; None when the answer is Lean's to give."""
        if not _MODULE_NAME.fullmatch(module):
            return None
        parts = module.split(".")
        if self._package_for(parts[0]) is None:
            return None
        olean = Path(*parts[:-1], f"{parts[-1]}.olean")
        source = Path(*parts[:-1], f"{parts[-1]}.lean")
        return any((d / olean).is_file() for d in self._olean_dirs) or any(
            (d / source).is_file() for d in self._source_dirs
        )

    def close_matches(
        self,
        module: str,
        n: int = 3,
        permitted: Callable[[str], bool] | None = None,
    ) -> list[str]:
        """Existing modules under the same root that `module` most likely meant.

        Spelling distance alone ranks `Data.Sum.Basic` above `Logic.Equiv.Basic`
        for `Data.Equiv.Basic`, so the usual ways a guessed path goes wrong are
        tried first. `permitted` drops modules the goal won't accept, which a
        suggestion would only send back to be refused.
        """
        parts = module.split(".")
        package = self._package_for(parts[0])
        if package is None or len(parts) < 2:
            return []
        names = _modules_under(package, parts[0])
        known = set(names)
        # A directory imported as a module means its `Basic` or `Defs`; a
        # submodule of a file that has none means that file.
        picks = [f"{module}.{leaf}" for leaf in ("Basic", "Defs")]
        picks.append(".".join(parts[:-1]))
        picks = [name for name in picks if name in known]
        # The same file under another directory, as mathlib3-era paths are.
        if len(parts) > 2:
            tail = "." + ".".join(parts[-2:])
            picks += _nearest(module, [name for name in names if name.endswith(tail)])
        # Below the deepest directory that exists, siblings named like the
        # first part that doesn't (`Fibered` -> `FiberedCategory`).
        depth = len(parts) - 1
        while depth > 1 and not package.joinpath(*parts[:depth]).is_dir():
            depth -= 1
        stem = ".".join(parts[:depth]) + "." + parts[depth][:5]
        picks += _nearest(module, [name for name in names if name.startswith(stem)])
        picks += difflib.get_close_matches(module, names, n=4 * n, cutoff=0.6)
        picks = [name for name in picks if permitted is None or permitted(name)]
        return list(dict.fromkeys(picks))[:n]


def _nearest(module: str, names: list[str]) -> list[str]:
    """`names`, nearest to `module` in spelling first."""
    return sorted(
        names, key=lambda name: -difflib.SequenceMatcher(None, module, name).ratio()
    )


@functools.lru_cache(maxsize=8)
def _modules_under(package: Path, root: str) -> tuple[str, ...]:
    """Every module whose source is under `package/root`, by name.

    The root module itself (`Mathlib`) is left out: it imports everything, and
    suggested to an agent it costs more than the verifier's whole timeout.
    """
    return tuple(
        sorted(
            ".".join(path.relative_to(package).with_suffix("").parts)
            for path in (package / root).rglob("*.lean")
        )
    )


def missing_import_error(
    code: str,
    project_dir: Path,
    permitted: Callable[[str], bool] | None = None,
) -> str | None:
    """Why `code` can't compile in `project_dir`: an import that doesn't exist.

    None when every import exists or can't be judged (see `ModuleResolver`).
    `permitted` limits the suggested replacements to modules the goal allows.
    """
    modules = imported_modules(code)
    resolver = ModuleResolver.for_project(project_dir) if modules else None
    if resolver is None:
        return None
    lines = []
    for module in modules:
        if resolver.exists(module) is not False:
            continue
        line = (
            f"Unknown module: `{module}` does not exist at this project's "
            f"pinned `{module.split('.')[0]}` (no source file and no .olean), "
            "so Lean would stop at this import."
        )
        nearest = resolver.close_matches(module, permitted=permitted)
        if nearest:
            line += " Closest existing modules: " + ", ".join(
                f"`{name}`" for name in nearest
            )
            line += "."
        lines.append(line)
    if not lines:
        return None
    lines.append("Do not guess module paths; import only modules you know exist.")
    return "\n".join(lines)


#: Mathlib's category notation that only `open CategoryTheory` brings into
#: scope. `⟶` is not one: Mathlib declares it globally, for `Quiver.Hom`.
_SCOPED_CATEGORY_NOTATION = ("⥤", "≫", "𝟙")

#: An `open` or `namespace` that names `CategoryTheory` (`open scoped`,
#: `open A CategoryTheory`, `open CategoryTheory in`, the name on the next
#: line). Over-matching costs only a hint not given.
_OPENS_CATEGORY_THEORY = re.compile(
    r"\b(?:open|namespace)\b(?:[^\S\n]*\n)?[^\n]*\bCategoryTheory\b"
)

_NOTATION_COMMAND = re.compile(r"\b(?:notation|infixl|infixr|infix|prefix|postfix)\b")


def _notation_symbols(code: str) -> set[str]:
    """Symbols `code` declares as notation itself (the quoted strings on those lines)."""
    symbols: set[str] = set()
    for line in code.split("\n"):
        if _NOTATION_COMMAND.search(line):
            symbols.update(s.strip() for s in re.findall(r'"([^"]*)"', line))
    return symbols


def scoped_notation_hint(
    code: str,
    *,
    foundation_source: str = "",
    category_theory_importable: bool = True,
) -> str | None:
    """A line naming the missing `open CategoryTheory`, or None.

    Only for notation the code uses and nothing in reach declares: not the
    code itself, and not the foundation when the code imports it (the shipped
    seed binds its own `≫` and `𝟙`). Never when the goal forbids Mathlib's
    category theory, where `open CategoryTheory` would name nothing.

    Args:
        code: The candidate, as submitted.
        foundation_source: The foundation's Lean source (seed and entries).
        category_theory_importable: Whether the goal lets the code import it.
    """
    if not category_theory_importable:
        return None
    bare = strip_comments(code)
    if _OPENS_CATEGORY_THEORY.search(bare):
        return None
    declared = _notation_symbols(bare)
    if FOUNDATION_NAMESPACE in imported_modules(code):
        declared |= _notation_symbols(strip_comments(foundation_source))
    used = [s for s in _SCOPED_CATEGORY_NOTATION if s in bare and s not in declared]
    if not used:
        return None
    names = ", ".join(f"`{s}`" for s in used)
    return (
        f"Hint: {names} {'is' if len(used) == 1 else 'are'} Mathlib notation "
        "scoped to the `CategoryTheory` namespace, which this code never opens "
        "(importing a module does not open it): add `open CategoryTheory` "
        "below the imports."
    )
