"""Structural enforcement of the analyzer blindness boundary.

The scientific claim of this project is that a renderer defect cannot be validated
by a matching analyzer defect. That claim rests on the analyzer never seeing the
renderer: not its code, not its filter helpers, not its event schedules. These tests
make the boundary a build failure rather than a promise.

See ``specs/adr/ADR-001-language-split.md``.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import klattwerk_analysis

PACKAGE_ROOT = Path(klattwerk_analysis.__file__).parent

#: Distributions the analyzer may never reach, by top-level module name.
FORBIDDEN_ROOTS = frozenset({"klattwerk"})


def _analyzer_sources() -> list[Path]:
    sources = sorted(PACKAGE_ROOT.rglob("*.py"))
    assert sources, f"no analyzer sources found under {PACKAGE_ROOT}"
    return sources


def _imported_roots(tree: ast.AST) -> set[str]:
    """Return the top-level module name of every import in ``tree``."""
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".", 1)[0] for alias in node.names)
        # ``level > 0`` is a relative import and stays inside this package.
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".", 1)[0])
    return roots


def test_no_static_import_of_the_renderer() -> None:
    """No analyzer module names the renderer distribution in an import."""
    offenders: list[str] = []
    for source in _analyzer_sources():
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        for root in sorted(_imported_roots(tree) & FORBIDDEN_ROOTS):
            offenders.append(f"{source.relative_to(PACKAGE_ROOT)} imports {root!r}")
    assert not offenders, "analyzer independence violated:\n" + "\n".join(offenders)


def test_no_dynamic_import_of_the_renderer() -> None:
    """A static scan misses ``importlib``; importing every module catches the rest.

    Runs in a subprocess so that a renderer module already imported by another test
    in this session cannot mask a real violation.
    """
    program = """
import importlib, pkgutil, sys
import klattwerk_analysis

for info in pkgutil.walk_packages(
    klattwerk_analysis.__path__, prefix="klattwerk_analysis."
):
    importlib.import_module(info.name)

leaked = sorted(
    name for name in sys.modules
    if name == "klattwerk" or name.startswith("klattwerk.")
)
if leaked:
    raise SystemExit("renderer modules leaked into the analyzer: " + repr(leaked))
"""
    result = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_renderer_is_installed_so_the_check_is_meaningful() -> None:
    """Guard against a vacuous pass when the renderer simply is not importable."""
    result = subprocess.run(
        [sys.executable, "-c", "import klattwerk"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, (
        "the renderer is not importable in this environment, so the independence "
        "tests above would pass vacuously"
    )
