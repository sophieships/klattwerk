"""Structural boundaries the renderer distribution must keep.

Two rules are enforced here:

1. ``tests/independent/`` holds formulas re-derived from the literature and used as the
   comparison reference in analytic tests. If those helpers called production code, the
   analytic suite would compare the implementation against itself and prove nothing.
2. The conformance engine (``klattwerk.model``) must not reach back into the v0 lab
   prototype, so that the normative model has exactly one implementation.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INDEPENDENT_DIR = REPO_ROOT / "tests" / "independent"
MODEL_DIR = REPO_ROOT / "src" / "klattwerk" / "model"
VALIDATE_DIR = REPO_ROOT / "src" / "klattwerk" / "validate"
VALIDATE_TEST_DIR = REPO_ROOT / "tests" / "validate"

#: v0 lab prototype modules. The conformance engine may not import these.
LAB_MODULES = frozenset(
    {
        "klattwerk.analyze",
        "klattwerk.filters",
        "klattwerk.params",
        "klattwerk.presets",
        "klattwerk.source",
        "klattwerk.synth",
        "klattwerk.cli",
        "klattwerk.web",
    }
)


def _imported_names(source: Path) -> set[str]:
    """Return every absolute module name imported by ``source``."""
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module)
    return names


def test_independent_reference_formulas_do_not_call_production_code() -> None:
    """Test-only reference formulas must be derived, not delegated."""
    offenders: list[str] = []
    for source in sorted(INDEPENDENT_DIR.rglob("*.py")):
        for name in sorted(_imported_names(source)):
            if name == "klattwerk" or name.startswith("klattwerk."):
                offenders.append(f"{source.relative_to(REPO_ROOT)} imports {name!r}")
    assert not offenders, (
        "independent reference formulas must not call the code they verify:\n"
        + "\n".join(offenders)
    )


def test_conformance_engine_does_not_import_the_lab_prototype() -> None:
    """``klattwerk.model`` is the single normative implementation."""
    offenders: list[str] = []
    for source in sorted(MODEL_DIR.rglob("*.py")):
        for name in sorted(_imported_names(source)):
            root = ".".join(name.split(".")[:2])
            if root in LAB_MODULES:
                offenders.append(f"{source.relative_to(REPO_ROOT)} imports {name!r}")
    assert not offenders, (
        "the conformance engine must not depend on the v0 lab prototype:\n" + "\n".join(offenders)
    )


def test_renderer_suite_does_not_import_the_analyzer() -> None:
    """Renderer unit tests must not validate the renderer through the analyzer.

    Cross-validation — comparing analyzer estimates against renderer targets — belongs
    to the validation gate, which runs only after analysis has finished (charter §3.2).
    The analyzer sits in the validator's runtime dependency graph, so nothing but this
    test stops renderer code from quietly importing it. ``klattwerk.validate`` is the
    sole deliberate bridge and is excluded; it compares only after analysis completes.
    """
    offenders: list[str] = []
    scanned = 0
    for tree in (REPO_ROOT / "tests", REPO_ROOT / "src" / "klattwerk"):
        for source in sorted(tree.rglob("*.py")):
            if source.is_relative_to(VALIDATE_DIR) or source.is_relative_to(VALIDATE_TEST_DIR):
                continue
            scanned += 1
            for name in sorted(_imported_names(source)):
                if name == "klattwerk_analysis" or name.startswith("klattwerk_analysis."):
                    offenders.append(f"{source.relative_to(REPO_ROOT)} imports {name!r}")
    assert scanned >= 20, f"vacuity guard: only {scanned} files scanned"
    assert not offenders, (
        "the renderer suite must not reach into the analyzer distribution:\n"
        + "\n".join(offenders)
    )


def test_only_validator_bridges_to_analyzer_distribution() -> None:
    """The explicit Gate 5 package owns every renderer-side analyzer import."""
    bridge_modules = {
        source.relative_to(VALIDATE_DIR).as_posix()
        for source in VALIDATE_DIR.rglob("*.py")
        if any(
            name == "klattwerk_analysis" or name.startswith("klattwerk_analysis.")
            for name in _imported_names(source)
        )
    }
    assert bridge_modules == {
        "compare.py",
        "dynamic.py",
        "interaction.py",
        "profile.py",
        "report.py",
        "runner.py",
    }
