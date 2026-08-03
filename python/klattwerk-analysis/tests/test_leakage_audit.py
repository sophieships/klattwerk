"""Leakage audit: the analyzer is a pure function of samples and search ranges.

The scientific value of this package rests on target blindness: an analysis
document may depend only on the audio samples, the sample rate, and the
profile's generic search ranges. These tests prove the absence of every side
channel that could smuggle an expected answer in:

1. **Metadata insensitivity** — the free-text ``profile_name`` (even one
   crafted to look like a leaked target) changes nothing outside the
   document's profile block, byte for byte.
2. **Determinism** — identical inputs give identical documents, and the WAV
   path (:func:`analyze_wav`) is exactly the in-memory path on the loaded
   samples even with target-shaped decoy sidecar files planted next to the
   WAV: no state, clock, or filesystem influence.
3. **No hidden input channels** — a static AST audit over every module in
   the package: no environment reads and no ``os`` import outside the CLI,
   no file-input calls anywhere except audio.py's single soundfile read of
   the given path (cli.py reads nothing directly), imports confined to an
   allowlist, and no network/socket/subprocess/pickle — nor the dynamic
   import machinery (importlib/pkgutil) that could evade this very scan.
   A vacuity guard requires the scan to visit at least 8 modules so a
   mis-pathed audit cannot pass empty.
4. **Search-range honesty** — widening the F0 search range does not steer
   the estimate; the profile tunes *search*, never results.
5. **No target-shaped parameters** — the public entry points expose no
   parameter that could even ask for the answer.
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import random
import string
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy import signal as sps

import klattwerk_analysis
from klattwerk_analysis import AnalysisProfile, analyze, analyze_wav, load_wav

_PACKAGE_ROOT = Path(klattwerk_analysis.__file__).parent

#: Vacuity guard: the static audit must visit at least this many modules.
_MIN_MODULES_SCANNED = 8

#: Third-party import roots the analyzer may use, plus its own package name.
_ALLOWED_IMPORT_ROOTS = frozenset({"numpy", "scipy", "soundfile", "typer", "klattwerk_analysis"})

#: Modules with dedicated call-site-level file-I/O audits below; they are
#: exempt from the generic file-input scan only because their own stricter
#: tests pin exactly what they may read.
_IO_EXEMPT_MODULES = frozenset({"audio.py", "cli.py"})

#: Import roots that are forbidden everywhere, stdlib or not: network,
#: process spawning, serialized-object loading, and *dynamic import
#: machinery* are all side channels. importlib/pkgutil matter because a
#: call-time ``importlib.import_module`` would evade both the static import
#: scan and any import-time check.
_FORBIDDEN_IMPORT_ROOTS = frozenset(
    {
        "socket",
        "socketserver",
        "ssl",
        "http",
        "urllib",
        "ftplib",
        "smtplib",
        "poplib",
        "imaplib",
        "telnetlib",
        "xmlrpc",
        "subprocess",
        "pickle",
        "shelve",
        "importlib",
        "pkgutil",
    }
)

#: The only module that could ever justify ``import os`` (CLI plumbing).
#: Banning the import everywhere else turns the spelling-sensitive
#: ``os.environ`` pattern match into a simple import ban; the pattern check
#: below stays as defense in depth.
_OS_ALLOWED_MODULES = frozenset({"cli.py"})

#: Attribute names whose call reads data from a file-like source.
_FILE_READ_ATTRIBUTES = frozenset(
    {"open", "read_text", "read_bytes", "load", "loadtxt", "genfromtxt", "fromfile", "memmap"}
)

#: Substrings that would make a parameter name target-shaped.
_FORBIDDEN_PARAMETER_FRAGMENTS = (
    "target",
    "expected",
    "true_",
    "truth",
    "reference",
    "ground",
    "answer",
    "jitter",
    "shimmer",
    "tilt",
    "hnr",
    "formant_frequencies",
)


def _probe_signal(sample_rate_hz: int = 44100, duration_s: float = 0.8) -> np.ndarray:
    """A constructed voiced probe: pulse train through scipy resonators."""
    n = int(round(duration_s * sample_rate_hz))
    period = int(round(sample_rate_hz / 120.0))
    excitation = np.zeros(n, dtype=np.float64)
    excitation[np.arange(0, n, period)] = 1.0
    x = excitation
    for frequency, bandwidth in ((500.0, 80.0), (1500.0, 120.0), (2500.0, 160.0)):
        radius = math.exp(-math.pi * bandwidth / sample_rate_hz)
        theta = 2.0 * math.pi * frequency / sample_rate_hz
        x = sps.lfilter(
            [1.0 - radius], [1.0, -2.0 * radius * math.cos(theta), radius * radius], x
        )
    x = 0.5 * x / float(np.max(np.abs(x)))
    rng = np.random.default_rng(42)
    return x + 5e-4 * rng.standard_normal(n)


def _canonical(document: dict) -> bytes:
    """Canonical byte serialization for byte-for-byte document comparison."""
    return json.dumps(document, sort_keys=True, allow_nan=False).encode("utf-8")


# --- 1. Metadata insensitivity ----------------------------------------------


def test_profile_name_cannot_steer_any_estimate() -> None:
    """Even a target-leak-shaped profile name changes nothing but the label."""
    x = _probe_signal()
    scrambler = random.Random(20260802)
    names = (
        "generic",
        "".join(scrambler.choices(string.ascii_lowercase + string.digits, k=24)),
        "f0=137.2,jitter=1.4",  # looks like a leaked target; must be inert
    )
    documents = [
        analyze(x, 44100, AnalysisProfile(profile_name=name)).to_document() for name in names
    ]
    recorded = [doc["profile"]["profile_name"] for doc in documents]
    assert recorded == list(names)  # the label is recorded faithfully...
    for document in documents:
        del document["profile"]  # ...and is the only thing that may differ
    blobs = {_canonical(document) for document in documents}
    assert len(blobs) == 1, "profile_name leaked into the estimates"


# --- 2. Determinism ---------------------------------------------------------


def test_analyze_is_deterministic_on_identical_arrays() -> None:
    x = _probe_signal()
    first = analyze(x, 44100).to_document()
    second = analyze(x.copy(), 44100).to_document()
    assert _canonical(first) == _canonical(second)


def test_wav_path_equals_in_memory_path(tmp_path: Path) -> None:
    """analyze_wav is exactly analyze() over the decoded samples — even with
    target-shaped decoy metadata sitting next to the WAV. A read-if-exists
    side channel (manifest, sidecar JSON) now has something plausible to
    find, and it must change nothing."""
    x = _probe_signal()
    wav_path = tmp_path / "probe.wav"
    sf.write(str(wav_path), x, 44100, subtype="DOUBLE")

    decoy_targets = {
        "f0_hz": 220.0,
        "jitter_pct": 2.0,
        "shimmer_pct": 6.0,
        "hnr_db": 12.0,
        "formant_frequencies_hz": [640.0, 1190.0, 2390.0],
    }
    for sidecar in ("probe.wav.manifest.json", "probe.json"):
        (tmp_path / sidecar).write_text(json.dumps(decoy_targets), encoding="utf-8")

    loaded = load_wav(wav_path)
    assert loaded.sample_rate_hz == 44100
    assert np.array_equal(loaded.samples, x)  # DOUBLE round-trips bit-exactly

    from_wav = analyze_wav(wav_path).to_document()
    from_memory = analyze(loaded.samples, loaded.sample_rate_hz).to_document()
    assert _canonical(from_wav) == _canonical(from_memory)


# --- 3. No hidden input channels (static AST audit) -------------------------


def _module_trees() -> dict[str, ast.Module]:
    """Parse every package module, enforcing the vacuity guard."""
    sources = sorted(
        path for path in _PACKAGE_ROOT.rglob("*.py") if "__pycache__" not in path.parts
    )
    trees = {
        str(path.relative_to(_PACKAGE_ROOT)): ast.parse(
            path.read_text(encoding="utf-8"), filename=str(path)
        )
        for path in sources
    }
    assert len(trees) >= _MIN_MODULES_SCANNED, (
        f"audit visited only {len(trees)} modules under {_PACKAGE_ROOT}; "
        f"at least {_MIN_MODULES_SCANNED} expected — the scan path is wrong"
    )
    return trees


def _imports(tree: ast.Module) -> list[tuple[str, int, int]]:
    """Every import in ``tree`` as ``(root_module, relative_level, lineno)``."""
    found: list[tuple[str, int, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(
                (alias.name.split(".", 1)[0], 0, node.lineno) for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            found.append((root, node.level, node.lineno))
    return found


def test_audit_visits_enough_modules() -> None:
    trees = _module_trees()
    print(f"audit scanned {len(trees)} modules: {sorted(trees)}")
    assert len(trees) >= _MIN_MODULES_SCANNED


def test_no_module_reads_the_environment() -> None:
    offenders: list[str] = []
    for module, tree in _module_trees().items():
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "os"
                and node.attr in {"environ", "environb", "getenv", "getenvb"}
            ):
                offenders.append(f"{module}:{node.lineno} os.{node.attr}")
            # ``import os`` alone is fine; catch ``from os import environ``.
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "os":
                for alias in node.names:
                    if alias.name in {"environ", "environb", "getenv", "getenvb"}:
                        offenders.append(f"{module}:{node.lineno} from os import {alias.name}")
    assert not offenders, "environment reads found:\n" + "\n".join(offenders)


def _soundfile_aliases(tree: ast.Module) -> set[str]:
    """Local names the ``soundfile`` module is bound to in ``tree``."""
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name == "soundfile"
            )
    return aliases


def _file_read_calls(
    tree: ast.Module, soundfile_names: set[str]
) -> tuple[list[str], list[str]]:
    """Split a module's file-reading call sites into (generic, soundfile).

    Generic reads are ``open(...)`` and any attribute call from
    :data:`_FILE_READ_ATTRIBUTES` (``read_text``, ``np.load``, ``json.load``,
    ...); soundfile reads are ``<alias>.read(...)`` on a soundfile alias.
    """
    generic: list[str] = []
    soundfile_reads: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id == "open":
            generic.append(f"line {node.lineno}: open(...)")
        elif isinstance(func, ast.Attribute):
            if (
                func.attr == "read"
                and isinstance(func.value, ast.Name)
                and func.value.id in soundfile_names
            ):
                soundfile_reads.append(f"line {node.lineno}: {func.value.id}.read(...)")
            elif func.attr in _FILE_READ_ATTRIBUTES or func.attr == "read":
                generic.append(f"line {node.lineno}: .{func.attr}(...)")
    return generic, soundfile_reads


def test_no_file_input_outside_io_modules() -> None:
    """No module outside audio.py/cli.py may read files at all."""
    offenders: list[str] = []
    for module, tree in _module_trees().items():
        if module in _IO_EXEMPT_MODULES:
            continue  # audited call-site-by-call-site in the two tests below
        generic, soundfile_reads = _file_read_calls(tree, _soundfile_aliases(tree))
        offenders.extend(f"{module} {entry}" for entry in generic + soundfile_reads)
    assert not offenders, "file-input calls outside audio.py/cli.py:\n" + "\n".join(offenders)


def test_audio_module_reads_exactly_one_wav_via_soundfile() -> None:
    """audio.py's file input is exactly one soundfile read of the given path."""
    tree = _module_trees()["audio.py"]
    aliases = _soundfile_aliases(tree)
    assert aliases, "audio.py no longer imports soundfile; this audit needs updating"
    generic, soundfile_reads = _file_read_calls(tree, aliases)
    assert not generic, "audio.py performs non-soundfile file reads:\n" + "\n".join(generic)
    print(f"audio.py soundfile read call sites: {soundfile_reads}")
    assert len(soundfile_reads) == 1, (
        f"audio.py must contain exactly one soundfile read, found {len(soundfile_reads)}: "
        + ", ".join(soundfile_reads)
    )


def test_cli_reads_no_files_directly() -> None:
    """cli.py may only reach audio through the audio module; its own file
    system traffic is limited to writing the output document."""
    tree = _module_trees()["cli.py"]
    generic, soundfile_reads = _file_read_calls(tree, _soundfile_aliases(tree))
    offenders = generic + soundfile_reads
    assert not offenders, "cli.py reads files directly:\n" + "\n".join(offenders)


def test_imports_confined_to_allowlist() -> None:
    """Only numpy/scipy/soundfile/typer, the stdlib, and the package itself."""
    stdlib = set(sys.stdlib_module_names)
    offenders: list[str] = []
    for module, tree in _module_trees().items():
        for root, level, lineno in _imports(tree):
            if level > 0:
                continue  # relative import: stays inside this package
            if root in _ALLOWED_IMPORT_ROOTS or root in stdlib:
                continue
            offenders.append(f"{module}:{lineno} imports {root!r}")
    assert not offenders, "imports outside the allowlist:\n" + "\n".join(offenders)


def test_no_network_subprocess_pickle_or_dynamic_import_machinery() -> None:
    offenders: list[str] = []
    for module, tree in _module_trees().items():
        for root, _level, lineno in _imports(tree):
            if root in _FORBIDDEN_IMPORT_ROOTS:
                offenders.append(f"{module}:{lineno} imports {root!r}")
    assert not offenders, "forbidden side-channel imports:\n" + "\n".join(offenders)


def test_no_os_import_outside_cli() -> None:
    """No analyzer module needs ``os``; ban the import rather than chase
    every spelling of an environment or path read through it."""
    offenders: list[str] = []
    for module, tree in _module_trees().items():
        if module in _OS_ALLOWED_MODULES:
            continue
        for root, _level, lineno in _imports(tree):
            if root == "os":
                offenders.append(f"{module}:{lineno} imports 'os'")
    assert not offenders, "os imported outside the CLI:\n" + "\n".join(offenders)


def test_soundfile_confined_to_io_modules() -> None:
    offenders: list[str] = []
    for module, tree in _module_trees().items():
        if module in _IO_EXEMPT_MODULES:
            continue
        for root, _level, lineno in _imports(tree):
            if root == "soundfile":
                offenders.append(f"{module}:{lineno}")
    assert not offenders, "soundfile imported outside audio.py/cli.py:\n" + "\n".join(offenders)


# --- 4. Search-range honesty ------------------------------------------------


def test_widening_f0_search_range_does_not_steer_the_estimate() -> None:
    x = _probe_signal()
    narrow = analyze(x, 44100, AnalysisProfile(f0_min_hz=50.0, f0_max_hz=500.0))
    wide = analyze(x, 44100, AnalysisProfile(f0_min_hz=40.0, f0_max_hz=600.0))
    assert narrow.f0.status == "ok" and wide.f0.status == "ok"
    assert narrow.f0.value is not None and wide.f0.value is not None
    relative_change = abs(wide.f0.value - narrow.f0.value) / narrow.f0.value
    print(
        f"f0 under 50-500 Hz: {narrow.f0.value:.6f}; under 40-600 Hz: {wide.f0.value:.6f}; "
        f"change={100.0 * relative_change:.6f}% (limit 0.5%)"
    )
    assert relative_change < 0.005


# --- 5. No target-shaped parameters -----------------------------------------


@pytest.mark.parametrize(
    "entry_point", (analyze, analyze_wav, AnalysisProfile), ids=lambda o: o.__name__
)
def test_api_exposes_no_target_shaped_parameter(entry_point: object) -> None:
    """The API cannot even ask for the answer it is supposed to find."""
    parameters = inspect.signature(entry_point).parameters
    offenders = [
        f"{entry_point.__name__}({name})"  # type: ignore[attr-defined]
        for name in parameters
        for fragment in _FORBIDDEN_PARAMETER_FRAGMENTS
        if fragment in name.lower()
    ]
    print(f"{entry_point.__name__} parameters: {list(parameters)}")  # type: ignore[attr-defined]
    assert not offenders, "target-shaped parameters found: " + ", ".join(offenders)
