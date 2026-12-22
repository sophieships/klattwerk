"""Install the wheel set, compare renderer bytes with source, and probe every CLI.

The NumPy-only ``klattwerk-lite`` wheel is expected in ``DIST_DIR/lite`` (``make lite-wheel``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path


def assert_licence_files(dist_dir: Path) -> None:
    """Require every wheel and source archive to carry the MIT licence text."""
    artifacts = sorted((*dist_dir.resolve().glob("*.whl"), *dist_dir.resolve().glob("*.tar.gz")))
    if len(artifacts) != 4:
        raise RuntimeError(
            f"expected four workspace artifacts in {dist_dir}, found {len(artifacts)}"
        )
    for artifact in artifacts:
        if artifact.suffix == ".whl":
            with zipfile.ZipFile(artifact) as archive:
                names = archive.namelist()
                licence_names = [name for name in names if name.endswith("/LICENSE")]
                contents = [archive.read(name).decode("utf-8") for name in licence_names]
        else:
            with tarfile.open(artifact, "r:gz") as archive:
                members = [
                    member for member in archive.getmembers() if member.name.endswith("/LICENSE")
                ]
                contents = []
                for member in members:
                    extracted = archive.extractfile(member)
                    if extracted is not None:
                        contents.append(extracted.read().decode("utf-8"))
        if not any("MIT License" in content for content in contents):
            raise RuntimeError(f"{artifact.name} does not carry the MIT LICENSE text")


def assert_render_parity(python: Path, environment: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    document = (repo / "fixtures/voices/v-close23-tilt-12db-44k1.yaml").read_text("utf-8")
    script = """
import hashlib
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, sys.argv[1])
import klattwerk
from klattwerk.model.constants import SUPPORTED_OVERSAMPLE_FACTORS
from klattwerk.model.render import render_voice
from klattwerk.model.resample import design_decimator
from klattwerk.spec.loader import load_voice_spec

assert Path(klattwerk.__file__).is_relative_to(sys.argv[1])
document = yaml.safe_load(sys.stdin)
document["render"]["duration_s"] = 0.1
hashes = []
for factor in SUPPORTED_OVERSAMPLE_FACTORS:
    document["render"]["source_oversample_factor"] = factor
    result = render_voice(load_voice_spec(json.dumps(document)))
    hashes.append([
        factor,
        design_decimator(factor).sha256,
        hashlib.sha256(result.waveform.astype("<f8").tobytes()).hexdigest(),
    ])
print(json.dumps(hashes))
"""
    source, installed = (
        subprocess.run(
            [str(python), "-I", "-c", script, str(root)],
            input=document,
            text=True,
            capture_output=True,
            cwd=environment.parent,
            check=True,
        ).stdout
        for root in (repo / "src", environment)
    )
    assert source == installed, f"render hash mismatch:\nsource={source}\ninstalled={installed}"


LITE_MODULES = [
    f"klattwerk/{name}.py"
    for name in ("__init__", "filters", "params", "presets", "source", "synth", "util")
]


def assert_lite_wheel(lite_dir: Path) -> None:
    """Install the lite wheel beside NumPy alone and compare its WAV with the source tree's."""
    wheels = sorted(lite_dir.resolve().glob("klattwerk_lite-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"expected one klattwerk-lite wheel in {lite_dir}, found {len(wheels)}")
    with zipfile.ZipFile(wheels[0]) as archive:
        modules = sorted(name for name in archive.namelist() if name.startswith("klattwerk/"))
        metadata = next(
            archive.read(name).decode("utf-8")
            for name in archive.namelist()
            if name.endswith(".dist-info/METADATA")
        )
    if modules != LITE_MODULES:
        raise RuntimeError(f"klattwerk-lite holds {modules}, expected {LITE_MODULES}")
    requires = [line for line in metadata.splitlines() if line.startswith("Requires-Dist:")]
    if requires != ["Requires-Dist: numpy>=1.26"] or "MIT License" not in metadata:
        raise RuntimeError(f"klattwerk-lite metadata is wrong: {requires}")
    script = """
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import klattwerk

assert Path(klattwerk.__file__).is_relative_to(sys.argv[1])
config = klattwerk.SynthConfig()
track = klattwerk.vowel_track(klattwerk.PROFILES["masc"], "i", 0.3, ramp=0.04)
wav = klattwerk.render_wav_bytes(klattwerk.synthesize(track, config, seed=4), config.sample_rate)
print(klattwerk.__version__, hashlib.sha256(wav).hexdigest())
"""
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="klattwerk-lite-smoke-") as temp:
        environment = Path(temp) / "venv"
        subprocess.run(["uv", "venv", str(environment)], check=True)
        bin_dir = environment / ("Scripts" if os.name == "nt" else "bin")
        python = bin_dir / ("python.exe" if os.name == "nt" else "python")
        subprocess.run(
            ["uv", "pip", "install", "--python", str(python), str(wheels[0])], check=True
        )
        installed = subprocess.run(
            [
                str(python),
                "-I",
                "-c",
                "import importlib.metadata as m; "
                "print(sorted(d.metadata['Name'] for d in m.distributions()))",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if installed != "['klattwerk-lite', 'numpy']":
            raise RuntimeError(f"klattwerk-lite pulled in other distributions: {installed}")
        site = subprocess.run(
            [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        source, lite = (
            subprocess.run(
                [str(python), "-I", "-c", script, str(root)],
                capture_output=True,
                text=True,
                cwd=temp,
                check=True,
            ).stdout
            for root in (repo / "src", Path(site))
        )
    if source != lite:
        raise RuntimeError(f"klattwerk-lite render differs:\nsource={source}\nlite={lite}")


def run_smoke(dist_dir: Path) -> None:
    assert_lite_wheel(dist_dir / "lite")
    assert_licence_files(dist_dir)
    wheels = sorted(dist_dir.resolve().glob("*.whl"))
    if len(wheels) != 2:
        raise RuntimeError(f"expected two workspace wheels in {dist_dir}, found {len(wheels)}")
    core_wheel = next(wheel for wheel in wheels if wheel.name.startswith("klattwerk-0"))
    analysis_wheel = next(wheel for wheel in wheels if wheel.name.startswith("klattwerk_analysis-"))
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="klattwerk-package-smoke-") as temp:
        environment = Path(temp) / "venv"
        subprocess.run(["uv", "venv", str(environment)], check=True)
        bin_dir = environment / ("Scripts" if os.name == "nt" else "bin")
        python = bin_dir / ("python.exe" if os.name == "nt" else "python")
        subprocess.run(
            ["uv", "pip", "install", "--python", str(python), str(core_wheel)], check=True
        )
        assert_render_parity(python, environment)
        suffix = ".exe" if os.name == "nt" else ""
        subprocess.run(
            [
                str(python),
                "-c",
                "from klattwerk.presets import PROFILES, vowel_track; "
                "from klattwerk.synth import synthesize; "
                "assert synthesize(vowel_track(PROFILES['masc'], 'a', 0.02)).size > 0; "
                "import importlib.util as u; "
                "assert u.find_spec('fastapi') is None; "
                "assert u.find_spec('klattwerk_analysis') is None",
            ],
            check=True,
        )
        subprocess.run([str(bin_dir / f"klattwerk-render{suffix}"), "--help"], check=True)

        for command, arguments, expected_hint in (
            ("klattwerk", ["serve"], "klattwerk[lab]"),
            (
                "klattwerk-validate",
                ["profile", "mvp-voice-safe-v1"],
                "klattwerk[validate]",
            ),
        ):
            result = subprocess.run(
                [str(bin_dir / f"{command}{suffix}"), *arguments],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0 or expected_hint not in result.stderr:
                raise RuntimeError(
                    f"{command} did not fail with the expected optional-extra hint:\n"
                    f"stdout={result.stdout}\nstderr={result.stderr}"
                )

        constraints = Path(temp) / "constraints.txt"
        subprocess.run(
            [
                "uv",
                "export",
                "--locked",
                "--all-extras",
                "--no-emit-workspace",
                "--no-hashes",
                "--quiet",
                "--output-file",
                str(constraints),
            ],
            cwd=repo,
            check=True,
        )
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(python),
                "--constraints",
                str(constraints),
                f"{core_wheel}[lab,validate]",
                str(analysis_wheel),
                "httpx",
            ],
            check=True,
        )
        for command in ("klattwerk-render", "klattwerk-analyze", "klattwerk-validate"):
            subprocess.run([str(bin_dir / f"{command}{suffix}"), "--help"], check=True)
        assert_validation_case(bin_dir / f"klattwerk-validate{suffix}", Path(temp), repo)
        subprocess.run(
            [
                str(python),
                "-c",
                "from fastapi.testclient import TestClient; "
                "from klattwerk.web.app import create_app; "
                "assert TestClient(create_app()).get('/api/presets').status_code == 200",
            ],
            check=True,
        )


def assert_validation_case(command: Path, work_dir: Path, repo: Path) -> None:
    fixture = "v-a-minimal-constant-48k.yaml"
    shutil.copyfile(repo / "fixtures" / "voices" / fixture, work_dir / fixture)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    lock_hash = hashlib.sha256((repo / "uv.lock").read_bytes()).hexdigest()
    isolated_env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP"}
    }
    isolated_env.update(
        {
            "PYTHONNOUSERSITE": "1",
            "KLATTWERK_GIT_COMMIT": commit,
            "KLATTWERK_DEPENDENCY_LOCK_SHA256": lock_hash,
        }
    )
    subprocess.run(
        [str(command), "case", fixture, "--output", "case"],
        cwd=work_dir,
        env=isolated_env,
        check=True,
    )
    case = work_dir / "case"
    manifest_bytes = (case / "render.manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    report = json.loads((case / "validation.json").read_bytes())
    wav_hash = hashlib.sha256((case / "render.wav").read_bytes()).hexdigest()
    assert manifest["renderer"]["git_commit"] == commit
    assert manifest["environment"]["dependency_lock_sha256"] == lock_hash
    assert report["environment"]["dependency_lock_sha256"] == lock_hash
    assert manifest["hashes"]["wav_sha256"] == report["hashes"]["wav_sha256"] == wav_hash
    assert report["hashes"]["manifest_sha256"] == hashlib.sha256(manifest_bytes).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist_dir", type=Path)
    args = parser.parse_args()
    run_smoke(args.dist_dir)
    print(f"package smoke passed: {args.dist_dir}")


if __name__ == "__main__":
    main()
