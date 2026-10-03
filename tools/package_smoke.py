"""Install the wheel set, compare renderer bytes with source, and probe every CLI."""

from __future__ import annotations

import argparse
import os
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path


def assert_licence_files(dist_dir: Path) -> None:
    """Require every wheel and source archive to carry the MIT licence text."""
    artifacts = sorted(
        (*dist_dir.resolve().glob("*.whl"), *dist_dir.resolve().glob("*.tar.gz"))
    )
    if len(artifacts) != 4:
        raise RuntimeError(f"expected four workspace artifacts in {dist_dir}, found {len(artifacts)}")
    for artifact in artifacts:
        if artifact.suffix == ".whl":
            with zipfile.ZipFile(artifact) as archive:
                names = archive.namelist()
                licence_names = [name for name in names if name.endswith("/LICENSE")]
                contents = [archive.read(name).decode("utf-8") for name in licence_names]
        else:
            with tarfile.open(artifact, "r:gz") as archive:
                members = [member for member in archive.getmembers() if member.name.endswith("/LICENSE")]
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
            input=document, text=True, capture_output=True, cwd=environment.parent, check=True,
        ).stdout
        for root in (repo / "src", environment)
    )
    assert source == installed, f"render hash mismatch:\nsource={source}\ninstalled={installed}"


def run_smoke(dist_dir: Path) -> None:
    assert_licence_files(dist_dir)
    wheels = sorted(dist_dir.resolve().glob("*.whl"))
    if len(wheels) != 2:
        raise RuntimeError(f"expected two workspace wheels in {dist_dir}, found {len(wheels)}")
    core_wheel = next(wheel for wheel in wheels if wheel.name.startswith("klattwerk-0"))
    analysis_wheel = next(
        wheel for wheel in wheels if wheel.name.startswith("klattwerk_analysis-")
    )
    with tempfile.TemporaryDirectory(prefix="klattwerk-package-smoke-") as temp:
        environment = Path(temp) / "venv"
        subprocess.run(["uv", "venv", str(environment)], check=True)
        bin_dir = environment / ("Scripts" if os.name == "nt" else "bin")
        python = bin_dir / ("python.exe" if os.name == "nt" else "python")
        subprocess.run(["uv", "pip", "install", "--python", str(python), str(core_wheel)], check=True)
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

        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(python),
                f"{core_wheel}[lab,validate]",
                str(analysis_wheel),
                "httpx",
            ],
            check=True,
        )
        for command in ("klattwerk-render", "klattwerk-analyze", "klattwerk-validate"):
            subprocess.run([str(bin_dir / f"{command}{suffix}"), "--help"], check=True)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist_dir", type=Path)
    args = parser.parse_args()
    run_smoke(args.dist_dir)
    print(f"package smoke passed: {args.dist_dir}")


if __name__ == "__main__":
    main()
