"""Install the built wheel set into a temporary environment and probe every CLI."""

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


def run_smoke(dist_dir: Path) -> None:
    assert_licence_files(dist_dir)
    wheels = sorted(dist_dir.resolve().glob("*.whl"))
    if len(wheels) != 2:
        raise RuntimeError(f"expected two workspace wheels in {dist_dir}, found {len(wheels)}")
    with tempfile.TemporaryDirectory(prefix="klattwerk-package-smoke-") as temp:
        environment = Path(temp) / "venv"
        subprocess.run(["uv", "venv", str(environment)], check=True)
        bin_dir = environment / ("Scripts" if os.name == "nt" else "bin")
        python = bin_dir / ("python.exe" if os.name == "nt" else "python")
        subprocess.run(
            ["uv", "pip", "install", "--python", str(python), *map(str, wheels)], check=True
        )
        suffix = ".exe" if os.name == "nt" else ""
        for command in ("klattwerk-render", "klattwerk-analyze", "klattwerk-validate"):
            subprocess.run([str(bin_dir / f"{command}{suffix}"), "--help"], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist_dir", type=Path)
    args = parser.parse_args()
    run_smoke(args.dist_dir)
    print(f"package smoke passed: {args.dist_dir}")


if __name__ == "__main__":
    main()
