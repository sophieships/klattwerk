"""Install the built wheel set into a temporary environment and probe every CLI."""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path


def run_smoke(dist_dir: Path) -> None:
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
