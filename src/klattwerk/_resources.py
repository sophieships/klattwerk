"""Runtime resources shared by source checkouts and installed wheels."""

from pathlib import Path


def locate_resource_dir(relative_path: str) -> Path:
    """Locate a repository resource copied into the package by wheel force-include."""
    package = Path(__file__).resolve().parent
    packaged = package / relative_path
    if packaged.is_dir():
        return packaged
    return package.parents[1] / relative_path
