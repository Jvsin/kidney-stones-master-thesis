"""Path helpers shared by the dataset tools and preprocessing scripts.

Manifests store paths relative to the directory of the manifest itself, always
with ``/`` separators, so they work on any machine and operating system.
Older manifests contain absolute Windows paths or ``\\`` separators; the
readers below accept both.
"""

import os
from pathlib import Path, PureWindowsPath


def source_nifti_files(dataset: Path) -> list[Path]:
    """Return source NIfTI files of the Chinese dataset: its root and ``part*/``.

    Derived data (``preprocessed_*``, ``debug_nifti``) lives in the same
    directory tree and must not be mistaken for source image/mask pairs.
    """
    return sorted(
        path
        for pattern in ("*.nii.gz", "part*/*.nii.gz")
        for path in Path(dataset).glob(pattern)
        if path.is_file()
    )


def portable_path(target: Path, base: Path) -> str:
    """POSIX path of ``target`` relative to ``base``; absolute if impossible."""
    try:
        return Path(os.path.relpath(Path(target).resolve(), Path(base).resolve())).as_posix()
    except ValueError:  # different Windows drives
        return Path(target).resolve().as_posix()


def resolve_manifest_path(base: Path, value: str) -> Path:
    """Resolve a path read from a manifest located in directory ``base``."""
    text = str(value)
    path = Path(text.replace("\\", "/"))
    if path.is_absolute() or PureWindowsPath(text).drive:
        return path
    return Path(base) / path
