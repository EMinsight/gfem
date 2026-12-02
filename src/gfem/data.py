"""Fetch the meshes, tables and helper modules the documentation pages use.

The recipes and tutorials read small files (a mesh, a measured table, a section
builder) that live in the gfem repository. `fetch` puts one of them in a
directory by name, so a page, a downloaded script or a notebook runs on its own.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import shutil
import tempfile
import urllib.error
import urllib.request
import warnings

__all__ = ["fetch"]

_HOST = "https://raw.githubusercontent.com/benvial/gfem"
_TUTORIALS = "docs/tutorials"
_RECIPES = "docs/recipes"

#: Every file a documentation page may fetch: its name -> its path in the repository.
_FILES: dict[str, str] = {
    **{
        name: f"{_TUTORIALS}/data/{name}"
        for name in (
            "antenna_box.msh",
            "bend2d.msh",
            "bend2d_7um.msh",
            "bend3d.json",
            "bend3d.npz",
            "bend3d_arc.json",
            "bend3d_arc.npz",
            "cpw.msh",
            "gold_mcpeak2015.csv",
            "grating.msh",
            "heater3d.json",
            "heater3d.npz",
            "heater_straight.msh",
            "heater_w2.msh",
            "heater_w7p5.msh",
            "line.msh",
            "line2d.msh",
            "meta_atom.json",
            "meta_atom.npz",
            "metagrating.msh",
            "metagrating_fine.msh",
            "metalens_cell.msh",
            "metalens_supercell.msh",
            "nanosphere.msh",
            "pml_line.msh",
            "rods.msh",
            "rods_fine.msh",
            "sheet_line.msh",
            "sphere.msh",
            "transmon.msh",
            "transmon_coarse.msh",
            "wr90_guide.msh",
        )
    },
    **{
        name: f"{_TUTORIALS}/{name}"
        for name in ("aom_section.py", "tfln_section.py", "transducer_section.py")
    },
    **{
        name: f"{_RECIPES}/{name}"
        for name in (
            "grating_cell.py",
            "kerr_ring.py",
            "mmi_blocks.py",
            "plate_section.py",
            "pn_rib_section.py",
            "resonator_meshes.py",
            "ridge_section.py",
            "slab_pair_section.py",
            "strip_section.py",
            "taper_blocks.py",
            "wire_section.py",
        )
    },
}


def _checkout(repo_path: str) -> pathlib.Path | None:
    """The file in the source tree gfem runs from, or None outside a checkout."""
    candidate = pathlib.Path(__file__).resolve().parents[2] / repo_path
    return candidate if candidate.is_file() else None


def _download(ref: str, repo_path: str) -> bytes:
    with urllib.request.urlopen(f"{_HOST}/{ref}/{repo_path}", timeout=60) as response:  # noqa: S310
        return response.read()


def _write(content: bytes | pathlib.Path, target: pathlib.Path) -> None:
    """Write ``content`` to ``target`` through a temporary file and a rename."""
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=target.name + ".")
    try:
        with os.fdopen(handle, "wb") as file:
            if isinstance(content, bytes):
                file.write(content)
            else:
                with content.open("rb") as source:
                    shutil.copyfileobj(source, file)
        pathlib.Path(temporary).replace(target)
    except BaseException:
        with contextlib.suppress(OSError):
            pathlib.Path(temporary).unlink()
        raise


def fetch(name: str, directory: str | os.PathLike = ".") -> pathlib.Path:
    """Put the documentation file ``name`` in ``directory`` and return its path.

    A file already in ``directory`` is returned untouched: delete it to fetch it
    again. When gfem runs from a source checkout the file is copied from the
    checkout. Otherwise it is downloaded from the repository at the tag equal to
    ``gfem.__version__``; a file that tag does not have (a file newer than the
    installed release) comes from ``main`` with a `UserWarning`, and a
    development version (its string contains ``dev`` or ``+``) reads ``main``
    directly. The file is written through a temporary file and a rename, so an
    interrupted download leaves no half file.

    Args:
        name: A bare file name used by the documentation: a mesh
            (``"line.msh"``), a measured table (``"gold_mcpeak2015.csv"``) or a
            helper module (``"strip_section.py"``).
        directory: Where the file goes, created if missing. The current
            directory by default.

    Returns:
        ``directory / name``.

    Raises:
        ValueError: ``name`` is not one of the documentation's files; the
            message lists them.
    """
    if name not in _FILES:
        known = ", ".join(sorted(_FILES))
        raise ValueError(f"unknown documentation file {name!r}; known files: {known}")
    target = pathlib.Path(directory) / name
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    repo_path = _FILES[name]
    local = _checkout(repo_path)
    if local is not None:
        _write(local, target)
        return target
    import gfem  # the package imports this module, so not at module level

    release = gfem.__version__
    if "dev" in release or "+" in release:
        _write(_download("main", repo_path), target)
        return target
    try:
        content = _download(release, repo_path)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        warnings.warn(
            f"{name!r} is not in the repository at tag {release}; "
            "downloaded from the main branch instead",
            UserWarning,
            stacklevel=2,
        )
        content = _download("main", repo_path)
    _write(content, target)
    return target
