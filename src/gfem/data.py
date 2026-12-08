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
import urllib.error
import urllib.request
import uuid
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
            "bandpass3d.json",
            "bandpass3d.npz",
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
    """The file in the source tree gfem runs from, or None outside a checkout.

    The tree is a checkout only when this module sits in ``<root>/src/`` and
    ``<root>`` has a ``pyproject.toml``: an installed copy in ``site-packages``
    can have a stray ``docs`` folder two levels up, which is not the repository.
    """
    return _checkout_in(pathlib.Path(__file__).resolve(), repo_path)


def _checkout_in(module: pathlib.Path, repo_path: str) -> pathlib.Path | None:
    """`_checkout` for a module file path ``module`` (split out to test layouts)."""
    parents = module.parents
    if len(parents) < 3 or parents[1].name != "src":
        return None
    root = parents[2]
    if not (root / "pyproject.toml").is_file():
        return None
    candidate = root / repo_path
    return candidate if candidate.is_file() else None


def _download(
    ref: str,
    repo_path: str,
    *,
    name: str,
    directory: pathlib.Path,
    fall_back: bool = False,
) -> bytes:
    """The file's bytes at ``ref``.

    An HTTP 404 propagates as it is when ``fall_back`` is true (the caller tries
    another ref); every other failure is an `OSError` that says which file, which
    URL and where to put the file by hand.
    """
    url = f"{_HOST}/{ref}/{repo_path}"
    try:
        with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310
            return response.read()
    except urllib.error.HTTPError as error:
        if error.code == 404 and fall_back:
            raise
        reason = f"HTTP {error.code}"
        failure = error
    except urllib.error.URLError as error:
        reason = str(error.reason)
        failure = error
    raise OSError(
        f"could not download {name!r} from {url} ({reason}); "
        f"put it in {directory} by hand"
    ) from failure


def _write(content: bytes | pathlib.Path, target: pathlib.Path) -> None:
    """Write ``content`` to ``target`` through a temporary file and a rename.

    The temporary file is a uniquely named sibling opened for exclusive creation,
    so the file it becomes has the permissions the process umask gives.
    """
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.part")
    try:
        with temporary.open("xb") as file:
            if isinstance(content, bytes):
                file.write(content)
            else:
                with content.open("rb") as source:
                    shutil.copyfileobj(source, file)
        temporary.replace(target)
    except BaseException:
        with contextlib.suppress(OSError):
            temporary.unlink()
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
        OSError: The download failed (no network, an HTTP error other than a
            404 on the release tag); the message names the file and the URL and
            says to put the file in ``directory`` by hand.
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
        content = _download("main", repo_path, name=name, directory=target.parent)
        _write(content, target)
        return target
    try:
        content = _download(
            release, repo_path, name=name, directory=target.parent, fall_back=True
        )
    except urllib.error.HTTPError:
        warnings.warn(
            f"{name!r} is not in the repository at tag {release}; "
            "downloaded from the main branch instead",
            UserWarning,
            stacklevel=2,
        )
        content = _download("main", repo_path, name=name, directory=target.parent)
    _write(content, target)
    return target
