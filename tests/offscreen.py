"""Is off-screen OpenGL rendering available here? Asked in a child process.

When no OpenGL backend loads, VTK segfaults on the first render, and neither
``pyvista.system_supports_plotting`` nor ``supports_open_gl`` notice (they never
draw). So the probe draws a tiny scene in a child interpreter: a crash there
is a clean ``False`` with a reason, never a dead test run.
"""

import functools
import os
import re
import subprocess
import sys

PROBE = (
    "import pyvista as pv\n"
    "p = pv.Plotter(off_screen=True, window_size=(32, 32))\n"
    "p.add_mesh(pv.Sphere(theta_resolution=8, phi_resolution=8))\n"
    "img = p.screenshot(return_img=True)\n"
    "p.close()\n"
    "print('render-ok', img.shape[0], int(img.std() > 0))\n"
)

# A cold `import pyvista` on a network file system can take tens of seconds;
# the probe itself takes about 2 s.
TIMEOUT = 60


def probe(
    command: list[str] | None = None, timeout: float = TIMEOUT
) -> tuple[bool, str]:
    """Run ``command`` (default: the render probe) and report ``(ok, reason)``."""
    command = command or [sys.executable, "-c", PROBE]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        return False, "off-screen render probe timed out"
    except OSError as err:
        return False, f"off-screen render probe could not start: {err}"
    if result.returncode == 0 and "render-ok 32 1" in result.stdout:
        return True, ""
    lines = result.stderr.strip().splitlines() or [""]
    tail = re.sub(r"\x1b\[[0-9;]*m", "", lines[-1])
    return (
        False,
        f"no off-screen OpenGL (probe exit {result.returncode}): {tail[-160:]}",
    )


def can_render() -> tuple[bool, str]:
    """The cached ``(ok, reason)`` of the render probe; ``reason`` is empty when ok.

    Cached per ``VTK_DEFAULT_OPENGL_WINDOW``: that variable picks VTK's window
    class, so an answer probed under one value says nothing of a render under
    another (an OSMesa window where only EGL is installed aborts the process).
    """
    return _can_render(os.environ.get("VTK_DEFAULT_OPENGL_WINDOW"))


@functools.cache
def _can_render(window: str | None) -> tuple[bool, str]:
    # ``window`` is only the cache key: the child inherits it from os.environ
    del window
    return probe()
