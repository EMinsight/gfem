"""Give back the memory a test left behind: gfem's kept solves and the freed heap."""

import ctypes
import ctypes.util
import gc
import sys


def _return_freed_heap() -> None:
    """Give the heap glibc keeps after frees back to the system (Linux only)."""
    if not sys.platform.startswith("linux"):
        return
    name = ctypes.util.find_library("c")
    trim = getattr(ctypes.CDLL(name), "malloc_trim", None) if name else None
    if trim is not None:
        trim(0)


def release() -> None:
    """Drop what gfem keeps between solves, collect cycles, trim the heap.

    By default gfem keeps factorizations and discretizations between solves, up
    to half of the process's memory, and glibc keeps freed heap pages for reuse:
    in a process that runs many tests, both would stay under every later test.
    """
    solve = sys.modules.get("gfem.solve")
    if solve is not None:
        solve.release_memory()
    gc.collect()
    _return_freed_heap()
