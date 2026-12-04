"""The off-screen render probe: it reports failure instead of crashing the test run."""

import os
import sys

import offscreen


def test_a_missing_interpreter_gives_false_and_a_reason():
    ok, reason = offscreen.probe(["/nonexistent/python-for-gfem-tests"])
    assert ok is False
    assert reason


def test_a_crashing_child_gives_false_and_a_reason_not_a_crash_here():
    # SIGSEGV in the child, as VTK does when no OpenGL backend loads; this
    # process must survive and report the exit code.
    crash = "import os, signal; os.kill(os.getpid(), signal.SIGSEGV)"
    ok, reason = offscreen.probe([sys.executable, "-c", crash])
    assert ok is False
    assert "probe exit" in reason


def test_a_child_that_prints_nothing_is_not_a_render():
    ok, reason = offscreen.probe([sys.executable, "-c", "pass"])
    assert ok is False
    assert reason


def test_a_hung_child_times_out():
    ok, reason = offscreen.probe(
        [sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.5
    )
    assert ok is False
    assert "timed out" in reason


def test_the_real_probe_is_cached_and_well_formed(offscreen_probe_result):
    ok, reason = offscreen_probe_result
    assert isinstance(ok, bool)
    assert (reason == "") is ok
    assert offscreen.can_render() is offscreen.can_render()


def test_the_probe_is_cached_per_window_class(monkeypatch):
    # VTK_DEFAULT_OPENGL_WINDOW picks the window class an in-process render
    # gets: a change of it must probe again, a repeat must not.
    asked = []

    def fake_probe():
        asked.append(os.environ.get("VTK_DEFAULT_OPENGL_WINDOW"))
        return False, "fake"

    monkeypatch.setattr(offscreen, "probe", fake_probe)
    for window in ("gfem-test-window-a", "gfem-test-window-a", "gfem-test-window-b"):
        monkeypatch.setenv("VTK_DEFAULT_OPENGL_WINDOW", window)
        assert offscreen.can_render() == (False, "fake")
    assert asked == ["gfem-test-window-a", "gfem-test-window-b"]
