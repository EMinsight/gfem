"""The one-time hint when a large direct solve has no fast backend."""

import logging

import pytest
import scipy.sparse as sp

from gfem._linalg import direct, report
from gfem._linalg.direct import DirectHandle

N = 30


@pytest.fixture(autouse=True)
def no_fast_backend(monkeypatch):
    """Force the NGSolve fallback on every platform, with the hint armed."""
    monkeypatch.setattr(direct, "pardiso_inverse", lambda *_, **__: None)
    monkeypatch.setattr(direct, "rslab_inverse", lambda *_, **__: None)
    monkeypatch.setattr(report, "FAST_DIRECT_HINT_UNKNOWNS", N - 1)
    monkeypatch.setattr(report, "_FALLBACK_HINTED", False)


def _matrix(symmetric=True):
    # tridiagonal, diagonally dominant; a small upper entry breaks symmetry
    upper = -1.0 if symmetric else -0.5
    return sp.diags([-1.0, 4.0, upper], [-1, 0, 1], shape=(N, N), format="coo")


def _hints(caplog):
    return [r for r in caplog.records if r.name == "gfem.solver"]


def test_one_warning_for_two_handles(caplog):
    with caplog.at_level(logging.WARNING, logger="gfem.solver"):
        DirectHandle.from_scipy(_matrix())
        DirectHandle.from_scipy(_matrix())
    (record,) = _hints(caplog)
    assert record.levelno == logging.WARNING
    assert record.unknowns == N
    assert record.inverse == "sparsecholesky"
    assert record.extras == report.fast_direct_extras()
    assert f"{N:,} unknowns" in record.getMessage()
    assert "gfem[rslab]" in record.getMessage()


def test_silent_below_the_threshold(caplog, monkeypatch):
    monkeypatch.setattr(report, "FAST_DIRECT_HINT_UNKNOWNS", N)
    with caplog.at_level(logging.WARNING, logger="gfem.solver"):
        DirectHandle.from_scipy(_matrix())
    assert not _hints(caplog)


def test_silent_when_cholesky_is_asked_for(caplog, monkeypatch):
    held = DirectHandle.from_scipy(_matrix())._matrix  # the assembled matrix
    monkeypatch.setattr(report, "_FALLBACK_HINTED", False)  # re-arm the hint
    with caplog.at_level(logging.WARNING, logger="gfem.solver"):
        caplog.clear()
        DirectHandle(held, None, "hermitian", is_complex=False, cholesky=True)
    assert not _hints(caplog)


def test_general_matrix_hints_umfpack(caplog):
    with caplog.at_level(logging.WARNING, logger="gfem.solver"):
        DirectHandle.from_scipy(_matrix(symmetric=False), general=True)
    (record,) = _hints(caplog)
    assert record.inverse == "umfpack"
    assert "umfpack" in record.getMessage()


@pytest.mark.parametrize(
    ("system", "machine", "extras"),
    [
        ("Linux", "x86_64", ("mkl", "rslab")),
        ("Windows", "AMD64", ("mkl", "rslab")),
        ("Darwin", "arm64", ("rslab",)),
        ("Linux", "aarch64", ("rslab",)),
    ],
)
def test_fast_direct_extras(system, machine, extras):
    assert report.fast_direct_extras(system, machine) == extras
