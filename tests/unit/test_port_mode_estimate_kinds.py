r"""The port mode estimate runs on every kind of section a wave port admits.

Silicon strip guide at 2 cells per mm with wave ports de-embedded by 1 mm:
each case changes one thing about the section (a dispersive permittivity law
in the strip, an anisotropic strip, order 3, the second mode of a port
surface shared with the first) and asserts that the S estimate runs and that
the port's :math:`\eta_\gamma` and the entry's port term are finite and
positive. The effectivity of the estimate is not claimed here.
"""

import numpy as np
import pytest
import refinement_cases as rc

import gfem
from gfem._engine import estimate as est

OFFSET = 1e-3
LORENTZ = gfem.PermittivityLaw(
    eps_inf=11.0,
    terms=[
        gfem.Lorentz(delta_eps=0.7, resonance_frequency=900e9, damping=1e9),
    ],
)


def _model(strip, ports=None, *, directory):
    base = rc.silicon_strip_model(directory, 2, (OFFSET, OFFSET))
    return gfem.Model(
        base.mesh,
        materials={"air": gfem.Material(), "strip": strip},
        boundaries=base.boundaries,
        ports=ports or base.ports,
    )


def _shared_mode_ports():
    # mode 1 and mode 2 share the port-1 surface; port 2 keeps mode 1
    return [
        gfem.WavePort("p1", "port1", offset=OFFSET),
        gfem.WavePort("p1b", "port1", mode=2, offset=OFFSET),
        gfem.WavePort("p2", "port2", offset=OFFSET),
    ]


CASES = {
    "law": (lambda: gfem.Material(eps_r=LORENTZ), None, 2, ("p2", "p1")),
    "anisotropic": (
        lambda: gfem.Material(eps_r=(11.7, 11.7, 9.0)),
        None,
        2,
        ("p2", "p1"),
    ),
    "order3": (lambda: gfem.Material(eps_r=11.7), None, 3, ("p2", "p1")),
    "second mode": (
        lambda: gfem.Material(eps_r=11.7),
        _shared_mode_ports,
        2,
        ("p2", "p1b"),
    ),
}


@pytest.mark.parametrize("case", list(CASES))
def test_the_s_estimate_runs_with_a_finite_positive_port_term(case, tmp_path):
    strip, ports, order, entry = CASES[case]
    model = _model(strip(), ports() if ports else None, directory=tmp_path)
    result = gfem.solve(
        model,
        gfem.Driven([rc.SILICON_STRIP_FREQUENCY], keep_fields=True),
        options=gfem.SolverOptions(order=order, linear_solver="direct"),
    )
    cache = est.RecoveryCache()
    pair = est._s_pair(
        model,
        result,
        float(result.s.frequency[0]),
        entry,
        adjoints={},
        cache=cache,
    )
    assert np.isfinite(pair.port)
    assert pair.port > 0
    assert pair.shares
    for share in pair.shares:
        assert np.isfinite(share.eta)
        assert share.eta > 0
        assert share.weights.shape == (len(model.mesh.tetrahedra),)
    estimate = gfem.error_estimate(result, gfem.QuantityEstimator(s=entry), model=model)
    values = np.asarray(estimate.values)
    assert np.all(np.isfinite(values))
    assert np.all(values > 0)
