r"""Gradients through the law parameters of a single principal axis.

A law on one oblique principal axis enters the static (electrostatic) and the
eigenmode problems through the projector $a_k a_k^\mathsf{T}$, a 3 x 3 form
rather than a scalar one. The parameter of one axis is checked against
fourth-order finite differences of the whole solve, with the steps and
tolerances of `finite_differences`: a step of $10^{-2}$ on a permittivity of
a few keeps the truncation $h^4 J^{(5)} / 30$ below $10^{-8}$ relative (the
objectives vary on the scale of the permittivity itself, about 1 to 3), and
the round-off $1.5\,\delta / h$ with $\delta \approx 10^{-12}$ (the eigen
solver's backward-error bound, a ceiling; direct solves reach $10^{-15}$)
below $2 \cdot 10^{-10}$, both far below the gate `RTOL` $= 10^{-6}$.
"""

import dataclasses
import math

import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm
from finite_differences import assert_gradient_matches

import gfem

GHZ = 1e9
TWO_PI = 2 * math.pi


def _rotation(about_z, about_y):
    """Rows a_k of Rz(about_z) Ry(about_y): right-handed, all axes oblique."""
    cz, sz, cy, sy = np.cos(about_z), np.sin(about_z), np.cos(about_y), np.sin(about_y)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    return tuple(tuple(float(x) for x in row) for row in (rz @ ry).T)


AXES = _rotation(0.5, 0.6)


def _lorentz(eps_inf, delta_eps, resonance):
    return gfem.PermittivityLaw(
        eps_inf=eps_inf,
        terms=[
            gfem.Lorentz(
                delta_eps=delta_eps, resonance_frequency=resonance, damping=0.0
            )
        ],
    )


def test_the_electrostatic_gradient_reaches_each_axis_s_law_parameter(
    tmp_path_factory,
):
    path = tmp_path_factory.mktemp("plate") / "plate.msh"
    sm.write_msh22(
        path, sm.plate(4.0, 3.0, (("oxide", 0.5), ("nitride", 0.25)), (2, 2, 1))
    )
    plate = gfem.Mesh.from_gmsh(path, length_unit="mm")
    debye = gfem.PermittivityLaw(
        eps_inf=2.3, terms=[gfem.Debye(delta_eps=0.9, relaxation_frequency=3 * GHZ)]
    )
    problem = gfem.Electrostatic(terminals={"top": "top"}, ground="bottom")

    def capacitance(entries):
        model = gfem.Model(
            plate,
            materials={
                "oxide": gfem.Material(eps_r=3.9),
                "nitride": gfem.Material(eps_r=entries, axes=AXES),
            },
        )
        result = gfem.solve(
            model, problem, options=gfem.SolverOptions(linear_solver="direct")
        )
        return jnp.real(result.capacitance[0, 0])

    def of_strength(p):
        term = dataclasses.replace(debye.terms[0], delta_eps=p)
        return capacitance((2.0, dataclasses.replace(debye, terms=[term]), 8.0))

    def of_eps_inf(p):
        return capacitance((dataclasses.replace(debye, eps_inf=p), debye, 8.0))

    one = [np.ones(())]
    # the static permittivity of axis 1 is eps_inf + delta_eps = 3.2 and C moves
    # by a fraction of it: both parameters act on the scale of a few units
    assert_gradient_matches(of_strength, jnp.asarray(0.9), one, step=1e-2)
    assert_gradient_matches(of_eps_inf, jnp.asarray(2.3), one, step=1e-2)


@pytest.fixture(scope="module")
def line(tmp_path_factory):
    path = tmp_path_factory.mktemp("line") / "line.msh"
    sm.write_msh22(path, sm.strip_line(3.0, 2.0, 1.0, (3, 1, 1), core=(1.0, 2.0)))
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def test_the_eigenfrequency_gradient_reaches_each_axis_s_law_parameter(line):
    # lossless laws with their poles far above the mode: Re omega is smooth in
    # the parameters of one axis (omega varies like eps^-1/2, whose fifth
    # derivative over itself is about 0.4 / eps^5 at eps ~ 2.4)
    laws = (
        _lorentz(2.0, 1.2, 25 * GHZ),
        _lorentz(2.4, 0.8, 30 * GHZ),
        _lorentz(3.1, 1.6, 21 * GHZ),
    )
    options = gfem.SolverOptions(order=2, eigen_tolerance=1e-12)

    def omega(entries):
        model = gfem.Model(
            line,
            materials={
                "dielectric": gfem.Material(eps_r=4.0),
                "core": gfem.Material(eps_r=entries, axes=AXES),
            },
            boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
            ports=[gfem.LumpedPort("p1", "port1", "+z", inductance=1e-9)],
        )
        result = gfem.solve(model, gfem.Eigenmode(target=12 * GHZ), options=options)
        return jnp.real(result.omega[0]) / (TWO_PI * GHZ)

    def of_eps_inf(p):
        return omega((laws[0], dataclasses.replace(laws[1], eps_inf=p), laws[2]))

    def of_strength(p):
        term = dataclasses.replace(laws[2].terms[0], delta_eps=p)
        return omega((laws[0], laws[1], dataclasses.replace(laws[2], terms=[term])))

    one = [np.ones(())]
    assert_gradient_matches(of_eps_inf, jnp.asarray(2.4), one, step=1e-2)
    assert_gradient_matches(of_strength, jnp.asarray(1.6), one, step=1e-2)
