r"""Gradients of the source columns of a 2D model, and what stays refused.

The disk in a square of `source2d_cases`, solved at order 2 on one process
for a plane wave, a Gaussian beam and line dipoles, differentiated by the
shared backward through the `gfem.MaterialField` values and the pixels of a
`gfem.design.LayerGrid`. Every case is checked by `check` against
fourth-order central differences (gate ``RTOL = 1e-6`` of
``finite_differences``) and a Taylor remainder of slope 2.

The step $h = 10^{-2}$ is a norm in the pixel or permittivity space: the
fourth-order truncation is $h^4 |J^{(5)}|/30$ with $|J^{(5)}/J'| = O(1)$ for
a permittivity of a few, $3\times10^{-10}$ relative to $|J'|$ at most, below
the $10^{-8}$ asked of it; the round-off is $1.5\,\epsilon/h$ with the
solve's $\epsilon \approx 10^{-14}$ (a direct solve of a few thousand
unknowns), $1.5\times10^{-12}$. Measured relative errors of the gradient
against the difference along the two directions (gate $10^{-6}$): plane wave
Ez $2\times10^{-11}$, $4\times10^{-12}$; beam Hz $2.4\times10^{-9}$,
$1.6\times10^{-10}$; Ez dipole $2\times10^{-12}$, $4\times10^{-12}$; Hz
dipole $2\times10^{-11}$, $2\times10^{-11}$; the design at a port face
$5\times10^{-11}$, $1\times10^{-12}$.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import source2d_cases
from finite_differences import (
    assert_gradient_matches,
    assert_taylor_second_order,
    unit_directions,
)

import gfem
from gfem import design
from gfem._engine import driven
from gfem.errors import NonDifferentiableError

F = 2e14  # Hz: a 1.5 um wavelength
UM = 1e-6
AIR = gfem.Material()
DIELECTRIC = gfem.Material(eps_r=2.0)
DENSE = gfem.Material(eps_r=4.0)
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
#: The step of the differences and the Taylor steps.
STEP = 1e-2
STEPS = (2e-2, 1e-2, 5e-3)
POLARIZATION = {"Ez": "TM", "Hz": "TE"}


def check(objective, p, rng, step):
    """FD along two unit directions, and a Taylor remainder of slope 2."""
    grad = jax.grad(objective)(p)
    directions = unit_directions(rng, p.shape, 2)
    assert_gradient_matches(objective, p, directions, step=step, grad=grad)
    assert_taylor_second_order(
        objective, p, directions[0], STEPS, grad=grad, tolerance=0.05
    )
    return grad


@pytest.fixture(scope="module")
def mesh():
    return gfem.Mesh.from_gmsh(source2d_cases.disk_in_square(), "um")


def _model(mesh, design_field):
    # the mesh is read once, outside the traced objective
    return gfem.Model(
        mesh,
        materials={"disk": design_field, "air": AIR},
        boundaries=[gfem.Absorbing("outer", order=1)],
        background=AIR,
    )


def _count(mesh, region="disk"):
    return len(mesh.elements(region))


def test_plane_wave_ez_material_field_widths_and_fields(mesh):
    n = _count(mesh)
    rng = np.random.default_rng(0)
    eps = jnp.asarray(rng.uniform(2.0, 4.0, n))
    wave = gfem.PlaneWave("w", theta=math.pi / 2, phi=0.3, polarization="TM")
    points = np.array([[0.2, 0.1], [-0.3, 0.25], [0.9, -0.7]]) * UM

    def objective(eps):
        model = _model(mesh, gfem.MaterialField(eps_r=eps))
        result = gfem.solve(
            model,
            gfem.Driven(
                F, excite=(), sources=wave, polarization="Ez", keep_fields=True
            ),
            options=OPTIONS,
        )
        extinction = gfem.cross_sections(result, "w", model=model).extinction[0]
        field = result.e_field(F, "w").at(points)
        return extinction / UM + jnp.sum(jnp.abs(field) ** 2)

    grad = check(objective, eps, rng, STEP)
    # jit against eager: the same differentiated solve traced once; the two
    # run different operation orders, so they agree to a few ulps times the
    # solve's conditioning, not bitwise; gate 1e-10 relative, 1e2 epsilon
    jitted = jax.jit(jax.grad(objective))(eps)
    np.testing.assert_allclose(jitted, grad, rtol=1e-10, atol=0)


def test_gaussian_beam_hz_layer_grid_scattering_width(mesh):
    grid = design.LayerGrid(mesh, "disk", pitch=0.3 * UM)
    rng = np.random.default_rng(1)
    rho = jnp.asarray(rng.uniform(0.2, 0.8, grid.shape))
    beam = gfem.GaussianBeam(
        "b", waist=1.0 * UM, theta=math.pi / 2, phi=0.0, polarization="TE"
    )

    def objective(rho):
        field = gfem.MaterialField.interpolate(
            grid.to_elements(rho), DIELECTRIC, DENSE, scheme="linear"
        )
        model = _model(mesh, field)
        result = gfem.solve(
            model,
            gfem.Driven(
                F, excite=(), sources=beam, polarization="Hz", keep_fields=True
            ),
            options=OPTIONS,
        )
        return gfem.cross_sections(result, "b", model=model).scattering[0] / UM

    check(objective, rho, rng, STEP)


AT = (1.2 * UM, -0.3 * UM)  # in the air, off every node: no design holds it


def _dipole_power(model_of, p, dipole, polarization):
    model = model_of(p)
    problem = gfem.Driven(F, excite=(), sources=dipole, polarization=polarization)
    result = gfem.solve(model, problem, options=OPTIONS)
    return result.emitted_power["d"][0]


@pytest.fixture
def spy(monkeypatch):
    """The returns of the self-adjoint test of the power adjoint, in order."""
    seen = []
    real = driven.parallel_scale

    def spying(*args, **kwargs):
        value = real(*args, **kwargs)
        seen.append(value)
        return value

    monkeypatch.setattr(driven, "parallel_scale", spying)
    return seen


def test_ez_line_dipole_real_moment_takes_the_self_adjoint_shortcut(mesh, spy):
    n = _count(mesh)
    rng = np.random.default_rng(2)
    eps = jnp.asarray(rng.uniform(2.0, 4.0, n))
    dipole = gfem.ElectricDipole("d", position=AT, moment=(0, 0, 1e-18))

    def objective(eps):
        return _dipole_power(
            lambda e: _model(mesh, gfem.MaterialField(eps_r=e)), eps, dipole, "Ez"
        )

    jax.grad(objective)(eps)
    # the load of the power cotangent is parallel to the dipole's own: the
    # adjoint is the forward solution scaled, so no adjoint column is added
    assert spy
    assert all(value is not None for value in spy)
    check(objective, eps, rng, STEP)


def test_hz_line_dipole_circular_moment_adds_one_adjoint_column(mesh, spy):
    n = _count(mesh)
    rng = np.random.default_rng(3)
    eps = jnp.asarray(rng.uniform(2.0, 4.0, n))
    dipole = gfem.ElectricDipole("d", position=AT, moment=(1e-18, 1e-18j, 0))

    def objective(eps):
        return _dipole_power(
            lambda e: _model(mesh, gfem.MaterialField(eps_r=e)), eps, dipole, "Hz"
        )

    jax.grad(objective)(eps)
    # a circular moment: the power load is not parallel, one more adjoint
    assert spy
    assert all(value is None for value in spy)
    check(objective, eps, rng, STEP)


def test_hz_beam_port_waves_with_a_design_at_a_port_face():
    # a plane wave fills the port lines, which a port refuses to read under an
    # incident field: a beam along y, 1e-11 of its peak on the ports at x = +-5
    mesh = gfem.Mesh.from_gmsh(source2d_cases.disk_strip_ports(), "um")
    n = len(mesh.elements("design"))
    rng = np.random.default_rng(4)
    eps = jnp.asarray(rng.uniform(1.5, 2.5, n))
    wave = gfem.GaussianBeam(
        "w", waist=1.5 * UM, theta=math.pi / 2, phi=math.pi / 2, polarization="TE"
    )

    def objective(eps):
        model = gfem.Model(
            mesh,
            materials={
                "design": gfem.MaterialField(eps_r=eps),
                "disk": DENSE,
                "air": AIR,
            },
            boundaries=[gfem.Absorbing("outer", order=1)],
            ports=[
                gfem.WavePort(name, name, pec_edges=("outer",))
                for name in ("port1", "port2")
            ],
            background=AIR,
        )
        result = gfem.solve(
            model,
            gfem.Driven(F, excite=(), sources=wave, polarization="Hz"),
            options=gfem.SolverOptions(order=2, linear_solver="direct"),
        )
        waves = result.port_waves
        return jnp.sum(jnp.abs(waves) ** 2) + jnp.real((0.3 - 0.7j) * waves[0, 0, 0])

    check(objective, eps, rng, STEP)


# --- what stays refused -----------------------------------------------------------


def _solve_power(mesh, dipole, polarization="Ez", frequency=F):
    result = gfem.solve(
        _model(mesh, DENSE),
        gfem.Driven(frequency, excite=(), sources=dipole, polarization=polarization),
        options=OPTIONS,
    )
    return result.emitted_power["d"][0]


def test_traced_incident_field_parameters_are_refused_by_name(mesh):
    def field(points, _frequency, amplitude):
        out = np.zeros((len(points), 3), complex)
        out[:, 2] = amplitude * np.exp(-1j * 4.2e6 * points[:, 0])
        return out

    def objective(amplitude):
        wave = gfem.IncidentField("f", field, parameters=amplitude)
        result = gfem.solve(
            _model(mesh, DENSE),
            gfem.Driven(
                F, excite=(), sources=wave, polarization="Ez", keep_fields=True
            ),
            options=OPTIONS,
        )
        return jnp.abs(result.e_field(F, "f").at(np.array([[0.1 * UM, 0.1 * UM]]))[0])

    with pytest.raises(
        NonDifferentiableError,
        match=r"IncidentField 'f' has traced parameters.*material field values only"
        r".*concrete parameters.*3D model",
    ):
        jax.grad(objective)(1.0)


def test_traced_frequency_is_refused(mesh):
    dipole = gfem.ElectricDipole("d", position=AT, moment=(0, 0, 1e-18))
    with pytest.raises(NonDifferentiableError, match=r"frequency.*2D model"):
        jax.grad(lambda f: _solve_power(mesh, dipole, frequency=f))(F)


def test_node_coordinates_are_refused(mesh):
    wave = gfem.PlaneWave("w", theta=math.pi / 2, phi=0.3, polarization="TM")
    leaves, tree = jax.tree_util.tree_flatten(mesh)

    def objective(nodes):
        moved = jax.tree_util.tree_unflatten(tree, [nodes])
        result = gfem.solve(
            _model(moved, DENSE),
            gfem.Driven(
                F, excite=(), sources=wave, polarization="Ez", keep_fields=True
            ),
            options=OPTIONS,
        )
        return jnp.abs(result.e_field(F, "w").at(np.array([[0.1 * UM, 0.1 * UM]]))[0])

    # traced nodes count as moved at the solve entry
    with pytest.raises(NotImplementedError, match=r"nodes moved.*2D mesh"):
        jax.grad(objective)(leaves[0])


@pytest.mark.parametrize("what", ["position", "moment"])
def test_traced_dipole_position_or_moment_is_refused(mesh, what):
    def objective(value):
        position = (AT[0] + value, AT[1]) if what == "position" else AT
        moment = (0, 0, 1e-18 * (1 + value)) if what == "moment" else (0, 0, 1e-18)
        dipole = gfem.ElectricDipole("d", position=position, moment=moment)
        return _solve_power(mesh, dipole)

    with pytest.raises(
        NonDifferentiableError, match=rf"ElectricDipole.{what} is a fixed"
    ):
        jax.grad(objective)(0.0)
