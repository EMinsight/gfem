"""Eigenmodes of a cavity holding a dispersive crystal.

`eps_r` is three principal values (laws or numbers) along `axes`. A mode's
energies, participations and Q weigh each principal axis with its own energy
permittivity. The cavity is the 3 x 2 x 1 mm parallel-plate line of the driven
tests, shorted by a lumped inductor at port 1 (a participation) and loaded by
a resistor at port 2 (a coupling Q); its 1 mm "core" holds the crystal.
"""

import dataclasses
import math

import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem._eigen import rule
from gfem._engine import dispersion
from gfem._engine.driven import driven_operator
from gfem._engine.eigen import element_energy, principal_energy

GHZ = 1e9
TWO_PI = 2 * math.pi
# the eigen solver's backward error target: every agreement below is a multiple
# of it
TOL = 1e-12
OPTIONS = gfem.SolverOptions(order=2, eigen_tolerance=TOL)
INDUCTANCE = 1e-9
RESISTANCE = 50.0


def _rotation(about_z, about_y):
    """Rows a_k of Rz(about_z) Ry(about_y): right-handed, all axes oblique."""
    cz, sz, cy, sy = np.cos(about_z), np.sin(about_z), np.cos(about_y), np.sin(about_y)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    return tuple(tuple(float(x) for x in row) for row in (rz @ ry).T)


AXES = _rotation(0.5, 0.6)


def _lorentz(eps_inf, delta_eps, resonance, damping):
    return gfem.PermittivityLaw(
        eps_inf=eps_inf,
        terms=[
            gfem.Lorentz(
                delta_eps=delta_eps, resonance_frequency=resonance, damping=damping
            )
        ],
    )


# lossless Sellmeier-like laws (a Lorentz pole without damping, far above the
# modes), and a lossy one
SELLMEIER = (
    _lorentz(2.0, 1.2, 25 * GHZ, 0.0),
    _lorentz(2.4, 0.8, 30 * GHZ, 0.0),
    _lorentz(3.1, 1.6, 21 * GHZ, 0.0),
)
LOSSY = _lorentz(2.5, 2.0, 20 * GHZ, 2 * GHZ)


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("line") / "line.msh"
    sm.write_msh22(path, sm.strip_line(3.0, 2.0, 1.0, (3, 1, 1), core=(1.0, 2.0)))
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _model(mesh, core, host=4.0, resistance=RESISTANCE):
    """The line; a ``resistance`` of ``None`` drops port 2: lossless (open end)."""
    return gfem.Model(
        mesh,
        materials={"dielectric": gfem.Material(eps_r=host), "core": core},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[gfem.LumpedPort("p1", "port1", "+z", inductance=INDUCTANCE)]
        + (
            []
            if resistance is None
            else [gfem.LumpedPort("p2", "port2", "+z", resistance=resistance)]
        ),
    )


def _solve(model, target, n_modes=1):
    return gfem.solve(
        model, gfem.Eigenmode(target=target, n_modes=n_modes), options=OPTIONS
    )


def _crystal(laws):
    return gfem.Material(eps_r=laws, axes=AXES)


def test_a_lossless_law_tuple_mode_is_the_frozen_tensors_at_its_frequency(mesh):
    # lossless: the mode is real, so the law at Re omega is its value
    result = _solve(_model(mesh, _crystal(SELLMEIER), resistance=None), 12 * GHZ)
    f = float(np.real(result.omega[0])) / TWO_PI
    frozen = tuple(complex(law(f)) for law in SELLMEIER)
    assert all(e.imag == 0 for e in frozen)
    constant = _solve(
        _model(
            mesh,
            gfem.Material(eps_r=tuple(e.real for e in frozen), axes=AXES, name="x"),
            resistance=None,
        ),
        f,
    )
    # both solves end at a residual of 4e-17 (bound TOL = 1e-12); the frozen
    # values carry a few ulp (4e-16) of the law's evaluation, which moves the
    # frequency by about as much (conditioning ~ 1): measured 8e-16
    got = float(np.real(constant.omega[0])) / TWO_PI
    assert abs(got - f) < 1e-12 * f
    # the energies of a lossless mode weigh the axes with eps_W, not with the
    # frozen eps: only the totals of the shares agree
    # (the shares are per-region sums of one energy array over its total, so
    # they add to 1 up to summation order: at most n_tet * eps = a few 1e-14
    # on this few-hundred-tetrahedron mesh, bounded here by 1e-13; the solve
    # residual does not enter, the same mode amplitude scales every share)
    assert abs(sum(result.bulk_participation.values()).real[0] - 1.0) < 1e-13


def test_equal_lossy_laws_on_oblique_axes_give_the_scalar_laws_mode(mesh):
    scalar = _solve(_model(mesh, gfem.Material(eps_r=LOSSY)), 12 * GHZ)
    tensor = _solve(_model(mesh, _crystal((LOSSY, LOSSY, LOSSY))), 12 * GHZ)
    # the three projectors sum to the identity to ~2e-16; both solves end at
    # the residual 4e-17 (below TOL = 1e-12, the bound taken for the gate);
    # measured differences: omega 2e-16, q 8e-16, shares 3e-16, participation
    # and q_port 1.7e-15 relative
    np.testing.assert_allclose(tensor.omega, scalar.omega, rtol=1e-12)
    np.testing.assert_allclose(tensor.q, scalar.q, rtol=1e-12)
    for region in scalar.bulk_participation:
        np.testing.assert_allclose(
            tensor.bulk_participation[region],
            scalar.bulk_participation[region],
            rtol=1e-12,
            atol=1e-12,
        )
    np.testing.assert_allclose(
        tensor.participation["p1"], scalar.participation["p1"], rtol=1e-12
    )
    np.testing.assert_allclose(tensor.q_port["p2"], scalar.q_port["p2"], rtol=1e-12)
    # the principal split sums to the region's share
    split = tensor.principal_participation["core"]
    np.testing.assert_allclose(
        split.sum(axis=-1), tensor.bulk_participation["core"], rtol=1e-12
    )


def test_a_mode_energy_per_axis_is_the_sum_over_elements_of_its_energy_permittivity(
    mesh,
):
    laws = (SELLMEIER[0], 3.3, SELLMEIER[2])
    model = _model(mesh, _crystal(laws))
    result = _solve(model, 12 * GHZ)
    omega = float(np.real(result.omega[0]))
    w = np.array(
        [
            dispersion.energy_eps(law, omega)
            if isinstance(law, gfem.PermittivityLaw)
            else law
            for law in laws
        ]
    )
    inf = dispersion.principal_eps_inf(model.materials["core"])
    # by hand: the field's integral of |a_k . E|^2 per element (unit weight:
    # the engine's eps_inf form over eps_inf), times the axis's energy
    # permittivity, summed over the core; the host weighs 4. The shares need
    # no amplitude.
    mesh_ = model.mesh
    op = driven_operator(
        model,
        OPTIONS.order,
        elements=np.zeros(len(mesh_.tetrahedra), bool),
        faces=np.zeros(len(mesh_.triangles), bool),
        paired=False,
    )
    x = np.asarray(result.e_fields[0].coefficients)
    split = np.zeros((len(mesh_.tetrahedra), 3))
    split[op.built.cell_order] = principal_energy(model, op, ("core",))(x).real
    host = np.zeros(len(mesh_.tetrahedra))
    host[op.built.cell_order] = element_energy(model, op)(x).real
    core = mesh_.elements("core")
    per_axis = (split[core] / inf * w).sum(axis=0)
    total = per_axis.sum() + host[mesh_.elements("dielectric")].sum()
    # both sides integrate the same field at the same quadrature: they differ
    # by the round-off of the summation order, a few 1e-16 relative
    np.testing.assert_allclose(
        result.principal_participation["core"][0], per_axis / total, rtol=1e-12
    )


def test_the_crowding_diagnostic_reads_a_law_tuple(mesh):
    lossless = _crystal(SELLMEIER)
    assert rule._modal_overlap(mesh, "core", lossless, 12 * GHZ) == 0.0
    scalar = rule._modal_overlap(mesh, "core", gfem.Material(eps_r=LOSSY), 12 * GHZ)
    assert scalar > 0
    tensor = rule._modal_overlap(
        mesh, "core", _crystal((LOSSY, LOSSY, LOSSY)), 12 * GHZ
    )
    # the mean of three equal principal values is the value
    assert tensor == pytest.approx(scalar, rel=1e-12)
    problem = gfem.Eigenmode(target=12 * GHZ)
    eigen = rule.EigenmodeRule(_model(mesh, lossless), problem, OPTIONS)
    assert eigen._crowding() is None


@pytest.mark.parametrize(
    "read",
    [
        lambda r: r.principal_participation["core"][0, 0],
        lambda r: r.principal_participation["core"][0, 1],
        lambda r: r.bulk_participation["dielectric"][0],
        lambda r: r.q[0],
        lambda r: r.participation["p1"][0],
    ],
    ids=["axis0", "axis1", "dielectric", "q", "participation"],
)
def test_mode_energies_differentiate_by_the_host_beside_a_lossy_law_tuple(mesh, read):
    import jax
    import jax.numpy as jnp
    from finite_differences import derivative

    core = _crystal((LOSSY, _lorentz(3.0, 1.0, 23 * GHZ, 1 * GHZ), LOSSY))

    base = gfem.MaterialField.uniform("dielectric", gfem.Material(eps_r=4.0))

    def objective(eps):
        host = dataclasses.replace(base, eps_r=eps)
        model = gfem.Model(
            mesh,
            materials={"dielectric": host, "core": core},
            boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
            ports=[
                gfem.LumpedPort("p1", "port1", "+z", inductance=INDUCTANCE),
                gfem.LumpedPort("p2", "port2", "+z", resistance=RESISTANCE),
            ],
        )
        return read(_solve(model, 12 * GHZ))

    p = jnp.asarray(base.eps_r)
    grad = np.asarray(jax.grad(objective)(p))
    direction = jnp.ones_like(p)
    # fourth-order central difference along the uniform change of the host:
    # truncation h^4 |f^(5)| / 30 with the shares varying on the scale of
    # eps = 4 (|f^(5)| ~ 1 / 4^5): below 1e-9 relative at h = 1e-2; round-off
    # ~ 1e-16 / h = 1e-14
    fd = derivative(objective, p, direction, 1e-2)
    np.testing.assert_allclose(np.sum(grad), fd, rtol=1e-6)
