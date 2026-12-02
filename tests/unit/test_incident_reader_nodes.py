r"""Node gradients of readers of an incident column, at frozen coefficients.

A one-cell cube of a lossy dielectric in air in a perfectly matched layer
(`multipole_cases.cube`, order 2), solved once under a plane wave. Its kept
field is then held fixed and only the node coordinates move: the result's
and the model's mesh are the same traced nodes, so the gradient of each
reader is the reader's own node term, isolated from the solve's. Each is
compared with a fourth-order central difference along random directions of
the nodes the scatterer and the truncation layer's inner side may move
(the layer's own nodes stay: the layer stretch is not a design).

The step is :math:`h = 10^{-9}` m on elements of :math:`L \approx 0.25\ \mu`m.
The fourth-order difference truncates at :math:`(h/L)^4/30 \approx 10^{-11}`
of the derivative, and its round-off is :math:`1.5\,\delta f/(h f')` with
:math:`\delta = 10^{-16}` and :math:`f'/f \sim 1/L`: about
:math:`4\times10^{-11}`. Both sit five orders under the gate of :math:`10^{-6}`.
"""

import dataclasses

import jax
import jax.numpy as jnp
import multipole_cases as mc
import numpy as np
import pytest
from finite_differences import assert_gradient_matches, unit_directions

import gfem

pytestmark = pytest.mark.unit

OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
F = 299792458.0 / 1e-6
WAVE = gfem.PlaneWave("w", theta=0.4, phi=0.3, polarization="TE")
LOSSY = gfem.Material(eps_r=4.0, tan_delta=0.25)
#: Node displacement step, m (see the module docstring).
STEP = 1e-9
RTOL = 1e-6


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    path = mc.cube(tmp_path_factory.mktemp("readers") / "c.msh", centred=True)
    mesh = gfem.Mesh.from_gmsh(path, length_unit="um")
    air = gfem.Material()
    model = gfem.Model(
        mesh,
        materials={"air": air, "pml": air, "scat": LOSSY},
        pml=gfem.PML("pml"),
        background=air,
    )
    problem = gfem.Driven(F, sources=WAVE, keep_fields=True)
    return model, gfem.solve(model, problem, options=OPTIONS)


def _frozen(case, x):
    """The model and result with their kept fields held, on the nodes ``x``."""
    model, result = case
    moved = model.mesh.with_nodes(x)
    fields = tuple(dataclasses.replace(f, mesh=moved) for f in result.e_fields)
    return model.replace(mesh=moved), dataclasses.replace(result, e_fields=fields)


def _check(case, objective, seed):
    model, _ = case
    nodes = np.asarray(model.mesh.nodes)
    pml = np.zeros(len(nodes), bool)
    pml[model.mesh.tetrahedra[model.mesh.elements("pml")].ravel()] = True
    rng = np.random.default_rng(seed)
    directions = []
    for d in unit_directions(rng, nodes.shape, 2):
        moved = d * ~pml[:, None]
        directions.append(moved / np.linalg.norm(moved))
    assert_gradient_matches(
        lambda x: objective(*_frozen(case, x)),
        jnp.asarray(nodes),
        directions,
        step=STEP,
        rel=RTOL,
    )


def _g(case, part):
    u = np.asarray(case[1].e_field(F, "w", part=part).coefficients)
    rng = np.random.default_rng(3)
    g = rng.normal(size=u.shape) + 1j * rng.normal(size=u.shape)
    return jnp.asarray(g / np.linalg.norm(g))


@pytest.mark.parametrize("part", ["scattered", "incident"])
def test_the_parts_of_the_field_by_the_node_coordinates(case, part):
    g = _g(case, part)

    def objective(_model, result):
        u = result.e_field(F, "w", part=part).coefficients
        return jnp.real(jnp.sum(g * u)) + jnp.sum(jnp.abs(u) ** 2) / u.size

    _check(case, objective, 31)


@pytest.mark.parametrize("quantity", ["scattering", "absorption", "extinction"])
def test_cross_sections_by_the_node_coordinates(case, quantity):
    # one at a time: each reader term (the flux at the scattered field, the
    # load's background pass, the incident transport) enters them unequally
    def objective(model, result):
        xs = gfem.cross_sections(result, "w", model=model)
        return 1e12 * getattr(xs, quantity)[0]

    _check(case, objective, 32)


@pytest.mark.parametrize("side", ["scat", ("scat", "air")], ids=str)
def test_the_corrected_power_flow_by_the_node_coordinates(case, side):
    def objective(model, result):
        return 1e15 * gfem.power_flow(result.e_field(F, "w"), side, model=model)

    _check(case, objective, 33)


def _multipoles_objective(model, result):
    mp = gfem.multipoles(result, "w", model=model, lmax=3)
    p = mp.electric_dipole[0]
    return jnp.stack(
        [
            1e12 * jnp.sum(mp.electric_scattering[0]),
            1e12 * jnp.sum(mp.magnetic_scattering[0]),
            jnp.real(mp.alpha[0, mp.index(1, 0)]),
            1e36 * jnp.sum(jnp.abs(p) ** 2),
        ]
    )


@pytest.mark.parametrize("output", range(4))
def test_multipoles_by_the_node_coordinates(case, output):
    _check(case, lambda m, r: _multipoles_objective(m, r)[output], 34)


def test_the_far_field_of_the_column_by_the_node_coordinates(case):
    theta, phi = np.array([0.3]), np.array([0.2])

    def objective(model, result):
        ff = gfem.far_field(result, "w", theta=theta, phi=phi, model=model)
        return 1e12 * jnp.ravel(ff.rcs)[0]

    _check(case, objective, 35)


def test_the_default_degree_and_radii_read_the_imported_nodes(case):
    # U9: under traced nodes the host defaults come from the imported
    # geometry, so they stay fixed along an optimization
    from gfem import _multipoles as mp

    model, result = case
    origin = np.zeros(3)
    layer = mp._build_layer([result.e_field(F, "w", part="scattered")], model, True)
    fixed = (
        mp._scatterer_radius(model, origin),
        mp._layer_radius(model, layer, origin),
        mp._default_lmax(model, origin, F),
    )
    seen = []

    def probe(x):
        moved = model.replace(mesh=model.mesh.with_nodes(x))
        assert isinstance(moved.mesh.nodes, jax.core.Tracer)
        seen.append(
            (
                mp._scatterer_radius(moved, origin),
                mp._layer_radius(moved, layer, origin),
                mp._default_lmax(moved, origin, F),
            )
        )
        return jnp.sum(x)

    jax.grad(probe)(1.1 * jnp.asarray(model.mesh.nodes))
    assert seen == [fixed]


def _beam():
    return gfem.GaussianBeam(
        "b", waist=1.5e-6, focus=(0, 0, 0), theta=0.0, polarization="TE"
    )


@pytest.mark.parametrize(
    "read",
    [
        lambda m, r: gfem.power_flow(r.e_field(F, "w"), "scat", model=m),
        lambda m, r: (
            gfem.far_field(
                r, "w", theta=np.array([0.3]), phi=np.array([0.2]), model=m
            ).rcs
        ),
        lambda m, r: gfem.beam_coupling(r, "w", _beam(), model=m),
    ],
    ids=["power_flow", "far_field", "beam_coupling"],
)
def test_a_field_on_other_node_positions_than_the_model_is_refused(case, read):
    # the field's nodes are traced and the model's are not, at other values:
    # the kernels rebuild both from one node input, so the comparison of the
    # two must happen before them
    model, result = case
    nodes = jnp.asarray(model.mesh.nodes)

    def objective(x):
        moved = model.mesh.with_nodes(x)
        fields = tuple(dataclasses.replace(f, mesh=moved) for f in result.e_fields)
        field_only = dataclasses.replace(result, e_fields=fields)
        return jnp.real(jnp.sum(jnp.asarray(read(model, field_only))))

    with pytest.raises(ValueError, match="another mesh"):
        jax.grad(objective)(nodes * 1.01)
