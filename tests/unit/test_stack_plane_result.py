r"""A driven result whose background stack's planes were JAX values.

The planes of a `gfem.Background` are differentiable inputs, so a solve may
run with them traced: under `jax.jit` or `jax.grad`. The kept fields of an
incident column carry the stack their incident part is rebuilt from, and
those planes are leaves of the result, as the fields' coefficients are: a
result returned from `jax.jit` holds them as concrete arrays, and its
incident-part readers (``e_field(part=...)``, the corrected
`gfem.power_flow`, `gfem.cross_sections`) work on it outside the trace.

A particle on a film on a substrate, a unit cube (um) wrapped in a perfectly
matched layer split at the stack's planes, under a plane wave from the top.
The particle absorbs, so that the corrected power and the absorption cross
section are not round-off.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pml_cases as pc
import pytest

import gfem
from gfem._checks import is_traced
from gfem._incident import IncidentPart

UM = 1e-6
ALL = ("-x", "+x", "-y", "+y", "-z", "+z")
F = pc.F0
SUB, FILM, AIR = gfem.Material(eps_r=2.25), gfem.Material(eps_r=4.0), gfem.Material()
#: The substrate/film and film/air planes, m.
PLANES = (0.25 * UM, 0.5 * UM)
OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
PROBLEM = gfem.Driven(
    F,
    sources=gfem.PlaneWave("w", theta=math.pi - 0.5, phi=0.3, polarization="TM"),
    keep_fields=True,
)
#: In the substrate and in the air above the particle, off every face of the
#: grid's tetrahedra (local coordinates 0.64, 0.28 and 0.44 in their cell, all
#: distinct: on a face a field's normal component jumps).
POINTS = np.array([[0.41, 0.57, 0.11], [0.41, 0.57, 0.86]]) * UM
#: The outputs `_reads` gives, in order.
READS = ("E_i", "E_s", "power", "ext", "abs", "sca")
#: The relative spread allowed between two solves of the same model, each
#: read against its largest value: off MKL the direct solve's bits change with
#: the thread count, and on this case the reads moved by at most 5.2e-14
#: between 1, 2, 4 and 8 threads, and by 3.6e-14 between a solve under jit and
#: one outside it at the same count (measured; 8.4e-13 on the finer, order-2
#: film of the stack-plane gradient tests). The cross sections and the
#: corrected power are flux balances whose terms are of the size of the sum,
#: so they keep that spread; 1e-10 is a margin above 100 on the worst.
SPREAD = 1e-10


def _layer(z):
    return "sub" if z < 0.25 else "film" if z < 0.5 else "air"


def _volume(c):
    if 0.25 < c[0] < 0.75 and 0.25 < c[1] < 0.75 and 0.5 < c[2] < 0.75:
        return "particle"
    return _layer(c[2]) if ((c > 0) & (c < 1)).all() else f"pml_{_layer(c[2])}"


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = pc.box(
        tmp_path_factory.mktemp("film") / "film.msh",
        ALL,
        thickness=0.25,
        cells=4,
        volume=_volume,
    )
    return gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={
            "sub": SUB,
            "film": FILM,
            "air": AIR,
            "pml_sub": SUB,
            "pml_film": FILM,
            "pml_air": AIR,
            "particle": gfem.Material(eps_r=6.0, tan_delta=0.2),
        },
        pml=gfem.PML(["pml_sub", "pml_film", "pml_air"]),
        background=gfem.Background([SUB, FILM, AIR], interfaces=PLANES),
    )


def _solve(model, planes):
    stack = gfem.Background([SUB, FILM, AIR], interfaces=planes)
    return gfem.solve(model.replace(background=stack), PROBLEM, options=OPTIONS)


def _solve_moved(model, planes):
    return gfem.solve(_with_planes(model, planes), PROBLEM, options=OPTIONS)


def _reads(result, model):
    """The incident-part readers of ``result``, outside any trace."""
    incident = result.e_field(F, part="incident").at(POINTS)
    scattered = result.e_field(F, part="scattered").at(POINTS)
    power = gfem.power_flow(result.e_field(F), "particle", model=model)
    xs = gfem.cross_sections(result, "w", model=model)
    return [
        np.asarray(incident),
        np.asarray(scattered),
        np.asarray(power),
        np.asarray(xs.extinction),
        np.asarray(xs.absorption),
        np.asarray(xs.scattering),
    ]


def _assert_close(got, want, rtol, names=READS):
    for name, a, b in zip(names, got, want, strict=True):
        scale = np.abs(b).max()
        assert scale > 0, name
        assert np.abs(a - b).max() <= rtol * scale, (name, a, b)


@pytest.fixture(scope="module")
def result(model):
    """The result of a solve under `jax.jit` of the planes."""
    return jax.jit(lambda z: _solve(model, z))(jnp.asarray(PLANES))


def test_a_result_returned_from_jit_holds_concrete_planes(result):
    for field in result.e_fields:
        part = field._incident
        assert part is not None
        planes = part.background.interfaces
        assert not is_traced(planes)
        np.testing.assert_array_equal(np.asarray(planes), PLANES)
    # nothing of the trace is left anywhere in the result
    assert not is_traced(result)


def test_the_readers_of_a_jitted_result_match_an_unjitted_solve(model, result):
    _assert_close(_reads(result, model), _reads(_solve(model, PLANES), model), SPREAD)


def test_a_jitted_result_reads_the_same_inside_another_trace(model, result):
    # the planes are leaves: a result that enters jit carries them as tracers,
    # and the corrected power and the cross sections take them as inputs of
    # their host kernels (the incident part itself needs a concrete omega, a
    # leaf too, so it is read outside a trace of the result)

    @jax.jit
    def reads(r):
        power = gfem.power_flow(r.e_field(F), "particle", model=model)
        xs = gfem.cross_sections(r, "w", model=model)
        return power, xs.extinction, xs.absorption, xs.scattering

    inside = reads(result)
    outside = _reads(result, model)[2:]
    # the same host kernels on the same values, then a division by the
    # intensity, compiled or not: a few units in the last place, 1e-13 is a
    # margin of about 500 over the double-precision epsilon
    _assert_close([np.asarray(x) for x in inside], outside, 1e-13, READS[2:])


def _with_planes(model, planes):
    """``model`` with its stack's planes at ``planes`` and its nodes moved with them.

    The planes lie on the mesh's faces, so the nodes follow them: :math:`z`
    mapped piecewise linearly, the planes to ``planes`` and the mesh's ends
    held.
    """
    x = jnp.asarray(model.mesh.imported_nodes)
    z = np.asarray(model.mesh.imported_nodes)[:, 2]
    ends = (float(z.min()), float(z.max()))
    knots = jnp.asarray([ends[0], *PLANES, ends[1]])
    moved = jnp.concatenate([knots[:1], planes, knots[-1:]])
    nodes = x.at[:, 2].set(jnp.interp(x[:, 2], knots, moved))
    return model.replace(
        mesh=model.mesh.with_nodes(nodes),
        background=gfem.Background([SUB, FILM, AIR], interfaces=planes),
    )


def _gradient(model, solve):
    """The planes' gradient of the readers' sum, each solve by ``solve``."""

    def objective(planes):
        moved = _with_planes(model, planes)
        result = solve(planes)
        incident = result.e_field(F, part="incident").coefficients
        power = gfem.power_flow(result.e_field(F), "particle", model=moved)
        xs = gfem.cross_sections(result, "w", model=moved)
        # each term scaled to order one, so that none hides another
        return (
            jnp.sum(jnp.abs(incident) ** 2) / incident.size
            + power / 3e-16
            + jnp.sum(xs.extinction + xs.absorption + xs.scattering) / 1e-12
        )

    return np.asarray(jax.grad(objective)(jnp.asarray(PLANES)))


def test_a_jitted_solve_inside_grad_keeps_its_planes_traced(model):
    # the result leaves the jit with the planes as the gradient's tracers, so
    # the readers outside it differentiate them as without the jit
    jitted = _gradient(model, jax.jit(lambda z: _solve_moved(model, z)))
    plain = _gradient(model, lambda z: _solve_moved(model, z))
    assert np.abs(plain).min() > 0
    # two solves and their adjoints, each within the spread of two solves
    # (`SPREAD`), with the nodes moving with the planes (node and stack terms
    # summed, of one size): measured 1.1e-13 between a jitted and a plain
    # gradient at 1 and 4 threads, 2.2e-13 between thread counts. 1e-8 leaves
    # a margin above 1000 for a platform's reduction order, while a plane
    # term the readers lost would move it by order one
    np.testing.assert_allclose(jitted, plain, rtol=1e-8, atol=0)


def test_a_result_of_concrete_planes_reads_as_its_jitted_copy(model):
    result = _solve(model, PLANES)
    part = result.e_fields[0]._incident
    # the stack is the model's, compared and hashed by value
    assert part.background == model.background
    assert hash(part.background) == hash(model.background)
    np.testing.assert_array_equal(part.background.interfaces, PLANES)
    # the three parts add exactly, as before
    total = result.e_field(F)
    incident = result.e_field(F, part="incident")
    scattered = result.e_field(F, part="scattered")
    np.testing.assert_array_equal(
        np.asarray(scattered.coefficients),
        np.asarray(total.coefficients - incident.coefficients),
    )
    # through jit and back, the same reads: the same values, the same operations
    copy = jax.jit(lambda r: r)(result)
    for a, b in zip(_reads(copy, model), _reads(result, model), strict=True):
        np.testing.assert_array_equal(a, b)
    # and a tree map pairs the result with its copy leaf by leaf
    assert jax.tree.structure(copy) == jax.tree.structure(result)


def test_a_ground_plane_leaves_jit_as_a_concrete_leaf():
    # the ground is a leaf of the part as the interfaces are; the source, the
    # layer's regions and the flag stay static
    wave = PROBLEM.sources[0]

    def part(z_g):
        stack = gfem.Background([SUB, FILM, AIR], interfaces=PLANES, ground=z_g)
        return IncidentPart(wave, stack, ("pml_air",), is_incident=True)

    out = jax.jit(part)(jnp.asarray(0.1 * UM))
    assert not is_traced(out)
    assert float(out.background.ground) == 0.1 * UM
    np.testing.assert_array_equal(np.asarray(out.background.interfaces), PLANES)
    assert (out.source, out.layers, out.is_incident) == (wave, ("pml_air",), True)
