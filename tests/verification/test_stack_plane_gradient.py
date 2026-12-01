r"""Gradients by the heights of a background stack's planes.

A stack plane cuts the mesh, so moving it moves the mesh nodes on it. The
derivative of an output :math:`J` by a plane height :math:`z_i` is the sum

.. math::

    \frac{dJ}{dz_i} = \nabla_x J \cdot V + \left.\partial_{z_i} J\right|_x,

the node term along the node map's velocity :math:`V` (each node of the plane
moved by :math:`\delta z_i\,\hat z`, the other planes held) and the stack term,
the change of the plane wave's field :math:`w` in the moved stack at fixed
nodes. Every case moves the nodes with a 1D map :math:`x_0 + t\,V`,
:math:`V_z = \varphi(z)` a hat equal to 1 on the moving plane (and on what
rides on it) and 0 at the neighbouring planes or the inner face of the
:math:`z` layer, and builds the stack from the same :math:`t`. Both are moved
together in the fourth-order differences (`finite_differences`), solved
direct, each evaluation as if alone.

The cases:

- a particle on a film on a substrate in a box wrapped in a layer on every
  side, under a plane wave from the top (TE and TM, orders 1 and 2): a probe
  :math:`|E|^2` in the substrate and the kept total field's coefficient
  norm by the film-top plane;
- the split is only meaningful as a sum: the node term alone is far off, and
  a plane's points read the layer above instead of the one below (a
  test-only patch) moves the node and stack terms by opposite amounts;
- the same stack on a PEC ground plane, by the ground's height;
- a hollow guide between two wave ports, a :math:`y` hat moving its middle
  level (port face nodes slide in their face's plane): no background stack
  and no incident field, so the node gradient is the whole derivative;
- the readers of the incident part (``e_field(part=...)``, the corrected
  `gfem.power_flow`, `gfem.cross_sections`) by the same plane, on an
  absorbing particle (a lossless one has the corrected power and the
  absorption at round-off, which a relative difference cannot gate): at
  fixed nodes they differ from the total field's by :math:`\chi\Pi w`, whose
  stack term is the plane wave's field at the moment points;
- the refusals: an incident column other than a plane wave (an
  `IncidentField`; any other kind), MPI ranks, and a plane on the mesh's
  faces with the nodes held (the stack term alone is not its derivative;
  the split above reads it with the zero node map); a plane off the mesh
  moves no node, and its stack term is its whole derivative. A solve
  without an incident column does not read the stack, so its gradient by
  the planes is exactly zero, under ``jit`` too.

Error budget (``STEP``): the step is :math:`10^{-3}` of the film (or
substrate) thickness :math:`L = 0.25` um, so the fourth-order truncation is
about :math:`(h/L)^4 = 10^{-12}` relative. The outputs and their gradients
differ by at most :math:`\delta = 8.4\times10^{-13}` relative between 1, 2, 4
and 8 threads (measured on the film and ground cases at order 2), so the
round-off of a difference is about :math:`1.5\,\delta L/h \approx 1.3\times
10^{-9}` of the derivative. Both sit far below the :math:`10^{-6}` gate. The
measured errors are in each test.

That relative round-off holds for a derivative of the natural size
:math:`|J|/L`. A derivative far below it (the TE order 1 probe, about
:math:`2\times10^{3}` times smaller: its node and stack terms cancel) carries
the same absolute round-off :math:`1.5\,\delta|J|/h`, so `_assert_matches`
allows that on top of the relative gate (``DELTA``).
"""

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pml_cases as pc
import pytest
from finite_differences import RTOL, _alone, derivative

import gfem
from gfem import _transfer_matrix
from gfem._engine.driven import DrivenRule
from gfem._engine.sensitivity import BACKGROUND_GROUND_KIND, BACKGROUND_INTERFACES_KIND

pytestmark = pytest.mark.verification

UM = 1e-6
ALL = ("-x", "+x", "-y", "+y", "-z", "+z")
SUB, FILM, AIR = gfem.Material(eps_r=2.25), gfem.Material(eps_r=4.0), gfem.Material()
PARTICLE = gfem.Material(eps_r=6.0)
#: The readers' particle absorbs, so that the corrected power and the
#: absorption cross section are not zero (a lossless one has both at round-off).
LOSSY_PARTICLE = gfem.Material(eps_r=6.0, tan_delta=0.2)
#: The substrate/film and film/air planes, m.
Z0, Z1 = 0.25 * UM, 0.5 * UM
#: The film's (and the substrate's, over the ground) thickness, m.
THICKNESS = Z1 - Z0
#: :math:`10^{-3}` of the thickness: truncation and round-off both near
#: :math:`10^{-12}` relative (module docstring).
STEP = 1e-3 * THICKNESS
#: The outputs' relative spread between solves, :math:`\delta` (module
#: docstring): measured 8.4e-13 over 1, 2, 4 and 8 threads, and 4.9e-13
#: between the MKL PARDISO and the default direct solver.
DELTA = 8.4e-13
F = pc.F0
#: From the top, off every axis.
THETA, PHI = np.pi - 0.5, 0.3
#: Probe points off every face of the grid's tetrahedra (local coordinates
#: in their cell 0.28, 0.56 and 0.88, all distinct: on a face the field's
#: normal component jumps), in elements the node map holds: a probe has no
#: shape gradient, and in a held element its reading is a fixed combination
#: of the coefficients, so reading it on the field's mesh without the nodes'
#: gradient is exact. In the substrate, below the film-top plane's ramp:
PROBE = np.array([[0.41, 0.57, 0.11]]) * UM
#: In the air above the particle, above the ground plane's ramp:
PROBE_ABOVE = np.array([[0.41, 0.57, 0.86]]) * UM
DATA = Path(__file__).parents[1] / "unit" / "data"


def _layer(z):
    return "sub" if z < 0.25 else "film" if z < 0.5 else "air"


def _volume(c):
    if 0.25 < c[0] < 0.75 and 0.25 < c[1] < 0.75 and 0.5 < c[2] < 0.75:
        return "particle"
    return _layer(c[2]) if ((c > 0) & (c < 1)).all() else f"pml_{_layer(c[2])}"


def _grounded_volume(c):
    """The particle on the stack, no layer below: z = 0 is the ground plane."""
    if 0.25 < c[0] < 0.75 and 0.25 < c[1] < 0.75 and 0.5 < c[2] < 0.75:
        return "particle"
    inside = ((c[:2] > 0) & (c[:2] < 1)).all() and c[2] < 1
    return _layer(c[2]) if inside else f"pml_{_layer(c[2])}"


def _bottom(c):
    return "ground" if abs(c[2]) < 1e-9 else ""


MATERIALS = {
    "sub": SUB,
    "film": FILM,
    "air": AIR,
    "pml_sub": SUB,
    "pml_film": FILM,
    "pml_air": AIR,
    "particle": PARTICLE,
}


def _stack(t, *, ground=None):
    """The stack with its film-top plane, or its ground, moved by ``t``."""
    if ground is None:
        return gfem.Background([SUB, FILM, AIR], interfaces=[Z0, Z1 + t])
    return gfem.Background([SUB, FILM, AIR], interfaces=[Z0, Z1], ground=ground + t)


def _hat(z):
    """1 on the film-top plane and the particle, 0 at the film bottom and z = 1 um."""
    up = np.clip((z - 0.25) / 0.25, 0, 1) * np.clip((1.0 - z) / 0.25, 0, 1)
    return np.where((z >= 0.5) & (z <= 0.75), 1.0, up)


def _ground_hat(z):
    """1 on the ground plane, 0 at the substrate's top."""
    return np.clip(1.0 - z / 0.25, 0, 1)


class Case:
    """A model, its node map's velocity, and the stack moved with it."""

    def __init__(self, mesh, model, hat, stack, probe):
        self.mesh = mesh
        self.probe = probe
        self.model = model
        self.x0 = jnp.asarray(mesh.imported_nodes)
        velocity = np.zeros(self.x0.shape)
        velocity[:, 2] = hat(np.asarray(mesh.imported_nodes)[:, 2] / UM)
        self.velocity = jnp.asarray(velocity)
        self.stack = stack

    def outputs(self, t, problem, options, *, nodes=True, planes=True):
        """The probe's :math:`|E|^2` and the kept field's squared norm.

        Without ``nodes`` the map is the zero one, not none: a plane on the
        mesh's faces is differentiated only with the nodes among the inputs,
        and the zero map's node term is exactly zero, so what is left is the
        stack term at fixed nodes.
        """
        model = self.model
        velocity = self.velocity if nodes else 0.0 * self.velocity
        model = model.replace(mesh=self.mesh.with_nodes(self.x0 + t * velocity))
        if planes:
            model = model.replace(background=self.stack(t))
        field = gfem.solve(model, problem, options=options).e_field(F)
        held = dataclasses.replace(field, mesh=jax.lax.stop_gradient(field.mesh))
        probe = jnp.sum(jnp.abs(held.at(self.probe)) ** 2)
        return jnp.stack([probe, jnp.sum(jnp.abs(field.coefficients) ** 2)])

    def readers(self, t, problem, options):
        r"""The incident-part readers at the model moved by ``t``.

        :math:`|E_s|^2` and :math:`|E_i|^2` at the probe, the corrected power
        through the particle's side, and the extinction, absorption and
        scattering cross sections.
        """
        model = self.model.replace(
            mesh=self.mesh.with_nodes(self.x0 + t * self.velocity),
            background=self.stack(t),
            materials={**MATERIALS, "particle": LOSSY_PARTICLE},
        )
        result = gfem.solve(model, problem, options=options)
        total = result.e_field(F)
        reads = []
        for part in ("scattered", "incident"):
            field = result.e_field(F, part=part)
            held = dataclasses.replace(field, mesh=jax.lax.stop_gradient(field.mesh))
            reads.append(jnp.sum(jnp.abs(held.at(self.probe)) ** 2))
        power = gfem.power_flow(total, "particle", model=model)
        xs = gfem.cross_sections(result, "w", model=model)
        return jnp.stack(
            [
                *reads,
                power,
                jnp.sum(xs.extinction),
                jnp.sum(xs.absorption),
                jnp.sum(xs.scattering),
            ]
        )


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    path = pc.box(
        tmp_path_factory.mktemp("film") / "film.msh",
        ALL,
        thickness=0.25,
        cells=8,
        volume=_volume,
    )
    mesh = gfem.Mesh.from_gmsh(path)
    model = gfem.Model(
        mesh,
        materials=MATERIALS,
        pml=gfem.PML(["pml_sub", "pml_film", "pml_air"]),
        background=_stack(0.0),
    )
    return Case(mesh, model, _hat, _stack, PROBE)


@pytest.fixture(scope="module")
def grounded(tmp_path_factory):
    path = pc.box(
        tmp_path_factory.mktemp("ground") / "ground.msh",
        (*ALL[:-2], "+z"),
        thickness=0.25,
        cells=8,
        volume=_grounded_volume,
        surface=_bottom,
    )
    mesh = gfem.Mesh.from_gmsh(path)
    materials = {k: v for k, v in MATERIALS.items() if k in mesh.volumes}
    model = gfem.Model(
        mesh,
        materials=materials,
        boundaries=[gfem.PEC("ground")],
        pml=gfem.PML([k for k in materials if k.startswith("pml_")]),
        background=_stack(0.0, ground=0.0),
    )
    return Case(mesh, model, _ground_hat, lambda t: _stack(t, ground=0.0), PROBE_ABOVE)


def _problem(polarization):
    wave = gfem.PlaneWave("w", theta=THETA, phi=PHI, polarization=polarization)
    return gfem.Driven(F, sources=wave, keep_fields=True)


def _options(order):
    return gfem.SolverOptions(order=order, linear_solver="direct")


def _samples(objective, h):
    """A vector ``objective`` at :math:`-2h, -h, h, 2h`, each as if alone."""
    return [np.asarray(_alone(objective, jnp.asarray(k * h))) for k in (-2, -1, 1, 2)]


def _fourth_order(f, h):
    return (8 * (f[2] - f[1]) - (f[3] - f[0])) / (12 * h)


def _difference(objective, h):
    """Fourth-order central difference of a vector ``objective`` at 0."""
    return _fourth_order(_samples(objective, h), h)


def _jacobian(objective):
    return np.asarray(_alone(jax.jacrev(objective), jnp.asarray(0.0)))


def _assert_matches(case, problem, options):
    def objective(t):
        return case.outputs(t, problem, options)

    gradient = _jacobian(objective)
    samples = _samples(objective, STEP)
    difference = _fourth_order(samples, STEP)
    # each sample off by up to DELTA |J|, and the weights' magnitudes sum to
    # 18/12: the difference's round-off is at most 1.5 DELTA |J| / h, whatever
    # the derivative's size (module docstring)
    roundoff = 1.5 * DELTA * np.max(np.abs(samples), axis=0) / STEP
    error = np.abs(gradient - difference)
    allowed = RTOL * np.abs(difference) + roundoff
    assert (error < allowed).all(), (gradient, difference, error / allowed)


# --- the film-top plane -------------------------------------------------------------


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("polarization", ["TE", "TM"])
def test_outputs_by_the_film_top_plane(film, polarization, order):
    # measured, probe and norm, at h and h/2: TE order 1 2.1e-7 and 3.4e-10,
    # 1.2e-7 and 8.6e-11 (the probe's node and stack terms cancel to 1.4e-4
    # of either: its derivative, -1.1e3, is 2.1e3 times below |J|/L, against
    # -1.1e6 at order 2, so its round-off allowance is 2.6e-6 of it; with
    # MKL PARDISO 8.4e-7 and 8.5e-7, and 1.4e-6 at h on a CI runner, within
    # it, while the truncation is 1.9e-7 at h, scaling as h^4 from 2h and
    # 4h); TE order 2 2.7e-10 and 2.9e-10, 4.5e-10 and 9.3e-11; TM order
    # 1 4.5e-10 and 2.1e-10, 2.1e-9 and 1.9e-10; TM order 2 5.3e-11 and
    # 4.8e-10, 9.9e-10 and 3.8e-10
    _assert_matches(film, _problem(polarization), _options(order))


@pytest.fixture
def right_side(monkeypatch):
    """A plane's points read the layer above it in the plane wave's field."""

    def above(background, z):
        planes = np.asarray(background.interfaces, float)
        return np.searchsorted(planes, z, side="right")

    monkeypatch.setattr(_transfer_matrix, "layer_index", above)


def _terms(case, problem, options):
    """The node and stack terms of the outputs' derivative."""
    node = _jacobian(lambda t: case.outputs(t, problem, options, planes=False))
    stack = _jacobian(lambda t: case.outputs(t, problem, options, nodes=False))
    return node, stack


def test_the_node_term_alone_is_not_the_derivative(film):
    problem, options = _problem("TM"), _options(1)
    node, stack = _terms(film, problem, options)
    total = node + stack
    # measured: the node term is off by 617 % (probe) and 74 % (norm)
    assert (np.abs(node - total) > 0.1 * np.abs(total)).all(), (node, total)


def test_the_split_follows_the_plane_s_layer_but_the_sum_does_not(film, request):
    problem, options = _problem("TM"), _options(1)
    node, stack = _terms(film, problem, options)
    request.getfixturevalue("right_side")
    node_right, stack_right = _terms(film, problem, options)
    moved = node_right - node
    # the terms move (measured 1.1 % and 1.8 % of the node term): the TM
    # wave's normal component jumps at the plane (a TE wave has none, and
    # its terms do not move)
    assert (np.abs(moved) > 1e-3 * np.abs(node)).all(), moved
    # by opposite amounts: the total derivative of a trace on a plane that
    # moves with it does not jump. The two sums are separate solves, within
    # 8.4e-13 of each other over thread counts (module docstring), times the
    # terms' cancellation (each about 7 times the sum): 3e-8 leaves a wide
    # margin; measured 6.4e-14 and 4.8e-14
    assert np.allclose(node_right + stack_right, node + stack, rtol=3e-8, atol=0), (
        node,
        stack,
        node_right,
        stack_right,
    )


# --- the ground plane ---------------------------------------------------------------


def test_outputs_by_the_ground_plane(grounded):
    # measured, probe and norm, at h and h/2: TM order 2 1.7e-10 and 2.3e-12,
    # 1.7e-11 and 2.2e-11 (TE order 2 1.3e-10 and 2.7e-10; TM order 1
    # 2.6e-11 and 9.9e-11); the node term alone is off by 31 % and 14 %
    _assert_matches(grounded, _problem("TM"), _options(2))


# --- a guide's middle level: the node gradient is the whole derivative ----------------


def test_s_by_a_map_moving_port_face_nodes_in_their_plane():
    # WR-90 in mm; a y hat (0 on the walls y = 0 and y = b) moves the middle
    # level and the port faces' nodes along it, in the faces' plane
    mesh = gfem.Mesh.from_gmsh(DATA / "waveguide.msh", length_unit="mm")
    model = gfem.Model(
        mesh,
        materials={"air": gfem.Material()},
        boundaries=[gfem.PEC("walls")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )
    x0 = np.asarray(mesh.imported_nodes)
    y = x0[:, 1] / x0[:, 1].max()
    velocity = np.zeros_like(x0)
    velocity[:, 1] = np.where(y < 0.5, y, 1 - y) / 0.5
    problem = gfem.Driven(10e9)

    def objective(t):
        nodes = jnp.asarray(x0) + t * jnp.asarray(velocity)
        result = gfem.solve(model.replace(mesh=mesh.with_nodes(nodes)), problem)
        s21 = jnp.ravel(result.s["p2", "p1"])[0]
        s11 = jnp.ravel(result.s["p1", "p1"])[0]
        return jnp.angle(s21) + jnp.abs(s11) ** 2

    gradient = float(_alone(jax.grad(objective), jnp.asarray(0.0)))
    # the objective moves by about 1.4e-3 per metre of t against a value of
    # order 1, so round-off 1.5 delta J / h with delta near 1e-15 needs a
    # large step: 100 um, 1 % of the guide's height b, leaves truncation
    # (h/b)^4 = 1e-8 and round-off 1e-8 of the derivative; measured 1.0e-7,
    # 7.6e-9 and 2.8e-8 at 200, 100 and 50 um (1.5e-7, 9.1e-7 and 4.1e-7 at
    # 4, 2 and 1 um, round-off dominated)
    difference = derivative(objective, jnp.asarray(0.0), 1.0, 1e-4)
    assert abs(gradient - difference) < RTOL * abs(difference)


# --- refusals and exact zeros ---------------------------------------------------------


def _field_column(points, frequency):
    k = 2 * np.pi * frequency / pc.C0
    return np.exp(-1j * k * points[:, 2])[:, None] * np.array([1.0, 0.0, 0.0])


def test_an_incident_field_column_by_the_planes_raises(film):
    problem = gfem.Driven(
        F, sources=(_problem("TE").sources[0], gfem.IncidentField("f", _field_column))
    )

    def objective(t):
        model = film.model.replace(background=_stack(t))
        return jnp.sum(jnp.abs(gfem.solve(model, problem).s.values))

    with pytest.raises(gfem.NonDifferentiableError, match="IncidentField 'f'"):
        jax.make_jaxpr(jax.grad(objective))(jnp.asarray(0.0))


def test_every_incident_kind_but_the_plane_wave_is_refused(film):
    # a beam on a stack is refused before any gradient (it is not solved
    # there), so the refusal by kind is read on a plane wave's rule given
    # a beam column: any kind gfem follows no field of through a moved
    # plane is refused, not a list of known ones
    rule = DrivenRule(film.model, _problem("TE"), _options(1))
    beam = gfem.GaussianBeam(
        "b", waist=0.8e-6, focus=(0.5e-6,) * 3, theta=THETA, polarization="TE"
    )
    rule.incident = (*rule.incident, beam)
    for kind in (BACKGROUND_INTERFACES_KIND, BACKGROUND_GROUND_KIND):
        assert "GaussianBeam 'b'" in rule.unsupported_input(kind)


def test_the_planes_under_mpi_ranks_are_refused(film):
    rule = DrivenRule(film.model, _problem("TE"), _options(1))
    assert rule.unsupported_input(BACKGROUND_INTERFACES_KIND) is None
    rule.comm = object()
    for kind in (BACKGROUND_INTERFACES_KIND, BACKGROUND_GROUND_KIND):
        assert "MPI" in rule.unsupported_input(kind)


@pytest.mark.parametrize(
    ("name", "kind"), [("film", "interface 1"), ("grounded", "ground plane")]
)
def test_a_plane_on_the_mesh_s_faces_with_the_nodes_held_is_refused(
    request, name, kind
):
    # the stack term alone is the derivative of a plane that leaves the
    # faces it lies on, which no mesh of the moved stack admits: the nodes
    # must move with it. A host refusal of the backward reaches the caller
    # as a JaxRuntimeError carrying the class name and the message
    case = request.getfixturevalue(name)
    problem, options = _problem("TE"), _options(1)

    def objective(t):
        model = case.model.replace(background=case.stack(t))
        field = gfem.solve(model, problem, options=options).e_field(F)
        return jnp.sum(jnp.abs(field.coefficients) ** 2)

    with pytest.raises(jax.errors.JaxRuntimeError) as raised:
        jax.grad(objective)(jnp.asarray(0.0))
    message = str(raised.value)
    assert "NonDifferentiableError" in message
    assert kind in message
    assert "Move the nodes with the plane (a node map)" in message


def _off_volume(c):
    """A particle in air, the layer on every side: no region meets the stack."""
    if 0.25 < c[0] < 0.75 and 0.25 < c[1] < 0.75 and 0.25 < c[2] < 0.5:
        return "particle"
    return "air" if ((c > 0) & (c < 1)).all() else "pml"


#: The substrate's top, m: below the whole mesh, layer included (it ends at
#: :math:`z = -0.25` um).
OFF_PLANE = -0.5 * UM


def test_a_plane_off_the_mesh_keeps_its_gradient_with_the_nodes_held(tmp_path):
    # a plane no element touches moves no node: the stack term is the whole
    # derivative. It enters through the substrate's reflection, a phase
    # $e^{2ik_z z}$ with $k_z \le k_0 = 2\pi/\lambda$ ($\lambda$ = 1 um), so
    # the fourth-order truncation is about $(2k_0 h)^4 \approx 10^{-10}$ at
    # `STEP`, $6\times10^{-12}$ at half of it; the round-off is the module's
    # $1.3\times10^{-9}$. Measured 4.4e-10 and 2.3e-10, against `RTOL`
    path = pc.box(
        tmp_path / "off.msh", ALL, thickness=0.25, cells=4, volume=_off_volume
    )
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"air": AIR, "pml": AIR, "particle": PARTICLE},
        pml=gfem.PML(("pml",)),
        background=gfem.Background([SUB, AIR], interfaces=[OFF_PLANE]),
    )
    problem, options = _problem("TM"), _options(1)

    def objective(z):
        moved = model.replace(background=gfem.Background([SUB, AIR], interfaces=z))
        field = gfem.solve(moved, problem, options=options).e_field(F)
        return jnp.sum(jnp.abs(field.coefficients) ** 2)

    plane = jnp.asarray([OFF_PLANE])
    gradient = float(_alone(jax.grad(objective), plane)[0])
    assert gradient != 0.0
    for h in (STEP, STEP / 2):
        difference = derivative(objective, plane, np.array([1.0]), h)
        assert abs(gradient - difference) <= RTOL * abs(difference), (h, gradient)


READERS = ("E_s^2", "E_i^2", "power", "ext", "abs", "sca")


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("polarization", ["TE", "TM"])
def test_incident_part_readers_by_the_film_top_plane(
    film, polarization, order, record_property
):
    problem, options = _problem(polarization), _options(order)

    def objective(t):
        return film.readers(t, problem, options)

    gradient = _jacobian(objective)
    differences = {h: _difference(objective, h) for h in (STEP, STEP / 2)}
    errors = {h: np.abs(gradient - d) / np.abs(d) for h, d in differences.items()}
    # measured at h and h/2 over the six readers, each of the four cases: the
    # worst relative errors are 1.2e-9 and 1.9e-9 (TM order 1, the corrected
    # power), 8.8e-10 and 2.7e-9 (TM order 2, the absorption); the rest are
    # at most 1e-9; every one is round-off of the difference (module
    # docstring: about 1.3e-9) and none is truncation
    for h, error in errors.items():
        record_property(f"relative error at h={h:.3g}", np.array2string(error))
    assert (errors[STEP] < RTOL).all(), (READERS, gradient, errors)
    assert (errors[STEP / 2] < RTOL).all(), (READERS, gradient, errors)


def test_the_readers_by_the_planes_alone_move_with_the_stack_term(film):
    # the planes' own term is not the node term: held nodes, the readers still
    # move with the stack's field (a plane wave read at fixed points)
    problem, options = _problem("TM"), _options(1)

    def stack_only(t):
        model = film.model.replace(background=_stack(t))
        result = gfem.solve(model, problem, options=options)
        field = result.e_field(F, part="incident")
        return jnp.sum(jnp.abs(field.coefficients) ** 2)

    assert abs(_jacobian(stack_only)) > 0


def test_a_solve_without_an_incident_column_has_no_plane_gradient(film):
    dipole = gfem.ElectricDipole("d", position=PROBE_ABOVE[0], moment=(0, 1e-28, 0))
    problem = gfem.Driven(F, sources=dipole, keep_fields=True)

    @jax.jit
    def objective(planes):
        model = film.model.replace(
            background=gfem.Background([SUB, FILM, AIR], interfaces=planes)
        )
        field = gfem.solve(model, problem, options=_options(1)).e_field(F)
        return jnp.sum(jnp.abs(field.coefficients) ** 2)

    gradient = np.asarray(jax.grad(objective)(jnp.asarray([Z0, Z1])))
    assert gradient.shape == (2,)
    assert not gradient.any()
