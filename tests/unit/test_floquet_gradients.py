"""The Floquet model's gradients: the Bloch wave vector, and what is refused.

Design gradients inside the cell go through Floquet S on the existing adjoint
path (tests/verification/test_gradient_matrix.py, `_driven_floquet_cells`).
The Bloch wave vector's gradient (the leaf of `gfem.Driven`) is checked here
against fourth-order differences of the public solve, on the Fresnel slab f1
and the grating f2: every term of the derivative of the orders (their wave
vectors, impedances, projections and de-embedding) is in it, so a wrong or
missing one shows at 1e-8. The half-space's eps_r and mu_r (a uniform
`gfem.MaterialField` of the region behind a Floquet surface) are checked the
same way: they fix the orders, the absorbing weight, the excitation, the
reading and the reference impedance, and so do its loss and its complex
values wherever the medium loses at every frequency (at zero loss the
derivative is refused on the host, by name). A moved node of a Floquet
surface raises `gfem.PortGeometryError` on the host in the backward pass, and
the ports' offset is a traced value whose gradient joins the wave vector's
(checked together against differences). A traced angle of
`gfem.Model.bloch_wave_vector` is pinned in tests/unit/test_floquet_orders.py.
"""

import dataclasses
import math
import re

import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pytest
import scipy.constants as const

import gfem
from gfem import diffraction as dif

P2 = gfem.SolverOptions(order=2, threads=2)
PROBLEM = gfem.Driven([pc.F1_FREQUENCY], excite=["R_TE"])


@pytest.fixture(scope="module")
def f1_model(tmp_path_factory):
    return pc.f1(pc.f1_mesh(tmp_path_factory.mktemp("f1")))


def _uniform(model, region, **values):
    """``model`` with the region's material a uniform field holding ``values``."""
    field = gfem.MaterialField.uniform(region, model.materials[region])
    return model.with_material(region, dataclasses.replace(field, **values))


@pytest.mark.parametrize(("region", "surface"), [("air", "z_max"), ("sub", "z_min")])
@pytest.mark.parametrize("name", ["tan_delta", "conductivity"])
def test_a_loss_at_zero_loss_is_refused_by_name_on_the_host(
    f1_model, region, surface, name
):
    # a zero loss is the edge of the passive set: the rows that read grow as
    # the square root of the loss, so the derivative is refused (the
    # host-side check raises inside JAX's runtime error)
    def objective(x):
        model = _uniform(f1_model, region, **{name: x})
        return jnp.sum(jnp.abs(gfem.solve(model, PROBLEM, options=P2).s.values) ** 2)

    with pytest.raises(
        jax.errors.JaxRuntimeError,
        match=(
            rf"NonDifferentiableError: the {name} of region '{region}', the "
            rf"half-space behind Floquet surface '{surface}', has no derivative "
            r"where the medium does not lose at every frequency"
        ),
    ):
        jax.grad(objective)(0.0)


def test_a_uniform_field_on_the_half_space_is_admitted(f1_model):
    s = gfem.solve(_uniform(f1_model, "air"), PROBLEM, options=P2).s.values
    assert np.isfinite(np.asarray(s)).all()


def test_a_per_element_field_on_the_half_space_names_the_uniform_field(f1_model):
    n = len(f1_model.mesh.elements("air"))
    with pytest.raises(
        NotImplementedError,
        match=r"FloquetPort 'R_TE' on surface 'z_max': region 'air' behind it has a "
        r"MaterialField with one value per element\. In this version of gfem a "
        r"Floquet port needs one homogeneous isotropic medium behind its "
        r"face; to differentiate with respect to that medium, assign "
        r"gfem\.MaterialField\.uniform\(region, material\), or a MaterialField "
        r"with one value of eps_r and mu_r\.",
    ):
        f1_model.with_material("air", gfem.MaterialField(eps_r=np.ones(n)))


def _f1_node_objective(model, node, axis):
    mesh = model.mesh

    def objective(dx):
        nodes = jnp.asarray(mesh.nodes).at[node, axis].add(dx)
        moved = jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(mesh), [nodes]
        )
        s = gfem.solve(model.replace(mesh=moved), PROBLEM, options=P2).s.values
        return jnp.sum(jnp.abs(s) ** 2)

    return objective


def _f1_interior_node(model):
    mesh = model.mesh
    face = np.unique(mesh.triangles[mesh.triangle_tags == mesh.region("z_max").tag])
    x = np.asarray(mesh.imported_nodes)
    inside = (x[face, :2] > 1e-9 * pc.UM).all(axis=1) & (
        x[face, :2] < (pc.F1_A - 1e-3) * pc.UM
    ).all(axis=1)
    return int(face[inside][0])


def test_an_in_plane_move_of_a_floquet_surface_node_differentiates(f1_model):
    # an interior node of the face slides in its plane: the face stays flat
    # and the gradient is the exact one (checked against differences on f2
    # below), here finite and nonzero
    objective = _f1_node_objective(f1_model, _f1_interior_node(f1_model), 0)
    value = jax.grad(objective)(0.0)
    assert np.isfinite(float(value))
    assert float(value) != 0.0


def test_a_bump_of_a_floquet_surface_raises_from_the_forward(f1_model):
    # a node of the face moves along its normal: the face is not flat any
    # more, and the forward refuses it (raised on the host, inside JAX's
    # runtime error)
    objective = _f1_node_objective(f1_model, _f1_interior_node(f1_model), 2)
    with pytest.raises(
        jax.errors.JaxRuntimeError,
        match=r"PortGeometryError: FloquetPort 'R_TE' on surface 'z_max': the "
        r"surface is not planar",
    ):
        jax.grad(objective)(1e-9)


def test_the_offset_of_a_floquet_port_is_a_traced_value():
    def objective(offset):
        port = gfem.FloquetPort("R", "z_max", polarization="TE", offset=offset)
        return port.offset

    assert float(jax.grad(objective)(1e-7)) == 1.0


# --- the Bloch wave vector's gradient against fourth-order differences ---------------

import structured_meshes as sm  # noqa: E402
from finite_differences import derivative  # noqa: E402

from gfem import _floquet  # noqa: E402
from gfem._engine.floquet_derivatives import order_derivatives  # noqa: E402

UM = pc.UM
F0 = pc.F1_FREQUENCY
#: One thread: the direct factorization is serial, so one S sample carries the
#: round-off delta of about 2e-15 relative that the step below is derived for.
SERIAL = gfem.SolverOptions(order=2, threads=1, linear_solver="direct")
#: The step is h = 2e-3 L, L the distance in k to the nearest singularity of S
#: (the medium's wavenumber, or a Rayleigh anomaly). The fourth-order
#: difference's relative error is a t^4 + 1.5 delta / t with t = h / L, a ~ 0.64
#: (measured on f1): truncation 1e-11, and round-off 7.5e-10 even at delta =
#: 1e-12 (two factorizations on other thread counts), both under the gate.
STEP = 2e-3
#: Relative to the gradient's largest component: a direction along which the
#: derivative is a lateral-anisotropy remainder (the azimuthal one at phi = 0,
#: 1e-9 against 4e-7) has the same absolute noise as the others.
GATE = 1e-8
EXCITE = ("R_TE", "R_TM")
#: Probe points of the kept field, m: inside the cell, off the seams and the
#: interfaces' planes.
PROBES = np.array([[0.13, 0.17, 0.41], [0.29, 0.33, 0.22], [0.21, 0.08, 0.63]]) * UM
E1, E2 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
DIRECTIONS = {"e1": E1, "e2": E2, "u": np.array([0.6, 0.8])}


def _ports(offset: float) -> list[gfem.FloquetPort]:
    return [
        gfem.FloquetPort(f"{side}_{pol}", surface, polarization=pol, offset=offset)
        for side, surface in (("R", "z_max"), ("T", "z_min"))
        for pol in ("TE", "TM")
    ]


@pytest.fixture(scope="module")
def slab_mesh(tmp_path_factory):
    return pc.f1_mesh(tmp_path_factory.mktemp("f1_wave_vector"))


class _Cell:
    """f1 at one wave vector: its solves, memoized, and the three functionals."""

    def __init__(self, mesh, *, theta, phi, offset=0.0, fixed_angle=False):
        self.model = pc.f1(mesh, ports=_ports(offset))
        self.k = np.asarray(
            self.model.bloch_wave_vector("z_max", F0, theta=theta, phi=phi)
        )
        self.fixed_angle = fixed_angle
        self.frequency = [F0, 0.9 * F0] if fixed_angle else [F0]
        rng = np.random.default_rng(7)
        shape = (len(self.frequency), 4, 2)
        self.w = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        self.w2 = rng.standard_normal(shape)
        self.we = rng.standard_normal((2, 3, 3)) + 1j * rng.standard_normal((2, 3, 3))
        self.z = rng.standard_normal((len(self.frequency), 4))
        self._memo: dict = {}

    def solve(self, p):
        """``(S, probed E)`` of the solve at the in-plane wave vector ``p``."""
        key = None
        if not isinstance(p, jax.core.Tracer):
            key = tuple(float(c) for c in np.asarray(p))
            if key in self._memo:
                return self._memo[key]
        problem = gfem.Driven(
            self.frequency,
            wave_vector=jnp.stack([p[0], p[1], 0.0 * p[0]]),
            wave_vector_frequency=F0 if self.fixed_angle else None,
            excite=EXCITE,
            keep_fields=F0,
        )
        result = gfem.solve(self.model, problem, options=SERIAL)
        e = jnp.stack([result.e_field(F0, port).at(PROBES) for port in EXCITE])
        out = (result.s.values, e, result.s.z_ref)
        if key is not None:
            self._memo[key] = out
        return out

    def s_functional(self, p):
        return jnp.sum(jnp.real(self.w * self.solve(p)[0]))

    def field_functional(self, p):
        return jnp.sum(jnp.real(self.we * self.solve(p)[1]))

    def power_functional(self, p):
        return jnp.sum(self.w2 * jnp.abs(self.solve(p)[0]) ** 2)

    def z_functional(self, p):
        return jnp.sum(self.z * self.solve(p)[2])

    def wave_vector_at(self, p, f):
        scale = f / F0 if self.fixed_angle else 1.0
        return (scale * p[0], scale * p[1], 0.0)

    def orders(self, p):
        """The modelled orders and the declared ones, per surface, at ``p``."""
        k = [self.wave_vector_at(p, f) for f in self.frequency]
        table = _floquet.order_table(self.model, self.frequency, k, SERIAL)
        return {s: (t.orders, tuple(t.modelled)) for s, t in table.items()}

    def anomaly_distance(self):
        """``L`` in k: the nearest singularity of S, in the input's units.

        The medium's wavenumber, or the distance of an order's in-plane wave
        number to it (a Rayleigh anomaly), over every face and frequency;
        at a fixed angle the input is k at ``F0``, so a frequency below
        ``F0`` scales its distance by ``F0 / f``.
        """
        k = [self.wave_vector_at(self.k[:2], f) for f in self.frequency]
        scale = [f / F0 if self.fixed_angle else 1.0 for f in self.frequency]
        return anomaly_distance(self.model, self.frequency, k, scale)


def anomaly_distance(model, frequency, wave_vectors, scales):
    """The smallest of ``k`` and ``|k - |kappa_t||`` over faces, orders, frequencies.

    ``scales`` divides each frequency's distance (``f / F0`` at a fixed angle,
    where the input is k at the first frequency).
    """
    table = _floquet.order_table(model, frequency, wave_vectors, SERIAL)
    best = np.inf
    for t in table.values():
        frame = t.face.frame
        kappa = t.rows.wave_vector
        kt = np.hypot(kappa @ frame[0], kappa @ frame[1])
        medium = t.rows.wavenumber[:, None]
        scale = np.asarray(scales, float)[:, None]
        best = min(best, (medium / scale).min(), (np.abs(medium - kt) / scale).min())
    return best


def _check(cell: _Cell, functional, directions):
    """Relative error of the gradient against the difference, per direction."""
    h = STEP * cell.anomaly_distance()
    p = jnp.asarray(cell.k[:2])
    grad = np.asarray(jax.grad(functional)(p))
    fd = [derivative(functional, p, jnp.asarray(d), h) for d in directions]
    got = [float(grad @ d) for d in directions]
    scale = max(abs(v) for v in fd)
    # the modelled-order set is piecewise constant in k: a stencil must not
    # cross a change of it, which the difference would read as a jump
    base = cell.orders(cell.k[:2])
    for d in directions:
        for sign in (-2, 2):
            assert cell.orders(cell.k[:2] + sign * h * d) == base
    return [abs(a - b) / scale for a, b in zip(got, fd, strict=True)], scale


CELLS = {
    "oblique": {"theta": pc.F1_THETA, "phi": 0.0},
    "conical": {"theta": pc.F1_THETA, "phi": pc.F1_PHI},
    "offset": {"theta": pc.F1_THETA, "phi": pc.F1_PHI, "offset": 0.25 * UM},
    "fixed_angle": {"theta": pc.F1_THETA, "phi": pc.F1_PHI, "fixed_angle": True},
}
FUNCTIONALS = {
    "s": "s_functional",
    "field": "field_functional",
    "power": "power_functional",
}


@pytest.mark.parametrize("name", list(FUNCTIONALS))
@pytest.mark.parametrize("cell", list(CELLS))
def test_the_wave_vector_gradient_matches_fourth_order_differences_on_f1(
    slab_mesh, cell, name
):
    c = _Cell(slab_mesh, **CELLS[cell])
    directions = (
        [DIRECTIONS["u"]]
        if cell == "fixed_angle"
        else [DIRECTIONS["e1"], DIRECTIONS["e2"]]
    )
    errors, scale = _check(c, getattr(c, FUNCTIONALS[name]), directions)
    assert scale > 0
    assert max(errors) < GATE, f"{cell} {name}: errors {errors}"


def test_the_reference_impedance_follows_the_wave_vector_on_f1(slab_mesh):
    # z_ref of a Floquet port is its order's wave impedance: the term that
    # a functional of z_ref alone reads (the others see S)
    c = _Cell(slab_mesh, **CELLS["conical"])
    errors, scale = _check(c, c.z_functional, [DIRECTIONS["e1"], DIRECTIONS["e2"]])
    assert scale > 0
    assert max(errors) < GATE, f"z_ref: errors {errors}"


def _patch_mesh(directory):
    """f1's mesh with "patch", one interior face of the slab, off every seam.

    The face sits on the grid plane x = A/3, in the middle lateral cell along
    y and the middle slab cell along z: a lumped port there reads no row of
    the expansion that carries a Bloch phase.
    """
    a, h, d = pc.F1_A, pc.F1_H, pc.F1_D
    lateral = np.linspace(0.0, a, 4)
    z = np.concatenate(
        [
            np.linspace(0.0, d, 4),
            np.linspace(d, d + h, 4)[1:],
            np.linspace(d + h, 2 * d + h, 4)[1:],
        ]
    )
    tol = 1e-9 * a
    top = 2 * d + h

    def volume(c):
        name = "sub" if c[2] < d else "slab" if c[2] < d + h else "air"
        # cut at x = A/3, so the plane's faces are offered to `named`
        return f"{name}\0{int(c[0] > a / 3)}"

    def named(c):
        for axis, label in enumerate("xyz"):
            if abs(c[axis]) < tol:
                return f"{label}_min"
            if abs(c[axis] - (a, a, top)[axis]) < tol:
                return f"{label}_max"
        inside = a / 3 < c[1] < 2 * a / 3 and d + h / 3 < c[2] < d + 2 * h / 3
        return "patch" if abs(c[0] - a / 3) < tol and inside else ""

    nodes, tets, names, tris, tri_names = sm.structured(
        (lateral, lateral, z), volume, named
    )
    cell = (nodes, tets, [n.split("\0")[0] for n in names], tris, tri_names)
    path = sm.write_msh22(directory / "f1_patch.msh", cell)
    return gfem.Mesh.from_gmsh(path, length_unit="um")


class _LumpedCell(_Cell):
    """f1 with its Floquet ports at an offset and a lumped port "L" in the slab."""

    def __init__(self, mesh):
        super().__init__(mesh, theta=pc.F1_THETA, phi=pc.F1_PHI, offset=0.25 * UM)
        lumped = gfem.LumpedPort("L", "patch", "+z", impedance=50.0)
        self.model = pc.f1(mesh, ports=[*_ports(0.25 * UM), lumped])
        rng = np.random.default_rng(9)
        self.w_row = rng.standard_normal(2) + 1j * rng.standard_normal(2)

    def row_functional(self, p):
        """The lumped port's row in the two Floquet columns R_TE and R_TM."""
        return jnp.sum(jnp.real(self.w_row * self.solve(p)[0][0, 4]))


def test_a_lumped_row_follows_the_de_embedding_of_a_floquet_column(tmp_path):
    # S[L, q] = d_L d_q w_Lq with d_q = exp(gamma_q offset) of the Floquet
    # column q: the de-embedding moves with the wave vector on the lumped
    # port's row as on the Floquet ones (L is away from the seams, so its own
    # vectors are constants). At the module's step (L = 2.2e6 rad/m, the
    # anomaly distance) the errors measure 1.2e-10 and 3e-12 and grow 16 and
    # 10 times per doubled step: the truncation, under the gate. Without the
    # column's de-embedding on this row they are 1.9 and 1.1.
    c = _LumpedCell(_patch_mesh(tmp_path))
    errors, scale = _check(c, c.row_functional, [DIRECTIONS["e1"], DIRECTIONS["e2"]])
    assert scale > 0
    assert max(errors) < GATE, f"lumped row: errors {errors}"


OFFSET = 0.25 * UM


class _JointCell(_Cell):
    r"""f1 with the ports' offset and the in-plane wave vector as one input.

    The input ``q`` is dimensionless: the wave vector is
    :math:`k + L\,(q_0, q_1)` with :math:`L` the anomaly distance, and the
    offset is :math:`\ell + q_2/\kappa` with :math:`\kappa` the largest
    wavenumber of the two half-spaces. S moves with the offset through
    :math:`e^{\gamma\ell}`, :math:`|\gamma|\le\kappa` on a propagating
    order, so every component of ``q`` has its nearest singularity or its
    rate at 1 or beyond and the module's step serves all three.
    """

    def __init__(self, mesh):
        super().__init__(mesh, theta=pc.F1_THETA, phi=pc.F1_PHI, offset=OFFSET)
        self.mesh = mesh
        self.length = self.anomaly_distance()
        k = [self.wave_vector_at(self.k[:2], f) for f in self.frequency]
        table = _floquet.order_table(self.model, self.frequency, k, SERIAL)
        self.kappa = max(float(np.max(t.rows.wavenumber)) for t in table.values())

    def wave_vector(self, q):
        return jnp.asarray(self.k[:2]) + self.length * q[:2]

    def solve(self, q):
        """S at the input ``q``."""
        key = None
        if not isinstance(q, jax.core.Tracer):
            key = tuple(float(c) for c in np.asarray(q))
            if key in self._memo:
                return self._memo[key]
        p = self.wave_vector(q)
        model = pc.f1(self.mesh, ports=_ports(OFFSET + q[2] / self.kappa))
        problem = gfem.Driven(
            self.frequency,
            wave_vector=jnp.stack([p[0], p[1], 0.0 * p[0]]),
            excite=EXCITE,
        )
        out = gfem.solve(model, problem, options=SERIAL).s.values
        if key is not None:
            self._memo[key] = out
        return out

    def s_functional(self, q):
        return jnp.sum(jnp.real(self.w * self.solve(q)))


def test_a_joint_offset_and_wave_vector_gradient_matches_differences_on_f1(slab_mesh):
    # the host de-embeds at the offset's value and the result carries its
    # derivative; the wave vector moves the same factor through gamma: one
    # gradient in both against the difference along the offset alone and
    # along a direction that mixes all three components. The step and gate
    # are the module's (the input is scaled so that its distance to a
    # singularity is 1 or more on every axis, see `_JointCell`). The errors
    # measure 3.5e-12 (the offset) and 1.7e-12 (mixed) and grow 15 and 18
    # times per doubled step: the truncation, under the gate.
    c = _JointCell(slab_mesh)
    q = jnp.zeros(3)
    directions = [np.array([0.0, 0.0, 1.0]), np.array([0.48, 0.64, 0.6])]
    grad = np.asarray(jax.grad(c.s_functional)(q))
    fd = [
        float(derivative(c.s_functional, q, jnp.asarray(d), STEP)) for d in directions
    ]
    base = c.orders(c.k[:2])
    for d in directions:
        for sign in (-2, 2):
            p = np.asarray(c.wave_vector(jnp.asarray(sign * STEP * d)))
            assert c.orders(p) == base
    scale = max(abs(v) for v in fd)
    errors = [
        abs(float(grad @ d) - v) / scale for d, v in zip(directions, fd, strict=True)
    ]
    assert abs(fd[0]) > 0.1 * scale  # the offset alone moves S
    assert max(errors) < GATE, f"joint offset and wave vector: errors {errors}"


# --- the half-space medium's gradient against fourth-order differences ---------------


class _MediumCell(_Cell):
    """f1 with one half-space property as the input (a uniform field on its region)."""

    def __init__(self, mesh, region, prop, *, plain=False, theta=0.0, phi=0.0):
        super().__init__(mesh, theta=theta, phi=phi, offset=0.25 * UM)
        self.region, self.prop, self.plain = region, prop, plain
        self.model = pc.f1(mesh, ports=_ports(0.25 * UM))
        if plain:
            self.k = np.zeros(3)

    def value(self):
        return float(getattr(self.model.materials[self.region], self.prop))

    def _problem(self):
        return gfem.Driven(
            self.frequency,
            wave_vector=None if self.plain else self.k,
            excite=EXCITE,
            keep_fields=F0,
        )

    def solve(self, v):
        model = _uniform(self.model, self.region, **{self.prop: v})
        result = gfem.solve(model, self._problem(), options=SERIAL)
        e = jnp.stack([result.e_field(F0, port).at(PROBES) for port in EXCITE])
        return result.s.values, e, result.s.z_ref

    def orders(self, v):
        model = _uniform(self.model, self.region, **{self.prop: v})
        table = _floquet.order_table(model, self.frequency, [tuple(self.k)], SERIAL)
        return {s: (t.orders, tuple(t.modelled)) for s, t in table.items()}

    def anomaly_distance(self):
        """``L``: the nearest singularity of S in the input, ``min(p, |p - p*_o|)``.

        An order of the face behind ``region`` goes grazing at
        :math:`p^*_o = |\\kappa_{o,t}|^2 / (k_0^2 q)`, q the other property of
        the same medium (the order's gamma^2 is k0^2 eps mu - |kappa_t|^2);
        p = 0 is the other singularity.
        """
        table = _floquet.order_table(
            self.model, self.frequency, [tuple(self.k)], SERIAL
        )
        p = self.value()
        k0 = 2 * np.pi * F0 / const.c
        best = p
        for t in table.values():
            if t.face.region != self.region:
                continue
            other = "mu_r" if self.prop == "eps_r" else "eps_r"
            q = float(getattr(self.model.materials[self.region], other))
            kappa = t.rows.wave_vector
            kt2 = (kappa @ t.face.frame[0]) ** 2 + (kappa @ t.face.frame[1]) ** 2
            star = kt2 / (k0**2 * q)
            best = min(best, np.abs(star - p).min())
        return best

    def s_functional(self, v):
        return jnp.sum(jnp.real(self.w * self.solve(v)[0]))

    def field_functional(self, v):
        return jnp.sum(jnp.real(self.we * self.solve(v)[1]))

    def power_functional(self, v):
        return jnp.sum(self.w2 * jnp.abs(self.solve(v)[0]) ** 2)

    def z_functional(self, v):
        return jnp.sum(self.z * self.solve(v)[2])


def _check_medium(cell: _MediumCell, functional):
    """Relative error of the gradient against the difference, in the medium input."""
    v0 = cell.value()
    h = STEP * cell.anomaly_distance()
    grad = float(jax.grad(functional)(v0))
    fd = derivative(functional, v0, 1.0, h)
    base = cell.orders(v0)
    # the modelled-order set is piecewise constant in the medium: a stencil
    # must not cross a change of it, which the difference would read as a jump
    for sign in (-2, 2):
        assert cell.orders(v0 + sign * h) == base
    assert abs(fd) > 0
    return abs(grad - float(fd)) / abs(float(fd))


MEDIUM_CELLS = {
    "conical": {"theta": pc.F1_THETA, "phi": pc.F1_PHI},
    "plain": {"plain": True},
}


@pytest.mark.parametrize("name", [*FUNCTIONALS, "z_ref"])
@pytest.mark.parametrize("cell", list(MEDIUM_CELLS))
@pytest.mark.parametrize(("region", "prop"), [("air", "eps_r"), ("sub", "mu_r")])
def test_the_half_space_medium_gradient_matches_fourth_order_differences_on_f1(
    slab_mesh, region, prop, cell, name
):
    c = _MediumCell(slab_mesh, region, prop, **MEDIUM_CELLS[cell])
    functional = getattr(c, "z_functional" if name == "z_ref" else FUNCTIONALS[name])
    error = _check_medium(c, functional)
    assert error < GATE, f"{region} {prop} {cell} {name}: error {error}"


def test_the_fixed_angle_chain_through_the_wave_vector_matches_differences(slab_mesh):
    # the angle fixed, the wave vector follows eps_r of the air through
    # bloch_wave_vector (k0 sqrt(eps mu) sin(theta)): the medium's explicit term
    # and the wave-vector term together are the total derivative
    base = pc.f1(slab_mesh)
    base = base.with_material("air", gfem.Material(eps_r=1.2))
    w = np.random.default_rng(7).standard_normal((4, 2)) + 1j * np.random.default_rng(
        8
    ).standard_normal((4, 2))

    def functional(e):
        model = _uniform(base, "air", eps_r=e)
        k = model.bloch_wave_vector("z_max", F0, theta=pc.F1_THETA, phi=pc.F1_PHI)
        problem = gfem.Driven([F0], wave_vector=k, excite=list(EXCITE))
        s = gfem.solve(model, problem, options=SERIAL).s.values
        return jnp.sum(jnp.real(w * s))

    # the order set of the face changes 3e-4 to 1e-3 above eps_r = 1.2 (the (1, 0)
    # order leaves the declared set as it turns evanescent), so the stencil
    # +-2h must stay inside 3e-4: h = 1e-4, asserted below. Truncation
    # (h / L)^4 with L = 1.2 (eps_r = 0) is 1e-17 and round-off 1.5 delta L / h
    # with delta = 2e-15 is 4e-11, both under the gate.
    h = 1e-4
    grad = float(jax.grad(functional)(1.2))
    fd = float(derivative(functional, 1.2, 1.0, h))
    for sign in (-2, 2):
        e = 1.2 + sign * h
        model = _uniform(base, "air", eps_r=e)
        k = model.bloch_wave_vector("z_max", F0, theta=pc.F1_THETA, phi=pc.F1_PHI)
        table = _floquet.order_table(model, [F0], [tuple(np.asarray(k))], SERIAL)
        ref = _floquet.order_table(
            base,
            [F0],
            [
                tuple(
                    np.asarray(
                        base.bloch_wave_vector(
                            "z_max", F0, theta=pc.F1_THETA, phi=pc.F1_PHI
                        )
                    )
                )
            ],
            SERIAL,
        )
        assert {s: t.orders for s, t in table.items()} == {
            s: t.orders for s, t in ref.items()
        }
    assert abs(grad - fd) / abs(fd) < GATE


#: The jitted forward and the `Material` forward run the same operations, so
#: at one thread count they agree exactly (0.0 measured at 1, 2, 4 and 8
#: threads); across thread counts S moves by at most 1.9e-15 relative (the same
#: probe). The gate is max(1e-12, 10 x spread) = max(1e-12, 1.9e-14): 1e-12,
#: the round-off of two different factorizations.
CROSS = 1e-12


def test_a_jitted_uniform_half_space_forward_equals_the_material_forward(slab_mesh):
    model = pc.f1(slab_mesh)
    k = model.bloch_wave_vector("z_max", F0, theta=pc.F1_THETA, phi=pc.F1_PHI)
    problem = gfem.Driven([F0], wave_vector=k, excite=list(EXCITE))
    reference = np.asarray(gfem.solve(model, problem, options=SERIAL).s.values)

    def forward(e):
        field = _uniform(model, "air", eps_r=e)
        return gfem.solve(field, problem, options=SERIAL).s.values

    traced = np.asarray(jax.jit(forward)(1.0))
    assert np.abs(traced - reference).max() / np.abs(reference).max() < CROSS


def test_the_orders_of_a_traced_medium_differentiate_through_gamma_and_index(
    slab_mesh,
):
    # gamma = i beta, beta = sqrt(k0^2 eps mu - |kappa_t|^2) (propagating), and
    # index = sqrt(eps mu) of the specular order behind the air, so
    # d beta / d eps = k0^2 mu / (2 beta)
    # and d index / d eps = sqrt(mu / eps) / 2, closed forms
    model = pc.f1(slab_mesh, ports=_ports(0.0))
    k = model.bloch_wave_vector("z_max", F0, theta=pc.F1_THETA, phi=pc.F1_PHI)
    problem = gfem.Driven([F0], wave_vector=k, excite=list(EXCITE))
    k0 = 2 * np.pi * F0 / const.c

    def orders(e):
        solved = gfem.solve(_uniform(model, "air", eps_r=e), problem, options=SERIAL)
        d = solved.diffraction_orders["R_TE"]
        return d.gamma[0], d.index

    (gamma_grad, index_grad) = (
        jax.grad(lambda e: jnp.imag(orders(e)[0]))(1.0),
        jax.grad(lambda e: orders(e)[1])(1.0),
    )
    beta = float(jnp.imag(orders(1.0)[0]))
    # one multiply and one square root: a few ulp
    assert abs(float(gamma_grad) - k0**2 / (2 * beta)) < 1e-12 * k0**2 / (2 * beta)
    assert abs(float(index_grad) - 0.5) < 1e-14


def _refuses(f1_model, call, who, surface="z_max", region="air"):
    def objective(x):
        call(_uniform(f1_model, region, eps_r=x))
        return x

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=rf"{who}: the medium behind surface '{surface}' \(region '{region}'\) "
        r"is traced by JAX, but ",
    ):
        jax.grad(objective)(1.0)


def test_propagating_orders_refuses_a_traced_medium(f1_model):
    _refuses(
        f1_model,
        lambda m: m.propagating_orders("z_max", F0),
        "Model.propagating_orders",
    )


def test_floquet_ports_refuses_a_traced_medium(f1_model):
    _refuses(
        f1_model,
        lambda m: dif.floquet_ports(m, "z_max", F0),
        "floquet_ports",
    )


def test_angle_sweep_refuses_a_traced_medium_so_emissivity_is_unreachable(f1_model):
    # emissivity reads an AngleSweepResult, which only angle_sweep builds
    _refuses(
        f1_model,
        lambda m: dif.angle_sweep(m, [F0], surface="z_max", theta=[0.1]),
        "angle_sweep",
    )


def test_cell_response_refuses_a_traced_medium(f1_model):
    # its own check of the cell's traced values names the helper before the
    # signature reads the medium
    def objective(x):
        def make_cell(_p, _dp):
            return _uniform(f1_model, "air", eps_r=x)

        dif.cell_response(
            make_cell,
            [0.0],
            frequency=[F0],
            excite=list(EXCITE),
        )
        return x

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=(
            r"cell_response: the cell's design is traced by JAX "
            r"\(make_cell\(p, 0\.0\) returned a model with traced values"
        ),
    ):
        jax.grad(objective)(1.0)


def test_effective_medium_refuses_a_traced_medium(f1_model):
    def call(model):
        solved = gfem.solve(model, PROBLEM_BOTH, options=SERIAL)
        dif.effective_medium(solved, "z_max", "z_min", model=model)

    _refuses(f1_model, call, "effective_medium")


def test_power_balance_reads_the_orders_of_a_traced_medium_on_the_host(f1_model):
    # which orders propagate depends on the medium's value: the completeness
    # check runs on the host, with the values JAX gives it
    def absorptance(x):
        model = _uniform(f1_model, "air", eps_r=x)
        result = gfem.solve(model, PROBLEM, options=P2)
        balance = dif.power_balance(result, "z_max", polarization="TE", model=model)
        return jnp.sum(balance.absorptance)

    value, grad = jax.value_and_grad(absorptance)(1.0)
    eager = dif.power_balance(
        gfem.solve(f1_model, PROBLEM, options=P2),
        "z_max",
        polarization="TE",
        model=f1_model,
    ).absorptance
    # the traced forward is the Material forward to CROSS relative on S, and
    # A = 1 - sum |S|^2 over four rows of modulus at most one moves by at most
    # 2 x 4 x CROSS
    assert float(value) == pytest.approx(float(eager[0]), rel=0, abs=8 * CROSS)
    assert math.isfinite(float(grad))
    # eps 7 in the air: lambda / sqrt(7) = 0.378 um is below the 0.4 um period,
    # so the first orders propagate there, without ports
    with pytest.raises(
        jax.errors.JaxRuntimeError,
        match=re.escape(
            "power_balance: Diffraction order (-1, 0) TE and TM on 'z_max'"
        ),
    ):
        jax.value_and_grad(absorptance)(7.0)


PROBLEM_BOTH = gfem.Driven([F0], excite=list(EXCITE))


# --- normal incidence, an unported order at kappa = 0, and grazing on f2 -------------

F2_EXCITE = ("R0,0_TE", "R0,0_TM")
B1 = 2 * np.pi / (pc.F2_A[0] * UM)


@pytest.fixture(scope="module")
def f2_mesh(tmp_path_factory):
    return pc.f2_mesh(tmp_path_factory.mktemp("f2_wave_vector"))


def _f2_solve(model, p):
    problem = gfem.Driven(
        [F0], wave_vector=jnp.stack([p[0], p[1], 0.0 * p[0]]), excite=F2_EXCITE
    )
    return gfem.solve(model, problem, options=SERIAL).s


def _f2_check(model, functional, p, directions):
    """Relative errors of the gradient at ``p`` against the differences."""
    h = STEP * anomaly_distance(model, [F0], [(p[0], p[1], 0.0)], [1.0])
    p = jnp.asarray(p)
    grad = jax.grad(functional)(p)
    assert np.isfinite(np.asarray(grad)).all()
    grad = np.asarray(grad)
    fd = [derivative(functional, p, jnp.asarray(d), h) for d in directions]
    scale = max(abs(v) for v in fd)
    assert scale > 0
    return [
        abs(float(grad @ d) - v) / scale for d, v in zip(directions, fd, strict=True)
    ]


def test_the_polarization_summed_efficiencies_differentiate_at_normal_incidence(
    f2_mesh,
):
    # At k = 0 the polarization basis of the ported orders is undefined
    # (kappa = 0 for the specular one): S entries jump with the direction of
    # approach, but a power summed over both polarizations in and out does not
    # read the basis, and the traced two-sided branches at kappa = 0 must not
    # leak a NaN into the gradient. The weights are random per (face, order).
    model = pc.f2(f2_mesh)
    names = [p.name for p in model.ports]
    groups: dict = {}
    for i, name in enumerate(names):
        groups.setdefault(name.rsplit("_", 1)[0], []).append(i)
    weight = np.random.default_rng(3).standard_normal(len(groups))

    def efficiencies(p):
        s = _f2_solve(model, p).values[0]
        return sum(
            w * jnp.sum(jnp.abs(s[jnp.asarray(g)]) ** 2)
            for w, g in zip(weight, groups.values(), strict=True)
        )

    directions = [E1, E2, np.array([1.0, 1.0]) / np.sqrt(2)]
    errors = _f2_check(model, efficiencies, np.zeros(2), directions)
    assert max(errors) < GATE, f"errors {errors}"


@pytest.mark.parametrize("direction", ["e1", "e2"])
def test_an_unported_order_at_kappa_zero_leaves_s_differentiable(f2_mesh, direction):
    # k = -b1 puts the (1, 0) order at kappa = 0 on both faces; it is modelled
    # (the forward keeps it as an absorbing row) and has no port, so S has no
    # polarization basis to jump with and matches at the same gate.
    model = pc.f2(f2_mesh, ports=pc.f2_ports(((0, 0),)))
    w = np.random.default_rng(5).standard_normal((1, 4, 2)) + 1j * (
        np.random.default_rng(6).standard_normal((1, 4, 2))
    )

    def functional(p):
        return jnp.sum(jnp.real(w * _f2_solve(model, p).values))

    p = np.array([-B1, 0.0])
    errors = _f2_check(model, functional, p, [DIRECTIONS[direction]])
    assert max(errors) < GATE, f"errors {errors}"


def _grazing_frequency(model):
    """The float frequency at which f2's top (1, 0) order grazes: gamma == 0."""
    f = pc.C0 / (pc.F2_A[0] * UM)  # k0 = |b1| in the air, up to rounding
    for steps in range(64):
        for sign in (1, -1):
            trial = f
            for _ in range(steps):
                trial = np.nextafter(trial, sign * np.inf)
            table = _floquet.order_table(model, [trial], None, SERIAL)["z_max"]
            if table.rows.gamma[0, table.orders.index((1, 0)), 0] == 0:
                return float(trial)
    raise AssertionError("no float frequency grazes")  # pragma: no cover


def test_a_modelled_order_at_exact_grazing_raises_by_name(f2_mesh):
    # gamma = 0 exactly: dgamma = (kappa . u) / gamma is infinite, and the
    # forward holds the order as a constraint row, so the derivative of the
    # wave vector is refused, naming the order and its surface.
    model = pc.f2(f2_mesh)
    grazing = _grazing_frequency(model)
    # the grazing orders are modelled and ported (f2's default ports)
    assert any(p.order == (1, 0) and p.surface == "z_max" for p in model.ports)

    def objective(p):
        problem = gfem.Driven(
            [grazing],
            wave_vector=jnp.stack([p[0], p[1], 0.0 * p[0]]),
            excite=F2_EXCITE,
        )
        return jnp.sum(jnp.abs(gfem.solve(model, problem, options=SERIAL).s.values))

    # raised on the host in the backward pass, inside JAX's runtime error
    with pytest.raises(
        jax.errors.JaxRuntimeError,
        # at k = 0 the (-1, 0) and (1, 0) orders graze together: the first is named
        match=r"(?s)NonDifferentiableError: .*order \((-1|1), 0\) of surface 'z_max'",
    ):
        jax.grad(objective)(jnp.zeros(2))


def test_grazing_names_the_modelled_order_not_an_unmodelled_one(f1_model):
    # an order the solve does not model may graze (gamma = 0, TM lambda
    # infinite) without harm; the refusal names the modelled one that grazes
    table = _floquet.order_table(f1_model, [F0], None, SERIAL)["z_max"]
    first, second = 0, len(table.rows.orders) - 1
    modelled = np.array(table.modelled)
    modelled[first], modelled[second] = False, True
    gamma = np.array(table.rows.gamma)
    gamma[0, [first, second]] = 0.0
    infinite = np.array(table.infinite)
    infinite[0, first, :] = True
    table = dataclasses.replace(
        table,
        rows=dataclasses.replace(table.rows, gamma=gamma),
        modelled=modelled,
        infinite=infinite,
    )
    name = re.escape(str(table.rows.orders[second]))
    with pytest.raises(gfem.NonDifferentiableError, match=rf"order {name} of"):
        order_derivatives(table, [E1])


# --- the nodes of a Floquet face against fourth-order differences (f2, Bloch) ---------

#: The step of the differences on the face's nodes, m: about L / 75 on f2's
#: 0.15 um elements. The fourth-order difference's relative error is
#: h^4 |J^(5)| / (30 |J'|) + 1.5 delta / h, with delta about 2.6e-15 of J (one
#: serial direct solve). Measured on this cell and direction family: 6e-9 of
#: truncation (the smallest derivative, 23, is the one along a tied rim
#: direction) and 5e-8 of round-off at 2.5e-10 m, so 6e-9 at 2e-9 m; the gate is
#: 50 times the sum. The Robin and projection terms of the face cancel by 1e3,
#: so a gate below this would read noise.
NODE_STEP = 2e-9
NODE_GATE = 1e-6


def _f2_value(result):
    """|S|^2 of the -1 transmitted order, a cross-polarized entry, a zero row."""
    s = result.s
    efficiency = jnp.sum(jnp.abs(s["T-1,0_TE", "R0,0_TE"]) ** 2)
    cross = jnp.sum(jnp.real((0.7 - 0.3j) * s["R0,0_TM", "R0,0_TE"]))
    zero = jnp.sum(jnp.abs(s["R1,0_TE", "R0,0_TM"]) ** 2)
    return efficiency + cross + zero


@pytest.fixture(scope="module")
def f2_nodes_cell(tmp_path_factory):
    mesh = pc.f2_mesh(tmp_path_factory.mktemp("f2_nodes"))
    model = pc.floquet_gradient_model(
        mesh, pc.floquet_gradient_design(mesh, np.random.default_rng(30))
    )
    problem = pc.floquet_gradient_problem(model, bloch=True, fixed_angle=False)

    def objective(nodes):
        moved = jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(mesh), [nodes]
        )
        return _f2_value(gfem.solve(model.replace(mesh=moved), problem, options=SERIAL))

    return mesh, objective


@pytest.mark.parametrize(
    ("surface", "rim"), [("z_max", False), ("z_min", True)], ids=["top", "bottom-rim"]
)
def test_the_nodes_of_a_floquet_face_match_fourth_order_differences_on_f2(
    f2_nodes_cell, surface, rim
):
    # in-plane motion of the face's nodes (the interior ones, or the rim's
    # along the rim with the twins together): the Robin term and the
    # projections' transport both move, and the held gradient is off by 1e3
    mesh, objective = f2_nodes_cell
    p = jnp.asarray(mesh.imported_nodes)
    random = np.random.default_rng(5).standard_normal(p.shape)
    d = pc.floquet_face_motion(mesh, surface, random, rim=rim)
    d = d / np.linalg.norm(d)
    grad = np.asarray(jax.grad(objective)(p))
    got = float(np.sum(grad * d))
    errors = []
    for h in (NODE_STEP, NODE_STEP / 2):
        fd = derivative(objective, p, d, h)
        errors.append(abs(got - fd) / abs(fd))
    assert max(errors) < NODE_GATE, f"errors at h and h/2: {errors}"


def test_the_node_gradient_beside_a_dipole_on_a_floquet_cell_is_refused_by_name(
    f2_nodes_cell,
):
    # The dipole column is read on the cell's unpaired space: the probes of the
    # node coordinates would read the solve space's multipliers as unpaired ones.
    mesh, _ = f2_nodes_cell
    model = pc.floquet_gradient_model(
        mesh, pc.floquet_gradient_design(mesh, np.random.default_rng(30))
    )
    base = pc.floquet_gradient_problem(model, bloch=False, fixed_angle=False)
    dipole = gfem.ElectricDipole(
        "d", position=np.array([0.22, 0.13, 0.69]) * UM, moment=(1e-28, 0.0, 0.0)
    )
    problem = gfem.Driven(base.frequency, excite=(), sources=[dipole])

    def objective(nodes):
        moved = jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(mesh), [nodes]
        )
        result = gfem.solve(model.replace(mesh=moved), problem, options=SERIAL)
        return result.emitted_power["d"][0]

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"node coordinates.*ElectricDipole 'd' on a periodic cell",
    ):
        jax.grad(objective)(jnp.asarray(mesh.imported_nodes))


def test_an_exactly_grazing_order_refuses_a_node_gradient_by_name(f2_mesh):
    # gamma = 0 exactly: the TM shift is infinite and the forward holds the
    # order as a constraint row, which the node pass does not differentiate
    model = pc.f2(f2_mesh)
    grazing = _grazing_frequency(model)

    def objective(nodes):
        moved = jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(model.mesh), [nodes]
        )
        problem = gfem.Driven([grazing], excite=F2_EXCITE)
        s = gfem.solve(model.replace(mesh=moved), problem, options=SERIAL).s.values
        return jnp.sum(jnp.abs(s))

    with pytest.raises(
        jax.errors.JaxRuntimeError,
        # at k = 0 the (-1, 0) and (1, 0) orders graze together: the first is named
        match=r"(?s)NotImplementedError: .*TM order \((-1|1), 0\) of surface 'z_max'",
    ):
        jax.grad(objective)(jnp.asarray(model.mesh.imported_nodes))


def test_differentiating_the_slope_again_raises(tmp_path_factory):
    # J = |S|^2 over a slab MaterialField; the solve's backward is a host
    # callback with no forward-mode rule, so the second derivative raises
    # (the first derivative is finite).
    mesh = pc.f1_mesh(tmp_path_factory.mktemp("f1_second"), (2, 2, 2, 2))
    model = pc.f1(mesh)
    n = len(model.mesh.elements("slab"))
    problem = gfem.Driven([pc.F1_FREQUENCY], excite=["R_TE"])
    options = gfem.SolverOptions(order=1, threads=1, linear_solver="direct")

    def objective(scale):
        field = gfem.MaterialField(eps_r=scale * jnp.full(n, 4.0))
        s = gfem.solve(model.with_material("slab", field), problem, options=options).s
        return jnp.abs(s["T_TE", "R_TE"][0]) ** 2

    assert np.isfinite(float(jax.grad(objective)(1.0)))
    with pytest.raises(Exception):  # noqa: B017 - the exception type is not part of the contract
        jax.grad(jax.grad(objective))(1.0)


# --- the orders of a traced loss carry the loss --------------------------------------

#: Silicon behind the "z_min" face of a flat cell: eps 11.7, 30 degrees from the air.
SI_EPS = 11.7
SI_THETA = math.radians(30.0)


@pytest.fixture(scope="module")
def si_mesh(tmp_path_factory):
    layers = [("si", 0.3, 6), ("air", 0.3, 3)]
    return pc.flat_cell_mesh(tmp_path_factory.mktemp("si_cell"), layers, 4)


def _si_cell(mesh, eps=SI_EPS, phi=0.0, **loss):
    """``(model, problem)``: air over silicon with every modelled order declared."""
    bare = gfem.Model(
        mesh,
        materials={"si": gfem.Material(eps_r=eps, **loss), "air": gfem.Material()},
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
        ],
        ports=[],
    )
    k = bare.bloch_wave_vector("z_max", F0, theta=SI_THETA, phi=phi)
    ports = [
        port
        for surface in ("z_max", "z_min")
        for port in gfem.diffraction.floquet_ports(
            bare, surface, F0, wave_vector=k, options=P2
        )
    ]
    problem = gfem.Driven(
        [F0],
        wave_vector=k,  # ty: ignore[invalid-argument-type]
        excite=["z_max (0, 0) TE"],
    )
    return bare.replace(ports=ports), problem


#: The loss leaves of a uniform field and a value of each that makes the silicon
#: absorb: eps'' = tan_delta eps_r = 0.585, and sigma / (eps_0 omega) = 0.06.
LOSS_LEAVES = {"tan_delta": 0.05, "conductivity": 1e3}


@pytest.mark.parametrize("name", list(LOSS_LEAVES))
def test_the_orders_of_a_traced_loss_carry_the_loss(si_mesh, name):
    value = LOSS_LEAVES[name]
    model, problem = _si_cell(si_mesh, **{name: value})
    held = gfem.solve(model, problem, options=P2).diffraction_orders

    def traced(x):
        m = _uniform(model, "si", **{name: x})
        return gfem.solve(m, problem, options=P2).diffraction_orders

    jitted = jax.jit(traced)(value)
    assert held.keys() == jitted.keys()
    seen = set()
    for port, want in held.items():
        got = jitted[port]
        # the same square roots of the same operands on NumPy and on XLA: a few
        # ulps (2.2e-16) of |gamma^2| / (|kappa|^2 + |k|^2) at worst a factor
        # 10 of conditioning, so 1e-12 leaves 400x
        for field in ("index", "gamma", "wave_vector", "theta", "phi"):
            np.testing.assert_allclose(
                np.asarray(getattr(got, field)),
                np.asarray(getattr(want, field)),
                rtol=1e-12,
                atol=0,
                err_msg=f"{port}.{field}",
            )
        np.testing.assert_array_equal(got.propagating, want.propagating)
        np.testing.assert_array_equal(got.reads, want.reads)
        seen.add(bool(np.asarray(want.reads)[0]) and port.startswith("z_min"))
    # the silicon's index is complex: the leaves are not the lossless ones
    index = jitted["z_min (0, 0) TE"].index
    assert np.asarray(index).ravel()[0].imag < -1e-3
    assert True in seen


@pytest.mark.parametrize("name", list(LOSS_LEAVES))
def test_the_orders_of_a_traced_loss_differentiate_with_the_loss(si_mesh, name):
    # eps = eps_r (1 - i tan_delta) - i sigma / (eps_0 omega), so with
    # gamma = sqrt(kappa^2 - k0^2 eps) and n = sqrt(eps)
    # d gamma / d eps = -k0^2 / (2 gamma) and d n / d eps = 1 / (2 n), times
    # d eps / d tan_delta = -i eps_r or d eps / d sigma = -i / (eps_0 omega).
    value = LOSS_LEAVES[name]
    model, problem = _si_cell(si_mesh, **{name: value})
    k0 = 2 * np.pi * F0 / const.c
    kappa = float(np.linalg.norm(np.asarray(problem.wave_vector)))
    deps = (
        -1j * SI_EPS
        if name == "tan_delta"
        else -1j / (const.epsilon_0 * 2 * np.pi * F0)
    )
    eps = (
        SI_EPS * (1 - 1j * LOSS_LEAVES["tan_delta"])
        if name == "tan_delta"
        else (SI_EPS - 1j * value / (const.epsilon_0 * 2 * np.pi * F0))
    )
    gamma = np.sqrt(kappa**2 - k0**2 * eps + 0j)
    want = {
        "gamma": -(k0**2) / (2 * gamma) * deps,
        "index": 1 / (2 * np.sqrt(eps)) * deps,
    }

    def leaf(x, field):
        m = _uniform(model, "si", **{name: x})
        order = gfem.solve(m, problem, options=P2).diffraction_orders["z_min (0, 0) TE"]
        return jnp.ravel(getattr(order, field))[0]

    for field, expected in want.items():
        # JAX's gradient of a real function of a complex output is
        # Re(ct dy/dx) with ct = 1 or -i: the real and imaginary parts
        re = jax.grad(lambda x, f=field: jnp.real(leaf(x, f)))(value)
        im = jax.grad(lambda x, f=field: jnp.imag(leaf(x, f)))(value)
        # a few multiplications and one division on O(1)-conditioned operands
        # (|gamma|^2 / |kappa^2 - k^2| = 1): 1e-12 leaves a few hundred ulps
        assert float(re) == pytest.approx(expected.real, rel=1e-12, abs=0)
        assert float(im) == pytest.approx(expected.imag, rel=1e-12, abs=0)


#: The parts of the transmitted order a loss leaf moves: gamma (attenuation and
#: phase), the complex index and the polar angle.
ORDER_PARTS = (
    ("gamma", jnp.real),
    ("gamma", jnp.imag),
    ("index", jnp.real),
    ("index", jnp.imag),
    ("theta", jnp.real),
)


@pytest.mark.parametrize("name", list(LOSS_LEAVES))
def test_the_orders_of_a_lossy_half_space_match_differences_in_its_loss(si_mesh, name):
    # Inside the lossy set the orders are smooth in the loss. With
    # u = tan_delta + sigma / (eps_0 omega eps_r), gamma^2 = kappa^2 -
    # k0^2 eps_r (1 - i u) vanishes at u = -i (1 - sin^2(theta) / eps_r)
    # (kappa = k0 sin(theta) from the air), and the index sqrt(eps_r (1 - i u))
    # branches at u = -i: L = 1 - sin^2(30 deg) / 11.7 = 0.98 in u, times
    # eps_0 omega eps_r in sigma. theta = arctan2(|kappa|, Im gamma) is
    # real-analytic in gamma, on the same scale. The fourth-order difference at
    # h = 1e-3 L truncates at about (h / L)^4 |f| / |f'| <= 1e-12 * 1e3 relative
    # (|f| / (L |f'|) is largest, about 1e3, for Re(index) and theta under the
    # conductivity: they move as u / 4 with u = 5e-3 there), and its samples
    # u0 +- 2h stay inside the lossy set. The orders are closed forms (no solve
    # noise): the round-off 1.5 delta |f| / (h |f'|) with delta = 2.2e-16 is
    # at most 3e-10. Measured at most 1.1e-10 (theta under the conductivity),
    # the same at h / 2, so round-off; the gate 1e-8 leaves about 90x.
    value = LOSS_LEAVES[name]
    model, problem = _si_cell(si_mesh, **{name: value})
    length = 1 - math.sin(SI_THETA) ** 2 / SI_EPS
    if name == "conductivity":
        length *= const.epsilon_0 * 2 * np.pi * F0 * SI_EPS
    h = 1e-3 * length

    def parts(x):
        m = _uniform(model, "si", **{name: x})
        orders = gfem.solve(m, problem, options=P2).diffraction_orders
        order = orders["z_min (0, 0) TE"]
        return jnp.stack(
            [part(jnp.ravel(getattr(order, leaf))[0]) for leaf, part in ORDER_PARTS]
        )

    grads = np.asarray(jax.jacrev(parts)(value))
    samples = [np.asarray(parts(value + k * h)) for k in (-2, -1, 1, 2)]
    fd = (8 * (samples[2] - samples[1]) - (samples[3] - samples[0])) / (12 * h)
    for (leaf, part), got, want in zip(ORDER_PARTS, grads, fd, strict=True):
        what = f"{part.__name__}({leaf})"
        # every part moves with the loss: none is a dropped dependence
        assert abs(want) > 0, what
        assert got == pytest.approx(want, rel=1e-8, abs=0), what


@pytest.mark.parametrize("leaf", ["gamma", "index", "theta"])
def test_the_orders_refuse_a_loss_at_zero_loss_by_name_on_the_host(f1_model, leaf):
    # At zero loss a propagating order's gamma^2 = kappa^2 - k0^2 eps sits on the
    # cut of its root: i beta on the lossy side, -i beta on the gain side, so
    # gamma and theta = arctan2(|kappa|, Im gamma) (0 or pi at normal
    # incidence) jump; the index differentiates two-sidedly but reads the loss
    # like them. Each is refused, never a silent zero.
    def objective(x):
        model = _uniform(f1_model, "sub", tan_delta=x)
        order = gfem.solve(model, PROBLEM, options=P2).diffraction_orders["T_TE"]
        return jnp.sum(jnp.real(jnp.asarray(getattr(order, leaf))))

    with pytest.raises(
        jax.errors.JaxRuntimeError,
        match=(
            r"NonDifferentiableError: the tan_delta of region 'sub', the "
            r"half-space behind Floquet surface 'z_min', has no derivative "
            r"where the medium does not lose at every frequency"
        ),
    ):
        jax.grad(objective)(0.0)


def test_a_jitted_order_refuses_a_complex_eps_at_zero_loss_by_name(f1_model):
    # a complex eps_r moved along i leaves the passive set at zero loss too;
    # the refusal reads the values on the host, so it holds under jax.jit
    def objective(eps):
        model = _uniform(f1_model, "sub", eps_r=eps)
        order = gfem.solve(model, PROBLEM, options=P2).diffraction_orders["T_TE"]
        return jnp.sum(jnp.imag(order.gamma))

    with pytest.raises(
        jax.errors.JaxRuntimeError,
        match=r"NonDifferentiableError: the eps_r of region 'sub', the half-space",
    ):
        jax.jit(jax.grad(objective))(jnp.asarray(pc.F1_EPS_SUB + 0j))


# --- a lossy half-space medium against fourth-order differences ---------------------

#: T1's silicon, eps = 18.4246 (1 - i tan_delta) with eps'' = 0.6242.
T1_EPS = 18.4246
T1_TAN = 0.6242 / T1_EPS
#: A silicon-like half-space medium under F2: eps_r 11.7 with a loss tangent
#: and a conductivity (eps'' = 11.7 * 0.05 + sigma / (eps_0 omega) = 0.585 + 0.06).
F2_SI: dict[str, float] = {"eps_r": 11.7, "tan_delta": 0.05, "conductivity": 1e3}
#: The same medium as one complex permittivity (a complex leaf).
F2_SI_COMPLEX = 11.7 - 0.6j
#: Oblique, conical incidence from the air (rad) on both cells.
LOSSY_THETA, LOSSY_PHI = math.radians(30.0), math.radians(20.0)


class _LossyCell:
    """A cell behind a lossy half-space medium: S of the declared orders.

    ``build(x)`` gives the ``(model, in-plane wave vector)`` of the input
    ``x``. The functionals are a real part and a power of S with fixed random
    weights, the cost of one solve shared between them.
    """

    def __init__(self, model, k, *, excite, frequency, fixed_angle=False):
        self.model = model
        self.k = np.asarray(k)[:2]
        self.excite, self.frequency, self.fixed_angle = excite, frequency, fixed_angle
        self._memo: dict = {}
        shape = np.asarray(self._solve(model, self.k)).shape
        rng = np.random.default_rng(11)
        self.w = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        self.w2 = rng.standard_normal(shape)

    def _solve(self, model, k):
        problem = gfem.Driven(
            self.frequency,
            wave_vector=jnp.stack([k[0], k[1], 0.0 * k[0]]),  # ty: ignore[invalid-argument-type]
            wave_vector_frequency=F0 if self.fixed_angle else None,
            excite=self.excite,
        )
        return gfem.solve(model, problem, options=SERIAL).s.values

    def s_at(self, build, x):
        key = None
        if not isinstance(x, jax.core.Tracer):  # ty: ignore[possibly-missing-submodule]
            key = tuple(complex(c) for c in np.atleast_1d(np.asarray(x)))
            if key in self._memo:
                return self._memo[key]
        s = self._solve(*build(x))
        if key is not None:
            self._memo[key] = s
        return s

    def functional(self, build, kind):
        if kind == "s":
            return lambda x: jnp.sum(jnp.real(self.w * self.s_at(build, x)))
        return lambda x: jnp.sum(self.w2 * jnp.abs(self.s_at(build, x)) ** 2)

    def tables(self, build, x):
        """The order tables of the concrete input ``x``, and each frequency's scale."""
        model, k = build(x)
        scale = [f / F0 if self.fixed_angle else 1.0 for f in self.frequency]
        ks = [(s * k[0], s * k[1], 0.0) for s in scale]
        table = _floquet.order_table(model, self.frequency, ks, SERIAL)
        return table, np.asarray(scale)

    def orders(self, build, x):
        table, _ = self.tables(build, x)
        return {s: (t.orders, tuple(t.modelled)) for s, t in table.items()}


def _kappa_length(cell, build, x):
    """``L`` for the in-plane wave vector: ``min(k0, min |gamma|^2 / |k|)``.

    The curvature scale of gamma(kappa) over the modelled orders in both
    media, both polarizations and every frequency, in the input's units (a
    frequency below ``F0`` at a fixed angle divides by ``f / F0``). It stays
    finite where the medium absorbs.
    """
    table, scale = cell.tables(build, x)
    best = 2 * np.pi * F0 / const.c
    for t in table.values():
        gamma = np.abs(t.exterior.gamma[:, t.modelled]) ** 2
        k = np.abs(t.rows.wavenumber)[:, None, None]
        best = min(best, float((gamma / k / scale[:, None, None]).min()))
    return best


def _leaf_length(cell, build, x, region, prop, *, direction=1.0):
    r"""``L`` for a leaf of the half-space medium: the distance to its singularities.

    :math:`\varepsilon` is linear in each leaf, so the leaf's complex plane
    holds the zero of the leaf (zero loss, or zero permittivity) and the
    light line of each modelled order, at
    :math:`\varepsilon^\star=\kappa_t^2/(k_0^2\mu)`: a distance
    :math:`|\varepsilon-\varepsilon^\star|/|d\varepsilon/dp|` from the leaf. An
    interior leaf (``region`` not behind a face) has the zero only.
    """
    table, _ = cell.tables(build, x)
    best = abs(complex(x))
    for t in table.values():
        if t.face.region != region:
            continue
        f = np.asarray(cell.frequency)
        eps, mu = t.face.values(f)
        d_eps, _ = t.face.value_tangent(prop, f, direction)
        kappa = t.rows.wave_vector
        kt2 = (kappa @ t.face.frame[0]) ** 2 + (kappa @ t.face.frame[1]) ** 2
        k0 = (2 * np.pi * f / const.c)[:, None]
        star = kt2 / (k0**2 * np.real(mu)[:, None])
        distance = np.abs(eps[:, None] - star) / np.abs(d_eps)[:, None]
        modelled = kt2[:, t.modelled] > 0
        best = min(best, float(distance[:, t.modelled][modelled].min()))
    return best


def _check_lossy(cell, build, x0, directions, h, *, kind):
    """Errors of the gradient against the differences at ``h`` and ``h / 2``."""
    functional = cell.functional(build, kind)
    grad = jax.grad(functional)(x0)
    assert np.isfinite(np.asarray(grad)).all()
    base = cell.orders(build, x0)
    out = []
    for step in (h, h / 2):
        fd = [derivative(functional, x0, d, step) for d in directions]
        got = [float(jnp.real(jnp.sum(jnp.asarray(grad) * d))) for d in directions]
        scale = max(abs(v) for v in fd)
        assert scale > 0
        # the modelled orders are piecewise constant in the input: a stencil
        # must not cross a change of them, which the difference would read as a jump
        for d in directions:
            for sign in (-2, 2):
                assert cell.orders(build, x0 + sign * step * d) == base
        out.append(max(abs(a - b) / scale for a, b in zip(got, fd, strict=True)))
    return out


def _assert_converged(errors, label):
    """The gate at both steps, ``h`` and ``h / 2``.

    The error model a t^4 + 1.5 delta / t (t = h / L, delta = 2e-15 serial)
    gives 1.5e-12 at ``h`` and 3e-12 at ``h / 2`` for an objective that
    changes by its own size over L. The objective here is a few tens of times
    better conditioned than that bound's unit (the derivative of a power over
    a sum of terms that nearly cancel), and what the two steps show is
    round-off (measured 2.5e-11 and 1.2e-10 at worst), not truncation, which
    would drop 16-fold with ``h``: a wrong term is flat in h near 1e-3 or more,
    the gate is 1e-8, and both steps sit under it by two decades.
    """
    assert max(errors) < GATE, f"{label}: errors at h and h / 2 {errors}"


@pytest.fixture(scope="module")
def t1_cell(si_mesh):
    """F1: T1's silicon behind the bottom face, oblique and conical from the air."""
    model, problem = _si_cell(si_mesh, eps=T1_EPS, phi=LOSSY_PHI, tan_delta=T1_TAN)
    k = np.asarray(problem.wave_vector)
    excite = ["z_max (0, 0) TE", "z_max (0, 0) TM"]
    return model, k, excite


def _t1_cells(t1_cell):
    model, k, excite = t1_cell
    return {
        "plain": _LossyCell(model, k, excite=excite, frequency=[F0]),
        "fixed_angle": _LossyCell(
            model, k, excite=excite, frequency=[F0, 0.9 * F0], fixed_angle=True
        ),
    }


@pytest.mark.parametrize("kind", ["s", "power"])
@pytest.mark.parametrize("cell", ["plain", "fixed_angle"])
def test_the_wave_vector_gradient_over_a_lossy_silicon_matches_differences(
    t1_cell, cell, kind
):
    c = _t1_cells(t1_cell)[cell]

    def build(p):
        return c.model, p

    length = _kappa_length(c, build, c.k)
    directions = [np.array([0.6, 0.8])] if cell == "fixed_angle" else [E1, E2]
    errors = _check_lossy(c, build, c.k, directions, STEP * length, kind=kind)
    _assert_converged(errors, f"{cell} {kind}")


@pytest.mark.parametrize("kind", ["s", "power"])
def test_the_real_eps_of_a_lossy_silicon_matches_differences(t1_cell, kind):
    c = _t1_cells(t1_cell)["plain"]

    def build(e):
        return _uniform(c.model, "si", eps_r=e), c.k

    length = _leaf_length(c, build, T1_EPS, "si", "eps_r")
    errors = _check_lossy(c, build, T1_EPS, [1.0], STEP * length, kind=kind)
    _assert_converged(errors, f"eps_r {kind}")


@pytest.fixture(scope="module")
def f2_lossy(f2_mesh):
    """F2 on a silicon-like half-space medium, oblique and conical from the air."""
    sub = gfem.Material(**F2_SI)  # ty: ignore[invalid-argument-type]
    model = pc.f2(f2_mesh).with_material("sub", sub)
    k = np.asarray(
        model.bloch_wave_vector("z_max", F0, theta=LOSSY_THETA, phi=LOSSY_PHI)
    )
    return _LossyCell(model, k, excite=list(F2_EXCITE), frequency=[F0])


def _leaf_build(cell, region, prop):
    def build(x):
        return _uniform(cell.model, region, **{prop: x}), cell.k

    return build


def test_the_wave_vector_gradient_over_a_lossy_f2_matches_differences(f2_lossy):
    c = f2_lossy

    def build(p):
        return c.model, p

    length = _kappa_length(c, build, c.k)
    for kind in ("s", "power"):
        errors = _check_lossy(c, build, c.k, [E1, E2], STEP * length, kind=kind)
        _assert_converged(errors, f"kappa {kind}")


@pytest.mark.parametrize(
    ("region", "prop"),
    [("sub", "tan_delta"), ("sub", "conductivity"), ("ridge", "eps_r")],
)
def test_a_real_leaf_of_a_lossy_f2_matches_differences(f2_lossy, region, prop):
    # the loss leaves of the half-space medium, and the ridge's eps_r inside the
    # cell, which reaches the orders only through the field the ports read
    c = f2_lossy
    build = _leaf_build(c, region, prop)
    x0 = float(getattr(c.model.materials[region], prop))
    length = _leaf_length(c, build, x0, region, prop)
    if region == "ridge":
        # the ridge's permittivity meets the cell's own resonances, not only
        # the orders' singularities. Measured at L = 4 (h = 8e-3): errors
        # 1.7e-7 then 1.1e-8 at h / 2, a ratio 16 = 2^4, so the error is the
        # truncation a h^4 with a = 1.7e-7 / (8e-3)^4 ~ 41. At L = 0.5
        # (h = 1e-3) it is ~ 4e-11, far under the 1e-8 gate, while the
        # round-off 1.5 delta / h stays near 1e-9 at the threaded delta
        length = min(length, 0.5)
    for kind in ("s", "power"):
        errors = _check_lossy(c, build, x0, [1.0], STEP * length, kind=kind)
        _assert_converged(errors, f"{region}.{prop} {kind}")


def test_a_complex_eps_of_a_lossy_f2_matches_differences_along_one_and_i(f2_lossy):
    # JAX's gradient over a complex leaf is dJ/dx - i dJ/dy: the real and the
    # imaginary parts of eps_r are checked apart, each at its own step
    c = f2_lossy
    base = c.model.with_material("sub", gfem.Material(eps_r=F2_SI["eps_r"]))
    cell = _LossyCell(
        base, c.k, excite=c.excite, frequency=c.frequency, fixed_angle=False
    )
    build = _leaf_build(cell, "sub", "eps_r")
    for direction in (1.0, 1j):
        length = _leaf_length(
            cell, build, F2_SI_COMPLEX, "sub", "eps_r", direction=direction
        )
        for kind in ("s", "power"):
            errors = _check_lossy(
                cell, build, F2_SI_COMPLEX, [direction], STEP * length, kind=kind
            )
            _assert_converged(errors, f"eps_r along {direction} {kind}")


# --- F3: a film on glass under F2, against fourth-order differences -------------------

#: F3's stack beyond the substrate face (z_min): the face layer (the substrate,
#: eps 2.25) continues `F3_T0` below the face, then a film of eps 4 of
#: `F3_FILM`, then a half-space medium of eps 1. 25 degrees puts no order's
#: in-plane wave number inside the film's guided window (1.5 k0 to 2 k0) or on a
#: medium's light line: the nearest are (-3, 0) at 2.077 k0 and (2, 0) at 2.09 k0
#: against the film's 2 k0, and (1, 0), (-2, 0) at 1.25 k0 against 1.5 k0.
F3_T0, F3_FILM = 0.1 * UM, 0.15 * UM
F3_THETA = math.radians(25.0)
F3_EXCITE = ("z_max (0, 0) TE", "z_min (0, 0) TE")


def _f3_layers():
    return [
        gfem.Material(eps_r=1.0),
        gfem.Material(eps_r=4.0),
        gfem.Material(eps_r=pc.F1_EPS_SUB),
    ]


class _F3Cell:
    """F3 at the design point: its solves, memoized, and one functional of S.

    The design is ``(kappa_x, planes, dz)``: the Bloch wave vector's x
    component (rad/m), the two interfaces' heights (m, the film's far side
    first) and a rigid motion of the substrate face's nodes along z (m).
    """

    def __init__(self, mesh, t0=F3_T0):
        layers = _f3_layers()
        self.layers = layers
        self.planes0 = np.array([-(t0 + F3_FILM), -t0])
        base = pc.f2(mesh, ports=[])
        first = base.replace(
            background=gfem.Background(layers, interfaces=self.planes0)
        )
        self.k = np.asarray(first.bloch_wave_vector("z_max", F0, theta=F3_THETA))
        ports = [
            port
            for surface in ("z_max", "z_min")
            for port in dif.floquet_ports(
                first, surface, F0, wave_vector=self.k, options=SERIAL
            )
        ]
        self.model = base.replace(ports=ports)
        self.mesh = mesh
        self.face = np.flatnonzero(np.asarray(mesh.imported_nodes)[:, 2] == 0.0)
        rng = np.random.default_rng(11)
        shape = (len(ports), len(F3_EXCITE))
        self.w = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        self.w2 = rng.standard_normal(shape)
        self._memo: dict = {}

    def solve(self, kx, planes, dz):
        key = None
        if not any(isinstance(v, jax.core.Tracer) for v in (kx, planes, dz)):
            key = (float(kx), tuple(map(float, planes)), float(dz))
            if key in self._memo:
                return self._memo[key]
        nodes = jnp.asarray(self.model.mesh.nodes).at[self.face, 2].add(dz)
        moved = jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(self.model.mesh), [nodes]
        )
        # one replace: the face and the planes move together, so the face is
        # never checked against the planes of another design
        model = self.model.replace(
            mesh=moved, background=gfem.Background(self.layers, interfaces=planes)
        )
        problem = gfem.Driven(
            F0,
            wave_vector=jnp.stack([kx, jnp.asarray(self.k[1]), 0.0 * kx]),
            excite=list(F3_EXCITE),
        )
        s = gfem.solve(model, problem, options=SERIAL).s.values[0]
        out = jnp.sum(jnp.real(self.w * s)) + jnp.sum(self.w2 * jnp.abs(s) ** 2)
        if key is not None:
            self._memo[key] = out
        return out

    def x0(self):
        return jnp.asarray(self.k[0]), jnp.asarray(self.planes0), jnp.asarray(0.0)

    def table(self):
        """The substrate face's order table at the design point."""
        model = self.model.replace(
            background=gfem.Background(self.layers, interfaces=self.planes0)
        )
        k = [(self.k[0], self.k[1], 0.0)]
        return _floquet.order_table(model, [F0], k, SERIAL)["z_min"]

    @staticmethod
    def media(table):
        """``(kappa, k0, eps)``: the orders' in-plane wave numbers, k0, and the
        permittivity of the face's medium and of each layer beyond it."""
        kappa = table.exterior_inputs[0][0]
        k0 = table.exterior_inputs[1][0]
        eps = np.real([table.exterior_inputs[2][0], *table.layers[0][0][0]])
        return kappa, k0, eps

    def length_k(self, table):
        """L for the wave vector: the nearest of a medium's k and an order's kappa."""
        kappa, k0, eps = self.media(table)
        waves = k0 * np.sqrt(eps)
        return float(np.abs(waves[None, :] - kappa[:, None]).min())

    def length_height(self, table):
        r"""L for a height: :math:`1/(2\max|\gamma_j|)` over media and orders.

        S carries :math:`e^{\pm2\gamma_jt_j}` of each medium, so the length of its
        phase is :math:`1/(2|\gamma|)`; a guided pole is none of them (no order
        inside the film's window, `F3_THETA`).
        """
        kappa, k0, eps = self.media(table)
        gamma = np.sqrt(np.abs(kappa[:, None] ** 2 - k0**2 * eps[None, :]))
        return 1.0 / (2.0 * float(gamma.max()))


@pytest.fixture(scope="module")
def f3_cell(tmp_path_factory):
    return _F3Cell(pc.f2_mesh(tmp_path_factory.mktemp("f3")))


@pytest.fixture(scope="module")
def f3_gradient(f3_cell):
    x0 = f3_cell.x0()
    grad = jax.grad(f3_cell.solve, argnums=(0, 1, 2))(*x0)
    return [np.asarray(g) for g in grad]


def _f3_fd(cell, along, h):
    """Fourth-order difference along ``along`` (a function of the step) at h."""
    return derivative(lambda t: cell.solve(*along(t)), jnp.asarray(0.0), 1.0, h)


def _f3_along(cell, kappa=0.0, planes=(0.0, 0.0), dz=0.0):
    x0 = cell.x0()
    d = (kappa, np.asarray(planes, float), dz)

    def move(t):
        return (x0[0] + t * d[0], x0[1] + t * jnp.asarray(d[1]), x0[2] + t * d[2])

    return move


# The error of a fourth-order difference of step h is a t^4 + 1.5 delta / t, with
# t = h / L (L the scale of each input below), a ~ 0.64 and delta 2e-15 on one
# serial thread: at STEP t = 2e-3 the truncation is 1e-11 and the round-off
# 1.5e-12, both under the 1e-8 gate relative to the gradient's largest entry.
def test_the_wave_vector_gradient_over_a_film_matches_differences(f3_cell, f3_gradient):
    length = f3_cell.length_k(f3_cell.table())
    fd = _f3_fd(f3_cell, _f3_along(f3_cell, kappa=1.0), STEP * length)
    assert abs(float(f3_gradient[0]) - fd) < GATE * abs(fd)


@pytest.mark.parametrize("plane", [0, 1], ids=["far side of the film", "face layer"])
def test_a_film_interface_height_matches_differences(f3_cell, f3_gradient, plane):
    table = f3_cell.table()
    d = np.zeros(2)
    d[plane] = 1.0
    fd = _f3_fd(
        f3_cell, _f3_along(f3_cell, planes=d), STEP * f3_cell.length_height(table)
    )
    scale = max(abs(f3_gradient[1]))
    assert abs(float(f3_gradient[1][plane]) - fd) < GATE * scale


def test_a_translation_of_the_face_matches_differences_and_needs_both_terms(
    f3_cell, f3_gradient
):
    # the full gradient of the face's height: the node term (the face's
    # projections follow the nodes) plus the term of the film's distance to it,
    # which is minus the sum of the interfaces' (sliding the stack with the face
    # leaves every length alone)
    table = f3_cell.table()
    h = STEP * f3_cell.length_height(table)
    fd = _f3_fd(f3_cell, _f3_along(f3_cell, dz=1.0), h)
    total = float(f3_gradient[2])
    assert abs(total - fd) < GATE * abs(fd)
    height = -float(f3_gradient[1].sum())
    node = total - height
    # each term alone is far from the difference: dropping either fails
    assert abs(height) > 1e-2 * abs(fd)
    assert abs(node) > 1e-2 * abs(fd)
    # the node term alone is the derivative of the face moved with the whole
    # stack, computed without the interface terms
    slide = _f3_along(f3_cell, planes=(1.0, 1.0), dz=1.0)
    together = _f3_fd(f3_cell, slide, h)
    assert abs(node - together) < GATE * max(abs(node), abs(together))


@pytest.fixture(scope="module")
def f3_flush(f3_cell):
    """The film cell with the film's interface on the face (the face layer's rest 0)."""
    return _F3Cell(f3_cell.mesh, t0=0.0)


def test_a_plane_on_the_face_with_held_nodes_is_refused_by_name(f3_flush):
    x0 = f3_flush.x0()
    with pytest.raises(
        jax.errors.JaxRuntimeError,
        match=r"NonDifferentiableError: gfem cannot differentiate a Driven solve "
        r"with respect to the background stack's planes with the mesh nodes held: "
        r"a plane lies on the face of Floquet surface 'z_min'",
    ):
        jax.grad(f3_flush.solve, argnums=1)(*x0)


def test_a_plane_moved_with_the_face_keeps_its_place_and_differentiates(f3_flush):
    # the plane and the face's nodes move together: the face layer's rest stays
    # 0, and the gradient is that of the joint motion, whose derivative has no
    # one-sided part
    x0 = f3_flush.x0()
    _, g_planes, g_dz = jax.grad(f3_flush.solve, argnums=(0, 1, 2))(*x0)
    table = f3_flush.table()
    h = STEP * f3_flush.length_height(table)
    joint = _f3_along(f3_flush, planes=(0.0, 1.0), dz=1.0)
    fd = _f3_fd(f3_flush, joint, h)
    got = float(g_planes[1] + g_dz)
    assert abs(got - fd) < GATE * abs(fd)
