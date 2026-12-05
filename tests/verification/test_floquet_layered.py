"""A Floquet face in front of a layered exterior, against closed forms and meshes.

T3: a flat cell whose bottom face looks into a stack of films ending in a
half-space medium, against the Airy form `periodic_cases.airy` with the last
thickness 0 (the port of the half-space medium sits on its interface): a
lossless film, a lossy film, Brewster incidence, total internal reflection and
frustrated total internal reflection, the face layer's rest `t0` zero and
positive, excited from either side. T4 meshes the exterior and compares.

Each discretization tolerance is 10 times the error measured on the lossless
baseline: the same cell and order with no stack, against its own closed form.
"""

import math
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pytest
from finite_differences import derivative

import gfem
from gfem import _floquet
from gfem._floquet_exterior import exterior_scalars

F = pc.F1_FREQUENCY
UM = pc.UM
OPTIONS = gfem.SolverOptions(order=3)
#: The two layers of the cell, um, three cells each (h about lambda / 3 at eps 1;
#: the fields are plane waves, so the cell resolves them to the baseline error).
D_LO, H_HI = 0.3, 0.3
CELLS = 3
LATERAL_CELLS = 2
POLARIZATIONS = ("TE", "TM")


def _cell(directory):
    layers = [("lo", D_LO, CELLS), ("hi", H_HI, CELLS)]
    return pc.flat_cell_mesh(directory, layers, LATERAL_CELLS)


def _model(mesh, face_eps, background=None):
    face = gfem.Material(eps_r=face_eps)
    return gfem.Model(
        mesh,
        materials={"lo": face, "hi": face},
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
        ],
        ports=[],
        background=background,
    )


def _stack(face_eps, films, half_space, t0):
    """The background beyond the bottom face, from the half-space medium up.

    ``films`` lists ``(eps_r, tan_delta, thickness um)`` from the face
    outward; the face layer continues ``t0`` um below the face.
    """
    materials = [gfem.Material(eps_r=half_space)]
    materials += [gfem.Material(eps_r=e, tan_delta=td) for e, td, _ in films[::-1]]
    materials += [gfem.Material(eps_r=face_eps)]
    lengths = [t0] + [t for _, _, t in films]
    planes = -np.cumsum(lengths)[::-1] * UM
    return gfem.Background(materials, interfaces=planes)


def _declare(model, theta):
    k = model.bloch_wave_vector("z_max", F, theta=math.radians(theta))
    ports = [
        port
        for surface in ("z_max", "z_min")
        for port in gfem.diffraction.floquet_ports(
            model, surface, F, wave_vector=k, options=OPTIONS
        )
    ]
    return model.replace(ports=ports), k


def _solve(model, k, pol):
    excite = [f"{surface} (0, 0) {pol}" for surface in ("z_max", "z_min")]
    problem = gfem.Driven(frequency=F, wave_vector=k, excite=excite)
    return gfem.solve(model, problem, options=OPTIONS).s


def _closed(case, kt, pol):
    """``(S11, S21, S22, S12)`` of the cell, from the top and from the bottom."""
    face_eps, films, half_space, t0, _ = case
    stack = [(face_eps, (D_LO + H_HI + t0) * UM)]
    stack += [(complex(e, -e * td) if td else e, t * UM) for e, td, t in films]
    # `airy` takes the principal root, e^{-i kz z} growing into an evanescent
    # half-space medium; a loss of 1e-12 (a relative 1e-12 perturbation of the
    # root) selects the decaying branch there
    k0 = 2 * math.pi * F / pc.C0
    evanescent = k0**2 * half_space < kt**2
    stack += [(complex(half_space, -1e-12) if evanescent else half_space, 0.0)]
    s11, s21 = pc.airy(F, kt, stack, pol)
    s22, s12 = pc.airy(F, kt, stack[::-1], pol)
    return s11, s21, s22, s12


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return _cell(tmp_path_factory.mktemp("layered"))


def _entries(s, pol):
    top, bottom = f"z_max (0, 0) {pol}", f"z_min (0, 0) {pol}"
    return {
        "s11": s[top, top][0],
        "s21": s[bottom, top][0],
        "s22": s[bottom, bottom][0],
        "s12": s[top, bottom][0],
    }


# --- T3: closed forms ---------------------------------------------------------

#: (face eps, films (eps, tan delta, um) from the face outward, half-space eps,
#: t0 um, theta degrees). TIR (face 2.25 over a gap of air at 50 degrees, the
#: critical angle being 41.8) has no order propagating in the half-space
#: medium: its port below carries no power, and S11 alone is read.
BREWSTER = math.degrees(math.atan(1.5))
CASES = {
    "film": (1.0, [(4.0, 0.0, 0.15)], 2.25, 0.2, 30.0),
    "face layer reaching the film": (1.0, [(4.0, 0.0, 0.15)], 2.25, 0.0, 30.0),
    "lossy film": (1.0, [(4.0, 0.1, 0.15)], 2.25, 0.2, 30.0),
    "brewster": (1.0, [(2.25, 0.0, 0.1)], 2.25, 0.1, BREWSTER),
    "tir": (2.25, [(1.0, 0.0, 0.1)], 1.0, 0.2, 50.0),
    "frustrated tir": (2.25, [(1.0, 0.0, 0.1)], 2.25, 0.2, 50.0),
}
#: |S - closed form| of the lossless baseline (the same cell with no stack: the
#: face medium on both sides, S11 = 0), the largest entry over TE and TM, and
#: ten times it rounded up to one digit. Measured: 1.6e-6 at 30 degrees in air,
#: 2.7e-6 at Brewster in air, 4.2e-5 at 50 degrees in eps 2.25 (the shorter
#: wavelength), all in S12, the entry that crosses the cell and the port gap.
DISCRETIZATION = {
    (1.0, 30.0): 2e-5,
    (1.0, BREWSTER): 3e-5,
    (2.25, 50.0): 5e-4,
}


def _tolerance(face_eps, theta):
    return DISCRETIZATION[(face_eps, theta)]


@pytest.fixture(scope="module")
def solved(mesh):
    """``solved(case, pol)``: (S entries, closed forms, tolerance), each solved once."""
    cache = {}

    def get(name, pol):
        face_eps, films, half_space, t0, theta = CASES[name]
        key = (name, pol)
        if key not in cache:
            model = _model(mesh, face_eps, _stack(face_eps, films, half_space, t0))
            model, k = _declare(model, theta)
            kt = float(np.linalg.norm(k))
            closed = _closed(CASES[name], kt, pol)
            if name == "tir":
                excite = [f"z_max (0, 0) {pol}"]
                problem = gfem.Driven(frequency=F, wave_vector=k, excite=excite)
                s = gfem.solve(model, problem, options=OPTIONS).s
                top = f"z_max (0, 0) {pol}"
                entries = {"s11": s[top, top][0]}
            else:
                entries = _entries(_solve(model, k, pol), pol)
            tol = _tolerance(face_eps, theta)
            cache[key] = (model, entries, dict(zip(entries, closed, strict=False)), tol)
        return cache[key]

    return get


@pytest.mark.parametrize("pol", POLARIZATIONS)
@pytest.mark.parametrize("name", list(CASES))
def test_the_cell_matches_the_airy_form_of_its_stack(solved, name, pol):
    _, entries, closed, tol = solved(name, pol)
    for entry, value in entries.items():
        assert abs(complex(value) - closed[entry]) <= tol, entry


def test_brewster_incidence_through_a_film_of_the_half_space_medium_does_not_reflect(
    solved,
):
    _, entries, _, tol = solved("brewster", "TM")
    assert abs(complex(entries["s11"])) <= tol
    assert abs(complex(entries["s21"])) == pytest.approx(1.0, abs=tol)


def test_total_internal_reflection_reflects_all_with_an_evanescent_order_below(
    solved,
):
    model, entries, _, tol = solved("tir", "TE")
    # the order is guided by the face layer: a modelled order, so a port
    below = [p.name for p in model.ports if p.name.startswith("z_min")]
    assert below == ["z_min (0, 0) TE", "z_min (0, 0) TM"]
    assert abs(complex(entries["s11"])) == pytest.approx(1.0, abs=tol)


def test_the_face_layer_reaching_the_film_is_the_limit_of_a_short_layer(mesh):
    """t0 = 0 and t0 = 1e-6 um give one S, to the distance's phase."""
    face_eps, films, half_space, _, theta = CASES["film"]
    out = []
    for t0 in (0.0, 1e-6):
        model = _model(mesh, face_eps, _stack(face_eps, films, half_space, t0))
        model, k = _declare(model, theta)
        out.append(_entries(_solve(model, k, "TE"), "TE"))
    # a layer of 1e-6 um moves a phase by k0 1e-6 um = 6e-6 rad at most, and
    # the discretization tolerance is the larger
    for entry in out[0]:
        assert abs(complex(out[0][entry]) - complex(out[1][entry])) <= 2e-5


# --- offsets behind a stack ----------------------------------------------------

#: Two offsets of the bottom ports, um: the de-embedding counts from the plane
#: where the half-space medium begins, with that medium's exponent.
OFFSETS = (0.1, 0.25)
#: The offset scales a row and a column of S after the solve, so the two solves
#: give one field: their ratio departs from the factor by its round-off,
#: |gamma Delta l| eps = 1.3 x 2.2e-16, and by the repeatability of two solves
#: of one system (measured 4e-16). 1e-9 bounds both with room for a threaded
#: solver's summation order, and is 1e9 below |e^{gamma Delta l} - 1| = 1.2,
#: the change a wrong medium or a wrong origin of the offset would show.
OFFSET_TOL = 1e-9


def _offset_entries(mesh, half_space, offset, excite_bottom):
    face_eps, films, _, t0, theta = CASES["film"]
    stack = _stack(face_eps, films, 2.25, t0)
    stack = gfem.Background(
        [half_space, *stack.layers[1:]], interfaces=stack.interfaces
    )
    model = _model(mesh, face_eps, stack)
    k = model.bloch_wave_vector("z_max", F, theta=math.radians(theta))
    ports = [
        port
        for surface, distance in (("z_max", 0.0), ("z_min", offset * UM))
        for port in gfem.diffraction.floquet_ports(
            model, surface, F, wave_vector=k, options=OPTIONS, offset=distance
        )
    ]
    top, bottom = "z_max (0, 0) TE", "z_min (0, 0) TE"
    excite = [top, bottom] if excite_bottom else [top]
    problem = gfem.Driven(frequency=F, wave_vector=k, excite=excite)
    s = gfem.solve(model.replace(ports=ports), problem, options=OPTIONS).s
    entries = {"s21": complex(s[bottom, top][0])}
    if excite_bottom:
        entries |= {
            "s22": complex(s[bottom, bottom][0]),
            "s12": complex(s[top, bottom][0]),
        }
    return entries, float(np.linalg.norm(k))


@pytest.mark.parametrize(
    ("half_space", "excite_bottom"),
    [
        (gfem.Material(eps_r=2.25), True),
        # an absorbing half-space medium cannot be excited: its row alone reads
        (gfem.Material(eps_r=2.25, tan_delta=0.05), False),
    ],
    ids=["lossless", "absorbing"],
)
def test_an_offset_behind_a_stack_scales_by_the_half_space_exponent(
    mesh, half_space, excite_bottom
):
    near, kt = _offset_entries(mesh, half_space, OFFSETS[0], excite_bottom)
    far, _ = _offset_entries(mesh, half_space, OFFSETS[1], excite_bottom)
    k0 = 2 * math.pi * F / pc.C0
    eps = half_space.eps_r * complex(1, -half_space.tan_delta)
    # gamma^2 = kt^2 - k0^2 eps, the decaying root (Re gamma >= 0; gamma = i beta
    # where the order propagates in a lossless medium)
    gamma = np.sqrt(complex(kt**2 - k0**2 * eps))
    step = (OFFSETS[1] - OFFSETS[0]) * UM
    for entry, value in near.items():
        crossings = 2 if entry == "s22" else 1  # s22 de-embeds its row and column
        factor = np.exp(crossings * gamma * step)
        assert abs(far[entry] - value * factor) <= OFFSET_TOL, entry


def test_an_offset_behind_a_stack_refers_s_to_the_half_space_plane(mesh):
    """Offset 0 is the half-space plane: the Airy form there, times e^{gamma l}."""
    entries, kt = _offset_entries(mesh, gfem.Material(eps_r=2.25), OFFSETS[1], True)
    _, s21, s22, s12 = _closed(CASES["film"], kt, "TE")
    k0 = 2 * math.pi * F / pc.C0
    gamma = np.sqrt(complex(kt**2 - k0**2 * 2.25))
    shift = np.exp(gamma * OFFSETS[1] * UM)
    expected = {
        "s21": s21 * shift,
        "s22": s22 * shift**2,
        "s12": s12 * shift,
    }
    # |shift| = 1: the discretization tolerance of the film case holds as it is
    face_eps, *_, theta = CASES["film"]
    tol = _tolerance(face_eps, theta)
    for entry, value in expected.items():
        assert abs(entries[entry] - value) <= tol, entry


# --- the exterior values cache, workers ------------------------------------------


def test_a_thickness_of_one_layer_changes_the_scattering(mesh):
    face_eps, _, half_space, t0, theta = CASES["film"]
    s = []
    for thickness in (0.15, 0.17):
        stack = _stack(face_eps, [(4.0, 0.0, thickness)], half_space, t0)
        model, k = _declare(_model(mesh, face_eps, stack), theta)
        s.append(_entries(_solve(model, k, "TE"), "TE"))
    # the closed forms of the two films differ by 0.04 or more in S11
    assert abs(complex(s[0]["s11"]) - complex(s[1]["s11"])) >= 1e-2


def test_two_frequency_workers_give_the_sequential_sweep(mesh):
    face_eps, films, half_space, t0, _ = CASES["film"]
    model = _model(mesh, face_eps, _stack(face_eps, films, half_space, t0))
    options = gfem.SolverOptions(order=2, linear_solver="direct")
    grid = (F, 1.1 * F)
    ports = [
        port
        for surface in ("z_max", "z_min")
        for port in gfem.diffraction.floquet_ports(
            model, surface, grid, options=options
        )
    ]
    model = model.replace(ports=ports)
    problem = gfem.Driven(frequency=grid, excite=["z_max (0, 0) TE"])
    one = gfem.solve(model, problem, options=options)
    two = gfem.solve(
        model,
        problem,
        options=gfem.SolverOptions(
            order=2, linear_solver="direct", frequency_workers=2
        ),
    )
    # the same factorizations of the same operators in two processes: rounding
    # only, 1e-16 times a conditioning of a few thousand
    np.testing.assert_allclose(two.s.values, one.s.values, rtol=0, atol=1e-11)
    np.testing.assert_allclose(two.s.z_ref, one.s.z_ref, rtol=1e-12)


# --- F4: the gradient by the planes' heights ----------------------------------------

#: The step of the differences is h = STEP L, with L = 1 / (2 max |gamma|) over
#: the media of the stack and the one order of a flat cell: S carries
#: exp(+-2 gamma_j t_j) of each medium, so L is the length of its phase (no
#: guided pole: 30 degrees through a film of eps 4 between eps 1 and 2.25 has
#: kappa = 0.5 k0, below every light line but the film's). The error of a
#: fourth-order difference is a t^4 + 1.5 delta / t, t = h / L, a about 0.64 and
#: delta 2e-15 on one thread: at t = 2e-3 the truncation is 1e-11 and the
#: round-off 1.5e-12.
STEP = 2e-3
F4_GATE = 1e-8
#: Relative to the gradient's largest entry: the gradient of the finite-element
#: S against the difference of its closed form. The cell's S differs from the
#: Airy form by 1.6e-6 at this angle in air (the discretization of the cell
#: itself), and the gradient inherits it through the same exterior: measured
#: 1.3e-7 to 3.1e-6 over both polarizations and both planes, and ten times the
#: largest is the tolerance, as for S.
F4_DISCRETIZATION = 3e-5


def _f4_weights(pol):
    rng = np.random.default_rng(5 if pol == "TE" else 6)
    c = rng.standard_normal(4) + 1j * rng.standard_normal(4)
    return c, rng.standard_normal(4)


def _f4_functional(entries, pol):
    c, w = _f4_weights(pol)
    s = jnp.stack([entries[n] for n in ("s11", "s21", "s22", "s12")])
    return jnp.sum(jnp.real(c * s)) + jnp.sum(w * jnp.abs(s) ** 2)


def _f4_lengths(theta):
    k0 = 2 * math.pi * F / pc.C0
    kappa = k0 * math.sin(math.radians(theta))
    eps = (1.0, 4.0, 2.25)
    gamma = [math.sqrt(abs(kappa**2 - k0**2 * e)) for e in eps]
    return 1.0 / (2.0 * max(gamma))


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_the_gradient_by_the_planes_of_a_film_matches_differences(mesh, pol):
    face_eps, films, half_space, t0, theta = CASES["film"]
    (_, _, tf) = films[0]
    model, k = _declare(
        _model(mesh, face_eps, _stack(face_eps, films, half_space, t0)), theta
    )
    kt = float(np.linalg.norm(k))
    layers = [
        gfem.Material(eps_r=half_space),
        gfem.Material(eps_r=4.0),
        gfem.Material(eps_r=face_eps),
    ]
    memo = {}

    def solved(planes):
        key = None
        if not isinstance(planes, jax.core.Tracer):
            key = tuple(float(p) for p in planes)
            if key in memo:
                return memo[key]
        moved = model.replace(background=gfem.Background(layers, interfaces=planes))
        out = _f4_functional(_entries(_solve(moved, k, pol), pol), pol)
        if key is not None:
            memo[key] = out
        return out

    planes0 = -np.array([t0 + tf, t0]) * UM
    grad = np.asarray(jax.grad(solved)(jnp.asarray(planes0)))
    h = STEP * _f4_lengths(theta) / UM  # the difference's step, um

    def closed(planes):
        # planes in um: t0 = -planes[1], the film's tf = planes[1] - planes[0]
        case = (
            face_eps,
            [(4.0, 0.0, planes[1] - planes[0])],
            half_space,
            -planes[1],
            theta,
        )
        values = _closed(case, kt, pol)
        return _f4_functional(
            dict(zip(("s11", "s21", "s22", "s12"), values, strict=True)), pol
        )

    for i in (0, 1):
        d = np.zeros(2)
        d[i] = 1.0
        # the steps in m and in um, the gradient and the differences per m
        same = derivative(solved, jnp.asarray(planes0), jnp.asarray(d), h * UM)
        exact = derivative(closed, planes0 / UM, jnp.asarray(d), h) / UM
        scale = max(abs(grad))
        assert abs(grad[i] - same) < F4_GATE * scale, (i, grad[i], same)
        assert abs(grad[i] - exact) < F4_DISCRETIZATION * scale, (i, grad[i], exact)


# --- the hard regimes of a layered exterior, against fourth-order differences ----

#: One thread and a direct factorization: one S sample carries the round-off
#: delta of about 2e-15 relative that the steps below are derived for.
SERIAL = gfem.SolverOptions(order=2, threads=1, linear_solver="direct")
#: The solve gate of F3 and F4, relative, at the steps t = h / L = STEP = 2e-3
#: and STEP / 2 (the error model is derived above the regime tests).
REGIME_GATE = F4_GATE


def _regime_layers(face_eps, films, half_space):
    """The background's materials from the half-space medium up, as `_stack`."""
    materials = [gfem.Material(eps_r=half_space)]
    materials += [gfem.Material(eps_r=e) for e, _ in films[::-1]]
    return [*materials, gfem.Material(eps_r=face_eps)]


def _regime_planes(films, t0):
    """The planes, m, of ``films`` (``(eps, um)``) from ``t0`` um below the face."""
    lengths = [t0] + [t for _, t in films]
    return -np.cumsum(lengths)[::-1] * UM


class _Regime:
    """A cell over a stack at its design point: one functional of S, memoized.

    The design is ``(kx, planes, dz)``: the Bloch wave vector's x component
    (rad/m), the background's plane heights (m) and a rigid motion along z of
    the bottom face's nodes (m). The functional is a real part and a power of
    every entry of S with fixed random weights.
    """

    def __init__(self, base, layers, planes, theta, excite, seed):  # noqa: PLR0917
        self.base, self.layers = base, layers
        self.planes0 = np.asarray(planes, float)
        self.theta = theta
        self.k = np.asarray(base.bloch_wave_vector("z_max", F, theta=theta), float)
        first = self.at_planes(base, self.planes0)
        ports = [
            port
            for surface in ("z_max", "z_min")
            for port in gfem.diffraction.floquet_ports(
                first, surface, F, wave_vector=self.k, options=SERIAL
            )
        ]
        self.model = base.replace(ports=ports)
        self.ports = [p.name for p in ports]
        self.excite = list(excite)
        self.face = np.flatnonzero(np.asarray(base.mesh.imported_nodes)[:, 2] == 0.0)
        rng = np.random.default_rng(seed)
        shape = (len(ports), len(self.excite))
        self.w = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        self.w2 = rng.standard_normal(shape)
        self._memo: dict = {}

    def at_planes(self, model, planes):
        return model.replace(background=gfem.Background(self.layers, interfaces=planes))

    def moved(self, kx, planes, dz):
        """The model and the wave vector of the design ``(kx, planes, dz)``."""
        nodes = jnp.asarray(self.model.mesh.nodes).at[self.face, 2].add(dz)
        mesh = jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(self.model.mesh), [nodes]
        )
        # one replace: the face and the planes move together
        model = self.model.replace(
            mesh=mesh, background=gfem.Background(self.layers, interfaces=planes)
        )
        return model, jnp.stack([kx, jnp.asarray(self.k[1]), 0.0 * kx])

    def s(self, kx, planes, dz):
        key = None
        if not any(isinstance(v, jax.core.Tracer) for v in (kx, planes, dz)):
            key = (float(kx), tuple(map(float, planes)), float(dz))
            if key in self._memo:
                return self._memo[key]
        model, k = self.moved(kx, planes, dz)
        problem = gfem.Driven(F, wave_vector=k, excite=self.excite)
        out = gfem.solve(model, problem, options=SERIAL).s.values[0]
        if key is not None:
            self._memo[key] = out
        return out

    def functional(self, kx, planes, dz):
        s = self.s(kx, planes, dz)
        return jnp.sum(jnp.real(self.w * s)) + jnp.sum(self.w2 * jnp.abs(s) ** 2)

    def x0(self):
        return jnp.asarray(self.k[0]), jnp.asarray(self.planes0), jnp.asarray(0.0)

    def tables(self, kx=None, planes=None, dz=0.0):
        """The order tables of a concrete design (the design point by default)."""
        kx = float(self.k[0] if kx is None else kx)
        planes = self.planes0 if planes is None else np.asarray(planes, float)
        nodes = np.array(self.model.mesh.nodes, float)
        nodes[self.face, 2] += dz
        mesh = jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(self.model.mesh), [nodes]
        )
        model = self.at_planes(self.model.replace(mesh=mesh), planes)
        k = (kx, float(self.k[1]), 0.0)
        return _floquet.order_table(model, [F], [k], SERIAL)

    def modelled(self, **design):
        return {s: tuple(t.modelled) for s, t in self.tables(**design).items()}


def _media(table):
    r""":math:`n^2` of the face's medium and of every layer beyond it."""
    eps_t, mu_t = (np.ravel(table.exterior_inputs[i])[0] for i in (2, 4))
    n2 = [np.real(eps_t * mu_t)]
    if table.layers is not None:
        (eps, mu), _ = table.layers
        n2 += list(np.real(np.asarray(eps)[0] * np.asarray(mu)[0]))
    return np.asarray(n2)


def _in_plane(table):
    """``(kx, ky)`` of the modelled orders, rad/m, on the face's lattice frame."""
    kappa = table.rows.wave_vector[0][table.modelled]
    frame = table.face.frame
    return kappa @ frame[0], kappa @ frame[1]


def _exterior(table, kappa=None, thickness=None):
    """`exterior_scalars` of a table's face, at other kappa or lengths."""
    kap, k0, eps_t, eps_n, mu_t, mu_n, area = table.exterior_inputs
    (eps, mu), t = table.layers
    return exterior_scalars(
        np,
        kap if kappa is None else kappa,
        k0,
        eps_t,
        eps_n,
        mu_t,
        mu_n,
        area=area,
        layers=(eps, mu),
        thickness=t if thickness is None else thickness,
    )


def _nearest_peak(grid, response):
    r"""The smallest :math:`|s|` of a pole of the response on ``grid``, or inf.

    ``response`` is :math:`1/|\lambda_f+\lambda_\mathrm{in}|` on the grid's
    axis 0: the bound modes of the stack seen from the face medium, where
    the order's direct term and its port's reading have a pole. A pole sits
    within half a step of a local maximum that exceeds 100 times the
    median (the grid's step is 1e-3 of its half-width).
    """
    near = np.inf
    flat = response.reshape(len(grid), -1)
    for v in flat.T:
        peak = np.flatnonzero((v[1:-1] > v[:-2]) & (v[1:-1] > v[2:])) + 1
        peak = peak[v[peak] > 100 * np.median(v)]
        if peak.size:
            near = min(near, float(np.abs(grid[peak]).min()))
    return near


def _kappa_length(cell):
    r"""L for kx: the distance to the nearest singularity of S, rad/m.

    Over every face and modelled order: the light line
    :math:`|\kappa_o|=k_0n_j` of the face's medium and of every layer beyond
    it (the cutoff of an order guided by a layer, the edge of a gap's
    evanescence, the critical angle of total internal reflection), and the
    pole of a bound mode of the stack, found on a grid of 2001 values of kx
    within that distance (`_nearest_peak`); capped by k0.
    """
    k0 = 2 * math.pi * F / pc.C0
    best = k0
    for table in cell.tables().values():
        kx, ky = _in_plane(table)
        kt = np.hypot(kx, ky)
        light = float(np.abs(kt[:, None] - k0 * np.sqrt(_media(table))).min())
        best = min(best, light)
        if table.layers is None:
            continue
        grid = np.linspace(-light, light, 2001)
        moved = np.hypot(kx[None, :] + grid[:, None], ky[None, :])
        out = _exterior(table, kappa=moved.reshape(1, -1))
        response = 1 / np.abs(out.lam_face + out.lam_in)[0]
        best = min(best, _nearest_peak(grid, response.reshape(len(grid), -1)))
    return best


def _height_length(cell):
    r"""L for a plane or the face's height: the scale of S in each length, m.

    S carries :math:`e^{\pm2\gamma_jt_j}` of every medium, whose length is
    :math:`1/(2|\gamma_j|)` over the media and the modelled orders (never
    scaled by a thickness), and a bound mode's pole moves with each length:
    each length is scanned over that half-width on 2001 values
    (`_nearest_peak`) for a pole crossing a modelled order.
    """
    k0 = 2 * math.pi * F / pc.C0
    best = np.inf
    for table in cell.tables().values():
        kx, ky = _in_plane(table)
        kt2 = kx**2 + ky**2
        gamma = np.sqrt(np.abs(kt2[:, None] - k0**2 * _media(table)[None, :]))
        best = min(best, 1.0 / (2.0 * float(gamma.max())))
    for table in cell.tables().values():
        if table.layers is None:
            continue
        thickness = np.asarray(table.layers[1], float)
        grid = np.linspace(-best, best, 2001)
        kappa = np.asarray(table.exterior_inputs[0])[:, table.modelled]
        for j in range(len(thickness)):
            response = []
            for s in grid:
                t = thickness + s * np.eye(len(thickness))[j]
                out = _exterior(table, kappa=kappa, thickness=t)
                response.append(1 / np.abs(out.lam_face + out.lam_in)[0])
            best = min(best, _nearest_peak(grid, np.asarray(response)))
    return best


def _regime_fd(cell, along, h):
    r"""Fourth-order differences of the functional along ``along``.

    At the steps :math:`h` and :math:`h/2`.
    """
    return [
        derivative(lambda t: cell.functional(*along(t)), jnp.asarray(0.0), 1.0, step)
        for step in (h, h / 2)
    ]


def _regime_along(cell, kappa=0.0, planes=None, dz=0.0):
    x0 = cell.x0()
    d = np.zeros(len(cell.planes0)) if planes is None else np.asarray(planes, float)

    def move(t):
        return x0[0] + t * kappa, x0[1] + t * jnp.asarray(d), x0[2] + t * dz

    return move


def _regime_check(cell):
    """``{input: (gradient, (fd at h, fd at h / 2), scale)}`` over every input.

    The inputs are kx, each plane and the face's height; each difference
    keeps the modelled orders across its stencil (they are piecewise constant
    in the inputs: a stencil across a change would read a jump).
    """
    x0 = cell.x0()
    grad = jax.grad(cell.functional, argnums=(0, 1, 2))(*x0)
    lk, lh = _kappa_length(cell), _height_length(cell)
    base = cell.modelled()
    n = len(cell.planes0)
    out = {}
    inputs = {"kx": ({"kappa": 1.0}, lk, float(grad[0]))}
    for i in range(n):
        inputs[f"plane {i}"] = ({"planes": np.eye(n)[i]}, lh, float(grad[1][i]))
    inputs["face"] = ({"dz": 1.0}, lh, float(grad[2]))
    for name, (direction, length, g) in inputs.items():
        h = STEP * length
        for sign in (-2, 2):
            moved = _regime_along(cell, **direction)(sign * h)
            design = {
                "kx": float(moved[0]),
                "planes": np.asarray(moved[1]),
                "dz": float(moved[2]),
            }
            assert cell.modelled(**design) == base, name
        out[name] = (g, _regime_fd(cell, _regime_along(cell, **direction), h), length)
    return out


# Each regime is the flat cell over a stack, at 50 degrees from the cell's top
# medium of eps 2.25: the specular order has kappa = 1.5 sin 50 = 1.149 k0.
# (a) Guided: the cell's bottom layer is air, over 0.1 um more of air, a film of
# eps 4 of 0.1 um and air. The order is evanescent in the face's medium and in
# the half-space medium, propagating in the film alone (its window is 1 k0 to
# 2 k0), and is modelled for it; the film's bound modes seen from the face are
# at 1.032 k0 (TM) and 1.283 k0 (TE).
# (b) Frustrated: the cell of eps 2.25 over a gap of air of 0.1 um, 0.2 um
# beyond its face, then eps 2.25. The critical angle being 41.8 degrees, the
# order is evanescent in the gap, propagating beyond it.
# (c) Total internal reflection: the same cell over a film of eps 4 of 0.1 um,
# 0.2 um beyond its face, then air. The order propagates in the cell and the
# film, not in the half-space medium: its rows below read 0.
THETA = math.radians(50.0)
#: ``(face's eps, cell's top eps, [(film eps, um)], half-space eps, t0 um)``.
REGIMES = {
    "guided": (1.0, pc.F1_EPS_SUB, [(4.0, 0.1)], 1.0, 0.1),
    "frustrated": (pc.F1_EPS_SUB, pc.F1_EPS_SUB, [(1.0, 0.1)], pc.F1_EPS_SUB, 0.2),
    "tir": (pc.F1_EPS_SUB, pc.F1_EPS_SUB, [(4.0, 0.1)], 1.0, 0.2),
}
#: The ports whose (0, 0) order propagates, excited: in (a) and (c) the bottom
#: port's order is evanescent in the half-space medium and reads nothing.
EXCITED = {"guided": ("z_max",), "frustrated": ("z_max", "z_min"), "tir": ("z_max",)}


def _regime_model(mesh, face_eps, top_eps):
    materials = {
        "lo": gfem.Material(eps_r=face_eps),
        "hi": gfem.Material(eps_r=top_eps),
    }
    return _model(mesh, face_eps).replace(materials=materials)


@pytest.fixture(scope="module")
def regimes(tmp_path_factory):
    cache = {}

    def get(name):
        if name not in cache:
            face, top, films, half_space, t0 = REGIMES[name]
            base = _regime_model(_cell(tmp_path_factory.mktemp(name)), face, top)
            excite = [f"{s} (0, 0) {p}" for s in EXCITED[name] for p in POLARIZATIONS]
            layers = _regime_layers(face, films, half_space)
            planes = _regime_planes(films, t0)
            cache[name] = _Regime(base, layers, planes, THETA, excite, 22)
        return cache[name]

    return get


def _order_media(cell, surface):
    """Whether the (0, 0) order propagates in the face's medium and each layer."""
    table = cell.tables()[surface]
    kx, ky = _in_plane(table)
    k0 = 2 * math.pi * F / pc.C0
    return np.hypot(kx, ky)[0] < k0 * np.sqrt(_media(table)), table


def _assert_regime(cell):
    r"""Every input's gradient against its differences at :math:`h` and :math:`h/2`.

    A difference's round-off is absolute, :math:`1.5\delta|J|/h`, the same over
    inputs of one step: each is read against the largest derivative of its
    group (:math:`k_x` alone; the planes and the face, of one length
    :math:`L`), so an input whose derivative cancels (the face's, a
    difference of the planes' terms) is not read against its own small value.
    """
    out = _regime_check(cell)
    heights = max(
        abs(fd) for name, (_, fds, _) in out.items() if name != "kx" for fd in fds
    )
    for name, (g, fds, _) in out.items():
        scale = abs(fds[1]) if name == "kx" else heights
        for fd in fds:
            assert abs(g - fd) <= REGIME_GATE * scale, (name, g, fds)


# The error of each difference against the gate, read against its scale G (the
# largest derivative of its group): a t^4 + 1.5 delta |J| / (h G), t = h / L =
# STEP, delta = 2e-15 on one thread. Truncation: a t^4 = 1.6e-11 a at h, a
# fourth at h / 2 under a square-root singularity at L (a <= 4). Round-off:
# 1.5 delta / t = 1.5e-12 at h where G = |J| / L, times |J| / (L G) where an
# input moves J less than its length scale says. The lengths are found on each
# cell (`_kappa_length`, `_height_length`) and asserted at the margins below.


def test_the_gradient_through_an_order_guided_by_a_film_matches_differences(regimes):
    cell = regimes("guided")
    # the order is modelled below, evanescent in the face's medium and the
    # half-space medium, propagating in the film alone
    inside, table = _order_media(cell, "z_min")
    assert tuple(inside) == (False, True, False)
    assert tuple(table.modelled) == (True,)
    # L for kx: the TM mode of the film at 1.032 k0, 0.117 k0 = 7.34e5 rad/m
    # away (the air's light line 0.149 k0, the TE mode 0.134 k0). For the
    # heights: the film's TE mode reaches the order at a film 35 nm thinner,
    # L = 3.52e-8 m, under 1 / (2 max |gamma|) = 4.86e-8 m (the film's gamma).
    # Measured: kx 3.0e-11 at h, 2.6e-12 at h / 2; the heights 8.5e-11 and
    # 9.7e-12 at most (a fall of 9 from h: truncation, a = 5)
    k0 = 2 * math.pi * F / pc.C0
    assert _kappa_length(cell) > 0.11 * k0
    assert _height_length(cell) > 3e-8
    _assert_regime(cell)


def test_the_gradient_through_an_order_frustrated_across_a_gap_matches_differences(
    regimes,
):
    cell = regimes("frustrated")
    # the order propagates in the cell and beyond the gap, evanescent in it,
    # and the bottom port reads it
    inside, table = _order_media(cell, "z_min")
    assert tuple(inside) == (True, False, True)
    assert tuple(table.modelled) == (True,)
    # L for kx: the gap's light line, 0.149 k0 = 9.37e5 rad/m away (the stack
    # has no bound mode: its media are no denser than the face's); for the
    # heights 1 / (2 max |gamma|) = 8.25e-8 m, at the face medium's gamma.
    # Measured: 7.8e-12 at most, at h and h / 2 (round-off)
    k0 = 2 * math.pi * F / pc.C0
    assert _kappa_length(cell) > 0.14 * k0
    assert _height_length(cell) > 8e-8
    _assert_regime(cell)


def test_the_gradient_under_total_internal_reflection_matches_differences(regimes):
    cell = regimes("tir")
    # the order propagates in the cell and the film, not in the half-space
    # medium: the bottom port's rows are zero by construction, not by rounding
    inside, table = _order_media(cell, "z_min")
    assert tuple(inside) == (True, True, False)
    assert tuple(table.modelled) == (True,)
    s = np.asarray(cell.s(*cell.x0()))
    below = [i for i, p in enumerate(cell.ports) if p.startswith("z_min")]
    assert np.all(s[below] == 0.0)
    # and the cell reflects all (the cross-polarized entries are the mesh's)
    assert np.abs(np.diag(s[: below[0]])) == pytest.approx(1.0, abs=1e-2)
    # L for kx: the critical angle's line kappa = k0, 0.149 k0 = 9.37e5 rad/m
    # away (no bound mode under 1.5 k0); for the heights
    # 1 / (2 max |gamma|) = 4.86e-8 m, at the film's gamma
    # Measured: kx 3.4e-11 at h, 1.3e-11 at h / 2; the heights 6.5e-10 and
    # 1.1e-10 at most, at G = 2.4e5: |J| / (L G) = 160 (|S| is 1 whatever the
    # heights, only phases move), so a round-off of 2.4e-10 at h, 4.8e-10 at
    # h / 2; under the gate by 15
    k0 = 2 * math.pi * F / pc.C0
    assert _kappa_length(cell) > 0.14 * k0
    assert _height_length(cell) > 4e-8
    _assert_regime(cell)


def test_the_gradient_by_the_angle_under_total_internal_reflection_matches_differences(
    regimes,
):
    cell = regimes("tir")
    planes, dz = cell.x0()[1:]

    def functional(theta):
        k = cell.base.bloch_wave_vector("z_max", F, theta=theta)
        return cell.functional(k[0], planes, dz)

    # L: the critical angle asin(1 / 1.5) = 41.81 degrees, 0.1429 rad below.
    # Measured: 1.9e-12 at h, 2.3e-12 at h / 2 (round-off)
    length = THETA - math.asin(1 / math.sqrt(pc.F1_EPS_SUB))
    assert length == pytest.approx(0.1429, abs=1e-4)
    g = float(jax.grad(functional)(jnp.asarray(THETA)))
    for h in (STEP * length, STEP * length / 2):
        fd = derivative(functional, jnp.asarray(THETA), 1.0, h)
        assert abs(g - fd) <= REGIME_GATE * abs(fd), (g, fd)


def test_a_traced_half_space_medium_over_a_stack_is_refused_by_name(regimes):
    # a background layer is a constant Material: a gradient by the half-space
    # medium under total internal reflection is refused naming the value,
    # never a silent zero
    cell = regimes("tir")
    x0 = cell.x0()

    def functional(eps):
        layers = [gfem.Material(eps_r=eps), *cell.layers[1:]]
        model, k = cell.moved(*x0)
        model = model.replace(background=gfem.Background(layers, interfaces=x0[1]))
        problem = gfem.Driven(F, wave_vector=k, excite=cell.excite)
        return jnp.sum(jnp.abs(gfem.solve(model, problem, options=SERIAL).s.values[0]))

    with pytest.raises(
        gfem.NonDifferentiableError, match=r"Material: eps_r is computed inside"
    ):
        jax.grad(functional)(1.0)


# --- refusals ----------------------------------------------------------------


def _face(model, material=None):
    from gfem._floquet import _exterior_stack

    material = material or model.materials["lo"]
    return _exterior_stack(
        model, "z_min", "test", "lo", material, np.array([0.0, 0.0, 1.0]), np.zeros(3)
    )


def test_a_face_region_that_is_not_the_layer_it_lies_in_is_refused(mesh):
    stack = _stack(1.0, [(4.0, 0.0, 0.15)], 2.25, 0.2)
    model = _model(mesh, 1.5, stack)  # the layer the face lies in is eps 1
    with pytest.raises(ValueError, match=r"same gfem\.Material"):
        _face(model)


def test_a_uniform_material_field_face_over_a_stack_reads_its_values(mesh):
    # a uniform field of the layer's values continues the layer (the face's
    # medium may be a leaf of the design); another value is not the layer
    stack = _stack(1.0, [(4.0, 0.0, 0.15)], 2.25, 0.2)
    model = _model(mesh, 1.0, stack)
    assert _face(model, gfem.MaterialField(eps_r=jnp.ones(1))) is not None
    with pytest.raises(ValueError, match=r"same gfem\.Material"):
        _face(model, gfem.MaterialField(eps_r=1.5 * jnp.ones(1)))


def test_a_ground_plane_beyond_the_face_is_refused(mesh):
    layers = [gfem.Material(eps_r=2.25), gfem.Material(eps_r=1.0)]
    stack = gfem.Background(layers, interfaces=[-0.2 * UM], ground=-0.5 * UM)
    with pytest.raises(NotImplementedError, match="ground plane"):
        _face(_model(mesh, 1.0, stack))


def test_a_tilted_face_over_a_stack_is_refused(mesh):
    from gfem._floquet import _exterior_stack

    model = _model(mesh, 1.0, _stack(1.0, [(4.0, 0.0, 0.15)], 2.25, 0.2))
    tilted = np.array([0.5, 0.0, math.sqrt(0.75)])
    with pytest.raises(NotImplementedError, match="not normal to z"):
        _exterior_stack(
            model, "z_min", "test", "lo", model.materials["lo"], tilted, np.zeros(3)
        )


def test_a_background_with_no_layer_beyond_the_face_is_the_plain_face(mesh):
    layers = [gfem.Material(eps_r=1.0), gfem.Material(eps_r=2.25)]
    # the interface lies above the face: the face looks into the layer it lies in
    stack = gfem.Background(layers, interfaces=[(D_LO + H_HI + 0.1) * UM])
    assert _face(_model(mesh, 1.0, stack)) is None


# --- T4: a meshed exterior against the stack read as the exterior -------------------

#: F1's cell on a film over a half-space medium: eps 1 half-space medium, an
#: eps 3 film of 0.12 um, the face layer reaching 0.1 um beyond the face.
F1_EPS = {"hs": 1.0, "film": 3.0, "sub": pc.F1_EPS_SUB, "slab": pc.F1_EPS_SLAB}
F1_T0, F1_FILM, F1_GAP = 0.1, 0.12, 0.25
F1_THETA = 40.0
#: |layered - meshed| of the four S entries, TE and TM, at 40 degrees: 2.8e-6
#: at most (the two share the cell's discretization and differ by that of the
#: meshed film and half-space medium), times 10 rounded up.
F1_MESH_TOL = 3e-5
#: |meshed - closed form| of the same entries on the cell with every layer
#: meshed: 5.8e-5 at most (the baseline), times 10 rounded up; the layered cell
#: measures 5.5e-5.
F1_AIRY_TOL = 6e-4


def _f1_materials():
    return {name: gfem.Material(eps_r=eps) for name, eps in F1_EPS.items()} | {
        "air": gfem.Material()
    }


def _f1_model(mesh, names, background=None):
    materials = _f1_materials()
    return gfem.Model(
        mesh,
        materials={name: materials[name] for name in names},
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
        ],
        ports=[],
        background=background,
    )


def _f1_solve(model, offset):
    """``{pol: entries}`` of the cell, the bottom ports at ``offset`` (um), and kt."""
    k = model.bloch_wave_vector("z_max", F, theta=math.radians(F1_THETA))
    ports = [
        port
        for surface, distance in (("z_max", 0.0), ("z_min", offset * UM))
        for port in gfem.diffraction.floquet_ports(
            model, surface, F, wave_vector=k, options=OPTIONS, offset=distance
        )
    ]
    model = model.replace(ports=ports)
    out = {pol: _entries(_solve(model, k, pol), pol) for pol in POLARIZATIONS}
    return out, float(np.linalg.norm(k))


def test_a_layered_exterior_equals_the_same_layers_meshed(tmp_path):
    layered = pc.flat_cell_mesh(
        tmp_path, [("sub", 0.25, 3), ("slab", pc.F1_H, 3), ("air", 0.25, 3)], 2
    )
    (tmp_path / "meshed").mkdir()
    meshed = pc.flat_cell_mesh(
        tmp_path / "meshed",
        [
            ("hs", F1_GAP, 3),
            ("film", F1_FILM, 3),
            ("sub", F1_T0 + 0.25, 4),
            ("slab", pc.F1_H, 3),
            ("air", 0.25, 3),
        ],
        2,
    )
    materials = _f1_materials()
    stack = gfem.Background(
        [materials["hs"], materials["film"], materials["sub"]],
        interfaces=-np.array([F1_T0 + F1_FILM, F1_T0]) * UM,
    )
    s_layered, kt = _f1_solve(_f1_model(layered, ["sub", "slab", "air"], stack), 0.0)
    # the meshed model's bottom ports lie F1_GAP um below the interface the
    # layered ports sit on: an offset of that distance refers them back
    s_meshed, _ = _f1_solve(
        _f1_model(meshed, ["hs", "film", "sub", "slab", "air"]), F1_GAP
    )
    for pol in POLARIZATIONS:
        stack = [
            (1.0, 0.25 * UM),
            (F1_EPS["slab"], pc.F1_H * UM),
            (F1_EPS["sub"], (0.25 + F1_T0) * UM),
            (F1_EPS["film"], F1_FILM * UM),
            (F1_EPS["hs"], 0.0),
        ]
        s11, s21 = pc.airy(F, kt, stack, pol)
        s22, s12 = pc.airy(F, kt, stack[::-1], pol)
        closed = {"s11": s11, "s21": s21, "s22": s22, "s12": s12}
        for entry, value in closed.items():
            lay, mes = complex(s_layered[pol][entry]), complex(s_meshed[pol][entry])
            assert abs(lay - mes) <= F1_MESH_TOL, (pol, entry)
            assert abs(mes - value) <= F1_AIRY_TOL, (pol, entry)
            assert abs(lay - value) <= F1_AIRY_TOL, (pol, entry)


# --- T4: a cell response over a layered exterior, against the layers meshed -------

#: The ridge cell over a film (eps 3, `F1_FILM` thick) on its glass substrate
#: (`F1_T0` of it below the face), over a half-space medium of eps 1: as a
#: background beyond the face, and as meshed layers under it with a gap of
#: eps 1 of `F1_GAP` between the film and the face.
#: |layered - meshed| of S, the largest entry over the four ports, and of dS/dp
#: (per um of width): 2.1e-5 and 2.1e-4 at order 3 (1.7e-5 of the largest
#: derivative, 12.0: the two share the ridge and differ by the meshed
#: exterior's discretization), times 10 rounded up. At order 2 they are 1.8e-3
#: and 1.7e-2: the exterior's cells, not the gradient, set them. The same cell
#: with no layers differs by 1.7 and 24, so neither tolerance admits it.
RIDGE_S_TOL = 3e-4
RIDGE_DS_TOL = 3e-3
RIDGE_OPTIONS = gfem.SolverOptions(order=3, linear_solver="direct", threads=2)


def _ridge_cell(mesh, materials, offset, background=None):
    ports = [
        gfem.FloquetPort(f"{side} {pol}", face, polarization=pol, offset=off * UM)
        for side, face, off in (
            ("sub", "z_min", offset),
            ("air", "z_max", pc.RIDGE_AIR),
        )
        for pol in POLARIZATIONS
    ]
    base = gfem.Model(
        mesh,
        materials=materials,
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
        ],
        ports=ports,
        background=background,
    )
    morph = gfem.shape.boundary_morph(base, "sidewall", grows="atom")
    width = jnp.asarray(pc.ridge_width_map(morph))

    def make_cell(p, dp):
        return base.replace(mesh=morph((p - pc.RIDGE_W0 + dp) * UM * width))

    return make_cell


def test_a_cell_response_over_a_layered_exterior_equals_the_layers_meshed(tmp_path):
    (tmp_path / "meshed").mkdir()
    layered = pc.ridge_mesh(tmp_path)
    meshed = pc.ridge_mesh(
        tmp_path / "meshed",
        below=(("substrate", F1_T0), ("film", F1_FILM), ("hs", F1_GAP)),
    )
    materials = _f1_materials()
    cell = {
        "substrate": gfem.Material(eps_r=pc.RIDGE_EPS_SUB),
        "atom": gfem.Material(eps_r=pc.RIDGE_EPS),
        "air": gfem.Material(),
    }
    stack = gfem.Background(
        [materials["hs"], materials["film"], cell["substrate"]],
        interfaces=-np.array([F1_T0 + F1_FILM, F1_T0]) * UM,
    )

    def response(make_cell):
        return gfem.diffraction.cell_response(
            make_cell,
            [pc.RIDGE_W0],
            frequency=[pc.RIDGE_FREQUENCY],
            excite=["sub TE", "sub TM"],
            options=RIDGE_OPTIONS,
        )

    # the layered ports sit on the half-space medium's interface and the meshed
    # ones F1_GAP below it: the gap's offset refers them back
    one = response(_ridge_cell(layered, cell, 0.0, stack))
    other = response(
        _ridge_cell(
            meshed, cell | {"film": materials["film"], "hs": materials["hs"]}, F1_GAP
        )
    )
    plain = response(_ridge_cell(layered, cell, 0.0))
    s_gap = np.abs(np.asarray(one.values) - np.asarray(other.values)).max()
    d_gap = np.abs(np.asarray(one.derivative) - np.asarray(other.derivative)).max()
    assert s_gap <= RIDGE_S_TOL
    assert d_gap <= RIDGE_DS_TOL
    # the layers matter: without them S and dS/dp are far from the meshed ones
    assert (
        np.abs(np.asarray(plain.values) - np.asarray(other.values)).max()
        > 100 * RIDGE_S_TOL
    )
    assert (
        np.abs(np.asarray(plain.derivative) - np.asarray(other.derivative)).max()
        > 100 * RIDGE_DS_TOL
    )


# --- T4: guided orders over a waveguide layer ----------------------------------------

#: F2 over an eps 5.76 waveguide layer of 0.1 um, 0.1 um beyond the face and
#: over air: its TE mode has an effective index 1.667 at 1 um, the wave
#: number of the grating's (+-2, 0) orders (period 1.2 um), which propagate in
#: no layer of the exterior but guide in the waveguide layer.
WG_EPS, WG_THICKNESS, WG_T0, WG_GAP = 5.76, 0.1, 0.1, 0.2
#: The resonance near 0.994 of the frequency of 1 um, in steps of 0.001.
WG_WINDOW = F * np.linspace(0.990, 0.998, 9)


def _f2_mesh(directory, below, t0):
    """F2's cell: ``below`` = (region, um, cells) under the substrate plus ``t0``."""
    x0, x1 = pc.F2_RIDGE
    x = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, x0, 3),
                np.linspace(x0, x1, 5),
                np.linspace(x1, pc.F2_A[0], 3),
            ]
        )
    )
    y = np.linspace(0.0, pc.F2_A[1], 3)
    z: list[Any] = [0.0]
    regions = []
    for name, thickness, cells in [*below, ("sub", pc.F2_D + t0, 2)]:
        top = z[-1] + thickness
        z += list(np.linspace(z[-1], top, cells + 1)[1:])
        regions.append((name, top))
    z0 = z[-1]
    z += list(np.linspace(z0, z0 + pc.F2_H, 3)[1:])
    z += list(np.linspace(z0 + pc.F2_H, z0 + 2 * pc.F2_D + pc.F2_H, 3)[1:])

    def volume(c):
        for name, top in regions:
            if c[2] < top:
                return name
        if c[2] < z0 + pc.F2_H:
            return "ridge" if x0 < c[0] < x1 else "groove"
        return "air"

    cell = pc.sm.periodic_cell((x, y, np.array(z)), volume, paired="xy")
    path = pc.sm.write_msh22(Path(directory) / "f2.msh", cell)
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def _f2_materials():
    return {
        "hs": gfem.Material(),
        "wg": gfem.Material(eps_r=WG_EPS),
        "sub": gfem.Material(eps_r=pc.F1_EPS_SUB),
        "ridge": gfem.Material(eps_r=pc.F2_EPS_RIDGE),
        "groove": gfem.Material(),
        "air": gfem.Material(),
    }


def _f2_solve(mesh, names, order, offset, background=None):
    materials = _f2_materials()
    model = gfem.Model(
        mesh,
        materials={name: materials[name] for name in names},
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
        ],
        ports=[],
        background=background,
    )
    options = gfem.SolverOptions(order=order)
    ports = [
        port
        for surface, distance in (("z_max", 0.0), ("z_min", offset * UM))
        for port in gfem.diffraction.floquet_ports(
            model, surface, WG_WINDOW, options=options, offset=distance
        )
    ]
    model = model.replace(ports=ports)
    problem = gfem.Driven(frequency=WG_WINDOW, excite=["z_max (0, 0) TE"])
    result = gfem.solve(model, problem, options=options)
    return model, result


@pytest.fixture(scope="module")
def waveguide(tmp_path_factory):
    """``waveguide(order)``: (layered model, layered result, meshed result)."""
    directory = tmp_path_factory.mktemp("waveguide")
    (directory / "layered").mkdir()
    (directory / "meshed").mkdir()
    layered = _f2_mesh(directory / "layered", [], 0.0)
    meshed = _f2_mesh(
        directory / "meshed", [("hs", WG_GAP, 2), ("wg", WG_THICKNESS, 2)], WG_T0
    )
    materials = _f2_materials()
    stack = gfem.Background(
        [materials["hs"], materials["wg"], materials["sub"]],
        interfaces=-np.array([WG_T0 + WG_THICKNESS, WG_T0]) * UM,
    )
    cache = {}

    def get(order):
        if order not in cache:
            names = ["sub", "ridge", "groove", "air"]
            model, lay = _f2_solve(layered, names, order, 0.0, stack)
            _, mes = _f2_solve(meshed, ["hs", "wg", *names], order, WG_GAP)
            cache[order] = (model, lay, mes)
        return cache[order]

    return get


def _gap(lay, mes):
    entry = ("z_max (0, 0) TE", "z_max (0, 0) TE")
    a, b = lay.s[entry], mes.s[entry]
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def test_the_guided_orders_are_in_the_order_table_without_propagating_below(waveguide):
    model, result, _ = waveguide(2)
    below = dict(result.modelled_orders)["z_min"]
    assert {(2, 0), (-2, 0), (3, 0), (-3, 0)} <= set(below)
    assert not {(2, 0), (-2, 0)} & set(model.propagating_orders("z_min", WG_WINDOW))
    assert {"z_min (2, 0) TE", "z_min (-2, 0) TM"} <= {p.name for p in model.ports}


def test_the_resonance_agrees_with_the_meshed_waveguide_better_at_a_higher_order(
    waveguide,
):
    low = _gap(*waveguide(2)[1:])
    high = _gap(*waveguide(3)[1:])
    # a factor of 4 from p = 2 to p = 3 is the criterion; measured 0.135 and
    # 0.0086 (a factor of 16): the meshed waveguide's own error falls with p
    # while the layered exterior has none, so the gap falls with it
    assert high * 4 <= low, (low, high)


# --- guards and the scatterer's gradient --------------------------------------------


def test_a_traced_layer_value_is_refused_naming_the_leaf():
    import types

    from gfem._floquet import _check_leaves

    def call(eps):
        layer = types.SimpleNamespace(
            eps_r=eps, mu_r=1.0, tan_delta=0.0, conductivity=0.0
        )
        _check_leaves("lead", "z_min", [cast("gfem.Material", layer)], [2])
        return eps

    with pytest.raises(
        gfem.NonDifferentiableError, match=r"eps_r of background layer 2"
    ):
        jax.grad(call)(2.0)


def test_the_gradient_by_a_scatterer_permittivity_matches_finite_differences(tmp_path):
    """dR/d eps of a slab above a layered exterior, against central differences."""
    mesh = pc.flat_cell_mesh(
        tmp_path, [("sub", 0.25, 3), ("slab", pc.F1_H, 3), ("air", 0.25, 3)], 2
    )
    materials = _f1_materials()
    stack = gfem.Background(
        [materials["hs"], materials["film"], materials["sub"]],
        interfaces=-np.array([0.22, 0.1]) * UM,
    )

    def build(eps):
        return gfem.Model(
            mesh,
            materials={
                "sub": materials["sub"],
                "slab": gfem.MaterialField(eps_r=eps),
                "air": materials["air"],
            },
            boundaries=[
                gfem.Periodic(("x_min", "x_max")),
                gfem.Periodic(("y_min", "y_max")),
            ],
            ports=[],
            background=stack,
        )

    bare = build(4.0)
    k = bare.bloch_wave_vector("z_max", F, theta=math.radians(40.0))
    ports = [
        port
        for surface in ("z_max", "z_min")
        for port in gfem.diffraction.floquet_ports(
            bare, surface, F, wave_vector=k, options=OPTIONS
        )
    ]
    name = "z_max (0, 0) TE"

    def reflectance(eps):
        problem = gfem.Driven(frequency=F, wave_vector=k, excite=[name])
        s = gfem.solve(build(eps).replace(ports=ports), problem, options=OPTIONS).s
        return jnp.abs(s[name, name][0]) ** 2

    h = 1e-4
    fd = (reflectance(4.0 + h) - reflectance(4.0 - h)) / (2 * h)
    # The central difference has truncation h^2 f'''/6 = 2e-9 f''' (f''' of order
    # 1 per unit eps^3) and the solves' relative error 1e-9 over 2h = 5e-6 of
    # R = 0.1: a relative 1e-4 of the derivative 0.0857 covers both.
    assert float(jax.grad(reflectance)(4.0)) == pytest.approx(float(fd), rel=1e-4)
