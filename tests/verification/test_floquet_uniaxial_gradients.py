"""Gradients of a solve through a Floquet face over a transverse-isotropic medium.

The c-cut of a uniaxial crystal (optic axis along the face normal) behind the
bottom face of a laterally uniform cell: the incident layer on top is
isotropic, a thin film in the middle has a design permittivity. The orders of
the bottom face have one propagation constant per polarization (TE: the
ordinary wave, TM: the extraordinary one), so the derivative of the solve by
the Bloch wave vector, by the angle of `Model.bloch_wave_vector` (one wave
vector per polarization) and by the film's permittivity is checked against
fourth-order central differences of the public solve, per polarization.

Error model (the same as the layered regimes'): a fourth-order central
difference at step :math:`h` has the relative error :math:`a\\,t^4 + 1.5\\,
\\delta\\,|J|/(h\\,G)`, with :math:`t=h/L`, :math:`L` the distance of the input
to the nearest singularity of S, :math:`\\delta` the round-off of one S sample
(2e-15 relative on one thread and a direct factorization), :math:`J` the
functional and :math:`G` its derivative. At :math:`h=2\\times10^{-3}L`
truncation is :math:`1.6\\times10^{-11}a` and round-off :math:`1.5\\times
10^{-12}|J|/(L G)`: both far under the 1e-8 solve gate when :math:`a` and
:math:`|J|/(LG)` are of order 1 (measured below). The difference is rerun at
:math:`h/2`: truncation falls by 16, round-off doubles.
"""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pytest
from finite_differences import derivative

import gfem
from gfem import _floquet

F = pc.F1_FREQUENCY
K0 = 2 * math.pi * F / pc.C0
#: One thread and a direct factorization: one S sample carries the round-off
#: delta of about 2e-15 relative that the steps below are derived for. Order 2
#: is the order of every difference cell.
SERIAL = gfem.SolverOptions(order=2, threads=1, linear_solver="direct")
#: h = STEP L (see the module docstring), and the solve gate.
STEP = 2e-3
GATE = 1e-8
POLARIZATIONS = ("TE", "TM")
#: The c-cut of the uniaxial medium (its light lines are 1.5 k0 for TE and
#: 2.25 k0 for TM), and the film's starting permittivity.
CUT = {"eps_t": 2.25, "eps_n": 5.0625, "mu_t": 1.0, "mu_n": 1.0}
FILM = 4.0
#: Thicknesses, um, and cells: the lower medium, the film, the incident layer.
D_LOW, D_FILM, H_UP = 0.3, 0.1, 0.3
CELLS = (6, 3, 3)
DENSE_CELLS = 12


def _mesh(directory, up_cells):
    layers = [
        ("low", D_LOW, CELLS[0]),
        ("film", D_FILM, CELLS[1]),
        ("up", H_UP, up_cells),
    ]
    return pc.flat_cell_mesh(directory, layers, 4)


@pytest.fixture(scope="module")
def meshes(tmp_path_factory):
    return {
        "air": _mesh(tmp_path_factory.mktemp("f5_air"), CELLS[2]),
        "dense": _mesh(tmp_path_factory.mktemp("f5_dense"), DENSE_CELLS),
    }


class _Cell:
    """The c-cut cell at one design: its solves, memoized, and the functionals.

    ``excite`` is the face whose (0, 0) orders are the columns of S;
    the functional of a polarization reads that polarization's column with
    fixed random weights: a real part and a power of every entry.
    """

    def __init__(self, mesh, *, incident, excite, theta, phi=0.0, pol=None, offset=0.0):
        field = gfem.MaterialField.uniform("film", gfem.Material(eps_r=FILM))
        low = gfem.Material(
            eps_r=(CUT["eps_t"], CUT["eps_t"], CUT["eps_n"]),
            mu_r=(CUT["mu_t"], CUT["mu_t"], CUT["mu_n"]),
        )
        bare = gfem.Model(
            mesh,
            materials={"low": low, "film": field, "up": gfem.Material(eps_r=incident)},
            boundaries=[
                gfem.Periodic(("x_min", "x_max")),
                gfem.Periodic(("y_min", "y_max")),
            ],
            ports=[],
        )
        self.excite, self.phi = excite, phi
        self.bare = bare
        self.theta = theta
        self.pol = pol
        self.k = np.asarray(self._wave_vector(theta, pol), float)
        # every modelled order of both faces, and the specular order in both
        # polarizations even where neither propagates
        ports = [
            port
            for surface in ("z_max", "z_min")
            for port in gfem.diffraction.floquet_ports(
                bare,
                surface,
                F,
                wave_vector=tuple(self.k),
                options=SERIAL,
                offset=offset,
            )
        ]
        named = {p.name for p in ports}
        ports += [
            gfem.FloquetPort(name, surface, order=(0, 0), polarization=p, offset=offset)
            for surface in ("z_max", "z_min")
            for p in POLARIZATIONS
            if (name := f"{surface} (0, 0) {p}") not in named
        ]
        self.model = bare.replace(ports=ports)
        self._memo: dict = {}
        rng = np.random.default_rng(5)
        shape = (len(ports), 2)
        self.w = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        self.w2 = rng.standard_normal(shape)

    def _wave_vector(self, theta, pol):
        """The wave vector of an angle ``theta`` (rad) at the exciting face."""
        return self.bare.bloch_wave_vector(
            self.excite, F, theta=theta, phi=self.phi, polarization=pol
        )

    def s(self, p, eps_film):
        """S ``(ports, 2)`` at the in-plane wave vector ``p``, film eps ``eps_film``."""
        return self.solved(p, eps_film)[0]

    def solved(self, p, eps_film):
        """``(S, z_ref)``, ``(ports, 2)`` and ``(ports,)``, of the same solve."""
        traced = any(isinstance(v, jax.core.Tracer) for v in (p, eps_film))
        key = None if traced else (tuple(map(float, p)), float(eps_film))
        if key is not None and key in self._memo:
            return self._memo[key]
        field = gfem.MaterialField.uniform("film", gfem.Material(eps_r=FILM))
        model = self.model.with_material(
            "film", dataclasses.replace(field, eps_r=eps_film)
        )
        problem = gfem.Driven(
            F,
            wave_vector=jnp.stack([p[0], p[1], 0.0 * p[0]]),
            excite=[f"{self.excite} (0, 0) {pol}" for pol in POLARIZATIONS],
            keep_fields=False,
        )
        result = gfem.solve(model, problem, options=SERIAL).s
        out = (result.values[0], result.z_ref[0])
        if key is not None:
            self._memo[key] = out
        return out

    def functional(self, p, eps_film, pol):
        """Real part and power of the polarization ``pol``'s column of S."""
        column = POLARIZATIONS.index(pol)
        s = self.s(p, eps_film)[:, column]
        return jnp.sum(jnp.real(self.w[:, column] * s)) + jnp.sum(
            self.w2[:, column] * jnp.abs(s) ** 2
        )

    def tables(self, p):
        k = (float(p[0]), float(p[1]), 0.0)
        return _floquet.order_table(self.model, [F], [k], SERIAL)

    def modelled(self, p):
        return {s: tuple(t.modelled) for s, t in self.tables(p).items()}

    def kappa_length(self, pol):
        r"""L for the wave vector of polarization ``pol``, rad/m.

        The curvature scale of :math:`\gamma(\kappa)`: the smaller of k0 and
        the distance of each modelled order's in-plane wave number to the
        light line of the polarization, in the medium behind every face
        (TE: :math:`k_0\sqrt{\varepsilon_t\mu_n}`, TM:
        :math:`k_0\sqrt{\varepsilon_n\mu_t}`). Nothing else limits it: a
        bound mode of the film needs :math:`\kappa` above the light line of
        both of its claddings, and the cases below sit under one of them.
        """
        best = K0
        for table in self.tables(self.k[:2]).values():
            kappa, _, eps_t, eps_n, mu_t, mu_n, _ = table.exterior_inputs
            den = (eps_t * mu_n) if pol == "TE" else (eps_n * mu_t)
            line = K0 * np.sqrt(np.ravel(den)[0])
            kt = np.asarray(kappa)[0][table.modelled]
            best = min(best, float(np.abs(kt - line).min()))
        return best

    def eps_length(self):
        r"""L for the film's permittivity: its distance to the film's light line.

        :math:`\gamma_\mathrm{film}^2=\kappa^2-k_0^2\varepsilon` vanishes at
        :math:`\varepsilon=(\kappa/k_0)^2`: a guided mode of the film enters
        its spectrum there.
        """
        return abs(FILM - (np.hypot(*self.k[:2]) / K0) ** 2)


def _assert_matches(got, fds):
    """The gradient against the differences at h and h / 2.

    Returns the two errors relative to the difference at h / 2, which the tests'
    comments record.
    """
    assert fds[-1] != 0.0, "a zero derivative would pass any zero gradient"
    errors = [abs(got - fd) / abs(fds[-1]) for fd in fds]
    assert max(errors) <= GATE, (got, fds)
    return errors


def _differences(objective, p0, d, length, keeps):
    """Fourth-order differences of ``objective`` at h = STEP L and at h / 2.

    ``keeps(t)`` must hold at ``t = +-2h``, the stencil's ends: the modelled
    orders are piecewise constant in the inputs, and a stencil across a change
    would read a jump.
    """
    out = []
    for h in (STEP * length, STEP * length / 2):
        assert keeps(-2 * h)
        assert keeps(2 * h)
        out.append(derivative(objective, p0, d, h))
    return out


#: ``(mesh, incident eps, exciting face, theta in degrees or None, phi in
#: degrees)``; theta ``None`` is kappa = 1.8 k0.
CASES = {
    # both polarizations propagate in every layer: kappa = 0.5 k0 (L = 0.5 k0,
    # the air's light line) and 0.42 k0 (L = 0.58 k0)
    "air from above": ("air", 1.0, "z_max", 30.0, 0.0),
    "air from above, conical": ("air", 1.0, "z_max", 25.0, 30.0),
    # kappa = 1.8 k0: TE (light line 1.5 k0) is evanescent in the lower
    # medium, TM (2.25 k0) propagates. Each polarization's L is 0.2 k0 here,
    # from the (-1, 0) order of the dense incident layer (kappa = 3.2 k0, 0.2
    # k0 past its light line 3 k0): the TE and TM distances of the specular
    # order, 0.3 k0 and 0.45 k0, are farther
    "one polarization propagates": ("dense", 9.0, "z_max", None, 0.0),
}


@pytest.mark.parametrize("pol", POLARIZATIONS)
@pytest.mark.parametrize("name", list(CASES))
def test_the_wave_vector_gradient_matches_fourth_order_differences(meshes, name, pol):
    # L comes from `kappa_length`: no bound mode of the film (eps 4, index 2)
    # exists below the light line of both of its claddings, and every kappa
    # here is under the incident layer's or the lower medium's.
    # Measured relative error at h and at h / 2, in that order:
    # air TE 2.9e-11 and 3.5e-13; air TM 1.5e-11 and 7.7e-13;
    # conical TE 3.2e-11 and 3.0e-12; conical TM 2.0e-11 and 4.6e-12;
    # one polarization propagating, TE 5.2e-12 and 5.7e-12, TM 4.2e-13 and
    # 1.1e-12. Truncation falls by 16 from h to h / 2 until the round-off
    # floor of about 1e-12.
    mesh, incident, face, theta, phi = CASES[name]
    th = math.asin(1.8 / math.sqrt(incident)) if theta is None else math.radians(theta)
    cell = _Cell(
        meshes[mesh], incident=incident, excite=face, theta=th, phi=math.radians(phi)
    )
    d = np.array([math.cos(cell.phi), math.sin(cell.phi)])
    p0 = jnp.asarray(cell.k[:2])
    base = cell.modelled(cell.k[:2])

    def objective(p):
        return cell.functional(p, FILM, pol)

    got = float(jax.grad(objective)(p0) @ jnp.asarray(d))
    fds = _differences(
        objective,
        p0,
        jnp.asarray(d),
        cell.kappa_length(pol),
        lambda t: cell.modelled(cell.k[:2] + t * d) == base,
    )
    _assert_matches(got, fds)


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_the_angle_gradient_goes_through_the_wave_vector_of_that_polarization(
    meshes, pol
):
    # the angle of the uniaxial medium names a TE or a TM wave: different wave
    # vectors at one angle, and d/dtheta runs through that polarization's own
    # `bloch_wave_vector`
    theta = math.radians(22.0)
    cell = _Cell(meshes["air"], incident=1.0, excite="z_min", theta=theta, pol=pol)
    base = cell.modelled(cell.k[:2])

    def wave_vector(t):
        return cell.bare.bloch_wave_vector("z_min", F, theta=t, polarization=pol)

    def objective(t):
        return cell.functional(wave_vector(t)[:2], FILM, pol)

    got = float(jax.grad(objective)(jnp.asarray(theta)))
    # L in the angle is L(kappa) / (d kappa / d theta), L(kappa) = 0.438 k0 (TE)
    # and 0.415 k0 (TM): the air's light line. The slope comes from the closed
    # form (a centred difference of 1e-4 rad of an analytic function: only the
    # step's scale depends on it)
    eps = 1e-4
    slope = (
        float(np.hypot(*wave_vector(theta + eps)[:2]))
        - float(np.hypot(*wave_vector(theta - eps)[:2]))
    ) / (2 * eps)
    fds = _differences(
        objective,
        jnp.asarray(theta),
        1.0,
        cell.kappa_length(pol) / abs(slope),
        lambda t: cell.modelled(np.asarray(wave_vector(theta + t))[:2]) == base,
    )
    _assert_matches(got, fds)
    # TE and TM waves of this angle differ, so a gradient through the
    # isotropic wave vector would be wrong: kappa = 0.562 k0 (TE), 0.585 k0 (TM)
    other = "TM" if pol == "TE" else "TE"
    k_other = cell.bare.bloch_wave_vector("z_min", F, theta=theta, polarization=other)
    assert abs(cell.k[0] - k_other[0]) > 1e-2 * K0


@pytest.mark.parametrize("pol", POLARIZATIONS)
@pytest.mark.parametrize("name", ["air from above", "one polarization propagates"])
def test_the_gradient_by_the_films_permittivity_matches_fourth_order_differences(
    meshes, name, pol
):
    # the film is interior, so S depends on eps through the meshed operator
    # with the wave vector held. L is the distance in eps to the film's light
    # line eps = (kappa / k0)^2, where its guided mode enters (3.75 and 0.76)
    mesh, incident, face, theta, phi = CASES[name]
    th = math.asin(1.8 / math.sqrt(incident)) if theta is None else math.radians(theta)
    cell = _Cell(
        meshes[mesh], incident=incident, excite=face, theta=th, phi=math.radians(phi)
    )
    p0 = jnp.asarray(cell.k[:2])

    def objective(e):
        return cell.functional(p0, e, pol)

    got = float(jax.grad(objective)(jnp.asarray(FILM)))
    fds = _differences(
        objective, jnp.asarray(FILM), 1.0, cell.eps_length(), lambda _t: True
    )
    _assert_matches(got, fds)


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_the_orders_of_a_traced_wave_vector_carry_the_gamma_of_their_polarization(
    meshes, pol
):
    # the leaves a solve with a traced wave vector reports for its orders are
    # exact functions of it: gamma^2 = (mu_t / mu_n) kappa^2 - k0^2 eps_t mu_t
    # (TE), (eps_t / eps_n) kappa^2 - k0^2 eps_t mu_t (TM), so the derivative
    # of gamma is (ratio) kappa / gamma. kappa = 1.8 k0: TE is evanescent
    # (gamma real), TM propagates (gamma imaginary)
    cell = _Cell(meshes["dense"], incident=9.0, excite="z_max", theta=math.asin(0.6))
    name = f"z_min (0, 0) {pol}"
    ratio = CUT["mu_t"] / CUT["mu_n"] if pol == "TE" else CUT["eps_t"] / CUT["eps_n"]
    k_medium2 = K0**2 * CUT["eps_t"] * CUT["mu_t"]

    def gamma(kx):
        problem = gfem.Driven(
            F,
            wave_vector=jnp.stack([kx, 0.0 * kx, 0.0 * kx]),
            excite=[f"z_max (0, 0) {pol}"],
            keep_fields=False,
        )
        order = gfem.solve(cell.model, problem, options=SERIAL).diffraction_orders[name]
        return order.gamma[0]

    kx = float(cell.k[0])
    value = complex(gamma(jnp.asarray(kx)))
    expected = complex(np.sqrt(ratio * kx**2 - k_medium2 + 0j))
    # the same square root by two routes (JAX and NumPy): a few ulp
    assert value == pytest.approx(expected, rel=1e-13, abs=0)
    # the derivative of real and imaginary parts of gamma
    re = float(jax.grad(lambda x: jnp.real(gamma(x)))(jnp.asarray(kx)))
    im = float(jax.grad(lambda x: jnp.imag(gamma(x)))(jnp.asarray(kx)))
    d_gamma = ratio * kx / expected
    assert re == pytest.approx(d_gamma.real, rel=1e-13, abs=1e-13 * abs(d_gamma))
    assert im == pytest.approx(d_gamma.imag, rel=1e-13, abs=1e-13 * abs(d_gamma))


def test_the_reference_impedance_gradient_follows_the_wave_vector_per_polarization(
    meshes,
):
    # z_ref of a port is its order's wave impedance: the uniaxial face's TE
    # and TM ports have different ones, and different derivatives. Both
    # polarizations propagate at kappa = 0.5 k0 in every layer (L = 0.5 k0),
    # so every port reads. Measured: errors at h and h / 2 are in the
    # assertion's output
    mesh, incident, face, theta, _phi = CASES["air from above"]
    cell = _Cell(
        meshes[mesh], incident=incident, excite=face, theta=math.radians(theta)
    )
    rng = np.random.default_rng(3)
    weights = rng.standard_normal(len(cell.model.ports))
    p0 = jnp.asarray(cell.k[:2])
    d = jnp.asarray([1.0, 0.0])
    base = cell.modelled(cell.k[:2])

    def objective(p):
        z = cell.solved(p, FILM)[1]
        return jnp.sum(weights * jnp.real(z))

    assert np.isfinite(np.asarray(cell.solved(p0, FILM)[1])).all()
    got = float(jax.grad(objective)(p0) @ d)
    fds = _differences(
        objective,
        p0,
        d,
        cell.kappa_length("TM"),
        lambda t: cell.modelled(cell.k[:2] + t * np.asarray(d)) == base,
    )
    _assert_matches(got, fds)


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_the_deembedding_follows_the_gamma_of_each_polarization(meshes, pol):
    # ports 0.05 um out of their faces read S times exp(gamma l) with the
    # polarization's own gamma: TE decays (evanescent) and TM oscillates in
    # the lower medium at kappa = 1.8 k0. L = 0.2 k0 as for the same cell
    # without the offset (the factor is smooth over it: gamma l = 0.3 at most)
    mesh, incident, face, _, _ = CASES["one polarization propagates"]
    cell = _Cell(
        meshes[mesh],
        incident=incident,
        excite=face,
        theta=math.asin(1.8 / 3.0),
        offset=0.05 * pc.UM,
    )
    p0 = jnp.asarray(cell.k[:2])
    d = jnp.asarray([1.0, 0.0])
    base = cell.modelled(cell.k[:2])

    def objective(p):
        return cell.functional(p, FILM, pol)

    got = float(jax.grad(objective)(p0) @ d)
    fds = _differences(
        objective,
        p0,
        d,
        cell.kappa_length(pol),
        lambda t: cell.modelled(cell.k[:2] + t * np.asarray(d)) == base,
    )
    _assert_matches(got, fds)
