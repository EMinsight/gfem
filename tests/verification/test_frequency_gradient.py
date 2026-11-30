r"""Gradients by the driven frequencies against finite differences.

`jax.grad` by the frequency vector of a uniform sweep, against the
fourth-order central difference (`finite_differences.derivative`) along a
random unit direction in frequency space. The backward adds, per frequency,
:math:`\operatorname{Re}[\Lambda^\mathsf{T}(b' - A'x)]` with
:math:`A' = \sum_k\theta_k'(\omega)A_k` (the pieces' slopes), the lumped
loads' :math:`b' = b/\omega`, the dipoles' load slopes and the emitted
power's own term; a perfectly matched layer holds its pinned stretch.

The step is :math:`h = 10^{-3}\bar f` (relative step :math:`s = 10^{-3}`):
the fourth-order truncation is about :math:`10\,s^4 = 10^{-11}` relative, and
the round-off :math:`1.5\,\delta/s = 1.5\times10^{-9}` with
:math:`\delta = 10^{-12}`, the relative noise of a direct solve on these
grids. The gate is `finite_differences.RTOL` (1e-6) at both :math:`h` and
:math:`h/2`. Measured relative errors at :math:`h` and :math:`h/2`
(one thread):

- lumped line (an R, L, C port, an R, L, C sheet, 5.0, 5.6, 6.3 GHz):
  Re S21 4.4e-10, 1.3e-9; Im S21 1.9e-10, 1.2e-10; :math:`|S_{11}|^2`
  5.3e-11, 2.7e-10; :math:`\sum_n\arg S_{21}` 1.5e-10, 1.6e-10;
- dispersive line, Re S21, :math:`|S_{11}|^2`, :math:`\sum_n\arg S_{21}`:
  Debye and Djordjevic-Sarkar 1.8e-11 to 3.4e-9; Lorentz behind first-order
  absorbing sides 2.3e-11 to 2.9e-10, behind second-order ones 9.4e-12 to
  2.6e-9; Drude and Lorentz 8.6e-12 to 4.4e-10;
- dipoles in a box closed by a pinned layer: emitted power 3.5e-12,
  1.3e-12 (electric), 2.4e-12, 1.8e-11 (magnetic); a probed field
  2.1e-12, 8.9e-12 (electric).

The group delay :math:`\tau_n = -\partial\arg S_{21}/\partial\omega_n` of
every row comes from one reverse pass of :math:`\sum_n\arg S_{21}(f_n)`:
every port is excited, so the S adjoints are the ports' own solutions and the
backward solves and factorizes nothing.
"""

import math

import free_space_cases as fsc
import gradient_cases as gc
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from finite_differences import RTOL, derivative, unit_directions

import gfem
from gfem._engine import cache, system_operator

OPTIONS = gfem.SolverOptions(linear_solver="direct", threads=1)
#: The relative step: see the module docstring.
STEP = 1e-3
#: The lumped line's sweep (Hz).
LUMPED_FREQUENCIES = (5.0e9, 5.6e9, 6.3e9)
#: The dispersive line's laws, the order of the absorbing sides beside them
#: (``None``: none), and their sweeps.
LAW_CASES = {
    "relaxation": ("relaxation", None),
    "lorentz_absorbing": ("lorentz", 1),
    "lorentz_absorbing_2": ("lorentz", 2),
    "poles": ("poles", None),
}
#: The dipoles' sweep about the box's design frequency.
DIPOLE_FREQUENCIES = tuple(fsc.F0 * np.array([0.95, 1.0, 1.05]))
#: A dipole in the box's air, off its grid's faces, and a probe point (um).
DIPOLE_POSITION = np.array([0.47, 0.53, 0.56]) * fsc.UM
PROBE_POINT = np.array([0.3, 0.4, 0.7]) * fsc.UM
DIPOLES = {
    "electric": gfem.ElectricDipole(
        "d", position=DIPOLE_POSITION, moment=(1e-30, 0, 0)
    ),
    "magnetic": gfem.MagneticDipole(
        "d", position=DIPOLE_POSITION, moment=(0, 0, 1e-22)
    ),
}


def _errors(objective, frequencies, seed=0):
    """Relative errors of ``grad . d`` against the difference at h and h/2."""
    f = np.asarray(frequencies, float)
    (d,) = unit_directions(np.random.default_rng(seed), f.shape, 1)
    along = float(np.asarray(jax.grad(objective)(jnp.asarray(f))) @ d)
    h = STEP * float(np.mean(f))
    out = []
    for step in (h, h / 2):
        fd = derivative(objective, jnp.asarray(f), d, step)
        out.append(abs(along - fd) / abs(fd))
    return out


def _assert_matches(objective, frequencies):
    errors = _errors(objective, frequencies)
    assert max(errors) <= RTOL, errors


def _s(model):
    def s(frequency):
        return gfem.solve(model, gfem.Driven(frequency), options=OPTIONS).s.values

    return s


@pytest.fixture(scope="module")
def lumped(tmp_path_factory):
    return gc.lumped_line(gc.sheet_mesh(tmp_path_factory.mktemp("lumped")), gc.LUMPED)


#: The S objectives, each of the whole sweep.
S_OBJECTIVES = {
    "re_s21": lambda s: jnp.sum(jnp.real(s[:, 1, 0])),
    "im_s21": lambda s: jnp.sum(jnp.imag(s[:, 1, 0])),
    "s11_squared": lambda s: jnp.sum(jnp.abs(s[:, 0, 0]) ** 2),
    "phase_s21": lambda s: jnp.sum(jnp.angle(s[:, 1, 0])),
}


@pytest.mark.parametrize("name", list(S_OBJECTIVES))
def test_the_lumped_line_s_by_the_frequencies(lumped, name):
    s, reduce = _s(lumped), S_OBJECTIVES[name]
    _assert_matches(lambda f: reduce(s(f)), LUMPED_FREQUENCIES)


@pytest.fixture(scope="module")
def dispersive_mesh(tmp_path_factory):
    return gc.dispersive_mesh(tmp_path_factory.mktemp("dispersive"))


@pytest.mark.parametrize("name", ["re_s21", "s11_squared", "phase_s21"])
@pytest.mark.parametrize("case", list(LAW_CASES))
def test_a_dispersive_line_s_by_the_frequencies(dispersive_mesh, case, name):
    law, absorbing = LAW_CASES[case]
    model = gc.dispersive_line(dispersive_mesh, gc.LAWS[law], absorbing=absorbing)
    s, reduce = _s(model), S_OBJECTIVES[name]
    _assert_matches(lambda f: reduce(s(f)), gc.LAW_FREQUENCIES[law])


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    """The unit cube of air in a layer pinned at the design frequency."""
    path = fsc.dipole_box(tmp_path_factory.mktemp("box") / "box.msh", cells=4)
    return gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"air": gfem.Material(), "pml": gfem.Material()},
        pml=gfem.PML("pml", reference_frequency=fsc.F0),
    )


def _dipole_result(model, dipole, frequency):
    problem = gfem.Driven(frequency, sources=dipole, keep_fields=True)
    return gfem.solve(model, problem, options=OPTIONS)


@pytest.mark.parametrize("kind", list(DIPOLES))
def test_a_dipoles_emitted_power_by_the_frequencies(box, kind):
    dipole = DIPOLES[kind]
    # the bulk power at the design frequency makes the objective O(1)
    scale = fsc.bulk_power(
        2 * math.pi * fsc.F0, np.asarray(dipole.moment), magnetic=kind == "magnetic"
    )

    def objective(f):
        return jnp.sum(_dipole_result(box, dipole, f).emitted_power["d"]) / scale

    _assert_matches(objective, DIPOLE_FREQUENCIES)


@pytest.mark.parametrize("kind", list(DIPOLES))
def test_a_dipoles_probed_field_by_the_frequencies(box, kind):
    dipole = DIPOLES[kind]
    n = len(DIPOLE_FREQUENCIES)

    def energy(f):
        fields = _dipole_result(box, dipole, f).e_fields
        return sum(jnp.sum(jnp.abs(fields[k].at(PROBE_POINT)) ** 2) for k in range(n))

    scale = float(energy(jnp.asarray(DIPOLE_FREQUENCIES)))
    _assert_matches(lambda f: energy(f) / scale, DIPOLE_FREQUENCIES)


@pytest.fixture
def counted(monkeypatch):
    """Counts the system factorizations and the adjoint solves."""
    calls = {"factorizations": 0, "adjoint solves": 0}
    factorize = system_operator.refactorize_or_prepare
    solve_adjoint = system_operator.SystemOperator.solve_adjoint

    def counted_factorize(*args, **kwargs):
        calls["factorizations"] += 1
        return factorize(*args, **kwargs)

    def counted_solve(self, *args, **kwargs):
        calls["adjoint solves"] += 1
        return solve_adjoint(self, *args, **kwargs)

    monkeypatch.setattr(system_operator, "refactorize_or_prepare", counted_factorize)
    monkeypatch.setattr(system_operator.SystemOperator, "solve_adjoint", counted_solve)
    return calls


def test_the_group_delay_from_one_reverse_pass(lumped, counted):
    s = _s(lumped)

    def phase(f):
        return jnp.sum(jnp.angle(s(f)[:, 1, 0]))

    f = jnp.asarray(LUMPED_FREQUENCIES)
    # no factors kept from an earlier test
    cache.release_memory()
    s(f)
    forward = dict(counted)
    gradient = np.asarray(jax.grad(phase)(f))
    # the reverse pass adds no factorization and no adjoint solve: every port
    # is excited, so S's adjoints are the ports' own solutions
    assert counted["adjoint solves"] == 0
    assert counted["factorizations"] == 2 * forward["factorizations"]
    delay = -gradient / (2 * math.pi)
    h = STEP * float(np.mean(LUMPED_FREQUENCIES))
    for n, row in enumerate(np.eye(len(LUMPED_FREQUENCIES))):
        # each row's phase reads its own frequency only
        slope = derivative(phase, f, row, h)
        expected = -slope / (2 * math.pi)
        assert abs(delay[n] - expected) <= RTOL * abs(expected), (n, delay[n])


def test_the_frequency_gradient_beside_a_wave_port_raises(tmp_path):
    model = gc.wave_line(gc.wave_mesh(tmp_path), "lossy")

    def objective(f):
        return jnp.sum(jnp.real(_s(model)(f)))

    with pytest.raises(
        gfem.NonDifferentiableError, match=r"problem\.frequency.*wave ports"
    ):
        jax.grad(objective)(jnp.asarray([11e9, 12e9]))
