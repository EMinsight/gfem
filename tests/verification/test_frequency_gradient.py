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
  2.1e-12, 8.9e-12 (electric);
- wave line (11, 12, 13.1 GHz), Re S21, Im S21, :math:`|S_{11}|^2`,
  :math:`\sum_n\arg S_{21}`: lossless 7.9e-12 to 3.3e-10; lossy leads with
  offsets 6.9e-12 to 2.0e-9; a lossy wave port beside a lumped one 1.4e-12
  to 1.4e-9; a voltage path (S, :math:`Z_{PV}`, ``z_ref`` and
  :math:`\gamma`) 2.5e-11 to 3.9e-11;
- the hybrid line's shared surfaces (58, 60, 62.5 GHz), two modes per end:
  7.8e-13 to 7.1e-10;
- a dipole's port wave on a wave port line closed by a pinned layer, with
  Re S11: 5.4e-10, 3.9e-11;
- six frequencies, three of them on the reduced port mode model:
  3.6e-12, 1.5e-10.

A wave port's mode follows the frequency: the backward's port pass adds,
per row, the pencil's slope through :math:`k_0 = \omega/c`, the pairing's
:math:`1/\omega` and the power normalization's; the Robin term, the modal
correction, the excitation, the S functional and the de-embedding read the
frequency through the modes alone.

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
import pml_cases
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


# --- wave ports ----------------------------------------------------------------

#: The wave lines' sweep (Hz): up to three frequencies, every port mode is an
#: exact solve.
WAVE_FREQUENCIES = (11e9, 12e9, 13.1e9)
#: Six: the port mode sweep's reduced model gives the rows between its samples.
WAVE_SWEEP = (10e9, 11e9, 12e9, 13.1e9, 14e9, 15.2e9)
#: The hybrid line's sweep, its two modes per end propagating (Hz).
HYBRID_FREQUENCIES = (58e9, 60e9, 62.5e9)
#: The slab line's dipole, between the port and the slab, off the grid's faces.
LINE_DIPOLE = gfem.ElectricDipole(
    "d", position=np.array([0.07, 0.13, 0.44]) * 1e-6, moment=(0.0, 1e-28, 0.3e-28)
)


@pytest.fixture(scope="module")
def wave_mesh(tmp_path_factory):
    return gc.wave_mesh(tmp_path_factory.mktemp("wave"))


@pytest.mark.parametrize("name", list(S_OBJECTIVES))
@pytest.mark.parametrize("port", ["lossless", "lossy", "mixed"])
def test_a_wave_line_s_by_the_frequencies(wave_mesh, port, name):
    # "lossy" de-embeds both ports by their offsets; "mixed" is a lossy wave
    # port p1 beside a lumped p2, so both loads' slopes meet in one row
    s, reduce = _s(gc.wave_line(wave_mesh, port)), S_OBJECTIVES[name]
    _assert_matches(lambda f: reduce(s(f)), WAVE_FREQUENCIES)


#: The hybrid line's objectives: S from p1's first mode to p2's first.
HYBRID_OBJECTIVES = {
    "re_s21": lambda s: jnp.sum(jnp.real(s[:, 2, 0])),
    "s11_squared": lambda s: jnp.sum(jnp.abs(s[:, 0, 0]) ** 2),
    "phase_s21": lambda s: jnp.sum(jnp.angle(s[:, 2, 0])),
}


@pytest.mark.parametrize("name", list(HYBRID_OBJECTIVES))
def test_a_shared_surface_s_by_the_frequencies(tmp_path_factory, name):
    # two modes per end on one shared surface: the modal correction and the
    # pairing of each mode follow the frequency
    mesh = gc.hybrid_mesh(tmp_path_factory.mktemp("hybrid"), cells=(4, 2, 2))
    model, reduce = gc.hybrid_line(mesh), HYBRID_OBJECTIVES[name]

    def objective(f):
        problem = gfem.Driven(f, excite="p1_m1")
        return reduce(gfem.solve(model, problem, options=OPTIONS).s.values)

    _assert_matches(objective, HYBRID_FREQUENCIES)


@pytest.mark.parametrize("name", ["re_s21", "phase_s21"])
def test_a_voltage_path_s_and_impedance_by_the_frequencies(wave_mesh, name):
    # p1's voltage path: the pseudo-wave's normalization reads the frequency,
    # and Z_PV and z_ref follow it; every port's gamma rides along
    model, reduce = gc.face_line(wave_mesh, "face_path"), S_OBJECTIVES[name]

    def objective(f):
        result = gfem.solve(model, gfem.Driven(f), options=OPTIONS)
        rows = range(len(WAVE_FREQUENCIES))
        return gc.face_functional(
            result, rows, paths=("p1",), s_part=reduce(result.s.values)
        )

    _assert_matches(objective, WAVE_FREQUENCIES)


@pytest.fixture(scope="module")
def slab_line(tmp_path_factory):
    """`pml_cases.slab_line` with a wave port and a layer pinned at its F0."""
    path = pml_cases.slab_line(tmp_path_factory.mktemp("slab") / "line.msh")
    return gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={
            "air": gfem.Material(),
            "pml": gfem.Material(),
            "slab": gfem.Material(eps_r=2.25, tan_delta=0.05),
        },
        boundaries=[gfem.PEC("pec")],
        ports=[gfem.WavePort("p1", "port")],
        pml=gfem.PML("pml", reference_frequency=pml_cases.F0),
    )


def test_a_dipoles_port_wave_by_the_frequencies(slab_line):
    # the port wave of a dipole: the wave port's S functional on the dipole's
    # solution, with the port's own column and S11 in the same backward
    frequencies = tuple(pml_cases.F0 * np.array([0.95, 1.0, 1.05]))

    def result(f):
        problem = gfem.Driven(f, sources=LINE_DIPOLE)
        return gfem.solve(slab_line, problem, options=OPTIONS)

    scale = float(jnp.sum(jnp.abs(result(jnp.asarray(frequencies)).port_waves) ** 2))

    def objective(f):
        r = result(f)
        waves = jnp.sum(jnp.abs(r.port_waves) ** 2) / scale
        return waves + jnp.sum(jnp.real(r.s.values[:, 0, 0]))

    _assert_matches(objective, frequencies)


def test_the_offsets_add_their_phase_slopes_to_the_group_delay(wave_mesh):
    # de-embedding by offsets l_k multiplies S21 by exp(gamma_1 l_1 + gamma_2
    # l_2): arg S21 gains sum_k l_k Im gamma_k, so its frequency gradient
    # gains sum_k l_k d(Im gamma_k)/df, read from the modes' own gradient. The
    # two 3D solves differ only in their offsets; their gradients (some 1.4e-10
    # s) cancel to the offsets' share (1.4e-11 s), so each gradient's
    # round-off grows tenfold in the difference. Measured over 1, 2, 4 and 8
    # threads: 2e-16 to 5.7e-14 relative; the gate of 1e-9 leaves four orders.
    offset = gc.wave_line(wave_mesh, "lossy")
    flat = offset.replace(
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")]
    )
    lengths = dict(zip(("p1", "p2"), gc.WAVE_OFFSETS["lossy"], strict=True))

    def phase(model):
        return lambda f: S_OBJECTIVES["phase_s21"](_s(model)(f))

    def offset_phase(f):
        modes = gfem.solve(flat, gfem.Driven(f), options=OPTIONS).port_modes
        return sum(
            length * jnp.sum(jnp.imag(modes[p].gamma)) for p, length in lengths.items()
        )

    f = jnp.asarray(WAVE_FREQUENCIES)
    shift = np.asarray(jax.grad(phase(offset))(f)) - np.asarray(
        jax.grad(phase(flat))(f)
    )
    expected = np.asarray(jax.grad(offset_phase)(f))
    np.testing.assert_allclose(shift, expected, rtol=1e-9, atol=0.0)


def test_a_wave_line_on_the_reduced_port_mode_model(wave_mesh):
    # six frequencies: the rows between the port mode sweep's samples read the
    # reduced model, within port_mode_tolerance (1e-6) of the exact modes,
    # while the backward pulls back the exact (polished) pair. The forward's
    # difference then sees the reduced model's error, smooth along the
    # sweep only to its tolerance: AD and FD agree to a few tolerances
    # (measured 3.6e-12 and 1.5e-10 at h and h/2: this line's reduced model
    # is far better than its tolerance).
    model = gc.wave_line(wave_mesh, "lossy")
    solved = gfem.solve(model, gfem.Driven(WAVE_SWEEP), options=OPTIONS).port_modes
    assert not np.all(np.asarray(solved["p1"].solved))
    s = _s(model)
    errors = _errors(lambda f: S_OBJECTIVES["phase_s21"](s(f)), WAVE_SWEEP)
    assert max(errors) <= 10 * OPTIONS.port_mode_tolerance, errors


def test_the_frequency_beside_a_wave_port_by_reciprocity_raises(slab_line):
    # source_fields=False reads the port waves through the ports' own
    # solutions, and the port pass that moves a wave port's mode with the
    # frequency does not run there
    def objective(f):
        problem = gfem.Driven(f, sources=LINE_DIPOLE, source_fields=False)
        result = gfem.solve(slab_line, problem, options=OPTIONS)
        return jnp.sum(jnp.abs(result.port_waves) ** 2)

    with pytest.raises(
        gfem.NonDifferentiableError, match=r"wave ports.*source_fields=False"
    ):
        jax.grad(objective)(jnp.asarray([pml_cases.F0]))
