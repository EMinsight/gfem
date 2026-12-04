r"""Perfectly matched layers against their closed-form reflection.

A PEC-backed layer of target reflection :math:`R_0` reflects
:math:`|R| = R_0^{n f \cos\theta / f_\text{ref}}` at the frequency
:math:`f`, the angle :math:`\theta` from its normal and in a background of
index :math:`n` (`gfem._pml.reflection`). The cases end a straight guide
with a layer and read :math:`|S_{11}|` at a wave port on the far end, which
is exact for the guide's mode, so :math:`|S_{11}| = |R|`:

- a TEM line (PEC y walls, PMC x walls): normal incidence;
- a TE10 guide: two plane waves at :math:`\cos\theta = \beta_{10}/k_0`;
- a periodic cell over a layer, read at a Floquet port on its top face:
  oblique incidence under the Bloch wave vector, TE and TM, in vacuum and in
  a filling of index :math:`n = 1.5`, where the vacuum angle refracts to
  :math:`\theta_n` and :math:`|R| = R_0^{n\cos\theta_n}`.

Any background fills a layer: a dispersive law, and a tilted uniaxial
medium composed by the stretch congruence. A stretched layer is the
unstretched medium over its complex depth
:math:`\tilde d = d - i\Sigma`, :math:`\Sigma = \int_0^d\sigma\,\mathrm d\xi
= -\ln R_0 / (2 k_\text{ref})`, so a PEC-backed stack has a closed form
with :math:`\tilde d` for :math:`d` (`pml_cases.uniaxial_pec_stack`):

- the TEM line filled by a lossy Lorentz law, at three frequencies;
- a tilted uniaxial substrate running into the layer under oblique
  incidence, which separates the congruence from the rules
  :math:`\Lambda\varepsilon` and :math:`\varepsilon\Lambda` (they miss
  the closed form by 0.9 to 1.5 % of the incident amplitude);
- the same under a dense cover, at the incidence where the outgoing wave
  grows inside the layer (the backward sector);
- a leaky guide whose tail and layer follow a law;
- a strip guide's port sections through side layers of a tilted medium.

Order 3 on z-layered structured meshes, :math:`h = \lambda/10`
(:math:`\lambda/14` for TE10), where the reflection floor is about
:math:`10^{-6}`; each closed form sits at least 100 times above its floor
and is asserted to 1 % (`pml_cases`); the tilted cells are gated on the
complex S, absolutely.
"""

import math
import warnings

import numpy as np
import pml_cases as pc
import pytest

import gfem
from gfem import _pml

OPTIONS = gfem.SolverOptions(order=3, linear_solver="direct")


def _s11(path, frequencies, pml, eps_r=1.0):
    mesh = gfem.Mesh.from_gmsh(path)
    material = gfem.Material(eps_r=eps_r)
    model = gfem.Model(
        mesh,
        materials={"air": material, "pml": material},
        boundaries=[gfem.PEC("pec")],
        ports=[gfem.WavePort("p1", "port")],
        pml=pml,
    )
    result = gfem.solve(model, gfem.Driven(tuple(frequencies)), options=OPTIONS)
    return np.abs(np.asarray(result.s.values)[:, 0, 0])


@pytest.fixture(scope="module")
def line(tmp_path_factory):
    return pc.tem_line(tmp_path_factory.mktemp("pml") / "line.msh")


@pytest.fixture(scope="module")
def guide(tmp_path_factory):
    return pc.te10_guide(tmp_path_factory.mktemp("pml") / "guide.msh")


def _close(measured, expected):
    assert abs(measured - expected) <= pc.REL * expected, (measured, expected)


def test_a_layer_behind_a_tem_line_reflects_its_target(line):
    (s11,) = _s11(line, [pc.F0], gfem.PML("pml", target_reflection=1e-2))
    _close(s11, 1e-2)


def test_the_lowest_solve_frequency_is_the_reference(line):
    s11 = _s11(line, [pc.F0, 1.5 * pc.F0], gfem.PML("pml", target_reflection=1e-3))
    _close(s11[0], 1e-3)
    # 10^-4.5 sits only 30 times above the floor: an absolute bound of 3 floors
    assert abs(s11[1] - _pml.reflection(1e-3, 1.5, 1.0, 1.0)) <= 3 * pc.FLOOR


def test_a_pinned_reference_frequency_sets_the_reflection(line):
    pml = gfem.PML("pml", reference_frequency=2 * pc.F0)
    (s11,) = _s11(line, [pc.F0], pml)
    _close(s11, 1e-3)


def test_a_denser_background_reflects_less(line):
    # the stretch is normalized by the vacuum wavenumber: R0^n in index n
    (s11,) = _s11(line, [pc.F0], gfem.PML("pml", target_reflection=1e-2), eps_r=2.25)
    _close(s11, 1e-3)


def _cos_te10(wavelength):
    return math.sqrt(1 - (wavelength / (2 * pc.GUIDE_SECTION[0])) ** 2)


def test_a_te10_guide_ended_by_a_layer(guide):
    (s11,) = _s11(guide, [pc.F0], gfem.PML("pml", target_reflection=1e-3))
    expected = _pml.reflection(1e-3, 1.0, 1.0, _cos_te10(1.0))
    assert expected == pytest.approx(5.807e-3, rel=1e-3)
    _close(s11, expected)


def test_a_guide_near_cutoff_reflects_more(guide):
    (s11,) = _s11(guide, [pc.F0 / 1.4], gfem.PML("pml"))
    expected = _pml.reflection(1e-6, 1.0, 1.0, _cos_te10(1.4))
    assert expected == pytest.approx(7.013e-3, rel=1e-3)
    _close(s11, expected)


def test_a_reference_frequency_at_beta_restores_the_target(guide):
    # f_ref where k0 = beta: the layer meets R0 = 1e-6 again, below the floor
    f = pc.F0 / 1.4
    (s11,) = _s11(guide, [f], gfem.PML("pml", reference_frequency=f * _cos_te10(1.4)))
    assert s11 <= pc.GUIDE_FLOOR


# --- a layer under a periodic cell --------------------------------------------------

#: Incidence angles (degrees, in vacuum) and azimuths, as the Fresnel slab's
#: conical case holds them at 40 degrees.
ANGLES = ((0.0, 0.0), (40.0, 30.0), (60.0, 0.0))
#: Cross-polarized |S| allowed: the Floquet slab's gate.
CROSS_TOL = 1e-5


@pytest.fixture(scope="module", params=[1.0, 2.25], ids=["vacuum", "eps2.25"])
def cell(request, tmp_path_factory):
    """S of the Bloch cell over a layer, at each of `ANGLES`, both polarizations."""
    eps_r = request.param
    path = pc.bloch_cell(
        tmp_path_factory.mktemp("pml") / "cell.msh", cells=pc.CELL_CELLS[eps_r]
    )
    material = gfem.Material(eps_r=eps_r)
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="um"),
        materials={"air": material, "pml": material},
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
            gfem.PEC("z_min"),
        ],
        ports=[
            gfem.FloquetPort(f"R_{pol}", "z_max", polarization=pol)
            for pol in ("TE", "TM")
        ],
        pml=gfem.PML("pml", target_reflection=1e-2),
    )
    n = math.sqrt(eps_r)
    out = []
    for theta, phi in ANGLES:
        # the vacuum angle theta refracted into the filling
        theta_n = math.asin(math.sin(math.radians(theta)) / n)
        k = model.bloch_wave_vector(
            "z_max", pc.F0, theta=theta_n, phi=math.radians(phi)
        )
        problem = gfem.Driven([pc.F0], excite=["R_TE", "R_TM"], wave_vector=k)
        with warnings.catch_warnings():
            warnings.simplefilter("error", gfem.ObliqueAbsorberWarning)
            result = gfem.solve(model, problem, options=OPTIONS)
        expected = _pml.reflection(1e-2, n * pc.F0, pc.F0, math.cos(theta_n))
        out.append((theta, expected, result.s))
    return out


@pytest.mark.parametrize("pol", ["TE", "TM"])
def test_a_layer_under_a_periodic_cell_absorbs_oblique_waves(cell, pol):
    other = "TM" if pol == "TE" else "TE"
    for theta, expected, s in cell:
        # the 1 % gate needs the closed form 100 times above the cell's floor
        assert expected >= 100 * pc.CELL_FLOOR, theta
        _close(abs(complex(s[f"R_{pol}", f"R_{pol}"][0])), expected)
        assert abs(complex(s[f"R_{other}", f"R_{pol}"][0])) <= CROSS_TOL, theta


# --- a leaky guide's resonance ------------------------------------------------------


def _ks(result):
    """The modes' k, rad/mm."""
    return np.asarray(result.omega) / (pc.C0 * 1e3)


@pytest.fixture(scope="module", params=[False, True], ids=["plain", "bloch"])
def leaky(request, tmp_path_factory):
    """The leaky guide's modes nearest its resonance: four at R0 = 1e-6, six at 1e-9.

    The second solve looks wider, so that the first's farthest mode is not
    cut from it by a neighbour's small move.
    """
    root = pc.guide_root()
    target = root.real * pc.C0 * 1e3 / (2 * math.pi)
    out = []
    for r0, n_modes in ((1e-6, 4), (1e-9, 6)):
        model, k = pc.leaky_guide_model(
            tmp_path_factory.mktemp("pml") / "guide.msh",
            bloch=request.param,
            target_reflection=r0,
        )
        problem = gfem.Eigenmode(target=target, n_modes=n_modes, wave_vector=k)
        options = gfem.SolverOptions(order=2, linear_solver="direct")
        with warnings.catch_warnings():
            # the far modes trapped below the air's cutoff may take the gain
            # sign (a unit test covers the warning)
            warnings.simplefilter("ignore", gfem.LayerClearanceWarning)
            out.append(gfem.solve(model, problem, options=options))
    return root, out


def test_a_leaky_guide_resonance_matches_its_root(leaky):
    root, (result, stricter) = leaky
    ks = _ks(result)
    nearest = int(np.argmin(np.abs(ks - root)))
    k = ks[nearest]
    assert abs(k - root) <= pc.GUIDE_K_REL * abs(root)
    q_root = abs(root) / (2 * root.imag)
    assert float(result.q[nearest]) == pytest.approx(q_root, rel=pc.GUIDE_Q_REL)
    # every mode returned is the device's: a mode of the layer would move
    # with the stretch
    others = _ks(stricter)
    for z in ks:
        assert np.min(np.abs(others - z)) <= pc.GUIDE_MOVE * abs(z), z


# --- a strip guide through side layers ----------------------------------------------

#: The strip's clearance (um) and the bound on its effective index against a
#: wide closed section, 1e-2 exp(-2 gamma_t c) with the fundamental's
#: transverse decay gamma_t = k0 sqrt(n_eff^2 - n_cl^2) = 3.13 / um.
STRIP_CLEARANCE = 1.0
STRIP_NEFF_TOL = 1.9e-5
STRIP_LENGTH = 1.0
#: Cell size (um) in the cladding and the layer, 0.1 in the core. Measured
#: at order 2, one thread: |S11| = 4.5e-5, |S21 - exp(-gamma L)| = 4.3e-4,
#: n_eff 2.7e-7 off the closed section (at 0.15: 1.3e-4, 1.7e-3, 1.0e-7).
STRIP_H = 0.1
#: A clearance where the layer perturbs the mode itself (a clearance
#: warning) and an unstretched port section mismatches it: with 0.15 um
#: cells |S11| = 2.3e-3 to 6.3e-3 without the section stretch (as more of
#: it is dropped), 1.0e-4 with it, n_eff 5.6e-6 off the closed section.
#: Its effective index bound is 1e-2 exp(-2 gamma_t c).
NEAR_CLEARANCE = 0.4
NEAR_H = 0.15
NEAR_NEFF_TOL = 8e-4


def _strip_n_eff(gamma):
    k0 = 2 * math.pi * pc.STRIP_F / pc.C0
    return complex(gamma).imag / k0


@pytest.fixture(scope="module")
def strip_n_eff(tmp_path_factory):
    """The fundamental's effective index on a wide closed section."""
    path = pc.strip_guide(
        tmp_path_factory.mktemp("strip") / "closed.msh",
        2.0,
        thickness=0.0,
        length=0.15,
        clad_h=STRIP_H,
    )
    reference = gfem.solve(
        pc.strip_model(path),
        gfem.PortMode("p1", (pc.STRIP_F,)),
        options=gfem.SolverOptions(order=2),
    )
    return _strip_n_eff(np.asarray(reference.gamma)[0])


def test_a_strip_guide_through_side_layers(tmp_path, strip_n_eff):
    # both port faces cut the side layers: their sections take the stretch,
    # so each port stays exact for its own mode
    path = pc.strip_guide(
        tmp_path / "strip.msh", STRIP_CLEARANCE, length=STRIP_LENGTH, clad_h=STRIP_H
    )
    model = pc.strip_model(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", gfem.LayerClearanceWarning)
        result = gfem.solve(
            model,
            gfem.Driven((pc.STRIP_F,)),
            options=gfem.SolverOptions(order=2, linear_solver="direct"),
        )
    s = np.asarray(result.s.values)[0]
    gamma = complex(np.asarray(result.port_modes["p1"].gamma)[0])
    assert abs(s[0, 0]) <= 2e-4
    assert abs(s[1, 0] - np.exp(-gamma * STRIP_LENGTH * 1e-6)) <= 3e-3
    assert abs(s[0, 1] - s[1, 0]) <= 1e-8
    # a kappa = 1 layer gives the guided mode a gain-sign Re gamma < 0 of
    # order 1e-2 exp(-2 gamma_t c) k0 (measured -3.9e-6 k0): the modal
    # waves then carry |exp(-gamma L)|^2 = 1 + 3.2e-5, not 1 (measured sum
    # 1 + 2.7e-5)
    budget = abs(np.exp(-gamma * STRIP_LENGTH * 1e-6)) ** 2
    assert abs(s[0, 0]) ** 2 + abs(s[1, 0]) ** 2 <= budget + 1e-8
    assert abs(_strip_n_eff(gamma) - strip_n_eff) <= STRIP_NEFF_TOL


def test_a_strip_guide_close_to_its_side_layers(tmp_path, strip_n_eff):
    # the layer perturbs the mode at this clearance: an unstretched port
    # section would solve a different mode than the guide carries and
    # reflect it, the stretched one stays matched
    path = pc.strip_guide(
        tmp_path / "strip.msh", NEAR_CLEARANCE, length=STRIP_LENGTH, clad_h=NEAR_H
    )
    with pytest.warns(gfem.LayerClearanceWarning, match="clearance"):
        result = gfem.solve(
            pc.strip_model(path),
            gfem.Driven((pc.STRIP_F,)),
            options=gfem.SolverOptions(order=2, linear_solver="direct"),
        )
    s = np.asarray(result.s.values)[0]
    gamma = complex(np.asarray(result.port_modes["p1"].gamma)[0])
    assert abs(s[0, 0]) <= 5e-4
    assert abs(_strip_n_eff(gamma) - strip_n_eff) <= NEAR_NEFF_TOL


# --- a law fills the line and the layer ---------------------------------------------

#: The sweep's frequencies, in units of ``F0``; the lowest is the layer's
#: reference.
LAW_FREQUENCIES = (0.8, 0.9, 1.0)
LAW_R0 = 0.1


def _law_s11(path, r0=LAW_R0):
    law = pc.lorentz_law()
    frequencies = [f * pc.F0 for f in LAW_FREQUENCIES]
    s11 = _s11(path, frequencies, gfem.PML("pml", target_reflection=r0), eps_r=law)
    return law, frequencies, s11


@pytest.fixture(scope="module")
def law_line(tmp_path_factory):
    return pc.tem_line(tmp_path_factory.mktemp("pml") / "line.msh", cells=pc.LAW_CELLS)


def test_a_law_fills_the_line_and_the_layer(law_line):
    # |S11| = exp(-2 k0 kappa (L + d)) R0^(n' f / f_ref) with n = n' - i kappa
    # (the layer's stretch stays tuned to the vacuum wavenumber at f_ref).
    # The floor `LAW_FLOOR` against closed forms of 1e-2 to 3e-2; measured
    # relative errors 3.2e-6, 7.3e-7 and 3.6e-5, against the gate of 1 %.
    law, frequencies, s11 = _law_s11(law_line)
    for f, measured in zip(frequencies, s11, strict=True):
        expected = pc.law_line_s11(law, f, frequencies[0], LAW_R0)
        assert expected >= 100 * pc.LAW_FLOOR, f
        _close(measured, expected)


# --- a tilted uniaxial medium in the layer ------------------------------------------

#: The tilted cells' uniaxial medium (ordinary, extraordinary), tilts and
#: incidence angles (degrees), substrate and the layer's target reflection.
EPS_O, EPS_E = 2.25, 4.0
TILTS = (45.0, -45.0)
TILT_ANGLES = (40.0, 60.0)
SUBSTRATE = 0.2
TILT_R0 = 1e-2
TILT_CELLS = 20


def _tilted_material(eps_o, eps_e, tilt):
    return gfem.Material(
        eps_r=(eps_o, eps_o, eps_e), axes=pc.tilt_axes(math.radians(tilt))
    )


def tilted_cell_s(
    directory,
    *,
    eps_o,
    eps_e,
    tilt,
    kx,
    r0,
    cells,
    period=pc.CELL_PERIOD,
    cover=None,
):
    """S of the Bloch cell: tilted "sub" and "pml", over a vacuum or dense cover.

    ``kx`` is the in-plane wave number, rad/um; the cover's index (``eps_r``
    ``cover``) sets the angle that gives it. Returns the S matrix of the TE
    and TM ports at ``F0``.
    """
    path = pc.bloch_cell(
        directory / "cell.msh",
        cells=cells,
        period=period,
        substrate=SUBSTRATE,
        cover=cover is not None,
    )
    tilted = _tilted_material(eps_o, eps_e, tilt)
    top = {"cover": gfem.Material(eps_r=cover)} if cover else {"air": gfem.Material()}
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="um"),
        materials={"sub": tilted, "pml": tilted, **top},
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
            gfem.PEC("z_min"),
        ],
        ports=[
            gfem.FloquetPort(f"R_{pol}", "z_max", polarization=pol)
            for pol in ("TE", "TM")
        ],
        pml=gfem.PML("pml", target_reflection=r0),
    )
    n = math.sqrt(cover or 1.0)
    theta = math.asin(kx / (pc.K0 * n))
    k = model.bloch_wave_vector("z_max", pc.F0, theta=theta)
    problem = gfem.Driven([pc.F0], excite=["R_TE", "R_TM"], wave_vector=k)
    with warnings.catch_warnings():
        warnings.simplefilter("error", gfem.ObliqueAbsorberWarning)
        return gfem.solve(model, problem, options=OPTIONS).s


def tilted_closed(pol, *, eps_o, eps_e, tilt, kx, r0, cover=None):
    """The closed form of `tilted_cell_s`: the stack over its complex depth."""
    eps = pc.uniaxial_tensor(eps_o, eps_e, math.radians(tilt))
    depth = SUBSTRATE + pc.THICKNESS - 1j * pc.layer_sigma(r0)
    return pc.uniaxial_pec_stack(kx, [(eps, depth)], pol, cover or 1.0)


def _check_tilted(s, **case):
    for pol in ("TE", "TM"):
        other = "TM" if pol == "TE" else "TE"
        measured = complex(s[f"R_{pol}", f"R_{pol}"][0])
        expected = tilted_closed(pol, **case)
        assert abs(measured - expected) <= pc.TILT_TOL, (pol, measured, expected)
        assert abs(complex(s[f"R_{other}", f"R_{pol}"][0])) <= CROSS_TOL, pol


@pytest.mark.parametrize("theta", TILT_ANGLES)
@pytest.mark.parametrize("tilt", TILTS)
def test_a_tilted_uniaxial_medium_runs_into_the_layer(tmp_path, tilt, theta):
    # The congruence leaves the layer the substrate's own medium over the
    # complex depth: the closed form is exact. The rules Lambda eps and
    # eps Lambda miss it by 8.6e-3 (40 degrees) and 1.46e-2 (60 degrees) in a
    # generic transfer-matrix check, 28 and 49 times the gate. Normal
    # incidence would not tell them apart (4.6e-11).
    case = dict(
        eps_o=EPS_O,
        eps_e=EPS_E,
        tilt=tilt,
        kx=pc.K0 * math.sin(math.radians(theta)),
        r0=TILT_R0,
    )
    _check_tilted(tilted_cell_s(tmp_path, cells=TILT_CELLS, **case), **case)


#: The backward sector's cell: a dense cover (eps_r 6.25, index 2.5), and a
#: uniaxial 2 / 4.5 tilted by 61 degrees, at the middle of the window
#: eps_o eps_e / eps_xx < (kx / k0)^2 < eps_zz = (1.5167, 1.6086)^2 where
#: the outgoing wave grows inside the layer (1.58 times over its depth). The
#: period 0.2 um leaves only the order 0 propagating in the cover.
BACK_EPS = (2.0, 4.5)
BACK_COVER = 6.25
BACK_KX = 1.5627
BACK_PERIOD = 0.2
BACK_CELLS = 40


@pytest.mark.parametrize("tilt", [61.0, -61.0], ids=["+61", "-61"])
def test_a_wave_growing_in_the_layer_still_matches(tmp_path, tilt):
    # Which sign of the tilt is the backward one depends on the sign
    # convention of kx: the closed form is even in the tilt, so both are
    # asserted, and `pc.backward_sector` tells which one sits in the sector.
    eps_o, eps_e = BACK_EPS
    case = dict(
        eps_o=eps_o,
        eps_e=eps_e,
        tilt=tilt,
        kx=pc.K0 * BACK_KX,
        r0=TILT_R0,
        cover=BACK_COVER,
    )
    eps = pc.uniaxial_tensor(eps_o, eps_e, math.radians(tilt))
    assert pc.backward_sector(eps, case["kx"]) == (tilt < 0)
    s = tilted_cell_s(tmp_path, cells=BACK_CELLS, period=BACK_PERIOD, **case)
    _check_tilted(s, **case)


# --- a leaky guide in a dispersive tail ---------------------------------------------


@pytest.fixture(scope="module")
def dispersive_leaky(tmp_path_factory):
    law = gfem.PermittivityLaw(
        eps_inf=1.0,
        terms=[gfem.Lorentz(delta_eps=0.3, resonance_frequency=60e9, damping=0.0)],
    )
    root = pc.leaky_root(law)
    model, _ = pc.leaky_guide_model(
        tmp_path_factory.mktemp("pml") / "guide.msh", tail=gfem.Material(eps_r=law)
    )
    problem = gfem.Eigenmode(target=root.real * pc.C0 * 1e3 / (2 * math.pi), n_modes=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", gfem.LayerClearanceWarning)
        result = gfem.solve(
            model, problem, options=gfem.SolverOptions(order=2, linear_solver="direct")
        )
    return root, result


def test_a_leaky_guide_with_a_law_in_its_tail_matches_its_root(dispersive_leaky):
    # Measured at order 2: k 4.95e-4 off the root (4.30e-4 in a vacuum tail),
    # Q 0.50 % high (0.52 %), against `GUIDE_K_REL` and `GUIDE_Q_REL`. The law
    # moves Im k by 22 % and Re k by 1.5 % against the vacuum tail's root
    # (Q 9.45 against 7.42), so a frozen or unstretched law fails.
    root, result = dispersive_leaky
    ks = _ks(result)
    nearest = int(np.argmin(np.abs(ks - root)))
    assert abs(ks[nearest] - root) <= pc.GUIDE_K_REL * abs(root)
    q_root = abs(root) / (2 * root.imag)
    assert float(result.q[nearest]) == pytest.approx(q_root, rel=pc.GUIDE_Q_REL)


# --- a strip guide's port sections through tilted side layers -----------------------


def _tilted_cladding():
    # the optic axis in the section plane (30 degrees from x, about z): a
    # principal axis stays along the port normal
    a = math.radians(30.0)
    axes = (
        (-math.sin(a), math.cos(a), 0.0),
        (0.0, 0.0, 1.0),
        (math.cos(a), math.sin(a), 0.0),
    )
    return gfem.Material(
        eps_r=(pc.STRIP_CLADDING**2, pc.STRIP_CLADDING**2, 1.5**2), axes=axes
    )


def _port_n_eff(path):
    result = gfem.solve(
        pc.strip_model(path, cladding=_tilted_cladding()),
        gfem.PortMode("p1", (pc.STRIP_F,)),
        options=gfem.SolverOptions(order=2),
    )
    return _strip_n_eff(np.asarray(result.gamma)[0])


def test_a_tilted_cladding_port_section_through_side_layers(tmp_path):
    # The layer's section must stay the cladding's own mode problem, to
    # 1e-2 exp(-2 gamma_t c) in n_eff (the isotropic bound, with the largest
    # cladding index 1.5 in gamma_t = k0 sqrt(n_eff^2 - 1.5^2)): measured
    # n_eff 1.6568316 on the closed section (1.6429 with an isotropic
    # cladding), 3.5e-6 off it through the layers, against a bound of 3.3e-5.
    closed = pc.strip_guide(
        tmp_path / "closed.msh", 2.0, thickness=0.0, length=0.15, clad_h=STRIP_H
    )
    layered = pc.strip_guide(
        tmp_path / "layered.msh", STRIP_CLEARANCE, length=0.15, clad_h=STRIP_H
    )
    reference = _port_n_eff(closed)
    k0 = 2 * math.pi * pc.STRIP_F / pc.C0
    gamma_t = k0 * 1e-6 * math.sqrt(reference**2 - 1.5**2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", gfem.LayerClearanceWarning)
        measured = _port_n_eff(layered)
    assert abs(measured - reference) <= 1e-2 * math.exp(-2 * gamma_t * STRIP_CLEARANCE)
