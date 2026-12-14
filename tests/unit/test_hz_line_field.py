r"""The electric field of an Hz line port in the overlaps, and its figures.

The filled 2 um line (``n = 2.2``, one material on both sides, PEC ends) has
closed-form modes: ``TM0`` is constant in :math:`H_z`, ``TM1`` is
:math:`\cos(\pi s/b)`. The overlaps read :math:`E = \frac{i}{\omega\varepsilon_0
\varepsilon_r}(\gamma u\,\hat t + u'\,\hat n)` from the value and the slope of
:math:`u` at the quadrature points; the tests check that field against the
public mode, against the power and the energy identities, and the figures of
``TM0`` against those of the ``Ez`` mode that has the same constant field.
"""

import types

import numpy as np
import pytest
import scipy.constants as sc
from slab2d import write_slab

import gfem
from gfem import _mode_overlap as mo

N = 2.2
F = sc.c / 1.55e-6
OMEGA = 2 * np.pi * F
B = 2e-6  # the line's length, m
ORDER = gfem.SolverOptions(order=3, port_mode_tolerance=1e-12)
N2 = 2.6e-18
TPA = 5e-12


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = write_slab(
        tmp_path_factory.mktemp("line") / "line.msh",
        thick=1.0,
        clear=0.5,
        h_core=0.25,
        h_clad=0.25,
    )
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def line_model(mesh, material=None, *, pec=True):
    material = material or gfem.Material(
        eps_r=N**2, nonlinear_index=N2, two_photon_absorption=TPA
    )
    return gfem.Model(
        mesh,
        materials={"core": material, "clad": material},
        ports=[gfem.WavePort("p1", "port1", pec_edges=("outer",) if pec else ())],
    )


def solve(model, polarization, mode=1, f=F, order=ORDER):
    problem = gfem.PortMode(
        "p1", np.atleast_1d(f), polarization=polarization, mode=mode
    )
    return gfem.solve(model, problem, options=order)


def reader(_model, section, *_rest):
    """A material reader with nothing to read: every element is kept."""
    return types.SimpleNamespace(keep=np.ones(len(section.cells), bool))


@pytest.fixture(scope="module")
def line(mesh):
    model = line_model(mesh)
    return model, solve(model, "Hz", mode=2), solve(model, "Ez", mode=1)


def waves_of(model, result):
    return mo._waves(model, result, "test", reader)


def test_the_slope_columns_are_the_gradient_at_the_rule_points(line):
    _, hz, _ = line
    field = hz.h_field
    space = field._space
    cols = mo._columns(space)
    section = space.section
    x = np.asarray(mo._vector(field))[0]
    local = section.to_local(cols.line_points.reshape(-1, 2))[0]
    gradient, _ = space.point_gradients(local)
    dofs, _ = space.point_columns(local)
    expected = (gradient * x[dofs]).sum(axis=1).reshape(cols.measure.shape)
    got = np.einsum("eqk,ek->eq", np.asarray(cols.slopes), x[np.asarray(cols.dofs)])
    # the same weights summed in the same order up to the rule's own
    # evaluation: round-off 1e-15 relative to the largest slope, gate 1e-12
    assert np.abs(got - expected).max() <= 1e-12 * np.abs(expected).max()


def fields_at_points(model, result):
    waves = waves_of(model, result)
    e = np.asarray(waves.row(0))
    cols = waves.columns
    u = np.einsum(
        "eqk,ek->eq",
        np.asarray(cols.weights)[:, :, 0],
        np.asarray(waves.vectors[0])[np.asarray(cols.dofs)],
    )
    return waves, e, u


@pytest.mark.parametrize("tan_delta", [0.0, 1e-3])
def test_the_reconstructed_field_carries_one_watt_per_metre(mesh, tan_delta):
    material = gfem.Material(eps_r=N**2, tan_delta=tan_delta)
    model = line_model(mesh, material)
    waves, e, u = fields_at_points(model, solve(model, "Hz", mode=2))
    normal = np.asarray(waves.section.frame[1])
    # (E x H*) . n with H = u z: u* (E_y n_x - E_x n_y)
    flux = np.conj(u) * (e[..., 1] * normal[0] - e[..., 0] * normal[1])
    power = 0.5 * np.sum(flux * waves.columns.measure)
    # both quadratures are exact for the degree-3 modes (round-off only, 5e-15
    # measured): gate 1e-12 on the modulus, and on the phase of the lossless one
    assert abs(power) == pytest.approx(1.0, abs=1e-12)
    if tan_delta == 0.0:
        assert power.real == pytest.approx(1.0, abs=1e-12)
        assert abs(power.imag) < 1e-12


def test_the_electric_and_magnetic_energies_are_equal(line):
    model, hz, _ = line
    waves, e, u = fields_at_points(model, hz)
    m = waves.columns.measure
    energy_e = sc.epsilon_0 / 4 * N**2 * np.sum((np.abs(e) ** 2).sum(-1) * m)
    energy_m = sc.mu_0 / 4 * np.sum(np.abs(u) ** 2 * m)
    # the discrete Galerkin identity of the mode equation; the residual is
    # scipy's mu0 eps0 c^2 - 1 (1.2e-12) plus the eigen backward error:
    # gate 1e-10, a factor 100 above
    assert energy_e / energy_m == pytest.approx(1.0, abs=1e-10)


def test_the_normal_component_is_the_slope_of_the_public_mode(line):
    model, hz, _ = line
    waves, e, _ = fields_at_points(model, hz)
    normal = np.asarray(waves.section.frame[1])
    tangent = np.asarray(waves.section.frame[0])
    e_n = e[..., :2] @ normal
    slope = e_n / np.asarray(waves.electric[0])
    points = waves.columns.line_points.reshape(-1, 2)
    h = 0.25e-6
    delta = 1e-4 * h
    up = np.asarray(hz.h_field.at(points + delta * tangent))[0]
    um = np.asarray(hz.h_field.at(points - delta * tangent))[0]
    fd = ((up - um) / (2 * delta)).reshape(slope.shape)
    scale = max(np.abs(slope).max(), np.abs(up).max() / B)
    # central difference: truncation (u'''/6) delta^2 = (pi/b)^2 delta^2 / 6 of
    # u' is 2e-10 relative to max(|u'|, |u|/b); round-off eps |u| / delta / 2 is
    # 8e-12; gate 1e-8
    assert np.abs(slope - fd).max() <= 1e-8 * scale


def test_a_wave_solved_on_another_permittivity_is_refused(mesh, line):
    _, hz, _ = line
    other = line_model(
        mesh,
        gfem.Material(eps_r=2.3**2, nonlinear_index=N2),
    )
    with pytest.raises(ValueError, match=r"wave 0 \(Hz\) was solved on another perm"):
        gfem.kerr_nonlinearity(other, hz)


def _swapped(mesh, line, region_field):
    """The overlap's model with ``region_field`` in the core, the wave solved on
    plain material: the mode solve refuses such a region itself, the overlap
    read refuses it too when handed a wave of another model."""
    _, hz, _ = line
    other = line_model(mesh)
    materials = other.materials | {"core": region_field}
    return other.replace(materials=materials), hz


@pytest.mark.filterwarnings("ignore:LayerGrid:UserWarning")
def test_a_conductive_layer_grid_beside_an_hz_line_is_refused(mesh, line):
    from gfem import design

    grid = design.LayerGrid(mesh, "core", pitch=0.1e-6)
    field = gfem.MaterialField.interpolate(
        grid.to_elements(np.full(grid.shape, 0.5)),
        gfem.Material(eps_r=4.0, conductivity=1.0),
        gfem.Material(eps_r=N**2),
        scheme="linear",
    )
    model, hz = _swapped(mesh, line, field)
    with pytest.raises(NotImplementedError, match=r"layer-grid design with a conduct"):
        gfem.kerr_nonlinearity(model, hz)


def test_a_law_blend_beside_an_hz_line_is_refused(mesh, line):
    law = gfem.PermittivityLaw(
        eps_inf=4.0,
        terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=5 * F, damping=0.1 * F)],
    )
    n = len(mesh.elements("core"))
    field = gfem.MaterialField.interpolate(
        np.full(n, 0.5), gfem.Material(eps_r=law), gfem.Material(eps_r=N**2)
    )
    model, hz = _swapped(mesh, line, field)
    with pytest.raises(NotImplementedError, match=r"density blend with a permittivity"):
        gfem.kerr_nonlinearity(model, hz)


def test_an_ez_and_an_hz_wave_of_one_port_couple_symmetrically(line):
    model, hz, ez = line
    t = np.asarray(gfem.kerr_coupling(model, [ez, hz]).gamma_nl)
    assert t.shape == (2, 2, 2, 2)
    # the product A_b A_c is symmetric: the same sum with b and c swapped, one
    # operation order apart (1e-16), gate 1e-12
    np.testing.assert_allclose(t, np.swapaxes(t, 1, 2), rtol=1e-12, atol=0)
    # cross-phase modulation of TE0 by TM0 is positive; an odd number of Ez
    # factors has a zero dot product with the in-plane E, exactly
    assert t[0, 1, 1, 0].real > 0
    assert t[0, 0, 0, 1] == 0


# --- TEM parity: the constant modes of the filled line --------------------------
#
# Hz mode 1 with PEC ends and Ez mode 1 with PMC ends are both constant, exact in
# the space, with beta = n k0 and |E|^2 = 2 Z0 / (n b): every figure of one is the
# figure of the other. The eigen backward error (1e-12) and the different
# operation orders bound the difference: gate 1e-9.

PARITY = 1e-9


def tem_pair(mesh, material, f=F):
    hz_model = line_model(mesh, material, pec=True)
    ez_model = line_model(mesh, material, pec=False)
    return (
        (hz_model, solve(hz_model, "Hz", f=f)),
        (ez_model, solve(ez_model, "Ez", f=f)),
    )


def test_the_tem_kerr_coefficient_and_coupling_agree_with_the_ez_ones(mesh):
    (mh, hz), (me, ez) = tem_pair(mesh, line_model(mesh).materials["core"])
    for fn, attr in (
        (gfem.kerr_nonlinearity, "gamma_nl"),
        (gfem.kerr_coupling, "gamma_nl"),
    ):
        a, b = getattr(fn(mh, hz), attr), getattr(fn(me, ez), attr)
        assert np.asarray(a) == pytest.approx(np.asarray(b), rel=PARITY)
    assert float(np.asarray(gfem.kerr_nonlinearity(mh, hz).gamma_nl).real[0]) > 0


def test_the_tem_free_carrier_overlap_agrees_with_the_ez_one(mesh):
    (mh, hz), (me, ez) = tem_pair(mesh, line_model(mesh).materials["core"])
    a, b = gfem.free_carriers(mh, hz), gfem.free_carriers(me, ez)
    assert np.asarray(a.overlap) == pytest.approx(np.asarray(b.overlap), rel=PARITY)
    assert np.asarray(a.generation) == pytest.approx(
        np.asarray(b.generation), rel=PARITY
    )
    assert float(a.overlap[0]) > 0


def test_the_tem_second_harmonic_agrees_with_the_ez_one(mesh):
    # Hz: the field is along t = -y at this port, so d_yyy; Ez: d_zzz
    d_y, d_z = np.zeros((3, 6)), np.zeros((3, 6))
    d_y[1, 1] = d_z[2, 2] = 25e-12
    out = []
    for d, pec, pol in ((d_y, True, "Hz"), (d_z, False, "Ez")):
        model = line_model(
            mesh, gfem.Material(eps_r=N**2, second_order_nonlinear_tensor=d), pec=pec
        )
        pump, harm = solve(model, pol), solve(model, pol, f=2 * F)
        out.append(
            (
                gfem.second_harmonic(model, pump, harm),
                gfem.three_wave_coupling(model, [pump, harm]),
            )
        )
    (sh_h, tw_h), (sh_e, tw_e) = out
    assert float(sh_h.eta_norm[0]) > 0
    assert float(sh_h.eta_norm[0]) == pytest.approx(float(sh_e.eta_norm[0]), rel=PARITY)
    # the sign follows the field's direction (t = -y: three factors), the
    # modulus does not
    assert abs(complex(sh_h.kappa[0])) == pytest.approx(
        abs(complex(sh_e.kappa[0])), rel=PARITY
    )
    assert np.abs(np.asarray(tw_h.kappa)) == pytest.approx(
        np.abs(np.asarray(tw_e.kappa)), rel=PARITY, abs=1e-9 * np.abs(tw_e.kappa).max()
    )


def test_the_tem_raman_gain_agrees_with_the_ez_one(mesh):
    import raman_cases as rc

    spectrum = rc.flat_spectrum(6e-14, symmetry="isotropic", perpendicular=3.6e-15)
    material = gfem.Material(eps_r=N**2, raman_spectrum=spectrum)
    fp = rc.F_S + 13.2e12
    gains = []
    for pec, pol in ((True, "Hz"), (False, "Ez")):
        model = line_model(mesh, material, pec=pec)
        modes = [solve(model, pol, f=f) for f in (fp, rc.F_S)]
        gains.append(np.asarray(gfem.raman_gain(model, modes).gain))
    assert gains[1][1, 0] > 0
    assert gains[0] == pytest.approx(gains[1], rel=PARITY)


def test_the_tem_crystal_axes_at_45_degrees_give_the_factor_of_the_plane(mesh):
    rho = 2.5
    c = np.cos(np.pi / 4)
    axes = np.array([[c, c, 0], [-c, c, 0], [0, 0, 1.0]])
    plain = line_model(mesh, gfem.Material(eps_r=N**2, nonlinear_index=N2), pec=True)
    cubic = line_model(
        mesh,
        gfem.Material(
            eps_r=N**2, nonlinear_index=N2, nonlinear_anisotropy=rho, axes=axes
        ),
        pec=True,
    )
    hz = solve(plain, "Hz")
    got = complex(gfem.kerr_nonlinearity(cubic, hz).gamma_nl[0])
    ref = complex(gfem.kerr_nonlinearity(plain, hz).gamma_nl[0])
    # E along a cube diagonal in the plane: sum_s |a_s . E|^4 = |E|^4 / 2, so the
    # factor is rho + (1 - rho)/2 = (1 + rho)/2; the sums are one operation
    # order apart (1e-16), gate 1e-12
    assert got.real / ref.real == pytest.approx((1 + rho) / 2, rel=1e-12)


def test_the_rows_of_a_swept_hz_result_are_those_of_single_solves(mesh):
    model = line_model(mesh)
    frequencies = [F, 1.1 * F]
    swept = gfem.kerr_nonlinearity(
        model, solve(model, "Hz", mode=2, f=frequencies)
    ).gamma_nl
    for i, f in enumerate(frequencies):
        single = gfem.kerr_nonlinearity(model, solve(model, "Hz", mode=2, f=f))
        # the same overlap of modes solved alone or in a sweep: the eigen
        # backward error (1e-12) carried up to four times by the quartic,
        # gate 1e-9
        assert complex(swept[i]) == pytest.approx(complex(single.gamma_nl[0]), rel=1e-9)
    assert abs(complex(swept[0]) - complex(swept[1])) > 1e-3 * abs(complex(swept[0]))
