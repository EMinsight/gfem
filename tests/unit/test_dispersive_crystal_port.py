"""Port modes and wave ports through a crystal with a permittivity law per axis.

The 22.86 x 10.16 mm guide of `waveguide.msh` (6 mm long, port normal z) is
filled with a lossless uniaxial crystal, LN-like: an ordinary law along two
axes and an extraordinary one along the third. The port mode problem splits
each law's projector into its in-plane and normal blocks in the port frame,
so the mode of a law tuple at a frequency is the mode of the frozen tensor of
the laws' values there.
"""

import dataclasses
import json
from pathlib import Path

import anisotropy
import jax.numpy as jnp
import numpy as np
import pytest
from finite_differences import assert_gradient_matches

import gfem

DATA = Path(__file__).parent / "data"
GHZ = 1e9
F = 8 * GHZ


def _lorentz(eps_inf, delta_eps, resonance, damping=0.0):
    return gfem.PermittivityLaw(
        eps_inf=eps_inf,
        terms=[
            gfem.Lorentz(
                delta_eps=delta_eps, resonance_frequency=resonance, damping=damping
            )
        ],
    )


# lossless, resonances far above the band (the guide's first cutoff is 6.6 GHz)
ORDINARY = _lorentz(2.0, 1.2, 30 * GHZ)
EXTRAORDINARY = _lorentz(1.6, 0.9, 24 * GHZ)

#: z-cut: the extraordinary axis (index 2) along the port normal, the ordinary
#: pair turned 30 degrees in the port plane.
Z_CUT = anisotropy.turned(2, 30.0)
#: x-cut: the extraordinary axis (index 2) along the guide's x, in the port
#: plane, and the ordinary axes along y and the normal z: rows a_k are
#: (y, z, x), a right-handed set.
X_CUT = ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
#: y-cut: the extraordinary axis along y, the TE10 mode's polarization.
Y_CUT = ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))
CUTS = {"z-cut": Z_CUT, "x-cut": X_CUT, "y-cut": Y_CUT}


@pytest.fixture(scope="module")
def mesh():
    return gfem.Mesh.from_gmsh(DATA / "waveguide.msh", length_unit="mm")


def _model(mesh, eps_r, axes, walls=None, *, ports=1):
    names = ("port1", "port2")
    return gfem.Model(
        mesh,
        materials={"air": gfem.Material(eps_r=eps_r, axes=axes)},
        boundaries=[walls or gfem.PEC("walls")],
        ports=[gfem.WavePort(f"p{i + 1}", names[i]) for i in range(ports)],
    )


def _frozen(laws, frequency=F):
    return tuple(
        float(np.real(complex(e(frequency)))) if hasattr(e, "terms") else e
        for e in laws
    )


def _tuple(ordinary, extraordinary):
    return (ordinary, ordinary, extraordinary)


@pytest.mark.parametrize("cut", CUTS)
def test_a_law_tuple_s_mode_is_the_frozen_tensor_s(mesh, cut):
    laws = _tuple(ORDINARY, EXTRAORDINARY)
    axes = CUTS[cut]
    got = gfem.solve(_model(mesh, laws, axes), gfem.PortMode("p1", F))
    want = gfem.solve(_model(mesh, _frozen(laws), axes), gfem.PortMode("p1", F))
    assert abs(want.gamma[0]) > 0
    # the pencil holds eps_inf and the susceptibility pieces apart, which sum to
    # law_k(f) with a few ulp (2e-16 relative each); the shift-invert
    # eigensolve stops at ARPACK's 1e-10 relative on 1 / (lambda - sigma) and
    # the two pencils take the same Krylov path, so it cancels to the
    # round-off times the condition of the shifted pencil. Measured on the
    # three cuts at 7, 8 and 9 GHz: at most 1.9e-15 relative; the gate 1e-12
    # leaves ~500x for other BLAS / thread orders
    np.testing.assert_allclose(got.gamma, want.gamma, rtol=1e-12)


def test_the_cuts_differ_so_the_check_has_power(mesh):
    laws = _tuple(ORDINARY, EXTRAORDINARY)
    # the TE10 mode reads eps_yy only: the y-cut's extraordinary law moves it
    x = gfem.solve(_model(mesh, laws, X_CUT), gfem.PortMode("p1", F)).gamma
    y = gfem.solve(_model(mesh, laws, Y_CUT), gfem.PortMode("p1", F)).gamma
    assert abs(y[0] - x[0]) > 1e-2 * abs(x[0])


def test_equal_laws_on_each_axis_are_the_scalar_law(mesh):
    scalar = gfem.solve(_model(mesh, ORDINARY, None), gfem.PortMode("p1", F)).gamma
    tensor = gfem.solve(
        _model(mesh, (ORDINARY, ORDINARY, ORDINARY), Z_CUT), gfem.PortMode("p1", F)
    ).gamma
    # the three projectors sum to the identity to 2e-16: the same pencil
    # to round-off, as above
    np.testing.assert_allclose(tensor, scalar, rtol=1e-12)


def test_a_number_entry_is_a_constant_principal_value(mesh):
    laws = (2.7, ORDINARY, EXTRAORDINARY)
    got = gfem.solve(_model(mesh, laws, Z_CUT), gfem.PortMode("p1", F)).gamma
    want = gfem.solve(_model(mesh, _frozen(laws), Z_CUT), gfem.PortMode("p1", F)).gamma
    np.testing.assert_allclose(got, want, rtol=1e-12)


@pytest.mark.parametrize("cut", CUTS)
def test_a_sweep_reads_the_law_at_each_frequency(mesh, cut):
    laws = _tuple(ORDINARY, EXTRAORDINARY)
    grid = [7 * GHZ, 9 * GHZ]
    got = gfem.solve(_model(mesh, laws, CUTS[cut]), gfem.PortMode("p1", grid)).gamma
    for f, g in zip(grid, got, strict=True):
        want = gfem.solve(
            _model(mesh, _frozen(laws, f), CUTS[cut]), gfem.PortMode("p1", f)
        ).gamma[0]
        # same pieces and same bound as above (measured at most 1.9e-15)
        np.testing.assert_allclose(g, want, rtol=1e-12)


# --- gradients -----------------------------------------------------------------------


def _beta(mesh, make, cut):
    def objective(p):
        model = _model(mesh, make(p), CUTS[cut])
        return jnp.imag(gfem.solve(model, gfem.PortMode("p1", F)).gamma[0])

    return objective


# the TE10 mode reads eps_yy only: a law along the normal (axis 2 of the z-cut)
# has zero gradient there, which a difference cannot check (both are round-off)
AXIS_CUT = [(a, c) for c in CUTS for a in (0, 2) if (a, c) != (2, "z-cut")]


@pytest.mark.parametrize(("axis", "cut"), AXIS_CUT)
def test_the_gradient_reaches_eps_inf_of_each_axis(mesh, cut, axis):
    base = (ORDINARY, ORDINARY, EXTRAORDINARY)

    def make(p):
        entries = list(base)
        entries[axis] = dataclasses.replace(base[axis], eps_inf=p)
        return tuple(entries)

    # beta is smooth in eps_inf on a scale of ~1 (the fourth-order truncation
    # h^4 J'''''/30 stays below 1e-8 relative at h = 1e-2); the eigensolve's
    # round-off 1e-15 relative gives 1.5e-15/h = 1.5e-13 in the difference
    assert_gradient_matches(
        _beta(mesh, make, cut),
        jnp.asarray(base[axis].eps_inf),
        [np.ones(())],
        step=1e-2,
    )


@pytest.mark.parametrize(("axis", "cut"), AXIS_CUT)
def test_the_gradient_reaches_a_term_parameter_of_each_axis(mesh, cut, axis):
    base = (ORDINARY, ORDINARY, EXTRAORDINARY)

    def make(p):
        entries = list(base)
        term = dataclasses.replace(base[axis].terms[0], delta_eps=p)
        entries[axis] = dataclasses.replace(base[axis], terms=[term])
        return tuple(entries)

    assert_gradient_matches(
        _beta(mesh, make, cut),
        jnp.asarray(base[axis].terms[0].delta_eps),
        [np.ones(())],
        step=1e-2,
    )


# --- driven wave ports ---------------------------------------------------------------


@pytest.mark.parametrize("cut", CUTS)
def test_a_wave_port_driven_s_is_the_frozen_tensor_s(mesh, cut):
    laws = _tuple(ORDINARY, EXTRAORDINARY)
    options = gfem.SolverOptions(linear_solver="direct", port_mode_tolerance=1e-12)
    got = gfem.solve(
        _model(mesh, laws, CUTS[cut], ports=2), gfem.Driven([F]), options=options
    )
    want = gfem.solve(
        _model(mesh, _frozen(laws), CUTS[cut], ports=2),
        gfem.Driven([F]),
        options=options,
    )
    s_got, s_want = np.asarray(got.s.values), np.asarray(want.s.values)
    assert np.max(np.abs(s_want)) > 0.1
    # the same pieces as the port mode (round-off of the law sum, ~1e-15)
    # through a direct solve and a mode tolerance of 1e-12; measured at most
    # 2.2e-15 over the cuts, gate 1e-11 (the mode tolerance bounds the rest)
    assert np.max(np.abs(s_got - s_want)) < 1e-11


# --- checks --------------------------------------------------------------------------


def test_the_fitted_range_warning_names_the_region_and_axis(mesh):
    narrow = dataclasses.replace(ORDINARY, frequency_range=(1 * GHZ, 2 * GHZ))
    laws = (ORDINARY, narrow, EXTRAORDINARY)
    with pytest.warns(gfem.FittedRangeWarning, match=r"region 'air'.*axis 1"):
        gfem.solve(_model(mesh, laws, Z_CUT), gfem.PortMode("p1", F))


def test_an_axis_in_the_port_plane_only_is_refused(mesh):
    tilted = anisotropy.turned(1, 20.0)
    with pytest.raises(ValueError, match=r"no principal axis along the port normal"):
        gfem.solve(
            _model(mesh, _tuple(ORDINARY, EXTRAORDINARY), tilted),
            gfem.PortMode("p1", F),
        )


def test_equal_laws_on_oblique_axes_are_refused_with_the_remedy(mesh):
    # the two ordinary axes (1 and 2) are turned 45 degrees about x: neither
    # lies along the port normal z nor in the port plane, equal laws or not
    oblique = anisotropy.turned(0, 45.0)
    with pytest.raises(ValueError, match=r"axis 1 holds .*one of them along the port"):
        gfem.solve(
            _model(mesh, (EXTRAORDINARY, ORDINARY, ORDINARY), oblique),
            gfem.PortMode("p1", F),
        )


def test_a_metal_axis_names_the_axis(mesh):
    band = _lorentz(1.0, 1.0, 6 * GHZ, 1e8)  # Re eps < 0 above 6 GHz
    with pytest.raises(ValueError, match=r"region 'air', axis 1 has Re eps = -"):
        gfem.solve(
            _model(mesh, (ORDINARY, band, EXTRAORDINARY), Z_CUT),
            gfem.PortMode("p1", F),
        )


def test_an_absorbing_edge_beside_the_crystal_is_refused(mesh):
    with pytest.raises(ValueError, match=r"Absorbing|absorbing.*per principal axis"):
        gfem.solve(
            _model(
                mesh,
                _tuple(ORDINARY, EXTRAORDINARY),
                Z_CUT,
                gfem.Absorbing("walls"),
            ),
            gfem.PortMode("p1", F),
        )


def test_a_crystal_port_section_survives_a_result_file(mesh):
    # a section saved in a result file reads back with its principal axes, so
    # a loaded mode field evaluates the same per-axis laws
    from gfem import _codec, job  # noqa: F401  (job registers the codecs)
    from gfem._port_section import port_section

    model = _model(mesh, _tuple(ORDINARY, EXTRAORDINARY), X_CUT)
    section = port_section(model, model.ports[0])
    context = _codec.Context(Path())
    encoder = _codec.Encoder(context)
    doc = json.loads(json.dumps(encoder.encode(section), allow_nan=False))
    back = _codec.Decoder(context, encoder.arrays).decode(doc)
    assert back.law_axes == section.law_axes != ()
    # the same stored arrays and law evaluation on both: equal operation by
    # operation, so bit for bit
    for got, want in zip(back.eps_at(F), section.eps_at(F), strict=True):
        np.testing.assert_array_equal(got, want)


def test_an_isotropic_port_section_is_written_without_the_crystal_fields(mesh):
    # an isotropic section's file and solve key stay as older versions wrote
    from gfem import _codec, job  # noqa: F401  (job registers the codecs)
    from gfem._port_section import port_section

    model = _model(mesh, ORDINARY, None)
    doc = _codec.Encoder(_codec.Context(Path())).encode(
        port_section(model, model.ports[0])
    )
    assert "law_axes" not in json.dumps(doc)
    assert "law_blocks" not in json.dumps(doc)
