r"""The outputs of a plane-wave column on a 2D model.

A dielectric disk in a square (`source2d_cases`), solved for a plane wave in
Ez (TM) and Hz (TE): the parts of the kept field, the widths of
`gfem.cross_sections` and the corrected `gfem.power_flow`. The identities
here are exact in the discrete problem, so they hold to the solver's
round-off at any mesh size; the physics against the cylinder series lives in
``tests/verification/test_2d_sources.py``.
"""

import functools
import math

import jax.numpy as jnp
import numpy as np
import pytest
import source2d_cases

import gfem

F = 2e14  # Hz: a 1.5 um wavelength
AIR = gfem.Material()
#: A lossy disk: eps_r = 4 (1 - i tan_delta); lossless without ``loss``.
LOSSY = gfem.Material(eps_r=4.0, tan_delta=0.1)
LOSSLESS = gfem.Material(eps_r=4.0)
ORDER = 2
DIRECT = {"linear_solver": "direct"}
POLARIZATION = {"Ez": "TM", "Hz": "TE"}


def _model(disk, *, ports=False):
    mesh = gfem.Mesh.from_gmsh(source2d_cases.disk_in_square(ports=ports), "um")
    return gfem.Model(
        mesh,
        materials={"disk": disk, "air": AIR},
        boundaries=[gfem.Absorbing("outer", order=1)],
        ports=[
            gfem.WavePort(name, name, pec_edges=("outer",))
            for name in (("port1", "port2") if ports else ())
        ],
        background=AIR,
    )


def _wave(solved):
    return gfem.PlaneWave(
        "w", theta=math.pi / 2, phi=0.3, polarization=POLARIZATION[solved]
    )


@functools.cache
def _solved(solved, disk):
    model = _model(disk)
    result = gfem.solve(
        model,
        gfem.Driven(
            F,
            excite=(),
            sources=_wave(solved),
            polarization=solved,
            keep_fields=True,
        ),
        options=gfem.SolverOptions(order=ORDER, **DIRECT),
    )
    return model, result


def _field(result, solved, **part):
    read = result.e_field if solved == "Ez" else result.h_field
    return read(F, "w", **part)


@pytest.mark.parametrize("solved", ["Ez", "Hz"])
def test_the_three_parts_add_exactly(solved):
    _, result = _solved(solved, LOSSY)
    total = np.asarray(_field(result, solved).coefficients)
    scattered = np.asarray(_field(result, solved, part="scattered").coefficients)
    incident = np.asarray(_field(result, solved, part="incident").coefficients)
    assert np.abs(incident).max() > 0
    # the scattered part is the total minus the incident one, and the gap is
    # the round-off of one subtraction and one addition on values of order the
    # total's: a few 1e-16 relative; gate 1e-12 leaves a margin for the
    # platform's libm
    assert np.abs(scattered + incident - total).max() <= 1e-12 * np.abs(total).max()
    assert np.abs(scattered).max() > 1e-3 * np.abs(total).max()


@pytest.mark.parametrize("solved", ["Ez", "Hz"])
def test_a_model_without_scatterer_has_no_cross_section(solved):
    model, result = _solved(solved, AIR)
    sections = gfem.cross_sections(result, "w", model=model)
    # the power the plane wave carries through the square, W/m
    carried = float(sections.intensity[0]) * 2 * source2d_cases.HALF * 1e-6
    # no scatterer: each power is the direct solve's residual, eps (2.2e-16)
    # times a condition number below 1e6 on this box, about 2e-10 at worst,
    # relative to the carried power; the gate 1e-9 keeps a factor of 5
    for name in ("extinction", "absorption", "scattering"):
        power = abs(float(np.asarray(getattr(sections, name))[0])) * float(
            sections.intensity[0]
        )
        assert power <= 1e-9 * carried, (name, power / carried)
    scattered = _field(result, solved, part="scattered").coefficients
    total = _field(result, solved).coefficients
    assert float(jnp.abs(scattered).max()) <= 1e-9 * float(jnp.abs(total).max())


def test_the_repr_names_a_width_on_a_2d_model():
    model, result = _solved("Ez", LOSSY)
    text = repr(gfem.cross_sections(result, "w", model=model))
    assert text.endswith(" m)")
    assert "m²" not in text


def test_the_repr_names_an_area_on_a_3d_model():
    sections = gfem.measurements.CrossSections(
        frequency=np.array([1e9]),
        extinction=jnp.array([3.0]),
        absorption=jnp.array([1.0]),
        scattering=jnp.array([2.0]),
        intensity=np.array([1.0]),
    )
    assert repr(sections).endswith(" m²)")


# --- refusals ---------------------------------------------------------------------


def _ported(solved):
    model = _model(AIR, ports=True)
    result = gfem.solve(
        model,
        gfem.Driven(F, excite="port1", polarization=solved, keep_fields=True),
        options=gfem.SolverOptions(order=1, **DIRECT),
    )
    return model, result


@pytest.mark.parametrize("solved", ["Ez", "Hz"])
def test_the_incident_part_has_no_power_flow(solved):
    model, result = _solved(solved, LOSSY)
    incident = _field(result, solved, part="incident")
    with pytest.raises(ValueError, match="incident part"):
        gfem.power_flow(incident, "disk", model=model)


@pytest.mark.parametrize("solved", ["Ez", "Hz"])
def test_a_port_column_has_no_parts_and_no_cross_sections(solved):
    model, result = _ported(solved)
    read = result.e_field if solved == "Ez" else result.h_field
    assert read(F, "port1").coefficients.shape[0] > 0
    for part in ("scattered", "incident"):
        with pytest.raises(ValueError, match="port column"):
            read(F, "port1", part=part)
    with pytest.raises(ValueError, match="port column"):
        gfem.cross_sections(result, "port1", model=model)
    with pytest.raises(ValueError, match="part must be"):
        read(F, "port1", part="bogus")


# --- exact identities ---------------------------------------------------------------


def _sides():
    """Two sides holding the disk: the disk and the disk with a ring of air."""
    return "disk", lambda c: np.hypot(c[:, 0], c[:, 1]) < 1.2e-6


@pytest.mark.parametrize("solved", ["Ez", "Hz"])
def test_exact_identities(solved):
    model, result = _solved(solved, LOSSY)
    sections = gfem.cross_sections(result, "w", model=model)
    intensity = float(sections.intensity[0])
    absorbed = float(np.asarray(sections.absorption)[0]) * intensity
    scattered = float(np.asarray(sections.scattering)[0]) * intensity
    total = _field(result, solved)
    part = _field(result, solved, part="scattered")
    dissipated = float(gfem.dissipated_power(total, model=model)["disk"])
    assert absorbed > 0
    # extinction is formed as absorption + scattering, then scaled: one sum of
    # two positive terms (the case is lossy) is a few ulps, 4 eps = 9e-16
    # with the two scalings; 1e-14 keeps a factor of 10
    assert float(np.asarray(sections.extinction)[0]) * intensity == pytest.approx(
        absorbed + scattered, rel=1e-14
    )
    # the balance is an identity of the discrete equations, so each side of
    # it holds to the direct solve's residual and the sums' round-off:
    # measured at most 3e-15 relative here; gate 1e-10 leaves the margin of
    # a platform's other factorization (residual times the condition of the
    # system, about 1e3 at this size)
    assert dissipated == pytest.approx(absorbed, rel=1e-10)
    for side in _sides():
        assert float(gfem.power_flow(total, side, model=model)) == pytest.approx(
            -absorbed, rel=1e-10
        )
        assert float(gfem.power_flow(part, side, model=model)) == pytest.approx(
            scattered, rel=1e-10
        )


@pytest.mark.parametrize("solved", ["Ez", "Hz"])
def test_a_lossless_cylinder_absorbs_nothing(solved):
    model, result = _solved(solved, LOSSLESS)
    sections = gfem.cross_sections(result, "w", model=model)
    absorption = abs(float(np.asarray(sections.absorption)[0]))
    scattering = float(np.asarray(sections.scattering)[0])
    assert scattering > 0
    # a difference of two flux terms of the size of the scattering: measured
    # 6e-16 relative, the same round-off and margin as the balance above
    assert absorption <= 1e-10 * scattering
