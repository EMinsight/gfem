r"""Node gradients of a driven solve and of its readers under incident fields.

The tutorial sphere (order 2, a lossy sphere in air in a perfectly matched
layer) under a plane wave at 30 degrees from the vertical, with the sphere's
surface moved by `boundary_morph` and the interior following by the elastic
extension. One `jax.jacrev` over the outputs, each against a fourth-order
central difference along random directions (`finite_differences`):

- the coefficients :math:`u` of the total field: :math:`\mathrm{Re}\,(g^{T}u)`
  for a fixed complex vector :math:`g`, and :math:`\lVert u\rVert^2/n`;
- the cross sections (scattering, absorption, extinction) and the corrected
  power through the sphere's side;
- the scattered field :math:`u_s`: :math:`\mathrm{Re}\,(g^{T}u_s)`;
- the summed electric and magnetic partial scattering, :math:`\mathrm{Re}\,
  \alpha_{10}` and :math:`|p|^2` of the multipoles at degree 3, and the radar
  cross section of the column.

At order 3 the solve's gradient and the extinction are checked alone.
Under a Gaussian beam of waist 1 µm focused on the sphere's centre, and
under a circularly polarized Laguerre-Gaussian beam of charge 1 of the same
waist and focus, and under a Bessel beam of charge 1 with its axis through the
centre, the scattered field and the extinction are checked the same way. Under an
`gfem.IncidentField` that evaluates the plane wave, whose node term
differences the function, every output's gradient equals the plane wave's.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from finite_differences import assert_jacobian_matches_by_group, unit_directions

import gfem
from gfem import _incident
from gfem._background import background_of
from gfem.shape import boundary_morph

pytestmark = [pytest.mark.verification, pytest.mark.slow]

MESH = Path(__file__).parents[2] / "docs" / "tutorials" / "data" / "sphere.msh"
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
FREQUENCY = 299792458.0 / 1e-6
WAVE = gfem.PlaneWave("w", theta=np.radians(30), phi=0.0, polarization="TE")
#: The models' air background, as the incident fields read it.
AIR_BACKGROUND = background_of(gfem.Material())
#: Node displacement step in m, on elements of L ~ 0.2 um. Measured against
#: this step: the fourth-order difference's truncation falls as h^4, at most
#: 3e-8 relative at 1 nm (3.7e-7 at 4 nm), and its round-off is at most
#: 4.5e-9 (the objectives' ~1e-15 over h/L = 5e-3 and a derivative a few
#: percent of the value). Both sit more than 20 times under the gate of 1e-6.
NODE_STEP = 1e-9


@pytest.fixture(scope="module")
def sphere():
    mesh = gfem.Mesh.from_gmsh(MESH, length_unit="um")
    air = gfem.Material()
    model = gfem.Model(
        mesh,
        materials={
            "sphere": gfem.Material(eps_r=4.0, tan_delta=0.25),
            "air": air,
            "pml": air,
        },
        pml=gfem.PML("pml"),
        background=air,
    )
    return model, boundary_morph(model, "shell", grows="sphere")


def _outputs(sphere, t, g, options, *, source=WAVE, intensity=None):
    """The outputs of a solve under ``source`` (named "w") on the moved mesh.

    ``intensity`` is an `IncidentField`'s, W/m²; ``None`` for another source.
    """
    model, morph = sphere
    moved = model.replace(mesh=morph(t))
    problem = gfem.Driven(FREQUENCY, sources=source, keep_fields=True)
    result = gfem.solve(moved, problem, options=options)
    total = result.e_field(FREQUENCY, "w")
    scattered = result.e_field(FREQUENCY, "w", part="scattered")
    xs = gfem.cross_sections(result, "w", model=moved, intensity=intensity)
    power = gfem.power_flow(total, "sphere", model=moved)
    mp = gfem.multipoles(result, "w", model=moved, lmax=3, intensity=intensity)
    ff = gfem.far_field(
        result, "w", theta=np.array([0.3]), phi=np.array([0.2]), model=moved
    )
    u = total.coefficients
    p = mp.electric_dipole[0]
    # the radar cross section of a plane wave; of another source, the same
    # 4 pi |F|^2 over (1 V/m)^2, the plane wave's |E_0|
    if isinstance(source, gfem.PlaneWave):
        rcs = ff.rcs
    else:
        rcs = 4 * np.pi * (jnp.abs(ff.e_theta) ** 2 + jnp.abs(ff.e_phi) ** 2)
    # scaled to order one: the derivatives are read relative to each output
    return {
        "re_u": jnp.real(jnp.sum(g * u)),
        "norm_u": jnp.sum(jnp.abs(u) ** 2) / u.size,
        "sigma_sca": 1e12 * xs.scattering[0],
        "sigma_abs": 1e12 * xs.absorption[0],
        "sigma_ext": 1e12 * xs.extinction[0],
        "power": -1e15 * power,
        "re_u_s": jnp.real(jnp.sum(g * scattered.coefficients)),
        "mp_electric": 1e12 * jnp.sum(mp.electric_scattering[0]),
        "mp_magnetic": 1e12 * jnp.sum(mp.magnetic_scattering[0]),
        "re_alpha_10": jnp.real(mp.alpha[0, mp.index(1, 0)]),
        "p_squared": 1e36 * jnp.sum(jnp.abs(p) ** 2),
        "rcs": 1e12 * jnp.ravel(rcs)[0],
    }


def _g(sphere, options):
    model = sphere[0]
    problem = gfem.Driven(FREQUENCY, sources=WAVE, keep_fields=True)
    result = gfem.solve(model, problem, options=options)
    u0 = np.asarray(result.e_field(FREQUENCY, "w").coefficients)
    rng = np.random.default_rng(3)
    g = jnp.asarray(rng.normal(size=u0.shape) + 1j * rng.normal(size=u0.shape))
    return g / np.sqrt(u0.size)


def _check(sphere, options, names, seed, source=WAVE):
    morph = sphere[1]
    g = _g(sphere, options)
    t = jnp.zeros(morph.n_params)
    directions = unit_directions(np.random.default_rng(seed), t.shape, 2)

    def objective(t):
        out = _outputs(sphere, t, g, options, source=source)
        return jnp.stack([out[n] for n in names])

    # one group per output: each is read against its own derivative
    groups = {n: [i] for i, n in enumerate(names)}
    assert_jacobian_matches_by_group(objective, t, directions, NODE_STEP, groups)


#: Every output of `_outputs`.
NAMES = (
    "re_u",
    "norm_u",
    "sigma_sca",
    "sigma_abs",
    "sigma_ext",
    "power",
    "re_u_s",
    "mp_electric",
    "mp_magnetic",
    "re_alpha_10",
    "p_squared",
    "rcs",
)


def test_the_solve_and_its_readers_by_the_node_coordinates(sphere):
    _check(sphere, OPTIONS, NAMES, 21)


#: A beam of waist 1 um focused on the sphere's centre, along the plane wave.
BEAM = gfem.GaussianBeam(
    "w", waist=1e-6, focus=(0.0, 0.0, 0.0), theta=np.radians(30), polarization="TE"
)


# NODE_STEP as for the plane wave, measured on these directions: the error
# is at most 1.4e-7 at 4 nm, falling as h^4 (truncation 5.6e-10 at 1 nm, as
# measured: 4.4e-10), and at most 4.8e-9 at 0.25 nm, the round-off growing
# as 1/h (1.2e-9 at 1 nm). The sum sits three orders under the 1e-6 gate.
def test_the_scattered_field_and_the_extinction_of_a_beam(sphere):
    _check(sphere, OPTIONS, ("re_u_s", "sigma_ext"), 22, source=BEAM)


#: A circularly polarized vortex beam of charge 1 and waist 1 um, focused on
#: the sphere's centre, along the same direction: its field vanishes on the
#: axis through the sphere, so every reader sees a node-dependent ring.
VORTEX = gfem.LaguerreGaussianBeam(
    "w",
    waist=1e-6,
    focus=(0.0, 0.0, 0.0),
    theta=np.radians(30),
    charge=1,
    polarization="RCP",
)


# NODE_STEP and gate as for the Gaussian beam, read the same way (the
# scattered field and the extinction). The fourth-order difference truncates
# as h^4 and rounds off as 1/h; measured on these directions, the error is at
# most 5.8e-10 at 1 nm, 2.9e-7 at 4 nm (truncation: 256 times that of a
# quarter of the step) and 4.9e-8 at 0.25 nm (round-off, growing as 1/h),
# so 1 nm balances the two, three orders under the 1e-6 gate.
def test_the_scattered_field_and_the_extinction_of_a_vortex_beam(sphere):
    _check(sphere, OPTIONS, ("re_u_s", "sigma_ext"), 23, source=VORTEX)


#: A circularly polarized Bessel beam of charge 1 and cone angle 0.3 rad, its
#: axis along the same direction through the sphere's centre.
BESSEL = gfem.BesselBeam(
    "w",
    cone_angle=0.3,
    center=(0.0, 0.0, 0.0),
    theta=np.radians(30),
    charge=1,
    polarization="RCP",
)


# NODE_STEP and gate as for the Gaussian beam, read the same way (the
# scattered field and the extinction). The beam's field varies no faster than
# the plane wave's (its wave numbers are k sin(0.3) = 0.30 k transversally and
# k cos(0.3) = 0.96 k along the axis), so the fourth-order difference
# truncates as h^4 and rounds off as 1/h as there. Measured on these
# directions, the error is at most 1.8e-7 at 4 nm, 1.4e-9 at 1 nm (4 nm over
# 256, the truncation of h^4, is 7e-10, the rest round-off) and 1.6e-8 at
# 0.25 nm (round-off, growing as 1/h), so 1 nm balances the two, more than
# two orders under the 1e-6 gate.
def test_the_scattered_field_and_the_extinction_of_a_bessel_beam(sphere):
    _check(sphere, OPTIONS, ("re_u_s", "sigma_ext"), 24, source=BESSEL)


def _plane_wave(points, frequency):
    """`WAVE`'s field as a function: the incident field of a `gfem.IncidentField`."""
    return _incident.values(WAVE, AIR_BACKGROUND, points, frequency)


def test_the_readers_of_an_incident_field_are_the_plane_wave_s(sphere):
    # one gradient against the other: the same matrix and load, solved twice
    # (factor noise ~1e-12 relative), and the incident Jacobian differenced at
    # 1e-3/k to fourth order (1.2e-12 of it against the closed form); 1e-8
    # sits three orders over both (measured: 5e-14 to 1.9e-13 per output)
    field = gfem.IncidentField("w", _plane_wave)
    intensity = float(_incident.intensity(WAVE, AIR_BACKGROUND, [FREQUENCY])[0])
    g = _g(sphere, OPTIONS)
    t = jnp.zeros(sphere[1].n_params)

    def outputs(source, intensity):
        def objective(t):
            out = _outputs(sphere, t, g, OPTIONS, source=source, intensity=intensity)
            return jnp.stack([out[n] for n in NAMES])

        return np.asarray(jax.jacrev(objective)(t))

    plane = outputs(WAVE, None)
    differenced = outputs(field, intensity)
    for name, a, b in zip(NAMES, plane, differenced, strict=True):
        scale = np.linalg.norm(a)
        assert scale > 0, name
        assert np.linalg.norm(b - a) <= 1e-8 * scale, name


@pytest.mark.reference
def test_the_solve_and_the_extinction_at_order_three(sphere):
    options = gfem.SolverOptions(order=3, linear_solver="direct")
    _check(sphere, options, ("re_u", "sigma_ext"), 23)
