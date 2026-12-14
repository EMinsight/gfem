r"""A WR-90 guide whose air region is a law-end density blend.

The guide is ``tests/unit/data/waveguide.msh`` (22.86 x 10.16 mm, 6 mm long,
TE10 cutoff 6.557 GHz, PEC ``walls``, wave ports ``port1`` at z = 0 and
``port2`` at z = 6 mm): its one volume region ``air`` holds a
`gfem.MaterialField.interpolate` of two ends, at least one of them a
`gfem.PermittivityLaw`. A port mode reads only the elements behind its face,
so ``face_elements`` selects the density that matters at ``port1``.

The builders serve every designed-section test: the section of a face blend,
the section of a line blend, and the density gradients.
"""

import itertools
import warnings
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import scipy.constants
from slab2d import write_slab

import gfem

GHZ = 1e9
GUIDE = Path(__file__).parent / "unit" / "data" / "waveguide.msh"
OPTIONS = gfem.SolverOptions(order=2, threads=1)

#: Lossy Lorentz ends well above the X band (resonances at 40 and 30 GHz).
LORENTZ_A = gfem.PermittivityLaw(
    eps_inf=2.0,
    terms=[gfem.Lorentz(delta_eps=2.0, resonance_frequency=40 * GHZ, damping=2 * GHZ)],
)
LORENTZ_B = gfem.PermittivityLaw(
    eps_inf=4.0,
    terms=[gfem.Lorentz(delta_eps=1.5, resonance_frequency=30 * GHZ, damping=1 * GHZ)],
)
#: A metal at X band: Re eps about -99 at 10 GHz.
DRUDE = gfem.PermittivityLaw(
    eps_inf=1.0,
    terms=[gfem.Drude(plasma_frequency=100 * GHZ, damping=1 * GHZ)],
)
SCHEMES = ("linear", "simp", "ramp", "index")


def guide_mesh() -> gfem.Mesh:
    """The WR-90 guide's mesh, in mm."""
    return gfem.Mesh.from_gmsh(GUIDE, length_unit="mm")


def guide_model(
    material, mesh=None, *, boundaries=None, ports=("p1",), voltage_path=None
) -> gfem.Model:
    """The guide with ``material`` (a `Material` or a field) in its ``air`` region.

    ``voltage_path`` (two points in m) is the voltage path of ``port1``, which
    gives its mode a finite power-voltage impedance.
    """
    mesh = guide_mesh() if mesh is None else mesh
    wave_ports = {"p1": "port1", "p2": "port2"}
    return gfem.Model(
        mesh,
        materials={"air": material},
        boundaries=[gfem.PEC("walls")] if boundaries is None else boundaries,
        ports=[
            gfem.WavePort(
                name,
                wave_ports[name],
                voltage_path=voltage_path if name == "p1" else None,
            )
            for name in ports
        ],
    )


def uniform(mesh, value: float) -> np.ndarray:
    """A density of ``value`` on every element of the ``air`` region."""
    return np.full(len(mesh.elements("air")), float(value))


def random_density(mesh, seed: int = 5) -> np.ndarray:
    """A density in [0.2, 0.8] per element, the same for a seed."""
    n = len(mesh.elements("air"))
    return np.random.default_rng(seed).uniform(0.2, 0.8, n)


def blend(rho, void, solid, scheme: str = "linear") -> gfem.MaterialField:
    """`MaterialField.interpolate` of ends given as `Material` or ``eps_r`` values."""
    ends = [
        m if isinstance(m, gfem.Material) else gfem.Material(eps_r=m)
        for m in (void, solid)
    ]
    return gfem.MaterialField.interpolate(
        jnp.asarray(rho), *ends, scheme=scheme, penalty=3.0
    )


def face_elements(mesh) -> np.ndarray:
    """``(n_air,)`` whether each ``air`` element has a face on z = 0 (``port1``)."""
    nodes = np.asarray(mesh.nodes)
    elements = np.asarray(mesh.volume_elements)[mesh.elements("air")]
    z = nodes[elements][:, :, 2]
    # a tetrahedron has a face on the plane when three of its nodes lie on it;
    # the mesh is 6 mm deep, so 1e-6 of the depth separates the plane from the
    # interior
    return (z <= 1e-6 * np.ptp(nodes[:, 2])).sum(axis=1) >= 3


def modes(model, frequencies, *, port: str = "p1") -> gfem.PortModeResult:
    """The port mode at ``frequencies`` (Hz)."""
    return gfem.solve(model, gfem.PortMode(port, frequencies), options=OPTIONS)


def lorentz(law: gfem.PermittivityLaw, frequency: float) -> complex:
    r"""The permittivity of a one-term Lorentz law at ``frequency``, written out.

    :math:`\varepsilon_\infty + \Delta\varepsilon f_0^2/(f_0^2 - f^2 + i g f)`,
    the same convention as the law (:math:`e^{+i\omega t}`).
    """
    (term,) = law.terms
    f0, g = term.resonance_frequency, term.damping
    return law.eps_inf + term.delta_eps * f0**2 / (
        f0**2 - frequency**2 + 1j * g * frequency
    )


# --- the 220 nm slab of a 2D mesh, for the line port --------------------------

#: The slab's line port frequency (Hz): 1.55 um.
SLAB_FREQUENCY = scipy.constants.c / 1.55e-6
THZ = 1e12
#: Lossy Lorentz ends with their resonances above the telecom band (500 and
#: 400 THz), so Re eps stays positive (3.8 and 5.6) at 193 THz.
SLAB_A = gfem.PermittivityLaw(
    eps_inf=2.0,
    terms=[
        gfem.Lorentz(delta_eps=1.5, resonance_frequency=500 * THZ, damping=10 * THZ)
    ],
)
SLAB_B = gfem.PermittivityLaw(
    eps_inf=3.0,
    terms=[gfem.Lorentz(delta_eps=2.0, resonance_frequency=400 * THZ, damping=8 * THZ)],
)


def slab_mesh(directory: Path) -> gfem.Mesh:
    """The slab of `tests/slab2d.py` (220 nm core in clad, line ports), in um."""
    path = write_slab(
        directory / "slab.msh", thick=0.22, clear=1.0, h_core=0.055, h_clad=0.2
    )
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def slab_model(core, mesh, *, clad=None, boundaries=()) -> gfem.Model:
    """The slab with materials ``core`` and ``clad`` (vacuum by default)."""
    return gfem.Model(
        mesh,
        materials={"core": core, "clad": gfem.Material() if clad is None else clad},
        boundaries=list(boundaries),
        ports=[gfem.WavePort("p1", "port1")],
    )


def uniform_in(mesh, region: str, value: float) -> np.ndarray:
    """A density of ``value`` on every element of ``region``."""
    return np.full(len(mesh.elements(region)), float(value))


def random_in(mesh, region: str, seed: int = 5) -> np.ndarray:
    """A density in [0.2, 0.8] per element of ``region``, the same for a seed."""
    n = len(mesh.elements(region))
    return np.random.default_rng(seed).uniform(0.2, 0.8, n)


def line_elements(mesh, region: str) -> np.ndarray:
    """``(n,)`` whether each element of ``region`` has an edge on the line x = 0."""
    nodes = np.asarray(mesh.nodes)
    elements = np.asarray(mesh.volume_elements)[mesh.elements(region)]
    x = nodes[elements][:, :, 0]
    # a triangle has an edge on the line when two of its nodes lie on it; the
    # slab is 0.2 um long, so 1e-6 of the length separates the line from the
    # interior
    return (x <= 1e-6 * np.ptp(nodes[:, 0])).sum(axis=1) >= 2


def slab_modes(model, frequencies, polarization: str = "Ez") -> gfem.PortModeResult:
    """The line port mode at ``frequencies`` (Hz)."""
    problem = gfem.PortMode("p1", frequencies, polarization=polarization)
    return gfem.solve(model, problem, options=OPTIONS)


#: A metal at 1.55 um: Re eps about -105.
SLAB_METAL = gfem.PermittivityLaw(
    eps_inf=1.0,
    terms=[gfem.Drude(plasma_frequency=2000 * THZ, damping=10 * THZ)],
)


# --- a layer grid on the slab's core ------------------------------------------

#: Pixel pitch (m) of the slab's core grid: 20 nm, about 11 pixels over the
#: 220 nm core, so the density varies across the line's segments.
SLAB_PITCH = 0.02e-6


def slab_grid(mesh, region: str = "core"):
    """The `gfem.design.LayerGrid` of a slab region, at `SLAB_PITCH`."""
    # the warning counts the area rule's points, which the line does not read
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", gfem.UnsampledPixelsWarning)
        return gfem.design.LayerGrid(mesh, region, pitch=SLAB_PITCH)


def grid_field(
    mesh, void, solid, density, scheme: str = "linear", *, region: str = "core"
):
    """A layer-grid `MaterialField` of the slab: ``density`` is a number or a
    function of the grid (its pixel array ``(ny, nx)``)."""
    grid = slab_grid(mesh, region)
    pixels = density(grid) if callable(density) else np.full(grid.shape, density)
    ends = [
        m if isinstance(m, gfem.Material) else gfem.Material(eps_r=m)
        for m in (void, solid)
    ]
    return gfem.MaterialField.interpolate(
        grid.to_elements(jnp.asarray(pixels)), *ends, scheme=scheme, penalty=3.0
    )


def slab_mesh_at(directory: Path, h_core: float) -> gfem.Mesh:
    """The slab of `slab_mesh` with cells of at most ``h_core`` in the core (um)."""
    path = write_slab(
        directory / f"slab_{h_core}.msh",
        thick=0.22,
        clear=1.0,
        h_core=h_core,
        h_clad=4 * h_core,
    )
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def analytic_ez_n_eff(section, frequency: float, eps_at, knots) -> float:
    r"""The fundamental :math:`n_\mathrm{eff}` of an Ez line with a given coefficient.

    The line port mode's finite-element space (H1 of order 2 on the section's
    segments, natural ends, :math:`\mu_r = 1`), with :math:`\varepsilon(y)`
    integrated exactly: ``eps_at`` maps global ``y`` (m) to the permittivity
    and is piecewise linear between ``knots`` (m), at which each segment is
    cut, so a 6-point rule per piece (exact to degree 11, the integrand has
    degree 5) integrates it to round-off. Solves
    :math:`(M_\varepsilon - K/k_0^2)u = n^2 M u` and returns the largest
    :math:`n`.
    """
    import scipy.linalg

    t = np.asarray(section.points)
    nodes = len(t)
    segments = np.asarray(section.segments)
    k0 = 2 * np.pi * frequency / scipy.constants.c * section.scale
    gauss, weight = np.polynomial.legendre.leggauss(6)
    size = nodes + len(segments)
    k, m, one = (np.zeros((size, size)) for _ in range(3))

    def y(s):
        return section.to_global(np.atleast_1d(s))[:, 1]

    for e, (a, b) in enumerate(segments):
        ta, tb = t[a], t[b]
        dofs = [a, b, nodes + e]
        ys = y([ta, tb])
        inside = np.asarray(knots)[
            (np.asarray(knots) > ys.min()) & (np.asarray(knots) < ys.max())
        ]
        cuts = np.sort(
            [
                ta,
                tb,
                *(ta + (yk - ys[0]) / (ys[1] - ys[0]) * (tb - ta) for yk in inside),
            ]
        )
        h = tb - ta
        for lo, hi in itertools.pairwise(cuts):
            tq = 0.5 * (hi + lo) + 0.5 * (hi - lo) * gauss
            wq = 0.5 * abs(hi - lo) * weight
            x = (tq - ta) / h  # 0 at a, 1 at b
            phi = np.array([(1 - x) * (1 - 2 * x), x * (2 * x - 1), 4 * x * (1 - x)])
            dphi = np.array([-3 + 4 * x, 4 * x - 1, 4 - 8 * x]) / h
            eps = eps_at(y(tq))
            for i in range(3):
                for j in range(3):
                    m[dofs[i], dofs[j]] += np.sum(wq * eps * phi[i] * phi[j])
                    k[dofs[i], dofs[j]] += np.sum(wq * dphi[i] * dphi[j])
                    one[dofs[i], dofs[j]] += np.sum(wq * phi[i] * phi[j])
    values = scipy.linalg.eigh(m - k / k0**2, one, eigvals_only=True)
    return float(np.sqrt(values[-1]))
