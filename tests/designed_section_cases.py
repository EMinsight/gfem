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

from pathlib import Path

import jax.numpy as jnp
import numpy as np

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
