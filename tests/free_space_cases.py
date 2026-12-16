r"""Free-space models shared by the source tests: meshes and closed forms.

`dipole_box` writes a cube of "air" wrapped in perfectly matched layer cells
on every side; `image_power` is the emitted power of a dipole above a
perfect conductor or a perfect magnetic wall by image theory, `bulk_power`
the closed form gfem's Purcell factor divides by, written out here as an
independent check. Every builder takes the file to write; nothing here
solves. Lengths in um (the mesh unit), the vacuum wavelength 1 um.

For the scattering cases, `sphere` writes a sphere ("sphere", radius
`RADIUS`) in a cube of air wrapped in a perfectly matched layer
(`sphere_mesh.write`, netgen: unstructured, straight tetrahedra), read back
through `gfem.Mesh.from_gmsh`; `mie` gives the Bohren-Huffman series it is
compared with.

Straight tetrahedra cut the sphere's surface, so the closed forms are
evaluated at the volume-equivalent radius :math:`a_\mathrm{vol}` of the
meshed sphere: against the nominal radius the faceted sphere is 2-3 % off,
against :math:`a_\mathrm{vol}` it matches a curved mesh to 0.1 % once the
sphere is resolved. Order 2 is not usable at these sizes (-4 % lossy, -10 %
lossless: :math:`\varepsilon = 4` halves the wavelength inside), so the
gates run at order 3.

Measured errors against Mie at :math:`a_\mathrm{vol}` (extinction,
absorption, scattering), plane wave at 30 degrees, order 3, on the mirrored
mesh (`sphere_mesh.write`):

- `MAXH`, sphere at `SPHERE_MAXH` (about 2000 tetrahedra): lossy
  :math:`\varepsilon = 4 - i` TE +0.07 / -0.08 / +0.16 %, TM -0.22 / -0.43 /
  -0.10 %; lossless :math:`\varepsilon = 4` -0.25 % (TE), -0.56 % (TM); PEC
  +1.99 % (TE), +1.44 % (TM). Gates `TOLERANCE` and `PEC_TOLERANCE`. The half
  model with its mirror wall equals the whole to :math:`10^{-13}`.
- Gaussian beams of waist 3 um focused on the lossy sphere, same directions,
  over their focal intensity, against the plane waves: -0.24 / -0.47 /
  -0.11 % (TE and TM alike), the beam's non-uniformity over the sphere.
  Gate `BEAM_TOLERANCE`.
- Sphere refined to `REFINED_MAXH` (:math:`\lambda_\mathrm{in}/6`): gate
  `REFINED_TOLERANCE`.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pml_cases as pc
import scipy.constants as const
import sphere_mesh
from scipy.special import spherical_jn, spherical_yn

import gfem

#: Speed of light and vacuum permeability, SI (CODATA 2018: gfem's may be a
#: later value, 1e-9 apart).
C0 = 299792458.0
MU0 = 1.25663706212e-6
#: The vacuum wavelength (um) and its frequency (Hz).
WAVELENGTH = 1.0
F0 = C0 / (WAVELENGTH * 1e-6)
OMEGA0 = 2 * math.pi * F0
K0 = 2 * math.pi / (WAVELENGTH * 1e-6)
UM = 1e-6

#: The sphere's nominal radius, um: :math:`ka = \pi/2`.
RADIUS = sphere_mesh.RADIUS
#: The global and the sphere's maximal edge lengths, um.
MAXH = sphere_mesh.MAXH
SPHERE_MAXH = sphere_mesh.SPHERE_MAXH
REFINED_MAXH = 0.08
#: Relative gates on each cross section (see the module docstring).
TOLERANCE = 2e-2
PEC_TOLERANCE = 3e-2
REFINED_TOLERANCE = 1e-2
#: Relative gate on a Gaussian beam's cross sections (waist 3 um, focused on
#: the sphere) against the plane wave's (see the module docstring).
BEAM_TOLERANCE = 2e-2
#: The lossy and lossless spheres' materials, :math:`\varepsilon = 4 - i`
#: and 4 under :math:`e^{+i\omega t}`.
LOSSY = gfem.Material(eps_r=4.0, tan_delta=0.25)
LOSSLESS = gfem.Material(eps_r=4.0)
#: The incidence: 30 degrees from +z in the xz plane.
THETA = math.radians(30.0)
SOURCES = (
    gfem.PlaneWave("te", theta=THETA, phi=0.0, polarization="TE"),
    gfem.PlaneWave("tm", theta=THETA, phi=0.0, polarization="TM"),
)


def dipole_box(
    path: str | Path,
    *,
    cells: int = 4,
    thickness: float = 0.5,
    volume=None,
    surface=None,
) -> Path:
    """The unit cube "air" ([0, 1]^3 um) in "pml" cells on all six sides.

    Args:
        path: The gmsh 2.2 file to write.
        cells: Cells per um.
        thickness: The layer thickness, um, a multiple of ``1 / cells``.
        volume: Region name of a cell from its centroid (``None`` removes
            it); by default "air" inside the cube and "pml" outside.
        surface: Name of a boundary face from its centroid (see
            `pml_cases.box`).

    Returns:
        ``path``.
    """
    return pc.box(
        path,
        sides=pc.SIDES,
        thickness=thickness,
        cells=cells,
        volume=volume,
        surface=surface,
    )


def bulk_power(
    omega: float,
    moment: np.ndarray,
    *,
    magnetic: bool = False,
    eps_r: float = 1.0,
    mu_r: float = 1.0,
) -> float:
    r"""A dipole's power in the unbounded lossless medium, W.

    Electric: :math:`\mu_0\mu_r n \omega^4 |p|^2 / (12\pi c)`; magnetic:
    :math:`\mu_0\varepsilon_r n\omega^4 |m|^2 / (12\pi c^3)`.
    """
    n = math.sqrt(eps_r * mu_r)
    size = float(np.vdot(moment, moment).real)
    if magnetic:
        return MU0 * eps_r * n * omega**4 * size / (12 * math.pi * C0**3)
    return MU0 * mu_r * n * omega**4 * size / (12 * math.pi * C0)


def image_power(height: float, *, normal: bool, sign: int) -> float:
    r"""An electric dipole's power above a mirror over its vacuum power.

    The image at :math:`-h` has the same normal and the opposite tangential
    moment over a perfect conductor (``sign = +1``), the opposite ones over
    a perfect magnetic wall (``sign = -1``). With :math:`x = 2 k h`, the
    mutual term of two parallel dipoles is (normal, along the line between
    them) :math:`3 (\sin x - x\cos x) / x^3`, (tangential, across it)
    :math:`\tfrac{3}{2}[(1/x - 1/x^3)\sin x + \cos x / x^2]`.

    Args:
        height: The dipole's height above the mirror, in wavelengths.
        normal: The moment is normal to the mirror (else tangential).
        sign: +1 over a perfect conductor, -1 over a perfect magnetic wall.
    """
    x = 2 * 2 * math.pi * height
    if normal:
        mutual = 3 * (math.sin(x) - x * math.cos(x)) / x**3
        return 1 + sign * mutual
    mutual = 1.5 * ((1 / x - 1 / x**3) * math.sin(x) + math.cos(x) / x**2)
    return 1 - sign * mutual


#: The dielectric cube's permittivity in `scatterer_model`.
SCATTERER_EPS = 3.0
#: In the air of `scatterer_box`, outside the cube, off every grid face.
DIPOLE_POSITION = (0.13e-6, 0.41e-6, 0.87e-6)


def _scatterer_volume(c: np.ndarray) -> str:
    if ((c > 0.25) & (c < 0.75)).all():
        return "scat"
    return "air" if ((c > 0) & (c < 1)).all() else "pml"


def _scatterer_feed(c: np.ndarray) -> str:
    """The cube's +x face, a lumped port's surface."""
    on = abs(c[0] - 0.75) < 1e-9 and 0.25 < c[1] < 0.75 and 0.25 < c[2] < 0.75
    return "feed" if on else ""


def scatterer_box(path: str | Path, *, cells: int = 4, thickness: float = 0.5) -> Path:
    """A dielectric cube "scat" in the middle of `dipole_box`, its +x face "feed".

    With ``cells=8`` a shell of air elements, untouched by the layer, holds
    the cube: the truncation layer is background (``thickness`` as in
    `dipole_box`).
    """
    return pc.box(
        path,
        sides=pc.SIDES,
        thickness=thickness,
        cells=cells,
        volume=_scatterer_volume,
        surface=_scatterer_feed,
    )


def scatterer_model(path: str | Path, *, field: bool = False):
    """The model of `scatterer_box`: air background, a 50 ohm port on "feed".

    With ``field`` the cube is a `gfem.MaterialField` of the same value.
    """
    mesh = gfem.Mesh.from_gmsh(path)
    air = gfem.Material()
    n = len(mesh.elements("scat"))
    scat = (
        gfem.MaterialField(eps_r=np.full(n, SCATTERER_EPS))
        if field
        else gfem.Material(eps_r=SCATTERER_EPS)
    )
    return gfem.Model(
        mesh,
        materials={"air": air, "pml": air, "scat": scat},
        ports=[gfem.LumpedPort("p1", "feed", "+z", resistance=50.0)],
        pml=gfem.PML("pml"),
        background=air,
    )


def sphere(
    path: str | Path,
    *,
    maxh: float = MAXH,
    sphere_maxh: float = SPHERE_MAXH,
    half: bool = False,
    mirrored: bool = False,
) -> tuple[gfem.Mesh, float]:
    r"""The sphere in air in a layer, and its volume-equivalent radius (um).

    The sphere's surface is the surface region "shell". With ``half`` only
    :math:`y \ge 0` is meshed and the plane :math:`y = 0` is the surface
    region "mirror": a TE wave in the xz plane (E along y) satisfies a PEC
    wall there, a TM wave a PMC wall; with ``mirrored`` that half and its
    image make the whole mesh (`sphere_mesh.write`).
    """
    volume = sphere_mesh.write(
        path, maxh=maxh, sphere_maxh=sphere_maxh, half=half, mirrored=mirrored
    )
    radius = (3 * volume / (4 * math.pi)) ** (1 / 3)
    return gfem.Mesh.from_gmsh(path, length_unit="um"), radius


def model(
    mesh: gfem.Mesh,
    material: gfem.Material | None,
    *,
    mirror: str | None = None,
    declared: str | None = None,
) -> gfem.Model:
    """The sphere's model: ``material`` inside it, or a PEC sphere for ``None``.

    ``mirror`` is the half model's wall at y = 0: ``"PEC"`` or ``"PMC"``, a
    boundary item on the surface "mirror" (the model then reports the meshed
    half). ``declared`` is the same wall as a `gfem.SymmetryPlane` at y = 0
    (the model reports the full sphere); give both to name the wall too.
    """
    air = gfem.Material()
    materials = {"air": air, "pml": air}
    boundaries: list = []
    excluded: tuple = ()
    if material is None:
        boundaries.append(gfem.PEC("shell"))
        excluded = ("sphere",)
    else:
        materials["sphere"] = material
    if mirror == "PEC":
        boundaries.append(gfem.PEC("mirror"))
    elif mirror == "PMC":
        boundaries.append(gfem.PMC("mirror"))
    return gfem.Model(
        mesh,
        materials=materials,
        boundaries=boundaries,
        excluded=excluded,
        pml=gfem.PML("pml"),
        background=air,
        symmetry_planes=(
            (gfem.SymmetryPlane("y", declared),) if declared is not None else ()
        ),
    )


def _mie_coefficients(
    eps: complex | None, x: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The orders and the coefficients :math:`a_n, b_n` of `mie`."""
    n = np.arange(1, math.ceil(x + 4 * x ** (1 / 3) + 2) + 6)

    def psi(z: complex) -> np.ndarray:
        return z * spherical_jn(n, z)

    def dpsi(z: complex) -> np.ndarray:
        return spherical_jn(n, z) + z * spherical_jn(n, z, derivative=True)

    h = spherical_jn(n, x) + 1j * spherical_yn(n, x)
    dh = spherical_jn(n, x, derivative=True) + 1j * spherical_yn(n, x, derivative=True)
    xi, dxi = x * h, h + x * dh
    if eps is None:
        a, b = dpsi(x) / dxi, psi(x) / xi
    else:
        m = np.sqrt(np.conj(complex(eps)))
        mx = m * x
        a = (m * psi(mx) * dpsi(x) - psi(x) * dpsi(mx)) / (
            m * psi(mx) * dxi - xi * dpsi(mx)
        )
        b = (psi(mx) * dpsi(x) - m * psi(x) * dpsi(mx)) / (
            psi(mx) * dxi - m * xi * dpsi(mx)
        )
    return n, a, b


def mie(eps: complex | None, x: float) -> tuple[float, float, float]:
    r"""Extinction, absorption and scattering efficiencies of a sphere.

    Bohren and Huffman's series (Absorption and Scattering of Light by
    Small Particles, 1983, ch. 4) for size parameter :math:`x = ka`,
    :math:`Q = \sigma / (\pi a^2)`. Their :math:`e^{-i\omega t}` index is
    :math:`m = n + i\kappa`, so gfem's :math:`\varepsilon = \varepsilon' -
    i\varepsilon''` (:math:`e^{+i\omega t}`) is :math:`m =
    \sqrt{\varepsilon' + i\varepsilon''}`. ``eps=None`` is the perfectly
    conducting sphere: :math:`a_n = \psi_n'(x)/\xi_n'(x)`,
    :math:`b_n = \psi_n(x)/\xi_n(x)`.
    """
    n, a, b = _mie_coefficients(eps, x)
    ext = 2 / x**2 * float(np.sum((2 * n + 1) * np.real(a + b)))
    sca = 2 / x**2 * float(np.sum((2 * n + 1) * (np.abs(a) ** 2 + np.abs(b) ** 2)))
    return ext, ext - sca, sca


def mie_radiation_pressure(eps: complex | None, x: float) -> float:
    r"""The radiation-pressure efficiency of a sphere.

    :math:`Q_\mathrm{pr} = Q_\mathrm{ext} - g Q_\mathrm{sca}`.

    The force along the incident direction is :math:`Q_\mathrm{pr}\, I \pi a^2
    / c`. Bohren and Huffman's asymmetry term (ch. 4)

    .. math::

        g Q_\mathrm{sca} = \frac{4}{x^2}\Bigl[\sum_n \frac{n(n+2)}{n+1}
            \operatorname{Re}(a_n a_{n+1}^* + b_n b_{n+1}^*)
            + \sum_n \frac{2n+1}{n(n+1)} \operatorname{Re}(a_n b_n^*)\Bigr].
    """
    n, a, b = _mie_coefficients(eps, x)
    ext = 2 / x**2 * float(np.sum((2 * n + 1) * np.real(a + b)))
    m = n[:-1]
    cross = np.sum(
        m
        * (m + 2)
        / (m + 1)
        * np.real(a[:-1] * np.conj(a[1:]) + b[:-1] * np.conj(b[1:]))
    )
    same = np.sum((2 * n + 1) / (n * (n + 1)) * np.real(a * np.conj(b)))
    return ext - 4 / x**2 * float(cross + same)


def mie_cross_sections(eps: complex | None, radius_um: float) -> np.ndarray:
    """Extinction, absorption, scattering in m² at `WAVELENGTH` (``mie``)."""
    k = 2 * math.pi / WAVELENGTH
    area = math.pi * (radius_um * 1e-6) ** 2
    return np.array(mie(eps, k * radius_um)) * area


def half_space_power(height: float, eps: complex | None, *, normal: bool) -> float:
    r"""An electric dipole's power above a half-space over its vacuum power.

    The dipole sits in vacuum at ``height`` wavelengths above the plane of a
    half-space of permittivity ``eps`` (``None``: a perfect conductor).
    Sommerfeld's reflection integrals (Novotny and Hecht, Principles of
    Nano-Optics, 2012, ch. 10), with :math:`s = k_\rho/k`,
    :math:`s_z = \sqrt{1 - s^2}`, :math:`s_{z2} = \sqrt{\varepsilon - s^2}`
    (non-negative imaginary parts, their :math:`e^{-i\omega t}`; the power
    ratio is real, so the sign convention does not enter) and
    :math:`x = 2kh`:

    .. math::

        \frac{P_\perp}{P_0} = 1 + \tfrac32\operatorname{Re}\int_0^\infty
            \frac{s^3}{s_z} r_p\, e^{i x s_z}\,ds, \qquad
        \frac{P_\parallel}{P_0} = 1 + \tfrac34\operatorname{Re}\int_0^\infty
            \frac{s}{s_z}\left(r_s - s_z^2 r_p\right) e^{i x s_z}\,ds,

    :math:`r_s = (s_z - s_{z2})/(s_z + s_{z2})`, :math:`r_p = (\varepsilon s_z
    - s_{z2})/(\varepsilon s_z + s_{z2})`. The propagating part
    (:math:`s = \sin t`) and the evanescent part (:math:`s = \cosh u`,
    :math:`s_z = i\sinh u`) are integrated separately, with no singularity.
    """
    from scipy.integrate import quad

    x = 2 * 2 * math.pi * height

    def reflections(s: complex, sz: complex) -> tuple[complex, complex]:
        if eps is None:
            return -1.0, 1.0
        sz2 = np.sqrt(complex(eps) - s * s)
        sz2 = sz2 if sz2.imag >= 0 else -sz2
        return (sz - sz2) / (sz + sz2), (eps * sz - sz2) / (eps * sz + sz2)

    def term(s: float, sz: complex) -> complex:
        rs, rp = reflections(s, sz)
        kernel = s**2 * rp if normal else (rs - sz * sz * rp) / 2
        return s * kernel * np.exp(1j * x * sz)

    # ds / s_z = dt on s = sin t; ds / s_z = -i du on s = cosh u
    propagating = quad(
        lambda t: term(math.sin(t), complex(math.cos(t))).real,
        0,
        math.pi / 2,
        limit=200,
    )[0]
    u_max = math.asinh(40 / x)
    kinks = []
    if eps is not None and complex(eps).real > 1:
        kinks = [math.acosh(math.sqrt(complex(eps).real))]
    evanescent = quad(
        lambda u: (-1j * term(math.cosh(u), 1j * math.sinh(u))).real,
        0,
        u_max,
        points=kinks or None,
        limit=400,
    )[0]
    return 1 + 1.5 * (propagating + evanescent)


def _decaying(kz2: np.ndarray) -> np.ndarray:
    """The root of a squared wavenumber with a non-positive imaginary part."""
    kz = np.sqrt(kz2.astype(complex))
    return np.where(kz.imag > 0, -kz, kz)


def half_space_far_field(
    rhat: np.ndarray,
    r0: np.ndarray,
    p: np.ndarray,
    *,
    interface: float,
    eps: complex | None,
    mu: complex = 1.0,
    slab: tuple[complex, float] | None = None,
) -> np.ndarray:
    r"""An electric dipole's far field over a half-space or a grounded slab.

    The dipole :math:`p` sits at :math:`r_0` in vacuum above the plane
    :math:`z = z_i` of a half-space of relative permittivity ``eps`` and
    permeability ``mu`` (``eps=None``: a perfect conductor, with no field
    below). With ``slab=(eps_s, d)`` the half-space is a slab of thickness
    :math:`d` on a perfect conductor, and only the directions above are
    radiated. Their :math:`e^{+i\omega t}` time dependence is that of the
    solver, and the field is :math:`F e^{-ikr}/r` at distance :math:`r` along
    :math:`\hat r`, with the phase referenced to the model origin.

    Reciprocity gives the component along the polarization
    :math:`\hat q \in \{\hat\theta, \hat\phi\}` of the direction :math:`\hat r`
    from the total field :math:`w_{\hat q}(r_0)` of the unit plane wave that
    arrives from :math:`\hat r`:

    .. math::

        \hat q\cdot F = \frac{\omega^2\mu_0\mu_s}{4\pi}\,p\cdot w_{\hat q}(r_0),

    with :math:`\mu_s` the permeability of the medium that :math:`\hat r`
    points into. Above, :math:`w` is the incident wave plus the reflected
    one, :math:`r_s\hat\phi` and :math:`-r_p M\hat\theta` with
    :math:`M = \mathrm{diag}(1, 1, -1)`, from the image point of
    :math:`r_0` about the plane. Below, it is the transmitted wave:
    :math:`t_s\hat\phi` for TE, and for TM the magnetic transmission
    :math:`H_t = t_p^H H_i` with :math:`E_t = -K_t\times H_t/(\omega\varepsilon_0)`,
    :math:`K_t = (k_\parallel, k_{z1})` and :math:`\operatorname{Im}k_{z1}\le 0`
    past the critical angle. The Fresnel coefficients are those of Novotny and
    Hecht, Principles of Nano-Optics, 2012, ch. 2 and 10. A slab on a
    conductor reflects with the Airy coefficients
    :math:`r = (r_{12} + r_{23}e^{-2ik_{z2}d})/(1 + r_{12}r_{23}e^{-2ik_{z2}d})`,
    with :math:`r_{23}^s = -1` and :math:`r_{23}^p = +1`.

    Args:
        rhat: Unit directions, shape ``(..., 3)``.
        r0: The dipole's position, m, shape ``(3,)``.
        p: The dipole moment, C m, shape ``(3,)``.
        interface: The height of the plane, m.
        eps: The half-space's relative permittivity, or ``None``.
        mu: The half-space's relative permeability.
        slab: ``(eps_s, d)``, the slab's permittivity and thickness (m).

    Returns:
        The Cartesian far field amplitude, shape ``(..., 3)``.
    """
    rhat = np.asarray(rhat, dtype=float)
    shape = rhat.shape[:-1]
    rh = rhat.reshape(-1, 3)
    r0 = np.asarray(r0, dtype=float)
    p = np.asarray(p)
    rx, ry, rz = rh.T
    rho = np.hypot(rx, ry)
    safe = np.where(rho > 0, rho, 1.0)
    theta_hat = np.stack([rz * rx / safe, rz * ry / safe, -rho], axis=-1)
    phi_hat = np.stack([-ry / safe, rx / safe, 0 * rz], axis=-1)
    on_axis = rho == 0  # phi = 0 there
    theta_hat[on_axis] = np.stack(
        [rz[on_axis], 0 * rz[on_axis], 0 * rz[on_axis]], axis=-1
    )
    phi_hat[on_axis] = [0.0, 1.0, 0.0]
    scale = OMEGA0**2 * const.mu_0 / (4 * math.pi)
    up = rz >= 0
    out = np.zeros((len(rh), 3), dtype=complex)
    f_theta, f_phi = _reflected_far_field(
        rh[up],
        theta_hat[up],
        phi_hat[up],
        r0,
        p,
        interface=interface,
        eps=eps,
        mu=mu,
        slab=slab,
    )
    out[up] = scale * (f_theta[:, None] * theta_hat[up] + f_phi[:, None] * phi_hat[up])
    if eps is not None and slab is None:
        lo = ~up
        f_theta, f_phi = _transmitted_far_field(
            rh[lo], phi_hat[lo], r0, p, interface=interface, eps=eps, mu=mu
        )
        out[lo] = (scale * mu) * (
            f_theta[:, None] * theta_hat[lo] + f_phi[:, None] * phi_hat[lo]
        )
    return out.reshape(*shape, 3)


def _reflected_far_field(rh, theta_hat, phi_hat, r0, p, *, interface, eps, mu, slab):
    """The incident wave and the one reflected from the image point, over p."""
    kz1 = K0 * rh[:, 2]
    kt = K0 * np.hypot(rh[:, 0], rh[:, 1])
    if slab is not None:
        es, d = slab
        kz2 = _decaying(K0**2 * es - kt**2)
        ph2 = np.exp(-2j * kz2 * d)
        r12s = (kz1 - kz2) / (kz1 + kz2)
        r12p = (es * kz1 - kz2) / (es * kz1 + kz2)
        rs = (r12s - ph2) / (1 - r12s * ph2)
        rp = (r12p + ph2) / (1 + r12p * ph2)
    elif eps is None:
        rs, rp = -np.ones_like(kz1), np.ones_like(kz1)
    else:
        kz2 = _decaying(K0**2 * eps * mu - kt**2)
        rs = (mu * kz1 - kz2) / (mu * kz1 + kz2)
        rp = (eps * kz1 - kz2) / (eps * kz1 + kz2)
    image = r0 * [1, 1, -1] + [0, 0, 2 * interface]
    mirror = np.array([1.0, 1.0, -1.0])
    direct = np.exp(1j * K0 * rh @ r0)[:, None]
    reflected = np.exp(1j * K0 * rh @ image)[:, None]
    f_theta = (theta_hat * direct - rp[:, None] * theta_hat * mirror * reflected) @ p
    f_phi = (phi_hat * direct + rs[:, None] * phi_hat * reflected) @ p
    return f_theta, f_phi


def _transmitted_far_field(rh, phi_hat, r0, p, *, interface, eps, mu):
    """The wave transmitted from the half-space to the dipole, over p."""
    k2 = K0 * np.sqrt(complex(eps * mu))
    kza = -k2 * rh[:, 2]
    kpar = -k2 * np.stack([rh[:, 0], rh[:, 1], 0 * rh[:, 2]], axis=-1)
    kzb = _decaying(K0**2 - np.sum(kpar**2, axis=-1).real)
    k_t = kpar + kzb[:, None] * np.array([0.0, 0.0, 1.0])
    phase = np.exp(1j * k2 * rh[:, 2] * interface) * np.exp(
        -1j * (kpar @ r0 + kzb * (r0[2] - interface))
    )
    ts = 2 * kza / (kza + mu * kzb)
    tp = 2 * kza / (kza + eps * kzb)
    h_t = -tp[:, None] * k2 / (OMEGA0 * const.mu_0 * mu) * phi_hat
    # 1 / (omega eps_0) with eps_0 = 1 / (mu_0 c^2): the measured eps_0 and
    # mu_0 close c^2 only to ~1e-12, which would show in the TM amplitude
    e_tm = -np.cross(k_t, h_t) * (const.mu_0 * const.c**2 / OMEGA0)
    return (e_tm * phase[:, None]) @ p, ((ts * phase)[:, None] * phi_hat) @ p


# --- a wide box for Gaussian beams ----------------------------------------------

#: The beam box's extent, um, centred on the origin, inside its layer.
BEAM_BOX = (2.8, 2.8, 1.2)


def beam_box(path: str | Path, *, cells: int = 8) -> gfem.Model:
    """A box of air, `BEAM_BOX` um centred on the origin, in a layer on all sides.

    ``cells`` per side, the layer a quarter of the box thick: wide enough
    to hold a beam of waist 0.5 um focused on its top face (2.2 waists from
    the axis to the side at the top face).
    """
    scale = np.array(BEAM_BOX)
    path = pc.box(
        path,
        pc.SIDES,
        thickness=0.25,
        cells=cells,
        mapping=lambda p: (p - 0.5) * scale,
    )
    air = gfem.Material()
    return gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="um"),
        materials={"air": air, "pml": air},
        pml=gfem.PML("pml"),
        background=air,
    )


# --- a port-fed strip in a perfectly matched layer (gradient gates) -------------


def _strip_volume(c: np.ndarray) -> str:
    """A core (1/6, 5/6)^3 um split at x = 0.5 um, a shell, the layer."""
    if not ((c > 0) & (c < 1)).all():
        return "pml"
    if not ((c > 1 / 6) & (c < 5 / 6)).all():
        return "shell"
    if ((c > 2 / 6) & (c < 4 / 6)).all() and c[0] > 0.5:
        return "design"
    return "left" if c[0] < 0.5 else "right"


def _strip_surface(c: np.ndarray) -> str:
    """A strip in the plane x = 0.5 um: its arms "wire" and its feed."""
    eps = 1e-9
    if abs(c[0] - 0.5) > eps or not 0.5 < c[1] < 4 / 6:
        return ""
    if 3 / 6 < c[2] < 4 / 6:
        return "feed"
    return "wire" if 1 / 6 < c[2] < 5 / 6 else ""


def strip(path: str | Path, *, margin: bool = False) -> gfem.Model:
    """A PEC strip fed by lumped port "p1", beside a design block, in a layer.

    The unit cube of air in a 2/6 um "pml" on every side; inside it a
    "shell", and a core split at x = 0.5 um into "left" and "right", with
    the "design" block (a `gfem.MaterialField`, 2) in the right half. With
    ``margin``, a 1/6 um "margin" of air between the cube and the layer: the
    elements touching the layer, which a morph holds, are then the margin,
    and the shell around the core can move.
    """
    if margin:
        cells, thickness = 8, 2 / 8

        def shift(c: np.ndarray) -> np.ndarray:
            return c * 8 / 6 - 1 / 6

        def volume(c: np.ndarray) -> str:
            if not ((c > 0) & (c < 1)).all():
                return "pml"
            q = shift(c)
            return "margin" if not ((q > 0) & (q < 1)).all() else _strip_volume(q)

        def surface(c: np.ndarray) -> str:
            return _strip_surface(shift(c))

        mapping = shift
    else:
        cells, thickness = 6, 2 / 6
        volume, surface, mapping = _strip_volume, _strip_surface, None
    mesh = gfem.Mesh.from_gmsh(
        pc.box(
            path,
            sides=pc.SIDES,
            thickness=thickness,
            cells=cells,
            volume=volume,
            surface=surface,
            mapping=mapping,
        )
    )
    air = gfem.Material()
    n = len(mesh.elements("design"))
    regions = ("left", "right", "shell", "pml", *(("margin",) if margin else ()))
    return gfem.Model(
        mesh,
        materials={
            **dict.fromkeys(regions, air),
            "design": gfem.MaterialField(eps_r=np.full(n, 2.0)),
        },
        boundaries=[gfem.PEC("wire")],
        ports=[gfem.LumpedPort("p1", "feed", "+z", resistance=50.0)],
        pml=gfem.PML("pml"),
        background=air,
    )


def _moved(model: gfem.Model, morph) -> np.ndarray:
    """How far each node moves under ``morph`` at 10 nm, m."""
    import jax.numpy as jnp

    moved = np.asarray(morph(jnp.ones(morph.n_params) * 1e-8).nodes)
    return np.abs(moved - np.asarray(model.mesh.nodes)).max(axis=1)


def assert_truncation_layer_held(model: gfem.Model, morph) -> None:
    """The elements touching the layer stay where they were imported, bit for bit."""
    mesh = model.mesh
    tets = np.asarray(mesh.tetrahedra)
    pml = np.zeros(len(tets), bool)
    for r in model.pml.regions:
        pml[mesh.elements(r)] = True
    cut = np.zeros(len(mesh.nodes), bool)
    cut[np.unique(tets[pml])] = True
    touching = ~pml & cut[tets].any(axis=1)
    moved = _moved(model, morph)
    assert moved.max() > 0
    assert not moved[np.unique(tets[touching])].any()


# --- a block under a plane, lit from above (beam-coupling gradients) -------------

#: The plane the block's top face lies in, um: the side below it is open.
LID = 4 / 6
#: A dipole below the block, in "below", off every face of the grid, m.
LID_DIPOLE = np.array([0.43, 0.55, 0.25]) * UM


def _lid_volume(c: np.ndarray) -> str:
    if not ((c > 0) & (c < 1)).all():
        return "pml"
    if ((c > 2 / 6) & (c < LID)).all():
        return "block"
    return "below" if c[2] < LID else "above"


def _lid_surface(c: np.ndarray) -> str:
    inside = ((c[:2] > 2 / 6) & (c[:2] < LID)).all()
    return "lid" if abs(c[2] - LID) < 1e-9 and inside else ""


def lid_box(path: str | Path, *, field: bool = False) -> gfem.Model:
    """A dielectric "block" whose top face "lid" lies in the plane z = `LID`.

    The unit cube of air in a 2/6 um "pml" on every side, split at that
    plane into "below" and "above"; the block (2/6, 4/6)^3 um, of
    permittivity 2 (a `gfem.MaterialField` with ``field``). The regions
    "below" and "block" are a side whose surface is the plane: open, it
    ends on the layer, and the elements above it touch the lid.
    """
    mesh = gfem.Mesh.from_gmsh(
        pc.box(
            path,
            sides=pc.SIDES,
            thickness=2 / 6,
            cells=6,
            volume=_lid_volume,
            surface=_lid_surface,
        )
    )
    air = gfem.Material()
    n = len(mesh.elements("block"))
    block = (
        gfem.MaterialField(eps_r=np.full(n, 2.0)) if field else gfem.Material(eps_r=2.0)
    )
    return gfem.Model(
        mesh,
        materials={"below": air, "above": air, "pml": air, "block": block},
        pml=gfem.PML("pml"),
    )


# --- dipoles and blocks over a stack ------------------------------------------------

#: The interface of the half-space cases, um (a grid plane of 6 cells per um).
STACK_INTERFACE = 0.5 * UM
#: Cells per um and PML thickness (um) of the stack cases.
STACK_CELLS, STACK_PML = 6, 1 / 3
GLASS = gfem.Material(eps_r=2.25)


def _stack_mesh(path, layer_of, region_of, *, sides=pc.SIDES, surface=None):
    """A unit cube in a PML, a region from ``region_of``, the PML split by layer."""

    def volume(c):
        if ((c > 0) & (c < 1)).all():
            return region_of(c)
        return f"pml_{layer_of(c)}"

    path = pc.box(
        path,
        sides,
        thickness=STACK_PML,
        cells=STACK_CELLS,
        volume=volume,
        surface=surface,
    )
    return gfem.Mesh.from_gmsh(path)


def half_space_model(path: str | Path, *, block: bool = False) -> gfem.Model:
    r"""The unit cube over a glass half-space, in a PML split at the interface.

    With ``block`` a lossless block (:math:`\varepsilon = 4`,
    0.25-0.75 um wide, 0.5-0.75 um high) sits on the glass.
    """
    air = gfem.Material()

    def layer(c):
        return "lower" if c[2] < 0.5 else "air"

    def region(c):
        if block and ((c[:2] > 0.25) & (c[:2] < 0.75)).all() and 0.5 < c[2] < 0.75:
            return "block"
        return layer(c)

    mesh = _stack_mesh(path, layer, region)
    materials = {"lower": GLASS, "air": air, "pml_lower": GLASS, "pml_air": air}
    if block:
        materials["block"] = gfem.Material(eps_r=4.0)
    return gfem.Model(
        mesh,
        materials=materials,
        pml=gfem.PML(["pml_lower", "pml_air"]),
        background=gfem.Background([GLASS, air], interfaces=[STACK_INTERFACE]),
    )


def split_sphere(
    n: int, index: float = 1.5, azimuths: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""A quadrature of the sphere split where a stack's far field is not smooth.

    The intensity radiated into a medium of refractive index ``index`` below
    an interface has a cusp at the critical angle :math:`\pi - \theta_c`,
    :math:`\sin\theta_c = 1/n`, and a jump of its impedance at
    :math:`\pi/2`. Gauss-Legendre nodes in :math:`\theta`, ``n`` on each of
    the three segments between those angles, with the weight
    :math:`\sin\theta`, and ``azimuths`` (default ``2 n``) uniform azimuths.

    Returns:
        ``theta`` of shape ``(3 n, 1)``, ``phi`` of shape ``(1, azimuths)`` and
        the weights, shape ``(3 n, azimuths)``, which sum to :math:`4\pi`.
    """
    critical = math.pi - math.asin(1 / index)
    x, w = np.polynomial.legendre.leggauss(n)
    theta, weights = [], []
    for a, b in ((0.0, math.pi / 2), (math.pi / 2, critical), (critical, math.pi)):
        t = (b - a) / 2 * x + (a + b) / 2
        theta.append(t)
        weights.append((b - a) / 2 * w * np.sin(t))
    m = 2 * n if azimuths is None else azimuths
    phi = np.arange(m) * 2 * math.pi / m
    theta, weights = np.concatenate(theta), np.concatenate(weights)
    return (
        theta[:, None],
        phi[None, :],
        weights[:, None] * np.full(m, 2 * math.pi / m)[None, :],
    )


#: The grounded slab's thickness (um) and permittivity: only TM0 is guided.
SLAB_THICKNESS = 1 / 6
SLAB = gfem.Material(eps_r=2.25)


def grounded_slab_model(path: str | Path, slab: gfem.Material = SLAB) -> gfem.Model:
    """A slab on a perfect conductor (the cube's bottom), air above, in a PML.

    ``slab`` is the slab's material, lossy or not.
    """
    air = gfem.Material()

    def layer(c):
        return "slab" if c[2] < SLAB_THICKNESS else "air"

    mesh = _stack_mesh(
        path,
        layer,
        layer,
        sides=("-x", "+x", "-y", "+y", "+z"),
        surface=lambda c: "ground" if abs(c[2]) < 1e-9 else "",
    )
    return gfem.Model(
        mesh,
        materials={"slab": slab, "air": air, "pml_slab": slab, "pml_air": air},
        pml=gfem.PML(["pml_slab", "pml_air"]),
        boundaries=[gfem.PEC("ground")],
        background=gfem.Background(
            [slab, air], interfaces=[SLAB_THICKNESS * UM], ground=0.0
        ),
    )


# --- a grating coupler on a slab (beam coupling) ---------------------------------

#: The grating slab's wavelength (um) and frequency (Hz), and its indices.
GRATING_WAVELENGTH = 1.55
GRATING_F0 = C0 / (GRATING_WAVELENGTH * UM)
N_SI, N_OX = 3.476, 1.444
SILICON = gfem.Material(eps_r=N_SI**2)
OXIDE = gfem.Material(eps_r=N_OX**2)
#: The section, um: x along the guide, y up; the slab is invariant along z.
GRATING_X = (-5.0, 7.5)
GRATING_Y = (-1.2, 1.6)
#: The guide (220 nm), its 70 nm trenches and the port window.
T_SI, ETCH = 0.22, 0.07
PERIOD, FILL, TEETH = 0.63, 0.5, 5
WINDOW = (-0.8, 1.0)
#: The oxide perfectly matched layers above and below, um thick.
GRATING_PML = 0.6


def grating_slab(
    path: str | Path, *, h_si: float = 0.08, h_ox: float = 0.25, wall: bool = False
) -> gfem.Mesh:
    """A silicon guide with `TEETH` trenches in oxide, as a slab mesh.

    Regions "si" (the guide and its teeth), "trench" (the oxide in the
    trenches), "clad" (the oxide around), and `GRATING_PML` thick oxide
    layers "pml_top" and "pml_bottom" above and below; edges "port" (the
    window on the left end, across the guide), "left" (the rest of that
    end), "right"; the slab's end faces "front" and "back". The guide runs
    from the port to the right end, where it meets an absorbing face. With
    ``wall``, the first tooth's right sidewall (silicon on its left, the
    first trench on its right) is the edge "wall", for a shape design.
    """
    import thermal_cases

    x0, x1 = GRATING_X
    y0, y1 = GRATING_Y
    lo, hi = WINDOW
    base = T_SI - ETCH
    rects: list = [
        (x0, y0, x1, lo, "clad", h_ox),
        (x0, lo, x1, 0.0, "clad", h_ox),
        (x0, 0.0, x1, base, "si", h_si),
        (x0, T_SI, x1, hi, "clad", h_ox),
        (x0, hi, x1, y1, "clad", h_ox),
        (x0, y1, x1, y1 + GRATING_PML, "pml_top", h_ox),
        (x0, y0 - GRATING_PML, x1, y0, "pml_bottom", h_ox),
        (x0, base, 0.0, T_SI, "si", h_si),
    ]
    for i in range(TEETH):
        a = i * PERIOD
        rects.append((a, base, a + FILL * PERIOD, T_SI, "si", h_si))
        rects.append((a + FILL * PERIOD, base, a + PERIOD, T_SI, "trench", h_si))
    rects.append((TEETH * PERIOD, base, x1, T_SI, "si", h_si))
    eps = 1e-9
    edges = [
        (lambda c: abs(c[0] - x0) < eps and lo < c[1] < hi, "port"),
        (lambda c: abs(c[0] - x0) < eps and y0 < c[1] < y1, "left"),
        (lambda c: abs(c[0] - x1) < eps and y0 < c[1] < y1, "right"),
    ]
    if wall:
        edges.append(
            (
                lambda c: abs(c[0] - FILL * PERIOD) < eps and base < c[1] < T_SI,
                "wall",
            )
        )
    return thermal_cases.section(Path(path), rects, h_ox, edges)


def grating_model(mesh: gfem.Mesh, **materials: gfem.Material) -> gfem.Model:
    """The slab's model: wave port "p1", absorbing ends, PML above and below.

    The slab's walls are PEC: a TE field (E along z) meets them.
    """
    layers = {"pml_top": OXIDE, "pml_bottom": OXIDE}
    return gfem.Model(
        mesh,
        materials={
            "clad": OXIDE,
            "trench": OXIDE,
            "si": SILICON,
            **layers,
            **materials,
        },
        ports=[gfem.WavePort("p1", "port")],
        boundaries=[
            gfem.Absorbing("left"),
            gfem.Absorbing("right"),
            gfem.PEC("front"),
            gfem.PEC("back"),
        ],
        pml=gfem.PML(tuple(layers)),
        background=OXIDE,
    )


class Fiber:
    r"""A z-invariant TE Gaussian beam coming down in the oxide, 1 W through the slab.

    :math:`E = \hat z\int A(k_x)\,e^{-i(k_x(x - x_0) - k_y(y - y_0))}\,dk_x`
    over the propagating spectrum, :math:`k_y = \sqrt{k^2 - k_x^2}`, with
    :math:`A = e^{-(\alpha - \alpha_0)^2 (k w_0)^2/4}`, :math:`\alpha =
    \arcsin(k_x/k)`: a beam of waist :math:`w_0` focused at
    :math:`(x_0, y_0)`, travelling down at ``angle`` from :math:`-y` toward
    :math:`+x`. Its power per length is :math:`\pi\int|A|^2k_y\,dk_x /
    (\omega\mu_0)`; it is scaled to 1 W through the slab's ``thickness``.
    A module-level class, so that the function pickles.
    """

    def __init__(
        self,
        *,
        waist: float,
        focus: tuple[float, float],
        angle: float,
        thickness: float,
        samples: int = 801,
    ) -> None:
        self.waist = waist
        self.focus = focus
        self.angle = angle
        self.thickness = thickness
        self.samples = samples

    def __call__(self, points: np.ndarray, frequency: float) -> np.ndarray:
        omega = 2 * math.pi * frequency
        k = omega / C0 * N_OX
        kx = np.linspace(-k, k, self.samples)[1:-1]
        ky = np.sqrt(k**2 - kx**2)
        a = np.exp(-((np.arcsin(kx / k) - self.angle) ** 2) * (k * self.waist) ** 2 / 4)
        dk = kx[1] - kx[0]
        per_length = math.pi * np.sum(np.abs(a) ** 2 * ky) * dk / (omega * MU0)
        a = a * dk / math.sqrt(per_length * self.thickness)
        out = np.zeros((len(points), 3), complex)
        for start in range(0, len(points), 4096):
            p = points[start : start + 4096]
            x = p[:, :1] - self.focus[0]
            y = p[:, 1:2] - self.focus[1]
            out[start : start + 4096, 2] = np.exp(-1j * (kx * x - ky * y)) @ a
        return out
