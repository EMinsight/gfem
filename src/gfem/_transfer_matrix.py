r"""A plane wave's field in a background stack, by a stable transfer matrix.

Under :math:`e^{+i\omega t}`, layer :math:`j` of a `gfem.Background` (from
the bottom, :math:`j = 0`) holds a constant :math:`\varepsilon_j`,
:math:`\mu_j` at each frequency,

.. math::

    \varepsilon_j = \varepsilon_r(1 - i\tan\delta) - \frac{i\sigma}{\omega
    \varepsilon_0},

and one up-going and one down-going plane wave with the incident wave's
lateral wave vector :math:`k_t`, which is real and set by the incidence
layer (the bottom for :math:`\theta < \pi/2`, the top for
:math:`\theta > \pi/2`). With :math:`k_j^2 = \omega^2\varepsilon_j\mu_j /
c^2` and :math:`k_{z,j} = \sqrt{k_j^2 - |k_t|^2}` on the branch
:math:`\operatorname{Im} k_{z,j} \le 0`, the field in layer :math:`j` is

.. math::

    E = \bigl[U_j\,\hat e^+_j\,e^{-i k_{z,j}(z - z^+_j)}
        + D_j\,\hat e^-_j\,e^{+i k_{z,j}(z - z^-_j)}\bigr]
        e^{-i k_t\cdot r},

each wave referenced at the plane it leaves (:math:`z^+_j` the bottom of
the layer, :math:`z^-_j` its top). No exponential then grows across a
layer, so evanescent, thick and lossy layers stay finite. TE and TM
decouple; per polarization the amplitudes solve one square system: the
continuity of tangential :math:`E` and :math:`H` at every interface, the
incident amplitude, no wave arriving from infinity on the far side, and,
over a ground plane, :math:`E_t = 0` there. The polarization vectors are
:math:`\hat\phi` (TE) and :math:`\hat\theta_j^\pm = (k_{z,j}^\pm/k_j)
\hat\kappa - (|k_t|/k_j)\hat z` (TM), so the incident wave is exactly the
`gfem.PlaneWave`'s, :math:`E_0` and its phase given in its own layer at the
model origin; :math:`H = k\times E/(\omega\mu_0\mu_j)`.
"""

from __future__ import annotations

import dataclasses
import math
from types import ModuleType
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.constants as const

from gfem._background import Background
from gfem._sources import PlaneWave, jones

__all__ = [
    "GRAZING",
    "PartialWaves",
    "StackWave",
    "incidence_layer",
    "layer_constants",
    "layer_index",
    "number",
]


#: A direction this close to the stack's plane (:math:`|\cos\theta|`) is grazing.
GRAZING = 1e-12


def _absent_wave(n: int, from_top: bool, ground: Any) -> int | None:
    """The wave nothing feeds, as its index among the ``2n`` (or ``None``).

    The outer layer a wave leaves toward infinity holds no wave arriving
    from there: the top layer's down wave for an incident wave from the
    bottom, the bottom layer's up wave for one from the top (unless a
    ground plane reflects it). Its amplitude is exactly zero, and it is
    left out of every field sum: its phase grows away from the stack
    where the layer is evanescent.
    """
    if not from_top:
        return 2 * n - 1
    return None if ground is not None else 0


def number(value: Any) -> float:
    """A background layer's property as a float (layers are constant, isotropic)."""
    return float(value)


def layer_constants(
    background: Background, frequency: float
) -> tuple[np.ndarray, np.ndarray]:
    r"""Each layer's complex :math:`\varepsilon_r` and :math:`\mu_r` at a frequency."""
    omega = 2 * math.pi * frequency
    eps = np.array(
        [
            number(m.eps_r) * (1 - 1j * number(m.tan_delta))
            - 1j * number(m.conductivity) / (omega * const.epsilon_0)
            for m in background.layers
        ],
        complex,
    )
    mu = np.array([number(m.mu_r) for m in background.layers], complex)
    return eps, mu


def layer_index(background: Background, z: np.ndarray) -> np.ndarray:
    """The stack layer holding each height ``z`` (m); a plane counts below."""
    return np.searchsorted(np.asarray(background.interfaces, float), z, side="left")


def incidence_layer(background: Background, theta: float) -> int:
    """The index of the layer a plane wave of polar angle ``theta`` comes from."""
    return 0 if math.cos(theta) > 0 else len(background.layers) - 1


def _partial_waves(
    background: Background,
    frequency: float,
    theta: Any,
    phi: Any,
    xp: ModuleType = np,
) -> PartialWaves:
    """`StackWave.partial_waves`.

    With ``xp`` = `jax.numpy` the amplitudes and phase shifts, the only parts
    that read the plane heights, are JAX arrays differentiable in them (the
    heights may be tracers); the wave vectors, which do not, stay NumPy.
    """
    theta, phi = (np.asarray(a, float).reshape(-1) for a in (theta, phi))
    eps, mu = layer_constants(background, frequency)
    n = len(eps)
    omega = 2 * math.pi * frequency
    k = omega / const.c * np.sqrt(eps * mu)
    planes = xp.asarray(background.interfaces, float).reshape(-1)
    ground = None
    if background.ground is not None:
        ground = (
            float(background.ground)
            if xp is np
            else xp.asarray(background.ground, float)
        )
    z_up, z_down = _reference_planes(xp, n, planes, ground)
    m = len(theta)
    if (np.abs(np.cos(theta)) < GRAZING).any():
        raise ValueError("partial_waves needs directions off the grazing plane.")
    down = np.cos(theta) > 0  # the wave comes from the top layer
    if ground is not None and not down.all():
        raise ValueError("partial_waves with a ground plane needs theta < pi / 2.")
    j_in = np.where(down, n - 1, 0)
    kt = k[j_in].real * np.sin(theta)
    # the test wave travels along -rhat: its lateral direction is -(cos, sin)
    kappa = -np.stack([np.cos(phi), np.sin(phi), np.zeros(m)], axis=-1)
    phi_hat = -np.stack([-np.sin(phi), np.cos(phi), np.zeros(m)], axis=-1)
    kz = _branch(k[None, :] ** 2 - kt[:, None] ** 2)
    kz_in = kz[np.arange(m), j_in]
    incident = xp.where(
        down, xp.exp(1j * kz_in * z_down[-1]), xp.exp(-1j * kz_in * z_up[0])
    )
    solved = {
        pol: _solve_sides(
            xp,
            pol,
            down,
            incident,
            k=k,
            mu=mu,
            kz=kz,
            planes=planes,
            ground=ground,
            z_up=z_up,
            z_down=z_down,
        )
        for pol in ("TM", "TE")
    }
    absent = np.zeros((m, 2 * n), bool)
    for side in (True, False):
        gone = _absent_wave(n, side, ground)
        if gone is not None:
            absent[down == side, gone] = True
    z_hat = np.array([0.0, 0.0, 1.0])
    k_vector = np.zeros((m, 2 * n, 3), complex)
    amplitude = []
    shift = []
    layer = np.tile(np.arange(n), 2)
    for w in range(2 * n):
        j, sign = w % n, 1 if w < n else -1
        kzs = sign * kz[:, j]
        k_vector[:, w] = kt[:, None] * kappa + kzs[:, None] * z_hat
        theta_hat = (kzs[:, None] * kappa - kt[:, None] * z_hat) / k[j]
        # Jones (0, -1): minus the unit TE solution, along the wave's phi-hat
        wave = xp.stack(
            [
                solved["TM"][:, w, None] * theta_hat,
                -solved["TE"][:, w, None] * phi_hat,
            ],
            axis=-1,
        )
        # an absent wave: zero amplitude, and a bounded phase (no 0 * inf)
        off = absent[:, w]
        amplitude.append(xp.where(off[:, None, None], 0.0, wave))
        shift.append(xp.where(off, 0.0, 1j * kzs * (z_up if sign > 0 else z_down)[j]))
        k_vector[off, w, 2] = 0.0
    return PartialWaves(
        k_vector=k_vector,
        amplitude=xp.stack(amplitude, axis=1),
        phase_shift=xp.stack(shift, axis=1),
        layer=layer,
        mu=np.where(down, mu[-1], mu[0]).real,
    )


def _solve_sides(
    xp: ModuleType,
    pol: str,
    down: np.ndarray,
    incident: Any,
    **stack: Any,
) -> Any:
    """`_solve_batch` of the directions from each side, in their rows: ``(m, 2n)``."""
    kz = stack["kz"]
    out = xp.zeros((len(kz), 2 * kz.shape[1]), complex)
    for side in (True, False):
        rows = np.flatnonzero(down == side)
        if not len(rows):
            continue
        part = _solve_batch(xp, pol, side, incident[rows], **{**stack, "kz": kz[rows]})
        if xp is np:
            out[rows] = part
        else:
            out = out.at[rows].set(part)
    return out


def _system(
    xp: ModuleType, entries: dict, rhs_row: int, incident: Any, shape: tuple[int, int]
) -> tuple[Any, Any]:
    """The ``(m, size, size)`` matrix of ``entries`` and the right-hand side."""
    m, size = shape
    if xp is np:
        matrix = np.zeros((m, size, size), complex)
        rhs = np.zeros((m, size), complex)
        for (r, c), value in entries.items():
            matrix[:, r, c] += value
        rhs[:, rhs_row] = incident
        return matrix, rhs
    matrix = xp.zeros((m, size, size), complex)
    for (r, c), value in entries.items():
        matrix = matrix.at[:, r, c].add(value)
    return matrix, xp.zeros((m, size), complex).at[:, rhs_row].set(incident)


def _solve_batch(
    xp: ModuleType,
    pol: str,
    down: bool,
    incident: Any,
    *,
    k: np.ndarray,
    mu: np.ndarray,
    kz: np.ndarray,
    planes: Any,
    ground: Any,
    z_up: Any,
    z_down: Any,
) -> Any:
    """`StackWave._solve` for a stack of directions: the ``(m, 2n)`` amplitudes.

    ``down``: the wave comes from the top layer, else from the bottom one.
    The rows of the single solve, with each direction's ``kz``. The planes
    (``planes``, ``ground`` and the reference planes) are arrays of ``xp``.
    """
    m, n = kz.shape
    size = 2 * n

    def tangential(j: int, sign: int) -> tuple[Any, Any]:
        kzs = sign * kz[:, j]
        if pol == "TM":
            return kzs / k[j], k[j] / mu[j] + 0 * kzs
        return 1.0 + 0 * kzs, -kzs / mu[j]

    entries: dict[tuple[int, int], Any] = {}
    rhs_row = 0
    row = 0
    for i in range(n - 1):  # layer i below, i + 1 above
        z = planes[i]
        for j, side in ((i, 1.0), (i + 1, -1.0)):
            e_up = xp.exp(-1j * kz[:, j] * (z - z_up[j]))
            e_down = xp.exp(1j * kz[:, j] * (z - z_down[j]))
            for comp in (0, 1):
                entries[row + comp, j] = side * tangential(j, 1)[comp] * e_up
                entries[row + comp, n + j] = side * tangential(j, -1)[comp] * e_down
        row += 2
    if down:
        entries[row, 2 * n - 1], rhs_row = 1.0, row
        if ground is None:
            entries[row + 1, 0] = 1.0
        else:  # E_t = 0 on the ground plane
            e_down = xp.exp(1j * kz[:, 0] * (ground - z_down[0]))
            entries[row + 1, 0] = tangential(0, 1)[0]
            entries[row + 1, n] = tangential(0, -1)[0] * e_down
    else:
        entries[row, 0], rhs_row = 1.0, row
        entries[row + 1, 2 * n - 1] = 1.0
    matrix, rhs = _system(xp, entries, rhs_row, incident, (m, size))
    x = xp.linalg.solve(matrix, rhs[..., None])[..., 0]
    gone = _absent_wave(n, down, ground)
    if gone is not None:  # exactly zero, not the solve's round-off
        if xp is np:
            x[:, gone] = 0.0
        else:
            x = x.at[:, gone].set(0.0)
    return x


def _branch(q: np.ndarray) -> np.ndarray:
    kz = np.sqrt(q.astype(complex))
    return np.where(kz.imag > 0, -kz, kz)


@dataclasses.dataclass(frozen=True, eq=False)
class PartialWaves:
    r"""The partial waves of the stack's field for a set of far-field directions.

    For each direction :math:`\hat r` (polar angles :math:`\theta, \phi`) the
    stack's total field of the plane wave arriving from :math:`\hat r`,
    `gfem.PlaneWave` ``(theta=pi - theta, phi=phi + pi)``, of unit amplitude,
    in the half-space :math:`\hat r` points into (the top layer for
    :math:`\hat r_z \ge 0`, the bottom one below). It is linear in the
    polarization :math:`\hat q`: column 0 is :math:`\hat q = \hat\theta`
    (Jones :math:`(1, 0)`), column 1 is :math:`\hat q = \hat\phi` (Jones
    :math:`(0, -1)`). Wave :math:`w` of the :math:`2n` waves (the :math:`n`
    up waves, then the :math:`n` down waves, layer :math:`j = w \bmod n`) is

    .. math::

        A_w\,e^{-i\mathbf K_w\cdot\mathbf x + i\sigma_w k_{z,j} z_w},

    :math:`z_w` the plane the wave is referenced at, which keeps every
    exponent bounded inside its layer.

    Attributes:
        k_vector: :math:`\mathbf K_w`, 1/m, ``(n_dir, 2n, 3)``.
        amplitude: :math:`A_w`, V/m, ``(n_dir, 2n, 3, 2)``: the wave's
            electric field vector for each of the two polarizations.
        phase_shift: :math:`i\sigma_w k_{z,j}z_w`, ``(n_dir, 2n)``: the
            constant of the exponent that refers each wave to its plane.
        layer: The layer :math:`j` of each wave, ``(2n,)``.
        mu: The relative permeability of the half-space each direction
            points into, ``(n_dir,)``.
    """

    k_vector: np.ndarray
    amplitude: Any
    phase_shift: Any
    layer: np.ndarray
    mu: np.ndarray

    def electric(self, points: np.ndarray, layers: np.ndarray) -> np.ndarray:
        """The field at ``points`` ``(p, 3)`` of ``layers``: ``(n_dir, p, 3, 2)``."""
        out = np.zeros((len(self.k_vector), len(points), 3, 2), complex)
        for w, j in enumerate(self.layer):
            on = layers == j
            phase = np.exp(
                -1j * (self.k_vector[:, w, :] @ points[on].T)
                + self.phase_shift[:, w, None]
            )
            out[:, on] += phase[:, :, None, None] * self.amplitude[:, w, None]
        return out


class StackWave:
    r"""The field of a `gfem.PlaneWave` in a background stack at one frequency.

    The source is assumed solvable there (`gfem._incident.check_solvable`):
    a lossless incidence layer, no grazing incidence, and incidence from
    above over a ground plane.

    The heights of the planes (the interfaces and the ground) enter the
    field only through the planes each wave is referenced at, the
    continuity rows and the incident wave's reference phase. Those steps
    run on an array module ``xp``: NumPy for the field, `jax.numpy` for
    `plane_derivative`, the field's derivative in each plane height at
    fixed points and a fixed layer per point.
    """

    def __init__(self, background: Background, wave: PlaneWave, frequency: float):
        """Solve the amplitudes (see the module docstring)."""
        eps, mu = layer_constants(background, frequency)
        n = len(eps)
        self.background = background
        self.mu = mu
        self.omega = 2 * math.pi * frequency
        k0 = self.omega / const.c
        self.k = k0 * np.sqrt(eps * mu)
        self.up = math.cos(wave.theta) > 0
        self.j_in = 0 if self.up else n - 1
        k_in = float(self.k[self.j_in].real)
        self.kt = k_in * math.sin(wave.theta)
        self.kappa = np.array([math.cos(wave.phi), math.sin(wave.phi), 0.0])
        self.phi_hat = np.array([-math.sin(wave.phi), math.cos(wave.phi), 0.0])
        self.kz = _branch(self.k**2 - self.kt**2)
        self.jones = jones(wave.polarization) * complex(wave.amplitude)
        self.planes = np.asarray(background.interfaces, float).reshape(-1)
        self.ground = None if background.ground is None else float(background.ground)
        self.absent = _absent_wave(n, not self.up, self.ground)
        self.z_up, self.z_down, self.amplitudes = self._geometry(
            np, self.planes, self.ground
        )

    @classmethod
    def partial_waves(
        cls,
        background: Background,
        frequency: float,
        theta: np.ndarray,
        phi: np.ndarray,
        xp: ModuleType = np,
    ) -> PartialWaves:
        r"""The test field of each far-field direction, batched (`PartialWaves`).

        The amplitudes equal those `StackWave` solves for the plane wave
        ``PlaneWave(theta=pi - theta, phi=phi + pi)`` with the Jones vectors
        :math:`(1, 0)` and :math:`(0, -1)`, but for all directions at once:
        one stack of :math:`2n \times 2n` systems per polarization and
        incidence side. Directions off the grazing plane only (a grazing
        direction has no solution); over a ground plane, directions above
        it only. With ``xp=jax.numpy`` the amplitudes and phase shifts are JAX
        arrays, differentiable in the plane heights (which may be tracers).

        Raises:
            ValueError: A direction at grazing, or below a ground plane.
        """
        return _partial_waves(background, frequency, theta, phi, xp)

    def _geometry(self, xp: ModuleType, planes: Any, ground: Any) -> tuple:
        """The waves' reference planes and amplitudes for these plane heights."""
        n = len(self.k)
        z_up, z_down = _reference_planes(xp, n, planes, ground)
        a_tm, a_te = self.jones
        # incident amplitude at its plane, its phase given at the origin
        kz_in = self.kz[self.j_in]
        if self.up:
            incident = xp.exp(-1j * kz_in * z_up[0])
        else:
            incident = xp.exp(1j * kz_in * z_down[-1])
        amplitudes = {
            pol: self._solve(
                xp,
                pol,
                a * incident,
                planes=planes,
                ground=ground,
                z_up=z_up,
                z_down=z_down,
            )
            for pol, a in (("TM", a_tm), ("TE", a_te))
        }
        return z_up, z_down, amplitudes

    def _tangential(self, pol: str, j: int, sign: int) -> tuple[complex, complex]:
        r"""Unit wave's tangential :math:`E` and :math:`\omega\mu_0 H`, scalars.

        TE: :math:`E` along :math:`\hat\phi`, :math:`H` along
        :math:`\hat\kappa`; TM: :math:`E` along :math:`\hat\kappa`, :math:`H`
        along :math:`\hat\phi`. ``sign`` is +1 for the up wave.
        """
        kz, k, mu = sign * self.kz[j], self.k[j], self.mu[j]
        if pol == "TM":
            return kz / k, k / mu
        return 1.0, -kz / mu

    def _solve(
        self,
        xp: ModuleType,
        pol: str,
        incident: Any,
        *,
        planes: Any,
        ground: Any,
        z_up: Any,
        z_down: Any,
    ) -> tuple[Any, Any]:
        n = len(self.k)
        # unknowns: U_0..U_{n-1}, D_0..D_{n-1}; each entry is set once
        size = 2 * n
        entries: dict[tuple[int, int], Any] = {}
        rhs: dict[int, Any] = {}
        row = 0
        for i in range(n - 1):  # layer i below, i + 1 above
            z = planes[i]
            for j, side in ((i, 1.0), (i + 1, -1.0)):
                e_up = xp.exp(-1j * self.kz[j] * (z - z_up[j]))
                e_down = xp.exp(1j * self.kz[j] * (z - z_down[j]))
                for comp in (0, 1):
                    entries[row + comp, j] = (
                        side * self._tangential(pol, j, 1)[comp] * e_up
                    )
                    entries[row + comp, n + j] = (
                        side * self._tangential(pol, j, -1)[comp] * e_down
                    )
            row += 2
        # the incident wave, and nothing from infinity on the far side
        if self.up:
            entries[row, 0], rhs[row] = 1.0, incident
            entries[row + 1, 2 * n - 1] = 1.0
        else:
            entries[row, 2 * n - 1], rhs[row] = 1.0, incident
            if ground is None:
                entries[row + 1, 0] = 1.0
            else:  # E_t = 0 on the ground plane
                e_down = xp.exp(1j * self.kz[0] * (ground - z_down[0]))
                entries[row + 1, 0] = self._tangential(pol, 0, 1)[0]
                entries[row + 1, n] = self._tangential(pol, 0, -1)[0] * e_down
        x = xp.linalg.solve(
            _filled(xp, (size, size), entries), _filled(xp, (size,), rhs)
        )
        if self.absent is not None:  # exactly zero, not the solve's round-off
            x = x.at[self.absent].set(0.0) if xp is not np else _zeroed(x, self.absent)
        return x[:n], x[n:]

    def _waves(self, j: int, sign: int) -> tuple[np.ndarray, np.ndarray]:
        """The wave vector and the TM unit vector of a wave in layer ``j``."""
        kz = sign * self.kz[j]
        k_vec = self.kt * self.kappa + kz * np.array([0.0, 0.0, 1.0])
        theta_hat = (kz * self.kappa - self.kt * np.array([0.0, 0.0, 1.0])) / self.k[j]
        return k_vec, theta_hat

    def _fields(
        self,
        points: np.ndarray,
        magnetic: bool,
        *,
        gradient: bool = False,
        xp: ModuleType = np,
        geometry: tuple | None = None,
        layer: np.ndarray | None = None,
    ) -> Any:
        points = np.asarray(points, float).reshape(-1, 3)
        z_up, z_down, amplitudes = (
            (self.z_up, self.z_down, self.amplitudes) if geometry is None else geometry
        )
        z = points[:, 2]
        if layer is None:
            layer = layer_index(self.background, z)
        lateral = np.exp(-1j * self.kt * (points @ self.kappa))
        out = xp.zeros((len(points), 3, 3) if gradient else (len(points), 3), complex)
        for j in np.unique(layer):
            on = layer == j
            for sign, ref, which in ((1, z_up[j], 0), (-1, z_down[j], 1)):
                if self.absent == which * len(self.k) + j:
                    continue  # no amplitude, and a phase that grows outward
                k_vec, theta_hat = self._waves(j, sign)
                e = (
                    amplitudes["TM"][which][j] * theta_hat
                    + amplitudes["TE"][which][j] * self.phi_hat
                )
                if magnetic:
                    e = xp.cross(k_vec, e) / (self.omega * const.mu_0 * self.mu[j])
                phase = xp.exp(-1j * sign * self.kz[j] * (z[on] - ref)) * lateral[on]
                if gradient:
                    # every partial wave is e^{-i k.r} times a constant
                    term = phase[:, None, None] * e[None, :, None] * (-1j * k_vec)
                else:
                    term = phase[:, None] * e[None, :]
                out = _added(xp, out, on, term)
        return out

    def electric(self, points: np.ndarray) -> np.ndarray:
        """The electric field at ``points`` (``(n, 3)``, m), V/m."""
        return self._fields(points, magnetic=False)

    def magnetic(self, points: np.ndarray) -> np.ndarray:
        """The magnetic field at ``points`` (``(n, 3)``, m), A/m."""
        return self._fields(points, magnetic=True)

    def jacobian(self, points: np.ndarray) -> np.ndarray:
        r""":math:`\partial_b E_a` at ``points`` (``(n, 3)``, m): ``(n, 3, 3)``, V/m².

        Indexed ``[point, a, b]``. Each partial wave is a constant times
        :math:`e^{-i\mathbf{k}\cdot\mathbf{r}}`, so its gradient is
        :math:`-i\mathbf{k}` times its field. A point on a stack plane takes
        the layer `layer_index` gives it, as `electric` does.
        """
        return self._fields(points, magnetic=False, gradient=True)

    def plane_derivative(self, points: np.ndarray) -> np.ndarray:
        r""":math:`\partial E_a / \partial z_i` at ``points``: ``(n, 3, m)``, V/m².

        The planes :math:`z_i` are the interfaces from the bottom up, then
        the ground plane if there is one (``m`` of them). The points stay
        fixed and keep the layer `electric` gives them (a point on a plane
        takes the layer below), so this is the derivative of the field
        `electric` returns with every point's layer held. By forward-mode
        autodiff of the same steps in double precision.
        """
        points = np.asarray(points, float).reshape(-1, 3)
        layer = layer_index(self.background, points[:, 2])
        count = len(self.planes)
        heights = np.r_[self.planes, [] if self.ground is None else [self.ground]]

        def field(p: Any) -> Any:
            ground = None if self.ground is None else p[count]
            geometry = self._geometry(jnp, p[:count], ground)
            return self._fields(
                points, magnetic=False, xp=jnp, geometry=geometry, layer=layer
            )

        if not len(heights):
            return np.zeros((len(points), 3, 0), complex)
        return np.asarray(jax.jacfwd(field)(jnp.asarray(heights, float)))


def _reference_planes(
    xp: ModuleType, n: int, planes: Any, ground: Any
) -> tuple[Any, Any]:
    """The plane each layer's up and down wave leaves (``z_up``, ``z_down``).

    The up wave leaves the layer's bottom, the down wave its top; the
    infinite layers use their one plane, and a ground plane is the bottom
    layer's bottom.
    """
    bottom = planes[0] if n > 1 else 0.0
    top = planes[-1] if n > 1 else 0.0
    first = bottom if ground is None else ground
    z_up = xp.concatenate([xp.reshape(xp.asarray(first, float), (1,)), planes])
    z_down = xp.concatenate([planes, xp.reshape(xp.asarray(top, float), (1,))])
    if n == 1 and ground is not None:
        z_down = xp.reshape(xp.asarray(ground, float), (1,))
    return z_up, z_down


def _filled(xp: ModuleType, shape: tuple, entries: dict) -> Any:
    """An array of ``shape``, zero but at ``entries`` (index: value)."""
    if xp is np:
        out = np.zeros(shape, complex)
        for index, value in entries.items():
            out[index] += value
        return out
    out = jnp.zeros(shape, complex)
    for index, value in entries.items():
        out = out.at[index].set(value)
    return out


def _zeroed(x: np.ndarray, index: int) -> np.ndarray:
    """A copy of ``x`` with entry ``index`` set to zero."""
    out = x.copy()
    out[index] = 0.0
    return out


def _added(xp: ModuleType, out: Any, on: np.ndarray, term: Any) -> Any:
    """``out`` with ``term`` added at the rows ``on``."""
    if xp is np:
        out[on] += term
        return out
    return out.at[on].add(term)
