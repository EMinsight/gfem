r"""Exact 1D references for a Kerr slab at normal incidence (e^{+i omega t}).

Geometry: input medium eps_a (x < 0), Kerr slab eps_l (0 < x < L, complex eps_l
allowed, n_l^2 = Re eps_l), output medium eps_b (x > L). The wave comes from
x < 0. A scalar field E(x) (Ez of a 2D line, or the tangential E of a normally
incident plane wave), isotropic chi3 with Kleinman symmetry, so

    E'' + k0^2 [eps_l + d_eps(|E|^2)] E = 0,
    d_eps = (3/4) chi |E|^2 = n_l^2 c eps0 n2t |E|^2,   n2t = n2 - i beta c / (2 omega).

Work with a = sqrt(c eps0 / 2) E (sqrt(W/m^2)): a wave of amplitude a in a
medium of index n carries intensity n |a|^2, d_eps = 2 n_l^2 n2t |a|^2, the flux
is Im(a conj(a')) / k0 and the absorbed power density -k0 Im(eps) |a|^2.

Exact solution (Chen-Mills style): pick the transmitted amplitude a_t >= 0
(the global phase is free: the problem is U(1) equivariant), integrate from
x = L down to x = 0, split into incident A and reflected B there. One ODE per
point of the (multivalued) curve; no root finding unless an input intensity is
asked for (`at_input`). A tangent ODE gives dI_in/da_t exactly, so the turning
points of a bistable curve come from a root of it.

Units: SI. Lengths in m, intensities in W/m^2, n2 in m^2/W, beta in m/W.
In a 2D line of width W fed P' W/m, I_in = P'/W; on a Floquet cell of area A
fed P W, I_in = P/A; |E_inc|^2 = 2 eta0 I_in / n_a.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from scipy.constants import c as light_speed
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

RTOL = 1e-13


@dataclasses.dataclass(frozen=True)
class Slab:
    """A Kerr slab between two linear half-spaces (mu_r = 1)."""

    wavelength: float  # vacuum, m
    thickness: float  # m
    eps_l: complex
    n2: float = 0.0
    beta: float = 0.0
    eps_a: float = 1.0
    eps_b: float = 1.0

    @property
    def k0(self) -> float:
        return 2 * math.pi / self.wavelength

    @property
    def omega(self) -> float:
        return 2 * math.pi * light_speed / self.wavelength

    @property
    def n2t(self) -> complex:
        """n2 - i beta / (2 k0): the e^{+i omega t} complex nonlinear index."""
        return self.n2 - 1j * self.beta / (2 * self.k0)

    @property
    def kappa(self) -> complex:
        """d_eps = kappa |a|^2."""
        return 2 * np.real(self.eps_l) * self.n2t

    # --- the exact ODE --------------------------------------------------------

    def _rhs(self, _x, y):
        a = y[0] + 1j * y[1]
        p = y[2] + 1j * y[3]  # a'
        da = y[4] + 1j * y[5]  # d a / d a_t
        dp = y[6] + 1j * y[7]
        k2 = self.k0**2
        eps = self.eps_l + self.kappa * abs(a) ** 2
        pp = -k2 * eps * a
        # tangent: d/ds of eps a, |a|^2 = a conj(a)
        dpp = -k2 * (eps * da + self.kappa * (np.conj(a) * da + a * np.conj(da)) * a)
        absorbed = -self.k0 * np.imag(eps) * abs(a) ** 2  # W/m^3
        tpa = -self.k0 * np.imag(self.kappa * abs(a) ** 2) * abs(a) ** 2
        return [
            p.real,
            p.imag,
            pp.real,
            pp.imag,
            dp.real,
            dp.imag,
            dpp.real,
            dpp.imag,
            -absorbed,
            -tpa,  # integrated from L down to 0: store +int
        ]

    def from_transmitted(self, a_t: float, rtol: float = RTOL) -> dict:
        """Everything at transmitted amplitude a_t (sqrt(W/m^2)), real >= 0."""
        kb = self.k0 * math.sqrt(self.eps_b)
        ka = self.k0 * math.sqrt(self.eps_a)
        y0 = np.zeros(10)
        y0[0] = a_t
        y0[3] = -kb * a_t  # a' = -i kb a_t
        y0[4] = 1.0
        y0[7] = -kb
        scale = max(a_t, 1e-300)
        atol = np.full(10, rtol * scale * 1e-3)
        atol[2:4] *= kb
        atol[4:6] = rtol * 1e-3
        atol[6:8] = rtol * 1e-3 * kb
        atol[8:] = rtol * 1e-3 * self.k0 * scale**2 * self.thickness
        sol = solve_ivp(
            self._rhs,
            (self.thickness, 0.0),
            y0,
            method="DOP853",
            rtol=rtol,
            atol=atol,
        )
        assert sol.success, sol.message
        y = sol.y[:, -1]
        a0, p0 = y[0] + 1j * y[1], y[2] + 1j * y[3]
        da0, dp0 = y[4] + 1j * y[5], y[6] + 1j * y[7]
        inc = 0.5 * (a0 + 1j * p0 / ka)
        ref = 0.5 * (a0 - 1j * p0 / ka)
        dinc = 0.5 * (da0 + 1j * dp0 / ka)
        na, nb = math.sqrt(self.eps_a), math.sqrt(self.eps_b)
        i_in = na * abs(inc) ** 2
        return {
            "a_t": a_t,
            "I_in": i_in,
            "I_t": nb * a_t**2,
            "r": ref / inc,  # tangential-E reflection at x = 0
            "t": math.sqrt(nb / na) * a_t / inc,  # power-normalized at x = L
            "R": abs(ref / inc) ** 2,
            "T": nb * a_t**2 / i_in,
            # absorbed powers per area over the slab, as fractions of I_in
            "A": y[8] / i_in,
            "A_tpa": y[9] / i_in,
            "dIin_dat": 2 * na * np.real(np.conj(inc) * dinc),
            # largest |d_eps| / Re eps_l over the solver's steps (indicative)
            "max_deps_rel": float(
                np.max(np.abs(self.kappa) * (sol.y[0] ** 2 + sol.y[1] ** 2))
                / np.real(self.eps_l)
            ),
        }

    def ports(self, state: dict, d_a: float, d_b: float) -> tuple[complex, complex]:
        """(S11, S21) at port planes d_a before and d_b after the slab."""
        ka = self.k0 * math.sqrt(self.eps_a)
        kb = self.k0 * math.sqrt(self.eps_b)
        s11 = state["r"] * np.exp(-2j * ka * d_a)
        s21 = state["t"] * np.exp(-1j * (ka * d_a + kb * d_b))
        return complex(s11), complex(s21)

    # --- branches at a given input --------------------------------------------

    def at_input(self, i_in: float, samples: int = 400) -> list[dict]:
        """Every state with incident intensity i_in, ordered by I_t."""
        nb = math.sqrt(self.eps_b)
        a_max = math.sqrt(i_in / nb)  # passivity: I_t <= I_in
        grid = np.linspace(0.0, a_max, samples + 1)[1:]
        f = [self.from_transmitted(a)["I_in"] - i_in for a in grid]
        out = []
        for k in range(len(grid) - 1):
            if f[k] == 0 or f[k] * f[k + 1] < 0:
                a = brentq(
                    lambda s: self.from_transmitted(s)["I_in"] - i_in,
                    grid[k],
                    grid[k + 1],
                    xtol=1e-15 * a_max,
                    rtol=1e-15,
                )
                out.append(self.from_transmitted(a))
        return out

    def turning_points(self, a_max: float, samples: int = 400) -> list[dict]:
        """States where dI_in/da_t = 0 for 0 < a_t < a_max (bistability edges)."""
        grid = np.linspace(0.0, a_max, samples + 1)[1:]
        g = [self.from_transmitted(a)["dIin_dat"] for a in grid]
        out = []
        for k in range(len(grid) - 1):
            if g[k] * g[k + 1] < 0:
                a = brentq(
                    lambda s: self.from_transmitted(s)["dIin_dat"],
                    grid[k],
                    grid[k + 1],
                    xtol=1e-15 * a_max,
                    rtol=1e-15,
                )
                out.append(self.from_transmitted(a))
        return out
