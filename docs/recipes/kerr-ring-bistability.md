# Kerr ring bistability

Find where a silicon ring resonator switches when its own Kerr effect pulls its
resonance onto the drive: the two incident powers at which the transmission
jumps, and the two different states the ring can be in between them. A
{py:obj}`gfem.KerrDriven` solve finds the self-consistent field at each power
and follows the curve of states through its turning points; the
{doc}`../nonlinear-and-quantum-optics` page has the equations.

The ring is 2D, in the $E_z$ polarization: silicon ($\varepsilon_r = 12.1$)
with a centre-line radius of 1.5 µm and a width of 0.4 µm, beside a bus 0.25 µm
away, in oxide ($1.444^2$), driven near 1.53 µm. Kerr's coefficient is
$n_2 = 4.5\times10^{-18}\,\mathrm{m^2/W}$ in the ring only; the bus is linear, so
the port modes, which are solved without the Kerr term, are the bus's own.
{download}`kerr_ring.py <kerr_ring.py>` meshes
the geometry with netgen and reads it back as a mesh of your own. The mesh's unit
is µm, and powers are per metre along $z$ (W/m).

## The ring and its resonance

A linear sweep across the resonance gives its centre and width. A wide scan
(not run here) puts a dip near 1526.3 nm, so the sweep covers 120 GHz around it
and a Lorentzian dip fits the transmission:

```python
import numpy as np
import scipy.constants
from scipy.optimize import curve_fit

import gfem

gfem.data.fetch("kerr_ring.py")
from kerr_ring import kerr_ring  # noqa: E402

c = scipy.constants.c
silicon = gfem.Material(eps_r=12.1)
kerr = gfem.Material(eps_r=12.1, nonlinear_index=4.5e-18)
oxide = gfem.Material(eps_r=1.444**2)
model = gfem.Model(
    kerr_ring(1.5, 0.4, 0.25, h_core=0.06, h_clad=0.2, margin=0.6),
    materials={"clad": oxide, "lead": silicon, "bus": silicon, "ring": kerr},
    boundaries=[gfem.Absorbing("outer", order=2)],
    ports=[
        gfem.WavePort("in", "port1", pec_edges=("outer",)),
        gfem.WavePort("out", "port2", pec_edges=("outer",)),
    ],
)
options = gfem.SolverOptions(order=2, linear_solver="direct")

frequencies = c / 1526.3e-9 + np.linspace(-60e9, 60e9, 41)
sweep = gfem.solve(
    model, gfem.Driven(frequencies, excite="in", polarization="Ez"), options=options
)
t = np.abs(np.asarray(sweep.s["out", "in"])) ** 2


def dip(f, base, depth, centre, half_width):
    return base - depth / (1 + ((f - centre) / half_width) ** 2)


start = [t.max(), t.max() - t.min(), frequencies[np.argmin(t)], 10e9]
(base, depth, centre, half_width), _ = curve_fit(dip, frequencies, t, p0=start)
fwhm = 2 * abs(half_width)
print(f"resonance {c / centre * 1e9:.2f} nm, T_min {base - depth:.3f}")
print(f"FWHM {fwhm * 1e-9:.1f} GHz, loaded Q {centre / fwhm:.0f}")
```

```text
resonance 1526.36 nm, T_min 0.776
FWHM 26.3 GHz, loaded Q 7477
```

:::{recipe-figure} kerr-ring-bistability-resonance
```python
detuning_ghz = (frequencies - centre) * 1e-9
fit_t = dip(frequencies, base, depth, centre, half_width)
drive_ghz = -1.5 * fwhm * 1e-9  # the drive of the next section, below the dip
```

```python
import matplotlib.pyplot as plt

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
ax.plot(detuning_ghz, t, "o", markersize=3.5, label="solve")
ax.plot(detuning_ghz, fit_t, "--", color="#262626", label="Lorentzian fit")
ax.axvline(drive_ghz, color="#808080", lw=0.8)
ax.annotate(
    "drive",
    (drive_ghz, t.min() + 0.02),
    xytext=(3, 0),
    textcoords="offset points",
    ha="left",
)
ax.set(xlabel="detuning from the resonance (GHz)", ylabel="transmission")
ax.legend(loc="lower right")
plt.show()
```
:::

- The ring is under-coupled and its Q is limited by the radiation of the bend,
  so a wider gap lowers the dip's depth, not its width.
- The core is meshed at 0.06 µm, about $\lambda/(7n)$. In a 2 µm ring a
  0.09 µm core roughened the ring enough to scatter light into the counter-propagating mode,
  which splits the resonance and added a second pair of turning points. Refine
  before you trust a loop.

## Drive through the loop

The drive sits 1.5 FWHM below the resonance, where the dip's wing is flat. The
Kerr shift lowers the resonance, so the resonance moves toward the drive as the
power rises. `incident_power` lists the powers whose up and down ramp states you
want, in W/m; the solve traces the whole curve from zero past the largest:

```python
drive = centre - 1.5 * fwhm
powers = np.linspace(3.1e6, 6.3e6, 17)
problem = gfem.KerrDriven(drive, incident_power=powers, excite="in", polarization="Ez")
result = gfem.solve(model, problem, options=options)
low, high = np.sort(result.turning_points)
print(f"turning points {low:.4g} and {high:.4g} W/m")
t_up, t_down = (
    np.abs(np.asarray(result.port_wave("out", ramp))) ** 2 / powers
    for ramp in ("up", "down")
)
inside = (powers > low) & (powers < high)
gap = np.abs(t_up - t_down)
print(f"{inside.sum()} of {powers.size} powers lie inside the loop")
print(
    f"|T_up - T_down|: at least {gap[inside].min():.3f} inside, "
    f"at most {gap[~inside].max():.1e} outside"
)
```

```text
turning points 3.308e+06 and 5.984e+06 W/m
13 of 17 powers lie inside the loop
|T_up - T_down|: at least 0.120 inside, at most 0.0e+00 outside
```

- The solve takes about a minute and a half on one thread: every Newton step
  factorizes the full system, and the trace takes about 270 of them.
- `turning_points` are the powers of the folds, in curve order. A ramp up
  from zero follows branch 0 until the higher turning point, where the ring
  jumps to a state of lower transmission; a ramp down jumps back at the lower
  one.
- On the curve, `curve_branch` counts the turning points passed from zero. The
  middle branch is 1, between the two turning points; no ramp reaches it.

## Two states at one power

At one requested power the ring has three states. The curve holds all three; the
ramps hold the outer two:

```python
power = 4.5e6
curve_t = np.abs(result.curve_wave("out")) ** 2 / np.maximum(result.curve_power, 1e-30)
for branch in range(3):
    mask = result.curve_branch == branch
    order = np.argsort(result.curve_power[mask])
    t_branch = np.interp(power, result.curve_power[mask][order], curve_t[mask][order])
    print(f"branch {branch}: T = {t_branch:.3f}")
up, down = (np.asarray(result.port_waves)[k] for k in (0, 1))
k = int(np.argmin(np.abs(powers - power)))
for name, waves in (("up", up), ("down", down)):
    lost = 1 - np.sum(np.abs(waves[k]) ** 2) / power
    print(f"{name} ramp: radiated or absorbed {100 * lost:.0f} % of the input")
print(f"{power:.3g} W/m is {power * 0.22e-6:.2f} W in a 220 nm film")
```

```text
branch 0: T = 0.966
branch 1: T = 0.895
branch 2: T = 0.797
up ramp: radiated or absorbed 3 % of the input
down ramp: radiated or absorbed 20 % of the input
4.5e+06 W/m is 0.99 W in a 220 nm film
```

The figure plots the transmission along the curve, the ramps' states on it,
and the turning points:

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots()
for branch in range(3):
    mask = (result.curve_branch == branch) & (result.curve_power > 0)
    ax.plot(
        result.curve_power[mask] * 1e-6,
        curve_t[mask],
        "k--" if branch == 1 else "k-",
        label="unstable" if branch == 1 else None,
    )
for ramp, marker in (("up", "^"), ("down", "v")):
    through = np.abs(np.asarray(result.port_wave("out", ramp))) ** 2 / powers
    ax.plot(powers * 1e-6, through, marker, label=f"{ramp} ramp")
for fold in result.turning_points:
    ax.axvline(fold * 1e-6, color="0.7", lw=0.8)
ax.set_xlabel("incident power (MW/m)")
ax.set_ylabel("transmission")
ax.legend()
fig.savefig("kerr_ring_bistability.png", dpi=150)
```

:::{recipe-figure} kerr-ring-bistability
```python
curve_mw = np.asarray(result.curve_power) * 1e-6  # W/m -> MW/m
curve_branch = np.asarray(result.curve_branch)
power_mw = powers * 1e-6
turning_mw = np.sort(np.asarray(result.turning_points)) * 1e-6
```

```python
import matplotlib.pyplot as plt

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
for number in range(3):
    mask = (curve_branch == number) & (curve_mw > 0)
    ax.plot(
        curve_mw[mask],
        curve_t[mask],
        "--" if number == 1 else "-",
        color="#262626",
        label="unstable branch" if number == 1 else None,
    )
for t_ramp, marker, name in ((t_up, "^", "up ramp"), (t_down, "v", "down ramp")):
    ax.plot(power_mw, t_ramp, marker, markersize=4, label=name)
for fold in turning_mw:
    ax.axvline(fold, color="#808080", lw=0.8)
ax.set(xlabel="incident power (MW/m)", ylabel="transmission")
ax.legend(loc="lower left")
plt.show()
```
:::

## What the powers mean

The loop sits at megawatts per metre: 4.5 MW/m through a 220 nm film is
about 1 W in the bus. A silicon ring does not stay bistable at that power in
practice. Under a
continuous drive, heating and the free carriers of two-photon absorption move the
resonance first ({doc}`free-carriers`, {doc}`electromagnetic-heating`). The
solve is the instantaneous electronic response alone, in the steady state, with
no dynamics: it finds the states, not whether a pulse reaches them, and a state
on an odd branch is unstable while one on an even branch is only not proven
stable.

## Two-photon absorption

The material above has no `two_photon_absorption`, on purpose. With silicon's
$\beta = 8\times10^{-12}$ m/W at 1.55 µm, the same drive and the ring's
$n_2$, the solve finds no turning point up to $10^7$ W/m: the imaginary part
$\beta\lambda/(4\pi n_2) \approx 0.2$ times $n_2$ of the index broadens the
resonance about as fast as the Kerr shift moves it, and the response stays on one
branch. To see it, give the ring
`gfem.Material(eps_r=12.1, nonlinear_index=4.5e-18, two_photon_absorption=8e-12)`
and solve again; the lost power then includes the two-photon absorption.
{py:obj}`gfem.Driven` ignores both coefficients.
