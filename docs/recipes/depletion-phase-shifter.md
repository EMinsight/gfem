# Silicon depletion phase shifter

Find what a reverse bias does to a lateral PN rib waveguide: the change of the
effective index and of the loss, the voltage-length product $V_\pi L$, and the
junction's capacitance and series resistance per unit length, which set the
intrinsic RC bandwidth. A {py:obj}`gfem.DriftDiffusion` solve gives the
carriers at each bias, {py:obj}`gfem.plasma_dispersion_shift` turns them into
the {term}`plasma dispersion shift` of the mode, and
{py:obj}`gfem.Model.with_carriers` re-solves the mode with them once, as an
exact check.

The device is a 500 × 220 nm silicon rib on a 90 nm slab, 2 µm of oxide below
and an oxide cladding, at 1.55 µm. The junction is at the rib's centre, with
$5\times10^{17}\,\mathrm{cm^{-3}}$ of acceptors on one side and of donors on
the other. {download}`pn_rib_section.py <pn_rib_section.py>` meshes the
section with netgen and reads it back as a mesh of your own. Units are SI.

## The doping and the carriers

The slab ends are the two ohmic contacts, at $\pm 2$ µm. Beyond 0.5 µm from the
rib's edges, $10^{19}\,\mathrm{cm^{-3}}$ implants (edges smoothed over 50 nm)
cut the arms' resistance and stay clear of the guided mode. $10^{19}$ keeps the
Boltzmann statistics of the solve valid, and changes only the arms'
resistance. The mesh is
10 nm within 125 nm of the junction, where the carriers change by decades:

```python
import math

import numpy as np
import scipy.constants

import gfem

gfem.data.fetch("pn_rib_section.py")
from pn_rib_section import pn_rib_section  # noqa: E402

um = 1e-6
silicon = gfem.materials.silicon_static(lifetimes=(1e-6, 1e-6))
oxide = gfem.Material(eps_r=3.9)
electrical = gfem.Model(
    pn_rib_section(0.01 * um),
    materials={"rib": silicon, "slab": silicon, "box": oxide, "clad": oxide},
    boundaries=[gfem.Ohmic("anode"), gfem.Ohmic("cathode")],
    excluded={"semiconductor": ["box", "clad"]},
)
body = ["rib", "slab"]
heavy = dict(peak=1e25, depth=0.045 * um, straggle=0.5 * um, surface=0.09 * um)
doping = [
    gfem.Doping.uniform(
        body, dopant="acceptor", density=5e23, window=((None, 0.0), None)
    ),
    gfem.Doping.uniform(body, dopant="donor", density=5e23, window=((0.0, None), None)),
    gfem.Doping.implant(
        body,
        dopant="acceptor",
        window=(None, -0.75 * um),
        lateral_straggle=50e-9,
        **heavy,
    ),
    gfem.Doping.implant(
        body,
        dopant="donor",
        window=(0.75 * um, None),
        lateral_straggle=50e-9,
        **heavy,
    ),
]
volts = [0.0, -1.0, -2.0, -3.0, -4.0]
problem = gfem.DriftDiffusion(doping, bias={"anode": volts}, frequencies=[1e9])
carriers = gfem.solve(electrical, problem)
print(carriers)
```

```text
DriftDiffusionResult(5 bias points, contacts=['anode', 'cathode'])
```

- The anode is the p side. Each bias is found by continuation from
  equilibrium, and the solve also returns the small-signal matrices at every
  bias and at 1 GHz.
- A warning that elements are coarser than the Debye length is expected: it is
  the edge of the heavy implants, where the net doping rises by two decades
  over 50 nm. The depletion layer, which sets the shift, is resolved.

## The shift and $V_\pi L$

The optical model is the same section, meshed at 20 nm around the junction
(the carriers are interpolated onto it) with a wave port on its end face
`"front"`. The shift is first order in the carriers, relative to the
carrier-free section, so the shift between two biases is the difference of two
entries:

```python
si, sio2 = gfem.Material(eps_r=3.4757**2), gfem.Material(eps_r=1.444**2)
optical = gfem.Model(
    pn_rib_section(0.02 * um),
    materials={"rib": si, "slab": si, "box": sio2, "clad": sio2},
    ports=[gfem.WavePort("wg", "front")],
)
wavelength = 1.55 * um
frequency = scipy.constants.c / wavelength
shift = gfem.plasma_dispersion_shift(optical, carriers, port="wg", frequency=frequency)
dn = np.asarray(shift.delta_n_eff)
loss = 20 * math.log10(math.e) * np.asarray(shift.attenuation) / 100  # dB/cm
print(f"n_eff of the carrier-free section: {float(shift.n_eff):.5f}")
for v, d, a in zip(volts, dn - dn[0], loss, strict=True):
    print(f"{v:5.1f} V: dn_eff {d:+.3e}, loss {a:.2f} dB/cm")
for k in (2, 4):
    v_pi_l = wavelength * abs(volts[k]) / (2 * abs(dn[k] - dn[0]))
    print(f"0 to {volts[k]:.0f} V: V_pi L {100 * v_pi_l:.2f} V cm")
```

```text
n_eff of the carrier-free section: 2.56758
  0.0 V: dn_eff +0.000e+00, loss 11.76 dB/cm
 -1.0 V: dn_eff +6.159e-05, loss 10.56 dB/cm
 -2.0 V: dn_eff +1.075e-04, loss 9.66 dB/cm
 -3.0 V: dn_eff +1.456e-04, loss 8.93 dB/cm
 -4.0 V: dn_eff +1.782e-04, loss 8.29 dB/cm
0 to -2 V: V_pi L 1.44 V cm
0 to -4 V: V_pi L 1.74 V cm
```

- $V_\pi L = \lambda|\Delta V|/(2|\Delta n_\mathrm{eff}|)$, in the shift
  between the two biases. The loss is $20\log_{10}e$ times `attenuation`, the
  amplitude rate, in dB/m.
- The index rises and the loss falls as the depletion layer widens. The
  `delta_n_eff` of 0 V is not zero: the shift holds the doping's own carriers
  against the carrier-free section.
- The 20 nm optical mesh is an error of about 1 % in the shift: the carriers
  vary within an element.
- A lossy optical section (metal contacts, a lossy cladding, or a lossy carrier
  region) is allowed: `n_eff` is complex, the shift is weighted by the
  reciprocity weights, and `attenuation` includes the section's own loss. A
  blended or anisotropic carrier region raises.

Reed et al., Front. Phys. 2 (2014), doi:10.3389/fphy.2014.00077, report
1.4 to 1.9 V cm for such junctions from 0 to $-6$ V, on a slightly different
device. The values above lie in that range; they are an observation, not a
check.

## An exact check

`Model.with_carriers` returns the optical model with the carriers of one bias
point added to the silicon's permittivity, as a complex $\varepsilon$. A mode
solve on it holds the carriers to all orders:

```python
point = 4
exact = gfem.solve(
    optical.with_carriers(carriers, point=point, frequency=frequency),
    gfem.PortMode("wg", frequency),
)
n_exact = complex(np.asarray(exact.n_eff).ravel()[0])
dn_exact = n_exact.real - float(shift.n_eff)
k0 = 2 * math.pi / wavelength
loss_exact = 20 * math.log10(math.e) * (-k0 * n_exact.imag) / 100
v = volts[point]
print(f"{v:.0f} V first order: dn_eff {dn[point]:+.4e}, {loss[point]:.3f} dB/cm")
print(f"{v:.0f} V exact:       dn_eff {dn_exact:+.4e}, {loss_exact:.3f} dB/cm")
```

```text
-4 V first order: dn_eff -4.2943e-04, 8.291 dB/cm
-4 V exact:       dn_eff -4.2938e-04, 8.292 dB/cm
```

:::{recipe-figure} depletion-phase-shifter
```python
reverse_v = -np.asarray(volts)  # V
delta_n = dn - dn[0]  # shift against 0 V
exact_dn = dn_exact - dn[0]  # the exact solve, at the last bias
```

```python
import matplotlib.pyplot as plt

plt.style.use("gfem.plot.light")
fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
for ax, shift_curve, exact_point in (
    (top, delta_n * 1e4, exact_dn * 1e4),
    (bottom, loss, loss_exact),
):
    ax.plot(reverse_v, shift_curve, "o-", markersize=4)
    ax.plot(
        reverse_v[point],
        exact_point,
        "x",
        markersize=7,
        color="#262626",
        label="exact solve",
    )
top.set_ylabel(r"$\Delta n_\mathrm{eff}$ ($10^{-4}$)")
bottom.set(xlabel="reverse bias $-V$ (V)", ylabel="loss (dB/cm)")
top.legend(loc="lower right")
top.label_outer()
plt.show()
```
:::

The two agree to $10^{-3}$: the first order drops terms of order
$|\Delta\tilde n|/n_\mathrm{eff}$, a few $10^{-4}$.

## Capacitance, resistance and bandwidth

The quasi-static capacitance of the anode, per unit length, is
`capacitance_per_length`, and the admittance at 1 GHz gives the series
resistance: far below the RC corner, $\mathrm{Re}(1/Y')$ is the resistance of
the arms, $R'$ in $\Omega\,\mathrm{m}$. The intrinsic bandwidth of the
junction through its own arms is $f_{RC} = 1/(2\pi R' C')$:

```python
c_per_length = np.asarray(carriers.capacitance_per_length)[:, 0, 0]  # F/m
y_per_length = np.asarray(carriers.admittance_per_length)[:, 0, 0, 0]  # S/m
r_per_length = (1 / y_per_length).real  # ohm m
f_rc = 1 / (2 * np.pi * r_per_length * c_per_length)
for v, c, r, f in zip(volts, c_per_length, r_per_length, f_rc, strict=True):
    print(
        f"{v:5.1f} V: C' {1e9 * c:.3f} nF/m, R' {1e3 * r:.2f} mohm m, "
        f"f_RC {1e-9 * f:.0f} GHz"
    )
inverse_square = 1 / c_per_length[1:] ** 2
line = np.polyval(np.polyfit(volts[1:], inverse_square, 1), volts[1:])
deviation = np.max(np.abs(inverse_square / line - 1))
print(f"1/C'^2 against V, -1 to -4 V: {100 * deviation:.1f} % from a line")
```

```text
  0.0 V: C' 0.424 nF/m, R' 6.87 mohm m, f_RC 55 GHz
 -1.0 V: C' 0.308 nF/m, R' 6.57 mohm m, f_RC 79 GHz
 -2.0 V: C' 0.259 nF/m, R' 6.37 mohm m, f_RC 96 GHz
 -3.0 V: C' 0.230 nF/m, R' 6.22 mohm m, f_RC 111 GHz
 -4.0 V: C' 0.210 nF/m, R' 6.10 mohm m, f_RC 124 GHz
1/C'^2 against V, -1 to -4 V: 1.5 % from a line
```

:::{recipe-figure} depletion-phase-shifter-junction
```python
import matplotlib.pyplot as plt

plt.style.use("gfem.plot.light")
fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(reverse_v, c_per_length * 1e9, "o-", markersize=4)
bottom.plot(reverse_v, f_rc * 1e-9, "o-", markersize=4)
top.set_ylabel("capacitance $C'$ (nF/m)")
bottom.set(xlabel="reverse bias $-V$ (V)", ylabel="bandwidth $f_{RC}$ (GHz)")
top.label_outer()
plt.show()
```
:::

- $C'$ falls with the reverse bias as the depletion layer widens. From
  $-1$ V on, $C'^{-2}$ is linear in the bias, as for an abrupt junction; at
  0 V, close to the built-in voltage, the line is not followed.
- $R'$ is nearly constant: the heavy arms carry the current, and the
  depletion of the lightly doped rib adds little.
- $f_{RC}$ is an upper bound: it is the junction and its arms alone. A
  lumped modulator of length $L$ driven from $R_\mathrm{L} = 50\,\Omega$ has
  $f = 1/[2\pi(R_\mathrm{L} + R'/L)\,C'L]$: for 1 mm at $-4$ V that is about
  13 GHz, well below $f_{RC}$. Contacts, electrodes and the travelling-wave
  drive are not modelled. Reed et al., Nat. Photon. 4 (2010),
  doi:10.1038/nphoton.2010.179, and Witzens, Proc. IEEE 106 (2018),
  doi:10.1109/JPROC.2018.2877636, discuss the bandwidth of such devices.
