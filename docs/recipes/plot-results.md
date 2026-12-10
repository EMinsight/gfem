# Plot fields and spectra

Read a solved field on a line or a plane as arrays, draw it with matplotlib in
gfem's colours, plot S against frequency, draw it in 3D, and save the field
oscillating over one period as a GIF. The device is the line of {doc}`solve-a-device`.

```bash
pip install "gfem[plot]"
```

| To | Write |
| --- | --- |
| a plane or line of a field | `gfem.sample(e, x=..., y=..., z=...)` |
| a map, a curve | `gfem.plot.field(sample, ax=ax)` |
| in-plane vectors | `gfem.plot.arrows(sample, ax=ax)` |
| S against frequency | `gfem.plot.spectrum(s, ax=ax)` |
| the field over a period | `gfem.plot.loop(image).save("ez.gif")` |
| a field in 3D | `gfem.plot.field3d(e, plotter=p, z=...)` |
| 3D arrows, a scene theme | `gfem.plot.arrows3d(e, plotter=p, z=...)`, `gfem.plot.theme("dark")` |

## A result to plot

Solve the line over a band and keep the electric field at 5 GHz.

```python
import matplotlib.pyplot as plt
import numpy as np

import gfem
import gfem.plot

gfem.data.fetch("line.msh")
mesh = gfem.Mesh.from_gmsh("line.msh", length_unit="mm")

z_line = 376.73 / 6  # ohm: the 6 mm wide, 1 mm high parallel-plate line in air
plates = [gfem.PEC("bottom"), gfem.PEC("top")]
ports = [
    gfem.LumpedPort("p1", "port1", "+z", impedance=z_line),
    gfem.LumpedPort("p2", "port2", "+z", impedance=z_line),
]
ceramic = {"feed": gfem.Material(), "design": gfem.Material(eps_r=10.0)}
model = gfem.Model(mesh, materials=ceramic, boundaries=plates, ports=ports)

problem = gfem.Driven(frequency=np.linspace(2e9, 8e9, 7), keep_fields=5e9)
result = gfem.solve(model, problem)
e = result.e_field(5e9, "p1")  # the field at 5 GHz, port 1 fed with 1 W
```

## Sample a field

`gfem.sample` reads a field on points you choose along $x$, $y$ and $z$, in
metres. A number fixes a coordinate, an array of at least two values lets it
vary: one array makes a line, two a plane.

```python
x = np.linspace(0.0, 0.04, 161)
y = np.linspace(0.0, 0.006, 25)
plane = gfem.sample(e, x=x, y=y, z=0.5e-3, component="z", phase="peak")
print(plane)
print(plane.values.shape, plane.dims)  # one row per y, one column per x

beyond = np.linspace(-5e-3, 45e-3, 201)  # past both ends of the line
cut = gfem.sample(e, x=beyond, y=3e-3, z=0.5e-3, component="z", phase="peak")
print(int(np.isnan(cut.values).sum()), "points outside the mesh")
```

- `plane.values[i, j]` is the field at `(x[j], y[i])`, so
  `imshow(plane.values, origin="lower", extent=plane.extent)` needs no
  transpose. A fixed coordinate is a 0-d array; `plane.quantity` is `"Ez"` and
  `plane.unit` is `"V/m"`.
- On a model with {py:obj}`gfem.SymmetryPlane` planes the sample covers the
  full device: a point on the far side of a plane reads the meshed side's
  field reflected, with the sign of the plane's wall. `gfem.plot.field3d` and
  `arrows3d` draw the unfolded field the same way.
- The value is NaN where the field is not defined (outside the mesh, in an
  excluded volume, off a port's section); plots leave those points blank.
- `component="x"`, `"y"` or `"z"` keeps one component, `"magnitude"` gives the
  real $|\mathbf{F}| = \sqrt{\sum_i |F_i|^2}$, and no `component` keeps the
  vector.
- `phase="peak"` turns the whole sample by one factor $e^{-i\arg F_k}$, with
  $k$ the largest $|F|$ entry, so that entry is real and positive: the peak
  phase. It depends on the sampled points. The default keeps the solved
  gauge, the phase relative to the incident wave.

## A port mode profile

A {py:obj}`gfem.PortModeResult` is sampled on the plane of its port, with
`frequency=` choosing the row when it was solved at several.

```python
mode_model = gfem.Model(
    mesh, materials=ceramic, boundaries=plates, ports=[gfem.WavePort("p1", "port1")]
)
modes = gfem.solve(mode_model, gfem.PortMode("p1", [4e9, 5e9]))
z = np.linspace(0.0, 1e-3, 11)
profile = gfem.sample(
    modes, x=0.0, y=y, z=z, component="z", frequency=5e9, phase="peak"
)
print(profile)
```

The port of the line lies in the plane $x = 0$, so $x$ is fixed there; a point
off that plane raises `ValueError`.

## Draw a sample

`gfem.plot.field` draws a scalar sample on `ax=`, an image on a plane and a
curve on a line; `gfem.plot.arrows` draws the in-plane vectors of a vector
sample. Both return the artist, and neither opens a figure or changes
`rcParams`: you own the axes.

```python
plt.style.use("gfem.plot.light")

fig, (top, middle, bottom) = plt.subplots(3, layout="constrained")
image = gfem.plot.field(plane, ax=top)
vectors = gfem.sample(e, x=x, y=y, z=0.5e-3, phase="peak")
quiver = gfem.plot.arrows(vectors, ax=middle)
curve = gfem.plot.field(cut, ax=bottom)
fig.savefig("ez.png")
```

:::{recipe-figure} plot-results
:::

- A complex sample is drawn as its real part at the instant $\phi = \omega t$,
  $\mathrm{Re}(F e^{i\phi})$, with `phase=` in radians (zero by default, the
  peak instant after `phase="peak"`). The colour limits are $\pm\max|F|$ so
  that every instant shares one scale.
- The quantity kind sets the colour ramp and the limits: signed, magnitude,
  phase, temperature or sensitivity. gfem infers it from the sample, and
  `kind=` overrides it. A magnitude sample, `component="magnitude"`, is drawn
  from 0 to its maximum.
- Tick labels are scaled to nm, µm, mm or m; the data stay in metres.
- Extra keywords go to `imshow`, `plot` or `quiver`.

## Smooth maps that keep interface jumps

The solved field is piecewise polynomial, with steps from one element to the
next that are discretization error, and a map shows them as blocks.
`interpolation="bilinear"` in `gfem.plot.field` smooths the picture only, and
it rounds off the jump a field really has at an interface between two
materials. `Field.recovered()` smooths the field itself, inside each volume
region and never across two, so a physical jump stays. Read it with
`gfem.sample`, with the same options, and draw it as any sample.

```python
smooth = e.recovered()
print(f"error indicator: {smooth.error_indicator:.1e}")

along = np.linspace(0.0, 0.04, 321)
solved_cut = gfem.sample(e, x=along, y=3e-3, z=0.5e-3, component="magnitude")
smooth_cut = gfem.sample(smooth, x=along, y=3e-3, z=0.5e-3, component="magnitude")
smooth_plane = gfem.sample(smooth, x=x, y=y, z=0.5e-3, component="magnitude")

fig, (left, right) = plt.subplots(2, layout="constrained")
solved_line = gfem.plot.field(solved_cut, ax=left, label="solved")
smooth_line = gfem.plot.field(smooth_cut, ax=left, label="recovered")
left.legend()
smooth_image = gfem.plot.field(smooth_plane, ax=right)
fig.savefig("e-recovered.png")
```

- `smooth.error_indicator` is $\|F^\ast - F_h\|/\|F_h\|$, the relative $L^2$
  distance between the recovered and the solved field over the whole support,
  all components together: a size for what smoothing changed, not a bound on
  the error of the solve.
- At the interface between the air feed and the ceramic, $\varepsilon_r E_n$ is
  continuous, so the normal component $E_n$ jumps by the permittivity ratio.
  The recovered field keeps that jump: a point on the interface sits where it
  jumps, so sample a hair to one side to choose the side to read.
- It reads the field's regions, not its materials: two regions of one material
  keep a small jump between them. A metal edge stays softened, not corrected.

## A spectrum

```python
fig, (left, right) = plt.subplots(1, 2, layout="constrained")
gfem.plot.spectrum(result.s, ax=left)
gfem.plot.spectrum(result.s, ("p2", "p1"), ax=right, db=False, wavelength=True)
fig.savefig("spectrum.png")
```

Without pairs it draws every $S_{ij}$ in dB, one line per source and port,
labelled `source → to` with a legend. A `(to, source)` pair draws one;
`db=False` plots $|S|^2$ and `wavelength=True` plots against
$\lambda = c/f$.

## Light and dark

The styles are matplotlib stylesheets, applied by name:

```python
with plt.style.context("gfem.plot.dark"):
    fig, ax = plt.subplots(layout="constrained")
    gfem.plot.field(plane, ax=ax)
    fig.savefig("ez_dark.png")
```

`plt.style.use("gfem.plot.dark")` sets it for the session. Draw inside the
style that made the figure: the colour maps and the arrows follow its text
colour.

## The field over a period

`gfem.plot.loop` animates artists drawn from a complex sample over one period,
$\mathrm{Re}(F e^{i(\phi_0 + 2\pi k/n)})$ for $k < n$ frames, at fixed limits.
Frame 0 is the static figure and 32 frames is the default.

```python
fig, ax = plt.subplots(layout="constrained")
image = gfem.plot.field(plane, ax=ax)
animation = gfem.plot.loop(image)
animation.save("ez.gif", writer="pillow")
```

Keep a reference to `animation` until it is saved. Arrows and curves drawn
from complex samples join the same loop: pass them all to `loop`.

## Save an MP4

An MP4 needs ffmpeg on the PATH, or the `imageio-ffmpeg` package. Without
either, `save` raises `RuntimeError` and says so.

```python
animation.save("ez.mp4")
```

## 3D scenes

`gfem.plot.field3d` draws a {py:obj}`gfem.Field` on a PyVista plotter you own:
the outer surface of the regions, or, with one of `x`, `y`, `z`, the cut plane
through them. `gfem.plot.arrows3d` draws the vector
$\mathrm{Re}(\mathbf{F} e^{i\phi})$ on a cut plane, one arrow per grid point,
with a scale fixed so no instant of a period overshoots. Both follow the
plotter's ink for their colour ramp, so `gfem.plot.theme("light")` or
`gfem.plot.theme("dark")` on the plotter is the whole style; nothing global
changes. `loop` takes the scene actors and `save` writes one period, a GIF or,
with another suffix, a movie.

```python
import pyvista as pv

plotter = pv.Plotter(
    off_screen=True, window_size=(480, 320), theme=gfem.plot.theme("dark")
)
ez = gfem.plot.field3d(e, plotter=plotter, z=0.5e-3, component="z")
arrows3d = gfem.plot.arrows3d(e, plotter=plotter, z=0.5e-3)
scene = gfem.plot.loop(ez, arrows3d, frames=8)
scene.save("scene.gif")
```

Frame 0 is the still scene and the loop leaves the plotter on it. A movie needs
ffmpeg, as for the MP4 above; a closed plotter raises `RuntimeError`.

## Export a scene

One HTML file, with the viewer inside, opens offline in a browser:

```python
plotter.trame.export_html("scene.html")
```

A light and a dark version are two plotters, one per theme.

## Limits

- Planes and lines parallel to the axes only. For an oblique cut build the
  points and call `Field.at`.
- 3D scenes draw on a PyVista plotter and show a cut plane or the outer
  surface, not a volume.
- A traced value (under `jax.jit` or `jax.grad`) cannot be sampled: a figure
  needs numbers.

## Next

- {doc}`save-and-export` for ParaView and PyVista, {doc}`solve-a-device` for
  the line.
- {py:obj}`gfem.sample`, {py:obj}`gfem.FieldSample` and the {py:mod}`gfem.plot`
  functions in the API reference.
