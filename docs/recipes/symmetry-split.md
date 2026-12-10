# Split symmetry planes

A fixed wall (`"PEC"` or `"PMC"`) on a {term}`symmetry plane` keeps one parity
of the drive ({doc}`cross-sections`). Declare
`symmetry_planes=gfem.SymmetryPlane("y", "both")` in {py:obj}`gfem.Model`
instead and the device is split: the drive may break the symmetry, and every
output is the full device's. gfem solves each parity sector on the cut mesh and
adds them.

## Cost and scope

With $m$ split planes there are $2^m$ solves, each on $1/2^m$ of the volume.
Only {py:obj}`gfem.Driven` takes a split plane, in 3D and 2D, uniform and
adaptive. {py:obj}`gfem.Eigenmode` and {py:obj}`gfem.PortMode` refuse it.

Sources are dipoles, {py:obj}`gfem.LineCurrent` and
{py:obj}`gfem.SurfaceCurrent`, each projected on the sectors. An incident
field or a {py:obj}`gfem.PolarizationSource` is refused.

The results are S, the port waves, `emitted_power`, `port_modes` and
`offsets`. The fields are not kept: `keep_fields` is refused on a split model.
Some split solves refuse traced inputs under {py:obj}`jax.grad`; the error says
which.

## Ports

A wave port or a lumped port that a split plane cuts is solved per sector, and
{py:obj}`gfem.PortModeResult` (``walls``) gives the wall of each plane that cuts it.

A port the plane does not cut has a mirror copy on the other side. gfem adds
it as an *image port*, named `"<port>~<axes>"`: `"out~x"` for a port `out`
mirrored by $x$, `"out~xz"` by $x$ and $z$. S has a row and column for it,
each copy carries 1 W on its own face, and `excite` accepts the name.
{py:obj}`gfem.NetworkParameters.renamed` renames it:

```python
s = result.s.renamed({"out~x": "out_m"})
```

A port you name like an image is refused. So is an image of a port with
`kept_modes`. In 2D the image keeps the port's $+z$ arrow, for $E_z$ and $H_z$
alike.

## Agreement with the full device

Split and full models agree to $10^{-15}$ to $4 \times 10^{-14}$ at a relative
tolerance of $10^{-8}$, on a plate with a dipole, on wave and lumped ports cut
by one and two planes, on a T splitter with images, and on a 2D slab
({doc}`../verification`).
