# Far fields over a stack

A model whose {py:obj}`gfem.Background` is a stack (a glass
half-space, a film on glass, a film over a PEC ground declared with
`Background(ground=...)`) radiates into two half-spaces. {py:func}`gfem.far_field`
reads each direction in the one it points into: the top layer for
$\hat r_z \ge 0$, the bottom one below, each with its own $k$ and $\eta$. Set
up the model, the solve and the call as in {doc}`far-field`.

The phase stays referred to the model origin wherever it lies in the stack.
The pattern is that of the sources with the stack's reflected and transmitted
waves, with no image added. Horizontal directions read zero, since what
travels along the layers is guided or lateral power, not a space wave. Each
half-space's far-field layer must be one of the stack's layers.

## What changes in the outputs

- `impedance` is an array of the direction grid's shape: $\eta$ of the
  half-space each direction points into, the same everywhere on a homogeneous
  background. `intensity` is $|\mathbf{F}|^2/(2\eta)$ with it.
- `rcs` is power-based: $\sigma = 4\pi U/I_\text{inc}$ with
  $I_\text{inc} = |E_0|^2/(2\eta_\text{in})$ and $\eta_\text{in}$ of the layer
  the plane wave comes from. $\sigma/4\pi$ is then the differential scattering
  cross section in both half-spaces, and where the stack guides nothing its
  integral over the sphere is the scattering cross section of
  {py:func}`gfem.cross_sections`.
- `radiated_power` counts every channel out of the side, guided waves
  included. The power carried to space is $P_\text{sp} = \oint U\,d\Omega$
  over both half-spaces. Hence $\oint D\,d\Omega = 4\pi P_\text{sp}/P_\text{rad}$:
  $4\pi$ over a ground plane or a lossless half-space (no bound wave), below
  $4\pi$ over a slab or a grounded stack that guides one. The surface-wave
  efficiency of a printed antenna is $P_\text{sp}/P_\text{rad}$.
- `gain` and `realized_gain` follow from $U$, so guided power never appears in
  a pattern; `radiation_efficiency` counts it as radiated.
- The optical theorem does not hold as written over a stack: the extinction
  also involves the specular directions, so read it from
  {py:func}`gfem.cross_sections`.

## Limits

- **Each layer inside its stack layer**: a layer region that does not sit
  inside its stack layer raises a `ValueError` naming the region and the layer.
- **Lossy layers**: the finite layers may absorb; the outer half-spaces must be
  lossless, as a lossy half-space has no far field: a lossy one raises a
  `NotImplementedError` naming it. `radiated_power` then holds the stack's
  absorption too, so $\oint U\,d\Omega \le P_\text{rad}$ and the directivity
  integrates to $4\pi P_\text{sp}/P_\text{rad}$ below $4\pi$.
- **Plane heights**: `far_field` differentiates by the stack's plane heights
  (interfaces and ground) with the node hat of {doc}`frequency-thickness-gradient`,
  on one process: on a result of a distributed solve, and for the ground of a
  single-medium background, it raises a `NonDifferentiableError`.
- **A declared PEC ground only**: a PEC face without
  `Background(ground=...)`, and a wall that is not flat, mixed PEC and PMC, or
  an absorbing face, raise a `ValueError`; a flat PMC wall or a flat PEC wall
  other than the declared ground raises a `NotImplementedError`.
- **Directions above the ground**: a direction below the declared ground
  raises a `ValueError`.
