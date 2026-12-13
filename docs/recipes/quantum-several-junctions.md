# Several junctions and mode order

Give {py:obj}`gfem.quantum.dressed_modes` several junctions, and keep the
right mode at each index when a solve's order changes. It continues
{doc}`quantum-metrics`, whose `problem` it uses, on a model with two junctions, `jj1` and `jj2`, of inductances `L_J1` and `L_J2`.

## Several junctions

Give `participation` one column per junction and `inductance` one value per
column. Row `m` is mode `m`, column `j` is junction `j`, each column
`modes.participation[port]` as it is:

```python
junctions = ("jj1", "jj2")
modes = gfem.solve(model, gfem.Eigenmode(target=5e9, n_modes=3))
P = jnp.stack(
    [modes.participation[j] for j in junctions], axis=1
)  # (n_modes, n_junctions)
dressed = gfem.quantum.dressed_modes(modes.omega, P, inductance=jnp.array([L_J1, L_J2]))
```

The signs of one mode's entries, relative to each other, are physical (the
diagonalization sees them, the first-order forms do not); flipping a whole
row or a whole column changes nothing, so a port's orientation does not
matter. An entry may be zero for a mode that does not touch that junction. A
square matrix passed transposed cannot be detected.

## Pick the modes by what they are

The solve returns modes by distance to `target`, so an index reads another
mode once a design moves one past another, with no error. Order them by what
they are before `dressed_modes`, under `stop_gradient` (the order is integers,
so the gradient through the reordered values is exact, under `jax.grad` and
`jax.jit`):

```python
def qubit_first(modes):
    """The modes with the largest junction participation, the qubit, first."""
    share = modes.participation["jj"]
    order = jnp.argsort(-jnp.abs(jax.lax.stop_gradient(share)))
    return modes.omega[order], share[order]


omega, share = qubit_first(gfem.solve(model, problem))
dressed = gfem.quantum.dressed_modes(omega, share, inductance=L_J)
alpha = dressed.anharmonicity[0]  # the qubit's, whatever the solve's order
```

- With several junctions, each junction's mode is
  `jnp.argmax(jnp.abs(jax.lax.stop_gradient(P)), axis=0)`.
- The identity is undefined only where two modes trade it; there they have
  hybridized and {py:obj}`gfem.ModeLabelError` is raised.
- With two modes, `dispersive_shift[0, 1]` does not depend on the order;
  `omega`, `lamb_shift`, `anharmonicity` and any index with three modes or more
  do.
- For a mode set the physics fixes, take a low `target`: modes come in
  ascending frequency when all lie above it, and a `target` at most half the
  highest found frequency gives the `n_modes` lowest modes.

## When it refuses

- A mode whose participation is zero at every junction raises `ValueError`;
  leave it out. A zero entry beside a nonzero one is allowed in the value, but
  a derivative with respect to `participation` while it holds an exact zero
  raises {py:obj}`gfem.NonDifferentiableError`: differentiate with respect to
  the other inputs, or leave the junction out.
- The sum of `|participation|` over the junctions of a mode is at most 1: a
  larger sum raises `ValueError` (is a port given twice?).
- `inductance` must have one value per column of `participation`; a scalar
  with a matrix raises `ValueError`.

## Limits

- `Eigenmode.target` chooses which modes the solve returns and in what order.
  The modes do not depend on it, and it is not a gradient input: build the
  problem from a number outside the differentiated function. To keep a moving
  qubit in the window, rebuild the problem between optimizer steps, for example
  at the last step's qubit frequency.
- For a lossy mode the signs are those of the real part of the port voltages:
  meaningful for `Q` much larger than 1.
- The conditions of {doc}`quantum-metrics` and {doc}`eigenmode-gradient` apply.
