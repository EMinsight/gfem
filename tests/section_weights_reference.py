"""The NGSolve reference of the optical shift's weights per section triangle.

An independent integration of a mode's DOF vector on the section's own mesh,
for the tests of the weights formed in JAX from the mode's quadrature columns.
"""

import ngsolve as ngs
import numpy as np
import scipy.constants

C_EPS0 = scipy.constants.c * scipy.constants.epsilon_0


def section_weights(space, coefficients):
    """The NGSolve reference: ``(c eps0 / 4) 2 n0_t int_t |E|^2 dA`` per triangle."""
    gf = ngs.GridFunction(space.space)
    gf.vec.FV().NumPy()[:] = coefficients
    et, en = gf.components
    density = ngs.Norm(et) ** 2 + ngs.Norm(en) ** 2
    energy = ngs.Integrate(
        density, space.mesh, order=2 * space.order, element_wise=True
    )
    section = space.section
    energy = np.asarray(energy).real * section.scale**2
    n0 = np.sqrt(np.asarray(section.eps_nn).real)
    return C_EPS0 / 4 * 2 * n0 * energy


def section_tensor_weights(space, coefficients):
    """The NGSolve reference: the real symmetric tensor weight, global frame."""
    gf = ngs.GridFunction(space.space)
    gf.vec.FV().NumPy()[:] = coefficients
    et, en = gf.components
    local = [et[0], et[1], en]
    section = space.section
    w = np.empty((len(section.triangles), 3, 3))
    for i in range(3):
        for j in range(i, 3):
            product = ngs.Integrate(
                local[i] * ngs.Conj(local[j]),
                space.mesh,
                order=2 * space.order,
                element_wise=True,
            )
            w[:, i, j] = w[:, j, i] = np.asarray(product).real
    w *= C_EPS0 / 4 * section.scale**2
    frame = np.asarray(section.frame, float)
    w = np.einsum("ai,tab,bj->tij", frame, w, frame)
    return (w + np.swapaxes(w, 1, 2)) / 2
