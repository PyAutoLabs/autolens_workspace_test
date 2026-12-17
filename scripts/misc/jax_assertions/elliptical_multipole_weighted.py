"""
Jax Assertions: Elliptical Multipole (Weighted Solver)
======================================================

Checks the weighted Fourier series solver of `al.mp.PowerLawMultipoleElliptical` (`method="weighted"`)
under JAX, for m = 1, 3 and 4:

- `jax.jit` and `jax.vmap` over the axis ratio, slope, Einstein radius and components agree with
  NumPy;
- the parameter Jacobians agree with those of the ordinary solver and with central finite differences,
  including at zero amplitude and at and next to slope 2;
- the spatial derivatives of the potential and deflections satisfy the Poisson equation at slope 2.

__Env__

JAX must be enabled, with 64-bit precision.

ENV: jax
"""

import numpy as np
import jax
import jax.numpy as jnp
from autogalaxy.profiles.mass.total.elliptical_multipole_util import (
    OrdinaryFourierMultipole,
    WeightedFourierMultipole,
)


def main():
    assert jax.config.x64_enabled, "Set JAX_ENABLE_X64=True."
    weighted = WeightedFourierMultipole(96, 2048)
    ordinary = OrdinaryFourierMultipole(96, 2048)
    batch = np.array(
        [
            [0.3, 1.5, 1.2, -0.013, 0.019],
            [0.3, 2 - 1e-8, 1.2, -0.013, 0.019],
            [0.3, 2.0, 1.2, -0.013, 0.019],
            [0.3, 2 + 1e-8, 1.2, -0.013, 0.019],
            [0.7, 2.0, 1.1, 0.0, 0.0],
            [1.0, 2.5, 1.0, 0.01, -0.02],
        ]
    )
    for m in (1, 3, 4):

        def field(p, backend, xp):
            return xp.stack(
                backend._fields(
                    xp.asarray([0.03, 0.9, -7.0]),
                    xp.asarray([0.08, -0.4, 6.0]),
                    m=m,
                    q=p[0],
                    gamma=p[1],
                    theta_E=p[2],
                    a_sin=p[3],
                    a_cos=p[4],
                    xp=xp,
                )
            )

        values = jax.jit(jax.vmap(lambda p: field(p, weighted, jnp)))(
            jnp.asarray(batch)
        )
        jacobians = jax.jit(jax.vmap(jax.jacfwd(lambda p: field(p, weighted, jnp))))(
            jnp.asarray(batch)
        )
        references = jax.jit(jax.vmap(jax.jacfwd(lambda p: field(p, ordinary, jnp))))(
            jnp.asarray(batch)
        )
        assert isinstance(values, jax.Array)
        assert np.all(np.isfinite(jacobians))
        np.testing.assert_allclose(
            values, [field(p, weighted, np) for p in batch], atol=2e-11, rtol=2e-9
        )
        np.testing.assert_allclose(jacobians, references, atol=2e-8, rtol=2e-6)
        for index, p in enumerate(batch[:-1]):
            for i in range(p.size):
                step = np.eye(p.size)[i] * 1e-5
                fd = (
                    field(p + step, weighted, np) - field(p - step, weighted, np)
                ) / 2e-5
                np.testing.assert_allclose(
                    jacobians[index, ..., i], fd, atol=2e-8, rtol=2e-5
                )
        pars = dict(m=m, q=0.3, gamma=2.0, theta_E=1.2, a_sin=-0.013, a_cos=0.019)

        def spatial(v):
            return jnp.stack(weighted._fields(v[0], v[1], xp=jnp, **pars))

        point = jnp.asarray([0.7, -0.4])
        fields = spatial(point)
        derivatives = jax.jit(jax.jacfwd(spatial))(point)
        np.testing.assert_allclose(derivatives[0], fields[1:], atol=2e-11)
        np.testing.assert_allclose(derivatives[1, 1], derivatives[2, 0], atol=2e-11)
        kappa = weighted.convergence(point[0], point[1], xp=jnp, **pars)
        np.testing.assert_allclose(
            derivatives[1, 0] + derivatives[2, 1], 2 * kappa, atol=2e-10
        )
        print(
            f"PASS: weighted m={m}, jit/vmap, zero amplitude, slope 2 and parameter gradients"
        )


if __name__ == "__main__":
    main()
