"""
Func Grad: Power Law With Elliptical Multipole
==============================================

This script tests that JAX can compute the log likelihood of an `Imaging` dataset, and its gradient, for a
lens whose mass is a `PowerLaw` with an m=4 `PowerLawMultipoleElliptical`. The ellipticity, Einstein radius
and slope are free and shared by the two profiles, and both multipole components are free. The source is a
parametric `Sersic`.

For both methods of the multipole (`ordinary` and `weighted`) it checks that `fitness._vmap` over different
parameter vectors and a `jax.jit` of `fit_from` agree with NumPy and with pinned values, and that the
gradient agrees with finite differences of the NumPy likelihood.

The dataset is simulated in the script with a fixed noise seed.

__Env__

JAX likelihood functions test JIT compilation; need JAX enabled and full-
size datasets.

ENV: jax full_datasets
"""

import numpy as np
import jax
import jax.numpy as jnp
import autofit as af
import autolens as al
from autofit.non_linear.fitness import Fitness

TRUTH = (0.019289373153222114, 0.005737602579105126)
COMMON = dict(
    centre=(0.02, -0.03),
    ell_comps=al.convert.ell_comps_from(axis_ratio=0.7, angle=25.0),
    einstein_radius=1.2,
    slope=2.15,
)


def source_galaxy():
    return al.Galaxy(
        redshift=1.0,
        bulge=al.lp.Sersic(
            centre=(0.09, 0.06),
            ell_comps=(0.04, -0.02),
            intensity=0.5,
            effective_radius=0.22,
            sersic_index=1.0,
        ),
    )


def dataset_from():
    """Seeded noise, a PSF and over-sampling exercise the imaging calculation."""
    grid = al.Grid2D.uniform(
        shape_native=(48, 48), pixel_scales=0.1, over_sample_size=2
    )
    psf = al.Convolver.from_gaussian(
        shape_native=(7, 7), sigma=0.08, pixel_scales=0.1, normalize=True
    )
    lens = al.Galaxy(
        redshift=0.5,
        mass=al.mp.PowerLaw(**COMMON),
        multipole=al.mp.PowerLawMultipoleElliptical(
            **COMMON, m=4, multipole_comps=TRUTH
        ),
    )
    tracer = al.Tracer(galaxies=[lens, source_galaxy()])
    simulator = al.SimulatorImaging(
        exposure_time=10000.0,
        psf=psf,
        background_sky_level=0.1,
        noise_seed=17,
        add_poisson_noise_to_data=True,
        use_jax=False,
    )
    dataset = simulator.via_tracer_from(tracer=tracer, grid=grid, xp=np)
    mask = al.Mask2D.circular(
        shape_native=dataset.shape_native, pixel_scales=0.1, radius=2.0
    )
    return dataset.apply_mask(mask).apply_over_sampling(over_sample_size_lp=2)


def model_from(method):
    """A `PowerLaw` and a multipole which share its centre, ell_comps, einstein_radius and slope."""
    mass = af.Model(al.mp.PowerLaw, **COMMON)
    mass.ell_comps = af.TuplePrior(
        ell_comps_0=af.UniformPrior(lower_limit=0.10, upper_limit=0.17),
        ell_comps_1=af.UniformPrior(lower_limit=0.08, upper_limit=0.15),
    )
    mass.einstein_radius = af.UniformPrior(lower_limit=1.17, upper_limit=1.23)
    mass.slope = af.UniformPrior(lower_limit=2.05, upper_limit=2.25)
    multipole = af.Model(al.mp.PowerLawMultipoleElliptical, m=4)
    multipole.method = method
    for name in ("centre", "ell_comps", "einstein_radius", "slope"):
        setattr(multipole, name, getattr(mass, name))
    multipole.multipole_comps = af.TuplePrior(
        multipole_comps_0=af.UniformPrior(lower_limit=-0.035, upper_limit=0.035),
        multipole_comps_1=af.UniformPrior(lower_limit=-0.035, upper_limit=0.035),
    )
    lens = af.Model(al.Galaxy, redshift=0.5, mass=mass, multipole=multipole)
    return af.Collection(galaxies=af.Collection(lens=lens, source=source_galaxy()))


def main(method, dataset):
    model = model_from(method=method)
    analysis_np = al.AnalysisImaging(dataset=dataset, use_jax=False)
    analysis_jax = al.AnalysisImaging(dataset=dataset, use_jax=True)
    assert analysis_jax._use_jax, "JAX was disabled by the environment."
    fitness = Fitness(
        model=model,
        analysis=analysis_jax,
        fom_is_log_likelihood=True,
        resample_figure_of_merit=-1e99,
    )
    names = model.parameter_names
    p = np.array(model.physical_values_from_prior_medians)
    for name, value in zip(("ell_comps_0", "ell_comps_1"), COMMON["ell_comps"]):
        p[names.index(name)] = value
    p[names.index("multipole_comps_0")] = 0.014829197608172494
    p[names.index("multipole_comps_1")] = 0.003477772030736224
    batch = np.stack(
        (p, p + np.array([0.0005] * len(p)), p - np.array([0.0007] * len(p)))
    )

    def reference(v):
        return analysis_np.log_likelihood_function(model.instance_from_vector(vector=v))

    expected = np.array([reference(v) for v in batch])
    # Independent absolute pin for this seeded dataset as well as backend parity.
    np.testing.assert_allclose(
        expected,
        [4939.573143418582, 4938.233385894864, 4928.9519402818305],
        atol=1e-5,
        rtol=0,
    )
    result = fitness._vmap(jnp.asarray(batch))
    assert isinstance(result, jax.Array)
    result.block_until_ready()
    np.testing.assert_allclose(result, expected, atol=1e-5, rtol=1e-9)
    instance = model.instance_from_vector(vector=p)
    fit = jax.jit(analysis_jax.fit_from)(instance)
    assert isinstance(fit.log_likelihood, jax.Array)
    np.testing.assert_allclose(fit.log_likelihood, expected[0], atol=1e-5, rtol=1e-9)
    grad = jax.jit(jax.grad(fitness.call))(jnp.asarray(p))
    finite = np.zeros_like(p)
    for i in range(len(p)):
        step = np.zeros_like(p)
        step[i] = 1e-6
        finite[i] = (reference(p + step) - reference(p - step)) / (2e-6)
    assert np.all(np.isfinite(grad))
    assert np.all(np.abs(grad) > 1e-6)
    np.testing.assert_allclose(grad, finite, rtol=2e-4, atol=2e-3)
    print(f"{method}: NumPy likelihoods:", expected.tolist())
    print(f"{method}: JAX likelihoods:", np.asarray(result).tolist())
    print(f"PASS: {method}: fitness._vmap, jit(fit_from) and likelihood gradient")


if __name__ == "__main__":
    assert jax.config.x64_enabled, "Set JAX_ENABLE_X64=True."
    dataset = dataset_from()
    for method in ("ordinary", "weighted"):
        main(method=method, dataset=dataset)
