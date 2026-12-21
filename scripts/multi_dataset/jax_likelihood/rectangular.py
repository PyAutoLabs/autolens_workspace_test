"""
Func Grad: Multi-Wavelength Rectangular Pixelization
====================================================
Tests that JAX can compute batched log-likelihoods and jit-wrap the
multi-wavelength ``FactorGraphModel`` for a rectangular-pixelization
source across both g and r bands.

Uses **option B** — per-band source ``regularization.inner_coefficient``
priors via ``model.copy()`` + ``af.GaussianPrior`` on each ``AnalysisFactor``.
This is the pixelized analogue of "per-band source shape": each band gets
its own regularization strength. The lens mass, shear, and mesh parameters
remain shared.

Path A uses ``jax.jit`` on a parameter-vector entry point that mirrors
``fitness._vmap`` (``instance_from_vector`` → ``log_likelihood_function``),
because ``FactorGraphModel`` has no ``fit_from`` method and its global
instance carries a ``FactorGraphModel`` reference that JAX cannot flatten.

Path A asserts ``vmap == JIT round-trip`` (both through
``FactorGraphModel.log_likelihood_function``) rather than NumPy-vs-JAX
parity. For pixelized sources, ``analysis.log_likelihood_function`` under
``use_jax=True`` takes a different numerical path than under
``use_jax=False`` (the JAX path matches ``fit.log_likelihood`` only when
routed through ``fit_from``, which ``FactorGraphModel`` does not expose).
Parametric-only scripts in this folder (``lp.py``, ``mge_group.py``)
assert full NumPy/JAX parity.

__Env__

Test-harness configuration (PyAutoHands docs/env_profile_redesign.md §10).
JAX likelihood functions test JIT compilation; need JAX enabled and full-
size datasets.

ENV: jax full_datasets
"""

import numpy as np
import jax
import jax.numpy as jnp
from os import path
import autofit as af
import autolens as al

waveband_list = ["g", "r"]
pixel_scales = 0.2
mask_radius = 3.0

dataset_path = path.join("dataset", "multi_dataset", "lens_sersic")

"""
__Dataset Auto-Simulation__
"""
al.util.dataset.simulate_if_needed(
    dataset_path, simulator="scripts/multi_dataset/simulator.py"
)

dataset_list = [
    al.Imaging.from_fits(
        data_path=path.join(dataset_path, f"{band}_data.fits"),
        psf_path=path.join(dataset_path, f"{band}_psf.fits"),
        noise_map_path=path.join(dataset_path, f"{band}_noise_map.fits"),
        pixel_scales=pixel_scales,
    )
    for band in waveband_list
]

mask_list = [
    al.Mask2D.circular(
        shape_native=dataset.shape_native,
        pixel_scales=dataset.pixel_scales,
        radius=mask_radius,
    )
    for dataset in dataset_list
]

dataset_list = [
    dataset.apply_mask(mask=mask) for dataset, mask in zip(dataset_list, mask_list)
]

dataset_list = [
    dataset.apply_over_sampling(over_sample_size_lp=2, over_sample_size_pixelization=1)
    for dataset in dataset_list
]

"""
__Mesh & Adapt Images (per band)__
"""
mesh_pixels_yx = 26
mesh_shape = (mesh_pixels_yx, mesh_pixels_yx)

adapt_images_list = [
    al.AdaptImages(
        galaxy_name_image_dict={
            "('galaxies', 'lens')": dataset.data,
            "('galaxies', 'source')": dataset.data,
        }
    )
    for dataset in dataset_list
]

"""
__Model__

Tight priors pinned to the simulator's mass params (centre=(0,0),
einstein_radius=1.6, axis_ratio=0.9 / angle=45° → ell_comps≈(0, 0.0526),
shear=(0.05, 0.05)) so the pixelized inversion gets a physically sensible
ray-tracing at prior medians.
"""
mass = af.Model(al.mp.Isothermal)
mass.centre.centre_0 = af.UniformPrior(lower_limit=-0.05, upper_limit=0.05)
mass.centre.centre_1 = af.UniformPrior(lower_limit=-0.05, upper_limit=0.05)
mass.einstein_radius = af.UniformPrior(lower_limit=1.55, upper_limit=1.65)
mass.ell_comps.ell_comps_0 = af.UniformPrior(lower_limit=-0.01, upper_limit=0.01)
mass.ell_comps.ell_comps_1 = af.UniformPrior(lower_limit=0.045, upper_limit=0.060)

shear = af.Model(al.mp.ExternalShear)
shear.gamma_1 = af.UniformPrior(lower_limit=0.04, upper_limit=0.06)
shear.gamma_2 = af.UniformPrior(lower_limit=0.04, upper_limit=0.06)

lens = af.Model(al.Galaxy, redshift=0.5, mass=mass)

pixelization = af.Model(
    al.Pixelization,
    mesh=al.mesh.RectangularBilinearAdaptImage(shape=mesh_shape, weight_power=1.0),
    regularization=al.reg.Adapt,
)

source = af.Model(al.Galaxy, redshift=1.0, pixelization=pixelization)

# External Shear: a property of the system, not of the lens galaxy, so it is held in an
# `al.MassField` (a container like a galaxy, carrying no light) in its own `fields=` slot.
field = af.Model(al.MassField, redshift=0.5, shear=shear)

model = af.Collection(
    galaxies=af.Collection(lens=lens, source=source),
    fields=field,
)

print(model.info)

"""
__Per-band models (option B)__

Each band gets its own ``model.copy()`` with an independent prior on the
source regularization ``inner_coefficient``. This is the pixelized analogue
of "per-band source shape": each band picks its own regularization strength.
"""
model_per_band_list = []
for _ in waveband_list:
    model_analysis = model.copy()
    model_analysis.galaxies.source.pixelization.regularization.inner_coefficient = (
        af.GaussianPrior(mean=1.0, sigma=0.5)
    )
    model_per_band_list.append(model_analysis)

"""
__FactorGraphModel (vmap path)__
"""
analysis_list = [
    al.AnalysisImaging(
        dataset=dataset,
        adapt_images=adapt_images,
        raise_inversion_positions_likelihood_exception=False,
        settings=al.Settings(use_border_relocator=True),
    )
    for dataset, adapt_images in zip(dataset_list, adapt_images_list)
]

analysis_factor_list = [
    af.AnalysisFactor(prior_model=m, analysis=analysis)
    for m, analysis in zip(model_per_band_list, analysis_list)
]

factor_graph = af.FactorGraphModel(*analysis_factor_list, use_jax=True)

print(factor_graph.global_prior_model.info)

from autofit.non_linear.fitness import Fitness
import time

batch_size = 3

fitness = Fitness(
    model=factor_graph.global_prior_model,
    analysis=factor_graph,
    fom_is_log_likelihood=True,
    resample_figure_of_merit=-1.0e99,
)

parameters = np.zeros(
    (batch_size, factor_graph.global_prior_model.total_free_parameters)
)
for i in range(batch_size):
    parameters[i, :] = (
        factor_graph.global_prior_model.physical_values_from_prior_medians
    )
parameters = jnp.array(parameters)

start = time.time()
print()
print(fitness._vmap(parameters))
print("JAX Time To VMAP + JIT Function", time.time() - start)

start = time.time()
print()
result = fitness._vmap(parameters)
print(result)
print("JAX Time Taken using VMAP:", time.time() - start)
print("JAX Time Taken per Likelihood:", (time.time() - start) / batch_size)

# The absolute pin is a GROSS-change guard only (order-of-magnitude / sign / NaN),
# hence `rtol=1e-2`: a pixelized inversion's log-likelihood drifts by a small,
# JAX-version-dependent amount (measured ~2.6e-4 rel here between jax 0.9.2 and
# 0.10.2; the sibling MGE script drifts ~1.8e-3) because the NNLS solve and the
# linear-algebra reduction order change across JAX releases. That is convergence
# jitter, not a correctness regression. The EXACT, JAX-version-robust check is the
# vmap == jit round-trip asserted below.
# re-pinned 2026-12-21 after PyAutoArray#756 (adaptive rectangular meshes zero the true guard ring); was 2001.762173
EXPECTED_VMAP_LOG_LIKELIHOOD = 2749.818228

np.testing.assert_allclose(
    np.array(result),
    EXPECTED_VMAP_LOG_LIKELIHOOD,
    rtol=1e-2,
    err_msg="multi_dataset/rectangular: JAX vmap likelihood gross mismatch",
)


"""
__Path A: jit-wrap parameter-vector entry point__
"""


@jax.jit
def log_l_jit_fn(parameters):
    instance = factor_graph.global_prior_model.instance_from_vector(
        vector=parameters, xp=jnp
    )
    return factor_graph.log_likelihood_function(instance)


params_jit = jnp.array(
    factor_graph.global_prior_model.physical_values_from_prior_medians
)
log_l_jit = log_l_jit_fn(params_jit)

print("JIT log_likelihood_function:", log_l_jit)
assert isinstance(log_l_jit, jnp.ndarray), f"expected jax.Array, got {type(log_l_jit)}"
# The real check: jit == vmap (same computation, two transforms) — exact to 1e-4
# on any JAX version. Compare against the vmap result, not the absolute golden,
# so this stays green across JAX releases (cf. multi_dataset/rectangular_mge.py).
np.testing.assert_allclose(float(log_l_jit), float(result[0]), rtol=1e-4)
print("PASS: jit(log_likelihood_function) round-trip matches vmap scalar.")
