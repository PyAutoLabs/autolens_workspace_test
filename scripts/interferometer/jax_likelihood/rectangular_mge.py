"""
Func Grad: Interferometer Rectangular Source + MGE Lens Bulge
==============================================================

This script tests if JAX can successfully compute the gradient of the log likelihood
of an `Interferometer` dataset with a model which uses an MGE lens bulge and
rectangular pixelization source.

Mirrors `imaging/rectangular_mge.py` but uses interferometer dataset loading and
`AnalysisInterferometer`. No apply_over_sampling — interferometer does not oversample.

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
from autolens import conf

"""
__Mask__

We define the 'real_space_mask' which defines the grid the image the strong lens is
evaluated using.
"""
mask_radius = 3.0

real_space_mask = al.Mask2D.circular(
    shape_native=(128, 128),
    pixel_scales=0.2,
    radius=mask_radius,
)

"""
__Dataset__

Load the interferometer dataset from .fits files.
"""
dataset_name = "simple"
dataset_path = path.join("dataset", "interferometer", dataset_name)

"""
__Dataset Auto-Simulation__

If the dataset does not already exist on your system, it will be created by running
the corresponding simulator script.
"""
al.util.dataset.simulate_if_needed(
    dataset_path, simulator="scripts/interferometer/simulator/simple.py"
)

dataset = al.Interferometer.from_fits(
    data_path=path.join(dataset_path, "data.fits"),
    noise_map_path=path.join(dataset_path, "noise_map.fits"),
    uv_wavelengths_path=path.join(dataset_path, "uv_wavelengths.fits"),
    real_space_mask=real_space_mask,
    transformer_class=al.TransformerDFT,
)

print(f"Total Visiblities: {dataset.uv_wavelengths.shape[0]}")

"""
__Over Sampling__

Interferometer does not observe galaxies in a way where over sampling is necessary,
therefore all interferometer calculations are performed without over sampling.
"""

"""
__Mesh Shape__

The `mesh_shape` parameter defines number of pixels used by the rectangular mesh to
reconstruct the source, set below to 28 x 28.

The `mesh_shape` must be fixed before modeling and cannot be a free parameter of
the model.
"""
mesh_pixels_yx = 26
mesh_shape = (mesh_pixels_yx, mesh_pixels_yx)

# Use a Sersic image as adapt data (same as interferometer/rectangular.py) to avoid
# negative values in the dirty image causing NaN in pixel signal computation.
bulge_adapt = al.lp.Sersic()
adapt_image = bulge_adapt.image_2d_from(grid=dataset.grid)

galaxy_image_name_dict = {
    "('galaxies', 'lens')": adapt_image,
    "('galaxies', 'source')": adapt_image,
}

adapt_images = al.AdaptImages(
    galaxy_name_image_dict=galaxy_image_name_dict,
)

"""
__Model__

We compose our model using `Model` objects, which represent the galaxies we fit to
our data. In this example we fit a model where:

 - The lens galaxy has an MGE bulge and `Isothermal` mass; the `ExternalShear` is an `al.MassField`
   in `fields=`.
 - The source galaxy has a rectangular pixelization.
"""
# Lens:

bulge = al.model_util.mge_model_from(
    mask_radius=mask_radius,
    total_gaussians=30,
    gaussian_per_basis=2,
    centre_prior_is_uniform=True,
)

mass = af.Model(al.mp.Isothermal)

shear = af.Model(al.mp.ExternalShear)

lens = af.Model(al.Galaxy, redshift=0.5, bulge=bulge, mass=mass)

# Uniform priors centred on the values used by `scripts/interferometer/simulator/simple.py`: an
# `Isothermal` with an axis ratio of 0.9 at 45 degrees and an Einstein radius of 1.6, plus an
# external shear of (0.05, 0.05). The old `ell_comps_0` was pinned to an axis ratio of 0.8 and
# the shear priors had median 0.001 against a truth of 0.05 — a lens far enough from the data
# that the mass-sensitivity assertion below (then +5%) no longer cleared its floor.
mass_ell_comps = al.convert.ell_comps_from(axis_ratio=0.9, angle=45.0)

mass = af.Model(al.mp.Isothermal)

mass.centre.centre_0 = af.UniformPrior(lower_limit=-0.1, upper_limit=0.1)
mass.centre.centre_1 = af.UniformPrior(lower_limit=-0.1, upper_limit=0.1)
mass.einstein_radius = af.UniformPrior(lower_limit=1.5, upper_limit=1.7)
mass.ell_comps.ell_comps_0 = af.UniformPrior(
    lower_limit=mass_ell_comps[0] - 0.05, upper_limit=mass_ell_comps[0] + 0.05
)
mass.ell_comps.ell_comps_1 = af.UniformPrior(
    lower_limit=mass_ell_comps[1] - 0.05, upper_limit=mass_ell_comps[1] + 0.05
)

shear = af.Model(al.mp.ExternalShear)
shear.gamma_1 = af.UniformPrior(lower_limit=0.04, upper_limit=0.06)
shear.gamma_2 = af.UniformPrior(lower_limit=0.04, upper_limit=0.06)

lens = af.Model(
    al.Galaxy,
    redshift=0.5,
    bulge=bulge,
    mass=mass,
)

# Source:

mesh = al.mesh.RectangularRTUAdaptImage(shape=mesh_shape)

regularization = al.reg.Constant()

pixelization = al.Pixelization(mesh=mesh, regularization=regularization)

source = af.Model(al.Galaxy, redshift=1.0, pixelization=pixelization)

# Overall Lens Model:

# External Shear: a property of the system, not of the lens galaxy, so it is held in an
# `al.MassField` (a container like a galaxy, carrying no light) in its own `fields=` slot.
field = af.Model(al.MassField, redshift=0.5, shear=shear)

model = af.Collection(
    galaxies=af.Collection(lens=lens, source=source),
    fields=field,
)

"""
The `info` attribute shows the model in a readable format.
"""
print(model.info)

"""
__Analysis__

The `AnalysisInterferometer` object defines the `log_likelihood_function` which will
be used to determine if JAX can compute its gradient.
"""
analysis = al.AnalysisInterferometer(
    dataset=dataset,
    raise_inversion_positions_likelihood_exception=False,
    settings=al.Settings(
        use_border_relocator=True,
        use_positive_only_solver=True,
        use_mixed_precision=True,
    ),
    adapt_images=adapt_images,
    use_jax=True,
)

"""
The analysis and `log_likelihood_function` are internally wrapped into a `Fitness`
class in **PyAutoFit**, which pairs the model with likelihood.
"""
from autofit.non_linear.fitness import Fitness
import time

batch_size = 6

fitness = Fitness(
    model=model,
    analysis=analysis,
    fom_is_log_likelihood=True,
    resample_figure_of_merit=-1.0e99,
)

parameters = np.zeros((batch_size, model.total_free_parameters))

for i in range(batch_size):
    parameters[i, :] = model.physical_values_from_prior_medians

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

np.testing.assert_allclose(
    np.array(result),
    -3149.84911124,  # re-pinned 2026-11-09: +0.5*ln(1e8) per intrinsic-regularized mapper, pseudo-determinant log det H (PyAutoArray#682)
    rtol=1e-4,
    err_msg="interferometer/rectangular_mge: JAX vmap likelihood mismatch",
)


"""
__Mass Sensitivity__

The literal above is evaluated at the model's prior medians, where a +5% change of
every lens mass parameter moves this likelihood by less than the literal's rtol
(audit 2026-08-06, autolens_workspace_test#253) — the literal alone would pass a
source-plane mass regression. This block pins mass sensitivity directly; the floor
was the audit-measured +5% response divided by five (margin for platform drift).

After PyAutoArray#756 (adaptive rectangular meshes zero the true guard ring) the +5%
response fell to 0.019, under the 0.02 floor, so the perturbation is now +10%
(measured response 0.030 on 2026-12-21) with the floor kept at 0.02.
"""
mass_indices = [
    i
    for i, name in enumerate(model.model_component_and_parameter_names)
    if ".mass." in name
    and "centre" not in name
    and "ell_comps" not in name
    and "redshift" not in name
]
assert (
    mass_indices
), "interferometer/rectangular_mge: no mass parameters found for sensitivity check"

parameters_perturbed = np.array(model.physical_values_from_prior_medians)
for i in mass_indices:
    parameters_perturbed[i] *= 1.10

ll_median = float(np.asarray(result).ravel()[0])
ll_perturbed = float(
    np.asarray(fitness._vmap(jnp.array(parameters_perturbed[None, :]))).ravel()[0]
)
assert abs(ll_perturbed - ll_median) > 0.02, (
    f"interferometer/rectangular_mge: likelihood insensitive to a +10% lens-mass perturbation "
    f"(median={ll_median}, perturbed={ll_perturbed}) — source-plane mass pipeline regression?"
)
print("PASS: mass-sensitivity floor exceeded.")


"""
__Path A: jit-wrap ``analysis.fit_from``__
"""


instance = model.instance_from_prior_medians()

analysis_np = al.AnalysisInterferometer(
    dataset=dataset,
    raise_inversion_positions_likelihood_exception=False,
    settings=al.Settings(
        use_border_relocator=True,
        use_positive_only_solver=True,
        use_mixed_precision=True,
    ),
    adapt_images=adapt_images,
    use_jax=False,
)
fit_np = analysis_np.fit_from(instance=instance)
print("NumPy fit.log_likelihood:", float(fit_np.log_likelihood))

analysis_jit = al.AnalysisInterferometer(
    dataset=dataset,
    raise_inversion_positions_likelihood_exception=False,
    settings=al.Settings(
        use_border_relocator=True,
        use_positive_only_solver=True,
        use_mixed_precision=True,
    ),
    adapt_images=adapt_images,
    use_jax=True,
)
fit_jit_fn = jax.jit(analysis_jit.fit_from)
fit = fit_jit_fn(instance)

print("JIT fit.log_likelihood:", fit.log_likelihood)
assert isinstance(
    fit.log_likelihood, jnp.ndarray
), f"expected jax.Array, got {type(fit.log_likelihood)}"
np.testing.assert_allclose(
    float(fit.log_likelihood), float(fit_np.log_likelihood), rtol=1e-4
)
print("PASS: jit(fit_from) round-trip matches NumPy scalar.")


"""
__Path B: TransformerNUFFT cross-check__

Re-run the same vmap likelihood with the JAX-native nufftax-backed
TransformerNUFFT. Should match the TransformerDFT result because nufftax
agrees with the analytic DFT to ~1e-13 across the stress-tested
configurations. This proves the slow direct-DFT and fast NUFFT paths
produce the same end-to-end likelihood.
"""
dataset_nufft = al.Interferometer.from_fits(
    data_path=path.join(dataset_path, "data.fits"),
    noise_map_path=path.join(dataset_path, "noise_map.fits"),
    uv_wavelengths_path=path.join(dataset_path, "uv_wavelengths.fits"),
    real_space_mask=real_space_mask,
    transformer_class=al.TransformerNUFFT,
)

analysis_nufft = al.AnalysisInterferometer(
    dataset=dataset_nufft,
    adapt_images=adapt_images,
    raise_inversion_positions_likelihood_exception=False,
)

fitness_nufft = Fitness(
    model=model,
    analysis=analysis_nufft,
    fom_is_log_likelihood=True,
    resample_figure_of_merit=-1.0e99,
)

# Clear JAX caches and shrink the cross-check to a single batch row to keep
# the second JIT compile within memory (this script's Path A uses
# batch_size=6, which together with a second compiled vmap can OOM the
# default 16 GB box).
import gc

gc.collect()
jax.clear_caches()
parameters_nufft = parameters[:1]

result_nufft = fitness_nufft._vmap(parameters_nufft)
print()
print("TransformerNUFFT vmap result:", result_nufft)

np.testing.assert_allclose(
    np.array(result_nufft),
    -3149.84911124,  # re-pinned 2026-11-09: +0.5*ln(1e8) per intrinsic-regularized mapper, pseudo-determinant log det H (PyAutoArray#682)
    rtol=1e-4,
    err_msg="interferometer/rectangular_mge: TransformerNUFFT vmap likelihood disagrees with TransformerDFT",
)
print("PASS: TransformerNUFFT cross-check matches TransformerDFT.")
