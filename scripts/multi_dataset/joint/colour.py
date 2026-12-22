"""
Joint Inversion: Colour Regularization
======================================

One lens is observed in three bands, and its source is reconstructed in each on one mesh. `ColourDifference` draws the
three reconstructions, each divided by the flux scale of its band, towards one another. This script checks:

- JAX against NumPy, with the coefficient and flux scales as free parameters of the model;
- a coefficient of zero against the same bands without a colour regularization;
- a very large coefficient, for which the sources must be in the ratio of the flux scales;
- that the fit describes the data to within its noise at the true flux scales, and that the evidence prefers them to
  wrong ones.

    python scripts/multi_dataset/joint/colour.py

__Env__

Test-harness configuration (PyAutoHands docs/env_profile_redesign.md §10). The comparison needs JAX, and a lensed
source which the capped grids would not resolve.

ENV: jax full_datasets
"""

import numpy as np

import autofit as af
import autolens as al

import joint_util as util

TOLERANCE = 1.0e-6

BAND_LIST = ["g", "r", "i"]
FLUX_SCALES = [1.0, 1.6, 2.5]

dataset_model_list = util.dataset_model_list_from(total=3)

# A band's flux scale multiplies the data and noise, so all have the same signal-to-noise and the true colour is uniform.
dataset_list = [
    al.Imaging(
        data=dataset.data * flux_scale,
        noise_map=dataset.noise_map * flux_scale,
        psf=dataset.psf,
        over_sample_size_lp=4,
        over_sample_size_pixelization=2,
    )
    for dataset, flux_scale in zip(
        util.dataset_list_from(dataset_model_list=dataset_model_list), FLUX_SCALES
    )
]
adapt_images = util.adapt_images_from(dataset=dataset_list[0])


def model_from(colour=None, regularization=None):
    model = util.joint_model_from(
        adapt_images=adapt_images, dataset_model_list=dataset_model_list
    )

    if regularization is not None:
        for dataset in model.datasets:
            dataset.galaxies.source.pixelization.regularization = regularization

    if colour is not None:
        model.cross_regularization = af.Collection(source=colour)

    return model


def fit_from(model):
    analysis = util.joint_analysis_from(
        dataset_list, adapt_images, model, band_list=BAND_LIST
    )
    return analysis.fit_from(model.instance_from_prior_medians())


def check(name, value, expected):
    difference = util.relative_difference(value=value, expected=expected)
    print(
        f"{name}: {value:.8f} vs {expected:.8f}, relative difference {difference:.1e}"
    )
    assert difference <= TOLERANCE, name


"""
__JAX vs NumPy__

The prior medians are the true flux scales. The likelihood is compiled once and evaluated at two sets of parameters.
"""
model = model_from(
    colour=af.Model(
        al.reg.ColourDifference,
        coefficient=af.LogUniformPrior(lower_limit=1.0e-2, upper_limit=1.0e4),
        flux_scale_list=[1.0]
        + [
            af.UniformPrior(lower_limit=0.5 * value, upper_limit=1.5 * value)
            for value in FLUX_SCALES[1:]
        ],
    )
)

func, vector = util.jitted_log_likelihood_from(
    analysis=util.joint_analysis_from(
        dataset_list, adapt_images, model, use_jax=True, band_list=BAND_LIST
    ),
    model=model,
)
analysis = util.joint_analysis_from(
    dataset_list, adapt_images, model, band_list=BAND_LIST
)

for factor in (1.0, 1.02):
    check(
        f"JAX vs NumPy, parameters x {factor}",
        float(func(vector * factor)),
        float(
            analysis.log_likelihood_function(
                model.instance_from_vector(vector=np.asarray(vector) * factor)
            )
        ),
    )

"""
__Zero Coefficient__

The bands are then independent. The regularization has a zeroth-order term, because without one the prior on the
relative brightness of the bands, and so the evidence, is not defined for a coefficient of zero.
"""
zeroth = al.reg.ConstantZeroth(coefficient_neighbor=1.0, coefficient_zeroth=0.1)

coupled = fit_from(
    model_from(al.reg.ColourDifference(0.0, FLUX_SCALES), regularization=zeroth)
)
independent = fit_from(model_from(regularization=zeroth))

assert [route.name for route in coupled.solve_plan.route_list] == ["coupled_dense"]
assert {route.name for route in independent.solve_plan.route_list} == {"independent"}

check("Zero coefficient vs no colour", coupled.log_evidence, independent.log_evidence)

"""
__Large Coefficient__
"""
source_dict = fit_from(
    model_from(al.reg.ColourDifference(1.0e10, FLUX_SCALES))
).source_reconstruction_dict

for band, flux_scale in zip(BAND_LIST, FLUX_SCALES):
    difference = np.max(np.abs(source_dict[band] / flux_scale - source_dict["g"]))
    assert difference <= TOLERANCE * np.max(source_dict["g"]), band

"""
__True Flux Scales__
"""
fit = fit_from(model_from(al.reg.ColourDifference(5.0, FLUX_SCALES)))

for band, dataset_fit in zip(BAND_LIST, fit.fit_list):
    reduced_chi_squared = dataset_fit.chi_squared / dataset_fit.data.shape[0]
    print(f"Band {band}: chi-squared per pixel {reduced_chi_squared:.3f}")
    assert 0.8 < reduced_chi_squared < 1.1

fit_wrong = fit_from(model_from(al.reg.ColourDifference(5.0, [1.0, 1.0, 1.0])))

print(
    f"Log evidence: {fit.log_evidence:.2f} for the true flux scales, {fit_wrong.log_evidence:.2f} for equal ones"
)
assert fit.log_evidence > fit_wrong.log_evidence + 10.0

print("Joint inversion colour regularization confirmed.")
