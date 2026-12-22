"""
Joint Inversion: Parity
=======================

One source is fitted to several exposures at once with `AnalysisImagingJoint`. Each way of computing the same
likelihood must give the same number:

- three exposures with different offsets, rotations and PSFs: JAX against NumPy;
- one exposure: the joint analysis against `AnalysisImaging`;
- two bands, whose sources are independent: the joint analysis against a factor graph of `AnalysisImaging` which
  shares the mesh of its first factor.

Compile and call times are in `timings.py`.

    python scripts/multi_dataset/joint/parity.py

__Env__

Test-harness configuration (PyAutoHands docs/env_profile_redesign.md §10). The comparison needs JAX, and a lensed
source which the capped grids would not resolve.

ENV: jax full_datasets
"""

import autofit as af
import autolens as al

import joint_util as util

TOLERANCE = 1.0e-6

dataset_model_list = util.dataset_model_list_from(total=3)
dataset_list = util.dataset_list_from(dataset_model_list=dataset_model_list)
adapt_images = util.adapt_images_from(dataset=dataset_list[0])


def check(name, value, expected):
    difference = util.relative_difference(value=value, expected=expected)
    print(
        f"{name}: {value:.8f} vs {expected:.8f}, relative difference {difference:.1e}"
    )
    assert difference <= TOLERANCE, name


"""
__Three Exposures: JAX vs NumPy__
"""
model = util.joint_model_from(
    adapt_images=adapt_images, dataset_model_list=dataset_model_list
)

log_likelihood = util.log_likelihood_from(
    analysis=util.joint_analysis_from(dataset_list, adapt_images, model), model=model
)

func, vector = util.jitted_log_likelihood_from(
    analysis=util.joint_analysis_from(dataset_list, adapt_images, model, use_jax=True),
    model=model,
)

check("Three exposures, JAX vs NumPy", float(func(vector)), log_likelihood)

"""
__One Exposure: Joint vs AnalysisImaging__

The exposure has no offset or rotation, because it is the reference of the joint fit.
"""
model_joint = util.joint_model_from(
    adapt_images=adapt_images, dataset_model_list=dataset_model_list[:1]
)
model_single = util.model_from(
    adapt_images=adapt_images, dataset_model=dataset_model_list[0]
)

check(
    "One exposure, joint vs AnalysisImaging",
    util.log_likelihood_from(
        analysis=util.joint_analysis_from(dataset_list[:1], adapt_images, model_joint),
        model=model_joint,
    ),
    util.log_likelihood_from(
        analysis=al.AnalysisImaging(
            dataset=dataset_list[0],
            adapt_images=adapt_images,
            use_jax=False,
            raise_inversion_positions_likelihood_exception=False,
        ),
        model=model_single,
    ),
)

"""
__Two Bands: Joint vs Factor Graph__

Two bands without colour regularization have independent sources on one mesh, which is what a factor graph with
`shared_preloads=True` fits. Both exposures are given the adapt images, as a factor graph requires.
"""
model = util.joint_model_from(
    adapt_images=adapt_images, dataset_model_list=dataset_model_list[:2]
)

log_likelihood_bands = util.log_likelihood_from(
    analysis=util.joint_analysis_from(
        dataset_list[:2], adapt_images, model, band_list=["g", "r"]
    ),
    model=model,
)

factor_graph = af.FactorGraphModel(
    *[
        af.AnalysisFactor(
            prior_model=model.datasets[i],
            analysis=al.AnalysisImaging(
                dataset=dataset_list[i],
                adapt_images=adapt_images,
                use_jax=False,
                shared_preloads=True,
                raise_inversion_positions_likelihood_exception=False,
            ),
        )
        for i in range(2)
    ],
    use_jax=False,
)

check(
    "Two bands, joint vs factor graph",
    log_likelihood_bands,
    util.log_likelihood_from(
        analysis=factor_graph, model=factor_graph.global_prior_model
    ),
)

# The comparison can fail: the same two exposures fitted as one band share a source, which is a different model.
log_likelihood_one_band = util.log_likelihood_from(
    analysis=util.joint_analysis_from(dataset_list[:2], adapt_images, model),
    model=model,
)
assert (
    util.relative_difference(log_likelihood_one_band, log_likelihood_bands)
    > 100.0 * TOLERANCE
)

print("Joint inversion parity confirmed.")
