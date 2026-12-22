"""
Joint Inversion: Reloading an Offset Exposure
=============================================

An exposure with a fixed offset and rotation is fitted with a Delaunay source, written to hard-disk and reloaded with
`FitImagingAgg`. The reloaded fit must move the image-plane mesh with the data, as the original did, so both have the
same log evidence. This is checked for a lens fit and for a PyAutoGalaxy fit.

Before PyAutoGalaxy#901 the reloaded mesh was not moved, which changed the log evidence by 17 for the lens fit and 196
for the PyAutoGalaxy fit.

    python scripts/multi_dataset/joint/aggregator_offset.py

__Env__

Test-harness configuration (PyAutoHands docs/env_profile_redesign.md §10). The fits must be written and reloaded, so
the (very short) search has to run.

ENV: real_search full_datasets
"""

import shutil
from pathlib import Path

import numpy as np

import autofit as af
import autogalaxy as ag
import autolens as al
from autofit.aggregator.aggregator import Aggregator
from autonerves import conf

import joint_util as util

TOLERANCE = 1.0e-8

dataset_model = al.DatasetModel(
    grid_offset=util.GRID_OFFSET, grid_rotation_angle=util.GRID_ROTATION_ANGLE
)
dataset = util.dataset_from(dataset_model=dataset_model, psf_sigma=0.1, seed=1)
adapt_images = util.adapt_images_from(dataset=dataset)

path_prefix = Path("multi_dataset") / "joint" / "aggregator_offset"


def check(name, model, analysis, fit_agg_cls):
    output_path = Path(conf.instance.output_path) / path_prefix / name
    shutil.rmtree(output_path, ignore_errors=True)

    result = af.Drawer(path_prefix=path_prefix, name=name, total_draws=2).fit(
        model=model, analysis=analysis
    )
    fit = result.max_log_likelihood_fit

    ((fit_reloaded,),) = fit_agg_cls(
        aggregator=Aggregator.from_directory(output_path)
    ).max_log_likelihood_gen_from()

    # The fit is of an offset and rotated exposure; without this the check would pass for any mesh.
    assert fit_reloaded.dataset_model.grid_offset == util.GRID_OFFSET
    assert fit_reloaded.dataset_model.grid_rotation_angle == util.GRID_ROTATION_ANGLE

    difference = util.relative_difference(
        value=float(fit_reloaded.log_evidence), expected=float(fit.log_evidence)
    )
    print(
        f"{name}: log evidence {float(fit.log_evidence):.6f}, reloaded "
        f"{float(fit_reloaded.log_evidence):.6f}, relative difference {difference:.1e}"
    )
    assert np.isfinite(difference) and difference <= TOLERANCE, name


"""
__PyAutoLens__
"""
check(
    name="lens",
    model=util.model_from(adapt_images=adapt_images, dataset_model=dataset_model),
    analysis=al.AnalysisImaging(
        dataset=dataset,
        adapt_images=adapt_images,
        use_jax=False,
        raise_inversion_positions_likelihood_exception=False,
    ),
    fit_agg_cls=al.agg.FitImagingAgg,
)

"""
__PyAutoGalaxy__

There is no lens, so the source is the lensed image itself.
"""
pixelization = af.Model(
    ag.Pixelization,
    mesh=util.pixelization_from(adapt_images).mesh,
    regularization=af.Model(
        ag.reg.ConstantSplit,
        coefficient=af.UniformPrior(lower_limit=0.9, upper_limit=1.1),
    ),
)

check(
    name="galaxy",
    model=af.Collection(
        galaxies=af.Collection(
            source=af.Model(ag.Galaxy, redshift=1.0, pixelization=pixelization)
        ),
        dataset_model=af.Model(
            ag.DatasetModel,
            grid_offset=util.GRID_OFFSET,
            grid_rotation_angle=util.GRID_ROTATION_ANGLE,
        ),
    ),
    analysis=ag.AnalysisImaging(
        dataset=dataset, adapt_images=adapt_images, use_jax=False
    ),
    fit_agg_cls=ag.agg.FitImagingAgg,
)

print("Reloaded fits of an offset and rotated exposure match the originals.")
