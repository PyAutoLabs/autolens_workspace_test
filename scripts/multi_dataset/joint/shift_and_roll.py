"""
Joint Inversion: Shift and Roll
===============================

Two exposures of one lens are simulated, the second offset by (0.037", -0.052") and rotated by 20 degrees. The fit
must use the same sign and axis conventions as the simulation:

- **Parametric:** the true lens and source give a chi-squared per pixel of 1. A negated rotation, a negated offset, or
  an offset with y and x swapped do not fit.
- **Delaunay:** a joint fit of both exposures loses log evidence for every wrong convention, and with the true one
  recovers that of a pair which was never offset or rotated.

__Thresholds__

The parametric limits are 0.9 to 1.1 for the true convention and above 1.5 for a wrong one. Each wrong convention must
lose more than 100 in Delaunay log evidence.

The offset pair must be within 3 sigma of the unshifted one, where sigma is the scatter of the log evidence between
noise realisations. Measured on 2026-12-22 for five seeds, it was 40 for the offset pair and 43 for the unshifted one.
The offset pair was lower for every seed, by 16 to 38.

    python scripts/multi_dataset/joint/shift_and_roll.py

The scatter is measured again with:

    python scripts/multi_dataset/joint/shift_and_roll.py --scatter

__Env__

Test-harness configuration (PyAutoHands docs/env_profile_redesign.md §10). The offset is half a pixel, which is only
measurable at the full size and resolution.

ENV: full_datasets
"""

import sys

import numpy as np

import autolens as al

import joint_util as util

CHI_SQUARED_TRUE = (0.9, 1.1)
CHI_SQUARED_WRONG = 1.5
LOG_EVIDENCE_WRONG = 100.0
LOG_EVIDENCE_SCATTER = 42.0

y, x = util.GRID_OFFSET
angle = util.GRID_ROTATION_ANGLE

REFERENCE = al.DatasetModel()
TRUE = al.DatasetModel(grid_offset=(y, x), grid_rotation_angle=angle)
WRONG = {
    "negated rotation": al.DatasetModel(grid_offset=(y, x), grid_rotation_angle=-angle),
    "negated offset": al.DatasetModel(grid_offset=(-y, -x), grid_rotation_angle=angle),
    "swapped offset": al.DatasetModel(grid_offset=(x, y), grid_rotation_angle=angle),
}


def datasets_from(seed):
    """The reference exposure, the offset and rotated one, and the same exposure with neither."""
    return (
        util.dataset_from(dataset_model=REFERENCE, psf_sigma=0.08, seed=10 + seed),
        util.dataset_from(dataset_model=TRUE, psf_sigma=0.12, seed=20 + seed),
        util.dataset_from(dataset_model=REFERENCE, psf_sigma=0.12, seed=20 + seed),
    )


def chi_squared_per_pixel(dataset, dataset_model):
    fit = al.FitImaging(
        dataset=dataset,
        tracer=al.Tracer(galaxies=util.galaxies()),
        dataset_model=dataset_model,
    )

    return float(fit.chi_squared) / dataset.data.shape[0]


def log_evidence_from(dataset_list, dataset_model):
    """The joint log evidence of a Delaunay source, with `dataset_model` applied to the second exposure."""
    adapt_images = util.adapt_images_from(dataset=dataset_list[0])
    model = util.joint_model_from(
        adapt_images=adapt_images, dataset_model_list=[REFERENCE, dataset_model]
    )
    analysis = util.joint_analysis_from(dataset_list, adapt_images, model)

    return util.log_likelihood_from(analysis=analysis, model=model)


if "--scatter" in sys.argv:
    log_evidences = []

    for seed in range(5):
        dataset_0, dataset_1, dataset_1_unshifted = datasets_from(seed=seed)
        log_evidences.append(
            (
                log_evidence_from([dataset_0, dataset_1], TRUE),
                log_evidence_from([dataset_0, dataset_1_unshifted], REFERENCE),
            )
        )
        print(f"Seed {seed}: true, unshifted = {log_evidences[-1]}", flush=True)

    log_evidences = np.array(log_evidences)
    print(f"Scatter of the true, unshifted pair: {log_evidences.std(axis=0, ddof=1)}")
    print(f"True minus unshifted: {log_evidences[:, 0] - log_evidences[:, 1]}")
    sys.exit()

dataset_0, dataset_1, dataset_1_unshifted = datasets_from(seed=0)

"""
__Parametric__
"""
for name, dataset, dataset_model in (
    ("reference", dataset_0, REFERENCE),
    ("true", dataset_1, TRUE),
):
    chi_squared = chi_squared_per_pixel(dataset=dataset, dataset_model=dataset_model)
    print(f"Parametric, {name}: chi-squared per pixel {chi_squared:.3f}")
    assert CHI_SQUARED_TRUE[0] <= chi_squared <= CHI_SQUARED_TRUE[1], name

for name, dataset_model in WRONG.items():
    chi_squared = chi_squared_per_pixel(dataset=dataset_1, dataset_model=dataset_model)
    print(f"Parametric, {name}: chi-squared per pixel {chi_squared:.3f}")
    assert chi_squared > CHI_SQUARED_WRONG, name

"""
__Delaunay__
"""
log_evidence_true = log_evidence_from([dataset_0, dataset_1], TRUE)
print(f"Delaunay, true: log evidence {log_evidence_true:.2f}")

for name, dataset_model in WRONG.items():
    loss = log_evidence_true - log_evidence_from([dataset_0, dataset_1], dataset_model)
    print(f"Delaunay, {name}: loses {loss:.2f} in log evidence")
    assert loss > LOG_EVIDENCE_WRONG, name

difference = log_evidence_true - log_evidence_from(
    [dataset_0, dataset_1_unshifted], REFERENCE
)
print(f"Delaunay, true minus the unshifted pair: {difference:.2f}")
assert abs(difference) < 3.0 * LOG_EVIDENCE_SCATTER

print("Joint inversion shift and roll conventions confirmed.")
