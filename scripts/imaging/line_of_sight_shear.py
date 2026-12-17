r"""
Line-Of-Sight Shear: Fits Of Matched Mocks Against Multi-Plane Truth
====================================================================

Structure in front of and behind a strong lens distorts light on three sight lines: from the observer to the deflector
(`od`), from the observer to the source (`os`) and from the deflector to the source (`ds`). A lens model measures only
the combination

    A_los = A_od^T inv(A_ds) A_os

where each `A` is the 2x2 distortion matrix of one sight line. `al.LineOfSightMinimalField` is the field which is fitted
for it (Fleury, Larena & Uzan 2021, arXiv:2104.08883; Hogg et al. 2025, arXiv:2501.16292).

This script checks that fits to images recover the shear of `A_los`. Every mock has the same elliptical, off-centre lens
and the same source, so only the line of sight changes:

 - **external**: an ordinary `ExternalShear` in the plane of the lens.
 - **field**: a `LineOfSightField`, with a shear in the foreground.
 - **points**: full multi-plane ray tracing through four distant point masses, whose convergence is nearly zero.
 - **halos**: the same through four distant isothermal halos, whose convergence is about 0.1.
 - **none** and **cancel**: the zero controls, with no perturbers and with two perturbers whose shears cancel.

In the last four, the perturbers are galaxies of the simulated tracer and the fitted model holds only the field. No
tracer holds both, which would count their shear twice.

A uniform convergence cannot be seen in an image, so a fit returns the reduced shear `gamma / (1 - kappa)` of `A_los`.
The true values come from finite differences of the traced positions, and do not use `al.LineOfSightPrediction`.

The script asserts that:

 - the five-parameter field recovers the reduced shear of every mock, and zero for both controls;
 - the fit of the halos differs from the unreduced shear, and `1 - kappa` times the fit agrees with it;
 - the error of the first-order `al.LineOfSightPrediction` falls by about four when the perturber masses are halved;
 - with only `shear_los`, the field has the same log likelihood as an `ExternalShear`;
 - a foreground shear changes the ellipticity of the two-parameter fit, and fixing `shear_od` to its true value removes
   this change;
 - a `MassSheetFrame` can be fitted together with the field, and the physical shear recovered from it.

The fits are least-squares fits of noise-free data, which start away from the truth. One more fit is of noisy data.

__Env__

`full_datasets` is needed because `PYAUTO_SMALL_DATASETS=1` caps the grids and masks to 15x15 at 0.6"/pixel, which
cannot resolve the arcs.

ENV: full_datasets
"""

# %matplotlib inline
# from pyprojroot import here
# workspace_path = str(here())
# %cd $workspace_path
# print(f"Working Directory has been set to `{workspace_path}`")

import os
import time

import numpy as np
from autoarray.dataset import preprocess
from scipy.optimize import least_squares

import autolens as al

assert os.environ.get("PYAUTO_SMALL_DATASETS") != "1", (
    "PYAUTO_SMALL_DATASETS=1 caps this script's grids to 15x15; the `full_datasets` "
    "ENV token must unset it."
)

_START = time.perf_counter()

REDSHIFT_LENS = 0.5
REDSHIFT_SOURCE = 1.0

"""
__Parameters__

The parameters of the model, with the true value, the start of every fit, the scale of a step and the bounds. The shears
and the rotation of the truth are zero here because each mock has its own line of sight.

The `mass` is the Einstein radius of the lens, or the `mass_offset` when the lens is in a `MassSheetFrame`. The last
three parameters are only in the five-parameter field.
"""
PARAMETERS = {
    # name: (truth, start, scale, lower, upper)
    "centre_0": (0.04, 0.0, 0.05, -0.5, 0.5),
    "centre_1": (-0.03, 0.0, 0.05, -0.5, 0.5),
    "ell_comps_0": (0.1, 0.05, 0.1, -0.5, 0.5),
    "ell_comps_1": (-0.06, -0.03, 0.1, -0.5, 0.5),
    "mass": (1.3, 1.25, 0.2, 0.5, 2.5),
    "los_1": (0.0, 0.0, 0.05, -0.3, 0.3),
    "los_2": (0.0, 0.0, 0.05, -0.3, 0.3),
    "source_centre_0": (0.06, 0.04, 0.1, -1.0, 1.0),
    "source_centre_1": (0.09, 0.06, 0.1, -1.0, 1.0),
    "source_ell_comps_0": (0.1, 0.05, 0.1, -0.6, 0.6),
    "source_ell_comps_1": (0.05, 0.02, 0.1, -0.6, 0.6),
    "effective_radius": (0.25, 0.3, 0.1, 0.02, 3.0),
    "sersic_index": (1.2, 1.5, 0.5, 0.3, 5.0),
    "intensity": (1.0, 0.8, 0.5, 0.01, 20.0),
    "od_1": (0.0, 0.0, 0.05, -0.3, 0.3),
    "od_2": (0.0, 0.0, 0.05, -0.3, 0.3),
    "omega_los": (0.0, 0.0, 0.01, -0.1, 0.1),
}
TRUTH, START, SCALE, LOWER, UPPER = np.array(list(PARAMETERS.values())).T

TOTAL_TWO_PARAMETER = 14

ELL_COMPS = slice(2, 4)
MASS = 4
LOS = slice(5, 7)
OD = slice(14, 16)
OMEGA = 16

"""
__Model__

The lens and source, and the tracer which is fitted. A multi-plane mock moves the lens and source by `lens_offset` and
`source_offset`, which are zero in every fit.
"""
THETA_AP = 1.3


def frame_from(parameters):
    # The amplitude of a profile in a frame cancels, so its Einstein radius is fixed.
    return al.mp.MassSheetFrame(
        profile_list=[
            al.mp.Isothermal(
                centre=tuple(parameters[0:2]),
                ell_comps=tuple(parameters[ELL_COMPS]),
                einstein_radius=1.0,
            )
        ],
        mass_offset=parameters[MASS],
        theta_ap=THETA_AP,
    )


def galaxies_from(
    parameters, lens_offset=np.zeros(2), source_offset=np.zeros(2), use_frame=False
):
    if use_frame:
        mass = frame_from(parameters)
    else:
        mass = al.mp.Isothermal(
            centre=tuple(parameters[0:2] + lens_offset),
            ell_comps=tuple(parameters[ELL_COMPS]),
            einstein_radius=parameters[MASS],
        )

    bulge = al.lp.Sersic(
        centre=tuple(parameters[7:9] + source_offset),
        ell_comps=tuple(parameters[9:11]),
        effective_radius=parameters[11],
        sersic_index=parameters[12],
        intensity=parameters[13],
    )

    return [
        al.Galaxy(redshift=REDSHIFT_LENS, mass=mass),
        al.Galaxy(redshift=REDSHIFT_SOURCE, bulge=bulge),
    ]


def shear_from(gamma):
    return al.mp.ExternalShear(gamma_1=gamma[0], gamma_2=gamma[1])


def model_tracer_from(parameters, shear_od=None, use_frame=False):
    """
    The fitted tracer. It has the five-parameter field if `parameters` has all its entries, and otherwise the field
    with only `shear_los`, plus the foreground shear `shear_od` if it is input as a fixed value.
    """
    omega_los = None

    if len(parameters) > TOTAL_TWO_PARAMETER:
        shear_od, omega_los = parameters[OD], parameters[OMEGA]

    field = al.LineOfSightMinimalField(
        redshift=REDSHIFT_LENS,
        shear_los=shear_from(parameters[LOS]),
        shear_od=None if shear_od is None else shear_from(shear_od),
        omega_los=omega_los,
    )

    return al.Tracer(
        galaxies=galaxies_from(parameters, use_frame=use_frame), fields=[field]
    )


def external_shear_tracer_from(parameters):
    return al.Tracer(
        galaxies=galaxies_from(parameters),
        fields=[
            al.MassField(redshift=REDSHIFT_LENS, shear=shear_from(parameters[LOS]))
        ],
    )


"""
__Exact Line Of Sight__

The `A_los` of a mock, as its reduced shear, its convergence and its rotation.

For multi-plane ray tracing, the three matrices are finite differences about the ray which is observed at (0, 0). With
`theta` its observed position, `x` its position in the lens plane, `beta` its position in the source plane and `alpha` a
small deflection which is added in the lens plane,

    A_od = dx / dtheta,    A_os = dbeta / dtheta,    A_ds = -dbeta / dalpha.

The perturbers bend this ray, and the matrices are those of the bent path. The added deflection is that of a
`MassSheet` with `kappa = 1`, which is the distance from its centre.
"""
DERIVATIVE_STEP = 1.0e-3


def line_of_sight_from(matrix_od, matrix_os, matrix_ds):
    """The line of sight of three matrices which act on (y,x) vectors."""
    matrix_los = matrix_od.T @ np.linalg.inv(matrix_ds) @ matrix_os

    # An `ExternalShear` has deflections (-gamma_1 y + gamma_2 x, gamma_2 y + gamma_1 x), and A is one minus their
    # matrix.
    gamma = 0.5 * np.array(
        [
            matrix_los[0, 0] - matrix_los[1, 1],
            -(matrix_los[0, 1] + matrix_los[1, 0]),
        ]
    )
    kappa = 1.0 - 0.5 * np.trace(matrix_los)

    return {
        "gamma": gamma,
        "kappa": kappa,
        "reduced": gamma / (1.0 - kappa),
        "omega": 0.5 * (matrix_los[1, 0] - matrix_los[0, 1]),
    }


def traced_positions_from(perturbers, theta, sheet_centre=None):
    """The lens plane and source plane positions of one ray through the perturbers, without the lens."""
    lens = (
        al.Galaxy(redshift=REDSHIFT_LENS)
        if sheet_centre is None
        else al.Galaxy(
            redshift=REDSHIFT_LENS,
            sheet=al.mp.MassSheet(centre=tuple(sheet_centre), kappa=1.0),
        )
    )
    tracer = al.Tracer(
        galaxies=perturbers + [lens, al.Galaxy(redshift=REDSHIFT_SOURCE)]
    )
    grids = tracer.traced_grid_2d_list_from(grid=al.Grid2DIrregular([tuple(theta)]))

    return tuple(
        np.array(grids[tracer.plane_redshifts.index(redshift)].array)[0]
        for redshift in (REDSHIFT_LENS, REDSHIFT_SOURCE)
    )


def jacobian_from(func):
    steps = DERIVATIVE_STEP * np.eye(2)

    return np.array(
        [(func(step) - func(-step)) / (2.0 * DERIVATIVE_STEP) for step in steps]
    ).T


def multi_plane_line_of_sight_from(perturbers):
    origin = np.zeros(2)
    lens_offset, source_offset = traced_positions_from(perturbers, origin)

    line_of_sight = line_of_sight_from(
        matrix_od=jacobian_from(
            lambda step: traced_positions_from(perturbers, step)[0]
        ),
        matrix_os=jacobian_from(
            lambda step: traced_positions_from(perturbers, step)[1]
        ),
        # The ray crosses the lens plane at `lens_offset`, so a sheet about `lens_offset - step` deflects it by `step`.
        matrix_ds=-jacobian_from(
            lambda step: traced_positions_from(
                perturbers, origin, sheet_centre=lens_offset - step
            )[1]
        ),
    )

    return {
        **line_of_sight,
        "lens_offset": lens_offset,
        "source_offset": source_offset,
    }


def shear_matrix_from(gamma):
    """The distortion matrix of a shear, from the deflections of an `ExternalShear` at two unit vectors."""
    deflections = shear_from(gamma).deflections_yx_2d_from(
        grid=al.Grid2DIrregular([(1.0, 0.0), (0.0, 1.0)])
    )

    return np.eye(2) - np.array(deflections.array).T


"""
__Perturbers__

Four perturbers, in front of the lens, at its redshift and behind it. Each has a shear of about 0.01 to 0.035 on the
`os` sight line for both types of mass. They are 500 to 600 arc-seconds away, so their shear is uniform across the lens.

The controls use two point masses at one redshift. They are in perpendicular directions, so their shears cancel, and at
different distances, so they still deflect the light.
"""
POSITIONS_AND_RADII = {
    # redshift: ((y,x) position, Einstein radius of an isothermal halo)
    0.25: ((480.0, 288.0), 38.4),
    0.35: ((-144.0, 528.0), 25.6),
    0.5: ((192.0, -576.0), 22.4),
    0.75: ((-480.0, -160.0), 28.8),
}


def halo_from(redshift, centre, einstein_radius):
    return al.Galaxy(
        redshift=redshift,
        mass=al.mp.IsothermalSph(centre=centre, einstein_radius=einstein_radius),
    )


def point_from(redshift, centre, einstein_radius):
    # The shear of a halo is R / (2 d) and that of a point mass is (R / d)^2, so this Einstein radius gives both the
    # same shear.
    return al.Galaxy(
        redshift=redshift,
        mass=al.mp.PointMass(
            centre=centre,
            einstein_radius=np.sqrt(0.5 * einstein_radius * np.hypot(*centre)),
        ),
    )


def perturbers_from(perturber_from, mass_factor=1.0):
    # The `einstein_radius` of both functions is proportional to the mass.
    return [
        perturber_from(redshift, centre, mass_factor * einstein_radius)
        for redshift, (centre, einstein_radius) in POSITIONS_AND_RADII.items()
    ]


PERTURBERS = {
    "points": perturbers_from(point_from),
    "halos": perturbers_from(halo_from),
    "none": [],
    "cancel": [
        point_from(0.25, (480.0, 288.0), 38.4),
        point_from(0.25, (-374.4, 624.0), 1.3 * 38.4),
    ],
}

"""
__Mocks__

A 0.1"/pixel image with a 2.8" circular mask, a small PSF and a noise map of 0.02 in every pixel. The simulator and the
fit use the same over-sampling, so a correct model fits the noise-free data exactly.

The perturbers bend the ray observed at (0, 0) by up to about 30". The lens and source of a multi-plane mock are
therefore placed where this ray crosses their planes, and are observed at the centre of the image. This is equivalent to
launching the rays about a moved centre, and `SimulatorImaging` supports it without any change.
"""
NOISE_SIGMA = 0.02
NOISE_SEED = 1

grid = al.Grid2D.uniform(
    shape_native=(60, 60),
    pixel_scales=0.1,
    over_sample_size=2,
    respect_small_datasets=False,
)
mask = al.Mask2D.circular(
    shape_native=grid.shape_native, pixel_scales=grid.pixel_scales, radius=2.8
)
simulator = al.SimulatorImaging(
    exposure_time=1.0,
    psf=al.Convolver.from_gaussian(
        shape_native=(5, 5), sigma=0.08, pixel_scales=0.1, normalize=True
    ),
    add_poisson_noise_to_data=False,
    include_poisson_noise_in_noise_map=False,
    noise_if_add_noise_false=NOISE_SIGMA,
)


def dataset_from(tracer, noise_seed=None):
    dataset = simulator.via_tracer_from(tracer=tracer, grid=grid)

    if noise_seed is not None:
        dataset = al.Imaging(
            data=preprocess.data_with_gaussian_noise_added(
                data=dataset.data, sigma=NOISE_SIGMA, seed=noise_seed
            ),
            noise_map=dataset.noise_map,
            psf=dataset.psf,
        )

    return dataset.apply_mask(mask=mask).apply_over_sampling(over_sample_size_lp=2)


EXTERNAL_SHEAR = np.array([0.03, -0.05])
FIELD_SHEARS = {
    "od": np.array([0.002, -0.015]),
    "os": np.array([-0.015, -0.025]),
    "ds": np.array([-0.003, -0.012]),
}

external_parameters = TRUTH[:TOTAL_TWO_PARAMETER].copy()
external_parameters[LOS] = EXTERNAL_SHEAR

tracers = {
    "external": external_shear_tracer_from(external_parameters),
    "field": al.Tracer(
        galaxies=galaxies_from(TRUTH),
        fields=[
            al.LineOfSightField(
                redshift=REDSHIFT_LENS,
                **{
                    f"shear_{name}": shear_from(gamma)
                    for name, gamma in FIELD_SHEARS.items()
                },
            )
        ],
    ),
}
exact = {
    "external": {"reduced": EXTERNAL_SHEAR},
    "field": line_of_sight_from(
        **{
            f"matrix_{name}": shear_matrix_from(gamma)
            for name, gamma in FIELD_SHEARS.items()
        }
    ),
}

for name, perturbers in PERTURBERS.items():
    exact[name] = multi_plane_line_of_sight_from(perturbers)
    tracers[name] = al.Tracer(
        galaxies=perturbers
        + galaxies_from(
            TRUTH,
            lens_offset=exact[name]["lens_offset"],
            source_offset=exact[name]["source_offset"],
        )
    )

datasets = {name: dataset_from(tracer) for name, tracer in tracers.items()}
datasets["halos, noisy"] = dataset_from(tracers["halos"], noise_seed=NOISE_SEED)
exact["halos, noisy"] = exact["halos"]

"""
__Fits__

Each fit minimises the normalized residuals of a `FitImaging`. The errors are those of the Gaussian approximation at the
best fit.
"""


def fit_from(mock, total_parameters, shear_od=None, use_frame=False):
    start, lower, upper = (
        values[:total_parameters].copy() for values in (START, LOWER, UPPER)
    )

    if use_frame:
        # The mass offset is about zero, and lengths in the source plane are about twice their physical values.
        start[MASS], lower[MASS], upper[MASS] = 0.0, -0.5, 0.5
        start[7:9] *= 2.0
        start[11] *= 2.0

    def residuals_from(parameters):
        fit = al.FitImaging(
            dataset=datasets[mock],
            tracer=model_tracer_from(
                parameters, shear_od=shear_od, use_frame=use_frame
            ),
        )
        return np.array(fit.normalized_residual_map.array)

    result = least_squares(
        residuals_from,
        start,
        x_scale=SCALE[:total_parameters],
        bounds=(lower, upper),
        xtol=1.0e-10,
        ftol=1.0e-10,
        gtol=1.0e-10,
        max_nfev=60,
    )
    assert result.success, (mock, result.message)

    covariance = np.linalg.inv(result.jac.T @ result.jac)

    return {
        "parameters": result.x,
        "shear": result.x[LOS],
        "shear_errors": np.sqrt(np.diag(covariance))[LOS],
        "covariance": covariance,
        "chi_squared": 2.0 * result.cost,
        "degrees_of_freedom": result.fun.size - total_parameters,
    }


TOTAL_FIVE_PARAMETER = len(PARAMETERS)

FITS = {
    # (mock, fit): the inputs of `fit_from`
    ("external", "two"): dict(total_parameters=TOTAL_TWO_PARAMETER),
    ("field", "two"): dict(total_parameters=TOTAL_TWO_PARAMETER),
    ("field", "fixed od"): dict(
        total_parameters=TOTAL_TWO_PARAMETER, shear_od=FIELD_SHEARS["od"]
    ),
    ("field", "five"): dict(total_parameters=TOTAL_FIVE_PARAMETER),
    ("field", "five, frame"): dict(
        total_parameters=TOTAL_FIVE_PARAMETER, use_frame=True
    ),
    ("points", "five"): dict(total_parameters=TOTAL_FIVE_PARAMETER),
    ("halos", "five"): dict(total_parameters=TOTAL_FIVE_PARAMETER),
    ("halos, noisy", "five"): dict(total_parameters=TOTAL_FIVE_PARAMETER),
    ("none", "five"): dict(total_parameters=TOTAL_FIVE_PARAMETER),
    ("cancel", "five"): dict(total_parameters=TOTAL_FIVE_PARAMETER),
}

fits = {}
for (mock, name), kwargs in FITS.items():
    _t0 = time.perf_counter()
    fits[mock, name] = fit_from(mock, **kwargs)
    print(f"[time] {mock}, {name}: {time.perf_counter() - _t0:.1f}s", flush=True)

"""
__Mass Sheet Frame__

The shear of a `MassSheetFrame` fit is converted to physical units here. With `lambda_0` the `lambda0` of the frame,
`alpha` the deflections of the physical lens and `c` the centre, the deflections of the frame are

    alpha'(x) = alpha(x) / lambda_0 + (1 - 1 / lambda_0) (x - c).

The field evaluates them at `x = A_od theta`, and its lens equation is

    beta' = A'_los theta - A_od^T alpha'(A_od theta).

Multiplying by `lambda_0` gives

    lambda_0 beta' = [lambda_0 A'_los + (1 - lambda_0) A_od^T A_od] theta - A_od^T alpha(A_od theta) + constant,

which is the lens equation of the physical lens, with the matrix in brackets as its `A_los`. The relation is exact for
any foreground shear of a field. Its `A_od` is symmetric with no convergence, so `A_od^T A_od` is `1 + |gamma_od|^2`
times the identity minus twice the matrix of the foreground shear. The bracket therefore has

    gamma = lambda_0 gamma'_los + 2 (1 - lambda_0) gamma_od,    1 - kappa = 1 + (1 - lambda_0) |gamma_od|^2,

and a fit without the frame measures the shear and the mass of the lens divided by this `1 - kappa`. The usual rule that
the physical shear is `lambda_0` times that of the frame is the case `gamma_od = 0`. The frame adds its sheet at the
distorted positions, so a foreground shear adds a term.
"""
frame_fit = fits["field", "five, frame"]
frame_parameters = frame_fit["parameters"]
frame = frame_from(frame_parameters)
lambda0 = frame.lambda0
gamma_od = frame_parameters[OD]

frame_shear_without_od = lambda0 * frame_parameters[LOS]
frame_one_minus_kappa = 1.0 + (1.0 - lambda0) * np.sum(gamma_od**2)
frame_fit["shear"] = (
    frame_shear_without_od + 2.0 * (1.0 - lambda0) * gamma_od
) / frame_one_minus_kappa

# The errors use the terms which are linear in the two shears. Their frame errors are strongly correlated.
weights = np.zeros((2, TOTAL_FIVE_PARAMETER))
weights[:, LOS] = lambda0 * np.eye(2)
weights[:, OD] = 2.0 * (1.0 - lambda0) * np.eye(2)
frame_fit["shear_errors"] = np.sqrt(
    np.diag(weights @ frame_fit["covariance"] @ weights.T)
)

"""
__Prediction__

The error of the first-order `al.LineOfSightPrediction` against the exact unreduced shear, as the masses are halved
twice. No fits are needed.
"""
MASS_FACTORS = (1.0, 0.5, 0.25)

prediction_errors = {}
for name, perturber_from in (("points", point_from), ("halos", halo_from)):
    prediction_errors[name] = []

    for mass_factor in MASS_FACTORS:
        perturbers = perturbers_from(perturber_from, mass_factor=mass_factor)
        prediction = al.LineOfSightPrediction(
            perturbers=perturbers,
            redshift_lens=REDSHIFT_LENS,
            redshift_source=REDSHIFT_SOURCE,
        )
        gamma = multi_plane_line_of_sight_from(perturbers)["gamma"]
        prediction_errors[name].append(
            np.hypot(*(np.array(prediction.gamma_los) - gamma))
        )

"""
__Table__

The exact column is the reduced shear, and the error column is the statistical error of each component of the shear for
the noise map.
"""


def difference_from(mock, name):
    """The largest component of the fitted shear minus the exact reduced shear."""
    return np.max(np.abs(fits[mock, name]["shear"] - exact[mock]["reduced"]))


print()
print(
    f"{'mock':13s} {'fit':12s} {'exact':>18s} {'fitted':>18s} {'max diff':>9s} {'error':>8s} "
    f"{'ell_comps':>16s} {'omega':>9s} {'chi^2':>8s}"
)
for (mock, name), fit in fits.items():
    omega = (
        f"{fit['parameters'][OMEGA]:9.5f}"
        if len(fit["parameters"]) > TOTAL_TWO_PARAMETER
        else f"{'-':>9s}"
    )
    print(
        f"{mock:13s} {name:12s} "
        + " ".join(f"{value:8.5f}" for value in exact[mock]["reduced"])
        + "  "
        + " ".join(f"{value:8.5f}" for value in fit["shear"])
        + f" {difference_from(mock, name):9.1e} {np.max(fit['shear_errors']):8.1e} "
        + " ".join(f"{value:7.4f}" for value in fit["parameters"][ELL_COMPS])
        + f"  {omega} {fit['chi_squared']:8.2g}"
    )
print(
    f"frame: lambda0 {lambda0:.6f}, shear without the foreground term "
    f"{np.round(frame_shear_without_od, 5)}; its omega is in frame units"
)
print(
    f"halos: kappa {exact['halos']['kappa']:.4f}, unreduced shear {np.round(exact['halos']['gamma'], 5)}"
)
for name, errors in prediction_errors.items():
    print(
        f"prediction error, {name}: "
        + ", ".join(f"{error:.2e}" for error in errors)
        + f" for masses x {MASS_FACTORS}"
    )

"""
__Recovery__

The five-parameter field recovers the exact reduced shear of every noise-free mock, far within the statistical error of
3e-4. The small differences of the perturber mocks come from the variation of the shear across the lens. Those of the
two point-mass mocks are about four times larger when the point masses are four times closer with the same shears.
"""
for mock, tolerance in {
    "field": 5.0e-5,  # measured 1.7e-9
    "points": 5.0e-5,  # measured 9.3e-6
    "halos": 5.0e-5,  # measured 4.7e-6
    "none": 5.0e-5,  # measured 1.9e-9
    "cancel": 1.0e-4,  # measured 3.6e-5
}.items():
    difference = difference_from(mock, "five")
    assert difference < tolerance, (mock, difference)

for mock in ("none", "cancel"):
    # measured below 1e-11, so the fits of the controls above are compared with zero
    assert np.max(np.abs(exact[mock]["reduced"])) < 1.0e-8, (mock, exact[mock])

# The rotation of the field is of second order in its shears (1.0e-4 here) and is recovered with them. Measured 1e-9.
omega_exact = exact["field"]["omega"] / (1.0 - exact["field"]["kappa"])
omega_fit = fits["field", "five"]["parameters"][OMEGA]
assert abs(omega_exact) > 5.0e-5, omega_exact
assert abs(omega_fit - omega_exact) < 1.0e-6, (omega_fit, omega_exact)

# The `A_los` of full multi-plane ray tracing has no rotation. Measured below 1e-11, and 1e-4 without the transpose of
# A_od, which the shear alone is too insensitive to show.
for mock in ("points", "halos"):
    assert abs(exact[mock]["omega"]) < 1.0e-8, (mock, exact[mock]["omega"])

"""
__Reduced Shear__

The convergence of the halos is 0.115, so their reduced and unreduced shears differ by more than the error of the fit.
"""
halos_fit = fits["halos", "five"]["shear"]
halos = exact["halos"]

# measured 3.3e-3
assert np.max(np.abs(halos_fit - halos["gamma"])) > 2.0e-3, (halos_fit, halos)

# measured 4.2e-6
difference = np.max(np.abs((1.0 - halos["kappa"]) * halos_fit - halos["gamma"]))
assert difference < 5.0e-5, difference

"""
__Noisy Data__

The fit of one noisy data set, in units of its own errors.
"""
noisy_fit = fits["halos, noisy", "five"]
pulls = (noisy_fit["shear"] - halos["reduced"]) / noisy_fit["shear_errors"]
reduced_chi_squared = noisy_fit["chi_squared"] / noisy_fit["degrees_of_freedom"]
print(f"noisy: pulls {np.round(pulls, 2)}, reduced chi^2 {reduced_chi_squared:.3f}")

assert np.max(np.abs(pulls)) < 3.0, pulls  # measured 0.28 and 0.39

# The scatter expected for about 2400 degrees of freedom is 0.03. Measured 1.010.
assert abs(reduced_chi_squared - 1.0) < 0.1, reduced_chi_squared

"""
__Prediction Order__

The prediction is correct to first order in the masses, so its error is of second order and falls by four when they are
halved. The terms of third order move the measured ratios to 3.6 and 3.8 for the points and 4.1 and 4.0 for the halos.
"""
for name, errors in prediction_errors.items():
    ratios = np.array(errors[:-1]) / np.array(errors[1:])
    assert np.all((ratios > 3.5) & (ratios < 4.5)), (name, ratios)

"""
__Two-Parameter Limit__

With only `shear_los` the field is an `ExternalShear`. The log likelihoods agree at the truth and at a point where the
fit is poor. Measured identical.
"""
poor_parameters = external_parameters + 0.1 * SCALE[:TOTAL_TWO_PARAMETER]

log_likelihoods = []
for parameters in (external_parameters, poor_parameters):
    log_likelihood_field, log_likelihood_shear = (
        al.FitImaging(dataset=datasets["external"], tracer=tracer).log_likelihood
        for tracer in (
            model_tracer_from(parameters),
            external_shear_tracer_from(parameters),
        )
    )
    log_likelihoods.append(log_likelihood_shear)
    assert abs(log_likelihood_field - log_likelihood_shear) < 1.0e-6, (
        log_likelihood_field,
        log_likelihood_shear,
    )

# The second point is far from the best fit. Measured 4.7e4.
assert log_likelihoods[0] - log_likelihoods[1] > 100.0, log_likelihoods

# measured 1.8e-9
assert difference_from("external", "two") < 5.0e-5, difference_from("external", "two")

"""
__Foreground Shear__

A two-parameter fit describes the lens as distorted by the foreground, so its ellipticity changes and its line-of-sight
shear hardly does. The first component of the ellipticity is 0.1, and the foreground shear is 0.015.
"""
ell_comps_two = fits["field", "two"]["parameters"][ELL_COMPS]
ell_comps_fixed = fits["field", "fixed od"]["parameters"][ELL_COMPS]

# measured 0.044
assert TRUTH[ELL_COMPS][0] - ell_comps_two[0] > 0.03, ell_comps_two

# measured 4.7e-4
assert difference_from("field", "two") < 1.0e-3, difference_from("field", "two")

# measured 1.8e-4, which is the effect of the rotation that this fit leaves out
difference = np.max(np.abs(ell_comps_fixed - TRUTH[ELL_COMPS]))
assert difference < 5.0e-4, difference

# measured 1.1e-4
assert difference_from("field", "fixed od") < 3.0e-4, difference_from(
    "field", "fixed od"
)

"""
__Mass Sheet Frame Recovery__

The relation derived above recovers the physical shear. Without its foreground term the shear is wrong by the size of
the foreground shear. The mass of the lens agrees with that of the fit without the frame.
"""
# measured 1.7e-9
assert difference_from("field", "five, frame") < 5.0e-5, difference_from(
    "field", "five, frame"
)

# measured 1.5e-2
difference = np.max(np.abs(frame_shear_without_od - exact["field"]["reduced"]))
assert difference > 1.0e-2, difference

# `mass_scale` is the Einstein radius of the physical lens, as that of the profile is one. Measured 3e-14.
mass_frame = frame.mass_scale / frame_one_minus_kappa
mass_five = fits["field", "five"]["parameters"][MASS]
assert abs(mass_frame - mass_five) < 1.0e-5, (mass_frame, mass_five)

print(f"[time] {time.perf_counter() - _START:.1f}s")
