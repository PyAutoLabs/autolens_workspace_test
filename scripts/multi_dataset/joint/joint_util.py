"""
Joint Inversion: Shared Helper
==============================

The lens, simulated exposures and joint model used by the scripts in this folder. It runs nothing itself.

Each exposure is simulated on a grid transformed by a `DatasetModel`, which is the same transform a fit applies. A fit
with the true `DatasetModel` therefore describes the data to within its noise.
"""

import numpy as np

import autofit as af
import autolens as al

PIXEL_SCALE = 0.1
SHAPE_NATIVE = (70, 70)
MASK_RADIUS = 3.0
SIGNAL_TO_NOISE = 50.0

MESH_SHAPE = (22, 22)
EDGE_PIXELS = 30

GRID_OFFSET = (0.037, -0.052)
GRID_ROTATION_ANGLE = 20.0

SOURCE_PATH = str(("galaxies", "source"))


def galaxies():
    """The true lens and Sersic source."""
    lens = al.Galaxy(
        redshift=0.5,
        mass=al.mp.Isothermal(
            centre=(0.05, -0.03), ell_comps=(0.1, 0.05), einstein_radius=1.2
        ),
    )
    source = al.Galaxy(
        redshift=1.0,
        bulge=al.lp.Sersic(
            centre=(0.08, 0.12),
            ell_comps=(0.1, -0.1),
            intensity=1.0,
            effective_radius=0.2,
            sersic_index=1.0,
        ),
    )

    return [lens, source]


def dataset_from(dataset_model, psf_sigma, seed):
    """
    An exposure of the lens on the grid transformed by `dataset_model`, with Gaussian noise of a fixed level which
    makes the peak signal-to-noise `SIGNAL_TO_NOISE`.
    """
    grid = al.Grid2D.uniform(
        shape_native=SHAPE_NATIVE, pixel_scales=PIXEL_SCALE, over_sample_size=4
    )

    psf = al.Convolver.from_gaussian(
        shape_native=(11, 11),
        sigma=psf_sigma,
        pixel_scales=PIXEL_SCALE,
        normalize=True,
    )

    image = (
        al.SimulatorImaging(
            exposure_time=1000.0, psf=psf, add_poisson_noise_to_data=False
        )
        .via_tracer_from(
            tracer=al.Tracer(galaxies=galaxies()),
            grid=dataset_model.transformed_grid_from(grid),
        )
        .data.native.array
    )

    image = np.array(image)
    noise = image.max() / SIGNAL_TO_NOISE
    image = image + np.random.default_rng(seed).normal(0.0, noise, image.shape)

    dataset = al.Imaging(
        data=al.Array2D.no_mask(values=image, pixel_scales=PIXEL_SCALE),
        noise_map=al.Array2D.full(
            fill_value=noise, shape_native=SHAPE_NATIVE, pixel_scales=PIXEL_SCALE
        ),
        psf=psf,
    )

    dataset = dataset.apply_mask(
        mask=al.Mask2D.circular(
            shape_native=SHAPE_NATIVE, pixel_scales=PIXEL_SCALE, radius=MASK_RADIUS
        )
    )

    return dataset.apply_over_sampling(
        over_sample_size_lp=4, over_sample_size_pixelization=2
    )


def dataset_model_list_from(total):
    """`total` transforms with different offsets and rotations; the first is the reference, which has neither."""
    return [al.DatasetModel()] + [
        al.DatasetModel(
            grid_offset=(0.037 * (-1) ** i, -0.026 * (1 + i % 3)),
            grid_rotation_angle=3.0 * i,
        )
        for i in range(1, total)
    ]


def dataset_list_from(dataset_model_list):
    """One exposure per transform, each with its own PSF width and noise."""
    return [
        dataset_from(
            dataset_model=dataset_model, psf_sigma=0.08 + 0.01 * (i % 4), seed=i
        )
        for i, dataset_model in enumerate(dataset_model_list)
    ]


def adapt_images_from(dataset, mesh_shape=MESH_SHAPE):
    """Adapt images holding the Delaunay mesh vertices of `dataset`, in its own image-plane frame."""
    mesh_grid = al.image_mesh.Overlay(shape=mesh_shape).image_plane_mesh_grid_from(
        mask=dataset.mask
    )
    mesh_grid = al.image_mesh.append_with_circle_edge_points(
        image_plane_mesh_grid=mesh_grid,
        centre=(0.0, 0.0),
        radius=MASK_RADIUS + PIXEL_SCALE / 2.0,
        n_points=EDGE_PIXELS,
    )

    return al.AdaptImages(
        galaxy_name_image_dict={SOURCE_PATH: dataset.data},
        galaxy_name_image_plane_mesh_grid_dict={SOURCE_PATH: mesh_grid},
    )


def pixelization_from(adapt_images):
    pixels = len(adapt_images.galaxy_name_image_plane_mesh_grid_dict[SOURCE_PATH])

    return al.Pixelization(
        mesh=al.mesh.Delaunay(pixels=pixels - EDGE_PIXELS, zeroed_pixels=EDGE_PIXELS),
        regularization=al.reg.ConstantSplit(coefficient=1.0),
    )


def model_from(adapt_images, dataset_model):
    """
    The model of one exposure: the true lens with a free Einstein radius, whose prior median is the truth, and a
    Delaunay source.
    """
    lens, _ = galaxies()

    mass = af.Model(
        al.mp.Isothermal,
        centre=lens.mass.centre,
        ell_comps=lens.mass.ell_comps,
        einstein_radius=af.UniformPrior(lower_limit=1.1, upper_limit=1.3),
    )

    return af.Collection(
        galaxies=af.Collection(
            lens=af.Model(al.Galaxy, redshift=0.5, mass=mass),
            source=af.Model(
                al.Galaxy, redshift=1.0, pixelization=pixelization_from(adapt_images)
            ),
        ),
        dataset_model=af.Model(
            al.DatasetModel,
            grid_offset=dataset_model.grid_offset,
            grid_rotation_angle=dataset_model.grid_rotation_angle,
        ),
    )


def joint_model_from(adapt_images, dataset_model_list):
    """The exposures share one lens and source, and differ only in their fixed `DatasetModel`."""
    base = model_from(adapt_images=adapt_images, dataset_model=dataset_model_list[0])

    model_list = [base]

    for dataset_model in dataset_model_list[1:]:
        model = base.copy()
        model.dataset_model.grid_offset = dataset_model.grid_offset
        model.dataset_model.grid_rotation_angle = dataset_model.grid_rotation_angle
        model_list.append(model)

    return af.Collection(datasets=af.Collection(*model_list))


def joint_analysis_from(
    dataset_list, adapt_images, model, use_jax=False, band_list=None
):
    """The joint analysis of the exposures, ready to evaluate. The reference exposure gives the mesh to them all."""
    analysis = al.AnalysisImagingJoint(
        dataset_list=dataset_list,
        band_list=band_list,
        adapt_images_list=[adapt_images] + [None] * (len(dataset_list) - 1),
        use_jax=use_jax,
        raise_inversion_positions_likelihood_exception=False,
    )
    analysis.modify_before_fit(paths=None, model=model)

    return analysis


def log_likelihood_from(analysis, model):
    return float(analysis.log_likelihood_function(model.instance_from_prior_medians()))


def jitted_log_likelihood_from(analysis, model):
    """The jitted log likelihood as a function of the parameter vector, and the vector of the prior medians."""
    import jax
    import jax.numpy as jnp

    def func(vector):
        return analysis.log_likelihood_function(
            model.instance_from_vector(vector=vector, xp=jnp)
        )

    return jax.jit(func), jnp.array(model.physical_values_from_prior_medians)


def relative_difference(value, expected):
    return abs(value - expected) / abs(expected)
