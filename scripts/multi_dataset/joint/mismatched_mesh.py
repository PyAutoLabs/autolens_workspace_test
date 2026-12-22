"""
Joint Inversion: Mismatched Meshes
==================================

The exposures of a joint fit are solved for one source, so their inversions must use one source-plane mesh. A joint
inversion of inversions on different meshes must raise an `InversionException` instead of adding up curvature matrices
whose rows are different source pixels.

    python scripts/multi_dataset/joint/mismatched_mesh.py

__Env__

Test-harness configuration (PyAutoHands docs/env_profile_redesign.md §10). The meshes are laid over the full mask.

ENV: full_datasets
"""

import autoarray as aa
import autolens as al

import joint_util as util

dataset_model_list = util.dataset_model_list_from(total=2)
dataset_list = util.dataset_list_from(dataset_model_list=dataset_model_list)
adapt_images = util.adapt_images_from(dataset=dataset_list[0])

model = util.joint_model_from(
    adapt_images=adapt_images, dataset_model_list=dataset_model_list
)
instance = model.instance_from_prior_medians()

fit = util.joint_analysis_from(dataset_list, adapt_images, model).fit_from(
    instance=instance
)


def inversion_from(index, adapt_images):
    """The inversion of one exposure fitted on its own, with the mesh of `adapt_images`."""
    lens, _ = instance.datasets[index].galaxies
    source = al.Galaxy(redshift=1.0, pixelization=util.pixelization_from(adapt_images))

    return al.FitImaging(
        dataset=dataset_list[index],
        tracer=al.Tracer(galaxies=[lens, source]),
        dataset_model=dataset_model_list[index],
        adapt_images=al.AdaptImages(
            galaxy_image_plane_mesh_grid_dict={
                source: adapt_images.galaxy_name_image_plane_mesh_grid_dict[
                    util.SOURCE_PATH
                ]
            }
        ),
    ).inversion


"""
__One Mesh__

The inversions of the joint fit share its mesh, so they can be joined again and give the same solution.
"""
joint = aa.JointInversion(
    inversion_list=fit.inversion.inversion_list, plan=fit.solve_plan
)
assert abs(joint.reconstruction - fit.inversion.reconstruction).max() < 1.0e-8

"""
__Different Meshes__

In the first case the second exposure has vertices in other places, and in the second it has fewer of them.
"""
moved = al.AdaptImages(
    galaxy_name_image_dict=adapt_images.galaxy_name_image_dict,
    galaxy_name_image_plane_mesh_grid_dict={
        util.SOURCE_PATH: al.DatasetModel(
            grid_offset=(0.02, 0.0)
        ).transformed_grid_from(
            adapt_images.galaxy_name_image_plane_mesh_grid_dict[util.SOURCE_PATH]
        )
    },
)
fewer = util.adapt_images_from(dataset=dataset_list[0], mesh_shape=(18, 18))

for name, other in (("moved vertices", moved), ("fewer vertices", fewer)):
    inversion_list = [
        inversion_from(index=0, adapt_images=adapt_images),
        inversion_from(index=1, adapt_images=other),
    ]

    try:
        aa.JointInversion(inversion_list=inversion_list, plan=fit.solve_plan)
    except aa.exc.InversionException as e:
        print(f"{name}: raised InversionException: {e}")
    else:
        raise AssertionError(
            f"{name}: a joint inversion of different meshes did not raise"
        )

print("Joint inversions of mismatched meshes raise.")
