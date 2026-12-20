# Third-party materials

## Franka Emika Panda

The simulation includes a subset of the [Franka Emika Panda model from MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/eea4c7431b63da8278b0ff31638e0b0e941cec0e/franka_emika_panda).
The upstream model is distributed under the [Apache License, Version 2.0](equimodel/simulation/assets/PANDA_LICENSE).

The archive `equimodel/simulation/assets/panda_collision.zip` contains the robot XML,
the required collision meshes and the upstream license. The visual meshes are
omitted. The simulation loads the model in memory, removes visual elements,
configures contacts and actuation, and adds the table, wrist sensor and object.
The upstream license applies to these robot model files.

## Evaluation assets

The paper uses objects from MolmoSpaces. The repository contains numerical
measurements from the authors' simulations. It excludes third-party object
meshes, archived scenes, trained model weights and baseline implementations.
The two-box workpiece in `equimodel/simulation/assets/tool/` is a separate example
constructed for this repository.

## Demo credits

### Gamepad comparison

The [homepage demo](README.md#demo) shows the same trial in wide and portrait
layouts. Both controllers start from the same held state (`A13_g01_p11`)
and complete the placement. Both views share the same camera and magnification.

The visual mesh and texture are [Gamecube Controller](https://sketchfab.com/3d-models/gamecube-controller-09c0d345ded54435854d42080df4ebb7)
by [kazouzou](https://sketchfab.com/kazouzou), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and sourced through
[MolmoSpaces](https://huggingface.co/datasets/allenai/molmospaces).
The replay uses MuJoCo's renderer and the [Panda scene from MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/blob/main/franka_emika_panda/scene.xml).
For the close-up, the checkerboard plane sits at the recorded tabletop height.
The camera, lighting and surface shading were adjusted for visibility.

The Diff. Contact Dynamics view is a local MuJoCo rerun of the paper's
adapted baseline. The EquiModel view uses recorded gamepad poses and
replays the saved Panda motor commands from the original simulator state.
The baseline rerun reached 4.9377 mm of peak motion, compared with 4.9376 mm
in the [published records](results/placements.csv). Both round to 4.938 mm.
The video uses the rerun's own measurements. The tables use the original records.

The two approaches to release are compressed independently. From 200 ms
before physical separation, the frames use matching time offsets, including
pauses to show the release pose and the first swing. Before release, each
gold dot tracks the same corner of the gripper finger. At separation, the
insets switch to the same point on the gamepad and the dashed outlines
reset. Tilt is the change in gamepad orientation since first contact.
After release, the numbers show the running maximum 3D displacement over
all sampled surface points, measured from separation through 500 ms.

## Archived media credits

The standalone `tilt-refinement` files use the same gamepad mesh, Panda scene
and recorded EquiModel trial. Their tilt reference is the first loaded pose.

The archived `release-comparison.gif` shows one illustrative
MuJoCo start, `B06_g00_p09`, where Placeability and EquiModel chose different
release poses. Dashed lines trace the visible edges of the tool at release.
The loop opens on the outcome, then replays the motion through 650 ms.
Peak motion covers the first 500 ms after release.

The archived `release-comparison.mp4` includes Static Robustness
and a second start, `B06_g00_p13`. Its plots cover the first 500 ms of each
release. Both files use the original measurements from an earlier EquiModel
controller. The [paper results](results/README.md) use the final controller.

The workpiece is [Wantage Hoard Bronze Age Palstave WG 1867](https://sketchfab.com/3d-models/wantage-hoard-bronze-age-palstave-wg-1867-d9d4e6c1b35a489a90e4d0d186f8bfe0)
by [MicroPasts](https://blog.micropasts.org/data-centre/), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and sourced through
[MolmoSpaces](https://huggingface.co/datasets/allenai/molmospaces).
The footage was cropped, color graded and synchronized at physical release.
The original trajectories play at 0.15× speed with brief pauses for comparison.
