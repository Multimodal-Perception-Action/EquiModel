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

### Tilt refinement

The [homepage animation](media/tilt-refinement.webp) and [video](media/tilt-refinement.mp4)
replay the recorded MuJoCo trial `A13_g01_p11` from the [paper evaluation](results/placements.csv).
The gamepad follows its recorded poses. The Panda arm was reconstructed by
replaying the saved motor commands from the same initial simulator state.
Both views share a fixed perspective. The 6× close-up tracks a point on
the outer edge of the gripper finger. The dashed outline shows the same edge
at the start of loaded refinement. Playback compresses measurement windows
and later updates, with pauses at selected poses. The angles are unchanged.

Tilt is the change in gamepad orientation from the start of loaded refinement.
The two holding-moment components switch sign between observations 8 and 9.
The next correction reduces the tilt. The 0.037 mm release measurement is
the largest displacement of a sampled surface point in the first 0.5 seconds.

The visual mesh and texture are [Gamecube Controller](https://sketchfab.com/3d-models/gamecube-controller-09c0d345ded54435854d42080df4ebb7)
by [kazouzou](https://sketchfab.com/kazouzou), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and sourced through
[MolmoSpaces](https://huggingface.co/datasets/allenai/molmospaces).
The replay uses MuJoCo's renderer and the [Panda scene from MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/blob/main/franka_emika_panda/scene.xml).
For the close-up, the checkerboard plane sits at the recorded tabletop height.
The camera, lighting and surface shading were adjusted for visibility.

### Gamepad comparison

The [wide animation](media/gamepad-comparison.webp), [portrait animation](media/gamepad-comparison-tall.webp) and [video](media/gamepad-comparison.mp4)
use the Panda scene and the Gamecube Controller credited above. Both views
share the same camera and magnification. Both controllers start from the
same held state (`A13_g01_p11`) and complete the placement.

The Diff. Contact Dynamics view is a local MuJoCo rerun of the paper's
adapted baseline. The EquiModel view uses the archived trial described
above. The rerun reached 4.9377 mm of peak motion, compared with 4.9376 mm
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

### Release comparisons

The [side-by-side animation](media/release-comparison.gif) shows one illustrative
MuJoCo start, `B06_g00_p09`, where Placeability and EquiModel chose different
release poses. Dashed lines trace the visible edges of the tool at release.
The loop opens on the outcome, then replays the motion through 650 ms.
Peak motion covers the first 500 ms after release.

The [4K comparison](media/release-comparison.mp4) includes Static Robustness
and a second start, `B06_g00_p13`. Its plots cover the first 500 ms of each
release. Both files use the original measurements from an earlier EquiModel
controller. The [paper results](results/README.md) use the final controller.

The workpiece is [Wantage Hoard Bronze Age Palstave WG 1867](https://sketchfab.com/3d-models/wantage-hoard-bronze-age-palstave-wg-1867-d9d4e6c1b35a489a90e4d0d186f8bfe0)
by [MicroPasts](https://blog.micropasts.org/data-centre/), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and sourced through
[MolmoSpaces](https://huggingface.co/datasets/allenai/molmospaces).
The footage was cropped, color graded and synchronized at physical release.
The original trajectories play at 0.15× speed with brief pauses for comparison.
