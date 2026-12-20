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

The [release comparison](media/release-comparison.mp4) and its [animated preview](media/release-comparison.gif)
show the same two archived MuJoCo trials, `B06_g00_p13` and `B06_g00_p09`.
The plots use the measurements recorded with each replay. The EquiModel
controller in these recordings predates the version evaluated in the
[paper results](results/README.md).

The workpiece is [Wantage Hoard Bronze Age Palstave WG 1867](https://sketchfab.com/3d-models/wantage-hoard-bronze-age-palstave-wg-1867-d9d4e6c1b35a489a90e4d0d186f8bfe0)
by [MicroPasts](https://blog.micropasts.org/data-centre/), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and sourced through
[MolmoSpaces](https://huggingface.co/datasets/allenai/molmospaces).
The simulation footage was cropped, color graded and synchronized at release.
Both videos show the original trajectories at 0.15× speed with displacement
curves added. Each trial ends with a brief hold at 500 ms.
