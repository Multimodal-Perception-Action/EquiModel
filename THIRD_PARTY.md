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
