# Integrating the controller

## What the robot measures

The geometric planner proposes a reachable support and estimates the center of mass using depth views and wrist measurements made in the air. During placement the robot transfers the load to the table with its fingers closed. The loaded refinement stage uses two components of the compensated holding moment in a horizontal tilt basis.

For small tilts, the model is

$$
g(x) \simeq b + H(x-x_0), \qquad H=H^\top.
$$

Here, $g$ is the projected holding moment divided by the normal load. Its units are metres. The off-diagonal entry describes how tilt about one axis changes the moment about the other. At a single pose a near-zero moment is compatible with both a stable rest and an unstable balance. The change in moment under tilt helps distinguish them.

The controller matches the load across probes because dividing by the total force leaves the load distribution among contacts unknown. The simulation adjusts height to bring the measured support close to the estimated weight. The load match has a finite adjustment budget. Check `N_over_W` in the audit to see the load that was actually achieved.

## Solver interface

```python
import numpy as np
from equimodel import solve

steps = np.array([0.006, 0.012])  # radians per command unit
scale = steps / np.sqrt(np.prod(steps))
target = np.array([0.35, -0.4])
H = np.array([[0.006, 0.001], [0.001, 0.003]])

def sample(command):
    # Synthetic example with an 8% tracking error.
    achieved = 0.92 * command
    g = H @ ((achieved - target) * scale)
    return achieved, g

def permitted(command):
    return np.linalg.norm(command) < 2.0

selected, info = solve(sample, permitted, steps, height=0.03, depth=1e-4, pitch=5e-4)
print(selected * steps, info["status"])
```

- `command` and `achieved` are two-component absolute tilts relative to the initial support orientation, expressed in per-axis probe units. Multiply by `steps` to recover radians. Hold the basis fixed throughout a solve.
- `permitted(command)` checks path feasibility without moving. `sample(command)` executes a permitted tilt, adjusts the load, waits for the reading and returns the achieved tilt and normalized holding moment. It can return `None` when no contact measurement is available.
- `height` is estimated COM height above the support, `depth` is depth resolution and `pitch` is the point-cloud voxel size. All three use metres.
- `solve` internally expresses both tilts on a shared angular scale before fitting a symmetric response. When calling `fit_response` separately, convert encoder readings with `achieved * scale` and use a center in the same coordinates.
- The solver returns a **selected command**. The last measurement may have been a rejected trial. The caller must execute the selected command, remeasure and check opening clearance.

## How refinement proceeds

The initial probes tilt and return along two directions. The solver fits up to 12 recent observations with more weight near the current measured pose. It scales the correction by the magnitude of the curvature along each principal direction and limits the step. When a trial brackets a directional zero, the solver can refine that interval. A new pose contributes a measurement to the next fit. A weakly identified direction can trigger an extra probe.

| Diagnostic | Meaning |
|:--|:--|
| `keep_pose` | The execution layer retained the geometric pose without entering the local solver. |
| `joint_restoring_root` | Predicted shell travel is small and the estimated curvature is reliably positive in both directions. |
| `joint_support_unresolved` | The bounded solve returned its last accepted command without confirming a restoring root. |
| `joint_no_contact` | No usable initial contact observation was available to the solver. |

Physical completion is measured separately after execution. The simulation checks the grasp through first contact, robot–table collision and a complete post-release measurement window. An opening clearance check can revert the selected tilt before the gripper opens. The simulation is designed for a horizontal table and a fixed grasp. Hardware use requires separate sensing, motion and safety validation.

## Use another workpiece

Copy the entire [tool directory](../equimodel/simulation/assets/tool) and edit the copy. Keep all assets in a consistent object frame and use SI units.

| File | Contents |
|:--|:--|
| `case.json` | Case identifier, starting pose indices, object transform in the TCP frame and two jaw positions |
| `fixture.json` | Grasp anchor coordinates and long-axis index |
| `model.xml` | Inertial pose, mass and full inertia tensor |
| `geometry.xml`, `visual.obj` | Mesh declaration and triangular surface for the depth sensor and motion metric |
| `object_geoms.xml` | Visual and collision geoms for MuJoCo |

Use trusted, local asset files. The CLI builds a held reset and checks its feasibility before running the controller.

```bash
python -m equimodel.simulation.run --case path/to/tool/case.json
```

For a saved numerical reset, pass `--snapshot` with a state produced by `prepare_start` for the same case, asset path and MuJoCo version. The simulator checks the reset fingerprint before execution.
