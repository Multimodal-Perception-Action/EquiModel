# EquiModel

**Gentle Object Placement through Local Equilibrium Identification**

Xiantao Lin, Zejian Kang, Zekai Chen, Zhao Shu, Fan Zhang, Xiangru Huang

[Paper](https://arxiv.org/abs/2612.09872) · [Solver](equimodel/solver.py) · [Simulation](equimodel/simulation/run.py) · [Evaluation](results/README.md)

A gripper can hold a spoon still even when it would roll on release. How can a robot tell whether the table will keep the spoon in place?

EquiModel starts from a support pose estimated from depth and wrist measurements. While the gripper still holds the object, the robot tilts it slightly in two directions and brings the table load back near the same value. The changes in holding moment reveal which way the support tends to turn the object. A local model guides the next correction. Each achieved tilt and measured moment updates that model as the contacts move.

## Quick start

Use Python 3.11 in a fresh virtual environment. Run the commands below from the repository root.

```bash
git clone https://github.com/Multimodal-Perception-Action/EquiModel.git
cd EquiModel
python -m pip install .
python -m examples.replay
```

The replay checks the solver against a recorded flashlight placement. It verifies each proposed tilt before returning the corresponding measured response and checks the final fitted curvature. Expect 30 solver measurements, one final measurement and the status `joint_restoring_root`. This path only needs NumPy.

### Run a placement in MuJoCo

```bash
python -m pip install ".[simulation]"
python -m equimodel.simulation.run --audit trial.json
```

The headless example starts with a Panda holding an asymmetric two-box tool. The robot collects depth views and wrist measurements, selects a reachable support, lowers the object, refines the pose, opens the fingers and withdraws. The simulated grasp uses a weld constraint while closed. The example includes its own object and robot assets and needs no external dataset.

The command prints a JSON summary. `impact_N` measures peak excess force, and `motion_mm` measures the largest displacement of an object surface point during the first 0.5 seconds after release. `completed` records the physical outcome. `solver` records how local refinement stopped. Use a fresh filename for each optional audit.

### Run the three ablations

```bash
python -m equimodel.simulation.run --variant no_contact_model
python -m equimodel.simulation.run --variant diagonal_response
python -m equimodel.simulation.run --variant one_shot
```

These commands use the same bundled tool and initial pose. The [evaluation notes](results/README.md) describe the corresponding comparisons on the paper's 900 starts.

### Inspect the paper results

```bash
python -m results.summarize
python -m unittest discover -s tests -v
```

The paper reports the following measurements in MuJoCo across 30 objects in ten categories.

| Method | Completed | Mean peak excess force (N) | Mean shell displacement (mm) |
|:--|--:|--:|--:|
| EquiModel | 900 / 900 | 0.134 | 0.070 |
| Single model update | 900 / 900 | 1.438 | 1.894 |
| No contact refinement | 900 / 900 | 1.596 | 1.937 |
| Independent tilt axes | 900 / 900 | 0.131 | 0.070 |

The main reductions in mean motion come from repeated refinement. Coupling the axes had little effect on the mean and reduced the largest observed displacement from 3.002 to 0.797 mm.

The summary script recomputes Tables I and II from the archived measurements and reads the three ablation rows of Table III from aggregate data. The release includes the EquiModel controller, the three solver variants and a standalone example. Repeating the original 900 simulations requires additional MolmoSpaces assets and initial states. Third-party baseline code and the original scenes are excluded.

## Code guide

| Start here | What to look for |
|:--|:--|
| [Local solver](equimodel/solver.py) | Weighted two-axis fit, curvature uncertainty, bounded corrections and stopping rules |
| [Support selection](equimodel/simulation/support_selection.py) | Depth and center-of-mass estimates, support candidates and reachability |
| [Matched load](equimodel/simulation/matched_load.py) | Height adjustment, moment compensation and encoder feedback |
| [Execution](equimodel/simulation/run.py) | Held reset, sensing, motion, release and scoring |
| [Integration guide](docs/controller.md) | Coordinate conventions, callbacks, diagnostics and custom workpieces |
| [Flashlight replay](examples/replay.py) | Closed-loop decisions with recorded measurements |

## Citation

```bibtex
@article{lin2026equimodel,
  title   = {{EquiModel}: Gentle Object Placement through Local Equilibrium Identification},
  author  = {Lin, Xiantao and Kang, Zejian and Chen, Zekai and Shu, Zhao and Zhang, Fan and Huang, Xiangru},
  journal = {arXiv preprint arXiv:2612.09872},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.09872}
}
```

## License

EquiModel code and original examples are released under the [MIT License](LICENSE). The bundled Panda model retains its upstream Apache-2.0 license. See [third-party notices](THIRD_PARTY.md).
