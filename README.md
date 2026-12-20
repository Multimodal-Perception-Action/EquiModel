<h1 align="center">EquiModel</h1>

<p align="center">
  <strong>Gentle Object Placement<br>through Local Equilibrium Identification</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.09872"><img src="media/badges/arxiv.svg" alt="arXiv 2612.09872" height="24"></a>
  <a href="#simulate-a-placement"><img src="media/badges/simulation.svg" alt="MuJoCo simulation" height="24"></a>
  <a href="#results-and-data"><img src="media/badges/evaluation.svg" alt="Evaluation on 900 starts" height="24"></a>
  <a href="LICENSE"><img src="media/badges/license.svg" alt="MIT license" height="24"></a>
</p>

<p align="center">
  <a href="#installation">Get&nbsp;started</a> ·
  <a href="#mujoco-demonstration">Demo</a> ·
  <a href="#simulate-a-placement">Simulate</a> ·
  <a href="https://arxiv.org/pdf/2612.09872">Paper&nbsp;PDF</a>&nbsp;·&nbsp;<a href="#citation">Cite</a>
</p>

---

<a name="method"></a>

## Overview

EquiModel helps a robot place unfamiliar rigid objects gently. The robot estimates the object's shape and center of mass from depth images and wrist measurements, then selects an initial pose. With the gripper still closed, it tilts the object slightly about two axes while keeping the load on the table nearly constant.

<p align="center">
  <a href="media/method.pdf"><img src="media/method.png" alt="EquiModel observes the object during a wrist sweep, selects a reachable support, identifies a local equilibrium under load, then opens the gripper and withdraws." width="100%"></a>
</p>

Even an object balanced on an edge can require zero holding moment. EquiModel measures **how the holding moment changes with tilt** to tell whether contact tends to restore the pose. The [solver](equimodel/solver.py) fits a coupled two-axis model to choose the direction and size of each correction. It updates the fit after each step using the achieved tilt and measured moment.

<p align="center">
  <a href="docs/controller.md">Method details</a> &nbsp;·&nbsp;
  <a href="media/method.pdf">High-resolution figure</a>
</p>

<a name="demo"></a>

## MuJoCo demonstration

<p align="center">
  <a href="https://raw.githubusercontent.com/Multimodal-Perception-Action/EquiModel/main/media/gamepad-comparison.mp4">
    <picture>
      <source media="(max-width: 760px)" srcset="media/gamepad-comparison-tall.webp">
      <img src="media/gamepad-comparison.webp" alt="Paired MuJoCo replay. Both placements complete. In the first half-second after release, peak surface displacement reaches 4.938 mm for adapted Diff. Contact Dynamics and 0.037 mm for EquiModel." width="100%">
    </picture>
  </a>
</p>

Both controllers start from the same grasp and pose. **EquiModel adjusts the tilt before release.** With the adapted Diff. Contact Dynamics baseline, the gamepad rocks after the fingers open. The 6× insets track the fingertip before release and the gamepad afterward. [Replay details and credits](THIRD_PARTY.md#gamepad-comparison)

<a name="quick-start"></a>

## Installation

Use Python 3.11 in a fresh virtual environment. The solver and the [recorded trial](#replay-a-recorded-trial) require only NumPy.

```bash
git clone https://github.com/Multimodal-Perception-Action/EquiModel.git
cd EquiModel
python -m pip install .
```

Run the following commands from the repository root.

## Replay a recorded trial

```bash
python -m examples.replay
```

The [flashlight replay](examples/replay.py) checks each proposed tilt against the recorded command before returning the corresponding measurement to the solver. Expect 31 observations (30 during refinement and one final check) and the status `joint_restoring_root`.

<a name="simulation"></a>

## Simulate a placement

Install the simulation dependencies and run a headless placement with the bundled Panda arm and an asymmetric two-box tool. A weld constraint holds the tool while the fingers are closed.

```bash
python -m pip install ".[simulation]"
python -m equimodel.simulation.run --audit trial.json
```

Use a new filename for each audit, or omit `--audit trial.json` to print the result without saving a trace.

<details>
<summary><strong>Read the simulation output</strong></summary>

| Field | Meaning |
| :--- | :--- |
| `completed` | Whether the placement passed the physical execution checks |
| `solver` | How local pose refinement stopped |
| `impact_N` | Peak excess normal force in newtons |
| `motion_mm` | Largest displacement of a shell point during the first 0.5 seconds after release |

Physical completion and convergence to a restoring root are assessed separately. See the [controller guide](docs/controller.md#how-refinement-proceeds) for all stopping conditions.

</details>

<a name="run-the-three-ablations"></a>
<details>
<summary><strong>Run the three ablations</strong></summary>

Each command uses the same bundled tool and starting pose.

```bash
python -m equimodel.simulation.run --variant no_contact_model
python -m equimodel.simulation.run --variant diagonal_response
python -m equimodel.simulation.run --variant one_shot
```

The [variant definitions](results/README.md#table-iii) describe which part of the solver changes in each run.

</details>

<details>
<summary><strong>Use a different workpiece</strong></summary>

Copy the [tool directory](equimodel/simulation/assets/tool) and follow the [workpiece guide](docs/controller.md#use-another-workpiece) to define the grasp, geometry and inertia.

```bash
python -m equimodel.simulation.run --case path/to/tool/case.json
```

</details>

<a name="results"></a>

## Results and data

EquiModel completed **900/900 placements** on 30 objects in MuJoCo. Mean peak excess force was **0.134 N** and mean post-release shell displacement was **0.070 mm**.

<p align="center">
  <a href="media/outcomes.png"><img src="media/outcomes.png" alt="Distributions of peak excess force and release motion for six methods, with a heatmap of mean motion across ten object categories." width="100%"></a>
</p>

The curves compare EquiModel with five adapted baselines using all available measurements, including those from failed attempts. The heatmap shows mean displacement by object category on a logarithmic scale.

<details>
<summary><strong>Compare the full controller with three ablations</strong></summary>

<p align="center">
  <a href="media/placement.png"><img src="media/placement.png" alt="A held gamepad rotates toward a new support. The upper comparison shows release and peak motion on one start. The lower bars show the mean effects of contact refinement." width="100%"></a>
</p>

The inset shows how tilting the gamepad shifts its support region. This trial (`A13_g01_p06`) starts from a different pose than the [demo](#mujoco-demonstration) (`A13_g01_p11`). The bars summarize the effect of contact refinement across all 900 starts.

All four variants completed every placement. Repeated updates reduced mean motion. Coupling the tilt axes had little effect on the mean but reduced the largest displacement.

| Variant | Mean peak excess force (N) ↓ | Mean motion (mm) ↓ | Max motion (mm) ↓ |
| :--- | ---: | ---: | ---: |
| No contact refinement | 1.596 | 1.937 | 31.891 |
| Single model update | 1.438 | 1.894 | 32.106 |
| Independent tilt axes | **0.131** | **0.070** | 3.002 |
| EquiModel | 0.134 | **0.070** | **0.797** |

</details>

```bash
python -m results.summarize
```

This command recomputes Tables I and II and the EquiModel row of Table III from [5,400 placement records](results/placements.csv). The other rows of Table III come from [archived ablation summaries](results/ablations.csv). See the [evaluation protocol](results/README.md) for the metrics and aggregation rules.

Rerunning the original simulations requires the MolmoSpaces assets, starting states and third-party baseline implementations.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover the solver, controller variants and reported table values. The MuJoCo integration checks run when the simulation dependencies are installed.

## Citation

If you use EquiModel in your research, please cite our paper. [Download BibTeX](CITATION.bib).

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
