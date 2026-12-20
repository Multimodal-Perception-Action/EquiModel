<h1 align="center">EquiModel</h1>

<p align="center">
  <strong>Gentle Object Placement through<br>Local Equilibrium Identification</strong>
</p>

<p align="center">
  Xiantao Lin, Zejian Kang, Zekai Chen, Zhao Shu, Fan Zhang, Xiangru Huang
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.09872"><img src="media/badges/arxiv.svg" alt="arXiv 2612.09872" height="24"></a>
  <a href="#simulation"><img src="media/badges/simulation.svg" alt="MuJoCo simulation" height="24"></a>
  <a href="#results"><img src="media/badges/evaluation.svg" alt="Evaluation on 900 starts" height="24"></a>
  <a href="LICENSE"><img src="media/badges/license.svg" alt="MIT license" height="24"></a>
</p>

<p align="center">
  <a href="#demo">Demo</a> &nbsp;·&nbsp;
  <a href="#installation">Start</a> &nbsp;·&nbsp;
  <a href="#simulation">Run</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/pdf/2612.09872">PDF</a> &nbsp;·&nbsp;
  <a href="#citation">Cite</a>
</p>

---

## Demo

Two archived MuJoCo trials compare an **earlier version of EquiModel** with two adapted baselines. In each trial, all three methods start from the same grasp and pose. The views align at release (0 ms).

<p align="center">
  <a href="https://raw.githubusercontent.com/Multimodal-Perception-Action/EquiModel/main/media/release-comparison.mp4"><img src="media/release-comparison.gif" alt="Two slow-motion replays of Static Robustness, Placeability and EquiModel. The plot tracks peak displacement during the first half-second after release." width="100%"></a>
</p>

The curves track the largest displacement of any point on the object's surface since release. The vertical scale changes between trials.

<p align="center">
  <a href="https://raw.githubusercontent.com/Multimodal-Perception-Action/EquiModel/main/media/release-comparison.mp4">4K video</a> &nbsp;·&nbsp;
  <a href="#results">Final results</a> &nbsp;·&nbsp;
  <a href="THIRD_PARTY.md#demo-credits">Credits</a>
</p>

## Overview

**Will the object stay still when the gripper opens?** A gripper can hold a spoon steady even when it would roll on the table. EquiModel uses depth and wrist measurements to choose an initial pose, then tests how the table supports the object while the fingers are still closed.

<p align="center">
  <a href="media/method.pdf"><img src="media/method.png" alt="EquiModel observes the object during a wrist sweep, selects a reachable support, identifies a local equilibrium under load, then opens the gripper and withdraws." width="100%"></a>
</p>

The robot tilts the object slightly about two axes while keeping the load on the table nearly constant. A local model relates each tilt to the change in holding moment. After each correction, the robot uses the **achieved tilt and measured moment** to update the model and choose its next move.

<p align="center">
  <a href="docs/controller.md">Method details</a> &nbsp;·&nbsp;
  <a href="media/method.pdf">Figure PDF</a> &nbsp;·&nbsp;
  <a href="equimodel/solver.py">Solver</a>
</p>

## Installation

Use Python 3.11 in a fresh virtual environment. The solver and recorded replay require only NumPy.

```bash
git clone https://github.com/Multimodal-Perception-Action/EquiModel.git
cd EquiModel
python -m pip install .
python -m examples.replay
```

The [flashlight replay](examples/replay.py) checks each proposed tilt against a recorded trial before returning the measured response. Expect 30 solver measurements, one final measurement and the status `joint_restoring_root`.

## Simulation

Run a complete placement with the bundled Panda arm and an asymmetric two-box tool. The simulation runs headlessly and includes all assets for this example.

```bash
python -m pip install ".[simulation]"
python -m equimodel.simulation.run --audit trial.json
```

The robot starts with the tool in hand, selects a support, transfers the load, adjusts the pose and withdraws. A weld constraint secures the object while the fingers are closed. Use a new filename for each optional audit.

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

## Results

EquiModel completed **900/900 placements** across 30 objects in MuJoCo, with **0.134 N** mean peak excess force and **0.070 mm** mean post-release shell displacement.

<p align="center">
  <a href="media/placement.png"><img src="media/placement.png" alt="A held gamepad rotates toward a new support. The upper comparison shows release and peak motion on one start. The lower bars show the mean effects of contact refinement." width="100%"></a>
</p>

On this gamepad start (`A13_g01_p06`), the shell moved 104.732 mm with Diff. Contact Dynamics and 0.046 mm with EquiModel. The bars show averages over all 900 starts with and without contact refinement.

### What changes with refinement?

All four variants completed the same 900 starts.

| Variant | Mean peak excess force (N) ↓ | Mean motion (mm) ↓ | Max motion (mm) ↓ |
| :--- | ---: | ---: | ---: |
| No contact refinement | 1.596 | 1.937 | 31.891 |
| Single model update | 1.438 | 1.894 | 32.106 |
| Independent tilt axes | **0.131** | **0.070** | 3.002 |
| EquiModel | 0.134 | **0.070** | **0.797** |

Repeated updates reduced mean motion from 1.894 to 0.070 mm. Coupling the tilt axes had little effect on the mean but reduced the largest displacement from 3.002 to 0.797 mm.

### Comparison with five adapted baselines

<p align="center">
  <a href="media/outcomes.png"><img src="media/outcomes.png" alt="Distributions of peak excess force and release motion for six methods, with a heatmap of mean motion across ten object categories." width="100%"></a>
</p>

The curves include all valid measurements, including failed attempts. Farther left means less force or motion at the same percentile. The heatmap shows mean displacement by object category.

<p align="center">
  <a href="results/README.md">Protocol</a> &nbsp;·&nbsp;
  <a href="results/placements.csv">Per-start data</a> &nbsp;·&nbsp;
  <a href="results/ablations.csv">Ablations</a>
</p>

## Reproducing the tables

```bash
python -m results.summarize
```

The script recomputes Tables I and II from 5,400 archived records. For Table III it recomputes the full-method row and reads the other three rows from archived summaries. The original 900 simulations require additional MolmoSpaces assets and initial states. The repository excludes those scenes and third-party baseline implementations.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Citation

If you use EquiModel in your research, please cite our [paper](https://arxiv.org/abs/2612.09872). [Download BibTeX](CITATION.bib).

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
