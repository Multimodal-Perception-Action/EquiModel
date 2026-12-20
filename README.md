<h1 align="center">EquiModel</h1>

<p align="center">
  <strong>Gentle Object Placement through Local Equilibrium Identification</strong>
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
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Run</a> &nbsp;·&nbsp;
  <a href="#citation">Cite</a>
</p>

## Demo

**Watch the gripper change direction before it opens.** In this MuJoCo trial, the arm tilts the gamepad to 3.00°. When the holding moment reverses, the arm tilts back to 2.15° and makes smaller corrections.

<p align="center">
  <a href="https://raw.githubusercontent.com/Multimodal-Perception-Action/EquiModel/main/media/tilt-refinement.mp4"><img src="media/tilt-refinement.webp" alt="The closed gripper probes two tilt axes and adjusts a gamepad using wrist feedback. The tilt reaches 3.00 degrees, reverses to 2.15 degrees and settles near 2.50 degrees before the fingers open." width="100%"></a>
</p>

In the 6× close-up, the gold dot follows the fingertip and the dashed line marks its initial position. Tilt is measured from the gamepad's first loaded pose. Playback speed varies.

<p align="center">
  <a href="https://raw.githubusercontent.com/Multimodal-Perception-Action/EquiModel/main/media/tilt-refinement.mp4">Video (MP4)</a> &nbsp;·&nbsp;
  <a href="#same-gamepad-same-start">Side-by-side comparison</a> &nbsp;·&nbsp;
  <a href="THIRD_PARTY.md#demo-credits">Credits</a>
</p>

## Method

A gripper can keep a tool from rolling even when the table carries its full weight. EquiModel estimates shape and center of mass from depth and wrist measurements to choose an initial pose. The robot then tilts the tool slightly about two axes while keeping the load on the table nearly constant.

<p align="center">
  <a href="media/method.pdf"><img src="media/method.png" alt="EquiModel observes the object during a wrist sweep, selects a reachable support, identifies a local equilibrium under load, then opens the gripper and withdraws." width="100%"></a>
</p>

EquiModel fits a local relation between tilt and holding moment to choose the direction and size of each correction. After each step, the robot updates the fit using the **achieved tilt and measured moment**.

<p align="center">
  <a href="docs/controller.md">Controller guide</a> &nbsp;·&nbsp;
  <a href="media/method.pdf">Figure PDF</a> &nbsp;·&nbsp;
  <a href="equimodel/solver.py">Solver</a>
</p>

## Results

The final EquiModel controller completed **900/900 placements** across 30 objects in MuJoCo. Mean peak excess force was **0.134 N** and mean post-release shell displacement was **0.070 mm**.

### Comparison with five adapted baselines

<p align="center">
  <a href="media/outcomes.png"><img src="media/outcomes.png" alt="Distributions of peak excess force and release motion for six methods, with a heatmap of mean motion across ten object categories." width="100%"></a>
</p>

The curves include all valid measurements, even from failed attempts. Farther left means less force or motion at the same percentile. The heatmap shows mean displacement by object category on a logarithmic color scale.

### Same gamepad, same start

**Watch when the gamepad moves.** EquiModel changes the tilt while the fingers are closed. In the adapted Diff. Contact Dynamics replay, the gamepad rocks after release.

<p align="center">
  <a href="https://raw.githubusercontent.com/Multimodal-Perception-Action/EquiModel/main/media/gamepad-comparison.mp4">
    <picture>
      <source media="(max-width: 760px)" srcset="media/gamepad-comparison-tall.webp">
      <img src="media/gamepad-comparison.webp" alt="Paired MuJoCo replay. Both placements complete. In the first half-second after release, peak surface displacement reaches 4.938 mm for adapted Diff. Contact Dynamics and 0.037 mm for EquiModel." width="100%">
    </picture>
  </a>
</p>

The 6× views follow the fingertip before release, then the gamepad. The dashed outlines reset at release. This example pairs a local baseline rerun with the archived EquiModel trial. [Replay details](THIRD_PARTY.md#gamepad-comparison) · [Full video](https://raw.githubusercontent.com/Multimodal-Perception-Action/EquiModel/main/media/gamepad-comparison.mp4)

Earlier controller demos on a different tool &nbsp;·&nbsp; [Placeability comparison](media/release-comparison.gif) &nbsp;·&nbsp; [Three methods in 4K](https://raw.githubusercontent.com/Multimodal-Perception-Action/EquiModel/main/media/release-comparison.mp4)

### What changes with refinement?

<p align="center">
  <a href="media/placement.png"><img src="media/placement.png" alt="A held gamepad rotates toward a new support. The upper comparison shows release and peak motion on one start. The lower bars show the mean effects of contact refinement." width="100%"></a>
</p>

The gamepad example (`A13_g01_p06`) shows how a change in tilt shifts the support region. The bars compare placement with and without contact refinement across all 900 starts.

<details>
<summary><strong>Compare all four controller variants</strong></summary>

All four variants completed every placement. Repeated updates reduced mean motion. Coupling the tilt axes had little effect on the mean but reduced the largest displacement.

| Variant | Mean peak excess force (N) ↓ | Mean motion (mm) ↓ | Max motion (mm) ↓ |
| :--- | ---: | ---: | ---: |
| No contact refinement | 1.596 | 1.937 | 31.891 |
| Single model update | 1.438 | 1.894 | 32.106 |
| Independent tilt axes | **0.131** | **0.070** | 3.002 |
| EquiModel | 0.134 | **0.070** | **0.797** |

</details>

<p align="center">
  <a href="results/README.md">Protocol</a> &nbsp;·&nbsp;
  <a href="results/placements.csv">Per-start data</a> &nbsp;·&nbsp;
  <a href="results/ablations.csv">Ablations</a>
</p>

## Quick start

Use Python 3.11 in a fresh virtual environment. The [flashlight replay](examples/replay.py) needs only NumPy.

```bash
git clone https://github.com/Multimodal-Perception-Action/EquiModel.git
cd EquiModel
python -m pip install .
python -m examples.replay
```

The replay checks each proposed tilt against a recorded trial. Expect 30 solver measurements, one final measurement and the status `joint_restoring_root`.

### Simulation

Run a headless placement with the bundled Panda arm and an asymmetric two-box tool. A weld constraint holds the tool while the fingers are closed.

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

### Reproducing the tables

```bash
python -m results.summarize
python -m unittest discover -s tests -v
```

The summary script recomputes Tables I and II and the full-method row of Table III from 5,400 records. It reads the other three rows from archived summaries. The tests check the reported values against the paper.

Rerunning the original simulations requires the MolmoSpaces assets, starting states and third-party baseline implementations.

## Citation

[Paper PDF](https://arxiv.org/pdf/2612.09872) · [Download BibTeX](CITATION.bib)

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
