# Reproducing the reported comparisons

From the repository root, run `python -m results.summarize`. This uses only the Python standard library. Run `python -m unittest discover -s tests` to check the rounded entries against the paper.

## Tables I and II

[placements.csv](placements.csv) contains six methods on the same 900 simulated starts. Each case combines an object identifier, a grasp identifier and a pose identifier. The cohort has ten categories, three objects per category and 30 starts per object. The five baselines are the adaptations evaluated in the EquiModel paper.

| Column | Definition |
|:--|:--|
| `method` | Method identifier. The display labels are in [summarize.py](summarize.py). |
| `case` | Shared start identifier. The prefix before `_g` identifies the object. |
| `category` | Object category used in aggregation. |
| `completed` | Physical completion indicator. |
| `impact_N` | Peak excess normal force in newtons. |
| `motion_mm` | Maximum displacement of an object shell point from its position at release, in millimetres, over the following 0.5 seconds. |

For Table I, count completions over all 900 starts. For each outcome, retain every available measurement, including failed attempts. An empty field denotes a missing measurement. Average first within each object with measurements, then across those objects within each category, then across categories. This matters when a method has no measurements for an entire object.

Table II compares both outcomes on a common set of 644 starts with complete measurements for every method. The final column restricts the comparison to the 335 starts completed by all six. A win requires a strictly lower value on that start. Joint wins require both inequalities on the same start.

## Table III

The full row is computed from [placements.csv](placements.csv). The remaining rows in [ablations.csv](ablations.csv) are archived summary statistics over the same 900 starts. They include means and maxima. The repository does not contain individual trial records for the three ablations.

| Simulation option | Change relative to the full solver |
|:--|:--|
| `no_contact_model` | Keep the initial geometric pose and omit tilt refinement. |
| `diagonal_response` | Refit with the cross-axis coefficient constrained to zero. |
| `one_shot` | Fit after the initial probes and take at most one model-guided correction. |

The simulations share the same acquisition, support planning, transfer and withdrawal code. Run the [standalone example](../README.md#run-the-three-ablations) to compare their behavior on a new workpiece.

## Scope of the checks

The repository includes a [recorded flashlight trial](../examples/flashlight.json) from a solve that met the restoring-root criterion. It illustrates the model update. In the replay, the command is checked before the next measurement is read. A nominal COM height of 30 mm initializes the solver and sets the curvature floor. The archived data supply the two probe scales, encoder readings, normalized moments and reference curvature. The final remeasurement is excluded when checking the last fit.

The released controller was compared with the frozen research implementation on five held starts covering a hammer, flashlight, fork, spoon and drill. Commands, measured response, termination and outcome metrics matched within numerical tolerance on the same machine. Re-running a contact simulation across machines can change its trajectory. The archived tables preserve the measurements from the original evaluation.
