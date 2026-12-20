"""Compute Tables I and II. Print the archived variant summaries for Table III."""

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
METHODS = {
    "nadeau": "Static Robustness",
    "li": "Diff. Contact Dynamics",
    "wingender": "Placeability",
    "baktash_resting": "Rigid Bodies to Rest",
    "anyplace": "AnyPlace",
    "equimodel": "EquiModel",
}


class Placement(NamedTuple):
    category: str
    completed: bool
    force: float | None
    motion: float | None


def measurement(value):
    if not value:
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"Invalid measured value {value!r}")
    return number


def read_placements(path=HERE / "placements.csv"):
    """Enforce one measured or explicitly missing outcome per method and start."""
    trials = {method: {} for method in METHODS}
    categories = {}
    with path.open(encoding="ascii", newline="") as source:
        for row in csv.DictReader(source):
            method, case = row["method"], row["case"]
            if method not in trials or case in trials[method] or "_g" not in case:
                raise ValueError(f"Unknown method, invalid start or duplicate {method}/{case}")
            obj = case.split("_g")[0]
            category = row["category"]
            if not category or categories.setdefault(obj, category) != category:
                raise ValueError(f"Inconsistent category for {obj}")
            if row["completed"] not in {"True", "False"}:
                raise ValueError(f"Missing completion indicator for {method}/{case}")
            trials[method][case] = Placement(
                category,
                row["completed"] == "True",
                measurement(row["impact_N"]),
                measurement(row["motion_mm"]),
            )
    cases = trials["equimodel"].keys()
    counts = Counter(case.split("_g")[0] for case in cases)
    if (
        len(counts) != 30
        or set(counts.values()) != {30}
        or any(t.keys() != cases for t in trials.values())
    ):
        raise ValueError("All methods must cover the same 900 starts on 30 objects")
    if len(set(categories.values())) != 10 or set(Counter(categories.values()).values()) != {3}:
        raise ValueError("Expected ten categories with three objects each")
    return trials


def aggregate(trials, metric):
    """Average within each object, then within each category, then across categories."""
    groups = defaultdict(lambda: defaultdict(list))
    count = 0
    for case, record in trials.items():
        value = getattr(record, metric)
        if value is not None:
            groups[record.category][case.split("_g")[0]].append(value)
            count += 1
    if len(groups) != 10:
        raise ValueError("An entire category lacks measurements")
    return mean(mean(mean(v) for v in group.values()) for group in groups.values()), count


def main_table(trials):
    table = {}
    for method, group in trials.items():
        force, nf = aggregate(group, "force")
        motion, nd = aggregate(group, "motion")
        table[method] = sum(r.completed for r in group.values()), force, motion, nf, nd
    return table


def paired_table(trials):
    ours = trials["equimodel"]
    measured = {
        k
        for k in ours
        if all(g[k].force is not None and g[k].motion is not None for g in trials.values())
    }
    completed = {k for k in ours if all(g[k].completed for g in trials.values())}
    if not completed <= measured:
        raise ValueError("A common completed start lacks a paired measurement")
    pairs = {}
    for method, baseline in trials.items():
        if method == "equimodel":
            continue
        force = {k for k in measured if ours[k].force < baseline[k].force}
        motion = {k for k in measured if ours[k].motion < baseline[k].motion}
        pairs[method] = (
            len(force),
            len(motion),
            len(force & motion),
            len(force & motion & completed),
        )
    return len(measured), len(completed), pairs


def ablation_table(trials, path=HERE / "ablations.csv"):
    """Recompute the full row and load the three pre-aggregated ablations."""
    ours = list(trials["equimodel"].values())
    table = {
        "equimodel": (
            sum(r.completed for r in ours),
            mean(r.force for r in ours),
            max(r.force for r in ours),
            mean(r.motion for r in ours),
            max(r.motion for r in ours),
        )
    }
    with path.open(encoding="ascii", newline="") as source:
        for row in csv.DictReader(source):
            key = row["variant"]
            values = [
                measurement(row[k])
                for k in ("mean_impact_N", "max_impact_N", "mean_motion_mm", "max_motion_mm")
            ]
            if key in table or None in values or values[0] > values[1] or values[2] > values[3]:
                raise ValueError(f"Invalid ablation summary for {key}")
            table[key] = (int(row["completed"]), *values)
    if set(table) != {"equimodel", "no_contact_model", "diagonal_response", "one_shot"}:
        raise ValueError("Incomplete ablation table")
    return table


def main():
    trials = read_placements()
    print("Table I   Placement across 900 starts")
    print(f"{'Method':26} {'Done':>4} {'Force (N)':>11} {'Motion (mm)':>12}   Measured")
    for key, (done, force, motion, nf, nd) in main_table(trials).items():
        print(f"{METHODS[key]:26} {done:4d} {force:11.3f} {motion:12.3f}   {nf} / {nd}")
    measured, completed, pairs = paired_table(trials)
    print(
        f"\nTable II   Strict improvements on {measured} measured and {completed} completed starts"
    )
    print(f"{'Baseline':26} {'Force':>6} {'Motion':>7} {'Both':>5} {'Both (completed)':>17}")
    for key, (force, motion, both, done) in pairs.items():
        print(f"{METHODS[key]:26} {force:6d} {motion:7d} {both:5d} {done:17d}")
    print("\nTable III   Full row recomputed, other rows from archived summaries")
    print(
        f"{'Variant':26} {'Done':>4}  {'Force mean / max (N)':>22}   {'Motion mean / max (mm)':>23}"
    )
    for key, (done, force, fmax, motion, dmax) in ablation_table(trials).items():
        print(f"{key:26} {done:4d}  {force:10.3f} / {fmax:9.3f}   {motion:11.3f} / {dmax:9.3f}")


if __name__ == "__main__":
    main()
