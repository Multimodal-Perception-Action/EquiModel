"""Matched-load equilibrium estimation and bounded two-axis refinement.

The solver only sees measured tilt, load-normalized moment and a feasibility
predicate. Use a fixed horizontal basis and the same positive length unit
(metres by convention) for all distances and normalized moments.
"""

from typing import NamedTuple

import numpy as np

VARIANTS = ("full", "no_contact_model", "diagonal_response", "one_shot")


class Response(NamedTuple):
    offset: np.ndarray
    curvature: np.ndarray
    residual: float
    curvature_sd: float


class Observation(NamedTuple):
    command: np.ndarray
    tilt: np.ndarray
    moment: np.ndarray


def fit_response(tilts, moments, center, radius=1.0, *, coupled=True):
    """Fit g(x) = b + H(x - center) on a common angular scale.

    tilts and moments have shape (n, 2). One tilt unit is the geometric
    mean of the two probe angles. Return None for insufficient excitation.
    Only the last 12 measurements participate in the local regression.
    Set coupled=False for the independent-axis ablation.
    """
    x = np.asarray(tilts, dtype=float)
    g = np.asarray(moments, dtype=float)
    center = np.asarray(center, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or x.shape != g.shape or center.shape != (2,):
        raise ValueError("Expected paired (n, 2) arrays and a two-component center")
    if (
        not all(np.isfinite(v).all() for v in (x, g, center))
        or not np.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("Expected finite data and a positive search radius")

    length = max(radius, 1.0)
    design, targets, weights = [], [], []
    for tilt, moment in zip(x[-12:], g[-12:]):
        dx = tilt - center
        weight = np.exp(-0.5 * np.dot(dx, dx) / (length * length))
        if weight < 0.015:
            continue
        # Unknowns: b1, b2, H11, H12, H22. The shared H12 enforces symmetry.
        design.extend([[1.0, 0.0, dx[0], dx[1], 0.0], [0.0, 1.0, 0.0, dx[0], dx[1]]])
        targets.extend(moment)
        weights.extend([weight, weight])
    if len(targets) < 8:
        return None
    design = np.asarray(design)
    if not coupled:
        design = np.delete(design, 3, axis=1)
    parameters = design.shape[1]
    targets = np.asarray(targets)
    root_weight = np.sqrt(weights)
    weighted = design * root_weight[:, None]
    if np.linalg.matrix_rank(weighted, tol=1e-9) < parameters:
        return None
    beta = np.linalg.lstsq(weighted, targets * root_weight, rcond=1e-8)[0]
    error = design @ beta - targets
    residual = np.sqrt(np.average(error**2, weights=weights))
    # A small error along one direction can coexist with large uncertainty
    # about tilt in the other direction. Include both copies of H12.
    variance = float(np.sum(weights * error**2) / (len(targets) - parameters))
    covariance = variance * np.linalg.inv(weighted.T @ weighted)
    if coupled:
        curvature_sd = np.sqrt(max(0.0, covariance[2, 2] + 2 * covariance[3, 3] + covariance[4, 4]))
        curvature = np.array([[beta[2], beta[3]], [beta[3], beta[4]]])
    else:
        curvature_sd = np.sqrt(max(0.0, covariance[2, 2] + covariance[3, 3]))
        curvature = np.diag(beta[2:])
    return Response(beta[:2], curvature, float(residual), float(curvature_sd))


def _refine_bracket(left, right, tangent, measure, pitch, iteration, events):
    """Resolve a restoring sign change before fitting across a contact switch."""
    width = np.linalg.norm(right.command - left.command, ord=1)
    budget = max(1, int(np.ceil(np.log(max(width / 0.1, 1.0)) / np.log(4.0 / 3.0))) + 1)
    for index in range(budget):
        low = float(left.moment @ tangent)
        high = float(right.moment @ tangent)
        limit = 0.1 if index == 0 else 0.25
        fraction = float(np.clip(-low / (high - low), limit, 1.0 - limit))
        root = measure(left.command + fraction * (right.command - left.command))
        if root is None:
            return None
        value = float(root.moment @ tangent)
        remaining = abs(value) * width / max(high - low, 1e-12)
        if remaining <= 0.1:
            events.append(
                dict(
                    iteration=iteration,
                    event="directional_residual_resolved",
                    predicted_motion_mm=float(1000 * pitch * remaining),
                )
            )
            break
        if value <= 0:
            left = root
        else:
            right = root
        width = np.linalg.norm(right.command - left.command, ord=1)
        if width <= 0.1:
            break
    events.append(
        dict(
            iteration=iteration,
            event="bounded_directional_root",
            bracket_motion_mm=float(1000 * pitch * width),
        )
    )
    return root


def solve(sample, permitted, steps, height, depth, pitch, *, variant="full"):
    """Return an accepted command and a diagnostic dictionary.

    sample(command) executes an absolute two-axis command relative to the
    starting orientation. It returns (achieved, moment), or None if contact
    is unavailable. Both command and achieved are in per-axis probe units,
    i.e. angles in radians divided by steps. The two components of moment
    are compensated holding moments divided by positive table load (m).
    permitted(command) checks the path without moving the robot.

    steps contains two positive angles (rad), height is the estimated COM
    height above support, depth the sensor resolution and pitch the cloud
    voxel size (m). The caller must move to the returned command and check
    opening clearance. The last observation can be a rejected trial.
    Use the default variant for EquiModel. The alternatives implement Table III.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown solver variant {variant!r}")
    steps = np.asarray(steps, dtype=float)
    if steps.shape != (2,) or not np.isfinite(steps).all() or np.any(steps <= 0):
        raise ValueError("Expected two positive finite probe angles")
    if not all(np.isfinite(v) and v > 0 for v in (height, depth, pitch)):
        raise ValueError("Height, depth resolution and pitch must be positive and finite")
    angle = float(np.sqrt(np.prod(steps)))
    scale = steps / angle
    rows = []
    radius = 1.0
    max_radius = max(1.0, 0.12 / angle)
    curvature = np.eye(2) * max(height, depth) * angle
    events = []

    def measure(command):
        if not permitted(command):
            return None
        outcome = sample(command)
        if outcome is None:
            return None
        actual, moment = (np.asarray(v, dtype=float) for v in outcome)
        if actual.shape != (2,) or moment.shape != (2,) or not np.isfinite([actual, moment]).all():
            raise ValueError("Each measurement needs two finite angles and two finite moments")
        row = Observation(command.copy(), actual * scale, moment.copy())
        rows.append(row)
        return row

    def finish(command, status):
        return command.copy(), dict(status=status, joint_steps=events, joint_evaluations=len(rows))

    current = measure(np.zeros(2))
    if variant == "no_contact_model":
        return finish(np.zeros(2), "ablation_geometry_only")
    if current is None:
        return finish(np.zeros(2), "joint_no_contact")

    # Probe each axis and refresh the center on the return stroke.
    for axis in np.eye(2):
        for magnitude in (1.0, 0.5, 0.25, 0.125):
            for sign in (1.0, -1.0):
                probe = measure(current.command + sign * magnitude * axis / scale)
                if probe is not None:
                    break
            if probe is not None:
                current = measure(current.command) or current
                break

    previous_trial = False
    for iteration in range(36):
        recent = rows[-12:]
        model = fit_response(
            [r.tilt for r in recent],
            [r.moment for r in recent],
            current.tilt,
            radius,
            coupled=variant != "diagonal_response",
        )
        residual = 0.0
        if model is not None:
            curvature = model.curvature
            residual = model.residual
        eigenvalues, axes = np.linalg.eigh((curvature + curvature.T) * 0.5)
        g = current.moment
        floor = max(height * angle * 0.05, pitch * 0.005)
        metric = np.maximum(np.abs(eigenvalues), floor)
        if variant == "one_shot":
            # The ablation takes at most one model step after the initial probes.
            if model is None:
                return finish(current.command, "ablation_one_shot_unidentified")
            direction = -axes @ ((axes.T @ g) / metric)
            direction *= min(1.0, radius / max(np.linalg.norm(direction), 1e-12))
            for _ in range(10):
                if permitted(current.command + direction / scale):
                    break
                direction *= 0.5
            selected = measure(current.command + direction / scale) or current
            return finish(selected.command, "ablation_one_shot")
        # Convert the predicted correction and its fit error to shell travel.
        if model is not None and eigenvalues.min() > max(1e-9, residual / max(radius, 1.0)):
            response = np.linalg.solve(curvature, np.eye(2)) / scale[:, None]
            travel = pitch * (
                np.linalg.norm(response @ g, ord=1)
                + residual * np.sum(np.linalg.norm(response, axis=1))
            )
            if travel <= pitch * 0.10:
                if eigenvalues.min() > 2.0 * model.curvature_sd:
                    events.append(
                        dict(
                            iteration=iteration,
                            event="restoring_root",
                            arm_mm=(1000 * g).tolist(),
                            eigenvalues=eigenvalues.tolist(),
                            predicted_motion_mm=float(1000 * travel),
                        )
                    )
                    return finish(current.command, "joint_restoring_root")
                # Measure the weakest direction. Try the other side only if needed.
                direction = axes[:, 0] * max(0.25, min(1.0, radius))
                preferred = -1.0 if g @ direction > 0 else 1.0
                for sign in (preferred, -preferred):
                    probe = measure(current.command + sign * direction / scale)
                    if probe is not None:
                        break
                current = measure(current.command) or current
                events.append(
                    dict(
                        iteration=iteration,
                        event="curvature_identification",
                        curvature_sd=model.curvature_sd,
                        eigenvalues=eigenvalues.tolist(),
                        observations=int(probe is not None),
                    )
                )
                if probe is not None:
                    continue

        # Scale by absolute curvature to avoid a Newton step toward a saddle.
        direction = -axes @ ((axes.T @ g) / metric)
        if np.linalg.norm(g) <= pitch * 0.20 and eigenvalues.min() < 0:
            direction = axes[:, 0] * radius
            if direction @ g > 0:
                direction = -direction
        norm = np.linalg.norm(direction)
        if norm < 1e-10:
            break
        direction *= min(1.0, radius / norm)
        for _ in range(10):
            command = current.command + direction / scale
            if permitted(command):
                break
            direction *= 0.5
        else:
            events.append(dict(iteration=iteration, event="route_boundary"))
            break
        trial = measure(command)
        if trial is None:
            break
        dx = trial.tilt - current.tilt
        work = float(0.5 * (g + trial.moment) @ dx)
        predicted = float(g @ dx + 0.5 * dx @ curvature @ dx)
        events.append(
            dict(
                iteration=iteration,
                command=command.tolist(),
                arm_mm=(1000 * trial.moment).tolist(),
                radius=float(radius),
                work=work,
                predicted=predicted,
                eigenvalues=eigenvalues.tolist(),
            )
        )
        if g @ dx < 0 and trial.moment @ dx > 0 and (trial.moment - g) @ dx > 0:
            tangent = dx / max(np.linalg.norm(dx), 1e-12)
            root = _refine_bracket(current, trial, tangent, measure, pitch, iteration, events)
            if root is not None:
                current = root
                radius = max(0.25, min(radius, np.linalg.norm(dx)))
                continue

        if work > max(pitch * 0.02, residual) * np.linalg.norm(dx):
            radius = max(0.125, 0.5 * radius)
            current = measure(current.command) or current
            if previous_trial and len(rows) < 10:
                normal = np.array([-direction[1], direction[0]])
                normal *= min(1.0, radius) / max(np.linalg.norm(normal), 1e-12)
                measure(current.command + normal / scale)
                current = measure(current.command) or current
        else:
            current = trial
            if np.linalg.norm(dx) > 0.6 * radius and work < 0:
                radius = min(max_radius, 1.7 * radius)
            else:
                radius = max(0.25, radius * 0.9)
        previous_trial = True

    return finish(current.command, "joint_support_unresolved")
