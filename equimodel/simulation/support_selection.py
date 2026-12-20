"""Choose support from the observed surface, projected COM and reachable paths."""

from . import (
    continuous_support,
    global_support_balance,
    loaded_boundary,
    observed_support_band,
    occluded_arm_heading,
    support_height,
    support_under_depth_uncertainty,
    surface,
)
from .joint_path import checked_joint_guide
from .resolved_support_travel import compare_barriers, compare_center
from .signals import SENSOR_KEYS


def plan_support(scan, settings, *, refine):
    """Evaluate initial visibility before requesting the final geometric refinement."""
    if not set(scan).issubset(SENSOR_KEYS):
        raise ValueError("Unexpected observation field")
    plan = continuous_support.solve_placement(scan, settings)
    if plan["action"] is None:
        plan = global_support_balance.search(scan, settings, plan)
    if plan["action"] is None:
        plan = loaded_boundary.explore(scan, settings, plan)
    if plan["action"] is None:
        plan = observed_support_band.explore(scan, settings, plan)
    if plan["action"] is None:
        return plan, None
    boundary = plan["action"].get("measure_clearance_boundary")
    if not boundary and plan.get("policy_branch") != "measured_global_balance":
        plan = global_support_balance.search(
            scan, settings, support_height.supports(scan, settings, plan)
        )
    if refine:
        if not boundary:
            plan = surface.refine(scan, settings, plan)
        plan = compare_barriers(scan, settings, plan)
        plan = support_under_depth_uncertainty.solve(scan, settings, plan)
        plan = compare_center(scan, settings, plan)
        plan = occluded_arm_heading.select(scan, settings, plan)
        if plan.get("action") and "observed_arm_clearance_m" in plan:
            plan = dict(
                plan,
                action=dict(
                    plan["action"], observed_arm_clearance_m=plan["observed_arm_clearance_m"]
                ),
            )
    guide = (
        checked_joint_guide(scan, plan["action"], settings) if plan["action"] is not None else None
    )
    return plan, guide
