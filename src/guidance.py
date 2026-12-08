"""Maneuver STL, wall clearance and progress predicates."""

import numpy as np
import torch
from stlcgpp.formula import Always, And, Eventually, GreaterThan, LessThan, Predicate

MODES = ("follow", "peek", "pass")


def maneuver_formula(
    mode,
    lead_xy,
    *,
    follow_y,
    peek_y,
    follow_lane_tolerance,
    peek_lane_tolerance,
    follow_rear_gap,
    follow_rear_gap_tolerance,
    pass_lead_distance,
    temperature=60.0,
    step_count=None,
    lane_first_tick=1,
    peek_rear_gap=None,
):
    """Build the STLCG++ robustness function for Follow, Peek, or Pass B.

    The gap clauses start at tick one. The lane clause starts at the
    supplied tick and is omitted when that tick is beyond the horizon.
    A positive rear gap means the robot
    is behind the lead. A lead track includes tick zero and has shape
    [H+1,2] in m. An x-only track uses the Follow lane for y.

    References:
        Kapoor et al. (2025), §III.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown maneuver: {mode}")
    if lead_xy is None:
        if mode != "follow" or step_count is None or step_count < 1:
            raise ValueError("Open-lane Follow requires at least one future tick.")
        last_tick = step_count
    else:
        lead_xy = torch.as_tensor(lead_xy)
        if lead_xy.ndim == 1:
            lead_xy = torch.stack((lead_xy, torch.full_like(lead_xy, follow_y)), dim=-1)
        if lead_xy.ndim != 2 or lead_xy.shape[-1] != 2 or len(lead_xy) < 2:
            raise ValueError(
                "Supply a lead track with tick zero and at least one future tick."
            )
        last_tick = len(lead_xy) - 1

    interval = [1, last_tick]
    if mode == "pass":
        distance = Predicate("Lead distance", lambda signal: signal[:, 2])
        formula = Always(GreaterThan(distance, pass_lead_distance), interval=interval)
    else:
        center, tolerance = (
            (follow_y, follow_lane_tolerance)
            if mode == "follow"
            else (peek_y, peek_lane_tolerance)
        )
        error = Predicate("Lane error", lambda signal: (signal[:, 1] - center).abs())
        formula = (
            Always(LessThan(error, tolerance), interval=[lane_first_tick, last_tick])
            if lane_first_tick <= last_tick
            else None
        )
        if lead_xy is not None:
            rear_target = (
                peek_rear_gap
                if mode == "peek" and peek_rear_gap is not None
                else follow_rear_gap
            )
            rear_error = Predicate(
                "Rear gap error", lambda signal: (signal[:, 0] - rear_target).abs()
            )
            gap = Always(
                LessThan(rear_error, follow_rear_gap_tolerance), interval=interval
            )
            formula = gap if formula is None else And(formula, gap)

    def robustness(poses, *, approx_method="logsumexp"):
        if poses.ndim != 3 or poses.shape[1:] != (last_tick + 1, 3):
            raise ValueError(
                "Supply poses with shape [B, H+1, 3] over the formula horizon."
            )
        if formula is None:
            neutral = poses[:, 0, 0] * 0
            return neutral + float("inf") if approx_method == "true" else neutral
        xy = poses[..., :2]
        relative = torch.zeros_like(xy) if lead_xy is None else lead_xy.to(xy) - xy
        signals = torch.stack(
            (relative[..., 0], xy[..., 1], torch.linalg.vector_norm(relative, dim=-1)),
            dim=-1,
        )
        # Match the dtype that STLCG++ uses for its time masks.
        signals = signals.to(dtype=torch.get_default_dtype())
        return torch.vmap(
            lambda signal: formula.robustness(
                signal,
                approx_method=approx_method,
                temperature=temperature,
            )
        )(signals)

    return robustness


def pass_b_guidance(
    rho, path, home_y, *, lane_weight, clearance_weight, guidance_margin
):
    """Favor the home lane and penalize a shortfall in smooth lead clearance."""
    lane_error = (path[:, 1:, 1] - home_y).abs().mean(dim=-1)
    clearance = (rho - guidance_margin).clamp(max=0.0)
    return clearance_weight * clearance - lane_weight * lane_error


def side_wall_distance(xy, hallway_width):
    """Return the signed distance to the nearest side wall."""
    return hallway_width / 2 - abs(xy[..., 1])


def wall_formula(step_count, hallway_width, minimum_distance, temperature):
    """Build the wall clause shared by all maneuvers."""
    distance = Predicate("Distance to nearest wall", lambda signal: signal[:, 0])
    formula = Always(GreaterThan(distance, minimum_distance), interval=[1, step_count])

    def robustness(poses, *, approx_method="logsumexp"):
        nearest = side_wall_distance(poses[..., :2], hallway_width)[..., None].to(
            torch.get_default_dtype()
        )
        return torch.vmap(
            lambda trace: formula.robustness(
                trace,
                approx_method=approx_method,
                temperature=temperature,
            )
        )(nearest)

    return robustness


def progress_margin(poses, goal_xy, goal_radius, progress_distance):
    """Return the excess goal progress at each tick, in m."""
    distance = torch.linalg.vector_norm(
        poses[..., :2] - poses.new_tensor(goal_xy), dim=-1
    )
    initial = distance[..., :1]
    target = (initial - goal_radius).clamp(min=0.0, max=progress_distance)
    return initial - distance - target


def progress_formula(
    step_count, goal_xy, goal_radius, progress_ticks, progress_distance, temperature
):
    """Require sufficient goal progress at one of the first predicted ticks."""
    window = min(step_count, progress_ticks)
    margin = Predicate("Goal progress margin", lambda signal: signal[:, 0])
    formula = Eventually(GreaterThan(margin, 0.0), interval=[1, window])

    def robustness(poses, *, approx_method="logsumexp"):
        trace = progress_margin(poses, goal_xy, goal_radius, progress_distance)
        trace = trace[..., None].to(torch.get_default_dtype())
        rho = torch.vmap(
            lambda signal: formula.robustness(
                signal,
                approx_method=approx_method,
                temperature=temperature,
            )
        )(trace)
        # The normalized smooth maximum does not overstate progress at a stall.
        return (
            rho - np.log(window) / temperature if approx_method == "logsumexp" else rho
        )

    return robustness
