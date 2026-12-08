"""Compose one closed-loop decision from interchangeable components."""

from dataclasses import dataclass
from time import perf_counter
from typing import Callable
import numpy as np
import torch
from .forecast import forecast_futures
from .generation import MODES, TIE_ORDER, _synchronize_device, sample_candidates
from .guidance import maneuver_formula, progress_margin, side_wall_distance
from .scene import load_cfm, occluded, stream_seed
from .scoring import score_candidates


@dataclass(frozen=True)
class Components:
    """Functions used by a worker; override only the part under study."""

    load_generator: Callable = load_cfm
    forecast: Callable = forecast_futures
    generate: Callable = sample_candidates
    guide: Callable = maneuver_formula
    score: Callable = score_candidates


def wall_clear_path(path, hallway_width, robot_radius):
    """Check the entire path for body contact with either side wall."""
    # The side limits are straight, so checking both ends of each segment suffices.
    return bool(
        np.all(
            side_wall_distance(np.asarray(path)[..., :2], hallway_width) > robot_radius
        )
    )


def select_candidate(scores, tie_order=TIE_ORDER, *, allowed=None):
    """Return the row position with the lowest J, using mode and draw for exact ties."""
    costs = scores["J"].to_numpy()
    if not len(costs) or not np.isfinite(costs).all():
        raise ValueError("Supply at least one finite candidate score.")
    priorities = {mode: index for index, mode in enumerate(tie_order)}
    return min(
        range(len(costs)) if allowed is None else allowed,
        key=lambda i: (
            costs[i],
            priorities[scores["mode"].iat[i]],
            scores["draw"].iat[i],
        ),
    )


def controller_step(
    model,
    scale,
    pose,
    history,
    observation,
    memory,
    layout_seed,
    tick,
    alpha,
    *,
    dt,
    horizon,
    futures,
    hallway_length,
    hallway_width,
    sensor_range,
    robot_radius,
    ped_radius,
    goal_x,
    goal_radius,
    draws,
    flow_steps,
    speed_limit,
    turn_limit,
    lookahead,
    follow_y,
    peek_y,
    follow_lane_tolerance,
    peek_lane_tolerance,
    follow_rear_gap,
    follow_rear_gap_tolerance,
    pass_lead_distance,
    pass_b_lane_weight,
    pass_b_clearance_weight,
    pass_b_guidance_margin,
    wall_clearance,
    wall_guidance_weight,
    progress_ticks,
    progress_distance,
    progress_guidance_weight,
    pass_gap,
    gain=125.0,
    temperature=60.0,
    risk_clearance=0.50,
    visible_weight=6.0,
    hidden_weight=6.0,
    progress_weight=1.0,
    lead_lane_tolerance=0.55,
    min_lead_speed=-0.15,
    open_lane_fraction=0.94,
    peek_enabled=True,
    tie_order=TIE_ORDER,
    visible_std=0.30,
    hidden_probability=0.35,
    hidden_speed=(0.0, 1.0),
    flow_exponent=1.6,
    collect_timings=True,
    lane_entry_seconds=0.0,
    peek_rear_gap=None,
    follow_only=False,
    components=None,
):
    """Choose a trajectory and return its first physical step.

    1. Update remembered tracks and select the lead pedestrian.
    2. Sample pedestrian futures once for the current observation.
    3. Guide the candidates with STL and rank them by J.
    4. Return its first step and update the velocity history and pass state.

    Each replan starts from the current pose. In a single-lead scene, Pass B
    retains the same lead and remains active after the merge.

    Args:
        model, scale: Frozen CFM and its released unit conversion.
        pose: Current robot pose [3] in m, m, rad.
        history: Executed world-frame velocities [K, 2] in m/s, oldest first.
        observation: Current ids, xy, velocity, and sites from scene.observe.
        memory: State from the previous call. Use an empty dict on the first call.
        layout_seed, tick: Integers that set the two random streams independently of alpha.
        alpha: CVaR level in [0, 1).
        dt, horizon: Physical step and forecast duration in seconds.
        futures: Number of pedestrian scenarios shared by the candidates.
        hallway_length, hallway_width, sensor_range, robot_radius, ped_radius, goal_x: Distances in m.
        draws, flow_steps: Candidate count per maneuver and CFM integration steps.
        speed_limit, turn_limit, lookahead: Unicycle limits in m/s, rad/s, and m.
        follow_y, peek_y: Lateral targets in m.
        follow_lane_tolerance, peek_lane_tolerance: Allowed lateral errors in m.
        goal_radius: Radius of the goal region in m.
        follow_rear_gap, follow_rear_gap_tolerance: Follow rear-gap target and shared tolerance in m.
        peek_rear_gap: Peek rear-gap target in m. Defaults to the Follow target.
        pass_lead_distance: Minimum center-to-center lead distance in m.
        pass_b_lane_weight, pass_b_clearance_weight: Pass B guidance weights.
        pass_b_guidance_margin: Buffer for smooth guidance in m.
        wall_clearance: Desired gap from the robot body to a side wall, in m.
        wall_guidance_weight: Weight of the common wall shortfall during guidance.
        progress_ticks, progress_distance, progress_guidance_weight: Early progress settings.
        pass_gap: Required longitudinal gap ahead of the lead to count a merge, in m.
        gain, temperature: STL gradient multiplier and inverse temperature.
        risk_clearance: Desired body clearance in m.
        visible_weight, hidden_weight, progress_weight: Candidate score weights.
        lead_lane_tolerance: Maximum distance from the Follow lane for lead selection, in m.
        min_lead_speed: Minimum longitudinal velocity of an eligible lead, in m/s.
        open_lane_fraction: Fraction of the speed limit used to set the open-lane horizon.
        peek_enabled: Allow Peek and require it before Pass when true.
        tie_order: Maneuver priority for exactly equal scores.
        visible_std, hidden_probability, hidden_speed: Pedestrian forecast settings.
        flow_exponent: Exponent for the flow time grid.
        lane_entry_seconds: Time to enter the Follow or Peek lane.
        mode_elapsed_ticks: Executed ticks in the current maneuver, keyed by mode.
        collect_timings: Synchronize individual CFM and STL stage timers when true.

    Returns:
        (next_pose, next_memory, decision). Pass next_memory["history"] as
        history on the next call. Decision records candidates, forecasts,
        scores, the selected row index, STL violations, the seeds and
        observation, the pass phase, and synchronized stage times in ms.
        The sense_ms stage starts with the supplied observation and measures
        track updates and lead selection.

    References:
        Sharma and How (2024), §IV, for occlusion and maneuver selection.
    """
    components = components or Components()
    device = torch.device("cpu")
    _synchronize_device(device)
    start_time = perf_counter()
    pose = np.asarray(pose, dtype=float)
    step_count = round(horizon / dt)
    if step_count < 1:
        raise ValueError("Use a forecast horizon of at least one time step.")

    # ── 1. Update tracks and choose a lead ───────────────────────────
    snapshot = {
        key: np.asarray(observation[key]).copy()
        for key in ("ids", "xy", "velocity", "sites")
    }
    visible_ids = set(snapshot["ids"].tolist())
    tracks = {}
    lead_id = memory.get("lead_id")
    phase = memory.get("phase", "idle")
    pass_ticks = memory.get("pass_ticks", 0) if phase != "idle" else 0
    for person, (position, velocity) in memory.get("tracks", {}).items():
        if person in visible_ids:
            continue
        # Advance the last estimate by one tick. Keep the lead during a Pass.
        estimate = position + dt * velocity
        in_range = np.linalg.norm(estimate - pose[:2]) <= sensor_range
        if (
            (phase != "idle" and person == lead_id)
            or not in_range
            or occluded(pose[:2], estimate[None], snapshot["xy"], ped_radius)[0]
        ):
            tracks[person] = (estimate, velocity)

    for person, position, velocity in zip(
        snapshot["ids"],
        snapshot["xy"],
        snapshot["velocity"],
        strict=True,
    ):
        tracks[int(person)] = (position.copy(), velocity.copy())

    if phase == "idle":
        # Keep the same lead during a Pass, even after the robot pulls ahead.
        # TODO: If a second lead is detected, reactivate Follow and Peek for it.
        eligible = [
            (position[0], person)
            for person, (position, velocity) in tracks.items()
            if pose[0] < position[0] < hallway_length
            and abs(position[1] - follow_y) <= lead_lane_tolerance
            and velocity[0] >= min_lead_speed
        ]
        lead_id = min(eligible)[1] if eligible else None

    if lead_id is None:
        # Near the goal, compare open-lane paths over the remaining approach.
        distance = max(0.0, goal_x - pose[0])
        approach_steps = (
            int(np.ceil(distance / (open_lane_fraction * speed_limit * dt))) + 1
        )
        step_count = min(step_count, max(2, approach_steps))
        lead_xy = None
        modes = ("follow",)
    else:
        position, velocity = tracks[lead_id]
        lead_xy = position + (dt * np.arange(step_count + 1)[:, None]) * velocity
        if phase != "idle":
            modes = ("pass",)
        elif follow_only:
            modes = ("follow",)
        elif not peek_enabled:
            modes = ("follow", "pass")
        elif memory.get("previous_mode", "follow") == "peek":
            modes = MODES
        else:
            modes = ("follow", "peek")

    # ── 2. Sample the same pedestrian futures for every candidate ────
    path_seed = stream_seed(layout_seed, "path", tick)
    forecast_seed = stream_seed(layout_seed, "forecast", tick)
    forecast_start = perf_counter()
    forecasts = components.forecast(
        snapshot,
        forecast_seed,
        futures,
        horizon,
        dt,
        visible_std=visible_std,
        hidden_probability=hidden_probability,
        hidden_speed=hidden_speed,
    )
    sample_start = perf_counter()
    times_ms = dict(
        sense_ms=1000 * (forecast_start - start_time),
        forecast_ms=1000 * (sample_start - forecast_start),
    )

    # ── 3. Generate and score candidates ─────────────────────────────
    previous_mode = memory.get("previous_mode", "follow")
    mode_ticks = memory.get("mode_ticks", 0)
    elapsed = {mode: mode_ticks if mode == previous_mode else 0 for mode in modes}
    candidates = components.generate(
        model,
        scale,
        pose,
        history,
        lead_xy,
        path_seed,
        dt=dt,
        goal_x=goal_x,
        goal_radius=goal_radius,
        draws=draws,
        flow_steps=flow_steps,
        speed_limit=speed_limit,
        turn_limit=turn_limit,
        lookahead=lookahead,
        follow_y=follow_y,
        peek_y=peek_y,
        follow_lane_tolerance=follow_lane_tolerance,
        peek_lane_tolerance=peek_lane_tolerance,
        follow_rear_gap=follow_rear_gap,
        follow_rear_gap_tolerance=follow_rear_gap_tolerance,
        peek_rear_gap=peek_rear_gap,
        pass_lead_distance=pass_lead_distance,
        pass_b_lane_weight=pass_b_lane_weight,
        pass_b_clearance_weight=pass_b_clearance_weight,
        pass_b_guidance_margin=pass_b_guidance_margin,
        gain=gain,
        temperature=temperature,
        hallway_width=hallway_width,
        robot_radius=robot_radius,
        wall_clearance=wall_clearance,
        wall_guidance_weight=wall_guidance_weight,
        progress_ticks=progress_ticks,
        progress_distance=progress_distance,
        progress_guidance_weight=progress_guidance_weight,
        step_count=step_count,
        timings=times_ms if collect_timings else None,
        modes=modes,
        flow_exponent=flow_exponent,
        lane_entry_seconds=lane_entry_seconds,
        mode_elapsed_ticks=elapsed,
        guidance_rule=components.guide,
    )
    score_start = perf_counter()
    wall_checks = [
        "full"
        if wall_clear_path(row["path"], hallway_width, robot_radius)
        else "blocked"
        for row in candidates
    ]
    allowed = [i for i, status in enumerate(wall_checks) if status == "full"]
    if not allowed:
        # A safe first step does not make a colliding path eligible. Wait and replan.
        hold_path = np.repeat(pose[None], step_count + 1, axis=0)
        wall_rho = float(
            side_wall_distance(pose[:2], hallway_width) - robot_radius - wall_clearance
        )
        progress_rho = float(
            progress_margin(
                torch.as_tensor(pose[None]),
                (goal_x, follow_y),
                goal_radius,
                progress_distance,
            )[0]
        )
        candidates.append(
            dict(
                mode=previous_mode,
                draw=0,
                path=hold_path,
                controls=np.zeros((step_count, 2)),
                hold=True,
                maneuver_rho=None,
                wall_rho=wall_rho,
                progress_rho=progress_rho,
                rho=min(wall_rho, progress_rho),
            )
        )
        allowed = [len(wall_checks)]
        wall_checks.append("hold")
    scores = components.score(
        candidates,
        forecasts,
        alpha,
        robot_radius=robot_radius,
        ped_radius=ped_radius,
        goal_x=goal_x,
        risk_clearance=risk_clearance,
        visible_weight=visible_weight,
        hidden_weight=hidden_weight,
        progress_weight=progress_weight,
    )
    selected = select_candidate(scores, tie_order, allowed=allowed)
    winner = candidates[selected]
    violations = [
        name
        for key, name in (
            ("maneuver_rho", "maneuver STL"),
            ("wall_rho", "side-wall STL"),
            ("progress_rho", "progress STL"),
        )
        if winner[key] is not None and winner[key] < 0
    ]
    times_ms["score_ms"] = 1000 * (perf_counter() - score_start)

    # ── 4. Advance one physical step and record the new state ────────
    next_pose = winner["path"][1].copy()
    executed_velocity = (next_pose[:2] - pose[:2]) / dt
    next_history = np.asarray(history, dtype=float).copy()
    if len(next_history):
        next_history[:-1] = next_history[1:]
        next_history[-1] = executed_velocity

    mode = winner["mode"]
    completed_pass = False
    merged = memory.get("merged", False)
    if mode == "pass" and not winner.get("hold"):
        phase = "active"
        # Record the merge once. Keep Pass B and the lead active afterwards.
        ahead_gap = next_pose[0] - lead_xy[1, 0]
        in_follow_lane = abs(next_pose[1] - follow_y) <= follow_lane_tolerance
        completed_pass = not merged and in_follow_lane and ahead_gap >= pass_gap
        merged = merged or completed_pass

    next_memory = dict(
        memory,
        tracks=tracks,
        lead_id=lead_id,
        phase=phase,
        previous_mode=mode,
        merged=bool(merged),
        history=next_history,
        pass_ticks=pass_ticks + (mode == "pass"),
        mode_ticks=(mode_ticks if mode == previous_mode else 0) + 1,
    )
    decision = dict(
        candidates=candidates,
        forecasts=forecasts,
        scores=scores,
        selected=selected,
        violations=violations,
        seed=path_seed,
        forecast_seed=forecast_seed,
        observation=snapshot,
        tick=tick,
        mode="hold" if winner.get("hold") else mode,
        phase=phase,
        lead_id=lead_id,
        wall_checks=wall_checks,
        mode_elapsed_ticks=elapsed,
        times_ms=times_ms,
        lead_xy=lead_xy,
        history=np.asarray(history).copy(),
        pass_phase=memory.get("phase", "idle"),
        pass_ticks=pass_ticks,
        completed_pass=completed_pass,
    )
    times_ms["total_ms"] = 1000 * (perf_counter() - start_time)
    return next_pose, next_memory, decision
