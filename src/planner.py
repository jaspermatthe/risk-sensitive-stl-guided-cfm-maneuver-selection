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
    model, scale, pose, history, observation, memory, tick, config, *, components=None
):
    """Select one control interval and return the next pose, memory, and decision.

    The case configuration supplies the layout seed, risk confidence, policy,
    and physical settings. All candidate paths at this tick share one forecast.
    """
    components = components or Components()
    device = torch.device("cpu")
    _synchronize_device(device)
    start_time = perf_counter()
    pose = np.asarray(pose, dtype=float)
    step_count = round(config.horizon / config.dt)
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
        estimate = position + config.dt * velocity
        in_range = np.linalg.norm(estimate - pose[:2]) <= config.sensor_range
        if (
            (phase != "idle" and person == lead_id)
            or not in_range
            or occluded(pose[:2], estimate[None], snapshot["xy"], config.ped_radius)[0]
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
            if pose[0] < position[0] < config.length
            and abs(position[1] - config.home_y) <= config.lead_lane_tolerance
            and velocity[0] >= config.min_lead_speed
        ]
        lead_id = min(eligible)[1] if eligible else None

    if lead_id is None:
        # Near the goal, compare open-lane paths over the remaining approach.
        distance = max(0.0, config.goal_x - pose[0])
        approach_steps = (
            int(
                np.ceil(
                    distance
                    / (config.open_lane_fraction * config.speed_limit * config.dt)
                )
            )
            + 1
        )
        step_count = min(step_count, max(2, approach_steps))
        lead_xy = None
        modes = ("follow",)
    else:
        position, velocity = tracks[lead_id]
        lead_xy = position + (config.dt * np.arange(step_count + 1)[:, None]) * velocity
        if phase != "idle":
            modes = ("pass",)
        elif config.policy == "follow_only":
            modes = ("follow",)
        elif not config.peek_enabled:
            modes = ("follow", "pass")
        elif memory.get("previous_mode", "follow") == "peek":
            modes = MODES
        else:
            modes = ("follow", "peek")

    # ── 2. Sample the same pedestrian futures for every candidate ────
    path_seed = stream_seed(config.first_seed, "path", tick)
    forecast_seed = stream_seed(config.first_seed, "forecast", tick)
    forecast_start = perf_counter()
    forecasts = components.forecast(
        snapshot,
        forecast_seed,
        config.futures,
        config.horizon,
        config.dt,
        visible_std=config.visible_std,
        hidden_probability=config.hidden_probability,
        hidden_speed=config.hidden_speed,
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
        config=config,
        step_count=step_count,
        timings=times_ms if config.collect_timings else None,
        modes=modes,
        mode_elapsed_ticks=elapsed,
        guidance_rule=components.guide,
    )
    score_start = perf_counter()
    wall_checks = [
        "full"
        if wall_clear_path(row["path"], config.width, config.robot_radius)
        else "blocked"
        for row in candidates
    ]
    allowed = [i for i, status in enumerate(wall_checks) if status == "full"]
    if not allowed:
        # A safe first step does not make a colliding path eligible. Wait and replan.
        hold_path = np.repeat(pose[None], step_count + 1, axis=0)
        wall_rho = float(
            side_wall_distance(pose[:2], config.width)
            - config.robot_radius
            - config.wall_clearance
        )
        progress_rho = float(
            progress_margin(
                torch.as_tensor(pose[None]),
                (config.goal_x, config.home_y),
                config.goal_radius,
                config.progress_distance,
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
        config.alpha,
        robot_radius=config.robot_radius,
        ped_radius=config.ped_radius,
        goal_x=config.goal_x,
        risk_clearance=config.risk_clearance,
        visible_weight=config.visible_weight,
        hidden_weight=config.hidden_weight,
        progress_weight=config.progress_weight,
    )
    selected = select_candidate(scores, config.tie_order, allowed=allowed)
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
    executed_velocity = (next_pose[:2] - pose[:2]) / config.dt
    next_history = np.asarray(history, dtype=float).copy()
    if len(next_history):
        next_history[:-1] = next_history[1:]
        next_history[-1] = executed_velocity

    mode = winner["mode"]
    completed_pass = False
    merged = memory.get("merged", False)
    if mode == "pass" and not winner.get("hold"):
        phase = "active"
        # Record the merge once. Keep Pass and the lead active afterwards.
        ahead_gap = next_pose[0] - lead_xy[1, 0]
        in_follow_lane = (
            abs(next_pose[1] - config.home_y) <= config.follow_lane_tolerance
        )
        completed_pass = not merged and in_follow_lane and ahead_gap >= config.pass_gap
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
