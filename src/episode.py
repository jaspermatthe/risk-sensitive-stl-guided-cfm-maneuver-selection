"""Run a closed-loop episode and measure its physical outcomes."""

import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
import numpy as np
import torch
from .config import forecast_settings, parameters, sample_settings, score_settings
from .guidance import side_wall_distance
from .planner import controller_step
from .scene import Crowd, load_cfm, observe, starting_positions, swept_distance

COLORS = ("follow", "peek", "pass")


def load_model(c):
    """Load the checkpoint once and apply the configured CPU thread count."""
    torch.set_num_threads(c.cpu_threads)
    return load_cfm(c.device)


def _json_array(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot record {type(value).__name__}.")


def _write_record(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = Path(temp.name)
    try:
        with gzip.open(name, "wt", encoding="utf-8") as file:
            json.dump(
                data, file, default=_json_array, allow_nan=False, separators=(",", ":")
            )
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def _read_record(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def _episode_ticks(c):
    return int(
        np.ceil((c.length / c.speed_limit * c.timeout_factor + c.timeout_extra) / c.dt)
    )


def _baseline(directory, layout, c):
    """Reuse the same no-robot walk at every physical tick in the layout."""
    path = directory / "baseline" / f"layout_{layout:02d}.json.gz"
    if path.exists():
        return np.asarray(_read_record(path))
    starts, seed = starting_positions(layout, c)
    crowd = Crowd(starts, seed, c)
    positions = np.stack([starts, *(crowd.step() for _ in range(_episode_ticks(c)))])
    _write_record(path, positions)
    return positions


def _controller_settings(c, variant):
    settings = sample_settings(c)
    settings.update(forecast_settings(c))
    settings.update(score_settings(c))
    settings.update(
        parameters(
            c,
            "sensor_range",
            "lead_lane_tolerance",
            "min_lead_speed",
            "open_lane_fraction",
            "tie_order",
            "collect_timings",
        )
    )
    settings.update(hallway_length=c.length, pass_gap=c.pass_gap)
    settings.update(
        {
            key: value
            for key, value in c.variants[variant].items()
            if key in ("gain", "peek_enabled")
        }
    )
    settings["follow_only"] = variant == "follow_only"
    return settings


def _walk(model, scale, layout, alpha, c, variant, ticks, components):
    starts, seed = starting_positions(layout, c)
    robot = np.array([c.robot_start, c.home_y, np.deg2rad(c.robot_heading_deg)])
    goal = np.array([c.goal_x, c.home_y])
    crowd = Crowd(starts, seed, c)
    velocity_history = np.zeros((c.history_ticks, 2))
    sensed_history, memory = {}, {}
    settings = _controller_settings(c, variant)
    poses, people, decisions = [robot], [starts], []
    for tick in range(ticks):
        if np.linalg.norm(robot[:2] - goal) <= c.goal_radius:
            break
        sense_start = perf_counter()
        observation = observe(robot, crowd.xy, sensed_history, c)
        sensing_ms = 1000 * (perf_counter() - sense_start)
        next_pose, memory, decision = controller_step(
            model,
            scale,
            robot,
            velocity_history,
            observation,
            memory,
            seed,
            tick,
            alpha,
            components=components,
            **settings,
        )
        velocity_history = memory["history"]
        next_people = crowd.step(
            robot, (next_pose[:2] - robot[:2]) / c.dt, measure_response=True
        )
        decision["times_ms"]["sense_ms"] += sensing_ms
        decision["times_ms"]["total_ms"] += sensing_ms
        decision["ego_response"] = crowd.ego_response
        decision["scores"] = decision["scores"].to_dict("records")
        decision.pop(
            "forecasts"
        )  # Recover these from the recorded observation and seed.
        decisions.append(decision)
        poses.append(next_pose)
        people.append(next_people)
        robot = next_pose
    return seed, np.asarray(poses), np.asarray(people), decisions


def _outcomes(poses, people, baseline, decisions, c):
    robot_xy = poses[:, :2]
    goal = bool(np.linalg.norm(robot_xy[-1] - [c.goal_x, c.home_y]) <= c.goal_radius)
    separation = robot_xy[None] - people.transpose(1, 0, 2)
    min_clearance = (
        float(swept_distance(separation).min() - c.robot_radius - c.ped_radius)
        if len(separation)
        else None
    )
    wall_clearance = float(side_wall_distance(robot_xy, c.width).min() - c.robot_radius)
    pedestrian_contact = min_clearance is not None and min_clearance <= 0
    wall_contact = bool(wall_clearance <= 0)
    encountered = np.linalg.norm(separation[:, 1:], axis=-1).T <= c.encounter_radius
    deviations = np.linalg.norm(people[1:] - baseline[1 : len(people)], axis=-1)
    counts = encountered.sum(axis=0)
    has_encounter = counts > 0
    deviation = (
        (
            (deviations * encountered).sum(axis=0)[has_encounter]
            / counts[has_encounter]
        ).mean()
        if has_encounter.any()
        else None
    )
    pass_gap = None
    passes = sum(decision["completed_pass"] for decision in decisions)
    crossing = None
    for i, decision in enumerate(decisions):
        if decision["mode"] == "hold":
            continue
        if decision["mode"] != "pass":
            crossing = None
            continue
        lead = decision["lead_id"]
        before = robot_xy[i, 0] - people[i, lead, 0]
        after = robot_xy[i + 1, 0] - people[i + 1, lead, 0]
        if crossing is None and before <= 0 < after:
            fraction = -before / (after - before)
            walker_x = people[i, :, 0] + fraction * (
                people[i + 1, :, 0] - people[i, :, 0]
            )
            x = robot_xy[i, 0] + fraction * (robot_xy[i + 1, 0] - robot_xy[i, 0])
            following = np.count_nonzero(x > walker_x[1:])
            oncoming = len(walker_x) - 1
            if not oncoming:
                crossing = "No oncoming walkers"
            elif following == 0:
                crossing = "Before 1"
            elif following == oncoming:
                crossing = f"After {oncoming}"
            else:
                crossing = f"Between {following} and {following + 1}"
        if decision["completed_pass"]:
            if pass_gap is None:
                pass_gap = crossing
            crossing = None

    return dict(
        goal=goal,
        time_s=len(decisions) * c.dt if goal else None,
        duration_s=len(decisions) * c.dt,
        min_clearance_m=min_clearance,
        deviation_m=deviation,
        pass_gap=pass_gap,
        passes=passes,
        pedestrian_contact=pedestrian_contact,
        wall_contact=wall_contact,
        min_wall_clearance_m=wall_clearance,
        contact_free=goal and not pedestrian_contact and not wall_contact,
        **{
            f"{mode}_ticks": sum(d["mode"] == mode for d in decisions)
            for mode in COLORS
        },
        stl_violation_ticks=sum(bool(d["violations"]) for d in decisions),
    )
