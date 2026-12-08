"""Draw shared noise and integrate the guided CFM velocity field."""

from time import perf_counter
import torch
import numpy as np
from .guidance import (
    MODES,
    maneuver_formula,
    pass_guidance,
    wall_formula,
    progress_formula,
)

TIE_ORDER = ("pass", "peek", "follow")


def _synchronize_device(device):
    """Wait for queued model work before reading the stage timer."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def rollout_unicycle(velocity, pose, dt, speed_limit, turn_limit, lookahead):
    """Decode world-frame velocities with differentiable unicycle dynamics.

    At each step, project the requested velocity onto the robot's heading
    and its normal. Use the forward projection as speed. Divide the lateral
    projection by lookahead to get yaw rate. Clip speed and yaw rate to their
    limits, then integrate the unicycle dynamics:
        x[k+1] = x[k] + speed[k] * cos(theta[k]) * dt
        y[k+1] = y[k] + speed[k] * sin(theta[k]) * dt
        theta[k+1] = theta[k] + yaw_rate[k] * dt

    Args:
        velocity: Torch tensor [B, H, 2] of world-frame velocities in m/s.
        pose: Start pose [3] in m, m, rad.
        dt: Time step in seconds.
        speed_limit: Maximum absolute forward speed in m/s.
        turn_limit: Maximum absolute yaw rate in rad/s.
        lookahead: Distance in metres used to convert lateral speed to yaw rate.

    Returns:
        poses: Torch tensor [B, H+1, 3] in m, m, rad.
        controls: Torch tensor [B, H, 2] in m/s and rad/s.

    References:
        Mizuta and Leung (2026).
        Sharma and How (2024), Eq. 1.

    """
    batch_size, step_count, _ = velocity.shape

    # Copy the start pose for each candidate path.
    current_pose = torch.as_tensor(pose, device=velocity.device, dtype=velocity.dtype)
    current_pose = current_pose.expand(batch_size, 3)

    poses = [current_pose]
    controls = []

    for step in range(step_count):
        heading = current_pose[:, 2]

        # Project the requested velocity onto the heading and its normal.
        cos_heading = torch.cos(heading)
        sin_heading = torch.sin(heading)
        forward = (
            velocity[:, step, 0] * cos_heading + velocity[:, step, 1] * sin_heading
        )
        lateral = (
            -velocity[:, step, 0] * sin_heading + velocity[:, step, 1] * cos_heading
        )

        # Convert the projections to bounded forward speed and yaw rate.
        speed = torch.clamp(forward, -speed_limit, speed_limit)
        yaw_rate = torch.clamp(
            lateral / lookahead,
            -turn_limit,
            turn_limit,
        )
        controls.append(torch.stack((speed, yaw_rate), dim=-1))

        # Integrate the unicycle for one time step.
        next_x = current_pose[:, 0] + speed * cos_heading * dt
        next_y = current_pose[:, 1] + speed * sin_heading * dt
        next_heading = heading + yaw_rate * dt
        current_pose = torch.stack((next_x, next_y, next_heading), dim=-1)
        poses.append(current_pose)

    poses = torch.stack(poses, dim=1)
    controls = torch.stack(controls, dim=1)

    return poses, controls


def sample_candidates(
    model,
    scale,
    pose,
    history,
    lead_xy,
    seed,
    config,
    *,
    step_count=None,
    timings=None,
    modes=None,
    mode_elapsed_ticks=None,
    guidance_rule=maneuver_formula,
):
    """Generate candidate paths from the same noise draw for each eligible maneuver.

    config holds the motion limits, CFM integration settings, and STL parameters.
    lead_xy contains the predicted lead positions in meters. For an open lane,
    pass None and set step_count to the number of future control intervals.
    Each candidate contains its maneuver, draw, poses, controls and robustness.
    """
    # ── 1. Prepare the inputs and build the maneuver formulas ───────
    parameter = next(model.parameters())
    pose = torch.as_tensor(
        pose, device=parameter.device, dtype=parameter.dtype
    ).detach()
    history = (
        torch.as_tensor(history, device=parameter.device, dtype=parameter.dtype)
        .detach()
        .reshape(-1, 2)
    )
    if lead_xy is None:
        if step_count is None or step_count < 1:
            raise ValueError("Supply the number of future ticks for open-lane Follow.")
        future_ticks = step_count
        available = ("follow",)
    else:
        lead_xy = torch.as_tensor(
            lead_xy, device=parameter.device, dtype=parameter.dtype
        )
        future_ticks = len(lead_xy) - 1
        available = MODES
    modes = available if modes is None else tuple(modes)
    if (
        not modes
        or len(set(modes)) != len(modes)
        or any(mode not in available for mode in modes)
    ):
        raise ValueError("Supply distinct maneuvers available for this lead track.")
    if config.draws < 1 or config.flow_steps < 1:
        raise ValueError("Use at least one draw and one flow step.")

    mode_elapsed_ticks = mode_elapsed_ticks or {}
    entry_ticks = round(config.lane_entry_seconds / config.dt)
    formulas = [
        guidance_rule(
            mode,
            lead_xy,
            follow_y=config.home_y,
            peek_y=config.peek_y,
            follow_lane_tolerance=config.follow_lane_tolerance,
            peek_lane_tolerance=config.peek_lane_tolerance,
            follow_rear_gap=config.follow_rear_gap,
            pass_lead_distance=config.pass_lead_distance,
            follow_rear_gap_tolerance=config.follow_rear_gap_tolerance,
            peek_rear_gap=config.peek_rear_gap,
            temperature=config.temperature,
            step_count=step_count,
            lane_first_tick=max(1, entry_ticks - mode_elapsed_ticks.get(mode, 0)),
        )
        for mode in modes
    ]
    walls = wall_formula(
        future_ticks,
        config.width,
        config.robot_radius + config.wall_clearance,
        config.temperature,
    )
    progress = progress_formula(
        future_ticks,
        (config.goal_x, config.home_y),
        config.goal_radius,
        config.progress_ticks,
        config.progress_distance,
        config.temperature,
    )

    # ── 2. Prepare shared noise, executed history, and goal ───────────
    # Start each maneuver with a copy of the same draws. Draw on the CPU so
    # the initial noise for a given seed matches across model devices.
    noise_start = perf_counter() if timings is not None else None
    history_ticks = len(history)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(
        config.draws, 2, history_ticks + future_ticks, generator=generator
    )
    # Keep the future slice. The executed velocities fill the history slice.
    if timings is not None:
        transfer_start = perf_counter()
        timings["noise_draw_ms"] = 1000 * (transfer_start - noise_start)
    future = noise[:, :, history_ticks:].to(parameter)
    if timings is not None:
        _synchronize_device(parameter.device)
        timings["noise_transfer_ms"] = 1000 * (perf_counter() - transfer_start)
    # The unguided field has no mode input. Compute each shared draw once.
    if config.gain != 0:
        future = future.repeat(len(modes), 1, 1)
    history_prefix = (history.T / scale).expand(len(future), -1, -1)

    # Subtract the displacement covered by the history from the current position.
    # The model takes that earlier position as zero and the goal as an offset from it.
    origin = pose[:2] - config.dt * history.sum(dim=0)
    goal = ((pose.new_tensor([config.goal_x, config.home_y]) - origin) / scale).expand(
        len(future), -1
    )
    start = torch.zeros_like(goal)

    # ── 3. Refine the requested future velocities ──────────────────────
    # The study uses smaller steps as the flow approaches time 1.
    times = (
        1.0
        - (1.0 - np.linspace(0.0, 1.0, config.flow_steps + 1)) ** config.flow_exponent
    )
    cfm_seconds = stl_seconds = 0.0
    for tau, next_tau in zip(times[:-1], times[1:]):
        if timings is not None:
            _synchronize_device(parameter.device)
            stage_start = perf_counter()
        with torch.no_grad():
            # Pass the fixed history and the current future guess to the frozen CFM.
            signal = torch.cat((history_prefix, future), dim=-1)
            field = model(
                signal, signal.new_full((len(signal),), tau), start=start, goal=goal
            )
            future_field = field[:, :, history_ticks:]
        if timings is not None:
            _synchronize_device(parameter.device)
            stage_end = perf_counter()
            cfm_seconds += stage_end - stage_start

        if config.gain != 0:
            with torch.enable_grad():
                # Estimate the final velocity sequence by applying the current
                # CFM field for the remaining flow time (1 - tau). Treat this
                # estimate as the input to guidance, with the CFM field held fixed.
                endpoint = (
                    (future + (1.0 - tau) * future_field).detach().requires_grad_()
                )
                # Convert to m/s and roll out robot poses. Differentiate the STL
                # score through the rollout with respect to the endpoint velocities.
                velocity = endpoint.transpose(1, 2) * scale
                paths, _ = rollout_unicycle(
                    velocity,
                    pose,
                    config.dt,
                    config.speed_limit,
                    config.turn_limit,
                    config.lookahead,
                )
                # Evaluate each batch of draws with its own maneuver formula.
                guidance = []
                for mode, formula, path in zip(
                    modes, formulas, paths.split(config.draws), strict=True
                ):
                    rho = formula(path)
                    if mode == "pass":
                        rho = pass_guidance(
                            rho,
                            path,
                            config.home_y,
                            lane_weight=config.pass_lane_weight,
                            clearance_weight=config.pass_clearance_weight,
                            guidance_margin=config.pass_guidance_margin,
                        )
                    guidance.append(rho.sum())
                wall_shortfall = walls(paths).clamp(max=0.0)
                progress_shortfall = progress(paths).clamp(max=0.0)
                score = (
                    sum(guidance)
                    + config.wall_guidance_weight * wall_shortfall.sum()
                    + config.progress_guidance_weight * progress_shortfall.sum()
                )
                (gradient,) = torch.autograd.grad(score, endpoint)
            # Add the raw gradient in model coordinates. Do not normalize its norm.
            future_field = future_field + config.gain * gradient
            if timings is not None:
                _synchronize_device(parameter.device)
                stl_seconds += perf_counter() - stage_end

        # Take one Euler step in flow time.
        future = future + (next_tau - tau) * future_field

    # ── 4. Roll out and report the finished candidates ────────────────
    if timings is not None:
        _synchronize_device(parameter.device)
        stage_start = perf_counter()
    with torch.no_grad():
        # Evaluate exact STL robustness on the final paths, then copy the results to the CPU.
        velocity = future.transpose(1, 2) * scale
        paths, controls = rollout_unicycle(
            velocity,
            pose,
            config.dt,
            config.speed_limit,
            config.turn_limit,
            config.lookahead,
        )
        if config.gain == 0:
            paths = paths.repeat(len(modes), 1, 1)
            controls = controls.repeat(len(modes), 1, 1)
        mode_scores = torch.cat(
            [
                formula(paths_for_mode, approx_method="true")
                for formula, paths_for_mode in zip(
                    formulas, paths.split(config.draws), strict=True
                )
            ]
        )
        wall_scores = walls(paths, approx_method="true")
        progress_scores = progress(paths, approx_method="true")
        # Exact conjunction robustness is the minimum of the three clause scores.
        robustness = (
            torch.stack((mode_scores, wall_scores, progress_scores)).cpu().tolist()
        )
        paths = paths.cpu().numpy()
        controls = controls.cpu().numpy()
    if timings is not None:
        _synchronize_device(parameter.device)
        stl_seconds += perf_counter() - stage_start
        timings.update(cfm_ms=1000 * cfm_seconds, stl_ms=1000 * stl_seconds)

    # The batch holds all draws for one mode before the next mode.
    candidates = []
    for mode_index, mode in enumerate(modes):
        for draw_index in range(config.draws):
            index = mode_index * config.draws + draw_index
            mode_rho, wall_rho, progress_rho = (row[index] for row in robustness)
            candidates.append(
                dict(
                    mode=mode,
                    draw=draw_index + 1,
                    path=paths[index],
                    controls=controls[index],
                    rho=min(mode_rho, wall_rho, progress_rho),
                    maneuver_rho=mode_rho if np.isfinite(mode_rho) else None,
                    wall_rho=wall_rho,
                    progress_rho=progress_rho,
                )
            )
    return candidates
