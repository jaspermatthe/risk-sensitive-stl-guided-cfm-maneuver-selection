"""Sample visible and hidden pedestrian futures."""

import hashlib
import numpy as np


def forecast_futures(
    observation,
    seed,
    futures,
    horizon,
    dt,
    *,
    visible_std=0.30,
    hidden_probability=0.35,
    hidden_speed=(0.0, 1.0),
):
    """Sample visible and possible hidden-pedestrian paths.

    Visible motion uses additive x-velocity noise at every step:
        x[k+1] = x[k] + (v_x + noise[k]) * dt
        noise[k] ~ Normal(0, visible_std**2) m/s

    This adapts the Gaussian velocity-noise model in de Groot et al.
    (2025), Eq. 25, to one dimension. Hidden-path sampling follows the
    unobserved-trajectory idea in Sharma and How (2024), §IV-B. The
    visible speed noise, hidden occupancy probability, and hidden speed
    range are tutorial settings. Choose an occupied site uniformly.

    Args:
        observation: Dict with xy [P, 2] in m, velocity [P, 2] in m/s,
            ids [P], and sites [S, 2] in m.
        seed: Integer seed for repeatable samples.
        futures: Number of scenarios to sample.
        horizon: Forecast duration in seconds.
        dt: Time step in seconds.
        visible_std: Standard deviation of longitudinal speed noise in m/s.
        hidden_probability: Probability of one hidden walker if sites exist.
        hidden_speed: Lower and upper speed bounds in m/s toward decreasing x.

    Returns:
        visible: Paths with shape [F, P, H+1, 2].
        hidden: Paths with shape [F, H+1, 2]. Rows are zero when absent.
        has_hidden: Boolean array [F] that marks which hidden paths to use.

    References:
        de Groot et al. (2025), "Scenario-based motion planning with
        bounded probability of collision," Eq. 25.
        Sharma and How (2024), "Look Before You Leap: Socially Acceptable
        High-Speed Ground Robot Navigation in Crowded Hallways," §IV-B.

    """
    xy = np.asarray(observation["xy"], dtype=float).reshape(-1, 2)
    velocity = np.asarray(observation["velocity"], dtype=float).reshape(-1, 2)
    pedestrian_ids = np.asarray(observation["ids"])
    eligible_sites = np.asarray(observation["sites"], dtype=float).reshape(-1, 2)

    pedestrian_count = len(xy)
    step_count = round(horizon / dt)

    # Store the start position and one position for each time step.
    visible = np.zeros((futures, pedestrian_count, step_count + 1, 2))
    hidden = np.zeros((futures, step_count + 1, 2))
    has_hidden = np.zeros(futures, dtype=bool)
    visible[:, :, 0, :] = xy

    for pedestrian in range(pedestrian_count):
        # Give each pedestrian ID a repeatable random stream.
        stream_name = f"{seed}/visible/{pedestrian_ids[pedestrian]}".encode()
        stream_seed = int.from_bytes(hashlib.sha256(stream_name).digest()[:8], "little")
        rng = np.random.default_rng(stream_seed)

        # Draw independent x-velocity noise for each future and step.
        noise = rng.normal(0.0, visible_std, size=(futures, step_count))
        sampled_vx = velocity[pedestrian, 0] + noise

        for step in range(step_count):
            visible[:, pedestrian, step + 1, 0] = (
                visible[:, pedestrian, step, 0] + sampled_vx[:, step] * dt
            )
            # Keep the pedestrian's lateral position fixed.
            visible[:, pedestrian, step + 1, 1] = xy[pedestrian, 1]

    # Use an independent random stream for hidden-pedestrian samples.
    hidden_name = f"{seed}/hidden".encode()
    hidden_seed = int.from_bytes(hashlib.sha256(hidden_name).digest()[:8], "little")
    rng = np.random.default_rng(hidden_seed)

    if len(eligible_sites) > 0:
        for future in range(futures):
            # Sample whether this future contains one hidden pedestrian.
            has_hidden[future] = rng.random() < hidden_probability
            if not has_hidden[future]:
                continue

            # Choose its site and constant oncoming speed.
            start = eligible_sites[rng.integers(len(eligible_sites))]
            speed = rng.uniform(*hidden_speed)

            # Move toward decreasing x and keep y fixed.
            hidden[future, :, 0] = start[0] - speed * np.arange(step_count + 1) * dt
            hidden[future, :, 1] = start[1]

    return visible, hidden, has_hidden
