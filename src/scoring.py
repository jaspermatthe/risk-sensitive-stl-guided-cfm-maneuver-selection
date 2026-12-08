"""Evaluate clearance risks and goal progress."""

import numpy as np
import pandas as pd
from .scene import swept_distance


def empirical_cvar(losses, alpha):
    """Average the worst 1 − alpha fraction, including a fractional boundary sample."""
    # 3. Give each loss in the tail equal weight. If the tail size is not an
    # integer, the loss at its boundary receives the remaining fractional weight.
    tail_size = len(losses) * (1.0 - alpha)
    tail_weights = np.clip(tail_size - np.arange(len(losses)), 0.0, 1.0)
    tail_weights /= tail_weights.sum()

    return float(np.sort(losses)[::-1] @ tail_weights)


def score_candidates(
    candidates,
    forecasts,
    alpha,
    *,
    robot_radius,
    ped_radius,
    goal_x,
    risk_clearance=0.50,
    visible_weight=6.0,
    hidden_weight=6.0,
    progress_weight=1.0,
    risk_measure=empirical_cvar,
):
    """Score each candidate for pedestrian risk and goal progress.

    1. Find the closest approach within each future. Interpolate both
       positions between ticks and subtract the body radii from the distance.
    2. Convert the smallest body clearance to a loss. The loss is the
       shortfall below the desired clearance. An empty future has zero loss.
    3. Average the worst fraction (1 - alpha) of losses for each source.
       Add the two weighted CVaR values and subtract weighted goal progress.
       Lower J is better. Exact STL robustness rho is a diagnostic.

    Args:
        candidates: Candidate records from sample_candidates, in output order.
        forecasts: Tuple (visible, hidden, has_hidden) from forecast_futures.
            Visible paths have shape [F, P, T, 2]. Hidden paths have shape
            [F, T, 2]. The Boolean array [F] marks futures with a hidden walker.
        alpha: CVaR level in [0, 1). Zero averages all futures.
        robot_radius, ped_radius: Body radii in m.
        goal_x: Longitudinal goal position in m.
        risk_clearance: Desired clearance between body edges in m.
        visible_weight, hidden_weight, progress_weight: Score weights.

    Returns:
        A DataFrame in candidate order with mode, draw, rho, visible, hidden,
        progress, and J. The two CVaR values, progress, and J are in m.

    References:
        Rockafellar and Uryasev (2000).

    """
    visible, hidden, has_hidden = forecasts
    visible = np.asarray(visible, dtype=float)
    hidden = np.asarray(hidden, dtype=float)
    has_hidden = np.asarray(has_hidden, dtype=bool)
    if visible.ndim != 4 or visible.shape[-1] != 2:
        raise ValueError("Supply visible forecasts with shape [F, P, T, 2].")
    future_count = len(visible)
    if hidden.shape != (future_count, visible.shape[2], 2) or has_hidden.shape != (
        future_count,
    ):
        raise ValueError("Supply matching visible and hidden forecast dimensions.")
    if future_count == 0 or not 0 <= alpha < 1:
        raise ValueError("Supply at least one future and set alpha in [0, 1).")

    def clearance_losses(path_xy, pedestrian_paths):
        """Return one loss per future for this source."""
        if pedestrian_paths.shape[1] == 0:
            return np.zeros(len(pedestrian_paths))

        # 1. In relative coordinates, closest approach is the point on each
        # segment nearest the origin. Both bodies use the same time fraction.
        relative = path_xy - pedestrian_paths[:, :, : len(path_xy), :]
        # 2. Keep the smallest clearance across pedestrians and time intervals.
        centre_distance = swept_distance(relative).min(axis=(1, 2))
        body_clearance = centre_distance - robot_radius - ped_radius
        return np.maximum(0.0, risk_clearance - body_clearance)

    # Evaluate occupied hidden tracks only. Keep absent futures in the CVaR as zeros.
    occupied_paths = hidden[has_hidden, None, :, :]
    rows = []
    for candidate in candidates:
        path = np.asarray(candidate["path"], dtype=float)
        if (
            path.ndim != 2
            or path.shape[1] != 3
            or not 1 <= len(path) <= visible.shape[2]
        ):
            raise ValueError(
                "Supply a path with shape [H+1, 3] within the forecast horizon."
            )
        path_xy = path[:, :2]
        visible_losses = clearance_losses(path_xy, visible)
        hidden_losses = np.zeros(future_count)
        hidden_losses[has_hidden] = clearance_losses(path_xy, occupied_paths)

        visible_cvar = risk_measure(visible_losses, alpha)
        hidden_cvar = risk_measure(hidden_losses, alpha)
        progress = abs(goal_x - path[0, 0]) - abs(goal_x - path[-1, 0])
        score = (
            visible_weight * visible_cvar
            + hidden_weight * hidden_cvar
            - progress_weight * progress
        )
        rows.append(
            dict(
                mode=candidate["mode"],
                draw=candidate["draw"],
                rho=candidate["rho"],
                visible=visible_cvar,
                hidden=hidden_cvar,
                progress=progress,
                J=score,
            )
        )

    return pd.DataFrame(
        rows, columns=["mode", "draw", "rho", "visible", "hidden", "progress", "J"]
    )
