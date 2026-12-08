"""Extract component settings from the thesis configuration."""


def parameters(c, *names):
    """Copy named settings for a planner call."""
    return {name: getattr(c, name) for name in names}


def sample_settings(c):
    """Return the shared model, unicycle, and maneuver settings."""
    return dict(
        parameters(
            c,
            "dt",
            "goal_x",
            "goal_radius",
            "draws",
            "flow_steps",
            "speed_limit",
            "turn_limit",
            "lookahead",
            "peek_y",
            "follow_lane_tolerance",
            "peek_lane_tolerance",
            "follow_rear_gap",
            "peek_rear_gap",
            "follow_rear_gap_tolerance",
            "lane_entry_seconds",
            "pass_lead_distance",
            "pass_b_lane_weight",
            "pass_b_clearance_weight",
            "pass_b_guidance_margin",
            "wall_clearance",
            "wall_guidance_weight",
            "progress_ticks",
            "progress_distance",
            "progress_guidance_weight",
            "gain",
            "temperature",
            "flow_exponent",
        ),
        follow_y=c.home_y,
        hallway_width=c.width,
        robot_radius=c.robot_radius,
    )


def forecast_settings(c):
    return parameters(
        c,
        "futures",
        "horizon",
        "dt",
        "visible_std",
        "hidden_probability",
        "hidden_speed",
    )


def score_settings(c):
    return parameters(
        c,
        "robot_radius",
        "ped_radius",
        "goal_x",
        "risk_clearance",
        "visible_weight",
        "hidden_weight",
        "progress_weight",
    )
