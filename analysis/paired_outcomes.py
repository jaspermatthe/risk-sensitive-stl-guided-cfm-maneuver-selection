"""Measure episode outcomes and bootstrap paired risk contrasts within each gap pattern."""

from collections import defaultdict
import json
import numpy as np

SEED = 62111
DRAWS = 4000

METRICS = {
    "arrived": "percent",
    "timeout": "percent",
    "had_contact": "percent",
    "contact_free_arrival": "percent",
    "pedestrian_contact": "percent",
    "wall_contact": "percent",
    "min_clearance_m": "median_m",
    "min_wall_clearance_m": "median_m",
    "time_s": "median_s",
    "deviation_m": "median_m",
    "pass_selected": "percent",
    "overtook_lead": "percent",
    "recorded_merge": "percent",
    "follow_ticks": "median_ticks",
    "peek_ticks": "median_ticks",
    "pass_ticks": "median_ticks",
    "hold_ticks": "median_ticks",
}


def measures(record):
    """Use actual robot and walker 0 positions for the physical overtake."""
    outcomes = record["outcomes"]
    decisions = record["decisions"]
    people = np.asarray(record["people"])
    pose = np.asarray(record["poses"])
    lead_gap = pose[:, 0] - people[:, 0, 0]
    modes = [d["mode"] for d in decisions]
    if len(modes) + 1 != len(lead_gap) or not set(modes) <= {
        "hold",
        "follow",
        "peek",
        "pass",
    }:
        raise ValueError("Invalid decision sequence.")
    ticks = {
        f"{mode}_ticks": modes.count(mode)
        for mode in ("follow", "peek", "pass", "hold")
    }
    if any(
        outcomes[k] != ticks[k] for k in ("follow_ticks", "peek_ticks", "pass_ticks")
    ):
        raise ValueError(
            "Recorded maneuver counts disagree with the decision sequence."
        )
    merges = sum(d["completed_pass"] for d in decisions)
    if merges != outcomes["passes"] or merges not in (0, 1):
        raise ValueError("Invalid merge count.")
    arrived = outcomes["goal"]
    ped, wall = outcomes["pedestrian_contact"], outcomes["wall_contact"]
    contact = ped or wall
    if outcomes["contact_free"] != (arrived and not contact) or arrived != (
        outcomes["time_s"] is not None
    ):
        raise ValueError("Arrival, time, and contact fields disagree.")
    return dict(
        arrived=arrived,
        timeout=not arrived,
        had_contact=contact,
        contact_free_arrival=arrived and not contact,
        pedestrian_contact=ped,
        wall_contact=wall,
        **{
            k: outcomes[k]
            for k in (
                "min_clearance_m",
                "min_wall_clearance_m",
                "deviation_m",
                "time_s",
            )
        },
        pass_selected=("pass" in modes),
        overtook_lead=bool(((lead_gap[:-1] <= 0) & (lead_gap[1:] > 0)).any()),
        recorded_merge=bool(merges),
        **ticks,
    )


def statistic(values, stat, axis=None):
    if not len(values):
        return None
    if stat == "percent":
        return 100 * np.mean(values, axis=axis)
    return np.median(values, axis=axis)


def paired(left, right, targeted, metric, bootstrap=True):
    """Resample each eligible layout pair within its frozen gap pattern."""
    stat = METRICS[metric]
    layouts = sorted(set(left) & set(right) & targeted)
    for i in layouts:
        if (left[i]["layout_seed"], left[i]["pattern"]) != (
            right[i]["layout_seed"],
            right[i]["pattern"],
        ):
            raise ValueError(f"Paired seed or stratum mismatch for {i}")
    valid = [
        i
        for i in layouts
        if left[i][metric] is not None and right[i][metric] is not None
    ]
    groups = defaultdict(list)
    for j, i in enumerate(valid):
        groups[left[i]["pattern"]].append(j)
    a = np.array([left[i][metric] for i in valid], dtype=float)
    b = np.array([right[i][metric] for i in valid], dtype=float)
    diff = lo = hi = av = bv = None
    if valid:
        av, bv = statistic(a, stat), statistic(b, stat)
        diff = av - bv
        if bootstrap and set(layouts) == targeted:
            rng = np.random.default_rng(SEED)
            strata = [np.asarray(g) for _, g in sorted(groups.items())]
            indices = np.concatenate(
                [rng.choice(g, size=(DRAWS, len(g))) for g in strata], axis=1
            )
            draws = statistic(a[indices], stat, 1) - statistic(b[indices], stat, 1)
            lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(
        metric=metric,
        statistic=stat,
        difference_unit="percentage_points"
        if stat == "percent"
        else stat.split("_")[-1],
        target_layouts=len(targeted),
        observed_pairs=len(layouts),
        eligible_pairs=len(valid),
        eligible_by_pattern=json.dumps(
            {k: len(g) for k, g in sorted(groups.items())}, separators=(",", ":")
        ),
        left_value=av,
        right_value=bv,
        left_minus_right=diff,
        lower95=lo,
        upper95=hi,
        bootstrap_draws=DRAWS if lo is not None else 0,
        scope="complete" if set(layouts) == targeted else "partial_observed_layouts",
    )
