"""Rebuild the component examples from their original scenes, ticks and draw counts."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import forecast_settings, sample_settings
from src.episode import _read_record, _walk
from src.forecast import forecast_futures
from src.generation import sample_candidates
from src.planner import Components
from src.run import model
from src.scene import Crowd, starting_positions
from src.study import Case
from .figures import save


def illustration(scene, alpha, ticks):
    case = Case(scene, "guided", alpha)
    c = case.settings()
    # The methods illustrations use one draw in the closed-loop controller.
    c.draws = 1
    network, scale = model()
    seed, poses, people, decisions = _walk(
        network, scale, 1, alpha, c, "guided", ticks, Components()
    )
    return c, seed, poses, people, decisions


def render(output):
    out = output / "figures"
    out.mkdir(parents=True, exist_ok=True)
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    case = Case(3, "guided", 0.925)
    record = _read_record(output / case.key / "episode.json.gz")
    scores = pd.DataFrame(record["decisions"][1]["scores"])
    scores.loc[scores.groupby("mode").J.idxmin()].to_csv(
        tables / "worked-scores.csv", index=False
    )

    c, _, poses, people, decisions = illustration(3, 0.9, 8)
    d = decisions[7]
    obs = d["observation"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5), layout="constrained")
    ax = axes[0, 0]
    ax.plot(*people[7].T, ".", color="gray")
    ax.plot(*np.asarray(obs["xy"]).T, "o", color="#387d78")
    ax.plot(*poses[7, :2], "ks")
    ax.set_title("Observe")
    ax.set_aspect("equal")
    forecasts = forecast_futures(obs, d["forecast_seed"], **forecast_settings(c))[0]
    who = list(obs["ids"]).index(1)
    t = np.arange(forecasts.shape[2]) * c.dt
    low, median, high = np.percentile(forecasts[:, who, :, 0], [10, 50, 90], axis=0)
    ax = axes[0, 1]
    ax.fill_between(t, low, high, alpha=0.2)
    ax.plot(t, median)
    ax.set(title="Forecast", xlabel="Future time (s)", ylabel="Walker x (m)")
    network, scale = model()
    settings = sample_settings(c)
    settings.update(draws=3, gain=0.0)
    raw = sample_candidates(
        network,
        scale,
        poses[7],
        d["history"],
        d["lead_xy"],
        d["seed"],
        modes=("follow",),
        **settings,
    )
    ax = axes[1, 0]
    for r in raw:
        ax.plot(*r["path"][:, :2].T)
    ax.set(title="Generate", xlabel="Hallway x (m)", ylabel="Hallway y (m)")
    c = case.settings()
    lead = np.column_stack(
        (c.robot_start + 0.85 + c.dt * np.arange(61), np.full(61, c.home_y))
    )
    guided = sample_candidates(
        network,
        scale,
        [c.robot_start, c.home_y, 0],
        np.zeros((c.history_ticks, 2)),
        lead,
        2,
        **sample_settings(c),
    )
    ax = axes[1, 1]
    for r in guided:
        if r["draw"] == 1:
            ax.plot(*r["path"][:, :2].T, label=r["mode"])
    ax.set(title="Guide", xlabel="Hallway x (m)", ylabel="Hallway y (m)")
    ax.legend(fontsize=7)
    ax = axes[0, 2]
    winners = scores.loc[scores.groupby("mode").J.idxmin()]
    ax.bar(winners["mode"], winners.J)
    ax.set(title="Score", ylabel="Minimum candidate score (m)")
    c, seed, poses, people, _ = illustration(77, 0.0, 24)
    starts, _ = starting_positions(1, c)
    crowd = Crowd(starts, seed, c)
    baseline = np.stack([starts, *(crowd.step() for _ in range(24))])
    ax = axes[1, 2]
    for series, label in [
        (people[:, 1], "With robot"),
        (baseline[:, 1], "Without robot"),
    ]:
        ax.plot(*series.T, label=label)
    shift = np.linalg.norm(people[-1, 1] - baseline[-1, 1])
    ax.set(title="Respond", xlabel="Hallway x (m)", ylabel="Hallway y (m)")
    ax.legend(fontsize=7)
    print(f"Walker displacement at tick 24: {100 * shift:.2f} cm")
    save(fig, out, "control-loop-examples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    render(parser.parse_args().output)
