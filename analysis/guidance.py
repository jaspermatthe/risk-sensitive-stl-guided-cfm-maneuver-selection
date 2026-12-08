"""Regenerate the fixed-draw and prescribed-switch examples independently of the cohort."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import sample_settings
from src.generation import sample_candidates
from src.study import Case
from src.run import model
from .figures import save


def examples(output):
    out = output / "figures"
    out.mkdir(parents=True, exist_ok=True)
    c = Case(3, "guided", 0.9).settings()
    network, scale = model()
    fig, axes = plt.subplots(
        4, 3, figsize=(7, 4.3), sharex=True, sharey=True, layout="constrained"
    )
    for row, speed in enumerate((0.5, 1.0, 1.5, 3.0)):
        ticks = np.arange(61)
        lead = np.column_stack(
            (c.robot_start + 0.85 + speed * c.dt * ticks, np.full(len(ticks), c.home_y))
        )
        candidates = sample_candidates(
            network,
            scale,
            [c.robot_start, c.home_y, 0],
            np.zeros((c.history_ticks, 2)),
            lead,
            2,
            **sample_settings(c),
        )
        for col, item in enumerate(r for r in candidates if r["draw"] == 1):
            ax = axes[row, col]
            xy = item["path"][:, :2]
            ax.plot(*xy.T, color=["#27649B", "#A05E0F", "#8652A0"][col])
            ax.plot(*xy[-1], "o", mfc="white")
            ax.plot(*lead[-1], "kD", ms=4)
            ax.set(xlim=(-0.1, 20.4), ylim=(-1.25, 1.25))
            for side in [-1, 1]:
                ax.axhline(side * c.width / 2, color="gray", lw=0.6)
            if row == 0:
                ax.set_title(item["mode"].title())
            if col == 0:
                ax.set_ylabel(f"{speed:g} m/s")
    fig.supxlabel("Distance along hallway (m)")
    save(fig, out, "fixed-lead-speed-grid")
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), layout="constrained")
    split, n, speed = 22, 48, 0.8
    lead_x = c.robot_start + 0.8 + np.arange(split + n + 1) * c.dt * speed
    lead = np.column_stack((lead_x, np.full(len(lead_x), c.home_y)))
    for ax, (target, y0, y1, draw) in zip(
        axes, [("peek", c.home_y, c.peek_y, 2), ("follow", c.peek_y, c.home_y, 1)]
    ):
        pose = [lead_x[split] - 0.8, y0, 0]
        candidates = sample_candidates(
            network,
            scale,
            pose,
            np.tile([speed, 0], (c.history_ticks, 1)),
            lead[split:],
            2,
            modes=(target,),
            **sample_settings(c),
        )
        selected = next(r for r in candidates if r["draw"] == draw)
        lateral = np.r_[np.full(split, y0), selected["path"][:, 1]]
        ax.plot(np.arange(len(lateral)) * c.dt, lateral)
        for y in (y0, y1):
            ax.axhspan(y - 0.1, y + 0.1, alpha=0.12)
        ax.axvline(split * c.dt, color="gray", ls="--")
        ax.axvline(split * c.dt + 0.8, color="gray", ls=":")
        ax.set(
            xlabel="Time (s)",
            ylabel="Lateral position (m)",
            title=f"Switch to {target.title()}",
        )
    save(fig, out, "lane-switch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    examples(parser.parse_args().output)
