"""Render the thesis result figures from generated episodes and summary tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import pandas as pd

from src.episode import _read_record
from src.study import Case, layouts

LABELS = {
    "guided": "Follow–Peek–Pass",
    "no_peek": "Follow–Pass",
    "follow_only": "Follow-only",
}
COLORS = {"guided": "#ff7f0e", "no_peek": "#1f77b4"}


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def snapshot(ax, poses, people, tick, xlim):
    ax.plot(*poses[: tick + 1, :2].T, color="#196384", lw=1.2)
    for point, color in zip(
        [poses[tick, :2], *people[tick]], ["#196384", "#353c42", *(["#bf702b"] * 4)]
    ):
        ax.add_patch(Circle(point, 0.28, color=color))
    ax.set(xlim=xlim, ylim=(-1.17, 1.17), yticks=[], aspect="equal")


def tracks(output, scene, alpha, policy):
    cohort = "followup" if policy == "follow_only" else "defense"
    path = output / Case(scene, policy, alpha, cohort=cohort).key / "episode.json.gz"
    record = _read_record(path)
    return np.asarray(record["poses"]), np.asarray(record["people"])


def encounters(output, folder):
    fig, axes = plt.subplots(3, 2, figsize=(7, 3.25), layout="constrained")
    for row, policy in enumerate(("follow_only", "no_peek", "guided")):
        poses, people = tracks(output, 3, 0.85, policy)
        for col, (tick, limits) in enumerate(((21, (0, 11)), (90, (5, 22)))):
            snapshot(axes[row, col], poses, people, tick, limits)
            if col == 0:
                axes[row, col].set_title(LABELS[policy], loc="left", fontsize=9)
            if row == 0:
                axes[row, col].set_title(f"{tick / 10:g} s", loc="right", fontsize=9)
    fig.supxlabel("Distance along hallway (m)")
    save(fig, folder, "three-planners")
    fig, axes = plt.subplots(2, 2, figsize=(7, 3.45), layout="constrained")
    for row, (policy, tick) in enumerate((("no_peek", 20), ("guided", 76))):
        poses, people = tracks(output, 15, 0.925, policy)
        center = poses[tick, 0]
        snapshot(axes[row, 0], poses, people, tick, (center - 5, center + 5))
        axes[row, 0].set_title(f"{LABELS[policy]} · {tick / 10:g} s", fontsize=9)
        relative = poses[:, None, :2] - people
        delta = np.diff(relative, axis=0)
        fraction = np.clip(
            -np.sum(relative[:-1] * delta, axis=2)
            / np.maximum(np.sum(delta**2, axis=2), 1e-20),
            0,
            1,
        )
        gap = 100 * (
            np.linalg.norm(relative[:-1] + fraction[:, :, None] * delta, axis=2).min(
                axis=1
            )
            - 0.56
        )
        ax = axes[row, 1]
        ax.plot(np.arange(len(gap)) * 0.1, gap)
        ax.axhline(0, ls="--", color="gray")
        ax.axvline(0.1 * tick, ls=":", color="gray")
        ax.set(xlim=(0, 10), ylim=(-15, 90), ylabel="Clearance (cm)")
        k = gap.argmin()
        ax.annotate(f"{gap[k]:+.1f} cm", (k / 10, gap[k]), fontsize=8)
    axes[1, 1].set_xlabel("Time (s)")
    save(fig, folder, "gap-encounter")


def confidence(output, folder):
    table = pd.read_csv(output / "tables/confidence-summary.csv")
    panels = [
        (
            "sweep-rates",
            ["contact_free", "passed"],
            ["Contact-free arrivals (%)", "Completed merges (%)"],
        ),
        (
            "sweep-cont",
            ["time_s", "deviation_m", "min_clearance_m"],
            ["Arrival time (s)", "Walker deviation (cm)", "Minimum clearance (cm)"],
        ),
    ]
    for name, metrics, labels in panels:
        fig, axes = plt.subplots(
            1, len(metrics), figsize=(7.1, 2.7), layout="constrained"
        )
        for ax, metric, label in zip(axes, metrics, labels):
            for policy, color in COLORS.items():
                cell = table[
                    (table.planner == policy) & (table.metric == metric)
                ].sort_values("alpha")
                ax.plot(
                    range(len(cell)),
                    cell.value,
                    "o-",
                    ms=3,
                    color=color,
                    label=LABELS[policy],
                )
                ax.set_xticks(
                    range(len(cell)),
                    [f"{a:g}" for a in cell.alpha],
                    rotation=65,
                    fontsize=8,
                )
            ax.grid(axis="y", alpha=0.2)
            ax.set_title(label, fontsize=9)
        axes[0].legend(fontsize=7)
        fig.supxlabel("Risk confidence α")
        save(fig, folder, name)
    fig, ax = plt.subplots(figsize=(6.2, 3.05), layout="constrained")
    for policy, color in COLORS.items():
        data = table[table.planner == policy].pivot(
            index="alpha", columns="metric", values="value"
        )
        ax.plot(data.time_s, data.deviation_m, "o-", color=color, label=LABELS[policy])
        if policy == "guided":
            for alpha in (0.85, 0.9, 0.95):
                row = data.loc[alpha]
                ax.annotate(f"α = {alpha:g}", (row.time_s, row.deviation_m), fontsize=8)
    ax.set(xlabel="Median arrival time (s)", ylabel="Median walker deviation (cm)")
    ax.legend()
    save(fig, folder, "time-vs-deviation")


def effects(output, folder):
    table = pd.read_csv(output / "tables/risk-effects.csv")
    groups = [
        [(0.85, 20, 0), (0.85, 0, 19.5), (0.95, 20, 0), (0.95, 0, 19.5)],
        [(0.85, 10, 19.5), (0.85, 40, 19.5), (0.85, 20, 9.75), (0.85, 20, 39)],
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8, 4.8), layout="constrained")
    for row, settings in enumerate(groups):
        for col, (metric, title) in enumerate(
            [
                ("contact_free_arrival", "Contact-free arrivals (pp)"),
                ("time_s", "Median arrival time (s)"),
            ]
        ):
            ax = axes[row, col]
            for j, (alpha, v, h) in enumerate(settings):
                cells = table.query(
                    "alpha==@alpha and visible==@v and hidden==@h and metric==@metric"
                )
                for item in cells.itertuples():
                    center = item.left_minus_right
                    y = (
                        j
                        if row == 0
                        else j + (0.12 if item.policy == "no_peek" else -0.12)
                    )
                    ax.plot(
                        [item.lower95, item.upper95], [y, y], color=COLORS[item.policy]
                    )
                    ax.plot(
                        center,
                        y,
                        "o",
                        color=COLORS[item.policy],
                        ms=4,
                        label=LABELS[item.policy] if j == 0 else None,
                    )
            ax.set_yticks(
                range(4),
                [f"α={a:g}, ({v:g}, {h:g})" for a, v, h in settings]
                if col == 0
                else [],
            )
            ax.invert_yaxis()
            ax.axvline(0, color="gray", ls="--")
            ax.set_title(title, fontsize=10)
    axes[1, 1].legend(fontsize=7)
    save(fig, folder, "risk-term-effects")


def initial_layouts(folder):
    fig, axes = plt.subplots(4, 1, figsize=(7, 3.8), layout="constrained")
    for ax, scene in zip(axes, [3, 15, 5, 8]):
        layout = layouts()[str(scene)]
        people = [[layout["lead_x"], -0.504]] + [
            [x, 0.504] for x in layout["oncoming_x"]
        ]
        snapshot(ax, np.array([[0.65, -0.504, 0]]), np.array([people]), 0, (0, 25))
        ax.set_title(f"Layout {scene} · {layout['pattern']}", loc="left", fontsize=9)
    save(fig, folder, "initial-layouts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    folder = args.output / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    initial_layouts(folder)
    confidence(args.output, folder)
    encounters(args.output, folder)
    effects(args.output, folder)
