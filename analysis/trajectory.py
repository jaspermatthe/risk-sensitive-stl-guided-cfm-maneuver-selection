"""Plot the robot and pedestrians from one recorded simulation."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.episode import _read_record
from src.study import Case
from .figures import save


def plot(path, folder):
    record = _read_record(path)
    poses = np.asarray(record["poses"])
    people = np.asarray(record["people"])
    fig, ax = plt.subplots(figsize=(8, 2.6), layout="constrained")
    for walker in range(people.shape[1]):
        ax.plot(
            *people[:, walker].T,
            lw=0.9,
            alpha=0.6,
            color="gray",
            label="Pedestrians" if walker == 0 else None,
        )
    ax.plot(*poses[:, :2].T, color="#196384", lw=1.8, label="Robot")
    ax.plot(*poses[0, :2], "o", color="#196384")
    ax.set(
        xlabel="Hallway x (m)",
        ylabel="Hallway y (m)",
        title=f"Layout {record['provenance']['case']['scene']} · α = {record['alpha']}",
    )
    ax.legend()
    folder.mkdir(parents=True, exist_ok=True)
    save(fig, folder, "trajectory")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--episode", type=Path)
    args = parser.parse_args()
    plot(
        args.episode or args.output / Case(51, "guided", 0.95).key / "episode.json.gz",
        args.output / "figures",
    )
