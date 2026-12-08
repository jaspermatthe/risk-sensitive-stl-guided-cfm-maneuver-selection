"""Recreate the worked circular-obstacle CFM example in the background chapter."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.generation import rollout_unicycle
from src.run import model
from src.study import Case
from .figures import save


def figure(output):
    c = Case(3, "guided", 0.9).settings()
    network, scale = model()
    history = torch.zeros(1, 2, c.history_ticks)
    start = torch.zeros(1, 2)
    goal = torch.tensor([[8.0, 0.0]])
    center = torch.tensor([4.0, 0.0])
    radius = 0.82
    noise = torch.randn(1, 2, 56, generator=torch.Generator().manual_seed(9))[
        :, :, c.history_ticks :
    ]

    def rollout(z):
        poses, _ = rollout_unicycle(
            z.transpose(1, 2) * scale,
            [0.0, 0.0, 0.0],
            c.dt,
            c.speed_limit,
            c.turn_limit,
            c.lookahead,
        )
        return poses[0, :, :2]

    def paths(guided):
        z = noise.clone()
        frames = []
        for k in range(25):
            frames.append(rollout(z).detach().numpy())
            if k == 24:
                break
            t = k / 24
            with torch.no_grad():
                field = network(
                    torch.cat((history, z), dim=-1),
                    torch.tensor([t]),
                    start=start,
                    goal=goal / scale,
                )[:, :, c.history_ticks :]
            if guided and k >= 13:
                endpoint = (z + (1 - t) * field).detach().requires_grad_()
                margins = (
                    torch.linalg.vector_norm(rollout(endpoint) - center, dim=-1)
                    - radius
                )
                score = -torch.logsumexp(-7 * margins, dim=0) / 7
                (gradient,) = torch.autograd.grad(score, endpoint)
                field = field + 30 * gradient
            z = (z + field / 24).detach()
        return frames

    raw, guided = paths(False), paths(True)
    out = output / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(7, 1.9), layout="constrained")
    for ax, k in zip(axes, (0, 12, 16, 24)):
        ax.add_patch(plt.Circle(center, radius, color="#d8c3bf"))
        ax.plot(*raw[k].T, "--", color="gray", lw=1)
        ax.plot(*guided[k].T, color="#167366")
        ax.plot(0, 0, "ko", ms=3)
        ax.plot(8, 0, "k*", ms=5)
        ax.set(
            aspect="equal", xlim=(-0.9, 8.6), ylim=(-1.45, 2.15), title=f"τ = {k}/24"
        )
        ax.axis("off")
    save(fig, out, "stl-guidance-snapshots")
    for label, frames in (("unguided", raw), ("guided", guided)):
        print(
            f"{label} minimum margin: {np.linalg.norm(frames[-1] - center.numpy(), axis=1).min() - radius:.6f} m"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    figure(parser.parse_args().output)
