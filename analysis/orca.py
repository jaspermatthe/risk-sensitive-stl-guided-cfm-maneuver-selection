"""Draw the offset overtake in Section 3.3. Draw both ORCA construction figures."""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from matplotlib.colors import to_rgba

out = Path("outputs/figures")
ink, grey, light = "#182c39", "#516470", "#acb8bd"
blue, orange, green = "#185790", "#9e451e", "#166957"
peach, mint = "#f7e0d3", "#d8eee7"
plt.rcParams.update(
    {
        "font.size": 9,
        "text.color": ink,
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
    }
)
p = np.array([2.0, 0.5])
vA, vB = np.array([1.5, 0.0]), np.array([0.5, 0.0])
w = vA - vB
T, R = 3.0, 1.0
phi = np.arctan2(p[1], p[0])
alpha = np.arcsin(R / np.linalg.norm(p))
lo, hi = phi - alpha, phi + alpha


def direction(a):
    return np.array([np.cos(a), np.sin(a)])


d = direction(lo)
q = (w @ d) * d
u = q - w
vAc, vBc = vA + u / 2, vB - u / 2
tg = p @ q / (q @ q)


def label(ax, xy, s, c=ink, **kw):
    ax.text(*xy, s, color=c, **kw)


def dot(ax, xy, c, size=17):
    ax.scatter(*xy, s=size, facecolor=c, edgecolor="white", lw=0.5, zorder=8)


def arr(ax, a, b, c=blue, lw=1.5):
    ax.annotate(
        "",
        xy=b,
        xytext=a,
        arrowprops=dict(
            arrowstyle="-|>", color=c, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=9
        ),
        zorder=7,
    )


def line(ax, a, b, c, **kw):
    ax.plot([a[0], b[0]], [a[1], b[1]], color=c, **kw)


def disc(ax, center, r, col, fill, **kw):
    ax.add_patch(Circle(center, r, facecolor=fill, edgecolor=col, lw=1.2, **kw))


def panel(ax, box):
    ax.set_xlim(*box[:2])
    ax.set_ylim(*box[2:])
    ax.set_aspect("equal")
    ax.axis("off")


def title(fig, xy, s):
    fig.text(*xy, s, ha="left", va="top", fontsize=9.7, weight="bold", color=ink)


def body(ax, xy, rad, c):
    disc(ax, xy, rad, c, to_rgba(c, 0.14), zorder=3)
    dot(ax, xy, c, 12)


def strip():
    fig = plt.figure(figsize=(6.5, 1.04))
    for i, (t, name) in enumerate([(0, "Start"), (2, "Alongside"), (3, "Past")]):
        x = i / 3
        title(fig, (x + 0.012, 0.97), f"{name}  ·  {t} s")
        ax = fig.add_axes([x + 0.005, 0.02, 0.315, 0.72])
        panel(ax, (-0.62, 3.05, -0.64, 1.13))
        for y, c in [(0, blue), (0.5, orange)]:
            line(ax, (-0.58, y), (2.98, y), light, lw=0.65, ls=":")
        # Identical magnification, with the view centered on each pair.
        center = (vA * t + p + vB * t) / 2
        for xy, c, v in [(vA * t, blue, vA), (p + vB * t, orange, vB)]:
            pt = xy - np.array([center[0] - 1.15, 0])
            body(ax, pt, 0.5, c)
            if t == 0:
                arr(ax, pt, pt + v * 0.58, c, 1.3)
                label(
                    ax,
                    pt + [0, 0.03],
                    "A" if c == blue else "B",
                    c,
                    ha="right",
                    va="bottom",
                    weight="bold",
                    fontsize=8,
                )
    fig.savefig(out / "orca-offset-encounter.pdf")
    plt.close(fig)


def rays(ax):
    panel(ax, (-0.25, 4.13, -0.95, 1.76))
    disc(ax, p, R, orange, peach)
    for a in (lo, hi):
        line(ax, (0, 0), 5 * direction(a), orange, lw=1.05, ls=(0, (3, 2)))
        touch = direction(a) * (p @ direction(a))
        dot(ax, touch, orange, 13)
    line(ax, (0, 0), (3, 0), blue, lw=1.65)
    for t in (0, 2, 3):
        dot(ax, (t, 0), blue)
        label(
            ax,
            (t + (0.08 if t == 0 else 0.06), 0.09),
            f"{t} s",
            blue,
            ha="left",
            va="bottom",
            fontsize=8.5,
        )
    line(ax, p, p + direction(0.78), orange, lw=0.85)
    dot(ax, p, orange, 14)
    label(ax, (1.99, 0.69), "$B$", orange, ha="center")
    label(ax, (2.60, 1.28), "$R=1$ m", orange, fontsize=8.5)
    label(ax, (0.05, -0.61), "A’s path", blue, fontsize=8.4)


def obstacle(ax):
    panel(ax, (-0.10, 1.72, -0.45, 0.82))
    upper, lower = p + R * direction(hi + np.pi / 2), p + R * direction(lo - np.pi / 2)
    theta = np.linspace(hi + np.pi / 2, lo + 3 * np.pi / 2, 160)
    arc = (p[:, None] + np.array([np.cos(theta), np.sin(theta)])) / T
    edge = np.vstack([arc.T, 4 * direction(lo), 4 * direction(hi)])
    ax.add_patch(Polygon(edge, facecolor=peach, edgecolor="none"))
    for a, point in [(lo, lower / T), (hi, upper / T)]:
        line(ax, (0, 0), point, grey, lw=0.65, ls=":")
        line(ax, point, 4 * direction(a), orange, lw=1.25)
    for t, st in [(2, (0, (3, 3))), (3, (0, (1, 2)))]:
        disc(ax, p / t, R / t, "#b87858", "none", ls=st)
    ax.plot(*arc, color=orange, lw=1.6)
    line(ax, (0, 0), w, grey, lw=0.7)
    dot(ax, (0, 0), grey, 10)
    label(ax, (-0.015, -0.07), "0", grey, ha="right")
    arr(ax, w, q, blue, 1.6)
    dot(ax, w, blue)
    label(ax, (1.04, 0.02), "$w$", blue, weight="bold")
    label(ax, (q[0] - 0.04, q[1] - 0.02), "$q$", green, ha="right", va="top")
    label(ax, (1.04, 0.50), "2 s", orange, fontsize=8.3)
    label(ax, (0.59, 0.23), "3 s", orange, fontsize=8.3)
    label(ax, (1.14, -0.10), "$u$", blue, fontsize=9)


def half(ax):
    panel(ax, (1.13, 1.86, -0.36, 0.11))
    left, right = 1.13, 1.86

    def bound(x):
        return vAc[1] + np.tan(lo) * (x - vAc[0])

    ax.fill_between(
        [left, right], [-0.36, -0.36], [bound(left), bound(right)], color=mint
    )
    line(ax, (left, bound(left)), (right, bound(right)), green, lw=1.6)
    ax.axhline(0, color=light, lw=0.7, ls=":")
    arr(ax, vA, vAc, blue)
    dot(ax, vA, blue)
    label(ax, vA + [0.022, 0.015], "$v_A$", blue)
    label(ax, vAc + [0.022, 0.036], "$u/2$", blue)
    label(ax, (1.28, -0.29), "Allowed for A", green, weight="bold", fontsize=8.7)
    start = np.array([1.74, bound(1.74)])
    arr(ax, start, start + 0.094 * u / np.linalg.norm(u), green, 1.1)
    label(ax, start + [0.025, -0.061], "$n$", green)


def outcome(ax):
    panel(ax, (1.58, 4.28, -1.04, 1.61))
    for xy, v, c in [(np.zeros(2), vAc, blue), (p, vBc, orange)]:
        line(ax, xy, xy + 3 * v, c, lw=1.25, ls=(0, (3, 2)))
        body(ax, xy + tg * v, 0.5, c)
    a = tg * vAc
    b = p + tg * vBc
    line(ax, a, b, ink, lw=0.85)
    label(ax, a + [-0.4, -0.27], "A", blue, ha="right", weight="bold")
    label(ax, b + [0.48, 0.1], "B", orange, weight="bold")
    label(ax, (3.30, 0.12), "1 m", ink, fontsize=8.6)


def figure():
    fig = plt.figure(figsize=(6.5, 3.48))
    positions = [
        (0.007, 0.52, 0.478, 0.385),
        (0.521, 0.52, 0.474, 0.385),
        (0.024, 0.065, 0.45, 0.335),
        (0.525, 0.015, 0.47, 0.43),
    ]
    for draw, box in zip([rays, obstacle, half, outcome], positions):
        draw(fig.add_axes(box))
    for xy, s in [
        ((0.007, 0.982), "(a)  Which headings reach B?"),
        ((0.516, 0.982), "(b)  Which velocities overlap by 3 s?"),
        ((0.007, 0.474), "(c)  Give A half the correction"),
        ((0.516, 0.474), "(d)  The walkers just graze"),
    ]:
        title(fig, xy, s)
    fig.savefig(out / "orca-construction.pdf")
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    out = parser.parse_args().output / "figures"
    out.mkdir(parents=True, exist_ok=True)
    strip()
    figure()
