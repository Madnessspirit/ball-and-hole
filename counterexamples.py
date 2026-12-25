# Three small instances where the lifted relaxation is not exact,
# and the two figures of the note.
#
#     python counterexamples.py        (a few seconds)
#
# Writes results/counterexamples.txt and the figures.

import matplotlib.pyplot as plt
import numpy as np

from relaxations import grid_optimum, lifted, shor, true_optimum

# name: (Q, q, c, r)
EXAMPLES = {
    "Example 1": (np.array([[-1.0]]), np.array([-0.3]), np.array([0.8]), 0.4),
    "Example 2": (np.diag([-0.2, 2.0]), np.array([-0.1, 0.0]), np.array([0.6, 0.0]), 0.6),
    "Example 3": (np.diag([-0.15, 1.5]), np.array([-0.05, 0.05]), np.array([1.2, 0.9]), 1.3),
}


def print_examples():
    lines = []
    for name, (Q, q, c, r) in EXAMPLES.items():
        optimum, x = true_optimum(Q, q, c, r)
        lines.append(f"{name}: Q = {Q.tolist()}, q = {q.tolist()}, c = {c.tolist()}, r = {r}")
        lines.append(f"    true optimum       {optimum:9.5f}   at x = {x.round(4).tolist()}")
        if len(q) == 2:
            lines.append(f"    grid check         {grid_optimum(Q, q, c, r):9.5f}")
        lines.append(f"    Shor relaxation    {shor(Q, q, c, r)[0]:9.5f}")
        lines.append(f"    lifted relaxation  {lifted(Q, q, c, r)[0]:9.5f}\n")
    text = "\n".join(lines)
    print(text)
    open("results/counterexamples.txt", "w").write(text)


def draw_examples():
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    for ax, name in zip(axes, ["Example 2", "Example 3"]):
        Q, q, c, r = EXAMPLES[name]
        side = np.linspace(-1.05, 1.05, 800)
        x1, x2 = np.meshgrid(side, side)
        allowed = (x1**2 + x2**2 <= 1) & ((x1 - c[0])**2 + (x2 - c[1])**2 >= r**2)
        f = Q[0, 0] * x1**2 + Q[1, 1] * x2**2 + 2 * q[0] * x1 + 2 * q[1] * x2

        ax.contourf(x1, x2, allowed, levels=[0.5, 1.5], colors=["#e4edf9"])
        ax.contour(x1, x2, np.where(allowed, f, np.nan), levels=12, colors="grey", linewidths=0.5)
        angle = np.linspace(0, 2 * np.pi, 400)
        ax.plot(np.cos(angle), np.sin(angle), "k", lw=1)
        ax.plot(c[0] + r * np.cos(angle), c[1] + r * np.sin(angle), "k--", lw=1)

        if name == "Example 2":
            minimisers = np.array([[-1, 0], [0, 0]])        # there are two, both with value 0
        else:
            minimisers = np.array([true_optimum(Q, q, c, r)[1]])
        _, Z = lifted(Q, q, c, r)
        ax.plot(*minimisers.T, "*", ms=14, color="#d1495b", ls="none", label="true minimiser")
        ax.plot(*Z[:2, 3], "o", ms=8, color="#257de0", ls="none", label="point of the lifted relaxation")
        ax.set(title=name, xlabel="$x_1$", ylabel="$x_2$", aspect="equal", xlim=(-1.1, 1.1), ylim=(-1.1, 1.1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig("results/examples.pdf")


def draw_dimension_one():
    """n = 1: the feasible set is [-1, b] with b = c - r. The hardest objective
    is f(x) = (x + 1)(b - x), zero at both ends, so its true minimum is 0."""
    fig, ax = plt.subplots(figsize=(6, 3.1))
    for c, style in ((0.4, "-"), (0.8, "--"), (1.2, ":")):
        radii = np.arange(abs(c - 1) + 0.05, 1.3, 0.025)
        gaps = []
        for r in radii:
            b = c - r
            value, _ = lifted(np.array([[-1.0]]), np.array([(b - 1) / 2]), np.array([c]), r)
            gaps.append(-(value + b))
        ax.plot(radii, gaps, style, color="#257de0", lw=2, label=f"c = {c}")
    ax.axvline(1, color="grey", lw=1)
    ax.set(xlabel="radius r of the hole", ylabel="gap")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("results/dimension_one.pdf")


if __name__ == "__main__":
    print_examples()
    draw_examples()
    draw_dimension_one()
