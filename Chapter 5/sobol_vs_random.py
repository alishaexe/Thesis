"""
sobol_vs_random.py
==================
Compares 256 pseudo-random points (left) with 256 points from a scrambled Sobol
sequence (right) in the unit square. Points are coloured by the order in which
they are generated: the first 10 in red, points 11-100 in blue and points
101-256 in green, so you can see that every stage of the Sobol sequence covers
the square evenly, while random points leave gaps and clusters.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import qmc

N = 256
SEED = 42

rand = np.random.default_rng(SEED).random((N, 2))
sobol = qmc.Sobol(d=2, scramble=True, seed=SEED).random(N)   # N must be a power of 2

groups = [(0, 10, "orange"), (10, 100, "indigo"), (100, N, "limegreen")]

fig, axes = plt.subplots(1, 2, figsize=(8, 4))
for ax, pts, title in zip(axes, (rand, sobol), ("Pseudo-random", "Sobol")):
    for start, end, colour in groups:
        ax.scatter(pts[start:end, 0], pts[start:end, 1], s=22,
                   facecolors="none", edgecolors=colour, linewidths=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=12)

plt.tight_layout()
plt.savefig("sobol_vs_random.pdf", bbox_inches="tight")   # vector, for the thesis
plt.savefig("sobol_vs_random.png", dpi=200, bbox_inches="tight")
plt.show()
