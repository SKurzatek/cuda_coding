#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D)

# Load 3D history
points_df = pd.read_csv("data/points_history_3d.csv")
cent_df   = pd.read_csv("data/centroids_history_3d.csv")

# Assume iterations are 0..max_iter-1
max_iter = points_df["iter"].max() + 1

# Optional: downsample points per frame for speed
MAX_POINTS_PER_FRAME = 20000  # tweak as needed

points_by_iter = []
cent_by_iter = []

for it in range(max_iter):
    df_p = points_df[points_df["iter"] == it]
    df_c = cent_df[cent_df["iter"] == it]

    # Downsample if too many points
    if len(df_p) > MAX_POINTS_PER_FRAME:
        df_p = df_p.sample(MAX_POINTS_PER_FRAME, random_state=42)

    pts_xyz = df_p[["x", "y", "z"]].to_numpy()
    clus    = df_p["cluster"].to_numpy()
    cents   = df_c[["x", "y", "z"]].to_numpy()

    points_by_iter.append({
        "xyz": pts_xyz,
        "cluster": clus,
    })
    cent_by_iter.append(cents)

# Global bounds
x_min = min(points_df["x"].min(), cent_df["x"].min())
x_max = max(points_df["x"].max(), cent_df["x"].max())
y_min = min(points_df["y"].min(), cent_df["y"].min())
y_max = max(points_df["y"].max(), cent_df["y"].max())
z_min = min(points_df["z"].min(), cent_df["z"].min())
z_max = max(points_df["z"].max(), cent_df["z"].max())

pad = 0.1 * max(x_max - x_min, y_max - y_min, z_max - z_min)
x_min -= pad; x_max += pad
y_min -= pad; y_max += pad
z_min -= pad; z_max += pad

# Figure and 3D axes
fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)
ax.set_zlim(z_min, z_max)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
title_text = ax.set_title("Iteration 0")

# Init with first frame
init_pts = points_by_iter[0]["xyz"]
init_clu = points_by_iter[0]["cluster"]
init_cent = cent_by_iter[0]

scat_points = ax.scatter(
    init_pts[:, 0], init_pts[:, 1], init_pts[:, 2],
    s=5, c=init_clu, cmap="tab10"
)
scat_cent = ax.scatter(
    init_cent[:, 0], init_cent[:, 1], init_cent[:, 2],
    s=80, c="black", marker="x"
)

def update(frame):
    pts = points_by_iter[frame]["xyz"]
    clu = points_by_iter[frame]["cluster"]
    cen = cent_by_iter[frame]

    xs, ys, zs = pts[:, 0], pts[:, 1], pts[:, 2]
    cx, cy, cz = cen[:, 0], cen[:, 1], cen[:, 2]

    # 3D scatter updates via _offsets3d
    scat_points._offsets3d = (xs, ys, zs)
    scat_points.set_array(clu)

    scat_cent._offsets3d = (cx, cy, cz)

    title_text.set_text(f"Iteration {frame}")
    return scat_points, scat_cent, title_text

ani = FuncAnimation(
    fig,
    update,
    frames=max_iter,
    interval=150,   # ms per frame, tweak for smoothness
    blit=False,
    repeat=True,
)

plt.show()
# Or save:
# ani.save("kmeans_3d.gif", dpi=100, writer="pillow")
