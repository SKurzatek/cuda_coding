import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

points_df = pd.read_csv("data/points_history_3.csv")
cent_df   = pd.read_csv("data/centroids_history_3.csv")

# Ensure iterations are zero-based and contiguous
iters = np.sort(points_df["iter"].unique())
max_iter = iters.max() + 1

# OPTIONAL: downsample points per frame for smoother animation
# e.g., at most 10_000 points per frame
MAX_POINTS_PER_FRAME = 10000

points_by_iter = []
cent_by_iter = []

for it in range(max_iter):
    df_p = points_df[points_df["iter"] == it]
    df_c = cent_df[cent_df["iter"] == it]

    # Downsample points if there are too many
    if len(df_p) > MAX_POINTS_PER_FRAME:
        df_p = df_p.sample(MAX_POINTS_PER_FRAME, random_state=42)

    points_by_iter.append({
        "xy": df_p[["x", "y"]].to_numpy(),
        "cluster": df_p["cluster"].to_numpy(),
    })
    cent_by_iter.append(df_c[["x", "y"]].to_numpy())

# Compute global bounds once
x_min = min(points_df["x"].min(), cent_df["x"].min())
x_max = max(points_df["x"].max(), cent_df["x"].max())
y_min = min(points_df["y"].min(), cent_df["y"].min())
y_max = max(points_df["y"].max(), cent_df["y"].max())
pad = 0.1 * max(x_max - x_min, y_max - y_min)
x_min -= pad; x_max += pad
y_min -= pad; y_max += pad

fig, ax = plt.subplots()
ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)
ax.set_xlabel("x")
ax.set_ylabel("y")
title_text = ax.set_title("Iteration 0")

# Initialize scatter with first frame data
init_pts = points_by_iter[0]["xy"]
init_clu = points_by_iter[0]["cluster"]
init_cent = cent_by_iter[0]

scat_points = ax.scatter(
    init_pts[:, 0], init_pts[:, 1],
    s=5, c=init_clu, cmap="tab10"
)
scat_cent = ax.scatter(
    init_cent[:, 0], init_cent[:, 1],
    s=80, c="black", marker="x"
)

def update(frame):
    pts = points_by_iter[frame]["xy"]
    clu = points_by_iter[frame]["cluster"]
    cen = cent_by_iter[frame]

    scat_points.set_offsets(pts)
    scat_points.set_array(clu)  # color by cluster
    scat_cent.set_offsets(cen)

    title_text.set_text(f"Iteration {frame}")
    return scat_points, scat_cent, title_text

ani = FuncAnimation(
    fig,
    update,
    frames=max_iter,
    interval=100,
    blit=False,           # try True if your backend supports it
    repeat=True
)

plt.show()
# Or save:
# ani.save("kmeans.gif", dpi=100, writer="pillow")
