import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

points_df = pd.read_csv("data/points_history_3.csv")
cent_df   = pd.read_csv("data/centroids_history_3.csv")

max_iter = points_df["iter"].max()

x_min = min(points_df["x"].min(), cent_df["x"].min())
x_max = max(points_df["x"].max(), cent_df["x"].max())
y_min = min(points_df["y"].min(), cent_df["y"].min())
y_max = max(points_df["y"].max(), cent_df["y"].max())
pad = 0.1 * max(x_max - x_min, y_max - y_min)
x_min -= pad; x_max += pad
y_min -= pad; y_max += pad

fig, ax = plt.subplots()
scat_points = ax.scatter([], [], s=5, c=[], cmap="tab10")
scat_cent   = ax.scatter([], [], s=80, c="black", marker="x")

def init():
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return scat_points, scat_cent

def update(frame):
    df_p = points_df[points_df["iter"] == frame]
    df_c = cent_df[cent_df["iter"] == frame]

    scat_points.set_offsets(df_p[["x", "y"]].values)
    scat_points.set_array(df_p["cluster"].values)

    scat_cent.set_offsets(df_c[["x", "y"]].values)

    ax.set_title(f"Iteration {frame}")
    return scat_points, scat_cent

ani = FuncAnimation(fig, update, frames=range(max_iter),
                    init_func=init, blit=False, interval=100)

plt.show()
# or save to file:
# ani.save("kmeans.gif", dpi=100, writer="pillow")
