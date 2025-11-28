#!/usr/bin/env python3
import sys
import numpy as np
import pandas as pd

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
from pyqtgraph.opengl import GLViewWidget, GLScatterPlotItem, GLGridItem


# ---------- CONFIG ----------
POINTS_CSV = "data/points_history_3d.csv"
CENTS_CSV  = "data/centroids_history_3d.csv"

# If you really have absurd point counts, you can cap per-frame points here.
# Set to None to show all points.
MAX_POINTS_PER_FRAME = None  # e.g. 200_000


def load_data(points_path, cents_path):
    points_df = pd.read_csv(points_path)
    cent_df   = pd.read_csv(cents_path)

    if "z" not in points_df.columns or "z" not in cent_df.columns:
        raise ValueError("Expected 3D CSV with x,y,z columns.")

    max_iter = int(points_df["iter"].max()) + 1

    # Determine number of clusters (for color mapping)
    clusters = sorted(points_df["cluster"].unique())
    n_clusters = len(clusters)

    # Map cluster id -> 0..(n_clusters-1)
    cluster_to_idx = {c: i for i, c in enumerate(clusters)}

    # Precompute RGBA color table for clusters using pyqtgraph's intColor
    color_table_qt = [pg.intColor(i, hues=n_clusters, values=1, maxValue=255)
                      for i in range(n_clusters)]
    rgba_table = np.zeros((n_clusters, 4), dtype=np.float32)
    for i, qc in enumerate(color_table_qt):
        rgba_table[i, 0] = qc.red()   / 255.0
        rgba_table[i, 1] = qc.green() / 255.0
        rgba_table[i, 2] = qc.blue()  / 255.0
        rgba_table[i, 3] = 0.9  # alpha

    # Precompute per-iteration arrays
    points_by_iter = []
    cents_by_iter = []

    for it in range(max_iter):
        df_p = points_df[points_df["iter"] == it]
        df_c = cent_df[cent_df["iter"] == it]

        if df_p.empty or df_c.empty:
            print(f"Warning: iteration {it} missing data, skipping")
            pts_xyz = np.zeros((0, 3), dtype=np.float32)
            pts_colors = np.zeros((0, 4), dtype=np.float32)
            cents_xyz = np.zeros((0, 3), dtype=np.float32)
        else:
            # Optional downsampling
            if MAX_POINTS_PER_FRAME is not None and len(df_p) > MAX_POINTS_PER_FRAME:
                df_p = df_p.sample(MAX_POINTS_PER_FRAME, random_state=42)

            pts_xyz = df_p[["x", "y", "z"]].to_numpy(dtype=np.float32)
            clu_raw = df_p["cluster"].to_numpy()
            clu_idx = np.array([cluster_to_idx[c] for c in clu_raw], dtype=int)
            pts_colors = rgba_table[clu_idx]

            cents_xyz = df_c[["x", "y", "z"]].to_numpy(dtype=np.float32)

        points_by_iter.append((pts_xyz, pts_colors))
        cents_by_iter.append(cents_xyz)

    # Compute global bounds for view
    x_min = min(points_df["x"].min(), cent_df["x"].min())
    x_max = max(points_df["x"].max(), cent_df["x"].max())
    y_min = min(points_df["y"].min(), cent_df["y"].min())
    y_max = max(points_df["y"].max(), cent_df["y"].max())
    z_min = min(points_df["z"].min(), cent_df["z"].min())
    z_max = max(points_df["z"].max(), cent_df["z"].max())

    span = max(x_max - x_min, y_max - y_min, z_max - z_min)
    pad = 0.1 * span
    bounds = (x_min - pad, x_max + pad,
              y_min - pad, y_max + pad,
              z_min - pad, z_max + pad)

    return points_by_iter, cents_by_iter, max_iter, bounds


def span_from_bounds(bounds):
    x_min, x_max, y_min, y_max, z_min, z_max = bounds
    return max(x_max - x_min, y_max - y_min, z_max - z_min)


class KMeans3DViewer(QtWidgets.QWidget):
    def __init__(self, points_by_iter, cents_by_iter, bounds, max_iter, interval_ms=100):
        super().__init__()

        self.points_by_iter = points_by_iter
        self.cents_by_iter = cents_by_iter
        self.max_iter = max_iter
        self.frame = 0

        # Layout
        self.layout = QtWidgets.QVBoxLayout()
        self.setLayout(self.layout)

        # 3D view
        self.view = GLViewWidget()
        self.view.setWindowTitle("k-means 3D animation (pyqtgraph)")
        self.layout.addWidget(self.view)

        # Camera
        dist = span_from_bounds(bounds) * 1.8
        self.view.setCameraPosition(distance=dist, elevation=20, azimuth=45)

        # Grid for orientation
        gx = GLGridItem()
        gy = GLGridItem()
        gz = GLGridItem()
        gx.rotate(90, 0, 1, 0)
        gy.rotate(90, 1, 0, 0)
        self.view.addItem(gx)
        self.view.addItem(gy)
        self.view.addItem(gz)

        # Bounds & camera setup
        x_min, x_max, y_min, y_max, z_min, z_max = bounds
        cx = 0.5 * (x_min + x_max)
        cy = 0.5 * (y_min + y_max)
        cz = 0.5 * (z_min + z_max)

        # Center the camera on the data
        # center is a QVector3D-like; pg.Vector works here
        self.view.opts['center'] = pg.Vector(cx, cy, cz)

        # Camera distance already set earlier, based on span
        # (we keep that as-is)

        # Initial data
        pts0, colors0 = self.points_by_iter[0]
        cents0 = self.cents_by_iter[0]

        # Scatter for points
        self.scatter_points = GLScatterPlotItem(
            pos=pts0,
            color=colors0,
            size=3,
            pxMode=True,  # size in pixels
        )
        self.view.addItem(self.scatter_points)

        # Scatter for centroids (larger, white)
        if len(cents0) == 0:
            cents0 = np.zeros((0, 3), dtype=np.float32)
        centroid_color = np.array([[1.0, 1.0, 1.0, 1.0]] * max(len(cents0), 1), dtype=np.float32)
        self.scatter_cents = GLScatterPlotItem(
            pos=cents0,
            color=centroid_color,
            size=10,
            pxMode=True,
        )
        self.view.addItem(self.scatter_cents)

        # Timer for animation
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(interval_ms)

    def update_frame(self):
        self.frame = (self.frame + 1) % self.max_iter

        pts, colors = self.points_by_iter[self.frame]
        cents = self.cents_by_iter[self.frame]

        # Update points
        self.scatter_points.setData(pos=pts, color=colors)

        # Update centroids
        if len(cents) == 0:
            cents = np.zeros((0, 3), dtype=np.float32)
        centroid_color = np.array([[1.0, 1.0, 1.0, 1.0]] * max(len(cents), 1), dtype=np.float32)
        self.scatter_cents.setData(pos=cents, color=centroid_color)


def main():
    points_by_iter, cents_by_iter, max_iter, bounds = load_data(POINTS_CSV, CENTS_CSV)

    app = QtWidgets.QApplication(sys.argv)
    viewer = KMeans3DViewer(points_by_iter, cents_by_iter, bounds, max_iter, interval_ms=100)
    viewer.resize(800, 600)
    viewer.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
