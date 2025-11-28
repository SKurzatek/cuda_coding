#!/usr/bin/env python3
import sys
import pandas as pd
import matplotlib.pyplot as plt

def plot_sweep(df, sweep_name, outfile_prefix="./plots/kmeans_time_vs"):
    sub = df[df["sweep"] == sweep_name]
    if sub.empty:
        print(f"No data for sweep='{sweep_name}', skipping.")
        return

    param_name = sub["param_name"].iloc[0]  # should be same within sweep

    # Group by method and param_value: compute mean and std of time
    grouped = sub.groupby(["method", "param_value"])["gpu_time_ms"]
    stats = grouped.agg(["mean", "std"]).reset_index()

    plt.figure()
    methods = sorted(stats["method"].unique())

    for m in methods:
        s_m = stats[stats["method"] == m].sort_values("param_value")
        xs = s_m["param_value"].values
        ys = s_m["mean"].values
        yerr = s_m["std"].values

        plt.errorbar(
            xs,
            ys,
            yerr=yerr,
            marker="o",
            capsize=4,
            linestyle="-",
            label=f"method {m}",
        )

    plt.xlabel(param_name)
    plt.ylabel("GPU time (ms)")
    plt.title(f"GPU k-means: time vs {param_name}")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)

    out_png = f"{outfile_prefix}_{sweep_name}.png"
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

    print(f"Saved plot: {out_png}")


def main():
    '''
    if len(sys.argv) < 2:
        print("Usage: python plot_kmeans_results.py <csv_file>")
        sys.exit(1)

    csv_path = sys.argv[1]
    '''
    csv_path="./plots/kmeans_benchmarks.csv"
    df = pd.read_csv(csv_path)

    # Make sure param_value is numeric
    df["param_value"] = pd.to_numeric(df["param_value"], errors="coerce")

    for sweep_name in sorted(df["sweep"].unique()):
        plot_sweep(df, sweep_name)


if __name__ == "__main__":
    main()
