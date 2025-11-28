#!/usr/bin/env python3
import os
import subprocess
import re
import csv

# Path to the compiled CUDA executable
EXE = "./build/kmeans_gpu"

# Number of repetitions per configuration
N_REPEATS = 1  # set to 5 if you want error bars

# Fixed parameters
MAX_ITERS = 50
EPS = 0.001

# Baseline threads for sweeps where we don't vary them
BASE_THREADS = 256
BASE_THREADS_K = 128

SWEEPS = [
    {
        "sweep": "threads",
        "param_name": "threads",
        "values": [8, 16, 32, 64, 128, 256, 512],
        "base_n_points": 1_000_000,
        "base_dim": 20,
        "base_k": 20,
        "base_threads": None,          # ignored for this sweep
        "base_threads_k": BASE_THREADS_K,
    },
    {
        "sweep": "threads_k",
        "param_name": "threads_k",
        "values": [32, 64, 128, 256],
        "base_n_points": 1_000_000,
        "base_dim": 20,
        "base_k": 20,
        "base_threads": BASE_THREADS,
        "base_threads_k": None,        # ignored for this sweep
    }
]

# Regex to extract "GPU k-means took: XXX ms"
TIME_RE = re.compile(r"GPU k-means took:\s*([0-9.]+)\s*ms")


def run_one(method, n_points, dim, k, max_iters, eps, threads, threads_k):
    """
    Run ./kmeans_gpu with given parameters, return GPU time in ms (float).
    Expects the program to print a line: 'GPU k-means took: XXX ms'.
    """
    cmd = [
        EXE,
        str(method),
        str(n_points),
        str(dim),
        str(k),
        str(max_iters),
        str(eps),
        str(threads),
        str(threads_k),
    ]
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"ERROR running: {' '.join(cmd)}")
        print("Return code:", e.returncode)
        print("stdout:\n", e.stdout)
        print("stderr:\n", e.stderr)
        raise

    stdout = completed.stdout
    match = TIME_RE.search(stdout)
    if not match:
        print("Could not parse time from output!")
        print("Command:", " ".join(cmd))
        print("Stdout:\n", stdout)
        raise RuntimeError("Failed to parse GPU time from program output")

    return float(match.group(1))


def main():
    os.makedirs("./plots", exist_ok=True)
    out_csv = "./plots/kmeans_benchmarks.csv"

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sweep",
            "param_name",
            "param_value",
            "method",
            "run",
            "n_points",
            "dim",
            "k",
            "max_iters",
            "eps",
            "threads",
            "threads_k",
            "gpu_time_ms",
        ])

        for sweep_cfg in SWEEPS:
            sweep = sweep_cfg["sweep"]
            param_name = sweep_cfg["param_name"]
            values = sweep_cfg["values"]

            base_n = sweep_cfg["base_n_points"]
            base_dim = sweep_cfg["base_dim"]
            base_k = sweep_cfg["base_k"]
            base_threads = sweep_cfg.get("base_threads", BASE_THREADS)
            base_threads_k = sweep_cfg.get("base_threads_k", BASE_THREADS_K)

            print(f"\n=== Sweep: {sweep} ({param_name}) ===")

            for value in values:
                # Set parameters depending on the sweep
                if sweep == "threads":
                    n_points = base_n
                    dim = base_dim
                    k = base_k
                    threads = value
                    threads_k = base_threads_k
                elif sweep == "threads_k":
                    n_points = base_n
                    dim = base_dim
                    k = base_k
                    threads = base_threads
                    threads_k = value
                else:
                    # If you later re-enable n_points/dim/k sweeps, handle them here.
                    raise ValueError(f"Unknown sweep type: {sweep}")

                print(f"\nConfig: {param_name}={value}, n_points={n_points}, dim={dim}, k={k}, "
                      f"threads={threads}, threads_k={threads_k}")

                for method in [1, 2, 3, 4]:
                    print(f"  Method {method}...")
                    for run_idx in range(N_REPEATS):
                        t_ms = run_one(method, n_points, dim, k, MAX_ITERS, EPS, threads, threads_k)
                        print(f"    run {run_idx+1}/{N_REPEATS}: {t_ms:.3f} ms")

                        writer.writerow([
                            sweep,
                            param_name,
                            value,
                            method,
                            run_idx,
                            n_points,
                            dim,
                            k,
                            MAX_ITERS,
                            EPS,
                            threads,
                            threads_k,
                            t_ms,
                        ])
                        f.flush()

    print(f"\nDone. Results saved to: {out_csv}")


if __name__ == "__main__":
    main()
