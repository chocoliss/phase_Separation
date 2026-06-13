# ============================================================
# Compare FEniCSx and DeepXDE results for 1D Cahn-Hilliard
# ============================================================

import os
import re
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. Folders
# ============================================================

fenicsx_dir = "fenicsx_results"
deepxde_dir = "deepxde_results"
comparison_dir = "comparison_results"

os.makedirs(comparison_dir, exist_ok=True)


# ============================================================
# 2. Helper functions
# ============================================================

def extract_time_from_filename(filename):
    """
    Extract time value from filenames like:
    fenicsx_snapshot_t_0.0010.csv
    deepxde_snapshot_t_0.0010.csv
    """
    match = re.search(r"t_(\d+\.\d+)", filename)
    if match is None:
        raise ValueError(f"Could not extract time from filename: {filename}")
    return float(match.group(1))


def read_runtime(runtime_path):
    """
    Read runtime from runtime.txt.
    Expected line example:
    Runtime: 12.3456 seconds
    """
    if not os.path.exists(runtime_path):
        return None

    with open(runtime_path, "r") as f:
        text = f.read()

    match = re.search(r"Runtime:\s*([0-9.]+)", text)
    if match is None:
        return None

    return float(match.group(1))


def compute_l2_error(x_ref, c_ref, x_pred, c_pred):
    """
    Compute relative L2 error.

    We interpolate the FEniCSx solution on the DeepXDE grid.
    """
    c_ref_interp = np.interp(x_pred, x_ref, c_ref)

    numerator = np.sqrt(np.mean((c_pred - c_ref_interp) ** 2))
    denominator = np.sqrt(np.mean(c_ref_interp ** 2)) + 1e-12

    return numerator / denominator


def compute_linf_error(x_ref, c_ref, x_pred, c_pred):
    """
    Compute max absolute error.
    """
    c_ref_interp = np.interp(x_pred, x_ref, c_ref)
    return np.max(np.abs(c_pred - c_ref_interp))


# ============================================================
# 3. Find snapshot files
# ============================================================

fenicsx_files = sorted(glob.glob(f"{fenicsx_dir}/fenicsx_snapshot_t_*.csv"))
deepxde_files = sorted(glob.glob(f"{deepxde_dir}/deepxde_snapshot_t_*.csv"))

if len(fenicsx_files) == 0:
    raise FileNotFoundError("No FEniCSx snapshot files found.")

if len(deepxde_files) == 0:
    raise FileNotFoundError("No DeepXDE snapshot files found.")


fenicsx_times = {
    round(extract_time_from_filename(f), 4): f
    for f in fenicsx_files
}

deepxde_times = {
    round(extract_time_from_filename(f), 4): f
    for f in deepxde_files
}

common_times = sorted(set(fenicsx_times.keys()).intersection(set(deepxde_times.keys())))

if len(common_times) == 0:
    raise ValueError("No common time snapshots found between FEniCSx and DeepXDE.")

print("Common comparison times:", common_times)


# ============================================================
# 4. Compute errors
# ============================================================

error_rows = []

for t in common_times:
    fenicsx_df = pd.read_csv(fenicsx_times[t])
    deepxde_df = pd.read_csv(deepxde_times[t])

    x_ref = fenicsx_df["x"].values
    c_ref = fenicsx_df["c"].values

    x_pred = deepxde_df["x"].values
    c_pred = deepxde_df["c"].values

    l2_error = compute_l2_error(x_ref, c_ref, x_pred, c_pred)
    linf_error = compute_linf_error(x_ref, c_ref, x_pred, c_pred)

    error_rows.append({
        "time": t,
        "relative_l2_error": l2_error,
        "max_absolute_error": linf_error,
    })

    # Plot overlay comparison for each time
    c_ref_interp = np.interp(x_pred, x_ref, c_ref)

    plt.figure(figsize=(9, 5))
    plt.plot(x_pred, c_ref_interp, label="FEniCSx reference")
    plt.plot(x_pred, c_pred, "--", label="DeepXDE PINN")
    plt.xlabel("x")
    plt.ylabel("c(x,t)")
    plt.title(f"FEniCSx vs DeepXDE at t = {t:.4f}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{comparison_dir}/comparison_t_{t:.4f}.png", dpi=300)
    plt.close()


errors_df = pd.DataFrame(error_rows)
errors_df.to_csv(f"{comparison_dir}/errors.csv", index=False)


# ============================================================
# 5. Plot error evolution
# ============================================================

plt.figure(figsize=(9, 5))
plt.plot(errors_df["time"], errors_df["relative_l2_error"], marker="o")
plt.xlabel("time")
plt.ylabel("relative L2 error")
plt.title("Relative L2 Error: DeepXDE vs FEniCSx")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{comparison_dir}/relative_l2_error.png", dpi=300)
plt.close()

plt.figure(figsize=(9, 5))
plt.plot(errors_df["time"], errors_df["max_absolute_error"], marker="o")
plt.xlabel("time")
plt.ylabel("max absolute error")
plt.title("Maximum Absolute Error: DeepXDE vs FEniCSx")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{comparison_dir}/max_absolute_error.png", dpi=300)
plt.close()


# ============================================================
# 6. Runtime comparison
# ============================================================

fenicsx_runtime = read_runtime(f"{fenicsx_dir}/runtime.txt")
deepxde_runtime = read_runtime(f"{deepxde_dir}/runtime.txt")

runtime_df = pd.DataFrame([
    {
        "method": "FEniCSx",
        "runtime_seconds": fenicsx_runtime,
    },
    {
        "method": "DeepXDE",
        "runtime_seconds": deepxde_runtime,
    },
])

runtime_df.to_csv(f"{comparison_dir}/runtime_comparison.csv", index=False)

plt.figure(figsize=(7, 5))
plt.bar(runtime_df["method"], runtime_df["runtime_seconds"])
plt.ylabel("runtime in seconds")
plt.title("Runtime Comparison")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig(f"{comparison_dir}/runtime_comparison.png", dpi=300)
plt.close()


# ============================================================
# 7. Print summary
# ============================================================

print("\nError comparison:")
print(errors_df)

print("\nRuntime comparison:")
print(runtime_df)

print("\nSaved files:")
print(f"- {comparison_dir}/errors.csv")
print(f"- {comparison_dir}/relative_l2_error.png")
print(f"- {comparison_dir}/max_absolute_error.png")
print(f"- {comparison_dir}/runtime_comparison.csv")
print(f"- {comparison_dir}/runtime_comparison.png")
print(f"- {comparison_dir}/comparison_t_*.png")