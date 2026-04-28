import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# =============================
# SETUP
# =============================

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

def load_log(name):
    path = os.path.join(HERE, f"{name}_log.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name}_log.csv not found")
    return pd.read_csv(path)

# =============================
# LOAD LOGS
# =============================

cf1 = load_log("cf1")
cf2 = load_log("cf2")
cf3 = load_log("cf3")

# Align by shortest length
min_len = min(len(cf1), len(cf2), len(cf3))
cf1 = cf1.iloc[:min_len]
cf2 = cf2.iloc[:min_len]
cf3 = cf3.iloc[:min_len]

time = cf1["time"].values

# =============================
# FORMATION ERROR
# =============================

def formation_error(drone_df):
    return np.sqrt(
        (drone_df["x"] - drone_df["target_x"])**2 +
        (drone_df["y"] - drone_df["target_y"])**2
    )

err1 = formation_error(cf1)
err2 = formation_error(cf2)
err3 = formation_error(cf3)

all_errors = np.concatenate([err1, err2, err3])

rms_error = np.sqrt(np.mean(all_errors**2))
max_deviation = np.max(all_errors)

rms_cf1 = np.sqrt(np.mean(err1**2))
rms_cf2 = np.sqrt(np.mean(err2**2))
rms_cf3 = np.sqrt(np.mean(err3**2))

# =============================
# CONVERGENCE TIME
# =============================

threshold = 0.1

converged_indices = np.where(
    (err1 < threshold) &
    (err2 < threshold) &
    (err3 < threshold)
)[0]

convergence_time = (
    time[converged_indices[0]] if len(converged_indices) > 0 else np.nan
)

# =============================
# COURSE INFLATION
# =============================

leader_dist = np.sum(
    np.sqrt(np.diff(cf1["leader_x"])**2 + np.diff(cf1["leader_y"])**2)
)

cf1_dist = np.sum(
    np.sqrt(np.diff(cf1["x"])**2 + np.diff(cf1["y"])**2)
)

course_inflation = cf1_dist / leader_dist if leader_dist > 0 else np.nan

# =============================
# COLLISION & CLEARANCE
# =============================

def pairwise_distance(dfA, dfB):
    return np.sqrt(
        (dfA["x"] - dfB["x"])**2 +
        (dfA["y"] - dfB["y"])**2
    )

d12 = pairwise_distance(cf1, cf2)
d13 = pairwise_distance(cf1, cf3)
d23 = pairwise_distance(cf2, cf3)

min_clearance = min(d12.min(), d13.min(), d23.min())

collision_threshold = 0.15
collision_count = np.sum(
    (d12 < collision_threshold) |
    (d13 < collision_threshold) |
    (d23 < collision_threshold)
)

# =============================
# SAVE METRICS PER RUN
# =============================

metrics_dict = {
    "run_id": RUN_ID,
    "rms_total": rms_error,
    "rms_cf1": rms_cf1,
    "rms_cf2": rms_cf2,
    "rms_cf3": rms_cf3,
    "max_deviation": max_deviation,
    "convergence_time": convergence_time,
    "course_inflation": course_inflation,
    "min_clearance": min_clearance,
    "collision_count": collision_count,
    "simulation_length": time[-1] if len(time) > 0 else 0
}

metrics_df = pd.DataFrame([metrics_dict])

# Save individual run file
run_file = os.path.join(HERE, f"run_{RUN_ID}_metrics.csv")
metrics_df.to_csv(run_file, index=False)

# Append to master summary
summary_file = os.path.join(HERE, "all_runs_summary.csv")

if os.path.exists(summary_file):
    existing = pd.read_csv(summary_file)
    updated = pd.concat([existing, metrics_df], ignore_index=True)
    updated.to_csv(summary_file, index=False)
else:
    metrics_df.to_csv(summary_file, index=False)

# =============================
# PRINT METRICS
# =============================

print("\n===== SWARM METRICS =====")
for k, v in metrics_dict.items():
    print(f"{k}: {v}")

print(f"\nSaved run metrics to: {run_file}")
print(f"Updated master summary: {summary_file}")

# =============================
# PLOTS
# =============================

plt.figure(figsize=(10,5))
plt.plot(time, err1, label="CF1 error")
plt.plot(time, err2, label="CF2 error")
plt.plot(time, err3, label="CF3 error")
plt.axhline(threshold, linestyle="--", label="Convergence threshold")
plt.title("Formation Error Over Time")
plt.xlabel("Time (s)")
plt.ylabel("Error (m)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"formation_error_plot_{RUN_ID}.png")
plt.show()

plt.figure(figsize=(6,6))
plt.plot(cf1["leader_x"], cf1["leader_y"], label="Leader Path")
plt.plot(cf1["x"], cf1["y"], label="CF1 Path")
plt.plot(cf2["x"], cf2["y"], label="CF2 Path")
plt.plot(cf3["x"], cf3["y"], label="CF3 Path")
plt.legend()
plt.title("Swarm Path Comparison")
plt.xlabel("X")
plt.ylabel("Y")
plt.axis("equal")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"swarm_paths_{RUN_ID}.png")
plt.show()
