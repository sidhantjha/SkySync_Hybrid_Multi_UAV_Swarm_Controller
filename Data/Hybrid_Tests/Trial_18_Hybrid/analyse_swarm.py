"""
analyse_swarm.py
================
Reads swarm_drone_log.csv and swarm_obstacle_log.csv produced by APF_ADMM.c
and computes + plots the following metrics:

  1. Mission success rate  (did all drones reach the goal?)
  2. Collision rate        (drone-drone and drone-obstacle)
  3. Time taken            (per drone and swarm-wide)
  4. Obstacle clearance    (minimum clearance distance per drone)
  5. Stagnation events     (count and cumulative time per drone)

Usage:
    python3 analyse_swarm.py
    python3 analyse_swarm.py --drone swarm_drone_log.csv \
                              --obs   swarm_obstacle_log.csv \
                              --goal-x 0.0 --goal-y 15.0
"""

import argparse
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.gridspec import GridSpec

# --------------------------------------------------------------
# CONFIG  (override with CLI args)
# --------------------------------------------------------------
DEFAULT_DRONE_LOG = "swarm_drone_log.csv"
DEFAULT_OBS_LOG   = "swarm_obstacle_log.csv"
DEFAULT_GOAL_X    = 0.0
DEFAULT_GOAL_Y    = 15.0

GOAL_RADIUS       = 2.0   # m  -- per-drone offset target arrival radius
GOAL_DWELL_TIME   = 3.0   # s  -- continuous time inside GOAL_RADIUS needed
COLLISION_DRONE   = 0.2   # m  -- inter-drone distance below this = collision
COLLISION_OBS     = 0.2   # m  -- drone-obstacle clearance below this = collision
STAG_SPEED_THRESH = 0.06  # m/s -- speed below this counts as stagnation
STAG_MIN_DURATION = 1.0   # s  -- stagnation must persist this long

# All states that can appear in the log — unknown states fall back to grey
STATE_COLORS = {
    "CONSENSUS":  "#4C9BE8",
    "LATCH":      "#54C97F",
    "MPC_ESCAPE": "#E8834C",
    "RELAX":      "#C84CE8",
    "APF":        "#888888",   # pure APF baseline — moving
    "HOLD":       "#2ECC71",   # pure APF baseline — arrived and hovering
}
DEFAULT_STATE_COLOR = "#AAAAAA"   # fallback for any unknown state string

# Must match APF_ADMM.c formation_offset[] -- drone_id (1-indexed) -> (dx, dy)
# Pure APF has no offsets so all three map to (0, 0) effectively, but we still
# use these so the analyser works unchanged for both controllers.
FORMATION_OFFSETS = {
    1: ( 0.0,  0.0),
    2: (-1.5, -1.0),
    3: ( 1.5, -1.0),
}

# --------------------------------------------------------------
# LOAD
# --------------------------------------------------------------

def load_data(drone_path, obs_path):
    try:
        drone = pd.read_csv(drone_path)
    except FileNotFoundError:
        sys.exit(f"[ERROR] Drone log not found: {drone_path}")

    try:
        obs = pd.read_csv(obs_path)
    except FileNotFoundError:
        print(f"[WARNING] Obstacle log not found: {obs_path}  (clearance metrics skipped)")
        obs = pd.DataFrame(columns=["obstacle_id", "pos_x", "pos_y", "radius"])

    drone.columns = drone.columns.str.strip()
    obs.columns   = obs.columns.str.strip()

    # Normalise state strings — strip whitespace, uppercase
    drone["state"] = drone["state"].astype(str).str.strip().str.upper()

    # Map the uppercased versions back to the display keys we use
    state_map = {s.upper(): s for s in STATE_COLORS}
    drone["state"] = drone["state"].map(state_map).fillna(drone["state"])

    print(f"Loaded {len(drone):,} drone rows  |  {len(obs)} obstacles")
    print(f"  States present: {sorted(drone['state'].unique())}")
    return drone, obs


# --------------------------------------------------------------
# HELPERS
# --------------------------------------------------------------

def compute_centroid_dist(drone, goal_x, goal_y):
    """Swarm centroid distance to raw goal at each timestep (for plotting only)."""
    centroid = drone.groupby("time")[["pos_x", "pos_y"]].mean()
    return np.hypot(centroid["pos_x"] - goal_x, centroid["pos_y"] - goal_y)


# --------------------------------------------------------------
# METRIC 1 -- SUCCESS RATE
# --------------------------------------------------------------

def metric_success(drone, goal_x, goal_y):
    """
    Per-drone success with two paths:

    Path 1 — HOLD latch (pure APF):
        The supervisor itself set state='HOLD' when the drone arrived.
        First HOLD timestamp = arrival time. No further checks needed.

    Path 2 — Dwell check (hybrid / any controller without HOLD):
        Drone must stay within GOAL_RADIUS for GOAL_DWELL_TIME continuous
        seconds. No speed gate — speed caused too many false negatives.
    """
    drone_ids    = sorted(drone["drone_id"].unique())
    results      = {}
    min_dist     = {}
    arrival_time = {}

    for did in drone_ids:
        d        = drone[drone["drone_id"] == did].sort_values("time").reset_index(drop=True)
        ox, oy   = FORMATION_OFFSETS.get(did, (0.0, 0.0))
        target_x = goal_x + ox
        target_y = goal_y + oy

        dist          = np.hypot(d["pos_x"].values - target_x,
                                 d["pos_y"].values - target_y)
        min_dist[did] = float(dist.min())
        results[did]      = False
        arrival_time[did] = None

        # ── Path 1: HOLD state = supervisor confirmed arrival ──
        hold_rows = d[d["state"] == "HOLD"]
        if not hold_rows.empty:
            results[did]      = True
            arrival_time[did] = float(hold_rows["time"].iloc[0])
            continue

        # ── Path 2: dwell check (no speed gate) ──
        in_goal     = False
        dwell_start = None

        for k in range(len(d)):
            if dist[k] < GOAL_RADIUS:
                if not in_goal:
                    in_goal     = True
                    dwell_start = d["time"].iloc[k]
                elif d["time"].iloc[k] - dwell_start >= GOAL_DWELL_TIME:
                    results[did]      = True
                    arrival_time[did] = float(dwell_start)
                    break
            else:
                in_goal     = False
                dwell_start = None

    n_success = sum(results.values())
    rate      = n_success / len(drone_ids) if drone_ids else 0.0

    print("\n-- Metric 1: Mission Success --")
    for did in drone_ids:
        ox, oy   = FORMATION_OFFSETS.get(did, (0.0, 0.0))
        target   = f"({goal_x+ox:.1f}, {goal_y+oy:.1f})"
        closest  = f"{min_dist[did]:.3f} m"
        via_hold = not drone[(drone["drone_id"] == did) &
                              (drone["state"] == "HOLD")].empty
        tag = " [HOLD latch]" if via_hold else ""
        if results[did]:
            print(f"  Drone {did}: REACHED   target={target}  "
                  f"at t={arrival_time[did]:.2f}s  (closest={closest}){tag}")
        else:
            print(f"  Drone {did}: FAILED    target={target}  "
                  f"closest={closest}  (needed < {GOAL_RADIUS}m "
                  f"for {GOAL_DWELL_TIME}s, or HOLD state)")
    print(f"  Swarm success rate: {n_success}/{len(drone_ids)} = {rate*100:.1f}%")

    centroid_dist = compute_centroid_dist(drone, goal_x, goal_y)
    return results, rate, arrival_time, centroid_dist


# --------------------------------------------------------------
# METRIC 2 -- COLLISION RATE
# --------------------------------------------------------------

def metric_collisions(drone, obs):
    """
    Drone-drone: any timestep where two drones are < COLLISION_DRONE apart.
    Drone-obstacle: any timestep where clearance (dist - radius) < COLLISION_OBS.
    Drones in HOLD state are still checked — a parked drone can still be hit.
    """
    times     = sorted(drone["time"].unique())
    drone_ids = sorted(drone["drone_id"].unique())

    dd_events = []
    do_events = []

    for t in times:
        frame     = drone[drone["time"] == t]
        positions = {int(row["drone_id"]): (row["pos_x"], row["pos_y"])
                     for _, row in frame.iterrows()}

        ids = list(positions.keys())
        for a_idx in range(len(ids)):
            for b_idx in range(a_idx + 1, len(ids)):
                a, b = ids[a_idx], ids[b_idx]
                dist = np.hypot(positions[a][0] - positions[b][0],
                                positions[a][1] - positions[b][1])
                if dist < COLLISION_DRONE:
                    dd_events.append((t, a, b, dist))

        if not obs.empty:
            for _, row in frame.iterrows():
                for _, o in obs.iterrows():
                    dist      = np.hypot(row["pos_x"] - o["pos_x"],
                                         row["pos_y"] - o["pos_y"])
                    clearance = dist - o["radius"]
                    if clearance < COLLISION_OBS:
                        do_events.append((t, int(row["drone_id"]),
                                          int(o["obstacle_id"]), dist))

    def count_incidents(events):
        if not events:
            return 0
        incidents = 1
        for i in range(1, len(events)):
            if abs(events[i][0] - events[i-1][0]) > 0.5:
                incidents += 1
        return incidents

    dd_incidents = count_incidents(dd_events)
    do_incidents = count_incidents(do_events)
    total_time   = drone["time"].max() - drone["time"].min()

    print("\n-- Metric 2: Collisions --")
    print(f"  Drone-drone   collision frames : {len(dd_events)}  ({dd_incidents} incidents)")
    print(f"  Drone-obstacle collision frames: {len(do_events)}  ({do_incidents} incidents)")
    if total_time > 0:
        print(f"  Collision rate (incidents/min) : "
              f"{(dd_incidents + do_incidents) / (total_time / 60):.2f}")

    return dd_events, do_events, dd_incidents, do_incidents


# --------------------------------------------------------------
# METRIC 3 -- TIME TAKEN
# --------------------------------------------------------------

def metric_time(drone, goal_x, goal_y, arrival_time):
    drone_ids   = sorted(drone["drone_id"].unique())
    valid_times = [v for v in arrival_time.values() if v is not None]
    swarm_done  = max(valid_times) if len(valid_times) == len(drone_ids) else None

    print("\n-- Metric 3: Time Taken --")
    for did in drone_ids:
        t = arrival_time[did]
        print(f"  Drone {did}: {'%.2f s' % t if t is not None else 'DID NOT ARRIVE'}")
    if swarm_done:
        print(f"  Swarm fully completed at: {swarm_done:.2f} s")
    else:
        print(f"  Swarm did NOT fully complete "
              f"({len(valid_times)}/{len(drone_ids)} drones arrived).")

    return arrival_time, swarm_done


# --------------------------------------------------------------
# METRIC 4 -- OBSTACLE CLEARANCE
# --------------------------------------------------------------

def metric_clearance(drone, obs):
    if obs.empty:
        print("\n-- Metric 4: Obstacle Clearance -- SKIPPED (no obstacle data)")
        return {}

    drone_ids     = sorted(drone["drone_id"].unique())
    min_clearance = {}

    for did in drone_ids:
        d     = drone[drone["drone_id"] == did]
        min_c = np.inf
        for _, o in obs.iterrows():
            dists      = np.hypot(d["pos_x"].values - o["pos_x"],
                                  d["pos_y"].values - o["pos_y"])
            clearances = dists - o["radius"]
            min_c      = min(min_c, clearances.min())
        min_clearance[did] = min_c

    print("\n-- Metric 4: Obstacle Clearance --")
    for did, c in min_clearance.items():
        status = "OK" if c >= 0 else "PENETRATED"
        print(f"  Drone {did}: min clearance = {c:.3f} m  [{status}]")

    return min_clearance


# --------------------------------------------------------------
# METRIC 5 -- STAGNATION EVENTS
# --------------------------------------------------------------

def metric_stagnation(drone):
    drone_ids   = sorted(drone["drone_id"].unique())
    stag_events = {}
    total_stag  = {}

    for did in drone_ids:
        d     = drone[drone["drone_id"] == did].sort_values("time").reset_index(drop=True)
        # Exclude HOLD rows — a drone parked at goal is not stagnating
        d     = d[d["state"] != "HOLD"].reset_index(drop=True)

        speed = np.hypot(d["vel_x"].values, d["vel_y"].values)
        times = d["time"].values
        force = np.hypot(d["Fy_net"].values, d["Fx_net"].values)

        events     = []
        in_stag    = False
        stag_start = None

        for k in range(len(d)):
            if speed[k] < STAG_SPEED_THRESH and force[k] < 0.0001:
                if not in_stag:
                    in_stag    = True
                    stag_start = times[k]
            else:
                if in_stag:
                    duration = times[k] - stag_start
                    if duration >= STAG_MIN_DURATION:
                        events.append((stag_start, times[k], duration))
                    in_stag = False

        if in_stag and len(times):
            duration = times[-1] - stag_start
            if duration >= STAG_MIN_DURATION:
                events.append((stag_start, times[-1], duration))

        stag_events[did] = events
        total_stag[did]  = sum(e[2] for e in events)

    print("\n-- Metric 5: Stagnation Events --")
    for did, events in stag_events.items():
        print(f"  Drone {did}: {len(events)} events, "
              f"total stagnation time = {total_stag[did]:.2f} s")
        for s, e, dur in events:
            print(f"    [{s:.2f} s -> {e:.2f} s]  duration={dur:.2f} s")

    return stag_events, total_stag


# --------------------------------------------------------------
# METRIC 6 -- FORMATION ERROR
# --------------------------------------------------------------

def metric_formation_error(drone):
    """
    Formation error statistics from the logged formation_error column.
    HOLD rows excluded — parked drones are not in formation.
    """
    active = drone[~drone["state"].isin(["HOLD"])].copy()

    if active.empty or "formation_error" not in active.columns:
        print("\n-- Metric 6: Formation Error -- SKIPPED (no active data)")
        return

    fe_ts = active.groupby("time")["formation_error"].mean()

    fe_mean  = float(fe_ts.mean())
    fe_max   = float(fe_ts.max())
    fe_final = float(fe_ts.iloc[-1]) if len(fe_ts) else float("nan")

    # Mean error broken down by state
    state_fe = (active[active["formation_error"] > 0]
                .groupby("state")["formation_error"]
                .mean()
                .sort_values())

    print("\n-- Metric 6: Formation Error --")
    print(f"  Mean formation error (flight) : {fe_mean:.3f} m")
    print(f"  Max  formation error (flight) : {fe_max:.3f} m")
    print(f"  Final formation error         : {fe_final:.3f} m")
    if not state_fe.empty:
        print("  Mean error by state:")
        for state, val in state_fe.items():
            print(f"    {state:<12}: {val:.3f} m")


# --------------------------------------------------------------
# PLOTS
# --------------------------------------------------------------

def plot_trajectories(drone, obs, goal_x, goal_y, dd_events, do_events):
    fig, ax    = plt.subplots(figsize=(10, 11))
    drone_ids  = sorted(drone["drone_id"].unique())
    drone_cmap = plt.cm.get_cmap("tab10", len(drone_ids))

    state_order = list(STATE_COLORS.keys())
    state_hex   = [STATE_COLORS[s] for s in state_order]
    state_idx   = {s: i for i, s in enumerate(state_order)}
    lc_cmap     = ListedColormap(state_hex)
    norm        = BoundaryNorm(range(len(state_order) + 1), lc_cmap.N)

    for did_idx, did in enumerate(drone_ids):
        d      = drone[drone["drone_id"] == did].sort_values("time")
        xs     = d["pos_x"].values
        ys     = d["pos_y"].values
        states = d["state"].values

        points   = np.column_stack([xs, ys])
        segments = np.stack([points[:-1], points[1:]], axis=1)
        # Unknown states get index 0 (first colour) as fallback
        colors   = np.array([state_idx.get(s, 0) for s in states[:-1]], dtype=float)

        lc = LineCollection(segments, cmap=lc_cmap, norm=norm,
                            linewidth=1.8, alpha=0.85, zorder=4)
        lc.set_array(colors)
        ax.add_collection(lc)

        color = drone_cmap(did_idx)
        ax.plot(xs[0],  ys[0],  "o", color=color, ms=8, zorder=6,
                markeredgecolor="white", markeredgewidth=0.8,
                label=f"Drone {did} start")
        ax.plot(xs[-1], ys[-1], "s", color=color, ms=8, zorder=6,
                markeredgecolor="white", markeredgewidth=0.8,
                label=f"Drone {did} end")

    if not obs.empty:
        for _, o in obs.iterrows():
            ax.add_patch(plt.Circle((o["pos_x"], o["pos_y"]), o["radius"],
                                    color="#CC3333", alpha=0.28, zorder=0.5,
                                    linewidth=0.5, edgecolor="#CC3333"))
            ax.plot(o["pos_x"], o["pos_y"], "+", color="#CC3333",
                    ms=1, mew=0.5, zorder=4)

    for did in drone_ids:
        ox, oy = FORMATION_OFFSETS.get(did, (0.0, 0.0))
        tx, ty = goal_x + ox, goal_y + oy
        ax.add_patch(plt.Circle((tx, ty), GOAL_RADIUS,
                                color="#54C97F", alpha=0.15, zorder=3,
                                linewidth=1.0, edgecolor="#54C97F", linestyle="--"))
        ax.plot(tx, ty, "*", color="#54C97F", ms=9, zorder=5)
    ax.plot(goal_x, goal_y, "*", color="#1a7a40", ms=18, zorder=6,
            label="Goal (centroid)", markeredgecolor="white", markeredgewidth=0.6)

    seen_dd  = set()
    first_dd = True
    for t, a, b, dist in dd_events:
        key = (min(a, b), max(a, b))
        if key not in seen_dd:
            seen_dd.add(key)
            frame = drone[(drone["time"] == t) & (drone["drone_id"] == a)]
            if not frame.empty:
                lbl      = "Drone-drone hit" if first_dd else ""
                first_dd = False
                ax.plot(frame["pos_x"].values[0], frame["pos_y"].values[0],
                        "D", color="orange", ms=9, mew=1.5, zorder=8, label=lbl)

    ax.autoscale_view()
    xl, xr = ax.get_xlim()
    yb, yt = ax.get_ylim()
    px = max(2.0, (xr - xl) * 0.08)
    py = max(2.0, (yt - yb) * 0.05)
    ax.set_xlim(xl - px, xr + px)
    ax.set_ylim(yb - py, yt + py)

    state_patches = [mpatches.Patch(color=c, label=s, alpha=0.85)
                     for s, c in STATE_COLORS.items()]
    leg1 = ax.legend(handles=state_patches, bbox_to_anchor=(1.02, 1),
                     loc="upper left", title="State", fontsize=8, framealpha=0.9)
    ax.add_artist(leg1)
    ax.legend(bbox_to_anchor=(1.02, 0.7), loc="upper left",
              fontsize=8, framealpha=0.9)

    ax.set_xlabel("X (m)", fontsize=11)
    ax.set_ylabel("Y (m)", fontsize=11)
    ax.set_title("Drone Trajectories (coloured by state)\n"
                 "Stars = per-drone offset targets  |  diamond = drone-drone hit",
                 fontsize=10)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25, linewidth=0.6)
    plt.tight_layout()
    plt.savefig("plot_trajectories.png", dpi=150)
    print("Saved: plot_trajectories.png")


def plot_dist_to_goal(drone, arrival_time, goal_x, goal_y, centroid_dist):
    fig, ax   = plt.subplots(figsize=(10, 5))
    drone_ids = sorted(drone["drone_id"].unique())
    cmap      = plt.cm.get_cmap("tab10", len(drone_ids))

    for idx, did in enumerate(drone_ids):
        d        = drone[drone["drone_id"] == did].sort_values("time")
        ox, oy   = FORMATION_OFFSETS.get(did, (0.0, 0.0))
        target_x = goal_x + ox
        target_y = goal_y + oy
        dist = np.hypot(d["pos_x"].values - target_x, d["pos_y"].values - target_y)
        ax.plot(d["time"].values, dist, color=cmap(idx), lw=1.5,
                label=f"Drone {did} -> ({target_x:.1f}, {target_y:.1f})")
        t_arr = arrival_time.get(did)
        if t_arr is not None:
            ax.axvline(t_arr, color=cmap(idx), ls="--", lw=0.9, alpha=0.7)

    ax.plot(centroid_dist.index, centroid_dist.values,
            color="black", lw=1.2, ls=":", alpha=0.35,
            label="Swarm centroid (reference only)")
    ax.axhline(GOAL_RADIUS, color="green", ls="--", lw=1.2,
               label=f"Success radius ({GOAL_RADIUS} m)")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Distance to Offset Target (m)")
    ax.set_title("Per-Drone Distance to Formation-Offset Target")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plot_dist_to_goal.png", dpi=150)
    print("Saved: plot_dist_to_goal.png")


def plot_formation_error(drone):
    # Filter out HOLD rows so the error chart only shows active flight
    active = drone[drone["state"] != "HOLD"]
    if active.empty:
        print("Skipping formation error plot (no non-HOLD data)")
        return

    fe     = active.groupby("time")["formation_error"].mean().reset_index()
    states = active.groupby("time")["state"].first().reset_index()
    merged = fe.merge(states, on="time")

    fig, ax = plt.subplots(figsize=(10, 4))
    prev_t  = merged["time"].iloc[0]
    prev_s  = merged["state"].iloc[0]
    for _, row in merged.iterrows():
        if row["state"] != prev_s:
            ax.axvspan(prev_t, row["time"],
                       color=STATE_COLORS.get(prev_s, DEFAULT_STATE_COLOR),
                       alpha=0.15)
            prev_t = row["time"]
            prev_s = row["state"]
    ax.axvspan(prev_t, merged["time"].iloc[-1],
               color=STATE_COLORS.get(prev_s, DEFAULT_STATE_COLOR), alpha=0.15)

    ax.plot(merged["time"], merged["formation_error"], color="#333", lw=1.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Avg Formation Error (m)")
    ax.set_title("Formation Error Over Time (background = state)")

    state_patches = [mpatches.Patch(color=c, alpha=0.4, label=s)
                     for s, c in STATE_COLORS.items()]
    ax.legend(handles=state_patches, fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plot_formation_error.png", dpi=150)
    print("Saved: plot_formation_error.png")


def plot_speeds(drone, stag_events):
    drone_ids = sorted(drone["drone_id"].unique())
    fig, axes = plt.subplots(len(drone_ids), 1,
                             figsize=(10, 3 * len(drone_ids)), sharex=True)
    if len(drone_ids) == 1:
        axes = [axes]

    cmap = plt.cm.get_cmap("tab10", len(drone_ids))

    for idx, did in enumerate(drone_ids):
        ax    = axes[idx]
        d     = drone[drone["drone_id"] == did].sort_values("time")
        speed = np.hypot(d["vel_x"].values, d["vel_y"].values)

        ax.plot(d["time"], speed, color=cmap(idx), lw=1.2, label=f"Drone {did}")
        ax.axhline(STAG_SPEED_THRESH, color="red", ls="--", lw=0.8,
                   label="Stagnation threshold")
        for s, e, dur in stag_events.get(did, []):
            ax.axvspan(s, e, color="red", alpha=0.2)

        # Shade HOLD periods green
        hold_d = d[d["state"] == "HOLD"]
        if not hold_d.empty:
            ax.axvspan(hold_d["time"].iloc[0], d["time"].iloc[-1],
                       color="#2ECC71", alpha=0.15, label="HOLD (at goal)")

        ax.set_ylabel("Speed (m/s)")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Drone Speeds (red = stagnation, green = at goal)", fontsize=11)
    plt.tight_layout()
    plt.savefig("plot_speeds.png", dpi=150)
    print("Saved: plot_speeds.png")


def plot_clearance(drone, obs):
    if obs.empty:
        return

    drone_ids = sorted(drone["drone_id"].unique())
    fig, ax   = plt.subplots(figsize=(10, 4))
    cmap      = plt.cm.get_cmap("tab10", len(drone_ids))

    for idx, did in enumerate(drone_ids):
        d                = drone[drone["drone_id"] == did].sort_values("time")
        min_clearance_ts = []
        for _, row in d.iterrows():
            dists      = np.hypot(row["pos_x"] - obs["pos_x"].values,
                                  row["pos_y"] - obs["pos_y"].values)
            clearances = dists - obs["radius"].values
            min_clearance_ts.append(clearances.min())
        ax.plot(d["time"].values, min_clearance_ts,
                color=cmap(idx), lw=1.2, label=f"Drone {did}")

    ax.axhline(0.0,          color="red",    ls="--", lw=1.0, label="Obstacle surface")
    ax.axhline(COLLISION_OBS, color="orange", ls=":",  lw=1.0, label="Collision threshold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Min Clearance to Any Obstacle (m)")
    ax.set_title("Obstacle Clearance Over Time")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plot_clearance.png", dpi=150)
    print("Saved: plot_clearance.png")


def plot_forces(drone):
    drone_ids = sorted(drone["drone_id"].unique())
    fig, axes = plt.subplots(len(drone_ids), 1,
                             figsize=(10, 3 * len(drone_ids)), sharex=True)
    if len(drone_ids) == 1:
        axes = [axes]

    cmap = plt.cm.get_cmap("tab10", len(drone_ids))

    for idx, did in enumerate(drone_ids):
        ax     = axes[idx]
        d      = drone[drone["drone_id"] == did].sort_values("time")
        f_attr = np.hypot(d["Fx_attr"], d["Fy_attr"])
        f_rep  = np.hypot(d["Fx_rep"],  d["Fy_rep"])
        f_net  = np.hypot(d["Fx_net"],  d["Fy_net"])

        ax.plot(d["time"], f_net,  color=cmap(idx), lw=1.5, label="Net force")
        ax.plot(d["time"], f_attr, color="green",   lw=0.9,
                ls="--", alpha=0.7, label="Attraction")
        ax.plot(d["time"], f_rep,  color="red",     lw=0.9,
                ls=":",  alpha=0.7, label="Repulsion")
        ax.set_ylabel("|F| (N equiv.)")
        ax.set_title(f"Drone {did}", fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("APF Force Magnitudes Over Time", fontsize=11)
    plt.tight_layout()
    plt.savefig("plot_forces.png", dpi=150)
    print("Saved: plot_forces.png")


def plot_summary_bar(success_results, success_rate, dd_incidents, do_incidents,
                     swarm_done, min_clearance, total_stag):
    fig       = plt.figure(figsize=(12, 7))
    gs        = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.4)
    drone_ids = sorted(success_results.keys())
    cmap      = plt.cm.get_cmap("tab10", len(drone_ids))

    ax1    = fig.add_subplot(gs[0, 0])
    colors = ["#54C97F" if success_results.get(did) else "#E84C4C"
              for did in drone_ids]
    ax1.bar([f"D{did}" for did in drone_ids],
            [100 if success_results.get(did) else 0 for did in drone_ids],
            color=colors)
    ax1.set_ylim(0, 120)
    ax1.set_ylabel("%")
    ax1.set_title(f"Mission Success per Drone\n(swarm = {success_rate*100:.0f}%)")
    for xi, did in enumerate(drone_ids):
        ax1.text(xi, 8, "OK" if success_results.get(did) else "FAIL",
                 ha="center", fontsize=8, color="white", fontweight="bold")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.bar(["Drone-Drone", "Drone-Obstacle"],
            [dd_incidents, do_incidents],
            color=["#E84C4C", "#E8834C"])
    ax2.set_ylabel("Incidents")
    ax2.set_title("Collision Incidents")
    for xi, v in enumerate([dd_incidents, do_incidents]):
        ax2.text(xi, v + 0.05, str(v), ha="center", fontsize=10)

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_title("Swarm Completion Time")
    if swarm_done:
        ax3.bar(["Completion"], [swarm_done], color="#4C9BE8")
        ax3.text(0, swarm_done + 0.5, f"{swarm_done:.1f} s",
                 ha="center", fontsize=11, fontweight="bold")
    else:
        ax3.text(0.5, 0.5, "Did not\ncomplete",
                 ha="center", va="center", transform=ax3.transAxes,
                 fontsize=12, color="red")
    ax3.set_ylabel("Time (s)")

    ax4 = fig.add_subplot(gs[1, 0])
    if min_clearance:
        bar_colors = ["#E84C4C" if min_clearance.get(did, 1) < 0 else cmap(i)
                      for i, did in enumerate(drone_ids)]
        ax4.bar([f"D{did}" for did in drone_ids],
                [min_clearance.get(did, 0) for did in drone_ids],
                color=bar_colors)
        ax4.axhline(0, color="red", ls="--", lw=1.0)
    ax4.set_ylabel("Min Clearance (m)")
    ax4.set_title("Obstacle Clearance (min)")

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.bar([f"D{did}" for did in drone_ids],
            [total_stag.get(did, 0) for did in drone_ids],
            color=[cmap(i) for i in range(len(drone_ids))])
    ax5.set_ylabel("Total Stagnation (s)")
    ax5.set_title("Stagnation Time per Drone")

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    ax6.text(0.5, 0.5, "See plot_formation_error.png\nfor state breakdown",
             ha="center", va="center", transform=ax6.transAxes,
             fontsize=10, color="#555")

    fig.suptitle("Swarm Metrics Summary", fontsize=14, fontweight="bold")
    plt.savefig("plot_summary.png", dpi=150)
    print("Saved: plot_summary.png")


def plot_state_timeline(drone):
    drone_ids = sorted(drone["drone_id"].unique())
    fig, ax   = plt.subplots(figsize=(12, 1.2 * len(drone_ids) + 1))

    for y_idx, did in enumerate(drone_ids):
        d      = drone[drone["drone_id"] == did].sort_values("time")
        times  = d["time"].values
        states = d["state"].values

        prev_t = times[0]
        prev_s = states[0]
        for k in range(1, len(d)):
            if states[k] != prev_s or k == len(d) - 1:
                ax.barh(y_idx, times[k] - prev_t, left=prev_t, height=0.6,
                        color=STATE_COLORS.get(prev_s, DEFAULT_STATE_COLOR),
                        edgecolor="none")
                prev_t = times[k]
                prev_s = states[k]

    ax.set_yticks(range(len(drone_ids)))
    ax.set_yticklabels([f"Drone {did}" for did in drone_ids])
    ax.set_xlabel("Time (s)")
    ax.set_title("State Timeline per Drone")

    state_patches = [mpatches.Patch(color=c, label=s)
                     for s, c in STATE_COLORS.items()]
    ax.legend(handles=state_patches, loc="upper right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig("plot_state_timeline.png", dpi=150)
    print("Saved: plot_state_timeline.png")


# --------------------------------------------------------------
# MAIN
# --------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Swarm simulation metrics analyser")
    parser.add_argument("--drone",  default=DEFAULT_DRONE_LOG)
    parser.add_argument("--obs",    default=DEFAULT_OBS_LOG)
    parser.add_argument("--goal-x", type=float, default=DEFAULT_GOAL_X)
    parser.add_argument("--goal-y", type=float, default=DEFAULT_GOAL_Y)
    args = parser.parse_args()

    drone, obs = load_data(args.drone, args.obs)

    success, rate, arrival_time, centroid_dist = metric_success(
        drone, args.goal_x, args.goal_y)
    dd_ev, do_ev, dd_inc, do_inc = metric_collisions(drone, obs)
    arrival, swarm_done          = metric_time(drone, args.goal_x, args.goal_y,
                                               arrival_time)
    min_clearance                = metric_clearance(drone, obs)
    stag_events, total_stag      = metric_stagnation(drone)
    metric_formation_error(drone)

    print("\n-- Generating plots --")
    plot_trajectories(drone, obs, args.goal_x, args.goal_y, dd_ev, do_ev)
    plot_dist_to_goal(drone, arrival_time, args.goal_x, args.goal_y, centroid_dist)
    plot_formation_error(drone)
    plot_speeds(drone, stag_events)
    plot_clearance(drone, obs)
    plot_forces(drone)
    plot_state_timeline(drone)
    plot_summary_bar(success, rate, dd_inc, do_inc,
                     swarm_done, min_clearance, total_stag)

    print("\nDone. All plots saved as PNG in the current directory.")


if __name__ == "__main__":
    main()
