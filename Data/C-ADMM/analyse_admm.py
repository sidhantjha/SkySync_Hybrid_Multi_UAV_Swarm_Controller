"""
analyse_admm.py  (updated)
==========================
Reads swarm_drone_log.csv  +  cf<N>_events.csv files produced by the
Webots C-ADMM controller and computes the following metrics:

TABLE A – Run-level summary
  Formation          : converged? (Success/Fail)
  Collisions         : total near-collision events (all drones combined)
  Time Taken         : seconds from CONSENSUS entry to stable formation
  Success Rate       : fraction of CONSENSUS episodes that converged
  Drone-Drone Collision Rate : near-collision events per minute of CONSENSUS

TABLE B – Per-drone breakdown
  Drone 1/2/3:
    # near-collision events   (D<N> # Events)
    Total time near collision  (D<N> Time)

PLOTS (unchanged from original, plus new collision overlay):
  admm_formation_error.png
  admm_convergence_rate.png
  admm_residual.png
  admm_pairwise_distances.png
  admm_rigidity.png
  admm_centroid_path.png
  admm_summary.png
  admm_collision_timeline.png  ← NEW

Usage:
    python3 analyse_admm.py
    python3 analyse_admm.py --drone swarm_drone_log.csv \\
                             --goal-x 0.0 --goal-y 15.0
"""

import argparse
import sys
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from itertools import combinations

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────
DEFAULT_DRONE_LOG = "swarm_drone_log.csv"
DEFAULT_GOAL_X    = 0.0
DEFAULT_GOAL_Y    = 15.0

# Formation offsets — must match formation_offset_triangle() in the C controller
# (and FORMATION_OFFSETS in the original analyse_admm.py)
FORMATION_OFFSETS = {
    1: ( 0.0,  0.0),
    2: (-1.5, -1.0),
    3: ( 1.5, -1.0),
}

# Thresholds
FORM_THRESH    = 0.8    # m — "converged" formation error
CONV_THRESHOLD = 0.8    # m — same label used in plots
COLLISION_DIST = 0.25   # m — near-collision flag distance (matches C #define)
CONV_HOLD_TIME = 0.5    # s — formation error must stay below FORM_THRESH for
                         #     this long to count as a successful convergence

STATE_COLORS = {
    "CONSENSUS" : "#4C9BE8",
    "LATCH"     : "#54C97F",
    "MPC_ESCAPE": "#E8834C",
    "RELAX"     : "#C84CE8",
    "TAKEOFF"   : "#AAAAAA",
    "SETTLE"    : "#CCCCCC",
}

# ──────────────────────────────────────────────────────────────────────────────
# LOAD
# ──────────────────────────────────────────────────────────────────────────────

def load_data(drone_path: str) -> pd.DataFrame:
    try:
        drone = pd.read_csv(drone_path)
    except FileNotFoundError:
        sys.exit(f"[ERROR] Drone log not found: {drone_path}")

    drone.columns = drone.columns.str.strip()
    required = {"time", "drone_id", "pos_x", "pos_y", "state"}
    missing = required - set(drone.columns)
    if missing:
        sys.exit(f"[ERROR] swarm_drone_log.csv is missing columns: {missing}\n"
                 "       Make sure you are using the updated C controller.")

    drone = drone.sort_values(["time", "drone_id"]).reset_index(drop=True)
    print(f"Loaded {len(drone):,} rows  |  "
          f"{drone['drone_id'].nunique()} drones  |  "
          f"t = {drone['time'].min():.2f}..{drone['time'].max():.2f} s")
    return drone


def load_event_logs(log_dir: str = ".") -> pd.DataFrame:
    """
    Read all cf<N>_events.csv files in log_dir.
    Returns a unified DataFrame with columns:
        time, drone_id, event_type, value
    Returns empty DataFrame if none found.
    """
    pattern = os.path.join(log_dir, "cf*_events.csv")
    files   = sorted(glob.glob(pattern))
    if not files:
        print("[WARN] No cf*_events.csv files found — event metrics will be skipped.")
        return pd.DataFrame(columns=["time", "drone_id", "event_type", "value"])

    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
            df.columns = df.columns.str.strip()
            dfs.append(df)
            print(f"  Loaded event log: {f}  ({len(df)} events)")
        except Exception as e:
            print(f"[WARN] Could not read {f}: {e}")

    if not dfs:
        return pd.DataFrame(columns=["time", "drone_id", "event_type", "value"])

    return pd.concat(dfs, ignore_index=True).sort_values("time").reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def get_consensus_episodes(drone: pd.DataFrame) -> list[dict]:
    """
    Extract time intervals where state == CONSENSUS.
    Returns list of dicts: {start, end, duration}.
    """
    times  = sorted(drone["time"].unique())
    ref_id = drone["drone_id"].min()
    ref    = drone[drone["drone_id"] == ref_id].sort_values("time")
    state_by_time = dict(zip(ref["time"], ref["state"]))

    episodes, in_ep, ep_start = [], False, None

    for t in times:
        s = state_by_time.get(t, "")
        if s == "CONSENSUS" and not in_ep:
            in_ep, ep_start = True, t
        elif s != "CONSENSUS" and in_ep:
            in_ep = False
            episodes.append({"start": ep_start, "end": t, "duration": t - ep_start})

    if in_ep:
        episodes.append({"start": ep_start, "end": times[-1],
                         "duration": times[-1] - ep_start})
    return episodes


def compute_centroid(frame: pd.DataFrame):
    return frame["pos_x"].mean(), frame["pos_y"].mean()


def compute_formation_error_ts(drone: pd.DataFrame) -> pd.DataFrame:
    times = sorted(drone["time"].unique())
    rows  = []

    for t in times:
        frame   = drone[drone["time"] == t]
        cx, cy  = compute_centroid(frame)
        errors  = []
        for _, row in frame.iterrows():
            did    = int(row["drone_id"])
            ox, oy = FORMATION_OFFSETS.get(did, (0.0, 0.0))
            errors.append(np.hypot(row["pos_x"] - (cx + ox),
                                   row["pos_y"] - (cy + oy)))

        state = frame["state"].iloc[0]
        rows.append({
            "time"           : t,
            "state"          : state,
            "formation_error": np.mean(errors),
            "max_drone_error": np.max(errors),
            "centroid_x"     : cx,
            "centroid_y"     : cy,
        })

    return pd.DataFrame(rows)


def compute_primal_residual(drone: pd.DataFrame) -> pd.DataFrame:
    """
    Use the logged primal_residual column if present (from C controller);
    otherwise fall back to centroid proxy.
    """
    times = sorted(drone["time"].unique())
    rows  = []

    has_pr = "primal_residual" in drone.columns

    for t in times:
        frame = drone[drone["time"] == t]
        state = frame["state"].iloc[0]
        if has_pr:
            pr_vals = frame["primal_residual"].dropna()
            rows.append({
                "time"           : t,
                "state"          : state,
                "primal_residual": pr_vals.mean() if not pr_vals.empty else np.nan,
                "max_residual"   : pr_vals.max()  if not pr_vals.empty else np.nan,
            })
        else:
            cx, cy    = compute_centroid(frame)
            residuals = np.hypot(frame["pos_x"] - cx, frame["pos_y"] - cy)
            rows.append({
                "time"           : t,
                "state"          : state,
                "primal_residual": residuals.mean(),
                "max_residual"   : residuals.max(),
            })

    return pd.DataFrame(rows)


def compute_pairwise_distances(drone: pd.DataFrame) -> pd.DataFrame:
    times     = sorted(drone["time"].unique())
    drone_ids = sorted(drone["drone_id"].unique())

    desired = {(a, b): np.hypot(FORMATION_OFFSETS.get(a, (0,0))[0]
                                 - FORMATION_OFFSETS.get(b, (0,0))[0],
                                 FORMATION_OFFSETS.get(a, (0,0))[1]
                                 - FORMATION_OFFSETS.get(b, (0,0))[1])
               for a, b in combinations(drone_ids, 2)}

    rows = []
    for t in times:
        frame = drone[drone["time"] == t]
        pos   = {int(r["drone_id"]): (r["pos_x"], r["pos_y"])
                 for _, r in frame.iterrows()}
        state = frame["state"].iloc[0]

        for a, b in combinations(drone_ids, 2):
            if a not in pos or b not in pos: continue
            dist = np.hypot(pos[a][0]-pos[b][0], pos[a][1]-pos[b][1])
            rows.append({
                "time"            : t,
                "state"           : state,
                "pair"            : f"D{a}-D{b}",
                "distance"        : dist,
                "desired_distance": desired.get((a, b), np.nan),
                "error"           : dist - desired.get((a, b), np.nan),
            })

    return pd.DataFrame(rows)


def compute_rigidity(drone: pd.DataFrame) -> pd.DataFrame:
    times     = sorted(drone["time"].unique())
    drone_ids = sorted(drone["drone_id"].unique())
    rows      = []

    for t in times:
        frame = drone[drone["time"] == t]
        pos   = {int(r["drone_id"]): (r["pos_x"], r["pos_y"])
                 for _, r in frame.iterrows()}
        state = frame["state"].iloc[0]
        dists = [np.hypot(pos[a][0]-pos[b][0], pos[a][1]-pos[b][1])
                 for a, b in combinations(drone_ids, 2)
                 if a in pos and b in pos]
        if dists:
            rows.append({"time": t, "state": state,
                         "rigidity": np.std(dists),
                         "mean_dist": np.mean(dists)})

    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# NEW: collision & success metrics from swarm log
# ──────────────────────────────────────────────────────────────────────────────

def compute_collision_metrics(drone: pd.DataFrame, ev: pd.DataFrame,
                              episodes: list[dict]) -> dict:
    """
    Compute all collision / success / time-taken metrics.
    Returns a dict with keys matching the requested table columns.
    """
    drone_ids = sorted(drone["drone_id"].unique())

    # ── Collision events from event log ──────────────────────────────────────
    coll_events = ev[ev["event_type"] == "near_collision"] if not ev.empty else pd.DataFrame()

    total_coll_events = len(coll_events)

    per_drone_coll = {}
    per_drone_coll_time = {}

    for did in drone_ids:
        dc = coll_events[coll_events["drone_id"] == did] if not coll_events.empty else pd.DataFrame()
        per_drone_coll[did]      = len(dc)
        # "time" here = cumulative seconds flagged as near-collision in the main log
        # (timestep resolution)
        d_rows = drone[drone["drone_id"] == did]
        dt_val = d_rows["time"].diff().median() if len(d_rows) > 1 else 0.0
        if "near_collision" in d_rows.columns:
            per_drone_coll_time[did] = (d_rows["near_collision"] == 1).sum() * dt_val
        else:
            per_drone_coll_time[did] = len(dc) * 1.0   # rough 1 s per event fallback

    # ── CONSENSUS time (total) ────────────────────────────────────────────────
    total_consensus_s = sum(e["duration"] for e in episodes) if episodes else 0.0

    # ── Drone-drone collision rate (events / minute of CONSENSUS) ────────────
    coll_rate = (total_coll_events / (total_consensus_s / 60.0)
                 if total_consensus_s > 0 else float("nan"))

    # ── Success: which CONSENSUS episodes converged? ──────────────────────────
    fe_times   = sorted(drone["time"].unique())
    # Build quick lookup: time -> mean formation_error
    # (computed inline to avoid circular dependency)
    fe_lookup = {}
    for t in fe_times:
        frame  = drone[drone["time"] == t]
        cx, cy = frame["pos_x"].mean(), frame["pos_y"].mean()
        errs   = [np.hypot(row["pos_x"] - (cx + FORMATION_OFFSETS.get(int(row["drone_id"]), (0,0))[0]),
                           row["pos_y"] - (cy + FORMATION_OFFSETS.get(int(row["drone_id"]), (0,0))[1]))
                  for _, row in frame.iterrows()]
        fe_lookup[t] = np.mean(errs)

    successful_episodes = 0
    time_taken_list     = []

    for ep in episodes:
        ep_times = [t for t in fe_times if ep["start"] <= t <= ep["end"]]
        ep_errs  = [(t, fe_lookup[t]) for t in ep_times]
        # Check for CONV_HOLD_TIME consecutive seconds below threshold
        conv_t = None
        hold_start = None
        for t, err in ep_errs:
            if err < FORM_THRESH:
                if hold_start is None:
                    hold_start = t
                elif (t - hold_start) >= CONV_HOLD_TIME:
                    conv_t = hold_start
                    break
            else:
                hold_start = None

        if conv_t is not None:
            successful_episodes += 1
            time_taken_list.append(conv_t - ep["start"])

    n_episodes   = len(episodes)
    success_rate = (successful_episodes / n_episodes * 100.0) if n_episodes > 0 else 0.0
    time_taken   = np.mean(time_taken_list) if time_taken_list else float("nan")

    return {
        # Table A
        "formation_converged"   : successful_episodes > 0,
        "total_coll_events"     : total_coll_events,
        "time_taken_s"          : time_taken,
        "success_rate_pct"      : success_rate,
        "coll_rate_per_min"     : coll_rate,
        "n_episodes"            : n_episodes,
        "successful_episodes"   : successful_episodes,
        "total_consensus_s"     : total_consensus_s,
        # Table B
        "per_drone_coll"        : per_drone_coll,
        "per_drone_coll_time"   : per_drone_coll_time,
        "drone_ids"             : drone_ids,
        # For downstream use
        "time_taken_list"       : time_taken_list,
    }


# ──────────────────────────────────────────────────────────────────────────────
# METRIC SUMMARIES  (terminal output)
# ──────────────────────────────────────────────────────────────────────────────

def print_summary_tables(metrics: dict):
    """
    Print Table A (run-level) and Table B (per-drone) to the terminal.
    """
    sep = "─" * 60

    print(f"\n{sep}")
    print("  TABLE A — Run-Level Summary")
    print(sep)
    print(f"  Formation          : {'SUCCESS ✓' if metrics['formation_converged'] else 'FAILED ✗'}")
    print(f"  Collisions         : {metrics['total_coll_events']} near-collision events")
    if np.isnan(metrics["time_taken_s"]):
        print(f"  Time Taken         : N/A (formation did not converge)")
    else:
        print(f"  Time Taken         : {metrics['time_taken_s']:.2f} s  "
              f"(mean over {metrics['successful_episodes']} episode(s))")
    print(f"  Success Rate       : {metrics['success_rate_pct']:.1f}%  "
          f"({metrics['successful_episodes']}/{metrics['n_episodes']} episodes)")
    if np.isnan(metrics["coll_rate_per_min"]):
        print(f"  Drone-Drone Coll Rate : N/A")
    else:
        print(f"  Drone-Drone Coll Rate : {metrics['coll_rate_per_min']:.2f} events/min "
              f"(over {metrics['total_consensus_s']:.1f} s CONSENSUS)")

    print(f"\n{sep}")
    print("  TABLE B — Per-Drone Breakdown")
    print(sep)
    header = f"  {'Drone':<8}{'# Coll Events':<18}{'Time Near Coll (s)':<20}"
    print(header)
    print(f"  {'─'*6:<8}{'─'*14:<18}{'─'*18:<20}")
    for did in metrics["drone_ids"]:
        n  = metrics["per_drone_coll"].get(did, 0)
        t  = metrics["per_drone_coll_time"].get(did, 0.0)
        print(f"  {'Drone '+str(did):<8}{n:<18}{t:<20.2f}")
    print(sep)


def metric_convergence(fe_df: pd.DataFrame, episodes: list[dict]):
    print("\n── Metric 1: Formation Convergence per CONSENSUS Episode ──")
    conv_times = []

    for ep_idx, ep in enumerate(episodes):
        mask    = ((fe_df["time"] >= ep["start"]) &
                   (fe_df["time"] <= ep["end"]) &
                   (fe_df["state"] == "CONSENSUS"))
        ep_data = fe_df[mask].sort_values("time")
        converged = ep_data[ep_data["formation_error"] < CONV_THRESHOLD]

        if not converged.empty:
            t_conv     = converged["time"].iloc[0] - ep["start"]
            entry_err  = ep_data["formation_error"].iloc[0]
            conv_times.append(t_conv)
            print(f"  Episode {ep_idx+1}: start={ep['start']:.2f}s  "
                  f"duration={ep['duration']:.2f}s  "
                  f"entry_error={entry_err:.3f}m  "
                  f"converged_in={t_conv:.2f}s")
        else:
            entry_err = ep_data["formation_error"].iloc[0] if not ep_data.empty else float("nan")
            print(f"  Episode {ep_idx+1}: start={ep['start']:.2f}s  "
                  f"duration={ep['duration']:.2f}s  "
                  f"entry_error={entry_err:.3f}m  DID NOT CONVERGE")

    if conv_times:
        print(f"\n  Avg convergence time : {np.mean(conv_times):.2f} s")
        print(f"  Min convergence time : {np.min(conv_times):.2f} s")
        print(f"  Max convergence time : {np.max(conv_times):.2f} s")

    return conv_times


def metric_formation_error_summary(fe_df: pd.DataFrame):
    print("\n── Metric 2: Formation Error Summary ──")
    for state in ["CONSENSUS", "LATCH", "RELAX", "MPC_ESCAPE", "TAKEOFF", "SETTLE"]:
        s = fe_df[fe_df["state"] == state]["formation_error"]
        if s.empty: continue
        print(f"  {state:12s}  mean={s.mean():.3f}m  "
              f"std={s.std():.3f}m  min={s.min():.3f}m  max={s.max():.3f}m")


def metric_residual_summary(res_df: pd.DataFrame):
    print("\n── Metric 3: Consensus Primal Residual (CONSENSUS only) ──")
    cons = res_df[res_df["state"] == "CONSENSUS"]["primal_residual"]
    if cons.empty:
        print("  No CONSENSUS data.")
        return
    print(f"  mean={cons.mean():.4f}m  std={cons.std():.4f}m  "
          f"min={cons.min():.4f}m  max={cons.max():.4f}m")


def metric_pairwise_summary(pw_df: pd.DataFrame):
    print("\n── Metric 4: Inter-Drone Distance vs Desired ──")
    for pair in pw_df["pair"].unique():
        p   = pw_df[pw_df["pair"] == pair]
        des = p["desired_distance"].iloc[0]
        err = p["error"].abs()
        print(f"  {pair}  desired={des:.3f}m  "
              f"mean_err={err.mean():.3f}m  max_err={err.max():.3f}m")


def metric_rigidity_summary(rig_df: pd.DataFrame):
    print("\n── Metric 5: Formation Rigidity (pairwise dist std-dev) ──")
    for state in ["CONSENSUS", "LATCH"]:
        s = rig_df[rig_df["state"] == state]["rigidity"]
        if s.empty: continue
        print(f"  {state:12s}  mean={s.mean():.4f}m  max={s.max():.4f}m")


def metric_episode_summary(fe_df: pd.DataFrame, episodes: list[dict]):
    print("\n── Metric 6: CONSENSUS Episode Summary ──")
    print(f"  Total episodes : {len(episodes)}")
    if episodes:
        durations = [e["duration"] for e in episodes]
        print(f"  Avg duration   : {np.mean(durations):.2f} s")
        print(f"  Total time in CONSENSUS: {sum(durations):.2f} s")
    total_time = fe_df["time"].max() - fe_df["time"].min()
    if total_time > 0 and episodes:
        cons_frac = sum(e["duration"] for e in episodes) / total_time * 100
        print(f"  % of run in CONSENSUS  : {cons_frac:.1f}%")


# ──────────────────────────────────────────────────────────────────────────────
# PLOTS
# ──────────────────────────────────────────────────────────────────────────────

def _shade_states(ax, fe_df: pd.DataFrame):
    times, states = fe_df["time"].values, fe_df["state"].values
    prev_t, prev_s = times[0], states[0]
    for k in range(1, len(times)):
        if states[k] != prev_s:
            ax.axvspan(prev_t, times[k],
                       color=STATE_COLORS.get(prev_s, "#888"), alpha=0.12)
            prev_t, prev_s = times[k], states[k]
    ax.axvspan(prev_t, times[-1],
               color=STATE_COLORS.get(prev_s, "#888"), alpha=0.12)


def plot_formation_error(fe_df, episodes, conv_times):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax = axes[0]
    _shade_states(ax, fe_df)
    ax.plot(fe_df["time"], fe_df["formation_error"],
            color="#333", lw=1.4, label="Avg formation error")
    ax.plot(fe_df["time"], fe_df["max_drone_error"],
            color="#888", lw=0.9, ls="--", label="Max single-drone error")
    ax.axhline(CONV_THRESHOLD, color="green", ls=":", lw=1.2,
               label=f"Convergence threshold ({CONV_THRESHOLD} m)")

    for ep in episodes:
        mask = ((fe_df["time"] >= ep["start"]) & (fe_df["time"] <= ep["end"]) &
                (fe_df["state"] == "CONSENSUS"))
        ep_data   = fe_df[mask].sort_values("time")
        converged = ep_data[ep_data["formation_error"] < CONV_THRESHOLD]
        if not converged.empty:
            tc = converged["time"].iloc[0]
            ax.axvline(tc, color="green", lw=1.0, alpha=0.6)
            ax.annotate("conv.", xy=(tc, CONV_THRESHOLD),
                        xytext=(tc+0.3, CONV_THRESHOLD+0.3),
                        fontsize=7, color="green",
                        arrowprops=dict(arrowstyle="->", color="green", lw=0.8))

    state_patches = [mpatches.Patch(color=c, alpha=0.4, label=s)
                     for s, c in STATE_COLORS.items()]
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=handles+state_patches, fontsize=7, loc="upper right")
    ax.set_ylabel("Formation Error (m)")
    ax.set_title("Formation Error Over Time")
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    cons_data = fe_df[fe_df["state"] == "CONSENSUS"]
    if not cons_data.empty:
        ax2.plot(cons_data["time"], cons_data["formation_error"], color="#4C9BE8", lw=1.4)
        ax2.axhline(CONV_THRESHOLD, color="green", ls=":", lw=1.2)
        ax2.set_ylabel("Formation Error (m)\nCONSENSUS only")
    ax2.set_xlabel("Time (s)")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("admm_formation_error.png", dpi=150)
    print("Saved: admm_formation_error.png")


def plot_convergence_rate(fe_df, episodes):
    fig, ax = plt.subplots(figsize=(9, 5))
    cmap = plt.cm.get_cmap("tab10", max(len(episodes), 1))

    for ep_idx, ep in enumerate(episodes):
        mask    = ((fe_df["time"] >= ep["start"]) & (fe_df["time"] <= ep["end"]) &
                   (fe_df["state"] == "CONSENSUS"))
        ep_data = fe_df[mask].sort_values("time")
        if ep_data.empty: continue
        rel_t = ep_data["time"].values - ep["start"]
        ax.plot(rel_t, ep_data["formation_error"].values,
                color=cmap(ep_idx), lw=1.5,
                label=f"Episode {ep_idx+1}  (t₀={ep['start']:.1f}s)")

    ax.axhline(CONV_THRESHOLD, color="green", ls="--", lw=1.2,
               label=f"Convergence threshold ({CONV_THRESHOLD} m)")
    ax.set_xlabel("Time since CONSENSUS entry (s)")
    ax.set_ylabel("Formation Error (m)")
    ax.set_title("Convergence Rate per CONSENSUS Episode")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("admm_convergence_rate.png", dpi=150)
    print("Saved: admm_convergence_rate.png")


def plot_primal_residual(res_df, fe_df):
    fig, ax = plt.subplots(figsize=(12, 4))
    _shade_states(ax, fe_df)
    cons = res_df[res_df["state"] == "CONSENSUS"]
    ax.plot(res_df["time"], res_df["primal_residual"],
            color="#ccc", lw=0.8, label="All states")
    ax.plot(cons["time"], cons["primal_residual"],
            color="#4C9BE8", lw=1.5, label="CONSENSUS")
    ax.plot(res_df["time"], res_df["max_residual"],
            color="#888", lw=0.8, ls="--", alpha=0.6, label="Max residual")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("||p_i − centroid|| mean (m)")
    ax.set_title("Consensus Primal Residual  (proxy for ||x_i − z||)")
    state_patches = [mpatches.Patch(color=c, alpha=0.35, label=s)
                     for s, c in STATE_COLORS.items()]
    h, _ = ax.get_legend_handles_labels()
    ax.legend(handles=h+state_patches, fontsize=7, loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("admm_residual.png", dpi=150)
    print("Saved: admm_residual.png")


def plot_pairwise_distances(pw_df, fe_df):
    pairs = pw_df["pair"].unique()
    fig, axes = plt.subplots(len(pairs), 1,
                             figsize=(12, 3.2*len(pairs)), sharex=True)
    if len(pairs) == 1: axes = [axes]
    cmap = plt.cm.get_cmap("Set1", len(pairs))

    for idx, pair in enumerate(pairs):
        ax = axes[idx]
        p  = pw_df[pw_df["pair"] == pair].sort_values("time")
        _shade_states(ax, fe_df)
        ax.plot(p["time"], p["distance"], color=cmap(idx), lw=1.4, label="Actual distance")
        des = p["desired_distance"].iloc[0]
        ax.axhline(des, color="black", ls="--", lw=1.0, label=f"Desired ({des:.2f} m)")
        ax.fill_between(p["time"], p["distance"].values, des, alpha=0.15, color=cmap(idx))
        ax.set_ylabel("Distance (m)")
        ax.set_title(f"Pair {pair}", fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Inter-Drone Distances vs Desired Formation Spacing", fontsize=11)
    plt.tight_layout()
    plt.savefig("admm_pairwise_distances.png", dpi=150)
    print("Saved: admm_pairwise_distances.png")


def plot_rigidity(rig_df, fe_df):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax1 = axes[0]
    _shade_states(ax1, fe_df)
    ax1.plot(rig_df["time"], rig_df["rigidity"], color="#333", lw=1.3,
             label="Pairwise dist std-dev")
    ax1.set_ylabel("Rigidity (std-dev, m)")
    ax1.set_title("Formation Rigidity (lower = more rigid)")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    _shade_states(ax2, fe_df)
    ax2.plot(rig_df["time"], rig_df["mean_dist"], color="#4C9BE8", lw=1.3,
             label="Mean pairwise distance")
    ax2.set_ylabel("Mean inter-drone dist (m)")
    ax2.set_xlabel("Time (s)")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    state_patches = [mpatches.Patch(color=c, alpha=0.35, label=s)
                     for s, c in STATE_COLORS.items()]
    ax1.legend(handles=ax1.get_legend_handles_labels()[0]+state_patches,
               fontsize=7, loc="upper right")
    plt.tight_layout()
    plt.savefig("admm_rigidity.png", dpi=150)
    print("Saved: admm_rigidity.png")


def plot_centroid_path(fe_df, goal_x, goal_y):
    fig, ax = plt.subplots(figsize=(7, 9))
    states  = fe_df["state"].values
    xs, ys  = fe_df["centroid_x"].values, fe_df["centroid_y"].values

    for k in range(len(fe_df)-1):
        ax.plot(xs[k:k+2], ys[k:k+2],
                color=STATE_COLORS.get(states[k], "#888"), lw=1.5, alpha=0.8)

    ax.plot(xs[0],  ys[0],  "o", color="black", ms=8, zorder=5, label="Start")
    ax.plot(xs[-1], ys[-1], "s", color="black", ms=8, zorder=5, label="End")
    ax.add_patch(plt.Circle((goal_x, goal_y), 1.5, color="#54C97F", alpha=0.3, zorder=3))
    ax.plot(goal_x, goal_y, "*", color="#54C97F", ms=14, zorder=6, label="Goal")

    state_patches = [mpatches.Patch(color=c, label=s) for s, c in STATE_COLORS.items()]
    h, _ = ax.get_legend_handles_labels()
    ax.legend(handles=h+state_patches, fontsize=8, loc="lower left")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Swarm Centroid Path (coloured by state)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("admm_centroid_path.png", dpi=150)
    print("Saved: admm_centroid_path.png")


def plot_collision_timeline(drone: pd.DataFrame, ev: pd.DataFrame,
                             fe_df: pd.DataFrame):
    """
    NEW PLOT — Timeline of near-collision events per drone.
    Top panel: min_neighbour_dist over time with COLLISION_DIST threshold.
    Bottom panel: event rug marks per drone.
    """
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})

    # Top: min neighbour distance traces
    ax1 = axes[0]
    _shade_states(ax1, fe_df)
    drone_ids = sorted(drone["drone_id"].unique())
    colors    = plt.cm.get_cmap("tab10", len(drone_ids))

    if "min_neighbour_dist" in drone.columns:
        for k, did in enumerate(drone_ids):
            d = drone[drone["drone_id"] == did].sort_values("time")
            ax1.plot(d["time"], d["min_neighbour_dist"],
                     color=colors(k), lw=1.2, label=f"Drone {did}")
        ax1.axhline(COLLISION_DIST, color="red", ls="--", lw=1.2,
                    label=f"Collision threshold ({COLLISION_DIST} m)")
    else:
        # Reconstruct from pairwise distances in drone DataFrame
        ax1.text(0.5, 0.5,
                 "min_neighbour_dist column not present — use updated controller",
                 ha="center", va="center", transform=ax1.transAxes, color="red")

    ax1.set_ylabel("Min neighbour distance (m)")
    ax1.set_title("Near-Collision Timeline")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(True, alpha=0.3)

    # Bottom: rug marks for collision events per drone
    ax2 = axes[1]
    if not ev.empty:
        coll_ev = ev[ev["event_type"] == "near_collision"]
        for k, did in enumerate(drone_ids):
            dc = coll_ev[coll_ev["drone_id"] == did]
            if not dc.empty:
                ax2.scatter(dc["time"], [did]*len(dc),
                            color=colors(k), marker="|", s=200, lw=1.5,
                            label=f"Drone {did}")
    ax2.set_yticks(drone_ids)
    ax2.set_yticklabels([f"D{d}" for d in drone_ids], fontsize=9)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Drone")
    ax2.set_title("Near-Collision Events (rug)")
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig("admm_collision_timeline.png", dpi=150)
    print("Saved: admm_collision_timeline.png")


def plot_summary(episodes, conv_times, fe_df, res_df, pw_df, metrics):
    fig = plt.figure(figsize=(14, 9))
    gs  = GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.42)

    # 1 — Convergence times bar
    ax1 = fig.add_subplot(gs[0, 0])
    if conv_times:
        ep_labels = [f"Ep {i+1}" for i in range(len(conv_times))]
        ax1.bar(ep_labels, conv_times, color="#4C9BE8")
        ax1.axhline(np.mean(conv_times), color="red", ls="--", lw=1.0,
                    label=f"Mean = {np.mean(conv_times):.2f}s")
        ax1.set_ylabel("Convergence Time (s)")
        ax1.set_title("Convergence Time per Episode")
        ax1.legend(fontsize=7)
    else:
        ax1.text(0.5, 0.5, "No convergence\nevents", ha="center", va="center",
                 transform=ax1.transAxes, color="red")
        ax1.set_title("Convergence Time")

    # 2 — Formation error box per state
    ax2 = fig.add_subplot(gs[0, 1])
    state_order = ["CONSENSUS", "LATCH", "RELAX", "MPC_ESCAPE", "TAKEOFF", "SETTLE"]
    data   = [fe_df[fe_df["state"] == s]["formation_error"].dropna().values for s in state_order]
    labels = [s for s, d in zip(state_order, data) if len(d) > 0]
    data   = [d for d in data if len(d) > 0]
    if data:
        bp = ax2.boxplot(data, labels=labels, patch_artist=True)
        for patch, lbl in zip(bp["boxes"], labels):
            patch.set_facecolor(STATE_COLORS.get(lbl, "#888"))
            patch.set_alpha(0.6)
    ax2.axhline(CONV_THRESHOLD, color="green", ls="--", lw=1.0)
    ax2.set_ylabel("Formation Error (m)")
    ax2.set_title("Formation Error by State")
    ax2.tick_params(axis="x", labelsize=7)

    # 3 — Residual box (CONSENSUS only)
    ax3 = fig.add_subplot(gs[0, 2])
    cons_res = res_df[res_df["state"] == "CONSENSUS"]["primal_residual"].dropna()
    if not cons_res.empty:
        ax3.boxplot([cons_res.values], labels=["CONSENSUS"], patch_artist=True,
                    boxprops=dict(facecolor="#4C9BE8", alpha=0.6))
    ax3.set_ylabel("Primal Residual (m)")
    ax3.set_title("Consensus Residual")

    # 4 — Pairwise distance error box
    ax4 = fig.add_subplot(gs[1, 0])
    pairs    = pw_df["pair"].unique()
    pw_data  = [pw_df[pw_df["pair"] == p]["error"].abs().values for p in pairs]
    pw_labels= [p for p, d in zip(pairs, pw_data) if len(d) > 0]
    pw_data  = [d for d in pw_data if len(d) > 0]
    if pw_data:
        ax4.boxplot(pw_data, labels=pw_labels, patch_artist=True)
    ax4.set_ylabel("|Distance Error| (m)")
    ax4.set_title("Inter-Drone Spacing Error")

    # 5 — State time fraction pie
    ax5 = fig.add_subplot(gs[1, 1])
    total_time  = fe_df["time"].max() - fe_df["time"].min()
    state_times = {}
    for s in state_order:
        dt = fe_df[fe_df["state"] == s]["time"]
        state_times[s] = len(dt) * (total_time / max(len(fe_df), 1))
    visible = [(s, state_times[s]) for s in state_order if state_times[s] > 0]
    if visible:
        ax5.pie([v for _, v in visible],
                labels=[s for s, _ in visible],
                colors=[STATE_COLORS[s] for s, _ in visible],
                autopct="%1.1f%%", startangle=90,
                textprops={"fontsize": 8})
    ax5.set_title("Time Fraction per State")

    # 6 — Collision bar chart per drone
    ax6 = fig.add_subplot(gs[1, 2])
    drone_ids   = metrics["drone_ids"]
    coll_counts = [metrics["per_drone_coll"].get(d, 0) for d in drone_ids]
    coll_times  = [metrics["per_drone_coll_time"].get(d, 0.0) for d in drone_ids]
    x = np.arange(len(drone_ids))
    ax6.bar(x - 0.2, coll_counts, 0.35, label="# Events", color="#E8834C")
    ax6_r = ax6.twinx()
    ax6_r.bar(x + 0.2, coll_times, 0.35, label="Time (s)", color="#C84CE8", alpha=0.7)
    ax6.set_xticks(x)
    ax6.set_xticklabels([f"D{d}" for d in drone_ids])
    ax6.set_ylabel("# Near-Collision Events", color="#E8834C")
    ax6_r.set_ylabel("Time Near Coll (s)", color="#C84CE8")
    ax6.set_title("Per-Drone Collision Metrics")
    ax6.legend(fontsize=7, loc="upper left")
    ax6_r.legend(fontsize=7, loc="upper right")

    # 7 — Text summary (Table A)
    ax7 = fig.add_subplot(gs[2, :])
    ax7.axis("off")
    sr_str = f"{metrics['success_rate_pct']:.1f}% ({metrics['successful_episodes']}/{metrics['n_episodes']})"
    tt_str = f"{metrics['time_taken_s']:.2f} s" if not np.isnan(metrics['time_taken_s']) else "N/A"
    cr_str = (f"{metrics['coll_rate_per_min']:.2f} events/min"
              if not np.isnan(metrics['coll_rate_per_min']) else "N/A")

    per_drone_lines = "  ".join(
        f"D{d}: {metrics['per_drone_coll'].get(d,0)} events / "
        f"{metrics['per_drone_coll_time'].get(d,0.0):.1f}s"
        for d in drone_ids
    )

    lines = [
        f"Formation Converged  : {'YES ✓' if metrics['formation_converged'] else 'NO ✗'}",
        f"Success Rate         : {sr_str}",
        f"Time Taken (mean)    : {tt_str}",
        f"Collisions (total)   : {metrics['total_coll_events']} events",
        f"Coll Rate (CONSENSUS): {cr_str}",
        f"Per-Drone Collisions : {per_drone_lines}",
        f"Total sim time       : {total_time:.1f} s",
        f"Avg formation error  : {fe_df['formation_error'].mean():.3f} m",
    ]
    ax7.text(0.02, 0.95, "\n".join(lines), transform=ax7.transAxes,
             fontsize=9, va="top", fontfamily="monospace",
             bbox=dict(boxstyle="round", facecolor="#f0f4ff", alpha=0.8))

    fig.suptitle("C-ADMM Formation & Convergence Summary", fontsize=13, fontweight="bold")
    plt.savefig("admm_summary.png", dpi=150)
    print("Saved: admm_summary.png")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="C-ADMM formation & convergence metrics analyser (updated)")
    parser.add_argument("--drone",   default=DEFAULT_DRONE_LOG,
                        help="Path to swarm_drone_log.csv")
    parser.add_argument("--goal-x",  type=float, default=DEFAULT_GOAL_X)
    parser.add_argument("--goal-y",  type=float, default=DEFAULT_GOAL_Y)
    parser.add_argument("--log-dir", default=".",
                        help="Directory containing cf*_events.csv files")
    args = parser.parse_args()

    print("── Loading data ──────────────────────────────────────────────────────")
    drone = load_data(args.drone)
    ev    = load_event_logs(args.log_dir)

    print("\n── Pre-computing timeseries ─────────────────────────────────────────")
    print("Computing formation error timeseries...")
    fe_df  = compute_formation_error_ts(drone)

    print("Computing primal residual timeseries...")
    res_df = compute_primal_residual(drone)

    print("Computing pairwise distances...")
    pw_df  = compute_pairwise_distances(drone)

    print("Computing rigidity timeseries...")
    rig_df = compute_rigidity(drone)

    episodes = get_consensus_episodes(drone)
    print(f"Found {len(episodes)} CONSENSUS episode(s)")

    print("\n── Metric summaries ─────────────────────────────────────────────────")
    conv_times = metric_convergence(fe_df, episodes)
    metric_formation_error_summary(fe_df)
    metric_residual_summary(res_df)
    metric_pairwise_summary(pw_df)
    metric_rigidity_summary(rig_df)
    metric_episode_summary(fe_df, episodes)

    print("\n── Collision / success / time-taken metrics ─────────────────────────")
    metrics = compute_collision_metrics(drone, ev, episodes)
    print_summary_tables(metrics)

    print("\n── Generating plots ─────────────────────────────────────────────────")
    plot_formation_error(fe_df, episodes, conv_times)
    plot_convergence_rate(fe_df, episodes)
    plot_primal_residual(res_df, fe_df)
    plot_pairwise_distances(pw_df, fe_df)
    plot_rigidity(rig_df, fe_df)
    plot_centroid_path(fe_df, args.goal_x, args.goal_y)
    plot_collision_timeline(drone, ev, fe_df)
    plot_summary(episodes, conv_times, fe_df, res_df, pw_df, metrics)

    print("\nDone. All plots saved as PNG in the current directory.")


if __name__ == "__main__":
    main()