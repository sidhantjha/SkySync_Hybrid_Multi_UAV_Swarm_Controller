# -*- coding: utf-8 -*-
# SkySync MPC Crazyflie controller
# Hybrid version:
# - dynamic obstacles from supervisor broadcast
# - smooth bypass leader reference (from old better-behaving MPC)
# - inter-drone MPC barrier
# - Crazyflie PID motor bridge
# - numeric drone_id for analyse_swarm.py
# - per-drone temp logs + merged swarm_drone_log.csv from cf1
# - analyser compatibility with Fx/Fy fields

from controller import Robot
from math import cos, sin, sqrt, tanh
from pid_controller import pid_velocity_fixed_height_controller
import csv
import json
import os

# ===============================
# PARAMETERS
# ===============================

FLYING_ALTITUDE = 1.0

V_BACK = 0.6
V_SIDE = 0.5

LEADER_INIT_X = 0.0
LEADER_INIT_Y = -20.0
LEADER_GOAL_X = 0.0
LEADER_GOAL_Y = 35.0
V_TRAJ = 0.6

N_HORIZON = 10
A_MAX = 1.2
V_MAX = 0.45

Q_POS = 18.0
Q_VEL = 3.0
R_U   = 0.15

W_OBS   = 80.0
W_DRONE = 14.0

GD_ITERS = 20
GD_ALPHA = 0.08

EPS_OBS = 0.05
OBS_ACTIVE_MULT = 12.0

SAFE_DRONE_RADIUS = 0.55
GOAL_HOLD_RADIUS = 1.0

WORLD_CHANNEL = 42
MERGED_LOG_NAME = "swarm_drone_log.csv"

# Smooth bypass parameters from older controller idea
BYPASS_OFFSET = 1.5
BYPASS_WIDTH  = 6.0
BYPASS_MAX_SHIFT = 3.0

# ===============================
# UTIL
# ===============================

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def clamp2(ax, ay, amax):
    return clamp(ax, -amax, amax), clamp(ay, -amax, amax)

def norm2(x, y):
    return sqrt(x * x + y * y)

def clamp_speed(vx, vy, vmax):
    mag = norm2(vx, vy)
    if mag > vmax and mag > 1e-9:
        s = vmax / mag
        return vx * s, vy * s
    return vx, vy

def get_offset(name):
    if name == "cf1":
        return (0.0, 0.0)
    if name == "cf2":
        return (+V_SIDE, -V_BACK)
    if name == "cf3":
        return (-V_SIDE, -V_BACK)
    return (0.0, 0.0)

def get_numeric_id(name):
    if name == "cf1":
        return 1
    if name == "cf2":
        return 2
    if name == "cf3":
        return 3
    return 0

def desired_goal_for(name):
    ox, oy = get_offset(name)
    return LEADER_GOAL_X + ox, LEADER_GOAL_Y + oy

def safe_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default

# ===============================
# WORLD RX
# ===============================

def receive_world_state(receiver, cached):
    while receiver.getQueueLength() > 0:
        raw = receiver.getString()
        try:
            cached = json.loads(raw)
        except Exception:
            pass
        receiver.nextPacket()
    return cached

def get_other_drone_states(world_state, self_name):
    result = []
    drones = world_state.get("drones", {})
    for name, st in drones.items():
        if name == self_name:
            continue
        result.append((name, st["x"], st["y"], st.get("vx", 0.0), st.get("vy", 0.0)))
    return result

def get_obstacles(world_state):
    return world_state.get("obstacles", [])

# ===============================
# SMOOTH BYPASS LEADER REFERENCE
# ===============================

def leader_base_y(t):
    y = LEADER_INIT_Y + V_TRAJ * t
    if y > LEADER_GOAL_Y:
        y = LEADER_GOAL_Y
    return y

def leader_path(t, obstacles):
    """
    Dynamic smooth-bypass leader path with end-of-mission recentering.
    Avoids obstacles early, then smoothly returns to x=0 before the goal.
    """
    y = leader_base_y(t)
    x = LEADER_INIT_X

    total_shift = 0.0

    for obs in obstacles:
        ox = obs["x"]
        oy = obs["y"]
        r = obs["r"]

        dy = y - oy

        # Turn on smoothly as we pass the obstacle in y
        y_gate = 0.5 * (1.0 + tanh(dy / BYPASS_WIDTH))

        lateral_dist = abs(ox - LEADER_INIT_X)
        lateral_weight = 1.0 / (1.0 + 0.35 * lateral_dist)

        sign = -1.0 if ox > 0.2 else (1.0 if ox < -0.2 else 1.0)
        mag = BYPASS_OFFSET * lateral_weight * (1.0 + 0.25 * r)

        total_shift += sign * mag * y_gate

    total_shift = clamp(total_shift, -BYPASS_MAX_SHIFT, BYPASS_MAX_SHIFT)

    # -------------------------------
    # NEW: recenter as we approach goal
    # fade shift from full -> 0 over last ~20 m
    # -------------------------------
    recenter_start_y = 15.0
    recenter_end_y = LEADER_GOAL_Y

    if y >= recenter_start_y:
        alpha = (y - recenter_start_y) / max(recenter_end_y - recenter_start_y, 1e-6)
        alpha = clamp(alpha, 0.0, 1.0)
        total_shift *= (1.0 - alpha)

    x += total_shift
    return x, y

# ===============================
# LOG MERGING
# ===============================

HEADER = [
    "time", "drone_id", "state",
    "pos_x", "pos_y",
    "vel_x", "vel_y",
    "cmd_vx", "cmd_vy",
    "formation_error",
    "dist_to_goal",
    "Fx_net", "Fy_net",
    "Fx_attr", "Fy_attr",
    "Fx_avoid", "Fy_avoid"
]

def merge_logs(base_dir):
    temp_files = [
        os.path.join(base_dir, "cf1_temp_log.csv"),
        os.path.join(base_dir, "cf2_temp_log.csv"),
        os.path.join(base_dir, "cf3_temp_log.csv"),
    ]

    rows = []
    for path in temp_files:
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    rows.append({
                        "time": safe_float(row.get("time", 0.0)),
                        "drone_id": int(row.get("drone_id", 0)),
                        "state": row.get("state", "MPC"),
                        "pos_x": safe_float(row.get("pos_x", 0.0)),
                        "pos_y": safe_float(row.get("pos_y", 0.0)),
                        "vel_x": safe_float(row.get("vel_x", 0.0)),
                        "vel_y": safe_float(row.get("vel_y", 0.0)),
                        "cmd_vx": safe_float(row.get("cmd_vx", 0.0)),
                        "cmd_vy": safe_float(row.get("cmd_vy", 0.0)),
                        "formation_error": safe_float(row.get("formation_error", 0.0)),
                        "dist_to_goal": safe_float(row.get("dist_to_goal", 0.0)),
                        "Fx_net": safe_float(row.get("Fx_net", 0.0)),
                        "Fy_net": safe_float(row.get("Fy_net", 0.0)),
                        "Fx_attr": safe_float(row.get("Fx_attr", 0.0)),
                        "Fy_attr": safe_float(row.get("Fy_attr", 0.0)),
                        "Fx_avoid": safe_float(row.get("Fx_avoid", 0.0)),
                        "Fy_avoid": safe_float(row.get("Fy_avoid", 0.0)),
                    })
        except Exception:
            pass

    rows.sort(key=lambda r: (r["time"], r["drone_id"]))

    merged_path = os.path.join(base_dir, MERGED_LOG_NAME)
    with open(merged_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for r in rows:
            writer.writerow([
                round(r["time"], 4),
                r["drone_id"],
                r["state"],
                round(r["pos_x"], 4),
                round(r["pos_y"], 4),
                round(r["vel_x"], 4),
                round(r["vel_y"], 4),
                round(r["cmd_vx"], 4),
                round(r["cmd_vy"], 4),
                round(r["formation_error"], 4),
                round(r["dist_to_goal"], 4),
                round(r["Fx_net"], 4),
                round(r["Fy_net"], 4),
                round(r["Fx_attr"], 4),
                round(r["Fy_attr"], 4),
                round(r["Fx_avoid"], 4),
                round(r["Fy_avoid"], 4),
            ])

# ===============================
# MPC CORE
# ===============================

def rollout_cost_and_grad(x0, ref_pos, ref_vel, dt, U, obstacles, other_drones):
    N = len(ref_pos)
    x, y, vx, vy = x0
    xs = [(x, y, vx, vy)]
    us = []
    J = 0.0

    for k in range(N):
        ax = U[2 * k]
        ay = U[2 * k + 1]
        us.append((ax, ay))

        x1  = x + vx * dt
        y1  = y + vy * dt
        vx1 = vx + ax * dt
        vy1 = vy + ay * dt

        xr, yr = ref_pos[k]
        vxr, vyr = ref_vel[k]

        ex  = x1 - xr
        ey  = y1 - yr
        evx = vx1 - vxr
        evy = vy1 - vyr

        J += Q_POS * (ex * ex + ey * ey)
        J += Q_VEL * (evx * evx + evy * evy)
        J += R_U   * (ax * ax + ay * ay)

        # Dynamic obstacle barrier
        for obs in obstacles:
            ox = obs["x"]
            oy = obs["y"]
            r = obs["r"]

            dx = x1 - ox
            dy = y1 - oy
            d2 = dx * dx + dy * dy

            if d2 < (OBS_ACTIVE_MULT * r) ** 2:
                denom = max(d2 - r * r + EPS_OBS, 1e-6)
                J += W_OBS / denom

        # Inter-drone barrier
        for (_, ox, oy, ovx, ovy) in other_drones:
            opx = ox + ovx * (k + 1) * dt
            opy = oy + ovy * (k + 1) * dt
            dx = x1 - opx
            dy = y1 - opy
            d2 = dx * dx + dy * dy
            r = SAFE_DRONE_RADIUS

            if d2 < (OBS_ACTIVE_MULT * r) ** 2:
                denom = max(d2 - r * r + EPS_OBS, 1e-6)
                J += W_DRONE / denom

        x, y, vx, vy = x1, y1, vx1, vy1
        xs.append((x, y, vx, vy))

    grad = [0.0] * (2 * N)
    lam_x = lam_y = lam_vx = lam_vy = 0.0

    for k in reversed(range(N)):
        x1, y1, vx1, vy1 = xs[k + 1]
        xr, yr = ref_pos[k]
        vxr, vyr = ref_vel[k]
        ax, ay = us[k]

        ex  = x1 - xr
        ey  = y1 - yr
        evx = vx1 - vxr
        evy = vy1 - vyr

        dL_dx  = 2 * Q_POS * ex
        dL_dy  = 2 * Q_POS * ey
        dL_dvx = 2 * Q_VEL * evx
        dL_dvy = 2 * Q_VEL * evy

        for obs in obstacles:
            ox = obs["x"]
            oy = obs["y"]
            r = obs["r"]

            dx = x1 - ox
            dy = y1 - oy
            d2 = dx * dx + dy * dy

            if d2 < (OBS_ACTIVE_MULT * r) ** 2:
                denom = max(d2 - r * r + EPS_OBS, 1e-6)
                common = -(W_OBS / (denom * denom)) * 2.0
                dL_dx += common * dx
                dL_dy += common * dy

        for (_, ox, oy, ovx, ovy) in other_drones:
            opx = ox + ovx * (k + 1) * dt
            opy = oy + ovy * (k + 1) * dt
            dx = x1 - opx
            dy = y1 - opy
            d2 = dx * dx + dy * dy
            r = SAFE_DRONE_RADIUS

            if d2 < (OBS_ACTIVE_MULT * r) ** 2:
                denom = max(d2 - r * r + EPS_OBS, 1e-6)
                common = -(W_DRONE / (denom * denom)) * 2.0
                dL_dx += common * dx
                dL_dy += common * dy

        total_lx  = dL_dx + lam_x
        total_ly  = dL_dy + lam_y
        total_lvx = dL_dvx + lam_vx
        total_lvy = dL_dvy + lam_vy

        grad[2 * k]     = 2 * R_U * ax + total_lvx * dt
        grad[2 * k + 1] = 2 * R_U * ay + total_lvy * dt

        lam_x  = total_lx
        lam_y  = total_ly
        lam_vx = total_lx * dt + total_lvx
        lam_vy = total_ly * dt + total_lvy

    return J, grad

def mpc_solve(x0, ref_pos, ref_vel, dt, U, obstacles, other_drones):
    for _ in range(GD_ITERS):
        _, g = rollout_cost_and_grad(x0, ref_pos, ref_vel, dt, U, obstacles, other_drones)
        for i in range(0, len(U), 2):
            ax = U[i]     - GD_ALPHA * g[i]
            ay = U[i + 1] - GD_ALPHA * g[i + 1]
            ax, ay = clamp2(ax, ay, A_MAX)
            U[i] = ax
            U[i + 1] = ay
    return U, (U[0], U[1])

# ===============================
# MAIN
# ===============================

if __name__ == "__main__":
    robot = Robot()
    timestep = int(robot.getBasicTimeStep())
    name = robot.getName().strip().lower()
    drone_id_num = get_numeric_id(name)

    m1 = robot.getDevice("m1_motor")
    m2 = robot.getDevice("m2_motor")
    m3 = robot.getDevice("m3_motor")
    m4 = robot.getDevice("m4_motor")

    for m in (m1, m2, m3, m4):
        m.setPosition(float("inf"))
        m.setVelocity(0)

    imu = robot.getDevice("inertial_unit")
    imu.enable(timestep)

    gps = robot.getDevice("gps")
    gps.enable(timestep)

    gyro = robot.getDevice("gyro")
    gyro.enable(timestep)

    receiver = robot.getDevice("rx_world")
    receiver.enable(timestep)
    receiver.setChannel(WORLD_CHANNEL)

    PID = pid_velocity_fixed_height_controller()
    off_x, off_y = get_offset(name)

    past_x = 0.0
    past_y = 0.0
    past_t = 0.0
    first = True
    arrived = False

    U_warm = [0.0] * (2 * N_HORIZON)
    world_state = {"obstacles": [], "drones": {}}

    here = os.path.dirname(os.path.abspath(__file__))
    temp_log_path = os.path.join(here, f"{name}_temp_log.csv")

    temp_log = open(temp_log_path, "w", newline="")
    temp_writer = csv.writer(temp_log)
    temp_writer.writerow(HEADER)

    merge_counter = 0

    try:
        while robot.step(timestep) != -1:
            t = robot.getTime()

            world_state = receive_world_state(receiver, world_state)
            obstacles = get_obstacles(world_state)
            other_drones = get_other_drone_states(world_state, name)

            x, y, z = gps.getValues()
            roll, pitch, yaw = imu.getRollPitchYaw()
            yaw_rate = gyro.getValues()[2]

            if first:
                past_x, past_y, past_t = x, y, t
                first = False
                continue

            dt = max(t - past_t, 1e-2)
            vx = (x - past_x) / dt
            vy = (y - past_y) / dt

            goal_x, goal_y = desired_goal_for(name)
            dist_goal = sqrt((goal_x - x) ** 2 + (goal_y - y) ** 2)
            if dist_goal < GOAL_HOLD_RADIUS:
                arrived = True

            # Dynamic smooth-bypass leader reference
            leader_x, leader_y = leader_path(t, obstacles)
            target_x = leader_x + off_x
            target_y = leader_y + off_y
            formation_error = sqrt((target_x - x) ** 2 + (target_y - y) ** 2)

            if arrived:
                ax0 = 0.0
                ay0 = 0.0
                cmd_vx = 0.0
                cmd_vy = 0.0
                forward_cmd = 0.0
                sideways_cmd = 0.0
                state_str = "HOLD"

                fx_attr = 0.0
                fy_attr = 0.0
                fx_avoid = 0.0
                fy_avoid = 0.0
            else:
                ref_pos = []
                ref_vel = []

                for k in range(1, N_HORIZON + 1):
                    tk = t + k * dt
                    lx, ly = leader_path(tk, obstacles)
                    ref_pos.append((lx + off_x, ly + off_y))

                    if ly >= LEADER_GOAL_Y:
                        ref_vel.append((0.0, 0.0))
                    else:
                        # estimate leader x velocity from smooth path difference
                        lx_prev, _ = leader_path(max(tk - dt, 0.0), obstacles)
                        vx_ref = (lx - lx_prev) / max(dt, 1e-3)
                        ref_vel.append((vx_ref, V_TRAJ))

                x0 = [x, y, vx, vy]
                U_warm = U_warm[2:] + [0.0, 0.0]
                U_warm, (ax0, ay0) = mpc_solve(
                    x0, ref_pos, ref_vel, dt, U_warm, obstacles, other_drones
                )

                cmd_vx = vx + ax0 * dt
                cmd_vy = vy + ay0 * dt
                cmd_vx, cmd_vy = clamp_speed(cmd_vx, cmd_vy, V_MAX)

                cy = cos(yaw)
                sy = sin(yaw)
                forward_cmd  =  cy * cmd_vx + sy * cmd_vy
                sideways_cmd = -sy * cmd_vx + cy * cmd_vy
                state_str = "MPC"

                # Approximate analyser-friendly decomposition:
                # attraction ~= tracking pull toward current target
                fx_attr = target_x - x
                fy_attr = target_y - y

                # avoidance ~= net accel minus attraction proxy
                fx_avoid = ax0 - 0.15 * fx_attr
                fy_avoid = ay0 - 0.15 * fy_attr

            vxb = vx * cos(yaw) + vy * sin(yaw)
            vyb = -vx * sin(yaw) + vy * cos(yaw)

            motors = PID.pid(
                dt,
                forward_cmd, sideways_cmd,
                0.0, FLYING_ALTITUDE,
                roll, pitch, yaw_rate, z,
                vxb, vyb
            )

            m1.setVelocity(-motors[0])
            m2.setVelocity( motors[1])
            m3.setVelocity(-motors[2])
            m4.setVelocity( motors[3])

            temp_writer.writerow([
                round(t, 4),
                drone_id_num,
                state_str,
                round(x, 4),
                round(y, 4),
                round(vx, 4),
                round(vy, 4),
                round(cmd_vx, 4),
                round(cmd_vy, 4),
                round(formation_error, 4),
                round(dist_goal, 4),
                round(ax0, 4),
                round(ay0, 4),
                round(fx_attr, 4),
                round(fy_attr, 4),
                round(fx_avoid, 4),
                round(fy_avoid, 4)
            ])
            temp_log.flush()

            if drone_id_num == 1:
                merge_counter += 1
                if merge_counter % 20 == 0:
                    merge_logs(here)

            past_x, past_y, past_t = x, y, t

    finally:
        temp_log.close()
        if drone_id_num == 1:
            merge_logs(here)