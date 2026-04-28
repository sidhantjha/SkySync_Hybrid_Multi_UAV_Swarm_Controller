# -*- coding: utf-8 -*-
# MPC V-formation + obstacle avoidance (NO communication)
# Per-drone CSV logging enabled.
# Straight-line leader trajectory in +X so swarm passes through obstacle region.

from controller import Robot
from math import cos, sin, sqrt
from pid_controller import pid_velocity_fixed_height_controller
import csv
import os

# ===============================
# PARAMETERS
# ===============================

FLYING_ALTITUDE = 1.0

# V formation offsets (relative to leader)
V_BACK = 0.6
V_SIDE = 0.5

# Straight trajectory velocity (leader)
V_TRAJ = 0.5   # m/s forward (+X)

# MPC horizon and limits
N_HORIZON = 10
A_MAX = 1.0
V_MAX = 0.6

# MPC weights
Q_POS = 15.0
Q_VEL = 3.0
R_U   = 0.12

# Gradient descent solver
GD_ITERS = 20
GD_ALPHA = 0.08

# Obstacles (match your .wbt placements)
# Each tuple: (ox, oy, radius)
OBSTACLES = [
    (1.2, 0.0, 0.35),
    (1.6, 0.5, 0.35),
    (8.49,-0.05,0.75),
    (5.14,-0.05,0.75)
]

# Soft barrier obstacle cost settings
W_OBS = 0.6
EPS_OBS = 0.05
OBS_ACTIVE_MULT = 2.5

# Convergence threshold for offline metrics (same as before)
CONVERGENCE_THRESHOLD = 0.1

# ===============================
# UTIL
# ===============================

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def clamp2(ax, ay, amax):
    return (clamp(ax, -amax, amax), clamp(ay, -amax, amax))

def norm2(x, y):
    return sqrt(x*x + y*y)

def get_offset(name):
    if name == "cf1":
        return (0.0, 0.0)
    if name == "cf2":
        return (-V_BACK, +V_SIDE)
    if name == "cf3":
        return (-V_BACK, -V_SIDE)
    return (0.0, 0.0)

# ===============================
# MPC CORE
# ===============================

def rollout_cost_and_grad(x0, ref_pos, ref_vel, dt, U):
    """
    x0 = [x, y, vx, vy]
    U  = [ax0, ay0, ax1, ay1, ...] length 2*N
    """
    N = len(ref_pos)
    x, y, vx, vy = x0
    xs = [(x, y, vx, vy)]
    us = []

    J = 0.0

    # Forward rollout (for cost)
    for k in range(N):
        ax = U[2*k]
        ay = U[2*k+1]
        us.append((ax, ay))

        # discrete-time double integrator-ish model
        x1  = x + vx*dt
        y1  = y + vy*dt
        vx1 = vx + ax*dt
        vy1 = vy + ay*dt

        xr, yr = ref_pos[k]
        vxr, vyr = ref_vel[k]

        ex  = x1 - xr
        ey  = y1 - yr
        evx = vx1 - vxr
        evy = vy1 - vyr

        # tracking + smoothness
        J += Q_POS * (ex*ex + ey*ey)
        J += Q_VEL * (evx*evx + evy*evy)
        J += R_U   * (ax*ax + ay*ay)

        # obstacle soft-barrier
        for (ox, oy, r) in OBSTACLES:
            dx = x1 - ox
            dy = y1 - oy
            d2 = dx*dx + dy*dy
            if d2 < (OBS_ACTIVE_MULT*r)**2:
                denom = (d2 - r*r + EPS_OBS)
                # avoid division by ~0
                if denom < 1e-6:
                    denom = 1e-6
                J += W_OBS / denom

        x, y, vx, vy = x1, y1, vx1, vy1
        xs.append((x, y, vx, vy))

    # Backward pass (adjoints for grad)
    grad = [0.0] * (2*N)
    lam_x = lam_y = lam_vx = lam_vy = 0.0

    for k in reversed(range(N)):
        x1, y1, vx1, vy1 = xs[k+1]
        xr, yr = ref_pos[k]
        vxr, vyr = ref_vel[k]
        ax, ay = us[k]

        ex  = x1 - xr
        ey  = y1 - yr
        evx = vx1 - vxr
        evy = vy1 - vyr

        dL_dx  = 2.0 * Q_POS * ex
        dL_dy  = 2.0 * Q_POS * ey
        dL_dvx = 2.0 * Q_VEL * evx
        dL_dvy = 2.0 * Q_VEL * evy

        # obstacle derivative
        for (ox, oy, r) in OBSTACLES:
            dx = x1 - ox
            dy = y1 - oy
            d2 = dx*dx + dy*dy
            if d2 < (OBS_ACTIVE_MULT*r)**2:
                denom = (d2 - r*r + EPS_OBS)
                if denom < 1e-6:
                    denom = 1e-6
                common = -(W_OBS / (denom*denom)) * 2.0
                dL_dx += common * dx
                dL_dy += common * dy

        total_lx  = dL_dx  + lam_x
        total_ly  = dL_dy  + lam_y
        total_lvx = dL_dvx + lam_vx
        total_lvy = dL_dvy + lam_vy

        # u enters vx,vy dynamics
        grad[2*k]   = 2.0*R_U*ax + total_lvx*dt
        grad[2*k+1] = 2.0*R_U*ay + total_lvy*dt

        # propagate adjoint backwards through x_{k+1}=x_k+vx_k dt, vx_{k+1}=vx_k+ax dt
        lam_x  = total_lx
        lam_y  = total_ly
        lam_vx = total_lx*dt + total_lvx
        lam_vy = total_ly*dt + total_lvy

    return J, grad

def mpc_solve(x0, ref_pos, ref_vel, dt, U):
    """Gradient descent solve for U; returns (U, (ax0, ay0))."""
    for _ in range(GD_ITERS):
        _, g = rollout_cost_and_grad(x0, ref_pos, ref_vel, dt, U)
        for i in range(0, len(U), 2):
            ax = U[i]   - GD_ALPHA * g[i]
            ay = U[i+1] - GD_ALPHA * g[i+1]
            ax, ay = clamp2(ax, ay, A_MAX)
            U[i] = ax
            U[i+1] = ay
    return U, (U[0], U[1])

# ===============================
# MAIN
# ===============================

if __name__ == "__main__":

    robot = Robot()
    timestep = int(robot.getBasicTimeStep())
    name = robot.getName().strip().lower()

    # Motors
    m1 = robot.getDevice("m1_motor")
    m2 = robot.getDevice("m2_motor")
    m3 = robot.getDevice("m3_motor")
    m4 = robot.getDevice("m4_motor")
    for m in (m1, m2, m3, m4):
        m.setPosition(float("inf"))
        m.setVelocity(0)

    # Sensors
    imu = robot.getDevice("inertial_unit")
    imu.enable(timestep)
    gps = robot.getDevice("gps")
    gps.enable(timestep)
    gyro = robot.getDevice("gyro")
    gyro.enable(timestep)

    PID = pid_velocity_fixed_height_controller()

    # Formation offsets
    off_x, off_y = get_offset(name)

    # State history
    past_x = 0.0
    past_y = 0.0
    past_t = 0.0
    first = True

    # Warm start controls
    U_warm = [0.0] * (2 * N_HORIZON)

    # ===============================
    # PER-DRONE LOGGING (same style as before)
    # ===============================
    here = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(here, f"{name}_log.csv")

    log_file = open(csv_path, "w", newline="")
    writer = csv.writer(log_file)
    writer.writerow([
        "time",
        "name",
        "x", "y", "z",
        "vx", "vy",
        "yaw",
        "leader_x", "leader_y",
        "target_x", "target_y",
        "error",
        "forward_cmd", "sideways_cmd"
    ])

    # Let sensors settle
    while robot.step(timestep) != -1:
        if robot.getTime() > 0.5:
            break

    try:
        while robot.step(timestep) != -1:
            t = robot.getTime()
            dt = t - past_t
            if dt <= 0:
                dt = 0.01

            # Read sensors
            x, y, z = gps.getValues()
            roll, pitch, yaw = imu.getRollPitchYaw()
            yaw_rate = gyro.getValues()[2]

            if first:
                past_x = x
                past_y = y
                past_t = t
                first = False
                continue

            vx = (x - past_x) / dt
            vy = (y - past_y) / dt

            # Leader reference (straight line in +X)
            leader_x = V_TRAJ * t
            leader_y = 0.0

            # Target position for THIS agent
            target_x = leader_x + off_x
            target_y = leader_y + off_y

            # Build horizon references
            ref_pos = []
            ref_vel = []
            for k in range(1, N_HORIZON + 1):
                tk = t + k * dt
                lx = V_TRAJ * tk
                ly = 0.0
                tx = lx + off_x
                ty = ly + off_y
                ref_pos.append((tx, ty))
                ref_vel.append((V_TRAJ, 0.0))

            # MPC solve
            x0 = [x, y, vx, vy]
            U_warm = U_warm[2:] + [0.0, 0.0]  # shift warm start
            U_warm, (ax0, ay0) = mpc_solve(x0, ref_pos, ref_vel, dt, U_warm)

            # Convert accel -> velocity command
            vcmd_x = vx + ax0 * dt
            vcmd_y = vy + ay0 * dt

            mag = norm2(vcmd_x, vcmd_y)
            if mag > V_MAX:
                s = V_MAX / mag
                vcmd_x *= s
                vcmd_y *= s

            # Convert WORLD vcmd to BODY forward/sideways
            cy = cos(yaw)
            sy = sin(yaw)
            forward_cmd  = cy * vcmd_x + sy * vcmd_y
            sideways_cmd = -sy * vcmd_x + cy * vcmd_y

            # Current BODY velocities for PID
            vxb = vx * cy + vy * sy
            vyb = -vx * sy + vy * cy

            # error to target (for logs)
            err_x = target_x - x
            err_y = target_y - y
            error = sqrt(err_x*err_x + err_y*err_y)

            # Inner PID
            motors = PID.pid(
                dt,
                forward_cmd,
                sideways_cmd,
                0.0,               # yaw desired
                FLYING_ALTITUDE,   # height desired
                roll,
                pitch,
                yaw_rate,
                z,
                vxb,
                vyb
            )

            m1.setVelocity(-motors[0])
            m2.setVelocity(motors[1])
            m3.setVelocity(-motors[2])
            m4.setVelocity(motors[3])

            # Log row
            writer.writerow([
                t,
                name,
                x, y, z,
                vx, vy,
                yaw,
                leader_x, leader_y,
                target_x, target_y,
                error,
                forward_cmd, sideways_cmd
            ])

            # update history
            past_x = x
            past_y = y
            past_t = t

    finally:
        log_file.close()
