# -*- coding: utf-8 -*-
# MPC V-formation + obstacle avoidance
# Smooth S-curve bypass + CSV logging
# Leader starts at (0, -20) and moves along +Y

from controller import Robot
from math import cos, sin, sqrt, tanh
from pid_controller import pid_velocity_fixed_height_controller
import csv
import os

# ===============================
# PARAMETERS
# ===============================

FLYING_ALTITUDE = 1.0

V_BACK = 0.6
V_SIDE = 0.5

V_TRAJ = 0.6

N_HORIZON = 10
A_MAX = 1.2
V_MAX = 0.8

Q_POS = 20.0
Q_VEL = 4.0
R_U   = 0.15

GD_ITERS = 20
GD_ALPHA = 0.08

OBSTACLES = [
    (0.0, 0.0, 3.00),
    (0.0, 20.0, 3.00)
]

W_OBS = 6.0
EPS_OBS = 0.05
OBS_ACTIVE_MULT = 6.0

LEADER_INIT_X = 0.0
LEADER_INIT_Y = -20.0

# Smooth bypass parameters
BYPASS_OFFSET = 3.0
BYPASS_WIDTH  = 6.0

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
        return (+V_SIDE, -V_BACK)
    if name == "cf3":
        return (-V_SIDE, -V_BACK)
    return (0.0, 0.0)

# ===============================
# Smooth Leader Path
# ===============================

def leader_path(t):
    y = LEADER_INIT_Y + V_TRAJ * t
    x = LEADER_INIT_X

    for (ox, oy, r) in OBSTACLES:
        dy = y - oy
        shift = BYPASS_OFFSET * 0.5 * (1 + tanh(dy / BYPASS_WIDTH))
        x += shift

    return x, y

# ===============================
# MPC CORE
# ===============================

def rollout_cost_and_grad(x0, ref_pos, ref_vel, dt, U):

    N = len(ref_pos)
    x, y, vx, vy = x0
    xs = [(x, y, vx, vy)]
    us = []
    J = 0.0

    for k in range(N):
        ax = U[2*k]
        ay = U[2*k+1]
        us.append((ax, ay))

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

        J += Q_POS*(ex*ex + ey*ey)
        J += Q_VEL*(evx*evx + evy*evy)
        J += R_U*(ax*ax + ay*ay)

        for (ox, oy, r) in OBSTACLES:
            dx = x1 - ox
            dy = y1 - oy
            d2 = dx*dx + dy*dy
            if d2 < (OBS_ACTIVE_MULT*r)**2:
                denom = max(d2 - r*r + EPS_OBS, 1e-6)
                J += W_OBS / denom

        x, y, vx, vy = x1, y1, vx1, vy1
        xs.append((x, y, vx, vy))

    grad = [0.0]*(2*N)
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

        dL_dx  = 2*Q_POS*ex
        dL_dy  = 2*Q_POS*ey
        dL_dvx = 2*Q_VEL*evx
        dL_dvy = 2*Q_VEL*evy

        for (ox, oy, r) in OBSTACLES:
            dx = x1 - ox
            dy = y1 - oy
            d2 = dx*dx + dy*dy
            if d2 < (OBS_ACTIVE_MULT*r)**2:
                denom = max(d2 - r*r + EPS_OBS, 1e-6)
                common = -(W_OBS/(denom*denom))*2
                dL_dx += common*dx
                dL_dy += common*dy

        total_lx  = dL_dx + lam_x
        total_ly  = dL_dy + lam_y
        total_lvx = dL_dvx + lam_vx
        total_lvy = dL_dvy + lam_vy

        grad[2*k]   = 2*R_U*ax + total_lvx*dt
        grad[2*k+1] = 2*R_U*ay + total_lvy*dt

        lam_x  = total_lx
        lam_y  = total_ly
        lam_vx = total_lx*dt + total_lvx
        lam_vy = total_ly*dt + total_lvy

    return J, grad

def mpc_solve(x0, ref_pos, ref_vel, dt, U):
    for _ in range(GD_ITERS):
        _, g = rollout_cost_and_grad(x0, ref_pos, ref_vel, dt, U)
        for i in range(0, len(U), 2):
            ax = U[i]   - GD_ALPHA*g[i]
            ay = U[i+1] - GD_ALPHA*g[i+1]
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

    m1 = robot.getDevice("m1_motor")
    m2 = robot.getDevice("m2_motor")
    m3 = robot.getDevice("m3_motor")
    m4 = robot.getDevice("m4_motor")

    for m in (m1,m2,m3,m4):
        m.setPosition(float("inf"))
        m.setVelocity(0)

    imu = robot.getDevice("inertial_unit")
    imu.enable(timestep)
    gps = robot.getDevice("gps")
    gps.enable(timestep)
    gyro = robot.getDevice("gyro")
    gyro.enable(timestep)

    PID = pid_velocity_fixed_height_controller()
    off_x, off_y = get_offset(name)

    past_x = past_y = past_t = 0.0
    first = True
    U_warm = [0.0]*(2*N_HORIZON)

    # ===============================
    # CSV LOGGING
    # ===============================

    here = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(here, f"{name}_log.csv")

    log_file = open(csv_path, "w", newline="")
    writer = csv.writer(log_file)
    writer.writerow([
        "time","name",
        "x","y","z",
        "vx","vy","yaw",
        "leader_x","leader_y",
        "target_x","target_y",
        "error",
        "forward_cmd","sideways_cmd"
    ])

    try:
        while robot.step(timestep) != -1:

            t = robot.getTime()
            dt = max(t - past_t, 0.01)

            x,y,z = gps.getValues()
            roll,pitch,yaw = imu.getRollPitchYaw()
            yaw_rate = gyro.getValues()[2]

            if first:
                past_x,past_y,past_t = x,y,t
                first=False
                continue

            vx = (x-past_x)/dt
            vy = (y-past_y)/dt

            leader_x, leader_y = leader_path(t)

            target_x = leader_x + off_x
            target_y = leader_y + off_y

            ref_pos=[]
            ref_vel=[]

            for k in range(1,N_HORIZON+1):
                tk = t + k*dt
                lx, ly = leader_path(tk)
                ref_pos.append((lx+off_x, ly+off_y))
                ref_vel.append((0.0, V_TRAJ))

            x0=[x,y,vx,vy]
            U_warm = U_warm[2:] + [0.0,0.0]
            U_warm,(ax0,ay0)=mpc_solve(x0,ref_pos,ref_vel,dt,U_warm)

            vcmd_x = vx + ax0*dt
            vcmd_y = vy + ay0*dt

            mag = norm2(vcmd_x,vcmd_y)
            if mag>V_MAX:
                s=V_MAX/mag
                vcmd_x*=s
                vcmd_y*=s

            cy = cos(yaw)
            sy = sin(yaw)

            forward_cmd  = cy*vcmd_x + sy*vcmd_y
            sideways_cmd = -sy*vcmd_x + cy*vcmd_y

            vxb = vx*cy + vy*sy
            vyb = -vx*sy + vy*cy

            error = sqrt((target_x-x)**2 + (target_y-y)**2)

            motors = PID.pid(dt,forward_cmd,sideways_cmd,
                             0.0,FLYING_ALTITUDE,
                             roll,pitch,yaw_rate,z,
                             vxb,vyb)

            m1.setVelocity(-motors[0])
            m2.setVelocity(motors[1])
            m3.setVelocity(-motors[2])
            m4.setVelocity(motors[3])

            writer.writerow([
                t,name,
                x,y,z,
                vx,vy,yaw,
                leader_x,leader_y,
                target_x,target_y,
                error,
                forward_cmd,sideways_cmd
            ])

            past_x,past_y,past_t = x,y,t

    finally:
        log_file.close()
