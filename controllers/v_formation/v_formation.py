# -*- coding: utf-8 -*-
#
# V-formation controller for 3 Crazyflies in Webots (Bitcraze PID-based).
# Assign THIS SAME controller to cf1, cf2, cf3.
#
# Key change vs your previous version:
# - EVERY drone writes its own CSV: cf1_log.csv, cf2_log.csv, cf3_log.csv
# - No fake "collision" counting inside the controller (collision needs multi-drone distances offline)
# - Logs everything needed for proper offline metrics:
#   time, x, y, z, vx, vy, leader_x, leader_y, target_x, target_y, error, forward_cmd, sideways_cmd, yaw

from controller import Robot
from math import cos, sin, sqrt
from pid_controller import pid_velocity_fixed_height_controller
import csv
import os

# ===============================
# PARAMETERS
# ===============================

FLYING_ALTITUDE = 1.0
V_BACK = 0.6
V_SIDE = 0.5

# Outer-loop gains: position error -> velocity command
K_POS = 0.6
MAX_VEL = 0.35

# Leader trajectory
R = 0.8
W = 0.12

# Convergence threshold (offline script can use this too)
CONVERGENCE_THRESHOLD = 0.1

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def get_offset(name):
    if name == "cf1":
        return (0.0, 0.0)
    if name == "cf2":
        return (-V_BACK, +V_SIDE)
    if name == "cf3":
        return (-V_BACK, -V_SIDE)
    # default follower
    return (-V_BACK, -V_SIDE)

# ===============================
# MAIN
# ===============================

if __name__ == '__main__':

    robot = Robot()
    timestep = int(robot.getBasicTimeStep())
    name = robot.getName().strip().lower()

    # Optional: slight per-drone tuning (keep identical for now, but here if you want)
    # Example:
    # if name == "cf2":
    #     K_POS = 0.65
    # elif name == "cf3":
    #     K_POS = 0.55

    # Motors
    m1 = robot.getDevice("m1_motor")
    m2 = robot.getDevice("m2_motor")
    m3 = robot.getDevice("m3_motor")
    m4 = robot.getDevice("m4_motor")

    for m in (m1, m2, m3, m4):
        m.setPosition(float('inf'))
        m.setVelocity(0)

    # Sensors
    imu = robot.getDevice("inertial_unit")
    imu.enable(timestep)

    gps = robot.getDevice("gps")
    gps.enable(timestep)

    gyro = robot.getDevice("gyro")
    gyro.enable(timestep)

    # PID controller (Bitcraze stable inner-loop)
    PID = pid_velocity_fixed_height_controller()

    # formation role
    off_x, off_y = get_offset(name)

    # State history
    past_x = 0.0
    past_y = 0.0
    past_time = 0.0
    first_time = True

    # ===============================
    # PER-DRONE LOGGING
    # ===============================

    # Write logs into the controller folder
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

    # Wait a moment for sensor stabilization
    while robot.step(timestep) != -1:
        if robot.getTime() > 0.5:
            break

    try:
        while robot.step(timestep) != -1:

            current_time = robot.getTime()
            dt = current_time - past_time
            if dt <= 0:
                dt = 0.001

            if first_time:
                past_x = gps.getValues()[0]
                past_y = gps.getValues()[1]
                past_time = current_time
                first_time = False
                continue

            # ===== Read sensors =====
            roll, pitch, yaw = imu.getRollPitchYaw()
            yaw_rate = gyro.getValues()[2]  # not directly used here, but PID needs it
            x, y, z = gps.getValues()

            vx_global = (x - past_x) / dt
            vy_global = (y - past_y) / dt

            cos_yaw = cos(yaw)
            sin_yaw = sin(yaw)

            # Body fixed velocities (same as Bitcraze example)
            v_x = vx_global * cos_yaw + vy_global * sin_yaw
            v_y = -vx_global * sin_yaw + vy_global * cos_yaw

            # ===== Leader trajectory (WORLD) =====
            leader_x = R * cos(W * current_time)
            leader_y = R * sin(W * current_time)

            # ===== My target position (WORLD) =====
            target_x = leader_x + off_x
            target_y = leader_y + off_y

            # ===== Outer-loop: position error -> desired WORLD velocity =====
            err_x = target_x - x
            err_y = target_y - y
            error = sqrt(err_x**2 + err_y**2)

            v_des_world_x = clamp(K_POS * err_x, -MAX_VEL, MAX_VEL)
            v_des_world_y = clamp(K_POS * err_y, -MAX_VEL, MAX_VEL)

            # Convert desired WORLD velocity into BODY commands expected by PID (forward/sideways)
            forward_cmd  =  cos_yaw * v_des_world_x + sin_yaw * v_des_world_y
            sideways_cmd = -sin_yaw * v_des_world_x + cos_yaw * v_des_world_y

            # Keep yaw stable
            yaw_desired = 0.0
            height_desired = FLYING_ALTITUDE

            # ===== Call the proven PID controller =====
            motor_power = PID.pid(
                dt,
                forward_cmd,
                sideways_cmd,
                yaw_desired,
                height_desired,
                roll,
                pitch,
                yaw_rate,
                z,
                v_x,
                v_y
            )

            # Apply motor speeds (same sign pattern)
            m1.setVelocity(-motor_power[0])
            m2.setVelocity(motor_power[1])
            m3.setVelocity(-motor_power[2])
            m4.setVelocity(motor_power[3])

            # ===== Log per-drone row =====
            writer.writerow([
                current_time,
                name,
                x, y, z,
                v_x, v_y,
                yaw,
                leader_x, leader_y,
                target_x, target_y,
                error,
                forward_cmd, sideways_cmd
            ])

            # Save past
            past_time = current_time
            past_x = x
            past_y = y

    finally:
        log_file.close()
