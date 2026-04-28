/*
 * follower.c  –  Individual drone controller
 *
 * Receives CmdMsg from supervisor via radio channel 1.
 * Runs PID velocity+altitude controller and drives motors.
 * Logs to CF<id>_log.csv.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <webots/robot.h>
#include <webots/gps.h>
#include <webots/gyro.h>
#include <webots/inertial_unit.h>
#include <webots/motor.h>
#include <webots/receiver.h>

#include "pid_controller.h"
#include "swarm_msg.h"

#define DEFAULT_Z 0.7f

int main(int argc, char **argv) {

    wb_robot_init();
    int ts = (int)wb_robot_get_basic_time_step();

    /* ── Motors ── */
    WbDeviceTag m1 = wb_robot_get_device("m1_motor");
    WbDeviceTag m2 = wb_robot_get_device("m2_motor");
    WbDeviceTag m3 = wb_robot_get_device("m3_motor");
    WbDeviceTag m4 = wb_robot_get_device("m4_motor");
    wb_motor_set_position(m1, INFINITY); wb_motor_set_velocity(m1, -1.0);
    wb_motor_set_position(m2, INFINITY); wb_motor_set_velocity(m2,  1.0);
    wb_motor_set_position(m3, INFINITY); wb_motor_set_velocity(m3, -1.0);
    wb_motor_set_position(m4, INFINITY); wb_motor_set_velocity(m4,  1.0);

    /* ── Sensors ── */
    WbDeviceTag imu  = wb_robot_get_device("inertial_unit");
    WbDeviceTag gps  = wb_robot_get_device("gps");
    WbDeviceTag gyro = wb_robot_get_device("gyro");
    wb_inertial_unit_enable(imu,  ts);
    wb_gps_enable(gps,            ts);
    wb_gyro_enable(gyro,          ts);

    /* ── Receiver ── */
    WbDeviceTag rx = wb_robot_get_device("rx");
    wb_receiver_enable(rx, ts);
    wb_receiver_set_channel(rx, 1);

    /* ── PID ── */
    gains_pid_t g = {0};
    g.kp_att_y  = 1.3;  g.kd_att_y  = 0.7;
    g.kp_att_rp = 0.5;  g.kd_att_rp = 0.1;
    g.kp_vel_xy = 1.2;  g.kd_vel_xy = 0.3;
    g.kp_z      = 10.0; g.ki_z      = 5.0; g.kd_z = 5.0;
    init_pid_attitude_fixed_height_controller();

    actual_state_t  a  = {0};
    desired_state_t d  = {0};
    motor_power_t   mp = {0};

    /* ── Identity ── */
    const char *name = wb_robot_get_name();
    int my_id = 1;
    if (strlen(name) >= 3)
        my_id = atoi(name + 2);   /* CF1 → 1, CF2 → 2, … */

    printf("[follower] name=%s  id=%d\n", name, my_id);

    /* ── Log file ── */
    char filename[32];
    sprintf(filename, "CF%d_log.csv", my_id);
    FILE *log_file = fopen(filename, "w");
    if (log_file)
        fprintf(log_file, "time,x,y,cmd_vx,cmd_vy,vx_body,vy_body,state\n");

    /* ── Last command (safe defaults) ── */
    CmdMsg last = {0};
    last.id  = my_id;
    last.z   = DEFAULT_Z;

    double past_t = wb_robot_get_time();
    double past_x = 0.0, past_y = 0.0;
    int    first   = 1;

    /* ════════════════════════════════════════
       MAIN LOOP
       ════════════════════════════════════════ */
    while (wb_robot_step(ts) != -1) {

        double t  = wb_robot_get_time();
        double dt = t - past_t;
        if (dt <= 0.0) continue;

        /* ── Drain receiver, keep latest packet for my_id ── */
        while (wb_receiver_get_queue_length(rx) > 0) {
            const void *raw = wb_receiver_get_data(rx);
            if (raw) {
                const CmdMsg *msg = (const CmdMsg *)raw;
                if (msg->id == my_id)
                    last = *msg;
            }
            wb_receiver_next_packet(rx);
        }

        /* ── IMU / gyro ── */
        const double *rpy = wb_inertial_unit_get_roll_pitch_yaw(imu);
        a.roll     = rpy[0];
        a.pitch    = rpy[1];
        a.yaw_rate = wb_gyro_get_values(gyro)[2];

        /* ── GPS ── */
        const double *p = wb_gps_get_values(gps);
        a.altitude = p[2];
        double x = p[0], y = p[1];

        /* ── Velocity estimate (body frame) ── */
        double vxg = 0.0, vyg = 0.0;
        if (!first) {
            vxg = (x - past_x) / dt;
            vyg = (y - past_y) / dt;
        }
        first = 0;

        double yaw = rpy[2];
        double cy  = cos(yaw), sy = sin(yaw);
        a.vx =  vxg * cy + vyg * sy;
        a.vy = -vxg * sy + vyg * cy;

        /* ── Apply command from supervisor ── */
        d.vx       = last.vx;
        d.vy       = last.vy;
        d.yaw_rate = last.yaw_rate;
        d.altitude = last.z;
        d.roll     = 0.0;
        d.pitch    = 0.0;

        /* NOTE: supervisor already clamps to MAX_VEL – no re-clamping here */

        pid_velocity_fixed_height_controller(a, &d, g, dt, &mp);

        wb_motor_set_velocity(m1, -mp.m1);
        wb_motor_set_velocity(m2,  mp.m2);
        wb_motor_set_velocity(m3, -mp.m3);
        wb_motor_set_velocity(m4,  mp.m4);

        /* ── Log ── */
        if (log_file) {
            fprintf(log_file, "%.3f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d\n",
                    t, x, y,
                    last.vx, last.vy,
                    a.vx, a.vy,
                    (int)last.state);
            fflush(log_file);
        }

        past_t = t;
        past_x = x;
        past_y = y;
    }

    if (log_file) fclose(log_file);
    wb_robot_cleanup();
    return 0;
}