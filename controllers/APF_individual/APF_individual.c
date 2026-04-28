/*
 * follower.c  –  Individual drone controller
 *
 * Receives CmdMsg from supervisor via radio channel 1.
 * Runs PID velocity+altitude controller and drives motors.
 * Logs to CF<id>_log.csv.
 *
 * Compatible with both APF_ADMM.c (hybrid) and APF_pure.c supervisors.
 *
 * Expected swarm_msg.h definition:
 * ─────────────────────────────────
 *  typedef struct {
 *      int   id;        // drone index (1-based)
 *      int   state;     // supervisor state enum cast to int (0 = APF pure)
 *      float vx;        // body-frame velocity command (m/s)
 *      float vy;        // body-frame velocity command (m/s)
 *      float yaw_rate;  // yaw rate command (rad/s)
 *      float z;         // desired altitude (m)
 *  } CmdMsg;
 * ─────────────────────────────────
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

#define DEFAULT_Z    0.7f
#define MAX_VEL      1.0f   /* must match supervisor — clamp here as safety net */

/* ──────────────────────────────────────────────
   Inline clamp (float)
   ────────────────────────────────────────────── */
static float clampf(float v, float maxv) {
    if (v >  maxv) return  maxv;
    if (v < -maxv) return -maxv;
    return v;
}

/* ══════════════════════════════════════════════
   MAIN
   ══════════════════════════════════════════════ */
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

    /* ── Identity — parse "CF1" → id=1 ── */
    const char *name = wb_robot_get_name();
    int my_id = 1;
    if (strlen(name) >= 3)
        my_id = atoi(name + 2);

    printf("[follower] name=%s  id=%d\n", name, my_id);

    /* ── Log file ──
       Header exactly matches analyse_swarm.py expectations for per-drone log.
       Columns: time, x, y, cmd_vx, cmd_vy, vx_body, vy_body, state           */
    char filename[32];
    sprintf(filename, "CF%d_log.csv", my_id);
    FILE *log_file = fopen(filename, "w");
    if (log_file)
        fprintf(log_file,
                "time,x,y,"
                "cmd_vx,cmd_vy,"
                "vx_body,vy_body,"
                "state\n");

    /* ── Last command (safe hover defaults) ── */
    CmdMsg last;
    memset(&last, 0, sizeof(last));
    last.id    = my_id;
    last.z     = DEFAULT_Z;
    last.vx    = 0.0f;
    last.vy    = 0.0f;
    last.state = 0;

    /* Track whether we have ever received a real packet.
       Until then, hover in place rather than using zeroed garbage. */
    int got_first_cmd = 0;

    double past_t = wb_robot_get_time();
    double past_x = 0.0, past_y = 0.0;
    int    first_step = 1;

    /* ════════════════════════════════════════
       MAIN LOOP
       ════════════════════════════════════════ */
    while (wb_robot_step(ts) != -1) {

        double t  = wb_robot_get_time();
        double dt = t - past_t;
        if (dt <= 0.0) continue;

        /* ── Drain receiver — keep latest packet addressed to me ── */
        while (wb_receiver_get_queue_length(rx) > 0) {
            int sz = wb_receiver_get_data_size(rx);
            if (sz == (int)sizeof(CmdMsg)) {
                const CmdMsg *msg = (const CmdMsg *)wb_receiver_get_data(rx);
                if (msg->id == my_id) {
                    last          = *msg;
                    got_first_cmd = 1;
                }
            }
            wb_receiver_next_packet(rx);
        }

        /* ── IMU / gyro ── */
        const double *rpy = wb_inertial_unit_get_roll_pitch_yaw(imu);
        a.roll     = (float)rpy[0];
        a.pitch    = (float)rpy[1];
        a.yaw_rate = (float)wb_gyro_get_values(gyro)[2];

        /* ── GPS ── */
        const double *p = wb_gps_get_values(gps);
        a.altitude = (float)p[2];
        double x   = p[0];
        double y   = p[1];

        /* Initialise past position on first real step to avoid spike */
        if (first_step) {
            past_x     = x;
            past_y     = y;
            first_step = 0;
        }

        /* ── Velocity estimate in body frame ── */
        double vxg = (x - past_x) / dt;
        double vyg = (y - past_y) / dt;

        double yaw = rpy[2];
        double cy  = cos(yaw);
        double sy  = sin(yaw);
        a.vx = (float)( vxg * cy + vyg * sy);
        a.vy = (float)(-vxg * sy + vyg * cy);

        /* ── Desired state from last supervisor command ── */
        if (got_first_cmd) {
            /* Safety clamp — supervisor should have already done this,
               but guard against packet corruption or mismatched builds */
            d.vx  = clampf(last.vx,  MAX_VEL);
            d.vy  = clampf(last.vy,  MAX_VEL);
        } else {
            /* No command yet — hover in place */
            d.vx = 0.0f;
            d.vy = 0.0f;
        }
        d.yaw_rate = last.yaw_rate;
        d.altitude = (last.z > 0.1f) ? last.z : DEFAULT_Z;  /* sanity guard */
        d.roll     = 0.0f;
        d.pitch    = 0.0f;

        /* ── PID → motor outputs ── */
        pid_velocity_fixed_height_controller(a, &d, g, dt, &mp);

        wb_motor_set_velocity(m1, -mp.m1);
        wb_motor_set_velocity(m2,  mp.m2);
        wb_motor_set_velocity(m3, -mp.m3);
        wb_motor_set_velocity(m4,  mp.m4);

        /* ── Log ── */
        if (log_file) {
            fprintf(log_file,
                    "%.3f,%.4f,%.4f,"    /* time, x, y            */
                    "%.4f,%.4f,"         /* cmd_vx, cmd_vy        */
                    "%.4f,%.4f,"         /* vx_body, vy_body      */
                    "%d\n",              /* state (int)           */
                    t, x, y,
                    (double)d.vx, (double)d.vy,
                    (double)a.vx, (double)a.vy,
                    last.state);
            fflush(log_file);
        }

        past_t = t;
        past_x = x;
        past_y = y;
    }

    if (log_file) {
        fflush(log_file);
        fclose(log_file);
        printf("[follower %d] Log written to %s\n", my_id, filename);
    }

    wb_robot_cleanup();
    return 0;
}