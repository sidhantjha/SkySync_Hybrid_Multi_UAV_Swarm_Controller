/*
 * APF_pure.c  –  Supervisor controller (pure APF baseline)
 *
 * Key fixes vs previous version:
 *  1. ka_eff attenuation: clamp to minimum, not multiply per obstacle
 *     (multiple nearby obstacles were driving ka → ~0, killing all motion)
 *  2. Force clamp uses vector magnitude, not per-axis (prevents diagonal bias)
 *  3. Repulsion radius R0_IND raised to match actual obstacle spacing
 *  4. arrived[] latch: drone holds position once within GOAL_HOLD_RADIUS
 *  5. prev_px/py seeded from real GPS on first step (no velocity spike)
 */

#include <math.h>
#include <stdio.h>
#include <string.h>

#include <webots/robot.h>
#include <webots/supervisor.h>
#include <webots/emitter.h>

#include "swarm_msg.h"

#define LOG_DRONE_PATH    "swarm_drone_log.csv"
#define LOG_OBSTACLE_PATH "swarm_obstacle_log.csv"

#define MAX_DRONES      9
#define MAX_OBSTACLES   32
#define Z_DES           0.7f
#define MAX_VEL         1.0

/* ── APF gains ── */
#define KA_IND          2.0    /* attraction gain — lower prevents overshoot  */
#define KR_IND          6.0    /* repulsion gain                              */
#define R0_IND          2.5    /* repulsion influence radius (m)              */

/* Near-obstacle attraction attenuation:
   Applied ONCE if ANY obstacle is within range — not multiplied per obstacle.
   Prevents ka collapsing to near-zero when multiple obstacles are nearby.    */
#define KA_SCALE_NEAR   0.4    /* multiply ka by this when near an obstacle   */
#define KA_NEAR_RADIUS  2.0    /* trigger radius (m) — tighter than R0_IND   */

#define OBS_R0          0.5    /* obstacle physical radius                    */

/* Velocity pipeline */
#define FORCE_CLAMP     5.0    /* magnitude clamp on net force vector         */
#define VEL_SCALE       0.3    /* world-frame force → body velocity scale     */

/* Goal hold: once within this radius, drone locks and hovers */
#define GOAL_HOLD_RADIUS  1.0

/* Inter-drone repulsion — keep drones from bumping each other */
#define KR_DRONE        2.0    /* repulsion gain (lighter than obstacle)      */
#define R0_DRONE        1.5    /* influence radius — only fires when very close */

/* ── Types & globals ── */
typedef struct { double x, y, r0; } Obstacle;
static Obstacle obs[MAX_OBSTACLES];
static int      obs_n = 0;

static double prev_px[MAX_DRONES];
static double prev_py[MAX_DRONES];
static int    prev_init[MAX_DRONES];
static int    arrived[MAX_DRONES];

/* ── Helpers ── */
static void clamp_magnitude(double *fx, double *fy, double maxv) {
    double mag = sqrt((*fx) * (*fx) + (*fy) * (*fy));
    if (mag > maxv && mag > 1e-9) {
        *fx *= maxv / mag;
        *fy *= maxv / mag;
    }
}

static void clamp2(double *x, double *y, double maxv) {
    if (*x >  maxv) *x =  maxv;
    if (*x < -maxv) *x = -maxv;
    if (*y >  maxv) *y =  maxv;
    if (*y < -maxv) *y = -maxv;
}

static void update_obstacles(void) {
    obs_n = 0;
    for (int i = 1; i <= MAX_OBSTACLES; i++) {
        char def[16];
        sprintf(def, "ROBOT%d", i);
        WbNodeRef n = wb_supervisor_node_get_from_def(def);
        if (!n) continue;
        const double *p = wb_supervisor_node_get_position(n);
        obs[obs_n].x  = p[0];
        obs[obs_n].y  = p[1];
        obs[obs_n].r0 = OBS_R0;
        obs_n++;
    }
}

/* ══════════════════════════════════════════════
   MAIN
   ══════════════════════════════════════════════ */
int main(void) {

    wb_robot_init();
    int    ts = (int)wb_robot_get_basic_time_step();
    double dt = ts / 1000.0;

    WbDeviceTag tx = wb_robot_get_device("tx");
    wb_emitter_set_channel(tx, 1);

    WbNodeRef drone_node[MAX_DRONES] = {0};
    int N = 0;
    for (int i = 1; i <= MAX_DRONES; i++) {
        char def[16];
        sprintf(def, "CF%d", i);
        WbNodeRef n = wb_supervisor_node_get_from_def(def);
        if (!n) continue;
        drone_node[N++] = n;
    }
    printf("[apf] Found %d drones.  sizeof(CmdMsg)=%zu\n", N, sizeof(CmdMsg));
    fflush(stdout);

    double goal_x = 0.0;
    double goal_y = 35.0;

    /* ── Open logs ── */
    FILE *log_drone = fopen(LOG_DRONE_PATH, "w");
    if (!log_drone)
        printf("[apf] WARNING: could not open drone log\n");
    else
        fprintf(log_drone,
                "time,drone_id,state,"
                "pos_x,pos_y,"
                "vel_x,vel_y,"
                "Fx_attr,Fy_attr,"
                "Fx_rep,Fy_rep,"
                "Fx_net,Fy_net,"
                "cmd_vx,cmd_vy,"
                "formation_error,"
                "dist_to_goal\n");

    FILE *log_obs = fopen(LOG_OBSTACLE_PATH, "w");
    if (!log_obs)
        printf("[apf] WARNING: could not open obstacle log\n");

    memset(prev_px,   0, sizeof(prev_px));
    memset(prev_py,   0, sizeof(prev_py));
    memset(prev_init, 0, sizeof(prev_init));
    memset(arrived,   0, sizeof(arrived));

    /* ────────────────────────────────────────
       MAIN LOOP
       ──────────────────────────────────────── */
    while (wb_robot_step(ts) != -1) {

        update_obstacles();

        /* Write obstacle log once after first physics tick */
        static int obs_log_written = 0;
        if (!obs_log_written && log_obs) {
            fprintf(log_obs, "obstacle_id,pos_x,pos_y,radius\n");
            for (int i = 0; i < obs_n; i++)
                fprintf(log_obs, "%d,%.4f,%.4f,%.4f\n",
                        i + 1, obs[i].x, obs[i].y, obs[i].r0);
            fflush(log_obs);
            fclose(log_obs);
            obs_log_written = 1;
            printf("[apf] Obstacle log written (%d obstacles)\n", obs_n);
            fflush(stdout);
        }

        /* Read positions & yaws */
        double px[MAX_DRONES], py[MAX_DRONES], yaw[MAX_DRONES];
        for (int i = 0; i < N; i++) {
            const double *p = wb_supervisor_node_get_position(drone_node[i]);
            px[i] = p[0];
            py[i] = p[1];
            const double *R = wb_supervisor_node_get_orientation(drone_node[i]);
            yaw[i] = atan2(R[3], R[0]);
        }

        double now = wb_robot_get_time();

        /* APF per drone */
        for (int i = 0; i < N; i++) {
            double x = px[i];
            double y = py[i];

            /* Seed prev position on first step to avoid velocity spike */
            if (!prev_init[i]) {
                prev_px[i]   = x;
                prev_py[i]   = y;
                prev_init[i] = 1;
            }

            double vx_est = (px[i] - prev_px[i]) / dt;
            double vy_est = (py[i] - prev_py[i]) / dt;

            /* ── Arrived check: latch once within GOAL_HOLD_RADIUS ── */
            double dxg = goal_x - x;
            double dyg = goal_y - y;
            double dist_to_goal = sqrt(dxg * dxg + dyg * dyg);

            if (dist_to_goal < GOAL_HOLD_RADIUS)
                arrived[i] = 1;

            if (arrived[i]) {
                /* Send zero velocity — hover in place */
                CmdMsg msg;
                msg.id       = i + 1;
                msg.state    = 0;
                msg.vx       = 0.0f;
                msg.vy       = 0.0f;
                msg.yaw_rate = 0.0f;
                msg.z        = Z_DES;
                wb_emitter_send(tx, &msg, sizeof(msg));

                if (log_drone)
                    fprintf(log_drone,
                            "%.3f,%d,HOLD,"
                            "%.4f,%.4f,%.4f,%.4f,"
                            "0.0000,0.0000,0.0000,0.0000,"
                            "0.0000,0.0000,0.0000,0.0000,"
                            "0.0000,%.4f\n",
                            now, i + 1, x, y, vx_est, vy_est,
                            dist_to_goal);
                continue;
            }

            /* ── Attraction ──
               Apply attenuation ONCE if any obstacle is within KA_NEAR_RADIUS.
               Using a boolean flag prevents repeated multiplication when
               multiple obstacles are nearby (which previously killed ka_eff). */
            double ka_eff = KA_IND;
            for (int j = 0; j < obs_n; j++) {
                double rx = x - obs[j].x;
                double ry = y - obs[j].y;
                if (sqrt(rx * rx + ry * ry) < KA_NEAR_RADIUS) {
                    ka_eff = KA_IND * KA_SCALE_NEAR;   /* apply once, then break */
                    break;
                }
            }

            double Fx_attr = ka_eff * dxg;
            double Fy_attr = ka_eff * dyg;

            /* ── Repulsion ── */
            double Fx_rep = 0.0, Fy_rep = 0.0;
            for (int j = 0; j < obs_n; j++) {
                double rx = x - obs[j].x;
                double ry = y - obs[j].y;
                double r  = sqrt(rx * rx + ry * ry);
                if (r < R0_IND && r > 1e-5) {
                    double common = KR_IND * (1.0 / r - 1.0 / R0_IND) / (r * r);
                    Fx_rep += common * (rx / r);
                    Fy_rep += common * (ry / r);
                }
            }

            /* ── Inter-drone repulsion ── */
            for (int k = 0; k < N; k++) {
                if (k == i) continue;
                double rx = x - px[k];
                double ry = y - py[k];
                double r  = sqrt(rx * rx + ry * ry);
                if (r < R0_DRONE && r > 1e-5) {
                    double common = KR_DRONE * (1.0 / r - 1.0 / R0_DRONE) / (r * r);
                    Fx_rep += common * (rx / r);
                    Fy_rep += common * (ry / r);
                }
            }

            double Fx_net = Fx_attr + Fx_rep;
            double Fy_net = Fy_attr + Fy_rep;

            /* Clamp by vector magnitude (not per-axis) to preserve direction */
            clamp_magnitude(&Fx_net, &Fy_net, FORCE_CLAMP);

            /* World → body frame */
            double cy = cos(yaw[i]), sy = sin(yaw[i]);
            double vx_body =  Fx_net * cy + Fy_net * sy;
            double vy_body = -Fx_net * sy + Fy_net * cy;
            vx_body *= VEL_SCALE;
            vy_body *= VEL_SCALE;
            clamp2(&vx_body, &vy_body, MAX_VEL);

            CmdMsg msg;
            msg.id       = i + 1;
            msg.state    = 0;
            msg.vx       = (float)vx_body;
            msg.vy       = (float)vy_body;
            msg.yaw_rate = 0.0f;
            msg.z        = Z_DES;
            wb_emitter_send(tx, &msg, sizeof(msg));

            /* Startup debug */
            if (now < 0.5 && i == 0) {
                printf("[apf t=%.2f] drone1  pos=(%.2f,%.2f)  "
                       "Fnet=(%.3f,%.3f)  cmd=(%.3f,%.3f)\n",
                       now, x, y, Fx_net, Fy_net, msg.vx, msg.vy);
                fflush(stdout);
            }

            if (log_drone)
                fprintf(log_drone,
                        "%.3f,%d,APF,"
                        "%.4f,%.4f,%.4f,%.4f,"
                        "%.4f,%.4f,%.4f,%.4f,"
                        "%.4f,%.4f,%.4f,%.4f,"
                        "0.0000,%.4f\n",
                        now, i + 1,
                        x, y, vx_est, vy_est,
                        Fx_attr, Fy_attr, Fx_rep, Fy_rep,
                        Fx_net, Fy_net, vx_body, vy_body,
                        dist_to_goal);
        }

        /* Update previous positions AFTER velocity estimation */
        for (int i = 0; i < N; i++) {
            prev_px[i] = px[i];
            prev_py[i] = py[i];
        }

        if (log_drone) fflush(log_drone);
    }

    if (log_drone) { fflush(log_drone); fclose(log_drone); }
    printf("[apf] Done.\n");
    wb_robot_cleanup();
    return 0;
}