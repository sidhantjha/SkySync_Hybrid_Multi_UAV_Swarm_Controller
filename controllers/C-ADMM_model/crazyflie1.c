/*
 * Crazyflie autopilot controller (Webots)
 * Take off -> settle -> DECENTRALIZED consensus ADMM formation (triangle) -> hold
 *
 * CSV output  :  swarm_drone_log.csv   (written by drone 1 only, after
 *                                        receiving position/state from all peers)
 *
 * Columns written to swarm_drone_log.csv:
 *   time, drone_id, pos_x, pos_y, target_x, target_y,
 *   x_admm_x, x_admm_y, z_x, z_y, u_x, u_y,
 *   formation_error, primal_residual,
 *   state,
 *   near_collision,        -- 1 if any neighbour < COLLISION_DIST, else 0
 *   min_neighbour_dist,    -- minimum distance to any other drone (m)
 *   converged              -- 1 once formation_error < FORM_THRESH and stays there
 *
 * Per-drone event CSV  :  cf<N>_events.csv
 *   time, drone_id, event_type, value
 *   event_type: "near_collision" | "converged" | "lost_peer"
 *
 * NOTE: Network topology — every drone broadcasts on its own emitter channel;
 *       every receiver listens to ALL channels (range-and-bearing model).
 *       Drone 1 aggregates a full swarm snapshot each timestep and writes
 *       the shared log so the Python script gets one consistent file.
 */

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <errno.h>

#include <webots/gps.h>
#include <webots/gyro.h>
#include <webots/inertial_unit.h>
#include <webots/motor.h>
#include <webots/robot.h>
#include <webots/emitter.h>
#include <webots/receiver.h>

#include "pid_controller.h"
#include "pid_controller.c"

// ─── Flight parameters ────────────────────────────────────────────────────────
#define FLYING_ALTITUDE       1.0
#define TAKEOFF_SETTLE_TIME   1.5
#define ALT_TOL               0.06
#define MAX_FLIGHT_TIME       120.0
#define OMEGA_MAX             600.0

// ─── Formation / ADMM ────────────────────────────────────────────────────────
#define NUM_DRONES            3
#define RHO                   1.0
#define KP_POS                1.2
#define VEL_MAX               0.60
#define TRI_RADIUS            0.60

// ─── Metric thresholds ────────────────────────────────────────────────────────
// Formation error below which the swarm is considered "converged"
#define FORM_THRESH           0.8      // metres (matches CONV_THRESHOLD in Python)
// Distance below which two drones are flagged as near-collision
#define COLLISION_DIST        0.25     // metres (physical size ~0.09 m, safety margin)
// Convergence must hold for this many consecutive steps to count as stable
#define CONV_HOLD_STEPS       10

// ─── State machine ────────────────────────────────────────────────────────────
typedef enum {
  STATE_WAIT,
  STATE_TAKEOFF,
  STATE_SETTLE,
  STATE_ADMM_FORMATION
} flight_state_t;

// ─── Wire message types ───────────────────────────────────────────────────────
// Type 1 — ADMM dual variable broadcast (all drones)
typedef struct {
  uint32_t type;   // = 1
  uint32_t id;
  double   xu[2];  // x_local + u  (centre-frame)
} msg_xu_t;

// Type 2 — full state snapshot (all drones → drone 1 for logging)
typedef struct {
  uint32_t type;        // = 2
  uint32_t id;
  double   pos[2];      // global x, y
  double   x_admm[2];  // local ADMM variable
  double   z[2];        // consensus variable
  double   u[2];        // dual variable
  double   target[2];   // formation target (z + offset)
  double   form_err;    // per-drone offset error
  uint32_t near_coll;   // 1 = currently near a neighbour
  double   min_dist;    // minimum neighbour distance
  char     state_str[16];
} msg_state_t;

// ─── Helpers ──────────────────────────────────────────────────────────────────
static double clamp(double x, double lo, double hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
static void clamp_motor_power(motor_power_t *mp) {
  mp->m1 = clamp(mp->m1, 0.0, OMEGA_MAX);
  mp->m2 = clamp(mp->m2, 0.0, OMEGA_MAX);
  mp->m3 = clamp(mp->m3, 0.0, OMEGA_MAX);
  mp->m4 = clamp(mp->m4, 0.0, OMEGA_MAX);
}

static int parse_id_from_name(const char *name) {
  int id = 0, found = 0;
  for (int i = 0; name[i]; i++) {
    if (name[i] >= '0' && name[i] <= '9') { found = 1; id = id*10 + (name[i]-'0'); }
    else if (found) break;
  }
  return found ? id : 1;
}
static int id_to_index(int id) {
  int idx = id - 1;
  if (idx < 0)          idx = 0;
  if (idx >= NUM_DRONES) idx = NUM_DRONES-1;
  return idx;
}

// Triangle formation offsets (must match FORMATION_OFFSETS dict in analyse_admm.py)
// Python:  1: (0,0)   2: (-1.5,-1.0)   3: (1.5,-1.0)
// ── We keep TRI_RADIUS for the ADMM consensus centroid, but the *analysis*
//    offsets are the absolute inter-drone offsets. If you change TRI_RADIUS
//    also update FORMATION_OFFSETS in the Python script.
static void formation_offset_triangle(int id, double *dx, double *dy) {
  switch (id_to_index(id)) {
    case 0: *dx =  0.0;          *dy =  0.0; break;   // CF1 = centroid
    case 1: *dx = -1.5;          *dy = -1.0; break;   // CF2
    default:*dx =  1.5;          *dy = -1.0; break;   // CF3
  }
}

// ─── Main ─────────────────────────────────────────────────────────────────────
int main(int argc, char **argv) {
  wb_robot_init();
  const int timestep = (int)wb_robot_get_basic_time_step();

  // Motors
  WbDeviceTag m1_motor = wb_robot_get_device("m1_motor");
  WbDeviceTag m2_motor = wb_robot_get_device("m2_motor");
  WbDeviceTag m3_motor = wb_robot_get_device("m3_motor");
  WbDeviceTag m4_motor = wb_robot_get_device("m4_motor");

  wb_motor_set_position(m1_motor, INFINITY);
  wb_motor_set_position(m2_motor, INFINITY);
  wb_motor_set_position(m3_motor, INFINITY);
  wb_motor_set_position(m4_motor, INFINITY);
  wb_motor_set_velocity(m1_motor, -1.0);
  wb_motor_set_velocity(m2_motor,  1.0);
  wb_motor_set_velocity(m3_motor, -1.0);
  wb_motor_set_velocity(m4_motor,  1.0);

  // Sensors
  WbDeviceTag imu  = wb_robot_get_device("inertial_unit");
  wb_inertial_unit_enable(imu, timestep);
  WbDeviceTag gps  = wb_robot_get_device("gps");
  wb_gps_enable(gps, timestep);
  WbDeviceTag gyro = wb_robot_get_device("gyro");
  wb_gyro_enable(gyro, timestep);

  // Identity
  const char *robot_name = wb_robot_get_name();
  const int   drone_id   = parse_id_from_name(robot_name);
  const int   my_idx     = id_to_index(drone_id);

  // Comms
  char emitter_name[16], receiver_name[16];
  sprintf(emitter_name,  "emitter%d",  drone_id);
  sprintf(receiver_name, "receiver%d", drone_id);

  WbDeviceTag emitter  = wb_robot_get_device(emitter_name);
  WbDeviceTag receiver = wb_robot_get_device(receiver_name);

  if (!emitter || !receiver) {
    fprintf(stderr, "[%s] Missing emitter/receiver (%s/%s).\n",
            robot_name, emitter_name, receiver_name);
    wb_robot_cleanup();
    return 0;
  }
  wb_receiver_enable(receiver, timestep);

  // ── CSV files ───────────────────────────────────────────────────────────────
  // Drone 1 writes the shared swarm log; every drone writes its event log.

  FILE *swarm_log   = NULL;   // only opened by drone 1
  FILE *event_log   = NULL;   // opened by every drone

  if (drone_id == 1) {
    swarm_log = fopen("swarm_drone_log.csv", "w");
    if (!swarm_log) {
      fprintf(stderr, "[%s] Failed to open swarm_drone_log.csv (errno=%d)\n",
              robot_name, errno);
    } else {
      // Header must match what analyse_admm.py expects:
      //   time, drone_id, pos_x, pos_y, state
      // Plus extra columns we add for richer analysis:
      fprintf(swarm_log,
              "time,drone_id,pos_x,pos_y,"
              "target_x,target_y,"
              "x_admm_x,x_admm_y,"
              "z_x,z_y,"
              "u_x,u_y,"
              "formation_error,primal_residual,"
              "state,"
              "near_collision,min_neighbour_dist,"
              "converged\n");
      fflush(swarm_log);
    }
  }

  {
    char ev_name[32];
    snprintf(ev_name, sizeof(ev_name), "cf%d_events.csv", drone_id);
    event_log = fopen(ev_name, "w");
    if (event_log)
      fprintf(event_log, "time,drone_id,event_type,value\n");
  }

  // Formation offset for this drone
  double delta_x = 0.0, delta_y = 0.0;
  formation_offset_triangle(drone_id, &delta_x, &delta_y);

  // Sensor settle
  while (wb_robot_step(timestep) != -1) {
    if (wb_robot_get_time() > 2.0) break;
  }

  // State / PID init
  actual_state_t  actual_state  = {0};
  desired_state_t desired_state = {0};
  motor_power_t   motor_power   = {0};

  const double *g0 = wb_gps_get_values(gps);
  double past_x_global = g0[0];
  double past_y_global = g0[1];
  double past_time     = wb_robot_get_time();

  gains_pid_t gains_pid;
  gains_pid.kp_att_y  = 1.0;
  gains_pid.kd_att_y  = 0.5;
  gains_pid.kp_att_rp = 0.5;
  gains_pid.kd_att_rp = 0.1;
  gains_pid.kp_vel_xy = 2.0;
  gains_pid.kd_vel_xy = 0.5;
  gains_pid.kp_z      = 10.0;
  gains_pid.ki_z      = 5.0;
  gains_pid.kd_z      = 5.0;

  init_pid_attitude_fixed_height_controller();

  double height_desired = FLYING_ALTITUDE;

  flight_state_t state      = STATE_WAIT;
  double state_start_time   = wb_robot_get_time();

  // ── ADMM variables ──────────────────────────────────────────────────────────
  double z[2]       = { g0[0] - delta_x, g0[1] - delta_y };
  double u[2]       = { 0.0, 0.0 };
  double x_local[2] = { z[0], z[1] };

  // Per-peer ADMM broadcast cache  [xu = x_local + u]
  double xu_last[NUM_DRONES][2];
  int    xu_valid[NUM_DRONES];
  for (int i = 0; i < NUM_DRONES; i++) {
    xu_last[i][0] = z[0]; xu_last[i][1] = z[1];
    xu_valid[i]   = 0;
  }
  xu_valid[my_idx] = 1;

  // ── State snapshots received from peers (drone 1 uses for joint logging) ──
  msg_state_t peer_state[NUM_DRONES];
  int         peer_valid[NUM_DRONES];
  memset(peer_state, 0, sizeof(peer_state));
  memset(peer_valid, 0, sizeof(peer_valid));

  // ── Metrics state ────────────────────────────────────────────────────────────
  int    conv_hold_count = 0;
  int    ever_converged  = 0;
  double conv_time       = -1.0;   // simulation time of first stable convergence

  // Event counters (for terminal summary)
  int    n_near_coll_events = 0;
  double last_coll_event_t  = -999.0;
  int    n_conv_events      = 0;

  printf("\nADMM TRIANGLE FORMATION\n");
  printf("Robot=%s  id=%d  emitter=%s  receiver=%s\n",
         robot_name, drone_id, emitter_name, receiver_name);

  // ── Main simulation loop ─────────────────────────────────────────────────────
  while (wb_robot_step(timestep) != -1) {
    const double now = wb_robot_get_time();
    double dt = now - past_time;
    if (dt < 1e-4) dt = 1e-4;

    // Measurements
    const double *rpy = wb_inertial_unit_get_roll_pitch_yaw(imu);
    actual_state.roll  = rpy[0];
    actual_state.pitch = rpy[1];
    const double yaw   = rpy[2];

    actual_state.yaw_rate = wb_gyro_get_values(gyro)[2];

    const double *g    = wb_gps_get_values(gps);
    const double x_global = g[0];
    const double y_global = g[1];
    actual_state.altitude = g[2];

    const double vx_global = (x_global - past_x_global) / dt;
    const double vy_global = (y_global - past_y_global) / dt;
    const double cosyaw = cos(yaw), sinyaw = sin(yaw);

    actual_state.vx =  vx_global * cosyaw + vy_global * sinyaw;
    actual_state.vy = -vx_global * sinyaw + vy_global * cosyaw;

    desired_state.roll     = 0.0;
    desired_state.pitch    = 0.0;
    desired_state.vx       = 0.0;
    desired_state.vy       = 0.0;
    desired_state.yaw_rate = 0.0;
    desired_state.altitude = height_desired;

    // ── State machine ──────────────────────────────────────────────────────────
    const char *state_str = "TAKEOFF";

    switch (state) {
      case STATE_WAIT:
        state            = STATE_TAKEOFF;
        state_start_time = now;
        break;

      case STATE_TAKEOFF:
        state_str = "TAKEOFF";
        if (fabs(actual_state.altitude - height_desired) < ALT_TOL) {
          state            = STATE_SETTLE;
          state_start_time = now;
        }
        break;

      case STATE_SETTLE:
        state_str = "SETTLE";
        if ((now - state_start_time) >= TAKEOFF_SETTLE_TIME) {
          z[0] = x_global - delta_x;
          z[1] = y_global - delta_y;
          u[0] = u[1] = 0.0;
          x_local[0] = z[0];
          x_local[1] = z[1];
          state            = STATE_ADMM_FORMATION;
          state_start_time = now;
        }
        break;

      case STATE_ADMM_FORMATION: {
        state_str = "CONSENSUS";   // maps to analyse_admm.py's CONSENSUS state

        // ── Receive messages ────────────────────────────────────────────────
        while (wb_receiver_get_queue_length(receiver) > 0) {
          const void *data = wb_receiver_get_data(receiver);
          int  size        = wb_receiver_get_data_size(receiver);

          if (size == (int)sizeof(msg_xu_t)) {
            msg_xu_t msg;
            memcpy(&msg, data, sizeof(msg_xu_t));
            if (msg.type == 1) {
              int idx = id_to_index((int)msg.id);
              xu_last[idx][0] = msg.xu[0];
              xu_last[idx][1] = msg.xu[1];
              xu_valid[idx]   = 1;
            }
          } else if (size == (int)sizeof(msg_state_t)) {
            msg_state_t smsg;
            memcpy(&smsg, data, sizeof(msg_state_t));
            if (smsg.type == 2) {
              int idx = id_to_index((int)smsg.id);
              memcpy(&peer_state[idx], &smsg, sizeof(msg_state_t));
              peer_valid[idx] = 1;
            }
          }

          wb_receiver_next_packet(receiver);
        }

        // ── ADMM z-update (average of xu_i = x_i + u_i) ────────────────────
        double sum0 = 0.0, sum1 = 0.0;
        int    count = 0;
        for (int i = 0; i < NUM_DRONES; i++) {
          if (xu_valid[i]) { sum0 += xu_last[i][0]; sum1 += xu_last[i][1]; count++; }
        }
        if (count > 0) { z[0] = sum0/count; z[1] = sum1/count; }

        // ── ADMM x-update ───────────────────────────────────────────────────
        const double s0 = x_global - delta_x;
        const double s1 = y_global - delta_y;
        x_local[0] = (s0 + RHO*(z[0] - u[0])) / (1.0 + RHO);
        x_local[1] = (s1 + RHO*(z[1] - u[1])) / (1.0 + RHO);

        // ── ADMM u-update ───────────────────────────────────────────────────
        u[0] += (x_local[0] - z[0]);
        u[1] += (x_local[1] - z[1]);

        // ── Broadcast xu ────────────────────────────────────────────────────
        {
          msg_xu_t out;
          out.type  = 1;
          out.id    = (uint32_t)drone_id;
          out.xu[0] = x_local[0] + u[0];
          out.xu[1] = x_local[1] + u[1];
          wb_emitter_send(emitter, &out, sizeof(msg_xu_t));
          xu_last[my_idx][0] = out.xu[0];
          xu_last[my_idx][1] = out.xu[1];
          xu_valid[my_idx]   = 1;
        }

        // ── Formation target for this drone ──────────────────────────────────
        const double ptx = z[0] + delta_x;
        const double pty = z[1] + delta_y;

        // ── Per-drone formation error (distance from ideal position) ─────────
        const double form_err = hypot(ptx - x_global, pty - y_global);

        // ── Primal residual proxy: ||x_local - z|| ───────────────────────────
        const double prim_res = hypot(x_local[0] - z[0], x_local[1] - z[1]);

        // ── Near-collision detection ──────────────────────────────────────────
        // We use peer positions received via state broadcast.
        // On the first few steps peers may not be valid yet — skip gracefully.
        double min_dist    = 1e9;
        int    near_coll   = 0;
        for (int i = 0; i < NUM_DRONES; i++) {
          if (i == my_idx || !peer_valid[i]) continue;
          double dx = x_global - peer_state[i].pos[0];
          double dy = y_global - peer_state[i].pos[1];
          double d  = hypot(dx, dy);
          if (d < min_dist) min_dist = d;
          if (d < COLLISION_DIST) near_coll = 1;
        }
        if (min_dist > 1e8) min_dist = 0.0;  // no peer data yet

        // ── Convergence tracking ─────────────────────────────────────────────
        if (form_err < FORM_THRESH) {
          conv_hold_count++;
        } else {
          conv_hold_count = 0;
        }
        if (!ever_converged && conv_hold_count >= CONV_HOLD_STEPS) {
          ever_converged = 1;
          conv_time      = now;
          n_conv_events++;
          if (event_log)
            fprintf(event_log, "%.4f,%d,converged,%.6f\n", now, drone_id, form_err);
        }

        // ── Near-collision event logging (debounced: once per 1 s) ──────────
        if (near_coll && (now - last_coll_event_t) > 1.0) {
          last_coll_event_t = now;
          n_near_coll_events++;
          if (event_log)
            fprintf(event_log, "%.4f,%d,near_collision,%.6f\n", now, drone_id, min_dist);
        }

        // ── Broadcast full state to drone 1 (for joint log) ──────────────────
        {
          msg_state_t sout;
          sout.type        = 2;
          sout.id          = (uint32_t)drone_id;
          sout.pos[0]      = x_global;
          sout.pos[1]      = y_global;
          sout.x_admm[0]   = x_local[0];
          sout.x_admm[1]   = x_local[1];
          sout.z[0]        = z[0];
          sout.z[1]        = z[1];
          sout.u[0]        = u[0];
          sout.u[1]        = u[1];
          sout.target[0]   = ptx;
          sout.target[1]   = pty;
          sout.form_err    = form_err;
          sout.near_coll   = (uint32_t)near_coll;
          sout.min_dist    = min_dist;
          strncpy(sout.state_str, state_str, sizeof(sout.state_str)-1);
          sout.state_str[sizeof(sout.state_str)-1] = '\0';
          wb_emitter_send(emitter, &sout, sizeof(msg_state_t));
          // Cache own state
          memcpy(&peer_state[my_idx], &sout, sizeof(msg_state_t));
          peer_valid[my_idx] = 1;
        }

        // ── Velocity command ─────────────────────────────────────────────────
        {
          double vx_w = KP_POS * (ptx - x_global);
          double vy_w = KP_POS * (pty - y_global);
          double speed = hypot(vx_w, vy_w);
          if (speed > VEL_MAX && speed > 1e-9) {
            double s = VEL_MAX / speed;
            vx_w *= s; vy_w *= s;
          }
          desired_state.vx = vx_w*cosyaw + vy_w*sinyaw;
          desired_state.vy = -vx_w*sinyaw + vy_w*cosyaw;
        }

        // ── Drone 1: write one row per peer per timestep ─────────────────────
        if (drone_id == 1 && swarm_log) {
          for (int i = 0; i < NUM_DRONES; i++) {
            if (!peer_valid[i]) continue;
            msg_state_t *ps = &peer_state[i];

            // Compute swarm-wide primal residual proxy here using centroid.
            // Individual per-drone residual is stored in ps->form_err which is
            // the distance to the per-drone target. For the column `primal_residual`
            // we store ||x_local - z|| which was computed and broadcast by each drone.
            double pr = hypot(ps->x_admm[0] - ps->z[0],
                              ps->x_admm[1] - ps->z[1]);

            fprintf(swarm_log,
                    "%.4f,%d"
                    ",%.6f,%.6f"   // pos_x, pos_y
                    ",%.6f,%.6f"   // target_x, target_y
                    ",%.6f,%.6f"   // x_admm_x, x_admm_y
                    ",%.6f,%.6f"   // z_x, z_y
                    ",%.6f,%.6f"   // u_x, u_y
                    ",%.6f,%.6f"   // formation_error, primal_residual
                    ",%s"          // state
                    ",%d,%.6f"     // near_collision, min_neighbour_dist
                    ",%d\n",       // converged
                    now,
                    (int)ps->id,
                    ps->pos[0], ps->pos[1],
                    ps->target[0], ps->target[1],
                    ps->x_admm[0], ps->x_admm[1],
                    ps->z[0], ps->z[1],
                    ps->u[0], ps->u[1],
                    ps->form_err, pr,
                    ps->state_str,
                    (int)ps->near_coll, ps->min_dist,
                    ever_converged);
          }
          fflush(swarm_log);
        }

        break;
      } // STATE_ADMM_FORMATION
    }

    pid_velocity_fixed_height_controller(actual_state, &desired_state,
                                         gains_pid, dt, &motor_power);
    clamp_motor_power(&motor_power);

    wb_motor_set_velocity(m1_motor, -motor_power.m1);
    wb_motor_set_velocity(m2_motor,  motor_power.m2);
    wb_motor_set_velocity(m3_motor, -motor_power.m3);
    wb_motor_set_velocity(m4_motor,  motor_power.m4);

    past_time     = now;
    past_x_global = x_global;
    past_y_global = y_global;

    if (now > MAX_FLIGHT_TIME) break;
  }

  // ── End-of-run summary ───────────────────────────────────────────────────────
  printf("\n[CF%d] Run complete.\n", drone_id);
  printf("[CF%d]   Near-collision events : %d\n", drone_id, n_near_coll_events);
  printf("[CF%d]   Convergence events    : %d\n", drone_id, n_conv_events);
  if (ever_converged)
    printf("[CF%d]   First converged at    : %.2f s\n", drone_id, conv_time);
  else
    printf("[CF%d]   Formation did NOT converge.\n", drone_id);

  if (swarm_log) fclose(swarm_log);
  if (event_log) fclose(event_log);

  wb_robot_cleanup();
  return 0;
}