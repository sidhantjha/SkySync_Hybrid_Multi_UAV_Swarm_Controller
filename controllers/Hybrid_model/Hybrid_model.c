/*
 * APF_ADMM.c  –  Supervisor controller
 *
 * State machine (one clean transition per timestep):
 *
 *  CONSENSUS  : C-ADMM aligns drones into formation around centroid z.
 *               Sends each drone its formation-target velocity via APF.
 *               → LATCH when formation_error < FORM_THRESH
 *
 *  LATCH      : Formation is locked. Centroid z is moved toward goal
 *               with APF. Each drone tracks z + offset.
 *               → MPC_ESCAPE when any obstacle is within BLOCK_RADIUS of z
 *               → CONSENSUS  when formation loosens (formation_error > LOOSE_THRESH)
 *
 *  MPC_ESCAPE : Formation dispersed. Each drone runs an independent
 *               receding-horizon MPC (gradient descent, horizon MPC_H steps)
 *               that minimises: obstacle proximity cost + goal attraction.
 *               → RELAX when ALL drones are farther than CLEAR_RADIUS from
 *                 every obstacle.
 *
 *  RELAX      : Individual APF per drone (no formation). Drones navigate
 *               freely around remaining obstacles.
 *               → CONSENSUS when formation_error < FORM_THRESH
 *                 (drones have naturally re-clustered)
 */

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include <webots/robot.h>
#include <webots/supervisor.h>
#include <webots/emitter.h>

#include "swarm_msg.h"

/* ──────────────────────────────────────────────
   CSV log paths  (relative — writes next to controller)
   ────────────────────────────────────────────── */
#define LOG_DRONE_PATH    "swarm_drone_log.csv"
#define LOG_OBSTACLE_PATH "swarm_obstacle_log.csv"

/* ──────────────────────────────────────────────
   Tuning knobs – change these, not the logic
   ────────────────────────────────────────────── */
#define MAX_DRONES      9
#define MAX_OBSTACLES   32
#define Z_DES           0.7f   /* desired altitude sent to followers */
#define MAX_VEL         1.0    /* absolute body-velocity cap (m/s)   */

/* ADMM */
#define RHO             1.0
#define FORM_THRESH     0.8    /* enter LATCH when avg error < this  */
#define LOOSE_THRESH    2.5    /* return to CONSENSUS when avg error > this */
#define CONSENSUS_DWELL 2.0    /* min seconds in CONSENSUS before LATCH allowed */
#define LATCH_DWELL     1.5    /* min seconds in LATCH before CONSENSUS allowed */
#define RELAX_DWELL     5.0    /* min seconds in RELAX before CONSENSUS allowed */

/* Centroid APF (LATCH) */
#define KA_Z            1.0    /* centroid attraction gain            */
#define Z_VMAX          0.4    /* centroid speed cap (< MAX_VEL)      */

/* Individual APF (CONSENSUS / LATCH) */
#define KA_FORM         3.0    /* formation-tracking attraction gain  */
#define KR_FORM         5.0    /* formation repulsion gain            */

/* Individual APF (RELAX) */
#define KA_IND          3.0    /* individual attraction gain          */
#define KR_IND          4.0    /* individual repulsion gain           */
#define R0_IND          3.5    /* repulsion influence radius          */
#define KA_SCALE_NEAR   0.3    /* scale-down ka when near obstacle    */
#define KA_NEAR_RADIUS  4.0    /* only attenuate when really close    */

/* Obstacle detection thresholds */
#define BLOCK_RADIUS    3.0    /* centroid enters MPC_ESCAPE          */
#define CLEAR_RADIUS    9.0    /* all drones must exceed this to RELAX */
#define OBS_R0          0.5    /* obstacle physical radius            */

/* MPC parameters */
#define MPC_H           8      /* prediction horizon (steps)          */
#define MPC_DT          0.15   /* MPC internal timestep (s)           */
#define MPC_ITERS       8      /* gradient-descent iterations         */
#define MPC_ALPHA       0.04   /* gradient step size                  */
#define MPC_KG          3.0    /* goal cost weight                    */
#define MPC_KO          12.0   /* obstacle cost weight                */
#define MPC_KO_RADIUS   5.0    /* obstacle influence radius in MPC    */
#define MPC_KD          8.0    /* inter-drone separation cost weight  */
#define MPC_KD_RADIUS   2.5    /* inter-drone influence radius (m)    */
#define MPC_VEL_MAX     0.8    /* MPC velocity output cap             */

/*
 * Velocity pipeline:
 *   APF/MPC produces a force/velocity in world frame (units: m/s equivalent)
 *   We clamp that to FORCE_CLAMP, then scale down to a body-frame command.
 *   The PID in the follower expects commands in [-MAX_VEL, MAX_VEL] m/s.
 *
 *   With KA_FORM=3.0 and a 1m error → Fx=3.0 → after *SCALE=0.25 → 0.75 m/s ✓
 */
#define FORCE_CLAMP      5.0   /* clamp APF force before scaling      */
#define VEL_SCALE_FORM   0.25  /* CONSENSUS + LATCH formation tracking */
#define VEL_SCALE_RELAX  0.25  /* RELAX individual APF                */
#define VEL_SCALE_MPC    1.0   /* MPC already outputs m/s — no extra scale */

/* Stagnation */
#define STAG_SPEED_THRESH  0.04   /* m/s below which drone is "still"  */
#define STAG_TIME_THRESH   10.0   /* seconds before declaring stuck     */
#define STAG_GOAL_MARGIN   3.0    /* don't count stagnation near goal   */

/* ──────────────────────────────────────────────
   Types
   ────────────────────────────────────────────── */
typedef struct { double x, y, r0; } Obstacle;

typedef enum {
    STATE_CONSENSUS,
    STATE_LATCH,
    STATE_MPC_ESCAPE,
    STATE_RELAX
} swarm_state_t;

/* ──────────────────────────────────────────────
   Globals (file-scope)
   ────────────────────────────────────────────── */
static Obstacle obs[MAX_OBSTACLES];
static int      obs_n = 0;

static double prev_px[MAX_DRONES];
static double prev_py[MAX_DRONES];
static double stagnation_time[MAX_DRONES];

/* MPC: per-drone control sequence  [drone][horizon][vx,vy] */
static double mpc_u[MAX_DRONES][MPC_H][2];

/* ──────────────────────────────────────────────
   Helpers
   ────────────────────────────────────────────── */
static void clamp2(double *x, double *y, double maxv) {
    if (*x >  maxv) *x =  maxv;
    if (*x < -maxv) *x = -maxv;
    if (*y >  maxv) *y =  maxv;
    if (*y < -maxv) *y = -maxv;
}

static const char *state_name(swarm_state_t s) {
    switch (s) {
        case STATE_CONSENSUS:  return "CONSENSUS";
        case STATE_LATCH:      return "LATCH";
        case STATE_MPC_ESCAPE: return "MPC_ESCAPE";
        case STATE_RELAX:      return "RELAX";
        default:               return "UNKNOWN";
    }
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

/* ──────────────────────────────────────────────
   MPC: gradient-descent receding horizon
   Optimises mpc_u[id] in-place each call.
   Returns first-step (vx, vy) in world frame.

   other_x / other_y : positions of the OTHER drones (length n_others)
   so this drone avoids them during the escape.
   ────────────────────────────────────────────── */
static void mpc_solve(int id,
                      double x0, double y0,
                      double goal_x, double goal_y,
                      const double *other_x,
                      const double *other_y,
                      int n_others,
                      double *out_vx, double *out_vy)
{
    /* Warm-start: shift previous solution forward by one step */
    for (int h = 0; h < MPC_H - 1; h++) {
        mpc_u[id][h][0] = mpc_u[id][h + 1][0];
        mpc_u[id][h][1] = mpc_u[id][h + 1][1];
    }
    /* last slot: keep previous last value (already shifted in) */

    for (int iter = 0; iter < MPC_ITERS; iter++) {

        /* ── Forward rollout: integrate trajectory ── */
        double traj_x[MPC_H + 1], traj_y[MPC_H + 1];
        traj_x[0] = x0;
        traj_y[0] = y0;
        for (int h = 0; h < MPC_H; h++) {
            traj_x[h + 1] = traj_x[h] + mpc_u[id][h][0] * MPC_DT;
            traj_y[h + 1] = traj_y[h] + mpc_u[id][h][1] * MPC_DT;
        }

        /* ── Backward gradient accumulation ──
         *
         * Full gradient: ∂J/∂u_k = Σ_{h≥k} ∂C_h/∂p_h * ∂p_h/∂u_k * MPC_DT
         * Since ∂p_h/∂u_k = MPC_DT for all h ≥ k (single integrator),
         * we accumulate the spatial gradient backward and multiply by MPC_DT.
         *
         * grad_x[k] accumulates Σ_{h≥k} ∂C_h/∂px_h
         */
        double grad_x[MPC_H], grad_y[MPC_H];
        for (int h = 0; h < MPC_H; h++) grad_x[h] = grad_y[h] = 0.0;

        for (int h = 0; h < MPC_H; h++) {
            double px = traj_x[h + 1];
            double py = traj_y[h + 1];
            double dCx = 0.0, dCy = 0.0;

            /* ── Goal cost: C = KG*||p - goal||²  ── */
            dCx += MPC_KG * 2.0 * (px - goal_x);
            dCy += MPC_KG * 2.0 * (py - goal_y);

            /* ── Obstacle cost: C = KO*(1/r - 1/R)²  ── */
            for (int j = 0; j < obs_n; j++) {
                double rx = px - obs[j].x;
                double ry = py - obs[j].y;
                double r  = sqrt(rx * rx + ry * ry);   /* true distance */
                if (r < 1e-6) r = 1e-6;                /* guard singularity */

                if (r < MPC_KO_RADIUS) {
                    double inv_diff = 1.0 / r - 1.0 / MPC_KO_RADIUS;
                    double dC_dr    = -2.0 * MPC_KO * inv_diff / (r * r);
                    dCx += dC_dr * (rx / r);
                    dCy += dC_dr * (ry / r);
                }
            }

            /* ── Inter-drone separation cost: C = KD*(1/r - 1/Rd)²  ──
             *
             * Other drones are treated as moving obstacles.
             * We use their CURRENT positions as a conservative approximation
             * (they will also be moving away, so this slightly over-repels,
             * which is safe — better than under-repelling and colliding).
             */
            for (int k = 0; k < n_others; k++) {
                double rx = px - other_x[k];
                double ry = py - other_y[k];
                double r  = sqrt(rx * rx + ry * ry);
                if (r < 1e-6) r = 1e-6;

                if (r < MPC_KD_RADIUS) {
                    double inv_diff = 1.0 / r - 1.0 / MPC_KD_RADIUS;
                    double dC_dr    = -2.0 * MPC_KD * inv_diff / (r * r);
                    dCx += dC_dr * (rx / r);
                    dCy += dC_dr * (ry / r);
                }
            }

            /* Accumulate into all earlier control steps k ≤ h */
            for (int k = 0; k <= h; k++) {
                grad_x[k] += dCx;
                grad_y[k] += dCy;
            }
        }

        /* ── Gradient descent + circular velocity projection ── */
        for (int h = 0; h < MPC_H; h++) {
            /* ∂J/∂u_h = grad_x[h] * MPC_DT  (chain through integrator) */
            mpc_u[id][h][0] -= MPC_ALPHA * grad_x[h] * MPC_DT;
            mpc_u[id][h][1] -= MPC_ALPHA * grad_y[h] * MPC_DT;

            /* Project onto circular velocity constraint ||u|| ≤ MPC_VEL_MAX */
            double vmag = sqrt(mpc_u[id][h][0] * mpc_u[id][h][0] +
                               mpc_u[id][h][1] * mpc_u[id][h][1]);
            if (vmag > MPC_VEL_MAX) {
                mpc_u[id][h][0] *= MPC_VEL_MAX / vmag;
                mpc_u[id][h][1] *= MPC_VEL_MAX / vmag;
            }
        }
    }

    *out_vx = mpc_u[id][0][0];
    *out_vy = mpc_u[id][0][1];
}

/* ──────────────────────────────────────────────
   Formation offsets  (index 0 = leader/centroid)
   ────────────────────────────────────────────── */
static double formation_offset[MAX_DRONES][2] = {
    {  0.0,  0.0 },
    { -1.5, -1.0 },
    {  1.5, -1.0 },
    /* add more drones here */
};

/* ══════════════════════════════════════════════
   MAIN
   ══════════════════════════════════════════════ */
int main(void) {

    wb_robot_init();
    int ts = (int)wb_robot_get_basic_time_step();
    double dt = ts / 1000.0;

    /* emitter */
    WbDeviceTag tx = wb_robot_get_device("tx");
    wb_emitter_set_channel(tx, 1);

    /* drone nodes */
    WbNodeRef drone_node[MAX_DRONES] = {0};
    int N = 0;
    for (int i = 1; i <= MAX_DRONES; i++) {
        char def[16];
        sprintf(def, "CF%d", i);
        WbNodeRef n = wb_supervisor_node_get_from_def(def);
        if (!n) continue;
        drone_node[N++] = n;
    }

    /* goal */
    double goal_x = 0.0;
    double goal_y = 35.0;

    /* ── Open CSV log files ── */
    FILE *log_drone = fopen(LOG_DRONE_PATH, "w");
    if (!log_drone)
        printf("[supervisor] WARNING: could not open drone log at %s\n",
               LOG_DRONE_PATH);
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

    /* Obstacle log: written once at startup (static scene).
       Columns: obstacle_id, pos_x, pos_y, radius              */
    FILE *log_obs = fopen(LOG_OBSTACLE_PATH, "w");
    

    /* state */
    swarm_state_t swarm_state    = STATE_CONSENSUS;
    swarm_state_t prev_state     = STATE_CONSENSUS;
    double        state_entry_time = 0.0;   /* time we entered current state */

    /* ADMM variables */
    double z_x = 0.0, z_y = 0.0;
    double u_x[MAX_DRONES]; memset(u_x, 0, sizeof(u_x));
    double u_y[MAX_DRONES]; memset(u_y, 0, sizeof(u_y));
    int admm_initialized = 0;

    /* MPC sequences – zero-init */
    memset(mpc_u, 0, sizeof(mpc_u));

    /* stagnation – zero-init */
    memset(prev_px,        0, sizeof(prev_px));
    memset(prev_py,        0, sizeof(prev_py));
    memset(stagnation_time, 0, sizeof(stagnation_time));

    /* ────────────────────────────────────────
       MAIN LOOP
       ──────────────────────────────────────── */
    while (wb_robot_step(ts) != -1) {

        update_obstacles();
        static int obs_log_written = 0;
if (!obs_log_written && log_obs) {

    // WRITE CSV HEADER
    fprintf(log_obs, "obstacle_id,pos_x,pos_y,radius\n");

    for (int i = 0; i < obs_n; i++) {
        fprintf(log_obs, "%d,%.4f,%.4f,%.4f\n",
                i + 1, obs[i].x, obs[i].y, obs[i].r0);
    }

    fflush(log_obs);
    fclose(log_obs);

    obs_log_written = 1;

    printf("[supervisor] Obstacle log written to %s (%d obstacles)\n",
           LOG_OBSTACLE_PATH, obs_n);
}
        /* ── 1. Read positions & yaws ── */
        double px[MAX_DRONES], py[MAX_DRONES], yaw[MAX_DRONES];
        for (int i = 0; i < N; i++) {
            const double *p = wb_supervisor_node_get_position(drone_node[i]);
            px[i] = p[0];
            py[i] = p[1];
            const double *R = wb_supervisor_node_get_orientation(drone_node[i]);
            yaw[i] = atan2(R[3], R[0]);
        }

        /* ── 2. Stagnation check ── */
        int any_stuck = 0;
        for (int i = 0; i < N; i++) {
            double vx_e  = (px[i] - prev_px[i]) / dt;
            double vy_e  = (py[i] - prev_py[i]) / dt;
            double speed = sqrt(vx_e * vx_e + vy_e * vy_e);
            prev_px[i]   = px[i];
            prev_py[i]   = py[i];

            double dg = sqrt((goal_x - px[i]) * (goal_x - px[i]) +
                             (goal_y - py[i]) * (goal_y - py[i]));

            if (speed < STAG_SPEED_THRESH && dg > STAG_GOAL_MARGIN)
                stagnation_time[i] += dt;
            else
                stagnation_time[i]  = 0.0;

            if (stagnation_time[i] > STAG_TIME_THRESH)
                any_stuck = 1;
        }

        /* ── 3. Centroid / formation geometry ── */
        /* Centroid of current drone positions */
        double cx = 0.0, cy_pos = 0.0;
        for (int i = 0; i < N; i++) { cx += px[i]; cy_pos += py[i]; }
        cx /= N; cy_pos /= N;

        /*
         * Formation error: measure how well drones hold their offsets
         * relative to the ACTUAL centroid (cx,cy), not the ADMM z.
         * This decouples formation quality from where z currently is,
         * preventing the moving-z-target from causing false loose readings.
         */
        double formation_error = 0.0;
        for (int i = 0; i < N; i++) {
            double ex = px[i] - (cx + formation_offset[i][0]);
            double ey = py[i] - (cy_pos + formation_offset[i][1]);
            formation_error += sqrt(ex * ex + ey * ey);
        }
        formation_error /= N;

        /* Centroid-blocked flag (use z in LATCH, actual centroid otherwise) */
        double check_x = (swarm_state == STATE_LATCH) ? z_x : cx;
        double check_y = (swarm_state == STATE_LATCH) ? z_y : cy_pos;
        int centroid_blocked = 0;
        for (int j = 0; j < obs_n; j++) {
            double rx = check_x - obs[j].x;
            double ry = check_y - obs[j].y;
            if (sqrt(rx * rx + ry * ry) < BLOCK_RADIUS) {
                centroid_blocked = 1;
                break;
            }
        }

        /* All-clear flag: every drone farther than CLEAR_RADIUS */
        int all_clear = 1;
        for (int i = 0; i < N && all_clear; i++)
            for (int j = 0; j < obs_n; j++) {
                double rx = px[i] - obs[j].x;
                double ry = py[i] - obs[j].y;
                if (sqrt(rx * rx + ry * ry) < CLEAR_RADIUS) {
                    all_clear = 0;
                    break;
                }
            }

        /* ── 4. STATE TRANSITIONS  (one decision per timestep) ── */
        swarm_state_t next_state  = swarm_state;
        double        now         = wb_robot_get_time();
        double        time_in_state = now - state_entry_time;

        switch (swarm_state) {

            case STATE_CONSENSUS:
                /* Re-initialize ADMM centroid each time we enter CONSENSUS */
                if (!admm_initialized) {
                    z_x = cx; z_y = cy_pos;
                    memset(u_x, 0, sizeof(u_x));
                    memset(u_y, 0, sizeof(u_y));
                    admm_initialized = 1;
                }
                /* Must dwell long enough for ADMM to actually converge,
                   AND formation must be tight before latching */
                if (time_in_state >= CONSENSUS_DWELL && formation_error < FORM_THRESH)
                    next_state = STATE_LATCH;
                break;

            case STATE_LATCH:
                if (centroid_blocked || any_stuck)
                    next_state = STATE_MPC_ESCAPE;
                /* Only return to CONSENSUS if formation is genuinely loose
                   AND we have been in LATCH long enough (not a transient spike) */
                else if (time_in_state >= LATCH_DWELL && formation_error > LOOSE_THRESH)
                    next_state = STATE_CONSENSUS;
                break;

            case STATE_MPC_ESCAPE:
                if (all_clear)
                    next_state = STATE_RELAX;
                break;

            case STATE_RELAX:
                if (centroid_blocked)
                    next_state = STATE_MPC_ESCAPE;
                /* After the dwell, always return to CONSENSUS regardless of
                   formation error — drones are scattered after an escape so
                   formation_error will be high. Let CONSENSUS re-converge them.
                   The centroid must also not be blocked before we re-group. */
                else if (time_in_state >= RELAX_DWELL)
                    next_state = STATE_CONSENSUS;
                break;
        }

        /* Commit transition */
        if (next_state != swarm_state) {
            printf("[%.2f] %s → %s  (formation_err=%.3f)\n",
                   wb_robot_get_time(),
                   state_name(swarm_state),
                   state_name(next_state),
                   formation_error);
            fflush(stdout);

            if (next_state == STATE_CONSENSUS) {
                /* Always reset ADMM when re-entering CONSENSUS —
                   z and duals are stale after any escape/relax cycle */
                admm_initialized = 0;
            }
            if (next_state == STATE_RELAX) {
                /* Clear stagnation on entry to RELAX so drones get a
                   fresh count — they just escaped, old timers are invalid */
                memset(stagnation_time, 0, sizeof(stagnation_time));
            }
            /* Reset MPC warm-start on entry — stale escape velocities
               from a previous run will corrupt the first rollout otherwise */
            if (next_state == STATE_MPC_ESCAPE) {
                memset(mpc_u, 0, sizeof(mpc_u));
            }
            swarm_state      = next_state;
            state_entry_time = wb_robot_get_time();
        }

        /* ── 5. STATE ACTIONS ── */

        /* ─── CONSENSUS: run C-ADMM, drive drones toward formation ─── */
        if (swarm_state == STATE_CONSENSUS) {

            /* ADMM x-update (proximal minimisation per drone) */
            double new_xi_x[MAX_DRONES], new_xi_y[MAX_DRONES];
            for (int i = 0; i < N; i++) {
                /* drone's "consensus variable" = position - offset */
                double pi_x = px[i] - formation_offset[i][0];
                double pi_y = py[i] - formation_offset[i][1];

                /*  x_i = argmin_x { ||x - p_i||^2 + rho/2 ||x - z + u_i||^2 }
                 *       = (p_i + rho*(z - u_i)) / (1 + rho)                    */
                new_xi_x[i] = (pi_x + RHO * (z_x - u_x[i])) / (1.0 + RHO);
                new_xi_y[i] = (pi_y + RHO * (z_y - u_y[i])) / (1.0 + RHO);
            }

            /* ADMM z-update: z = mean(x_i + u_i)  */
            double sum_x = 0.0, sum_y = 0.0;
            for (int i = 0; i < N; i++) {
                sum_x += new_xi_x[i] + u_x[i];
                sum_y += new_xi_y[i] + u_y[i];
            }
            z_x = sum_x / N;
            z_y = sum_y / N;

            /* ADMM u-update (dual): u_i += x_i - z  (with NEW z) */
            for (int i = 0; i < N; i++) {
                u_x[i] += new_xi_x[i] - z_x;
                u_y[i] += new_xi_y[i] - z_y;
            }
        }

        /* ─── LATCH: move centroid z toward goal with APF ─── */
        if (swarm_state == STATE_LATCH) {
            double Fzx = KA_Z * (goal_x - z_x);
            double Fzy = KA_Z * (goal_y - z_y);
            clamp2(&Fzx, &Fzy, Z_VMAX);
            z_x += Fzx * dt;
            z_y += Fzy * dt;
        }

        /* ── 6. COMPUTE & SEND VELOCITY COMMANDS + LOG ── */
        for (int i = 0; i < N; i++) {
            double x = px[i];
            double y = py[i];
            double vx_body = 0.0, vy_body = 0.0;

            /* Force components logged separately */
            double Fx_attr = 0.0, Fy_attr = 0.0;   /* attraction only  */
            double Fx_rep  = 0.0, Fy_rep  = 0.0;   /* repulsion only   */
            double Fx_net  = 0.0, Fy_net  = 0.0;   /* net (attr+rep)   */

            if (swarm_state == STATE_MPC_ESCAPE) {
                /* ── Real MPC: outputs world-frame velocity directly ── */
                double other_x[MAX_DRONES], other_y[MAX_DRONES];
                int n_others = 0;
                for (int k = 0; k < N; k++) {
                    if (k == i) continue;
                    other_x[n_others] = px[k];
                    other_y[n_others] = py[k];
                    n_others++;
                }

                double vx_w, vy_w;
                mpc_solve(i, x, y, goal_x, goal_y,
                          other_x, other_y, n_others,
                          &vx_w, &vy_w);

                /* MPC velocity IS the net force equivalent */
                Fx_net = vx_w;
                Fy_net = vy_w;

                double cy = cos(yaw[i]), sy = sin(yaw[i]);
                vx_body =  vx_w * cy + vy_w * sy;
                vy_body = -vx_w * sy + vy_w * cy;
                clamp2(&vx_body, &vy_body, MAX_VEL);

            } else {
                /* ── APF for CONSENSUS / LATCH / RELAX ── */
                double goal_i_x, goal_i_y;
                double ka_eff, kr_eff, r0_eff;

                if (swarm_state == STATE_RELAX) {
                    goal_i_x = goal_x;
                    goal_i_y = goal_y;
                    ka_eff   = KA_IND;
                    kr_eff   = KR_IND;
                    r0_eff   = R0_IND;
                } else {
                    goal_i_x = z_x + formation_offset[i][0];
                    goal_i_y = z_y + formation_offset[i][1];
                    ka_eff   = KA_FORM;
                    kr_eff   = KR_FORM;
                    r0_eff   = OBS_R0;
                }

                double dxg = goal_i_x - x;
                double dyg = goal_i_y - y;

                /* Attenuate attraction near obstacle */
                for (int j = 0; j < obs_n; j++) {
                    double rx = x - obs[j].x;
                    double ry = y - obs[j].y;
                    if (sqrt(rx * rx + ry * ry) < KA_NEAR_RADIUS)
                        ka_eff *= KA_SCALE_NEAR;
                }

                /* Attraction force */
                Fx_attr = ka_eff * dxg;
                Fy_attr = ka_eff * dyg;

                /* Repulsion force */
                for (int j = 0; j < obs_n; j++) {
                    double rx = x - obs[j].x;
                    double ry = y - obs[j].y;
                    double r  = sqrt(rx * rx + ry * ry);
                    if (r < r0_eff && r > 1e-5) {
                        double common = kr_eff * (1.0 / r - 1.0 / r0_eff) / (r * r);
                        Fx_rep += common * (rx / r);
                        Fy_rep += common * (ry / r);
                    }
                }

                Fx_net = Fx_attr + Fx_rep;
                Fy_net = Fy_attr + Fy_rep;

                clamp2(&Fx_net, &Fy_net, FORCE_CLAMP);

                double cy = cos(yaw[i]), sy = sin(yaw[i]);
                vx_body =  Fx_net * cy + Fy_net * sy;
                vy_body = -Fx_net * sy + Fy_net * cy;

                double scale = (swarm_state == STATE_RELAX) ? VEL_SCALE_RELAX
                                                             : VEL_SCALE_FORM;
                vx_body *= scale;
                vy_body *= scale;
                clamp2(&vx_body, &vy_body, MAX_VEL);
            }

            /* ── Send command ── */
            CmdMsg msg;
            msg.id       = i + 1;
            msg.state    = (int)swarm_state;
            msg.vx       = (float)vx_body;
            msg.vy       = (float)vy_body;
            msg.yaw_rate = 0.0f;
            msg.z        = Z_DES;
            wb_emitter_send(tx, &msg, sizeof(msg));

            /* ── Log drone row ── */
            if (log_drone) {
                double vx_est = (px[i] - prev_px[i]) / dt;
                double vy_est = (py[i] - prev_py[i]) / dt;
                double dist_goal = sqrt((goal_x - x) * (goal_x - x) +
                                        (goal_y - y) * (goal_y - y));
                fprintf(log_drone,
                        "%.3f,%d,%s,"       /* time, id, state          */
                        "%.4f,%.4f,"        /* pos_x, pos_y             */
                        "%.4f,%.4f,"        /* vel_x, vel_y (estimated) */
                        "%.4f,%.4f,"        /* Fx_attr, Fy_attr         */
                        "%.4f,%.4f,"        /* Fx_rep,  Fy_rep          */
                        "%.4f,%.4f,"        /* Fx_net,  Fy_net          */
                        "%.4f,%.4f,"        /* cmd_vx,  cmd_vy          */
                        "%.4f,"             /* formation_error          */
                        "%.4f\n",           /* dist_to_goal             */
                        wb_robot_get_time(), i + 1, state_name(swarm_state),
                        x, y,
                        vx_est, vy_est,
                        Fx_attr, Fy_attr,
                        Fx_rep,  Fy_rep,
                        Fx_net,  Fy_net,
                        vx_body, vy_body,
                        formation_error,
                        dist_goal);
            }
        }

        /* Flush drone log every timestep so data survives a crash */
        if (log_drone) fflush(log_drone);

        prev_state = swarm_state;   /* for next-loop comparison if needed */
    }

    if (log_drone) {
        fflush(log_drone);
        fclose(log_drone);
        printf("[supervisor] Drone log written to %s\n", LOG_DRONE_PATH);
    }
    wb_robot_cleanup();
    return 0;
}