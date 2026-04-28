#ifndef PID_CONTROLLER_H
#define PID_CONTROLLER_H

// ========================================================
//  STRUCT DEFINITIONS (required before function prototypes)
// ========================================================

typedef struct {
  double roll;
  double pitch;
  double yaw_rate;
  double altitude;
  double vx;
  double vy;
} actual_state_t;

typedef struct {
  double roll;
  double pitch;
  double yaw_rate;
  double altitude;
  double vx;
  double vy;
} desired_state_t;

typedef struct {
  double kp_att_y;
  double kd_att_y;
  double kp_att_rp;
  double kd_att_rp;
  double kp_vel_xy;
  double kd_vel_xy;
  double kp_z;
  double ki_z;
  double kd_z;
} gains_pid_t;

typedef struct {
  double roll;
  double pitch;
  double yaw;
  double altitude;
} control_commands_t;

typedef struct {
  double m1;
  double m2;
  double m3;
  double m4;
} motor_power_t;

// ========================================================
//  UTILITY
// ========================================================
float constrain(float value, float minVal, float maxVal);

// ========================================================
//  INITIALIZATION
// ========================================================
void init_pid_attitude_fixed_height_controller();

// ========================================================
//  MAIN PID CONTROLLERS
// ========================================================
void pid_attitude_fixed_height_controller(actual_state_t actual_state,
                                          const desired_state_t *desired_state,
                                          gains_pid_t gains_pid,
                                          double dt,
                                          motor_power_t *motorCommands);

void pid_velocity_fixed_height_controller(actual_state_t actual_state,
                                          desired_state_t *desired_state,
                                          gains_pid_t gains_pid,
                                          double dt,
                                          motor_power_t *motorCommands);

// ========================================================
//  INTERNAL CONTROLLERS
// ========================================================
void pid_fixed_height_controller(actual_state_t actual_state,
                                 const desired_state_t *desired_state,
                                 gains_pid_t gains_pid,
                                 double dt,
                                 control_commands_t *control_commands);

void pid_attitude_controller(actual_state_t actual_state,
                             const desired_state_t *desired_state,
                             gains_pid_t gains_pid,
                             double dt,
                             control_commands_t *control_commands);

void pid_horizontal_velocity_controller(actual_state_t actual_state,
                                        desired_state_t *desired_state,
                                        gains_pid_t gains_pid,
                                        double dt);

void motor_mixing(control_commands_t control_commands,
                  motor_power_t *motorCommands);

#endif
