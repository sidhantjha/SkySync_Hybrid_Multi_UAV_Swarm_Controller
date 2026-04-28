#include "pid_controller.h"
#include <math.h>

/************************************************************
 *  UTILITY
 ************************************************************/
float constrain(float value, float minVal, float maxVal) {
  if (value < minVal) return minVal;
  if (value > maxVal) return maxVal;
  return value;
}

/************************************************************
 *  PERSISTENT STATE (static variables)
 ************************************************************/
static double pastAltitudeError = 0.0;
static double pastPitchError = 0.0;
static double pastRollError  = 0.0;
static double pastYawRateError = 0.0;

static double pastVxError = 0.0;
static double pastVyError = 0.0;

static double altitudeIntegrator = 0.0;

/************************************************************
 *  INIT
 ************************************************************/
void init_pid_attitude_fixed_height_controller() {
  pastAltitudeError = 0.0;
  pastYawRateError  = 0.0;
  pastPitchError    = 0.0;
  pastRollError     = 0.0;
  pastVxError       = 0.0;
  pastVyError       = 0.0;
  altitudeIntegrator = 0.0;
}

/************************************************************
 *  SUBCONTROLLERS
 ************************************************************/
void pid_fixed_height_controller(actual_state_t actual_state,
                                 const desired_state_t *desired_state,
                                 gains_pid_t gains_pid,
                                 double dt,
                                 control_commands_t *cmds) {

  double altitudeError = desired_state->altitude - actual_state.altitude;
  double altitudeDerivative = (altitudeError - pastAltitudeError) / dt;

  altitudeIntegrator += altitudeError * dt;

  cmds->altitude =
      gains_pid.kp_z * constrain(altitudeError, -1.0, 1.0) +
      gains_pid.kd_z * altitudeDerivative +
      gains_pid.ki_z * altitudeIntegrator +
      48.0;

  pastAltitudeError = altitudeError;
}

void pid_attitude_controller(actual_state_t actual_state,
                             const desired_state_t *desired_state,
                             gains_pid_t gains_pid,
                             double dt,
                             control_commands_t *cmds) {

  double pitchError = desired_state->pitch - actual_state.pitch;
  double rollError  = desired_state->roll  - actual_state.roll;
  double yawError   = desired_state->yaw_rate - actual_state.yaw_rate;

  double pitchDer = (pitchError - pastPitchError) / dt;
  double rollDer  = (rollError  - pastRollError)  / dt;

  cmds->roll =
      gains_pid.kp_att_rp * constrain(rollError, -1.0, 1.0) +
      gains_pid.kd_att_rp * rollDer;

  cmds->pitch =
      -gains_pid.kp_att_rp * constrain(pitchError, -1.0, 1.0) -
       gains_pid.kd_att_rp * pitchDer;

  cmds->yaw =
      gains_pid.kp_att_y * constrain(yawError, -1.0, 1.0);

  pastPitchError = pitchError;
  pastRollError  = rollError;
  pastYawRateError = yawError;
}

void pid_horizontal_velocity_controller(actual_state_t actual_state,
                                        desired_state_t *desired_state,
                                        gains_pid_t gains_pid,
                                        double dt) {

  double vxErr = desired_state->vx - actual_state.vx;
  double vyErr = desired_state->vy - actual_state.vy;

  double vxDer = (vxErr - pastVxError) / dt;
  double vyDer = (vyErr - pastVyError) / dt;

  desired_state->pitch =
      gains_pid.kp_vel_xy * constrain(vxErr, -1.0, 1.0) +
      gains_pid.kd_vel_xy * vxDer;

  desired_state->roll =
      -gains_pid.kp_vel_xy * constrain(vyErr, -1.0, 1.0) -
       gains_pid.kd_vel_xy * vyDer;

  pastVxError = vxErr;
  pastVyError = vyErr;
}

/************************************************************
 *  MOTOR MIXING
 ************************************************************/
void motor_mixing(control_commands_t cmds, motor_power_t *motors) {
  motors->m1 = cmds.altitude - cmds.roll + cmds.pitch + cmds.yaw;
  motors->m2 = cmds.altitude - cmds.roll - cmds.pitch - cmds.yaw;
  motors->m3 = cmds.altitude + cmds.roll - cmds.pitch + cmds.yaw;
  motors->m4 = cmds.altitude + cmds.roll + cmds.pitch - cmds.yaw;
}

/************************************************************
 *  MAIN PID ENTRYPOINT
 ************************************************************/
void pid_velocity_fixed_height_controller(actual_state_t actual_state,
                                          desired_state_t *desired_state,
                                          gains_pid_t gains_pid,
                                          double dt,
                                          motor_power_t *motorCommands) {

  control_commands_t cmds;
  cmds.roll = cmds.pitch = cmds.yaw = cmds.altitude = 0.0;

  pid_horizontal_velocity_controller(actual_state, desired_state, gains_pid, dt);
  pid_fixed_height_controller(actual_state, desired_state, gains_pid, dt, &cmds);
  pid_attitude_controller(actual_state, desired_state, gains_pid, dt, &cmds);

  motor_mixing(cmds, motorCommands);
}
