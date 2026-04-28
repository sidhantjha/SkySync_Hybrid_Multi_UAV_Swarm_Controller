#ifndef SWARM_MSG_H
#define SWARM_MSG_H

typedef struct {
  int id;          // drone ID: 1,2,3,...
  int state;
  float vx;        // desired forward velocity (body frame) [m/s]
  float vy;        // desired left velocity (body frame) [m/s]
  float yaw_rate;  // desired yaw rate [rad/s]
  float z;         // desired altitude [m]
} CmdMsg;

#endif
