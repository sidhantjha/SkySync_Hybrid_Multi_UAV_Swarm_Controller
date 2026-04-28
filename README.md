# SkySync — Hybrid APF-ADMM-MPC Multi-UAV Swarm Controller

**Published at AIAA Region III Student Conference, University of Michigan, 2025**  
Agarwal · **Jha** · Harris · Kashid · Choksi  
University of Illinois at Urbana-Champaign

---

## Overview

SkySync is a decentralized multi-UAV swarm control framework that integrates three complementary algorithms through a supervisory state machine:

- **APF** (Artificial Potential Fields) — reactive obstacle avoidance and goal-directed navigation
- **C-ADMM** (Consensus ADMM) — decentralized formation establishment without a centralized controller
- **MPC** (Model Predictive Control) — receding-horizon obstacle escape when APF stagnates

The key design insight is separation of responsibilities: each algorithm handles what it does best, and a supervisory state machine delegates control authority based on swarm conditions.

---
## Demo

<!-- Row 1: Full-width GIF -->
<p align="center">
  <img src="hybrid_model_demo.gif" width="80%"/>
  <br/>
  <em>Hybrid APF-ADMM-MPC: full mission with supervisor state transitions</em>
</p>

---

<!-- Row 2: Two GIFs side by side -->
<p align="center">
  <img src="apf_demo.gif" width="48%"/>
  &nbsp;
  <img src="c_admm_demo.gif" width="48%"/>
  <br/>
  <em>Left: APF standalone — stagnation in local minima &nbsp;&nbsp;&nbsp; Right: C-ADMM : Consistent Formation Control</em>
</p>

---

<!-- Row 3: Static image full width -->
<p align="center">
  <img src="skysync_demo1.png" width="80%"/>
  <br/>
  <em>Preview of Obstacles Used for Testing</em>
</p>

---

## Results

| Metric | APF | C-ADMM | MPC | **Hybrid** |
|---|---|---|---|---|
| Mission Success Rate | 60.0% | 100%* | 100% | **80.0%** |
| Collision Rate (inc/min) | 1.45 | 0.00 | 0.41 | **0.43** |
| Avg. Mission Time (s) | 36.8 | 19.1 | 235.9 | **180.4** |
| Obstacle Penetrations | yes | — | 5 trials | **zero** |
| Avg. Formation Error (m) | — | 2.40 | — | **0.697** |

*C-ADMM tested on formation convergence only — no goal-directed navigation capability

**80 total simulation trials (20 per algorithm) in Webots with randomized obstacle configurations.**

The hybrid achieves a **33.3% improvement in mission success** and **70.4% reduction in collision rate** over standalone APF, with zero obstacle penetrations across all 20 trials.

---

## Architecture

### Supervisory State Machine
CONSENSUS → LATCH → MPC_ESCAPE → UNLATCH → CONSENSUS

| State | Active Controller | Trigger to Exit |
|---|---|---|
| CONSENSUS | C-ADMM | Formation error < 0.8 m |
| LATCH | APF (centroid) | Obstacle within 3.0 m OR stagnation |
| MPC_ESCAPE | MPC (per-drone) | All drones clear 9.0 m from obstacles |
| UNLATCH | APF (individual) | Formation error < 0.8 m |

### Algorithm Roles

**APF** computes trajectories by superimposing attractive forces toward goal waypoints and repulsive forces from obstacles and neighboring agents. Primary limitation: susceptibility to local potential minima where forces balance and agents stagnate.

**C-ADMM** coordinates formation by having each agent minimize a local objective while converging to a shared global variable — no centralized controller required. Each drone broadcasts its scaled estimate to neighbors and tracks its offset from the consensus centroid.

**MPC** runs an independent receding-horizon optimizer per drone (H=8 steps, 20 gradient descent iterations) minimizing a cost function balancing goal attraction, obstacle proximity, and inter-drone separation. Reserved exclusively for obstacle escape where computational cost is justified.

---

## Simulation Environment

- **Platform:** Webots + Crazyflie 2.1+ quadrotors
- **Arena:** 25 × 500 m with 10 cylindrical obstacles (r = 0.5 m), randomized per trial
- **Formation:** 3-UAV equilateral triangle, circumradius R = 0.60 m
- **Goal:** Fixed waypoint at (0, 35) m
- **Success criterion:** All drones enter 1.0 m arrival radius at speed < 2.0 m/s for 3.0 s

---

## Key Parameters

| Parameter | Value | Description |
|---|---|---|
| ε_form | 0.8 m | Formation convergence threshold |
| r_block | 3.0 m | MPC escape trigger radius |
| r_clear | 9.0 m | MPC escape exit radius |
| N_MPC | 8 steps | MPC prediction horizon |
| Q_p / Q_v / R_u | 18.0 / 4.0 / 0.15 | MPC cost weights |
| W_obs / W_drone | 80.0 / 14.0 | MPC barrier penalty weights |

---

## Paper

📄 **[Toward Real-World Swarm Deployment: A Hybrid APF-ADMM-MPC Control Architecture for Path Planning in Multi-UAV Systems](Toward_Real_World_Swarm_Deployment__A_Hybrid_APF_ADMM_MPC_Control_Architecture_for_Path_Planning_in_Multi_UAV_Systems (1).pdf)**  
AIAA Region III Student Conference, University of Michigan, 2025

---

## Future Work

- Increase r_block and extend t_consensus to eliminate unlatched-escape failures
- Replace soft barrier penalties with hard constraint enforcement in MPC
- Dynamic (moving) obstacles
- Scale beyond 3 agents
- Multi-swarm coordination
- Hardware deployment on Crazyflie 2.1+

---

## Part of Project Lumyn

SkySync is one of three active sub-projects under **Project Lumyn**, a multi-UAV autonomy initiative at AIAA UIUC.

- **SkySync** — swarm formation and obstacle-aware navigation (this repo)
- **AutoDock** — autonomous precision landing and charging
- **EchoNav** — obstacle-aware navigation stack

---

*Developed at the University of Illinois at Urbana-Champaign under Project Lumyn, AIAA at UIUC.*
