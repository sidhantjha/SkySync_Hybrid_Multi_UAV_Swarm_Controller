from controller import Supervisor
import random
import math

supervisor = Supervisor()
timestep = int(supervisor.getBasicTimeStep())

robot_defs = ["ROBOT1", "ROBOT2", "ROBOT3", "ROBOT4", "ROBOT5", "ROBOT6", "ROBOT7", "ROBOT8", "ROBOT9", "ROBOT10"]

# Spawn area in XY plane
xmin, xmax = -8, 8
ymin, ymax = -20.0, 20.0

# Z stays fixed (height)
z_fixed = 0.05

min_distance = 1
max_attempts = 200


def random_position():
    x = random.uniform(xmin, xmax)
    y = random.uniform(ymin, ymax)
    return [x, y, z_fixed]


def valid_position(pos, others):
    for o in others:
        dx = pos[0] - o[0]
        dy = pos[1] - o[1]
        dist = math.sqrt(dx * dx + dy * dy)
        if dist < min_distance:
            return False
    return True


positions = []

for name in robot_defs:

    node = supervisor.getFromDef(name)

    if node is None:
        print("Robot not found:", name)
        continue

    placed = False

    for _ in range(max_attempts):
        pos = random_position()

        if valid_position(pos, positions):
            positions.append(pos)
            placed = True
            break

    if not placed:
        print("Failed to place", name)
        continue

    print("Placing", name, "at", pos)

    translation = node.getField("translation")
    translation.setSFVec3f(pos)

    node.resetPhysics()


print("Spawn manager finished")

while supervisor.step(timestep) != -1:
    pass