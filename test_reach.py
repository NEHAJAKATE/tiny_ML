import numpy as np
import math
from gui_control_nn import NNController
from simulation_threaded import ThreadedRobotSimulation
import time

sim = ThreadedRobotSimulation()
sim.start()
controller = NNController(sim)
time.sleep(2)

x = 250
y = 0
z = 350
roll = 0
pitch = 25
yaw = 0

pos_m = np.array([x, y, z]) / 1000.0
r_r = math.radians(roll)
p_r = math.radians(pitch)
y_r = math.radians(yaw)

cr, sr = math.cos(r_r), math.sin(r_r)
cp, sp = math.cos(p_r), math.sin(p_r)
cy, sy = math.cos(y_r), math.sin(y_r)

Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        
R_target = Rz @ Ry @ Rx

controller.solve_and_apply(pos_m, R_target)
time.sleep(0.5)

for _ in range(10):
    time.sleep(0.1)
    res = controller.solve_and_apply(pos_m, R_target)

with open("reach_log_clean.txt", "w") as f:
    f.write(f"Reachable: {res['reachable']}\n")
    f.write(f"Pos error: {res['pos_error_mm']:.2f}\n")
    f.write(f"Ori error: {res['ori_error_deg']:.2f}\n")

sim.close()
