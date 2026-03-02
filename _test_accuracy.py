import sys, types, io
sys.path.insert(0, '.')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.modules.setdefault('pybullet',      types.ModuleType('pybullet'))
sys.modules.setdefault('pybullet_data', types.ModuleType('pybullet_data'))

import numpy as np, math

class FakeSim:
    def set_joint_angles(self, q): pass

from kinematics import (forward_kinematics, JOINT_LIMITS, HOME_CONFIG, log_SO3)
from gui_control_nn import NNController, DLS_MAX_ITERS, DLS_POS_TOL

print("Loading Fake Controller...")
ctrl = NNController(FakeSim())
has_gpu = ctrl.use_gpu

if not has_gpu:
    print("WARNING: ENABLE_GPU is false or PyTorch unsupported. Cannot run comparison test!")
    sys.exit(0)

np.random.seed(2024)
N = 1000

print(f"Testing {N} random reachable targets. CPU vs GPU Math Deviations...")
print(f"DLS: max_iters={DLS_MAX_ITERS}, tol={DLS_POS_TOL*1000:.1f}mm\n")

max_pos_diff_mm = 0.0
max_ori_diff_deg = 0.0
passes_cpu = 0
passes_gpu = 0

for i in range(N):
    # Generate reachable target via FK from random q (within limits, away from singularities)
    q_true = np.random.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
    # Keep J2/J3 in upper half to avoid singularities
    q_true[1] = np.random.uniform(0.1, np.pi/2)
    q_true[2] = np.random.uniform(-np.pi/2, 0.1)

    T_true = forward_kinematics(q_true)
    p_tgt  = T_true[:3, 3]
    R_tgt  = T_true[:3, :3]

    # CPU Execute
    ctrl.use_gpu = False
    r_cpu = ctrl.solve_and_apply(p_tgt, R_tgt)
    
    # GPU Execute
    ctrl.use_gpu = True
    r_gpu = ctrl.solve_and_apply(p_tgt, R_tgt)
    
    if r_cpu['pos_error_mm'] < 1.0: passes_cpu += 1
    if r_gpu['pos_error_mm'] < 1.0: passes_gpu += 1
    
    # Float precision drift metrics
    pos_diff = np.linalg.norm(r_cpu['q_final'] - r_gpu['q_final'])
    max_pos_diff_mm = max(max_pos_diff_mm, abs(r_cpu['pos_error_mm'] - r_gpu['pos_error_mm']))
    max_ori_diff_deg = max(max_ori_diff_deg, abs(r_cpu['ori_error_deg'] - r_gpu['ori_error_deg']))
    
    if (i+1) % 100 == 0:
        print(f"  [{i+1:4d}/{N}] Max Pos Drift: {max_pos_diff_mm:.5f}mm | Max Ori Drift: {max_ori_diff_deg:.5f}deg")

print()
print("=" * 55)
print(f"  CPU/GPU DEVIATION RESULTS over {N} batches")
print(f"  Max Position Diff : {max_pos_diff_mm:.5f} mm")
print(f"  Max Orient   Diff : {max_ori_diff_deg:.5f} deg")
print(f"  CPU Passes        : {passes_cpu}/{N}")
print(f"  GPU Passes        : {passes_gpu}/{N}")
print("=" * 55)

ok = max_pos_diff_mm < 0.01 and max_ori_diff_deg < 0.02
if passes_cpu != passes_gpu: ok = False

print(f"Regression Test Status: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
