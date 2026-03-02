"""
GUI Real-time Controller — Neural Network IK + High-Accuracy DLS
=================================================================
PERFORMANCE: IK computation runs in a BACKGROUND DAEMON THREAD.
The UI thread only reads the latest cached result — zero blocking.

Solver pipeline (background thread):
  1. NN warm-start  → q_seed
  2. DLS refinement → q_final  (adaptive damping, 200 iters max, 0.3 mm target)
  3. Multi-seed retry if err > 1 mm
  4. Closest-reachable fallback for out-of-workspace targets
"""
import numpy as np
import threading
import time
import os
from kinematics import (forward_kinematics, jacobian_numerical, log_SO3,
                         HOME_CONFIG, JOINT_LIMITS, BASE_HEIGHT, MAX_REACH,
                         forward_kinematics_pt, jacobian_numerical_pt, log_SO3_pt)

# Import ESP32 Serial Backend
try:
    from esp32_tinyml.serial_backend import ESP32TinyMLBackend
    ESP32_AVAILABLE = True
except ImportError:
    ESP32_AVAILABLE = False
    
ENABLE_GPU = False
try:
    import torch
    # Only enable the GPU PyTorch pathway if real CUDA hardware exists.
    # Otherwise, sticking to pure Numpy array processing is much faster for the CPU!
    if torch.cuda.is_available():
        ENABLE_GPU = True
except Exception:
    pass


# ─────────────────────────────────────────────────────────────────────────────
#  SOLVER PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────
DLS_MAX_ITERS    = 80
DLS_LAMBDA_INIT  = 0.005
DLS_LAMBDA_MAX   = 0.1
DLS_POS_TOL      = 3e-4      # 0.3 mm
DLS_ORI_TOL      = 5e-3      # ~0.3 deg
DLS_STEP_MAX     = 0.15
SMOOTH_ALPHA     = 0.08      # Lower alpha + continuous loop = extremely smooth gliding glide path!
PASS_THRESH_MM   = 1.0
CLOSEST_SEARCH_N = 20
TARGET_CHANGE_TOL = 0.0      # always re-solve when slider moves
ORI_WEIGHT       = 0.2
BACKTRACKS       = 3
ORI_PASS_DEG     = 1.0

_RETRY_CONFIGS = [
    HOME_CONFIG,
    np.array([0, 0, 0, 0, 0, 0], dtype=float),
    np.array([0, np.pi/4, -np.pi/4, 0, 0, 0], dtype=float),
    np.array([np.pi/2, np.pi/4, -np.pi/2, 0, 0, 0], dtype=float),
    np.array([-np.pi/2, np.pi/4, -np.pi/2, 0, 0, 0], dtype=float),
]


class NNController:
    """
    IK controller with a background solving thread.
    solve_and_apply() is non-blocking — it updates the target and
    returns the most recent cached solution immediately.
    """

    def __init__(self, sim):
        self.sim        = sim
        self.nn_network = None
        
        self.use_gpu = ENABLE_GPU
        self.dev = torch.device('cuda') if (self.use_gpu and torch.cuda.is_available()) else torch.device('cpu') if self.use_gpu else None
        
        self._load_nn()
        if self.use_gpu and self.nn_network:
            self.nn_network.enable_gpu(self.dev)
            
        # Optional: Switch backend if ESP32 connected
        self.use_esp32_backend = False # Set to True to enable TinyML Hardware Inference
        self.esp32 = None
        if ESP32_AVAILABLE:
            self.esp32 = ESP32TinyMLBackend()
            if self.use_esp32_backend and self.esp32.connect():
                print("[INFO] ESP32 TinyML Backend Active!")

        # Solve state (only written from background thread, except reset_to_home)
        self.q_prev     = HOME_CONFIG.copy()
        self.q_smoothed = HOME_CONFIG.copy()

        self._lock          = threading.Lock()
        self._tgt_pos       = np.array([0.3, 0.0, 0.35])
        self._tgt_R         = np.eye(3)
        self._last_pos      = None       # position that was last solved
        self._last_R        = None       # rotation that was last solved
        self._cached        = self._default_result()

        # Start background solver thread
        self._running = True
        self._thread  = threading.Thread(target=self._bg_loop,
                                          name="IKSolverThread",
                                          daemon=True)
        self._thread.start()

    # ──────────────────────────────────────────────────────────────────────────
    #  Public API
    # ──────────────────────────────────────────────────────────────────────────

    def solve_and_apply(self, position_m: np.ndarray,
                        R_target: np.ndarray) -> dict:
        """Non-blocking: update target, return latest cached result."""
        with self._lock:
            self._tgt_pos = position_m.copy()
            self._tgt_R   = R_target.copy()
            return dict(self._cached)

    def reset_to_home(self):
        with self._lock:
            self.q_prev     = HOME_CONFIG.copy()
            self.q_smoothed = HOME_CONFIG.copy()
            self._last_pos  = None        # force immediate re-solve
            self._last_R    = None
        self.sim.set_joint_angles(HOME_CONFIG)

    # ──────────────────────────────────────────────────────────────────────────
    #  Background IK loop  (daemon thread — never touches Qt)
    # ──────────────────────────────────────────────────────────────────────────

    def _bg_loop(self):
        while self._running:
            with self._lock:
                pos  = self._tgt_pos.copy()
                R    = self._tgt_R.copy()
                last_pos = self._last_pos
                last_R   = self._last_R

            # Only re-solve when the target has moved meaningfully (in pos or ori)
            need_solve = (last_pos is None or last_R is None or
                          np.linalg.norm(pos - last_pos) > TARGET_CHANGE_TOL or
                          np.linalg.norm(R - last_R) > 1e-4)

            if need_solve:
                if self.use_esp32_backend and self.esp32 and self.esp32.is_connected():
                    result = self._compute_esp32(pos, R)
                elif self.use_gpu:
                    result = self._compute_pt(pos, R)
                else:
                    result = self._compute(pos, R)
                
                with self._lock:
                    self._cached    = result
                    self._last_pos  = pos.copy()
                    self._last_R    = R.copy()
            else:
                # Target unchanged, check if we need to continue smoothing
                dist = np.linalg.norm(self.q_prev - self.q_smoothed)
                if dist > 1e-4:
                    self.q_smoothed = (1.0 - SMOOTH_ALPHA) * self.q_smoothed + SMOOTH_ALPHA * self.q_prev
                    self.sim.set_joint_angles(self.q_smoothed)
                time.sleep(0.002)   # idle: ~500 Hz loop, ultra-low latency

    # ──────────────────────────────────────────────────────────────────────────
    #  Full IK computation  (called only from background thread)
    # ──────────────────────────────────────────────────────────────────────────

    def _compute(self, position_m: np.ndarray, R_target: np.ndarray) -> dict:
        t0 = time.perf_counter()

        q_seed = self._nn_seed(position_m, R_target)
        tries = [q_seed] + [q.copy() for q in _RETRY_CONFIGS]

        best = None
        for q_try in tries:
            q_t, it_t, cv_t, cl_t, _ = self._dls_refine_full(
                q_try, position_m, R_target)
            T_fk = forward_kinematics(q_t)
            p_fk = T_fk[:3, 3]
            R_fk = T_fk[:3, :3]
            pos_err_mm = np.linalg.norm(position_m - p_fk) * 1000.0
            phi = log_SO3(R_target @ R_fk.T)
            ori_err_deg = np.degrees(np.linalg.norm(phi))

            ok = (cv_t
                  and pos_err_mm <= PASS_THRESH_MM
                  and ori_err_deg <= ORI_PASS_DEG)

            cand = (pos_err_mm, ori_err_deg, it_t, cv_t, cl_t, q_t)
            if best is None or cand[:2] < best[:2]:
                best = cand

            if ok:
                best = cand
                break

        pos_err_mm, ori_err_deg, iters, converged, clamped, q_ref = best
        reachable = (converged
                     and pos_err_mm <= PASS_THRESH_MM
                     and ori_err_deg <= ORI_PASS_DEG)

        if reachable:
            self.q_prev = q_ref.copy()
            self.q_smoothed = (1.0 - SMOOTH_ALPHA) * self.q_smoothed + SMOOTH_ALPHA * q_ref
            q_final = self.q_smoothed.copy()
            self.sim.set_joint_angles(q_final)
        else:
            q_final = self.q_prev.copy()
            self.sim.set_joint_angles(q_final)

        accuracy = 100.0 if reachable else 0.0

        t_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "q_seed":        q_seed,
            "q_final":       q_final,
            "q_seed_deg":    np.degrees(q_seed),
            "q_final_deg":   np.degrees(q_final),
            "iters":         iters,
            "lambda_":       DLS_LAMBDA_INIT,
            "solve_ms":      t_ms,
            "converged":     reachable,
            "clamped":       clamped,
            "pos_error_mm":  pos_err_mm,
            "ori_error_deg": ori_err_deg,
            "accuracy":      accuracy,
            "reachable":     reachable,
            "held":          (not reachable),
            "closest_snap":  False,
            "tgt_pos_m":     position_m.copy(),
            "tgt_R":         R_target.copy(),
            "status_msg":    ("OK" if reachable else "OUT OF RANGE — UNREACHABLE"),
        }

    # ──────────────────────────────────────────────────────────────────────────
    #  DLS Refinement
    # ──────────────────────────────────────────────────────────────────────────

    def _dls_refine_full(self, q_init, p_target, R_target, max_iters=None):
        if max_iters is None:
            max_iters = max(100, DLS_MAX_ITERS)

        q       = np.clip(q_init, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        clamped = False
        lam     = DLS_LAMBDA_INIT
        prev_e  = np.inf

        for iters in range(max_iters):
            T  = forward_kinematics(q)
            p  = T[:3, 3]; R  = T[:3, :3]
            dp = p_target - p
            phi = log_SO3(R_target @ R.T)

            pe = np.linalg.norm(dp); oe = np.linalg.norm(phi)
            if pe < DLS_POS_TOL and oe < DLS_ORI_TOL:
                return q, iters, True, clamped, pe * 1000.0

            te = pe + ORI_WEIGHT * oe

            err6 = np.concatenate([dp, ORI_WEIGHT * phi])
            J    = jacobian_numerical(q)
            J_w  = J.copy()
            J_w[3:, :] *= ORI_WEIGHT
            JJT  = J_w @ J_w.T
            try:
                dq = J_w.T @ np.linalg.solve(JJT + lam**2 * np.eye(6), err6)
            except np.linalg.LinAlgError:
                lam = min(lam * 4.0, DLS_LAMBDA_MAX); continue

            s = np.linalg.norm(dq)
            if s > DLS_STEP_MAX:
                dq = dq * (DLS_STEP_MAX / s)

            q_try = q + dq
            q_try = np.clip(q_try, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
            bt = 0
            while bt < BACKTRACKS:
                Tt  = forward_kinematics(q_try)
                pt  = Tt[:3, 3]; Rt = Tt[:3, :3]
                dpt = p_target - pt
                phit = log_SO3(R_target @ Rt.T)
                te_new = np.linalg.norm(dpt) + ORI_WEIGHT * np.linalg.norm(phit)
                if te_new <= te:
                    break
                q_try = q + 0.5 * (q_try - q)
                bt += 1
            q_c = np.clip(q_try, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
            if not np.allclose(q, q_c, atol=1e-8):
                clamped = True
            q = q_c
            if prev_e < np.inf:
                if te_new > prev_e * 1.02:
                    lam = min(lam * 1.8, DLS_LAMBDA_MAX)
                elif te_new < prev_e * 0.98:
                    lam = max(lam * 0.8, DLS_LAMBDA_INIT)
            prev_e = te_new

        T_f = forward_kinematics(q)
        return q, max_iters, False, clamped, \
               np.linalg.norm(p_target - T_f[:3, 3]) * 1000.0

    # ──────────────────────────────────────────────────────────────────────────
    #  ESP32 TinyML Compute (Serial Inference + Fallback)
    # ──────────────────────────────────────────────────────────────────────────
    
    def _compute_esp32(self, position_m: np.ndarray, R_target: np.ndarray) -> dict:
        t0 = time.perf_counter()
        
        # We need Roll Pitch Yaw in degrees for ESP32 since that's what we trained on
        import math
        sy = math.sqrt(R_target[0,0]**2 + R_target[1,0]**2)
        singular = sy < 1e-6
        if not singular:
            r = math.atan2(R_target[2,1], R_target[2,2])
            p = math.atan2(-R_target[2,0], sy)
            y = math.atan2(R_target[1,0], R_target[0,0])
        else:
            r = math.atan2(-R_target[1,2], R_target[1,1])
            p = math.atan2(-R_target[2,0], sy)
            y = 0
            
        rpy_deg = np.degrees([r, p, y])
        
        q_esp32 = self.esp32.predict_joints(position_m, rpy_deg)
        
        if q_esp32 is not None:
            # We got a prediction back in ~5-10ms.
            # Let's verify FK quickly
            T_fk = forward_kinematics(q_esp32)
            p_fk = T_fk[:3, 3]
            R_fk = T_fk[:3, :3]
            pos_err_mm = np.linalg.norm(position_m - p_fk) * 1000.0
            phi = log_SO3(R_target @ R_fk.T)
            ori_err_deg = np.degrees(np.linalg.norm(phi))
            
            # If the prediction is within 1mm, we accept it as "Converged" natively
            if pos_err_mm <= PASS_THRESH_MM and ori_err_deg <= ORI_PASS_DEG:
                reachable = True
                self.q_prev = q_esp32.copy()
                self.q_smoothed = (1.0 - SMOOTH_ALPHA) * self.q_smoothed + SMOOTH_ALPHA * q_esp32
                q_final = self.q_smoothed.copy()
                self.sim.set_joint_angles(q_final)
                
                t_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "q_seed":        q_esp32,
                    "q_final":       q_final,
                    "q_seed_deg":    np.degrees(q_esp32),
                    "q_final_deg":   np.degrees(q_final),
                    "iters":         1, # 1 Inference
                    "lambda_":       0.0,
                    "solve_ms":      t_ms,
                    "converged":     True,
                    "clamped":       False,
                    "pos_error_mm":  pos_err_mm,
                    "ori_error_deg": ori_err_deg,
                    "accuracy":      100.0,
                    "reachable":     True,
                    "held":          False,
                    "closest_snap":  False,
                    "tgt_pos_m":     position_m.copy(),
                    "tgt_R":         R_target.copy(),
                    "status_msg":    "OK (TinyML)",
                }
        
        # Fallback to PC mathematical solver if TinyML is unhappy or prediction is way off
        return self._compute(position_m, R_target)

    # ──────────────────────────────────────────────────────────────────────────
    #  Batched PyTorch DLS Compute (GPU)
    # ──────────────────────────────────────────────────────────────────────────
    
    def _compute_pt(self, position_m: np.ndarray, R_target: np.ndarray) -> dict:
        t0 = time.perf_counter()
        
        # 1. Gather all seeds to operate on them in parallel
        # Get raw numpy array from NN (if it supports raw seed return, else dummy)
        # We can construct the tries directly as tensors
        pos_t = torch.tensor(position_m, dtype=torch.float32, device=self.dev).unsqueeze(0)
        R_t = torch.tensor(R_target, dtype=torch.float32, device=self.dev).unsqueeze(0)
        
        # Pull batch seeds from NN natively on GPU if trained
        if self.nn_network and self.nn_network.trained and self.nn_network.use_gpu:
            q_seed_t, _ = self.nn_network.predict_with_seed_pt(pos_t, R_t)
            q_seed = q_seed_t.squeeze(0).cpu().numpy()
        else:
            q_seed = self._nn_seed(position_m, R_target)
            q_seed_t = torch.tensor(q_seed, dtype=torch.float32, device=self.dev).unsqueeze(0)
            
        retry_tensors = [torch.tensor(q, dtype=torch.float32, device=self.dev).unsqueeze(0) for q in _RETRY_CONFIGS]
        tries_t = torch.cat([q_seed_t] + retry_tensors, dim=0) # [B, 6]
        B = tries_t.shape[0]
        
        # Duplicate targets for batch sizes
        p_tgt_b = pos_t.repeat(B, 1)
        R_tgt_b = R_t.repeat(B, 1, 1)
        
        # 2. Run batched GPU DLS Refine
        q_final_b, iters_b, conv_b, clamp_b, err_b = self._dls_refine_full_pt(tries_t, p_tgt_b, R_tgt_b)
        
        # 3. Analyze batch results and extract the absolute best config
        # Pull final orientations back
        T_fk_b = forward_kinematics_pt(q_final_b)
        p_fk_b = T_fk_b[:, :3, 3]
        R_fk_b = T_fk_b[:, :3, :3]
        
        pos_err_mm_b = torch.norm(p_tgt_b - p_fk_b, dim=1) * 1000.0
        phi_b = log_SO3_pt(torch.bmm(R_tgt_b, R_fk_b.transpose(1, 2)))
        ori_err_deg_b = torch.rad2deg(torch.norm(phi_b, dim=1))
        
        ok_mask = conv_b & (pos_err_mm_b <= PASS_THRESH_MM) & (ori_err_deg_b <= ORI_PASS_DEG)
        
        best_idx = -1
        # Find first "OK"
        ok_indices = torch.nonzero(ok_mask).squeeze(-1)
        if ok_indices.numel() > 0:
            best_idx = ok_indices[0].item()
        else:
            # Fallback to absolute best positional error
            combined_err = pos_err_mm_b + ori_err_deg_b * 0.2
            best_idx = torch.argmin(combined_err).item()
            
        pos_err_mm = pos_err_mm_b[best_idx].item()
        ori_err_deg = ori_err_deg_b[best_idx].item()
        iters = iters_b[best_idx].item()
        converged = conv_b[best_idx].item()
        clamped = clamp_b[best_idx].item()
        q_ref = q_final_b[best_idx].cpu().numpy()
        
        reachable = (converged
                     and pos_err_mm <= PASS_THRESH_MM
                     and ori_err_deg <= ORI_PASS_DEG)

        if reachable:
            self.q_prev = q_ref.copy()
            self.q_smoothed = (1.0 - SMOOTH_ALPHA) * self.q_smoothed + SMOOTH_ALPHA * q_ref
            q_final = self.q_smoothed.copy()
            self.sim.set_joint_angles(q_final)
        else:
            q_final = self.q_prev.copy()
            self.sim.set_joint_angles(q_final)

        accuracy = 100.0 if reachable else 0.0

        t_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "q_seed":        q_seed,
            "q_final":       q_final,
            "q_seed_deg":    np.degrees(q_seed),
            "q_final_deg":   np.degrees(q_final),
            "iters":         iters,
            "lambda_":       DLS_LAMBDA_INIT,
            "solve_ms":      t_ms,
            "converged":     reachable,
            "clamped":       clamped,
            "pos_error_mm":  pos_err_mm,
            "ori_error_deg": ori_err_deg,
            "accuracy":      accuracy,
            "reachable":     reachable,
            "held":          (not reachable),
            "closest_snap":  False,
            "tgt_pos_m":     position_m.copy(),
            "tgt_R":         R_target.copy(),
            "status_msg":    ("OK" if reachable else "OUT OF RANGE — UNREACHABLE"),
        }

    def _dls_refine_full_pt(self, q_init_b, p_tgt_b, R_tgt_b, max_iters=None):
        """
        Batched GPU implementation of DLS refinement.
        Args:
            q_init_b: (B, 6)
            p_tgt_b:  (B, 3)
            R_tgt_b:  (B, 3, 3)
        Returns:
            q_b: (B, 6),
            iters_b: (B,),
            conv_b: (B,) bool,
            clamp_b: (B,) bool,
            pos_err_b: (B,)
        """
        B = q_init_b.shape[0]
        dev = q_init_b.device
        dtype = q_init_b.dtype
        if max_iters is None: max_iters = max(100, DLS_MAX_ITERS)

        LIMS = torch.tensor(JOINT_LIMITS, dtype=dtype, device=dev)
        q = torch.max(torch.min(q_init_b, LIMS[:, 1]), LIMS[:, 0])
        
        clamped = torch.zeros(B, dtype=torch.bool, device=dev)
        conv = torch.zeros(B, dtype=torch.bool, device=dev)
        iters_b = torch.full((B,), max_iters, dtype=torch.long, device=dev)
        
        lam = torch.full((B,), DLS_LAMBDA_INIT, dtype=dtype, device=dev)
        prev_e = torch.full((B,), float('inf'), dtype=dtype, device=dev)
        
        I6 = torch.eye(6, dtype=dtype, device=dev).unsqueeze(0).repeat(B, 1, 1)

        for step in range(max_iters):
            if conv.all(): break

            T = forward_kinematics_pt(q)
            p = T[:, :3, 3]
            R = T[:, :3, :3]
            
            dp = p_tgt_b - p
            phi = log_SO3_pt(torch.bmm(R_tgt_b, R.transpose(1, 2)))
            
            pe = torch.norm(dp, dim=1)
            oe = torch.norm(phi, dim=1)
            
            new_conv = (pe < DLS_POS_TOL) & (oe < DLS_ORI_TOL) & (~conv)
            if new_conv.any():
                iters_b[new_conv] = step
                conv[new_conv] = True
            
            te = pe + ORI_WEIGHT * oe
            
            err6 = torch.cat([dp, ORI_WEIGHT * phi], dim=1).unsqueeze(-1) # (B, 6, 1)
            J = jacobian_numerical_pt(q)
            J_w = J.clone()
            J_w[:, 3:, :] *= ORI_WEIGHT
            JJT = torch.bmm(J_w, J_w.transpose(1, 2))
            
            lam_mat = (lam**2).view(B, 1, 1) * I6
            
            # Linear solve
            # using torch.linalg.solve (batched)
            A = JJT + lam_mat
            try:
                # Add tiny epsilon to diagonal to prevent singular matrix errors mid-solve
                A = A + torch.eye(6, device=dev, dtype=dtype).unsqueeze(0) * 1e-6
                dq = torch.bmm(J_w.transpose(1, 2), torch.linalg.solve(A, err6)).squeeze(-1) # (B, 6)
            except Exception:
                # In rare singular case across batch, simply fall back to pseudo-inverse
                dq = torch.bmm(J_w.transpose(1, 2), torch.bmm(torch.linalg.pinv(A), err6)).squeeze(-1)
                
            s = torch.norm(dq, dim=1)
            mask_clip = s > DLS_STEP_MAX
            if mask_clip.any():
                dq[mask_clip] = dq[mask_clip] * (DLS_STEP_MAX / s[mask_clip]).unsqueeze(-1)
                
            q_try = q + dq
            q_try = torch.max(torch.min(q_try, LIMS[:, 1]), LIMS[:, 0])
            
            # Backtracking linesearch logic (simplified batched)
            for _bt in range(BACKTRACKS):
                Tt = forward_kinematics_pt(q_try)
                pt = Tt[:, :3, 3]
                Rt = Tt[:, :3, :3]
                dpt = p_tgt_b - pt
                phit = log_SO3_pt(torch.bmm(R_tgt_b, Rt.transpose(1, 2)))
                te_new = torch.norm(dpt, dim=1) + ORI_WEIGHT * torch.norm(phit, dim=1)
                
                # Those that got worse need backtracking
                mask_worse = (te_new > te) & (~conv)
                if not mask_worse.any(): break
                q_try[mask_worse] = q[mask_worse] + 0.5 * (q_try[mask_worse] - q[mask_worse])
                
            q_c = torch.max(torch.min(q_try, LIMS[:, 1]), LIMS[:, 0])
            clamped_now = torch.norm(q_try - q_c, dim=1) > 1e-8
            clamped = clamped | clamped_now
            
            q = torch.where(conv.unsqueeze(-1), q, q_c)
            
            # Adjust lambda
            mask_up = (te_new > prev_e * 1.02) & (~conv)
            mask_down = (te_new < prev_e * 0.98) & (~conv)
            lam[mask_up] = torch.clamp(lam[mask_up] * 1.8, max=DLS_LAMBDA_MAX)
            lam[mask_down] = torch.clamp(lam[mask_down] * 0.8, min=DLS_LAMBDA_INIT)
            prev_e = torch.where(conv, prev_e, te_new)
            
        T_f = forward_kinematics_pt(q)
        pos_err_b = torch.norm(p_tgt_b - T_f[:, :3, 3], dim=1) * 1000.0
        
        return q, iters_b, conv, clamped, pos_err_b

    # ──────────────────────────────────────────────────────────────────────────
    #  Closest-reachable binary search
    # ──────────────────────────────────────────────────────────────────────────

    def _closest_reachable(self, p_target, R_target):
        base  = np.array([0.0, 0.0, float(BASE_HEIGHT)])
        dirn  = p_target - base
        dist  = np.linalg.norm(dirn)
        if dist < 1e-6:
            return None, None
        for R_try in [R_target, np.eye(3), self._yaw_only(R_target)]:
            q_b, err_b = self._bisect_ray(base, dirn, R_try)
            if q_b is not None:
                return q_b, err_b
        return None, None

    def _bisect_ray(self, base, direction, R_try):
        t_lo, t_hi = 0.05, 1.0
        q_best = None; err_best = np.inf
        for _ in range(CLOSEST_SEARCH_N):
            t   = (t_lo + t_hi) / 2.0
            p_t = base + t * direction
            q_t, _, conv, _, err = self._dls_refine_full(
                self.q_prev.copy(), p_t, R_try, max_iters=80)
            if conv and err < 5.0:
                if err < err_best:
                    q_best, err_best = q_t.copy(), err
                t_lo = t
            else:
                t_hi = t
        return q_best, err_best

    @staticmethod
    def _yaw_only(R):
        yaw = np.arctan2(R[1, 0], R[0, 0])
        cy, sy = np.cos(yaw), np.sin(yaw)
        return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)

    # ──────────────────────────────────────────────────────────────────────────
    #  NN seed
    # ──────────────────────────────────────────────────────────────────────────

    def _nn_seed(self, position_m, R_target):
        if self.nn_network is not None:
            try:
                q = self.nn_network.predict(position_m, R_target)
                if q is not None:
                    return np.clip(q, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
            except Exception:
                pass
        return self.q_prev.copy()

    def _load_nn(self):
        pkl = os.path.join(os.path.dirname(__file__), 'ik_network.pkl')
        if os.path.exists(pkl):
            try:
                from nn_ik import SimpleIKNetwork
                net = SimpleIKNetwork()
                if net.load(pkl):
                    self.nn_network = net
            except Exception:
                pass

    # ──────────────────────────────────────────────────────────────────────────
    #  Default result (used before first solve completes)
    # ──────────────────────────────────────────────────────────────────────────

    def _default_result(self):
        return {
            "q_seed":        HOME_CONFIG.copy(),
            "q_final":       HOME_CONFIG.copy(),
            "q_seed_deg":    np.degrees(HOME_CONFIG),
            "q_final_deg":   np.degrees(HOME_CONFIG),
            "iters":         0,
            "lambda_":       DLS_LAMBDA_INIT,
            "solve_ms":      0.0,
            "converged":     False,
            "clamped":       False,
            "pos_error_mm":  0.0,
            "ori_error_deg": 0.0,
            "accuracy":      100.0,
            "reachable":     True,
            "held":          False,
            "closest_snap":  False,
            "tgt_pos_m":     np.array([0.3, 0.0, 0.35], dtype=float),
            "tgt_R":         np.eye(3, dtype=float),
        }

    def stop(self):
        self._running = False
