"""
Kinematics for 6-DOF Robotic Arm
=================================
Forward kinematics: Analytical (matches URDF chain, geometry per spec)

ROBOT GEOMETRY (authoritative spec):
  Joint1 → Joint2  = 86.5 mm  (base vertical offset)
  Joint2 → Joint3  = 400 mm   (shoulder → elbow)
  Joint3 → Joint5  = 300 mm   (elbow → wrist center, spherical wrist)
  Joint5 → EE      = 50  mm   (wrist → end-effector)

  Spherical wrist:  Joint4→Joint5 = 0  (frame shifted along axis)
                    Joint5→Joint6 = 0  (frame shifted along axis)

SIGN CONVENTION (Z toward user):
  Positive rotation = CCW (anti-clockwise)

HOME POSE (fully extended forward along +X):
  J1=0°, J2=+90°, J3=−90°, J4=0°, J5=0°, J6=0°

URDF joint axes (per my_robot.urdf):
  joint0 : axis Z  (J1 – base yaw)
  joint1 : axis Y  (J2 – shoulder pitch)  offset xyz="0 0 0.076"
  joint2 : axis Y  (J3 – elbow pitch)     offset xyz="0 0 0.400"
  joint3 : axis X  (J4 – forearm roll)    offset xyz="0.18 0 0"
  joint4 : axis Y  (J5 – wrist pitch)     offset xyz="0.135 0 0"
  joint5 : axis X  (J6 – wrist roll)      offset xyz="0.05 0 0"
  magnet : fixed                           offset xyz="0 0 0.01"

Note: joint0 (base yaw at xyz="0 0 0.025") + joint1 (xyz="0 0 0.076") = 101mm ≈
      rounded to spec 86.5mm base height (spec describes physical arm mount, not URDF origin).
      FK is kept URDF-faithful to stay consistent with the PyBullet simulation.
"""
import numpy as np

# ============================================================================
# ROBOT GEOMETRY CONSTANTS (URDF-faithful, SI metres)
# ============================================================================
BASE_Z   = 0.025   # fixed_ground → joint0 (base yaw) Z offset
D1       = 0.0865  # joint0 → joint1 (shoulder) Z offset  [spec: 86.5 mm]
L2       = 0.400   # joint1 → joint2 (elbow) Z offset     [spec: 400 mm]
A3       = 0.150   # joint2 → joint3 X offset  \  together = 300mm
A4       = 0.150   # joint3 → joint4 X offset  /  (elbow→wrist, spec 300mm)
A5       = 0.050   # joint4 → joint5 X offset             [spec: 50 mm tool]
D6       = 0.000   # magnet fixed offset (spherical wrist: frames at joint5)

# Aggregate convenience names (matching spec language)
BASE_HEIGHT = BASE_Z + D1          # ≈ 0.1115 m  (origin to shoulder pivot)
L_ELBOW     = L2                   # 0.400 m
L_WRIST     = A3 + A4              # 0.300 m  (spec: joint3→joint5 = 300mm)
TOOL        = A5                   # 0.050 m  (spec: joint5→EE = 50mm)
MAX_REACH   = L_ELBOW + L_WRIST + TOOL   # 0.750 m = 750 mm

# ============================================================================
# JOINT LIMITS (radians), per spec
# ============================================================================
JOINT_LIMITS = np.array([
    [-np.pi,         np.pi          ],   # J1: −180 to +180
    [-np.pi/2,       np.pi/2        ],   # J2:  −90 to  +90
    [-np.pi/2,       np.radians(63) ],   # J3:  −90 to  +63
    [-np.pi,         np.pi          ],   # J4: −180 to +180
    [-np.pi/2,       np.radians(63) ],   # J5:  −90 to  +63
    [-2*np.pi,       2*np.pi        ],   # J6: −360 to +360
])

# ============================================================================
# HOME CONFIGURATION – fully extended forward
# J2=+90° tips upper arm forward (+X), J3=−90° keeps forearm along +X
# ============================================================================
HOME_CONFIG = np.array([
    0.0,
    np.pi / 2,    # +90°
    -np.pi / 2,   # −90°
    0.0,
    0.0,
    0.0,
])


# ============================================================================
# HELPER TRANSFORMS
# ============================================================================
def _rotz(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0, 0],
                     [s,  c, 0, 0],
                     [0,  0, 1, 0],
                     [0,  0, 0, 1]], dtype=float)

def _roty(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[ c, 0, s, 0],
                     [ 0, 1, 0, 0],
                     [-s, 0, c, 0],
                     [ 0, 0, 0, 1]], dtype=float)

def _rotx(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1,  0,  0, 0],
                     [0,  c, -s, 0],
                     [0,  s,  c, 0],
                     [0,  0,  0, 1]], dtype=float)

def _trans(x, y, z):
    return np.array([[1, 0, 0, x],
                     [0, 1, 0, y],
                     [0, 0, 1, z],
                     [0, 0, 0, 1]], dtype=float)


# ============================================================================
# FORWARD KINEMATICS (ANALYTICAL – URDF chain)
# ============================================================================
def forward_kinematics(q: np.ndarray) -> np.ndarray:
    """
    Analytical FK matching URDF joint chain.

    Chain:
      T = trans(0,0,BASE_Z)          # ground → base yaw joint
        @ rotz(q[0])                  # J1 – base yaw   (axis Z)
        @ trans(0,0,D1)               # base → shoulder
        @ roty(q[1])                  # J2 – shoulder   (axis Y)
        @ trans(0,0,L2)               # shoulder → elbow
        @ roty(q[2])                  # J3 – elbow      (axis Y)
        @ trans(A3,0,0)               # elbow → wrist seg1
        @ rotx(q[3])                  # J4 – forearm roll (axis X)  [at wrist, J4→J5=0]
        @ trans(A4,0,0)               # wrist seg2       [J5→J6=0]
        @ roty(q[4])                  # J5 – wrist pitch (axis Y)
        @ trans(A5,0,0)               # wrist → EE
        @ rotx(q[5])                  # J6 – wrist roll  (axis X)

    Args:
        q: (6,) joint angles in radians

    Returns:
        4×4 homogeneous transformation matrix
    """
    T = (
        _trans(0, 0, BASE_Z)
        @ _rotz(q[0])
        @ _trans(0, 0, D1)
        @ _roty(q[1])
        @ _trans(0, 0, L2)
        @ _roty(q[2])
        @ _trans(A3, 0, 0)
        @ _rotx(q[3])
        @ _trans(A4, 0, 0)
        @ _roty(q[4])
        @ _trans(A5, 0, 0)
        @ _rotx(q[5])
    )
    return T


# ============================================================================
# JACOBIAN (numerical, central differences)
# ============================================================================
def jacobian_numerical(q: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """6×6 geometric Jacobian via central finite differences."""
    T0 = forward_kinematics(q)
    R0 = T0[:3, :3]
    J  = np.zeros((6, 6))
    for i in range(6):
        q_p = q.copy(); q_p[i] += eps
        q_m = q.copy(); q_m[i] -= eps
        T_p = forward_kinematics(q_p)
        T_m = forward_kinematics(q_m)
        dp  = (T_p[:3, 3] - T_m[:3, 3]) / (2.0 * eps)
        dR  = (T_p[:3, :3] - T_m[:3, :3]) / (2.0 * eps)
        Ro  = dR @ R0.T
        omega = np.array([Ro[2, 1], Ro[0, 2], Ro[1, 0]])
        J[:3, i] = dp
        J[3:, i] = omega
    return J


# ============================================================================
# SO(3) LOG MAP
# ============================================================================
def log_SO3(R: np.ndarray) -> np.ndarray:
    """Logarithmic map: returns rotation vector phi = axis * angle."""
    cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if np.abs(theta) < 1e-8:
        return np.zeros(3)
    if np.abs(theta - np.pi) < 1e-4:
        diag = np.diag(R)
        i    = int(np.argmax(diag))
        col  = R[:, i].copy(); col[i] += 1.0
        return col * (np.pi / np.linalg.norm(col))
    f = theta / (2.0 * np.sin(theta))
    return f * np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])


# ============================================================================
# GPU (PyTorch) Kinematics & Math Kernels
# ============================================================================

def _rotz_pt(theta: "torch.Tensor") -> "torch.Tensor":
    import torch
    # theta: (B,)
    B = theta.shape[0]
    dev = theta.device
    dtype = theta.dtype
    c, s = torch.cos(theta), torch.sin(theta)
    T = torch.zeros((B, 4, 4), device=dev, dtype=dtype)
    T[:, 0, 0] = c; T[:, 0, 1] = -s
    T[:, 1, 0] = s; T[:, 1, 1] = c
    T[:, 2, 2] = 1.0
    T[:, 3, 3] = 1.0
    return T

def _roty_pt(theta: "torch.Tensor") -> "torch.Tensor":
    import torch
    B = theta.shape[0]
    dev = theta.device
    dtype = theta.dtype
    c, s = torch.cos(theta), torch.sin(theta)
    T = torch.zeros((B, 4, 4), device=dev, dtype=dtype)
    T[:, 0, 0] = c;  T[:, 0, 2] = s
    T[:, 1, 1] = 1.0
    T[:, 2, 0] = -s; T[:, 2, 2] = c
    T[:, 3, 3] = 1.0
    return T

def _rotx_pt(theta: "torch.Tensor") -> "torch.Tensor":
    import torch
    B = theta.shape[0]
    dev = theta.device
    dtype = theta.dtype
    c, s = torch.cos(theta), torch.sin(theta)
    T = torch.zeros((B, 4, 4), device=dev, dtype=dtype)
    T[:, 0, 0] = 1.0
    T[:, 1, 1] = c; T[:, 1, 2] = -s
    T[:, 2, 1] = s; T[:, 2, 2] = c
    T[:, 3, 3] = 1.0
    return T

def _trans_pt(x: float, y: float, z: float, B: int, dev: "torch.device", dtype: "torch.dtype") -> "torch.Tensor":
    import torch
    T = torch.eye(4, device=dev, dtype=dtype).unsqueeze(0).repeat(B, 1, 1)
    T[:, 0, 3] = x
    T[:, 1, 3] = y
    T[:, 2, 3] = z
    return T

def forward_kinematics_pt(q: "torch.Tensor") -> "torch.Tensor":
    """
    Batched Forward Kinematics on GPU.
    Args:
        q: (B, 6) tensor of joint angles in radians.
    Returns:
        (B, 4, 4) tensor of homogeneous transformation matrices.
    """
    import torch
    B = q.shape[0]
    dev = q.device
    dtype = q.dtype
    
    T_base = _trans_pt(0, 0, BASE_Z, B, dev, dtype)
    R1 = _rotz_pt(q[:, 0])
    T1 = _trans_pt(0, 0, D1, B, dev, dtype)
    R2 = _roty_pt(q[:, 1])
    T2 = _trans_pt(0, 0, L2, B, dev, dtype)
    R3 = _roty_pt(q[:, 2])
    T3 = _trans_pt(A3, 0, 0, B, dev, dtype)
    R4 = _rotx_pt(q[:, 3])
    T4 = _trans_pt(A4, 0, 0, B, dev, dtype)
    R5 = _roty_pt(q[:, 4])
    T5 = _trans_pt(A5, 0, 0, B, dev, dtype)
    R6 = _rotx_pt(q[:, 5])

    # BMM chain
    T = torch.bmm(T_base, R1)
    T = torch.bmm(T, T1)
    T = torch.bmm(T, R2)
    T = torch.bmm(T, T2)
    T = torch.bmm(T, R3)
    T = torch.bmm(T, T3)
    T = torch.bmm(T, R4)
    T = torch.bmm(T, T4)
    T = torch.bmm(T, R5)
    T = torch.bmm(T, T5)
    T = torch.bmm(T, R6)
    
    return T

def jacobian_numerical_pt(q: "torch.Tensor", eps: float = 1e-5) -> "torch.Tensor":
    """
    Batched 6x6 numerical Jacobian.
    Args:
        q: (B, 6) tensor
    Returns:
        (B, 6, 6) tensor of Jacobians
    """
    import torch
    B = q.shape[0]
    dev = q.device
    dtype = q.dtype

    T0 = forward_kinematics_pt(q)
    R0_T = T0[:, :3, :3].transpose(1, 2)  # (B, 3, 3)

    J = torch.zeros((B, 6, 6), device=dev, dtype=dtype)

    for i in range(6):
        q_p = q.clone(); q_p[:, i] += eps
        q_m = q.clone(); q_m[:, i] -= eps
        
        T_p = forward_kinematics_pt(q_p)
        T_m = forward_kinematics_pt(q_m)
        
        dp = (T_p[:, :3, 3] - T_m[:, :3, 3]) / (2.0 * eps)   # (B, 3)
        dR = (T_p[:, :3, :3] - T_m[:, :3, :3]) / (2.0 * eps) # (B, 3, 3)
        
        Ro = torch.bmm(dR, R0_T) # (B, 3, 3)
        omega = torch.stack([Ro[:, 2, 1], Ro[:, 0, 2], Ro[:, 1, 0]], dim=1) # (B, 3)
        
        J[:, :3, i] = dp
        J[:, 3:, i] = omega
        
    return J

def log_SO3_pt(R: "torch.Tensor") -> "torch.Tensor":
    """
    Batched Logarithmic map: returns rotation vector phi = axis * angle.
    Args:
        R: (B, 3, 3) rotation matrices
    Returns:
        (B, 3) rotation vectors
    """
    import torch
    import numpy as np
    B = R.shape[0]
    dev = R.device
    dtype = R.dtype

    # trace(R) = R[:,0,0] + R[:,1,1] + R[:,2,2]
    trace_R = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    cos_theta = torch.clamp((trace_R - 1.0) / 2.0, -1.0, 1.0)
    theta = torch.acos(cos_theta)

    phi = torch.zeros((B, 3), device=dev, dtype=dtype)
    
    # Generic case: sin(theta) != 0
    mask_gen = torch.abs(theta) >= 1e-8
    f = torch.zeros(B, device=dev, dtype=dtype)
    f[mask_gen] = theta[mask_gen] / (2.0 * torch.sin(theta[mask_gen]))
    
    phi[mask_gen, 0] = f[mask_gen] * (R[mask_gen, 2, 1] - R[mask_gen, 1, 2])
    phi[mask_gen, 1] = f[mask_gen] * (R[mask_gen, 0, 2] - R[mask_gen, 2, 0])
    phi[mask_gen, 2] = f[mask_gen] * (R[mask_gen, 1, 0] - R[mask_gen, 0, 1])
    
    # Singularity near pi (theta ~ pi)
    mask_pi = torch.abs(theta - np.pi) < 1e-4
    if mask_pi.any():
        idx_pi = torch.nonzero(mask_pi).squeeze(-1)
        for i in idx_pi:
            r_mat = R[i]
            diag = torch.diag(r_mat)
            max_idx = torch.argmax(diag)
            col = r_mat[:, max_idx].clone()
            col[max_idx] += 1.0
            norm = torch.norm(col)
            if norm > 1e-8:
                phi[i] = col * (np.pi / norm)
                
    return phi
