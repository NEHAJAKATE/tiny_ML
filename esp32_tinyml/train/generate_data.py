import numpy as np
import math
import os
import sys
import torch

# Allow importing kinematics locally
sys.path.append(os.path.abspath(os.path.dirname(os.path.dirname(__file__))))
try:
    from kinematics import forward_kinematics_pt, JOINT_LIMITS
except ImportError:
    # If run from root
    sys.path.append(os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))
    from kinematics import forward_kinematics_pt, JOINT_LIMITS

# ----------------------------------------------------------------------------
# 1. Dataset Configuration
# ----------------------------------------------------------------------------
TOTAL_SAMPLES = 2_000_000
BATCH_SIZE = 100_000
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "dataset")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# We will use GPU if available to speed up FK calculations
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {dev}")

lims = torch.tensor(JOINT_LIMITS, dtype=torch.float32, device=dev)

# ----------------------------------------------------------------------------
# 2. Helper to extract Euler (Roll, Pitch, Yaw) from Rotation Matrix
# ----------------------------------------------------------------------------
def matrix_to_euler_pt(R):
    """
    Convert batch of Rotation Matrices (B, 3, 3) to Euler angles (Roll, Pitch, Yaw) in degrees.
    Assuming intrinsic ZYX convention (Yaw, Pitch, Roll) typical for arm targets:
    R = Rz(yaw) * Ry(pitch) * Rx(roll)
    """
    B = R.shape[0]
    euler = torch.zeros((B, 3), device=dev, dtype=torch.float32)
    
    # Sy = sqrt(R[0,0]**2 + R[1,0]**2)
    sy = torch.sqrt(R[:, 0, 0]**2 + R[:, 1, 0]**2)
    
    singular = sy < 1e-6
    ns = ~singular
    
    # Pitch (Y)
    euler[ns, 1] = torch.atan2(-R[ns, 2, 0], sy[ns])
    euler[singular, 1] = torch.atan2(-R[singular, 2, 0], sy[singular])
    
    # Roll (X)
    euler[ns, 0] = torch.atan2(R[ns, 2, 1], R[ns, 2, 2])
    euler[singular, 0] = torch.atan2(-R[singular, 1, 2], R[singular, 1, 1])
    
    # Yaw (Z)
    euler[ns, 2] = torch.atan2(R[ns, 1, 0], R[ns, 0, 0])
    euler[singular, 2] = torch.zeros(singular.sum(), device=dev, dtype=torch.float32)

    return torch.rad2deg(euler)

# ----------------------------------------------------------------------------
# 3. Generating Data
# ----------------------------------------------------------------------------
def generate_chunk(chunk_idx):
    # Determine split: 
    # 80% uniform random
    # 20% edge/singular cases (joints near limits or heavily extended/folded)
    
    n_uniform = int(BATCH_SIZE * 0.8)
    n_edge = BATCH_SIZE - n_uniform
    
    # Uniform
    rand_u = torch.rand((n_uniform, 6), device=dev)
    q_uniform = lims[:, 0] + rand_u * (lims[:, 1] - lims[:, 0])
    
    # Edge Cases (push some joints close to their limits)
    # We randomize which joints get pushed to limits
    q_edge = torch.zeros((n_edge, 6), device=dev)
    for i in range(6):
        rand_e = torch.rand((n_edge,), device=dev)
        # 50% chance to be near min, 50% chance to be near max
        near_min = torch.rand((n_edge,), device=dev) < 0.5
        
        # Values close to limit (within 5% of range)
        rng = lims[i, 1] - lims[i, 0]
        val_min = lims[i, 0] + rand_e * (0.05 * rng)
        val_max = lims[i, 1] - rand_e * (0.05 * rng)
        
        q_edge[:, i] = torch.where(near_min, val_min, val_max)
        
        # Overwrite roughly half with uniform to mix things up so not EVERY joint is at a limit
        mix_mask = torch.rand((n_edge,), device=dev) < 0.5
        q_edge[mix_mask, i] = lims[i, 0] + torch.rand((mix_mask.sum(),), device=dev) * rng
        
    # Also force some singular areas (J3 elbow totally straight or totally folded, wrist aligned)
    # Let's override a subset of the edge cases
    idx_sing = torch.randperm(n_edge)[:n_edge//4]
    q_edge[idx_sing, 2] = 0.0 # Straight elbow (creates reach singularity)
    
    idx_sing2 = torch.randperm(n_edge)[:n_edge//4]
    q_edge[idx_sing2, 4] = 0.0 # Straight wrist pitch (creates wrist singularity)
    
    q_batch = torch.cat([q_uniform, q_edge], dim=0)
    
    # Calculate FK
    T = forward_kinematics_pt(q_batch)
    pos = T[:, :3, 3] * 1000.0 # to mm
    rot = T[:, :3, :3]
    euler = matrix_to_euler_pt(rot)
    
    # Features: [X, Y, Z, Roll, Pitch, Yaw]
    X = torch.cat([pos, euler], dim=1).cpu().numpy()
    
    # Targets: [J1, J2, J3, J4, J5, J6] in degrees (easier to read, though rads are fine)
    # Let's stick to degrees for targets to match UI logic
    Y = torch.rad2deg(q_batch).cpu().numpy()
    
    # Save chunk
    np.savez_compressed(f"{OUTPUT_DIR}/chunk_{chunk_idx:04d}.npz", X=X, Y=Y)
    
    del q_batch, T, pos, rot, euler, X, Y
    if dev.type == 'cuda':
        torch.cuda.empty_cache()

if __name__ == "__main__":
    print(f"Generating {TOTAL_SAMPLES} samples in chunks of {BATCH_SIZE}...")
    num_chunks = TOTAL_SAMPLES // BATCH_SIZE
    for i in range(num_chunks):
        generate_chunk(i)
        if (i+1) % 5 == 0:
            print(f"Generated {(i+1)*BATCH_SIZE} / {TOTAL_SAMPLES} samples...")
            
    print("Dataset generation complete!")
