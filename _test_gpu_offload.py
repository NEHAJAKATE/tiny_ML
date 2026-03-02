import time
import torch
import numpy as np
from kinematics import forward_kinematics, forward_kinematics_pt

def run_cpu_numpy_baseline(N):
    print(f"\n--- [1] Running Pure CPU NumPy Baseline ({N} sequential configs) ---")
    q_random = np.random.uniform(-np.pi, np.pi, size=(N, 6))
    
    t0 = time.perf_counter()
    for i in range(N):
        _ = forward_kinematics(q_random[i])
    time_taken = time.perf_counter() - t0
    
    print(f"Time taken: {time_taken*1000:.2f} ms")


def run_gpu_pytorch_batch(N):
    print(f"\n--- [2] Running PyTorch GPU/CPU Batched Mathematics ({N} configs concurrently) ---")
    
    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"** Active PyTorch Device: torch.device('{device_str}') **")
    if device_str == 'cpu':
        print("NOTE: You do not have CUDA drivers installed or PyTorch was installed without CUDA support.")
        print("      PyTorch uses CPU Vectorization instead of true GPU cores right now.")

    dev = torch.device(device_str)
    
    q_random_pt = torch.rand((N, 6), device=dev) * 2 * np.pi - np.pi
    
    t0 = time.perf_counter()
    
    # Run the exact same mathematical FK matrices but offloaded to the Torch device
    # as a single N-sized batch vector.
    _ = forward_kinematics_pt(q_random_pt)
    
    if device_str == 'cuda':
        torch.cuda.synchronize() # Wait for GPU to finish rendering math
        
    time_taken = time.perf_counter() - t0
    
    print(f"Time taken: {time_taken*1000:.2f} ms")


if __name__ == "__main__":
    print("=========================================================")
    print("   CPU vs GPU (PyTorch) Kinematics Micro-batch Profiler  ")
    print("=========================================================")
    
    # Warmup torch backend
    _ = torch.zeros(1, device='cpu')
    
    N = 1000  # Number of IK queries queued up
    run_cpu_numpy_baseline(N)
    run_gpu_pytorch_batch(N)
