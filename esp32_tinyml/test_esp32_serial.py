import numpy as np
import math
import time
import sys
import os

from serial_backend import ESP32TinyMLBackend

# Need to import PC analytical kinematics to verify against it
sys.path.append(os.path.abspath(os.path.dirname(os.path.dirname(__file__))))
try:
    from kinematics import forward_kinematics, JOINT_LIMITS, log_SO3
except ImportError:
    print("Error importing PC Kinematics. Ensure you're running from project root.")
    sys.exit(1)

def test_esp32_hardware():
    esp32 = ESP32TinyMLBackend()
    if not esp32.connect():
        print("Cannot run test: ESP32 not connected!")
        return

    print("\n--- Starting ESP32 Hardware TinyML Validation ---\n")
    
    # Generate 1000 totally random feasible test cases
    test_cases = 1000
    success = 0
    total_pos_err = 0.0
    total_latency = 0.0
    
    failures = []
    
    for i in range(test_cases):
        # Generate random reachable pose by picking random joints first
        q_rand = JOINT_LIMITS[:, 0] + np.random.rand(6) * (JOINT_LIMITS[:, 1] - JOINT_LIMITS[:, 0])
        
        # Calculate FK to get the target
        T_tgt = forward_kinematics(q_rand)
        pos_m = T_tgt[:3, 3]
        R_tgt = T_tgt[:3, :3]
        
        # Compute Euler Angles (Roll Pitch Yaw equivalent in degrees)
        sy = math.sqrt(R_tgt[0,0]**2 + R_tgt[1,0]**2)
        if sy > 1e-6:
            r = math.atan2(R_tgt[2,1], R_tgt[2,2])
            p = math.atan2(-R_tgt[2,0], sy)
            y = math.atan2(R_tgt[1,0], R_tgt[0,0])
        else:
            r = math.atan2(-R_tgt[1,2], R_tgt[1,1])
            p = math.atan2(-R_tgt[2,0], sy)
            y = 0
        rpy_deg = np.degrees([r, p, y])
        
        # Test latency
        t0 = time.perf_counter()
        q_pred = esp32.predict_joints(pos_m, rpy_deg)
        t_end = time.perf_counter()
        
        if q_pred is None:
            print(f"[{i:04d}] ESP32 Comm Failure / Timeout")
            failures.append(i)
            continue
            
        dt_ms = (t_end - t0) * 1000.0
        total_latency += dt_ms
        
        # Verify FK of returned joints against original Target
        T_pred = forward_kinematics(q_pred)
        pos_err_mm = np.linalg.norm(pos_m - T_pred[:3, 3]) * 1000.0
        
        total_pos_err += pos_err_mm
        
        if pos_err_mm <= 1.0: # 1mm tolerance
            success += 1
        else:
            failures.append((i, pos_err_mm))
            
        sys.stdout.write(f"\rTesting: {i+1}/{test_cases} | Running Avg Error: {total_pos_err/(i+1):.2f} mm | Running Accuracy: {success/(i+1)*100:.1f}%")
        sys.stdout.flush()
        
    print("\n\n--- Final Validation Results ---")
    print(f"Total Sent: {test_cases}")
    print(f"Total Valid (<= 1.0mm error): {success}")
    print(f"Accuracy: {success/test_cases * 100:.2f}%")
    print(f"Average Inference+Comm Latency: {total_latency/test_cases:.2f} ms")
    
    if len(failures) > 0:
        print(f"\nThere were {len(failures)} cases with > 1mm error. The PC DLS Fallback will seamlessly handle these in production.")
        
    esp32.disconnect()

if __name__ == "__main__":
    test_esp32_hardware()
