import serial
import serial.tools.list_ports
import time
import numpy as np

class ESP32TinyMLBackend:
    def __init__(self, port=None, baudrate=115200, timeout=0.1):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.ser = None
        
        # Try to auto-detect if no port given
        if self.port is None:
            ports = list(serial.tools.list_ports.comports())
            for p in ports:
                # Common ESP32 USB-UART chip names (CP210x, CH340, generic USB Serial)
                if "CP210" in p.description or "CH340" in p.description or "USB Serial" in p.description or "USB to UART" in p.description:
                    self.port = p.device
                    break
            
            # If still none, just pick the first one if it exists
            if self.port is None and len(ports) > 0:
                self.port = ports[0].device
                
    def connect(self):
        if not self.port:
            print("[ESP32] No serial port found.")
            return False
            
        try:
            self.ser = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
            print(f"[ESP32] Connected to TinyML Backend on {self.port} at {self.baudrate} baud.")
            time.sleep(1.0) # wait for board to reset
            self.ser.reset_input_buffer()
            return True
        except Exception as e:
            print(f"[ESP32] Failed to connect on {self.port}: {e}")
            return False
            
    def disconnect(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("[ESP32] Disconnected.")
            
    def is_connected(self):
        return self.ser is not None and self.ser.is_open

    def predict_joints(self, pos_m, rpy_deg):
        """
        Sends pose to ESP32 and awaits returned joints.
        Args:
            pos_m: [X, Y, Z] in meters
            rpy_deg: [Roll, Pitch, Yaw] in degrees
        Returns:
            np.array([J1, J2, J3, J4, J5, J6]) in radians on success, or None on failure
        """
        if not self.is_connected():
            return None
            
        x, y, z = pos_m[0]*1000.0, pos_m[1]*1000.0, pos_m[2]*1000.0 # Convert to mm 
        r, p, yaw = rpy_deg[0], rpy_deg[1], rpy_deg[2]
        
        # Format command
        cmd = f"POSE,{x:.3f},{y:.3f},{z:.3f},{r:.3f},{p:.3f},{yaw:.3f}\n"
        
        self.ser.reset_input_buffer()
        try:
            self.ser.write(cmd.encode('utf-8'))
            self.ser.flush()
            
            # Read response
            t0 = time.time()
            resp = ""
            while (time.time() - t0) < self.timeout:
                if self.ser.in_waiting > 0:
                    line = self.ser.readline().decode('utf-8', errors='ignore').strip()
                    if line.startswith("JOINTS,"):
                        parts = line.split(",")
                        if len(parts) == 7:
                            # Parse joints (ESP32 returns degrees)
                            j_deg = np.array([float(x) for x in parts[1:7]])
                            return np.radians(j_deg) # Return back in radians for the PC side math
                    elif line.startswith("ERROR,"):
                        print(f"[ESP32] Inference Error: {line}")
                        return None
                        
        except Exception as e:
            print(f"[ESP32] Serial comm error: {e}")
            self.disconnect() # Force reconnect needed
            return None
            
        return None
