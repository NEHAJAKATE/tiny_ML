import sys
import time
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QTimer

try:
    from ui import RobotControlGUI
except Exception as e:
    with open("test_out.txt", "w") as f: f.write(f"Import error: {e}\n")
    sys.exit(1)

app = QApplication(sys.argv)
gui = RobotControlGUI()

f = open("test_out.txt", "w")

def test_demo():
    f.write("Enabling demo mode...\n")
    gui._demo_chk.setChecked(True)
    f.write(f"Demo mode checked. State: {gui._demo_mode}\n")
    f.flush()
    
def print_status():
    f.write(f"Time: {gui._demo_t:.3f}, sl_x: {gui.sl_x.value()}, Mode: {gui._demo_mode}\n")
    f.flush()
    if gui._demo_t > 0.05:
        app.quit()

QTimer.singleShot(500, test_demo)
QTimer.singleShot(2000, app.quit)

timer = QTimer()
timer.timeout.connect(print_status)
timer.start(16)

gui.show()
sys.exit(app.exec())
f.close()
