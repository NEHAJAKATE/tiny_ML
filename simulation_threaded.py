"""
Threaded Simulation Wrapper - Non-blocking PyBullet control
Runs in DIRECT (headless) mode; frames rendered via get_camera_image()
for embedding inside the Qt window.
"""
import numpy as np
import pybullet as p
import pybullet_data
from pathlib import Path
from threading import Thread, Lock
import time
from kinematics import forward_kinematics, HOME_CONFIG, JOINT_LIMITS

# Use native GUI window for rendering
_RENDERER = p.ER_BULLET_HARDWARE_OPENGL



class ThreadedRobotSimulation:
    def __init__(self):
        self.lock = Lock()
        self.running = False
        self.physics_client = None
        self.robot_id = None
        self.joint_indices = []

        # State
        self.current_q = HOME_CONFIG.copy()
        self.target_q = HOME_CONFIG.copy()
        self.is_moving = False
        self.stop_requested = False

        # Trajectory
        self.trajectory = []
        self.traj_index = 0

        # Camera orbit state
        self._cam_yaw      = 42.0
        self._cam_pitch    = -28.0
        self._cam_distance = 1.55
        self._cam_target   = [0.20, 0.0, 0.42]


        # Pre-rendered frame buffer (background thread fills this)
        self._frame_lock   = Lock()
        self._latest_frame = None

        # Desired render resolution — updated by ViewportLabel.resizeEvent()
        self._req_w = 640
        self._req_h = 360


    def start(self):
        """Initialize PyBullet in GUI mode and start simulation thread."""
        self.physics_client = p.connect(p.GUI)   # Native OS window
        # Disable default PyBullet UI panels so it's a clean 3D view
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1 / 240.0)

        # Load scene
        self.plane_id = p.loadURDF("plane.urdf")
        urdf_path = Path(__file__).parent / "assets" / "my_robot.urdf"
        self.robot_id = p.loadURDF(
            str(urdf_path), basePosition=[0, 0, 0], useFixedBase=True)

        # Collect revolute joints
        for i in range(p.getNumJoints(self.robot_id)):
            info = p.getJointInfo(self.robot_id, i)
            if info[2] == p.JOINT_REVOLUTE:
                self.joint_indices.append(i)

        self.set_joint_angles(HOME_CONFIG)

        self.running = True

        # Physics simulation thread (240 Hz)
        self.thread = Thread(target=self._simulation_loop,
                             name="PhysicsThread", daemon=True)
        self.thread.start()

        self.running = True

        # Physics simulation thread (240 Hz)
        self.thread = Thread(target=self._simulation_loop,
                             name="PhysicsThread", daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------
    # Simulation thread
    # ------------------------------------------------------------------

    def _simulation_loop(self):
        """Background thread – physics at 240 Hz."""
        while self.running:
            with self.lock:
                if self.is_moving and len(self.trajectory) > 0:
                    if self.stop_requested:
                        self.is_moving = False
                        self.stop_requested = False
                        self.trajectory = []
                        self.traj_index = 0
                    elif self.traj_index < len(self.trajectory):
                        q = self.trajectory[self.traj_index]
                        self._set_joints_internal(q)
                        self.traj_index += 1
                    else:
                        self.is_moving = False
                        self.trajectory = []
                        self.traj_index = 0

                self.current_q = self._get_joints_internal()

            p.stepSimulation()
            time.sleep(1 / 240.0)

    # ------------------------------------------------------------------
    # Internal helpers (call with lock held)
    # ------------------------------------------------------------------

    def _set_joints_internal(self, q):
        for idx, angle in zip(self.joint_indices[:6], q):
            p.resetJointState(self.robot_id, idx, angle)

    def _get_joints_internal(self):
        angles = []
        for idx in self.joint_indices[:6]:
            state = p.getJointState(self.robot_id, idx)
            angles.append(state[0])
        return np.array(angles)

    # ------------------------------------------------------------------
    # Public API – joints
    # ------------------------------------------------------------------

    def set_joint_angles(self, q):
        with self.lock:
            self._set_joints_internal(q)
            self.current_q = q.copy()

    def get_joint_angles(self):
        with self.lock:
            return self.current_q.copy()

    def get_end_effector_pose(self):
        with self.lock:
            link_state = p.getLinkState(
                self.robot_id, self.joint_indices[-1] + 1)
            pos = np.array(link_state[0])
            orn_quat = link_state[1]
            return pos, orn_quat

    def move_to_pose_smooth(self, target_pos, target_orn_quat, steps=50):
        solution = p.calculateInverseKinematics(
            self.robot_id,
            self.joint_indices[-1] + 1,
            target_pos.tolist(),
            target_orn_quat,
            maxNumIterations=100,
            residualThreshold=1e-5,
        )
        if not solution:
            return False, "IK failed"

        target_q = np.array(solution[:6])
        if not np.all(
            (target_q >= JOINT_LIMITS[:, 0]) & (target_q <= JOINT_LIMITS[:, 1])
        ):
            return False, "Joint limits exceeded"

        with self.lock:
            current = self.current_q.copy()
            self.trajectory = [
                current + (target_q - current) * t
                for t in np.linspace(0, 1, steps)
            ]
            self.traj_index = 0
            self.is_moving = True
            self.stop_requested = False
            self.target_q = target_q

        return True, "Moving"

    def stop_motion(self):
        with self.lock:
            self.stop_requested = True

    def is_motion_active(self):
        with self.lock:
            return self.is_moving

    def show_target_sphere(self, position, color=None):
        if color is None:
            color = [1, 0, 0, 0.5]
        with self.lock:
            if hasattr(self, "target_sphere_id"):
                try:
                    p.removeBody(self.target_sphere_id)
                except Exception:
                    pass
            visual_shape = p.createVisualShape(
                p.GEOM_SPHERE, radius=0.02, rgbaColor=color)
            self.target_sphere_id = p.createMultiBody(
                baseMass=0,
                baseVisualShapeIndex=visual_shape,
                basePosition=position,
            )

    # ------------------------------------------------------------------
    # Camera orbit control (thread-safe, updates PyBullet GUI directly)
    # ------------------------------------------------------------------

    def orbit_camera(self, dyaw: float, dpitch: float):
        """Adjust camera orbit angles (degrees)."""
        self._cam_yaw   += dyaw
        self._cam_pitch  = float(np.clip(self._cam_pitch + dpitch, -89, 0))
        self._update_camera()

    def zoom_camera(self, delta: float):
        self._cam_distance = float(
            np.clip(self._cam_distance + delta, 0.3, 4.0))
        self._update_camera()

    def _update_camera(self):
        p.resetDebugVisualizerCamera(
            cameraDistance=self._cam_distance,
            cameraYaw=self._cam_yaw,
            cameraPitch=self._cam_pitch,
            cameraTargetPosition=self._cam_target
        )



    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def close(self):
        self.running = False
        if hasattr(self, "thread") and self.thread:
            self.thread.join(timeout=1.0)
        try:
            p.disconnect()
        except Exception:
            pass
