import json
import os
import threading
import time
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Literal

import numpy as np
from loguru import logger
from scipy.spatial.transform import Rotation

try:
    from vassar_feetech_servo_sdk import ServoController
except ImportError:
    ServoController = None

from .robot_kinematics import RobotKinematics

LEROBOT_CACHE_DIR = Path.home() / ".cache" / "huggingface" / "lerobot"
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
DEFAULT_SERVO_RANGE = (0, 4095)  # Full range for Feetech STS3215 servos
_DEFAULT_BOUNDS = {"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]}

# Global locks dictionary keyed by port - shared across all driver instances
_PORT_LOCKS = {}
_LOCKS_LOCK = threading.Lock()  # Lock to protect the locks dictionary itself


def _get_port_lock(port: str) -> threading.RLock:
    """Get or create a reentrant lock for the specified port."""
    with _LOCKS_LOCK:
        if port not in _PORT_LOCKS:
            _PORT_LOCKS[port] = threading.RLock()
        return _PORT_LOCKS[port]


class JointUnits(Enum):
    """Normalization modes for joint positions."""

    RAW = auto()
    RADIANS = auto()


class EEFilter:
    def __init__(
        self,
        max_ee_step_m: float = 0.1,
        bounds: dict | None = _DEFAULT_BOUNDS,
    ):
        self.max_ee_step_m = max_ee_step_m
        self.bounds = bounds
        self._last_pos = None

    def filter(self, ee_pose):
        pos = ee_pose[:3]
        twist = ee_pose[3:]

        if self.bounds is not None:
            pos = np.clip(pos, self.bounds["min"], self.bounds["max"])

        # Check for jumps in position
        if self._last_pos is not None:
            dpos = pos - self._last_pos
            n = float(np.linalg.norm(dpos))
            if n > self.max_ee_step_m and n > 0:
                pos = self._last_pos + dpos * (self.max_ee_step_m / n)
                raise ValueError(f"EE jump {n:.3f}m > {self.max_ee_step_m}m")

        self._last_pos = pos

        return np.concatenate([pos, twist])

    def reset(self):
        self._last_pos = None


@dataclass
class SOArmConfig:
    """Configuration for SO-ARM robots"""

    # General settings
    model: Literal["so100", "so101"] = "so101"
    arm_id: str | None = None
    num_joints: int = 5  # 5 DOF arm + 1 gripper
    load_kinematics: bool = True
    joint_units: str = "radians"  # "raw" or "radians"
    delay_ms: float = 2.0  # 2ms

    # URDF path
    urdf_path: str = "assets/robots/SO101/so101_new_calib.urdf"
    target_frame_name: str = "gripper_frame_link"
    joint_names: list[str] | None = None

    # Motor configuration
    motor_ids: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
    gripper_id: int = 6

    # Calibration file
    calibration_file: str | None = None

    # Limit overrides (optional)
    joint_limits: list[tuple[int, int]] | None = None
    home_position: list[int] | None = None

    motors_enabled: bool = True

    def __post_init__(self):
        # Set derived defaults
        self.joint_units = JointUnits[self.joint_units.upper()]

        if self.arm_id is None:
            self.arm_id = self.model

        if self.calibration_file is None:
            self.calibration_file = os.path.join(
                LEROBOT_CACHE_DIR, "calibration", "robots", f"so_follower", f"{self.arm_id}.json"
            )

        if self.joint_limits is None:
            self.joint_limits = [DEFAULT_SERVO_RANGE] * self.num_joints

        if self.home_position is None:
            self.home_position = [DEFAULT_SERVO_RANGE[1] // 2] * self.num_joints

        if self.joint_names is None:
            self.joint_names = JOINT_NAMES[: self.num_joints]


class SOArmDriver:
    """Minimal driver for the open-source SO-ARM series"""

    def __init__(
        self,
        port: str,
        baudrate: int = 1_000_000,  # Feetech STS3215 uses 1MHz
        **kwargs,
    ):
        if ServoController is None:
            raise ImportError("vassar-feetech-servo-sdk not installed. Install with: pip install vassar-feetech-servo-sdk")

        self.port = port
        self.baudrate = baudrate
        self.config = SOArmConfig(**kwargs)
        self._load_calibration_params()

        self.servo_type = "sts"  # SO100 arm uses Feetech STS3215 servos

        # if self.config.model == "so100":
        #     self.servo_type = "sts" # SO100 arm uses Feetech STS3215 servos
        # elif self.config.model == "so101":
        #     self.servo_type = "hls" # SO101 arm also uses Feetech STS3215 servos
        # else:
        #     raise ValueError(f"Unknown robot model: {self.config.model}. Supported models are 'so100' and 'so101'.")

        self.joint_limits = self.config.joint_limits
        self.home_position = self._get_joint_values(self.config.home_position)

        self._motors = None
        self._connected = False
        # Use shared lock for this port - all instances share the same lock
        self._port_lock = _get_port_lock(port)

        if self.config.load_kinematics:
            if not os.path.exists(self.config.urdf_path):
                raise FileNotFoundError(
                    f"URDF file not found: {self.config.urdf_path}, \
                                        make sure to setup the soarm assets correctly 'docs/robots/so100.md'"
                )

            self._kinematics = RobotKinematics(
                urdf_path=self.config.urdf_path,
                target_frame_name=self.config.target_frame_name,
                joint_names=self.config.joint_names,
            )
        self.delay_ms = self.config.delay_ms
        self.ee_filter = EEFilter()

    def _load_calibration_params(self) -> dict:
        """Load calibration parameters from JSON file."""
        self.calibration_data = {}

        if self.config.calibration_file is None:
            return self.calibration_data

        calibration_path = Path(self.config.calibration_file)

        if not calibration_path.exists():
            raise FileNotFoundError(f"Calibration file not found: {calibration_path}")

        with open(calibration_path) as f:
            calibration_data = json.load(f)
            self.calibration_data = calibration_data

        return self.calibration_data

    def _get_servo_command(self, joint_values: list) -> list:
        """Converts desired joint values to raw servo commands"""
        unnormalized_values = [None] * len(joint_values)
        if self.config.joint_units == JointUnits.RAW:
            return joint_values

        for i, val in enumerate(joint_values):
            j_name = JOINT_NAMES[i]
            j_limits = self.joint_limits[i]
            _min = self.calibration_data[j_name]["range_min"]
            _max = self.calibration_data[j_name]["range_max"]
            if self.config.joint_units == JointUnits.RADIANS:
                mid = (_max + _min) / 2
                max_res = j_limits[1]
                # Convert radians to servo position: servo_pos = (radians * max_res / (2*pi)) + mid
                unnormalized_values[i] = int((val * max_res / (2 * np.pi)) + mid)

        return unnormalized_values

    def _get_joint_values(self, joint_values: list) -> np.ndarray:
        """Reads raw servo positions and converts to desired joint units"""
        if self.config.joint_units == JointUnits.RAW:
            return np.array(joint_values, dtype=float)

        converted_values = [None] * len(joint_values)
        for i, val in enumerate(joint_values):
            j_name = JOINT_NAMES[i]
            j_limits = self.joint_limits[i]
            _min = self.calibration_data[j_name]["range_min"]
            _max = self.calibration_data[j_name]["range_max"]

            if self.config.joint_units == JointUnits.RADIANS:
                mid = (_max + _min) / 2
                max_res = j_limits[1]
                # Convert servo position to radians: radians = (servo_pos - mid) * (2*pi) / max_res
                converted_values[i] = (val - mid) * (2 * np.pi) / max_res

        return np.array(converted_values, dtype=float)

    def _check_connected(self):
        """Verify robot is connected."""
        if not self._connected:
            raise RuntimeError("Robot not connected. Call connect() first.")

    def connect(self):
        """Connect to the robot."""
        if self._connected:
            return

        with self._port_lock:
            arm_motor_ids = list(self.config.motor_ids[: self.config.num_joints])

            self._motors = ServoController(
                servo_ids=[*arm_motor_ids, self.config.gripper_id],
                servo_type=self.servo_type,
                port=self.port,
                baudrate=self.baudrate,
            )
            self._motors.connect()
            if not self.config.motors_enabled:
                self._motors.disable_all_servos()
            self._connected = True
            time.sleep(self.delay_ms / 1000)

    def disconnect(self):
        """Disconnect from the robot."""
        if not self._connected:
            return

        with self._port_lock:
            # Disable torque on all motors
            self._motors.disable_all_servos()
            time.sleep(self.delay_ms / 1000)
            self._motors.disconnect()
            self._connected = False

    def get_joint_positions(self) -> np.ndarray:
        self._check_connected()
        with self._port_lock:
            try:
                positions = self._motors.read_all_positions()
                joint_positions = [positions[i + 1] for i in range(self.config.num_joints)]
                joint_values = self._get_joint_values(joint_positions)
            except Exception as e:
                logger.warning(f"Failed to read joint positions: {e}")
                joint_values = None
        return joint_values

    def moveJ(
        self,
        positions: list | np.ndarray,
        gripper: float | None = None,
        speed: float = 32767.0,
        wait: bool = False,
    ):
        self._check_connected()
        if not self.config.motors_enabled:
            return

        with self._port_lock:
            servo_commands = self._get_servo_command(positions)
            motor_positions = {self.config.motor_ids[i]: servo_commands[i] for i in range(self.config.num_joints)}
            _ = self._motors.write_position(motor_positions, speed=int(speed))
            self.move_gripper(gripper, speed=speed, wait=wait)
            time.sleep(self.delay_ms / 1000)

    def move_gripper(self, val: float, speed: float = 1000.0, wait: bool = True):
        self._check_connected()
        if not self.config.motors_enabled or val is None:
            return
        # Gripper position is normalized between 0.0 and 1.0
        _min, _max = self.calibration_data["gripper"]["range_min"], self.calibration_data["gripper"]["range_max"]
        bounded_val = min(1.0, max(0.0, val))
        position = int((bounded_val / 1.0) * (_max - _min) + _min)
        self._motors.write_position({self.config.gripper_id: position}, speed=int(speed))
        if wait:
            time.sleep(self.delay_ms / 1000)

    def get_end_effector_pose(self) -> np.ndarray:
        """Get end effector pose with orientation in radians.

        Returns:
            np.ndarray: [x, y, z, wx, wy, wz] where wx, wy, wz are rotation vector in radians
        """
        self._check_connected()
        joint_positions = self.get_joint_positions()
        if joint_positions is None:
            return None
        ee_tt = self._kinematics.forward_kinematics(joint_positions)

        position = ee_tt[:3, 3]
        orientation = Rotation.from_matrix(ee_tt[:3, :3]).as_rotvec()  # Returns radians

        pose = np.concatenate((position, orientation), dtype=float)
        return pose

    def moveL(self, position: list, gripper: float, speed: float = 32767.0, wait: bool = False):
        """Move end effector to target pose using linear motion.

        Args:
            position: [x, y, z, wx, wy, wz] where wx, wy, wz are rotation vector in radians
            gripper: Gripper position (0-1)
            speed: Movement speed
            wait: Whether to wait for movement to complete
        """
        self._check_connected()
        # Filter target position
        filtered_pose = self.ee_filter.filter(position)
        x, y, z, wx, wy, wz = filtered_pose

        # Construct target transformation matrix
        t_des = np.eye(4, dtype=float)
        t_des[:3, :3] = Rotation.from_rotvec([wx, wy, wz]).as_matrix()
        t_des[:3, 3] = [x, y, z]

        current_joints = self.get_joint_positions()
        target_joints = self._kinematics.inverse_kinematics(current_joints, t_des, orientation_weight=0.0)

        self.moveJ(target_joints, gripper=gripper, speed=speed, wait=wait)

    def home(self, speed: float = 500.0):
        self._check_connected()
        self.moveJ(self.home_position, speed=speed)

    def get_gripper_position(self) -> float:
        self._check_connected()
        with self._port_lock:
            try:
                position = self._motors.read_position(self.config.gripper_id)
                _min = self.calibration_data["gripper"]["range_min"]
                _max = self.calibration_data["gripper"]["range_max"]
                normalized_pos = (position - _min) / (_max - _min) * 1.0
            except Exception as e:
                logger.warning(f"Failed to read gripper position: {e}")
                normalized_pos = None
        return normalized_pos

    def get_state(self) -> dict:
        self._check_connected()
        joints = self.get_joint_positions()
        tcp_pose = self.get_end_effector_pose()
        gripper_pos = self.get_gripper_position()
        state = {
            "joint_positions": joints,
            "end_effector_pose": tcp_pose,
            "gripper_position": gripper_pos,
        }
        return state
