import dataclasses
import threading
import time
from typing import Dict, Optional, List

import numpy as np
from pyquaternion import Quaternion
from scipy.spatial.transform import Rotation as R

from real_env.robots.robot import Robot


# ================= Helper Classes =================

class LowPassFilter:
    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.val = None

    def update(self, new_val):
        if self.val is None:
            self.val = new_val
        else:
            self.val = self.alpha * new_val + (1 - self.alpha) * self.val
        return self.val


def _get_rotation_matrix_from_rpy(rpy_deg: np.ndarray) -> np.ndarray:
    """Get rotation matrix from Roll-Pitch-Yaw (degrees)."""
    r = R.from_euler('xyz', rpy_deg, degrees=True)
    return r.as_matrix()


def _aa_from_quat(quat: np.ndarray) -> np.ndarray:
    """Convert a quaternion to an axis-angle representation."""
    assert quat.shape == (4,), "Input quaternion must be a 4D vector."
    norm = np.linalg.norm(quat)
    assert norm != 0, "Input quaternion must not be a zero vector."
    quat = quat / norm  # Normalize the quaternion

    Q = Quaternion(w=quat[3], x=quat[0], y=quat[1], z=quat[2])
    angle = Q.angle
    axis = Q.axis
    aa = axis * angle
    return aa


def _quat_from_aa(aa: np.ndarray) -> np.ndarray:
    """Convert an axis-angle representation to a quaternion."""
    assert aa.shape == (3,), "Input axis-angle must be a 3D vector."
    norm = np.linalg.norm(aa)
    assert norm != 0, "Input axis-angle must not be a zero vector."
    axis = aa / norm  # Normalize the axis-angle

    Q = Quaternion(axis=axis, angle=norm)
    quat = np.array([Q.x, Q.y, Q.z, Q.w])
    return quat


@dataclasses.dataclass(frozen=True)
class RobotState:
    x: float
    y: float
    z: float
    gripper: float
    j1: float
    j2: float
    j3: float
    j4: float
    j5: float
    j6: float
    j7: float
    aa: np.ndarray
    ft: np.ndarray  # Added Force-Torque State

    @staticmethod
    def from_robot(
        cartesian: np.ndarray,
        joints: np.ndarray,
        gripper: float,
        aa: np.ndarray,
        ft: np.ndarray,
    ) -> "RobotState":
        return RobotState(
            cartesian[0],
            cartesian[1],
            cartesian[2],
            gripper,
            joints[0],
            joints[1],
            joints[2],
            joints[3],
            joints[4],
            joints[5],
            joints[6],
            aa,
            ft,
        )

    def cartesian_pos(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])

    def quat(self) -> np.ndarray:
        return _quat_from_aa(self.aa)

    def joints(self) -> np.ndarray:
        return np.array([self.j1, self.j2, self.j3, self.j4, self.j5, self.j6, self.j7])

    def gripper_pos(self) -> float:
        return self.gripper
    
    def ft_sensor(self) -> np.ndarray:
        return self.ft


class Rate:
    def __init__(self, *, duration):
        self.duration = duration
        self.last = time.time()

    def sleep(self, duration=None) -> None:
        duration = self.duration if duration is None else duration
        assert duration >= 0
        now = time.time()
        passed = now - self.last
        remaining = duration - passed
        assert passed >= 0
        if remaining > 0.0001:
            time.sleep(remaining)
        self.last = time.time()


class XArmRobot(Robot):
    GRIPPER_OPEN = 800
    GRIPPER_CLOSE = 0
    DEFAULT_MAX_DELTA = 0.05

    def num_dofs(self) -> int:
        return 8

    def get_joint_state(self) -> np.ndarray:
        state = self.get_state()
        gripper = state.gripper_pos()
        all_dofs = np.concatenate([state.joints(), np.array([gripper])])
        return all_dofs

    def command_joint_state(self, joint_state: np.ndarray) -> None:
        """
        Legacy wrapper. Default assumes zero wrench if called directly.
        """
        if len(joint_state) == 7:
            self.set_command(joint_state, None, None)
        elif len(joint_state) == 8:
            self.set_command(joint_state[:7], None, joint_state[7])
        else:
            raise ValueError(
                f"Invalid joint state: {joint_state}, len={len(joint_state)}"
            )

    def stop(self):
        self.running = False
        if self.robot is not None:
            self.robot.set_mode(0)
            self.robot.set_state(0)
            self.robot.disconnect()

        if self.command_thread is not None:
            self.command_thread.join()

    def __init__(
        self,
        ip: str = "192.168.1.226",
        real: bool = True,
        control_frequency: float = 100.0, # Increased freq for admittance stability
        max_delta: float = DEFAULT_MAX_DELTA,
    ):
        print(ip)
        self.real = real
        self.max_delta = max_delta
        
        # === Admittance Parameters ===
        # M: Mass [kg, ... kg*m^2]
        self.M = np.array([0.5, 0.5, 0.5, 0.05, 0.05, 0.05], dtype=np.float64)
        # K: Stiffness [N/m, ... Nm/rad]
        self.K = np.array([200.0, 200.0, 200.0, 10.0, 10.0, 10.0], dtype=np.float64)
        # B: Damping = 2 * damping_ratio * sqrt(M*K)
        damping_ratio = 4.0
        self.B = damping_ratio * 2 * np.sqrt(self.M * self.K)
        
        # Deadzone for FT sensor [N, N, N, Nm, Nm, Nm]
        self.DEADZONE = np.array([1.5, 1.5, 1.5, 0.3, 0.3, 0.3]) 
        # Max deviation limits [m, rad]
        self.MAX_DEVIATION = np.array([0.1, 0.1, 0.1, 0.5, 0.5, 0.5]) 

        # State vars
        self.velocity = np.zeros(6)
        self.deviation = np.zeros(6)
        self.filters = [LowPassFilter(alpha=0.1) for _ in range(6)]

        # Control references
        self.ref_pos_xyz_mm = np.zeros(3)
        self.ref_rpy_deg = np.zeros(3)

        if real:
            from xarm.wrapper import XArmAPI
            self.robot = XArmAPI(ip, is_radian=True)
        else:
            self.robot = None

        self._control_frequency = control_frequency
        self._clear_error_states()
        self._set_gripper_position(self.GRIPPER_OPEN)

        self.last_state_lock = threading.Lock()
        self.target_command_lock = threading.Lock()
        
        self.last_state = self._update_last_state()
        
        # Initialize target command (Joints + Wrench)
        self.target_command = {
            "joints": self.last_state.joints(),
            "wrench": np.zeros(6),
            "gripper": 0,
        }
        
        # Initialize internal Cartesian reference based on initial joints
        self._update_reference_from_joints(self.last_state.joints())

        self.running = True
        self.command_thread = None
        if real:
            self.command_thread = threading.Thread(target=self._robot_thread)
            self.command_thread.start()

    def get_state(self) -> RobotState:
        with self.last_state_lock:
            return self.last_state

    def set_command(self, 
                    joints: np.ndarray, 
                    wrench: Optional[np.ndarray] = None, 
                    gripper: Optional[float] = None) -> None:
        """
        Set command for Admittance Controller.
        
        Args:
            joints (np.ndarray): Target joint positions (7 DOF). 
                                 Used to calculate the Cartesian attractor pose.
            wrench (np.ndarray): Target Force/Torque [Fx, Fy, Fz, Tx, Ty, Tz].
                                 If None, assumes 0 (Compliance).
            gripper (float): Gripper position.
        """
        with self.target_command_lock:
            cmd = {}
            if joints is not None:
                cmd["joints"] = joints
                # Immediately update the Cartesian Attractor using FK
                self._update_reference_from_joints(joints)
            
            if wrench is not None:
                assert wrench.shape == (6,), f"Wrench must be 6D, got {wrench.shape}"
                cmd["wrench"] = wrench
            else:
                # If wrench is not provided, keep previous or default to 0? 
                # Usually keep previous if not specified, or use default 0. 
                # Here we keep previous to avoid sudden jumps if only joints are updated.
                pass
                
            if gripper is not None:
                cmd["gripper"] = gripper
            
            self.target_command.update(cmd)

    def _update_reference_from_joints(self, joints: np.ndarray):
        """Helper to convert Target Joints -> Target Cartesian Reference (Attractor)."""
        if self.robot is None:
            return
        
        # Get Forward Kinematics
        # input_is_radian=True, return_is_radian=False (we need degrees for Admittance math)
        ret, tmp_pose = self.robot.get_forward_kinematics(
            joints, input_is_radian=True, return_is_radian=False
        )
        if ret == 0 and tmp_pose is not None:
            self.ref_pos_xyz_mm = np.array(tmp_pose[:3], dtype=np.float64)
            self.ref_rpy_deg = np.array(tmp_pose[3:], dtype=np.float64)

    def _clear_error_states(self):
        if self.robot is None:
            return
        self.robot.clean_error()
        self.robot.clean_warn()
        self.robot.motion_enable(True)
        time.sleep(1)
        self.robot.set_mode(0) # Position mode for setup
        self.robot.set_state(state=0)
        time.sleep(1)
        
        # === Critical Admittance Setup ===
        # 1. Set Load (From your example)
        print(">>> Setting TCP Load...")
        self.robot.set_tcp_load(weight=1.014, center_of_gravity=[0.39, 3.62, 65.45])
        time.sleep(0.5)

        # 2. Set TCP Offset
        tcp_z_offset = 180.0 
        self.robot.set_tcp_offset([0, 0, tcp_z_offset, 0, 0, 0])
        time.sleep(0.5)

        # 3. Zero FT Sensor
        self.robot.set_ft_sensor_enable(1)
        self.robot.set_ft_sensor_mode(0) 
        time.sleep(0.5)
        print(">>> Zeroing FT Sensor...")
        self.robot.set_ft_sensor_zero()
        time.sleep(1.0)

        # 4. Set Mode 1 (Servo Cartesian) for Admittance execution
        # Even though input is joints, we drive in Cartesian to apply force offsets cleanly
        self.robot.set_mode(1)
        time.sleep(1)
        self.robot.set_collision_sensitivity(0)
        time.sleep(1)
        self.robot.set_state(state=0)
        time.sleep(1)
        
        self.robot.set_gripper_enable(True)
        time.sleep(1)
        self.robot.set_gripper_mode(0)
        time.sleep(1)
        self.robot.set_gripper_speed(3000)
        time.sleep(1)

    def _get_gripper_pos(self) -> float:
        if self.robot is None:
            return 0.0
        code, gripper_pos = self.robot.get_gripper_position()
        while code != 0 or gripper_pos is None:
            # print(f"Error code {code} in get_gripper_position(). {gripper_pos}")
            time.sleep(0.001)
            code, gripper_pos = self.robot.get_gripper_position()
            if code == 22:
                self._clear_error_states()

        normalized_gripper_pos = (gripper_pos - self.GRIPPER_OPEN) / (
            self.GRIPPER_CLOSE - self.GRIPPER_OPEN
        )
        return normalized_gripper_pos

    def _set_gripper_position(self, pos: int) -> None:
        if self.robot is None:
            return
        self.robot.set_gripper_position(pos, wait=False)

    def _robot_thread(self):
        dt = 1 / self._control_frequency
        rate = Rate(duration=dt)
        step_times = []
        count = 0

        print(">>> Admittance Control Loop Started")

        while self.running:
            s_t = time.time()
            # 1. Update State (read sensors)
            self.last_state = self._update_last_state()
            
            # 2. Get Targets
            with self.target_command_lock:
                target_wrench = self.target_command["wrench"]
                gripper_command = self.target_command["gripper"]
                # self.ref_pos_xyz_mm / self.ref_rpy_deg are updated in set_command
            
            # 3. Admittance Control Logic
            if self.robot is not None:
                # Read FT Sensor
                code_ft, ft_data = self.robot.get_ft_sensor_data()
                # Read current pose (needed for rotation matrix)
                code_pos, curr_pose = self.robot.get_position(is_radian=False)

                if code_ft == 0 and ft_data is not None and code_pos == 0:
                    curr_rpy_deg = curr_pose[3:]

                    # Transform Force: Tool -> Base
                    rot_matrix = _get_rotation_matrix_from_rpy(curr_rpy_deg)
                    
                    f_tool = np.array(ft_data[:3])
                    t_tool = np.array(ft_data[3:])
                    
                    f_base = rot_matrix @ f_tool
                    t_base = rot_matrix @ t_tool
                    
                    wrench_base_raw = np.concatenate([f_base, t_base])

                    # Filter
                    wrench_base = np.zeros(6)
                    for i in range(6):
                        wrench_base[i] = self.filters[i].update(wrench_base_raw[i])

                    # Deadzone
                    wrench_filtered = np.where(np.abs(wrench_base) < self.DEADZONE, 0.0, wrench_base)

                    # Drive Wrench (Measured - Target)
                    wrench_drive = wrench_filtered - target_wrench

                    ############### explicit intergration ###############
                    # Dynamics Update
                    # acc = (F_drive - B*v - K*x) / M
                    # acc = (wrench_drive - self.B * self.velocity - self.K * self.deviation) / self.M
                    # self.velocity += acc * dt
                    # self.velocity *= 0.98 # Decay
                    # self.deviation += self.velocity * dt


                    ############### implicit integration ###############
                    acc_no_damping = (wrench_drive - self.K * self.deviation) / self.M
                    self.velocity = (self.velocity + acc_no_damping * dt) / (1.0 + (self.B / self.M) * dt)
                    self.velocity *= 0.98 
                    self.deviation += self.velocity * dt

                    
                    # Clip
                    self.deviation = np.clip(self.deviation, -self.MAX_DEVIATION, self.MAX_DEVIATION)

                    # Apply deviation to Cartesian Attractor
                    delta_pos_mm = self.deviation[:3] * 1000.0
                    delta_rpy_deg = np.degrees(self.deviation[3:])
                    
                    final_pos_mm = self.ref_pos_xyz_mm + delta_pos_mm
                    final_rpy_deg = self.ref_rpy_deg + delta_rpy_deg
                    
                    cmd_pose = list(final_pos_mm) + list(final_rpy_deg)

                    # Send Command (Cartesian Servo is smoother than resolving IK to joints manually)
                    ret = self.robot.set_servo_cartesian(cmd_pose, is_radian=False)
                    if ret in [1, 9]:
                        self._clear_error_states()

            # 4. Gripper Control
            if gripper_command is not None:
                set_point = gripper_command
                self._set_gripper_position(
                    self.GRIPPER_OPEN
                    + set_point * (self.GRIPPER_CLOSE - self.GRIPPER_OPEN)
                )

            rate.sleep()
            step_times.append(time.time() - s_t)
            count += 1
            if count % 100 == 0:
                frequency = 1 / np.mean(step_times)
                print(
                    f"Frequency: {frequency:10.3f} Hz | Deviation(mm): {self.deviation[:3]*1000}"
                )
                step_times = []

    def _update_last_state(self) -> RobotState:
        with self.last_state_lock:
            if self.robot is None:
                return RobotState(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, np.zeros(3), np.zeros(6))

            gripper_pos = self._get_gripper_pos()

            code, servo_angle = self.robot.get_servo_angle(is_radian=True)
            while code != 0:
                # print(f"Error code {code} in get_servo_angle().")
                time.sleep(0.002)
                code, servo_angle = self.robot.get_servo_angle(is_radian=True)

            code, cart_pos = self.robot.get_position_aa(is_radian=True)
            while code != 0:
                # print(f"Error code {code} in get_position().")
                time.sleep(0.002)
                code, cart_pos = self.robot.get_position_aa(is_radian=True)
                
            # Read Force Sensor
            code_ft, ft_data = self.robot.get_ft_sensor_data()
            if code_ft != 0 or ft_data is None:
                ft_data = np.zeros(6)

            cart_pos = np.array(cart_pos)
            aa = cart_pos[3:]
            cart_pos[:3] /= 1000

            return RobotState.from_robot(
                cart_pos,
                np.array(servo_angle),
                gripper_pos,
                aa,
                np.array(ft_data), # Store force data
            )

    def _set_position(self, joints: np.ndarray) -> None:
        """
        Deprecated in Admittance Mode, but kept for interface compatibility.
        """
        if self.robot is None:
            return
        # In this Admittance implementation, we prefer set_command()
        # which goes through the loop. 
        self.set_command(joints)

    def get_observations(self) -> Dict[str, np.ndarray]:
        """
        Get all observations including Force/Torque.
        """
        state = self.get_state()
        pos_quat = np.concatenate([state.cartesian_pos(), state.quat()])
        joints = self.get_joint_state() # 7 joints + 1 gripper
        return {
            "joint_positions": joints,
            "joint_velocities": joints, # Assuming similar to positions for now
            "ee_pos_quat": pos_quat,
            "gripper_position": np.array([state.gripper_pos()]),
            "ft_sensor": state.ft_sensor() # 6-DOF [Fx, Fy, Fz, Tx, Ty, Tz]
        }


def main():
    ip = "192.168.1.245"
    robot = XArmRobot(ip, control_frequency=50.0)
    
    time.sleep(2)
    print("State:", robot.get_state())

    # Example: Hold current joint position, but apply 0 force target
    # This enables compliance (pushing the robot works)
    current_joints = robot.get_state().joints()
    target_wrench = np.zeros(6)
    
    print(">>> Test: Compliance Mode (Joint Hold + Admittance)")
    robot.set_command(joints=current_joints, wrench=target_wrench)

    try:
        start_time = time.time()
        while time.time() - start_time < 60:
            time.sleep(0.1)
            obs = robot.get_observations()
            # print(f"Force: {obs['ft_sensor']}")
    except KeyboardInterrupt:
        pass

    print("end")
    robot.stop()


if __name__ == "__main__":
    main()