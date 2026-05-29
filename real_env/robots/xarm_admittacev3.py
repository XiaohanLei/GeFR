import dataclasses
import threading
import time
from typing import Dict, Optional, List

import numpy as np
from pyquaternion import Quaternion
from scipy.spatial.transform import Rotation as R
from real_env.constants import scene_box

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
    quat = quat / norm

    Q = Quaternion(w=quat[3], x=quat[0], y=quat[1], z=quat[2])
    angle = Q.angle
    axis = Q.axis
    if np.abs(angle) < 1e-6:
        return np.zeros(3)
    aa = axis * angle
    return aa


def _quat_from_aa(aa: np.ndarray) -> np.ndarray:
    """Convert an axis-angle representation to a quaternion."""
    assert aa.shape == (3,), "Input axis-angle must be a 3D vector."
    norm = np.linalg.norm(aa)
    if norm < 1e-6:
        return np.array([0.0, 0.0, 0.0, 1.0])
        
    axis = aa / norm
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
    ft: np.ndarray
    rot_matrix: np.ndarray

    @staticmethod
    def from_robot(
        cartesian: np.ndarray,
        joints: np.ndarray,
        gripper: float,
        aa: np.ndarray,
        ft: np.ndarray,
        rot_matrix: np.ndarray,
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
            rot_matrix,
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
    
    def rotation_matrix(self) -> np.ndarray:
        return self.rot_matrix


class Rate:
    """
    Modified Rate class to prevent clock drift.
    Uses absolute time targets instead of relative sleep.
    """
    def __init__(self, frequency):
        self.period = 1.0 / frequency
        self.next_wake_time = time.time()

    def sleep(self) -> None:
        now = time.time()
        # Calculate the next scheduled wake-up time
        self.next_wake_time += self.period
        
        # Calculate how long to sleep
        sleep_duration = self.next_wake_time - now
        
        if sleep_duration > 0:
            time.sleep(sleep_duration)
        else:
            # We are running late (lagging).
            # If we are lagging significantly (e.g., more than 1 cycle), 
            # we reset the schedule to prevent a burst of 0-sleep loops trying to catch up.
            if sleep_duration < -self.period:
                 self.next_wake_time = now


class XArmRobot(Robot):
    GRIPPER_OPEN = 850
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
        self._gripper_thread_running = False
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
        control_frequency: float = 200.0,
        max_delta: float = DEFAULT_MAX_DELTA,
    ):
        self.real = real
        self.max_delta = max_delta
        
        # === Params 1 ===
        self.M = np.array([1.5, 1.5, 1.5, 0.1, 0.1, 0.1], dtype=np.float64)
        self.K = np.array([150.0, 150.0, 150.0, 5.0, 5.0, 5.0], dtype=np.float64)
        damping_ratio = 4.0
        self.B = damping_ratio * 2 * np.sqrt(self.M * self.K)

        # === Params 2 ===
        # self.M = np.array([1.5, 1.5, 1.5, 0.1, 0.1, 0.1], dtype=np.float64)
        # self.K = np.array([200.0, 200.0, 2000., 800.0, 800.0, 800.0], dtype=np.float64)
        # self.B = 4.0 * 2 * np.sqrt(self.M * self.K)


        
        # self.DEADZONE = np.array([1.0, 1.0, 1.0, 0.15, 0.15, 0.15])
        # self.MAX_DEVIATION = np.array([0.1, 0.1, 0.1, 0.5, 0.5, 0.5]) 
        self.DEADZONE = np.array([1.5, 1.5, 1.5, 0.2, 0.2, 0.2])
        self.MAX_DEVIATION = np.array([0.15, 0.15, 0.15, 0.5, 0.5, 0.5])

        self.velocity = np.zeros(6)
        self.deviation = np.zeros(6)
        self.filter = LowPassFilter(alpha=0.15) 

        self.ref_pos_xyz_mm = np.zeros(3)
        self.ref_rpy_deg = np.zeros(3)

        # ==========================================
        self.correction_pos_xyz_mm = np.zeros(3)
        self.correction_xyz_filter = LowPassFilter(alpha=0.15)
        # ==========================================

        if real:
            from xarm.wrapper import XArmAPI
            self.robot = XArmAPI(ip, is_radian=True, report_type='rich')
        else:
            self.robot = None

        self._control_frequency = control_frequency
        self._clear_error_states()
        self._set_gripper_position(self.GRIPPER_OPEN)

        self.last_state_lock = threading.Lock()
        self.target_command_lock = threading.Lock()
        
        self._cached_gripper_pos = 0.0
        self.last_state = self._update_last_state()
        
        self.target_command = {
            "joints": self.last_state.joints(),
            "wrench": np.zeros(6),
            "gripper": 0,
        }
        
        self._update_reference_from_joints(self.last_state.joints())

        self._gripper_thread_running = True

        self._last_sent_gripper_pos = None 
        self._gripper_cmd_threshold = 20.0

        self.running = True
        self.command_thread = None
        if real:
            self.command_thread = threading.Thread(target=self._robot_thread)
            self.command_thread.start()

            self._gripper_thread = threading.Thread(target=self._gripper_update_loop, daemon=True)
            self._gripper_thread.start()

    def get_state(self) -> RobotState:
        with self.last_state_lock:
            return self.last_state

    def set_command(self, 
                    joints: np.ndarray, 
                    wrench: Optional[np.ndarray] = None, 
                    gripper: Optional[float] = None) -> None:
        with self.target_command_lock:
            cmd = {}
            if joints is not None:
                cmd["joints"] = joints
                self._update_reference_from_joints(joints)
            
            if wrench is not None:
                assert wrench.shape == (6,), f"Wrench must be 6D, got {wrench.shape}"
                cmd["wrench"] = wrench
                
            if gripper is not None:
                cmd["gripper"] = gripper
            
            self.target_command.update(cmd)

    def _gripper_update_loop(self):
        # Use simple sleep here as precision isn't critical for gripper polling
        rate = Rate(frequency=20.0)  # Polling at 40 Hz
        while self._gripper_thread_running:

            if self.robot and self.robot.connected:
                pos = self._get_gripper_pos_internal()
                self._cached_gripper_pos = pos
            rate.sleep()


    def _update_reference_from_joints(self, joints: np.ndarray):
        if self.robot is None:
            return
        
        ret, tmp_pose = self.robot.get_forward_kinematics(
            joints, input_is_radian=True, return_is_radian=False
        )
        if ret == 0 and tmp_pose is not None:
            self.ref_pos_xyz_mm = np.array(tmp_pose[:3], dtype=np.float64)
            self.ref_rpy_deg = np.array(tmp_pose[3:], dtype=np.float64)

            for i in range(3):
                min_limit = scene_box[i][0]
                max_limit = scene_box[i][1]
                
                if min_limit is not None:
                    self.ref_pos_xyz_mm[i] = max(self.ref_pos_xyz_mm[i], min_limit * 1000.0)
                
                if max_limit is not None:
                    self.ref_pos_xyz_mm[i] = min(self.ref_pos_xyz_mm[i], max_limit * 1000.0)

    def _clear_error_states(self):
        if self.robot is None:
            return
        self.robot.clean_error()
        self.robot.clean_warn()


        print(">>> [Init] release bus...")
        self.robot.set_ft_sensor_enable(0)
        self.robot.set_gripper_enable(False)
        time.sleep(0.2) 
        

        self.robot.motion_enable(True)
        time.sleep(0.2)
        self.robot.set_mode(0)
        self.robot.set_state(state=0)
        time.sleep(0.2)
        
        print(">>> Setting TCP Load...")
        self.robot.set_tcp_load(weight=0.999, center_of_gravity=[-1.48, 0.83, 72.99])
        time.sleep(0.1)

        self.robot.set_ft_sensor_enable(1)
        self.robot.set_ft_sensor_mode(0) 
        time.sleep(0.2)
        print(">>> Zeroing FT Sensor...")
        self.robot.set_ft_sensor_zero()
        time.sleep(0.2)

        self.robot.set_mode(1)
        time.sleep(0.2)
        self.robot.set_collision_sensitivity(0)
        time.sleep(0.2)
        self.robot.set_state(state=0)
        time.sleep(0.2)
        
        self.robot.set_gripper_enable(True)
        time.sleep(0.2)
        self.robot.set_gripper_mode(0)
        time.sleep(0.2)
        self.robot.set_gripper_speed(3000)
        time.sleep(0.2)



    def _get_gripper_pos_internal(self) -> float:
        if self.robot is None:
            return 0.0
        code, gripper_pos = self.robot.get_gripper_position()
        # code, gripper_pos = self.robot.get_gripper_g2_position()
        if code != 0 or gripper_pos is None:
            return self._cached_gripper_pos

        normalized_gripper_pos = (gripper_pos - self.GRIPPER_OPEN) / (
            self.GRIPPER_CLOSE - self.GRIPPER_OPEN
        )
        return normalized_gripper_pos

    def _get_gripper_pos(self) -> float:
        return self._cached_gripper_pos

    def _set_gripper_position(self, pos: int) -> None:
        if self.robot is None:
            return
        self.robot.set_gripper_position(pos, wait=False)
        # self.robot.set_gripper_g2_position(pos, wait=False, force=40)

    def _robot_thread(self):
        # Initialize the robust Rate class
        rate = Rate(frequency=self._control_frequency)
        dt = 1.0 / self._control_frequency
        
        step_times = []
        count = 0

        MAX_POTENTIAL_ENERGY = 0.02
        DISSIPATION_FACTOR = 4.0

        print(">>> Admittance Control Loop Started (Scheme 2: Report Mode)")

        while self.running:
            s_t = time.time()
            
            # 1. Update State
            self.last_state = self._update_last_state()
            
            # 2. Get Targets
            with self.target_command_lock:
                target_wrench = self.target_command["wrench"]
                gripper_command = self.target_command["gripper"]

            # 3. Admittance Control Logic
            if self.robot is not None:
                ft_data = self.last_state.ft_sensor()
                rot_matrix = self.last_state.rotation_matrix()

                f_tool = ft_data[:3]
                t_tool = ft_data[3:]
                
                f_base = rot_matrix @ f_tool
                t_base = rot_matrix @ t_tool
                
                wrench_base_raw = np.concatenate([f_base, t_base])
                wrench_base = self.filter.update(wrench_base_raw)
                    
                wrench_filtered = np.where(np.abs(wrench_base) < self.DEADZONE, 0.0, wrench_base)

                K_active = self.K.copy()
                # ==========================================
                self.correction_pos_xyz_mm = self.correction_xyz_filter.update(-target_wrench[:3]) * 2.
                # ==========================================


                # z_velocity = self.velocity[2]
                # if z_velocity > 0: 
                #     self.B[2] = 400.
                # else:               
                #     self.B[2] = 40.
                
                
                
                # acc_no_damping = (wrench_filtered - target_wrench - K_active * self.deviation) / self.M

                acc_no_damping = (wrench_filtered - K_active * self.deviation) / self.M
                self.velocity = (self.velocity + acc_no_damping * dt) / (1.0 + (self.B / self.M) * dt)
                self.velocity *= 0.98 
                self.deviation += self.velocity * dt
                self.deviation = np.clip(self.deviation, -self.MAX_DEVIATION, self.MAX_DEVIATION)


                # ==========================================
                # ==========================================


                delta_pos_mm = self.deviation[:3] * 1000.0
                delta_rpy_deg = np.degrees(self.deviation[3:])

                final_pos_mm = self.ref_pos_xyz_mm + delta_pos_mm + self.correction_pos_xyz_mm
                # final_pos_mm = self.ref_pos_xyz_mm + delta_pos_mm
                final_rpy_deg = self.ref_rpy_deg + delta_rpy_deg
                
                cmd_pose = list(final_pos_mm) + list(final_rpy_deg)

                ret = self.robot.set_servo_cartesian(cmd_pose, is_radian=False)
                if ret in [1, 9]:
                    self._clear_error_states()

            # 4. Gripper Control
            if gripper_command is not None:

                target_pos = (self.GRIPPER_OPEN 
                              + gripper_command * (self.GRIPPER_CLOSE - self.GRIPPER_OPEN))
                
                should_send = False
                if self._last_sent_gripper_pos is None:
                    should_send = True
                elif abs(target_pos - self._last_sent_gripper_pos) > self._gripper_cmd_threshold:
                    should_send = True
                
                if should_send:
                    self._set_gripper_position(target_pos)
                    self._last_sent_gripper_pos = target_pos 


            # Updated sleep logic handling
            rate.sleep()
            
            step_times.append(time.time() - s_t)
            count += 1
            if count % 500 == 0:
                avg_dt = np.mean(step_times)
                frequency = 1 / avg_dt
                print(
                    f"Frequency: {frequency:10.3f} Hz | Deviation(mm): {self.deviation[:3]*1000}"
                )
                step_times = []

    def _update_last_state(self) -> RobotState:
        with self.last_state_lock:
            if self.robot is None or not self.robot.connected:
                return RobotState(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, np.zeros(3), np.zeros(6), np.eye(3))
            
            gripper_pos = self._get_gripper_pos()
            servo_angle = self.robot.angles
            if servo_angle is None or len(servo_angle) < 7:
                 servo_angle = np.zeros(7)
            
            rpy_pos = self.robot.position 
            if rpy_pos is None or len(rpy_pos) < 6:
                cart_pos = np.zeros(3)
                aa = np.zeros(3)
                rot_matrix = np.eye(3)
            else:
                cart_pos = np.array(rpy_pos[:3]) / 1000.0
                rpy_rad = np.array(rpy_pos[3:])
                
                rot = R.from_euler('xyz', rpy_rad, degrees=False)
                rot_matrix = rot.as_matrix()
                
                quat = rot.as_quat() 
                aa = _aa_from_quat(np.array([quat[3], quat[0], quat[1], quat[2]]))

            ft_data = self.robot.ft_ext_force
            if ft_data is None or len(ft_data) < 6:
                ft_data = np.zeros(6)

            return RobotState.from_robot(
                cart_pos,
                np.array(servo_angle),
                gripper_pos,
                aa,
                np.array(ft_data), 
                rot_matrix,
            )

    def _set_position(self, joints: np.ndarray) -> None:
        if self.robot is None:
            return
        self.set_command(joints)

    def get_observations(self) -> Dict[str, np.ndarray]:
        state = self.get_state()
        pos_quat = np.concatenate([state.cartesian_pos(), state.quat()])
        joints = self.get_joint_state()
        return {
            "joint_positions": joints,
            "joint_velocities": joints,
            "ee_pos_quat": pos_quat,
            "gripper_position": np.array([state.gripper_pos()]),
            "ft_sensor": state.ft_sensor()
        }


def main():
    ip = "192.168.1.245"
    # Set to 45Hz as requested
    robot = XArmRobot(ip, control_frequency=200.0)
    
    time.sleep(2)
    print("State:", robot.get_state())

    current_joints = robot.get_state().joints()
    target_wrench = np.zeros(6)
    
    print(">>> Test: Compliance Mode (Joint Hold + Admittance)")
    robot.set_command(joints=current_joints, wrench=target_wrench)

    try:
        start_time = time.time()
        while time.time() - start_time < 60:
            time.sleep(0.1)
            obs = robot.get_observations()
    except KeyboardInterrupt:
        pass

    print("end")
    robot.stop()


if __name__ == "__main__":
    main()