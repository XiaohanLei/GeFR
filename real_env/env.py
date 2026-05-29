import time
from typing import Any, Dict, Optional

import numpy as np

from real_env.cameras.camera import CameraDriver
from real_env.robots.robot import Robot


# class Rate:
#     def __init__(self, rate: float):
#         self.last = time.time()
#         self.rate = rate

#     def sleep(self) -> None:
#         while self.last + 1.0 / self.rate > time.time():
#             time.sleep(0.0001)
#         self.last = time.time()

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


class RobotEnv:
    def __init__(
        self,
        robot: Robot,
        control_rate_hz: float = 100.0,
        camera_dict: Optional[Dict[str, CameraDriver]] = None,
    ) -> None:
        self._robot = robot
        self._rate = Rate(control_rate_hz)
        self._camera_dict = {} if camera_dict is None else camera_dict

    def robot(self) -> Robot:
        """Get the robot object.

        Returns:
            robot: the robot object.
        """
        return self._robot

    def __len__(self):
        return 0

    def step(self, joints: np.ndarray) -> Dict[str, Any]:
        """Step the environment forward.

        Args:
            joints: joint angles command to step the environment with.

        Returns:
            obs: observation from the environment.
        """
        assert len(joints) == (
            self._robot.num_dofs()
        ), f"input:{len(joints)}, robot:{self._robot.num_dofs()}"
        assert self._robot.num_dofs() == len(joints)
        self._robot.command_joint_state(joints)
        self._rate.sleep()
        return self.get_obs()

    def get_obs(self) -> Dict[str, Any]:
        """Get observation from the environment.

        Returns:
            obs: observation from the environment.
        """
        observations = {}
        for name, camera in self._camera_dict.items():
            image, depth, intrinsic, depth_scale = camera.read()
            observations[f"{name}_rgb"] = image
            observations[f"{name}_depth"] = depth
            observations[f"{name}_intrinsic"] = intrinsic
            observations[f"{name}_depth_scale"] = depth_scale

        robot_obs = self._robot.get_observations()
        assert "joint_positions" in robot_obs
        assert "joint_velocities" in robot_obs
        assert "ee_pos_quat" in robot_obs
        observations["joint_positions"] = robot_obs["joint_positions"]
        observations["joint_velocities"] = robot_obs["joint_velocities"]
        observations["ee_pos_quat"] = robot_obs["ee_pos_quat"]
        observations["gripper_position"] = robot_obs["gripper_position"]
        return observations
    

class XHandEnv:
    def __init__(
        self,
        robot: Robot,
        control_rate_hz: float = 100.0,
        camera_dict: Optional[Dict[str, CameraDriver]] = None,
    ) -> None:
        self._robot = robot
        self._rate = Rate(control_rate_hz)
        self._camera_dict = {} if camera_dict is None else camera_dict

    def robot(self) -> Robot:
        """Get the robot object.

        Returns:
            robot: the robot object.
        """
        return self._robot

    def __len__(self):
        return 0

    def step(self, joints: np.ndarray) -> Dict[str, Any]:
        """Step the environment forward.

        Args:
            joints: joint angles command to step the environment with.

        Returns:
            obs: observation from the environment.
        """
        # PRESET_ACTIONS = {  # 预设动作（角度：度 -> 转换为弧度）
        #     'fist': [11.85, 74.58, 40, -3.08, 106.02, 110, 109.75, 107.56, 107.66, 110, 109.1, 109.15],
        #     'palm': [0, 80.66, 33.2, 0.00, 5.11, 0, 6.53, 0, 6.76, 4.41, 10.13, 0],
        #     'v': [38.32, 90, 52.08, 6.21, 2.6, 0, 2.1, 0, 110, 110, 110, 109.23],
        #     'ok': [45.88, 41.54, 67.35, 2.22, 80.45, 70.82, 31.37, 10.39, 13.69, 16.88, 1.39, 10.55]
        # }
        # # random select one action
        # # action_name = np.random.choice(list(PRESET_ACTIONS.keys()))
        # joints = np.array(PRESET_ACTIONS['v']) / 180.0 * np.pi
        # print("joints:", joints)

        # assert len(joints) == (
        #     self._robot.num_dofs()
        # ), f"input:{len(joints)}, robot:{self._robot.num_dofs()}"
        # assert self._robot.num_dofs() == len(joints)


        joints = joints[-12:]
        self._robot.command_joint_state(joints)
        self._rate.sleep()
        return self.get_obs()

    def get_obs(self) -> Dict[str, Any]:
        """Get observation from the environment.

        Returns:
            obs: observation from the environment.
        """
        observations = {}
        for name, camera in self._camera_dict.items():
            image, depth, intrinsic, depth_scale = camera.read()
            observations[f"{name}_rgb"] = image
            observations[f"{name}_depth"] = depth
            observations[f"{name}_intrinsic"] = intrinsic
            observations[f"{name}_depth_scale"] = depth_scale

        robot_obs = self._robot.get_observations()
        observations["joint_positions"] = robot_obs["joint_positions"]
        observations["fingertip_pressure"] = robot_obs["fingertip_pressure"]

        return observations


class XArmXHandEnv:
    def __init__(
        self,
        robot_xarm: Robot,
        robot_xhand: Robot,
        control_rate_hz: float = 100.0,
        camera_dict: Optional[Dict[str, CameraDriver]] = None,
    ) -> None:
        self._xarm = robot_xarm
        self._xhand = robot_xhand
        self._rate = Rate(control_rate_hz)
        self._camera_dict = {} if camera_dict is None else camera_dict

        self.control = False
        self.last_info = False


    def __len__(self):
        return 0

    def step(self, joints: np.ndarray, info) -> Dict[str, Any]:
        """Step the environment forward.

        Args:
            joints: joint angles command to step the environment with.

        Returns:
            obs: observation from the environment.
        """
        xarm_7qpos = joints[:7]
        xhand_12qpos = joints[7:]

        xarm_qpos = np.concatenate([xarm_7qpos])

        if info and (self.last_info != info): # rising edge
            print("Toggle Control State:", not self.control)
            self.control = not self.control # toggle control state
        self.last_info = info

        if self.control:
            self._xarm.command_joint_state(xarm_qpos)
            # self._xhand.command_joint_state(xhand_12qpos)
        else:
            pass


        self._rate.sleep()
        return self.get_obs()

    def get_obs(self) -> Dict[str, Any]:
        """Get observation from the environment.

        Returns:
            obs: observation from the environment.
        """
        observations = {}
        for name, camera in self._camera_dict.items():
            image, depth, intrinsic, depth_scale = camera.read()
            observations[f"{name}_rgb"] = image
            observations[f"{name}_depth"] = depth
            observations[f"{name}_intrinsic"] = intrinsic
            observations[f"{name}_depth_scale"] = depth_scale

            # for high res camera, only return image
            # image = camera.read()
            # observations[f"{name}_rgb"] = image

        xhand_obs = self._xhand.get_observations()
        observations["xand_joint_positions"] = xhand_obs["joint_positions"]
        observations["fingertip_pressure"] = xhand_obs["fingertip_pressure"]

        xarm_obs = self._xarm.get_observations()
        observations["joint_positions"] = np.concatenate([xarm_obs["joint_positions"][:7], xhand_obs["joint_positions"]], axis=0) # 7 + 12
        # observations["joint_positions"] = xarm_obs["joint_positions"][:7] # 7
        observations["ee_pos_quat"] = xarm_obs["ee_pos_quat"]

        return observations



class BiamXArmXHandEnv:
    def __init__(
        self,
        robot_xarm: Robot,
        robot_xhand: Robot,
        robot_xarm_left: Robot,
        robot_xhand_left: Robot,
        control_rate_hz: float = 100.0,
        camera_dict: Optional[Dict[str, CameraDriver]] = None,
    ) -> None:
        self._xarm = robot_xarm
        self._xhand = robot_xhand
        self._xarm_left = robot_xarm_left
        self._xhand_left = robot_xhand_left
        self._rate = Rate(control_rate_hz)
        self._camera_dict = {} if camera_dict is None else camera_dict

        self.control = False
        self.last_info = False


    def __len__(self):
        return 0

    def step(self, joints: np.ndarray, info) -> Dict[str, Any]:
        """Step the environment forward.

        Args:
            joints: joint angles command to step the environment with.

        Returns:
            obs: observation from the environment.
        """
        xarm_7qpos = joints[:7]
        xhand_12qpos = joints[7:19]
        xarm_7qpos_left = joints[19:26]
        xhand_12qpos_left = joints[26:]



        if info and (self.last_info != info): # rising edge
            print("Toggle Control State:", not self.control)
            self.control = not self.control # toggle control state
        self.last_info = info

        if self.control:
            self._xarm.command_joint_state(xarm_7qpos)
            self._xhand.command_joint_state(xhand_12qpos)
            self._xarm_left.command_joint_state(xarm_7qpos_left)
            self._xhand_left.command_joint_state(xhand_12qpos_left)
        else:
            pass


        self._rate.sleep()
        return self.get_obs()

    def get_obs(self) -> Dict[str, Any]:
        """Get observation from the environment.

        Returns:
            obs: observation from the environment.
        """
        observations = {}
        for name, camera in self._camera_dict.items():
            image, depth, intrinsic, depth_scale = camera.read()
            observations[f"{name}_rgb"] = image
            observations[f"{name}_depth"] = depth
            observations[f"{name}_intrinsic"] = intrinsic
            observations[f"{name}_depth_scale"] = depth_scale

            # for high res camera, only return image
            # image = camera.read()
            # observations[f"{name}_rgb"] = image

        xhand_obs_right = self._xhand.get_observations()
        xarm_obs_right = self._xarm.get_observations()
        xhand_obs_left = self._xhand_left.get_observations()
        xarm_obs_left = self._xarm_left.get_observations()

        xhand_right_jp = xhand_obs_right["joint_positions"]
        xhand_left_jp = xhand_obs_left["joint_positions"]
        xarm_right_jp = xarm_obs_right["joint_positions"]
        xarm_left_jp = xarm_obs_left["joint_positions"]

        xhand_right_pressure = xhand_obs_right["fingertip_pressure"]
        xhand_left_pressure = xhand_obs_left["fingertip_pressure"]

        observations["joint_positions"] = np.concatenate([xarm_right_jp[:7], xhand_right_jp,
                                                        xarm_left_jp[:7], xhand_left_jp], axis=0)
        observations["ee_pos_quat_right"] = xarm_obs_right["ee_pos_quat"]
        observations["ee_pos_quat_left"] = xarm_obs_left["ee_pos_quat"]
        observations["fingertip_pressure"] = np.concatenate([xhand_right_pressure, xhand_left_pressure], axis=0)

        return observations


from real_env.robots.xarm_admittacev3 import XArmRobot
class AdmittanceEnv:
    def __init__(
        self,
        robot: XArmRobot,
        control_rate_hz: float = 30.0,
        camera_dict: Optional[Dict[str, CameraDriver]] = None,
    ) -> None:
        self._robot = robot
        self._rate = Rate(control_rate_hz)
        self._camera_dict = {} if camera_dict is None else camera_dict

    def robot(self) -> Robot:
        """Get the robot object.

        Returns:
            robot: the robot object.
        """
        return self._robot

    def __len__(self):
        return 0

    def step(self, action: np.ndarray) -> Dict[str, Any]:
        """Step the environment forward.

        Args:
            joints: joint angles command to step the environment with.

        Returns:
            obs: observation from the environment.
        """
        try:
            action = action['action']
        except:
            action = action
        # self._robot.command_joint_state(action)
        self._robot.set_command(joints=action[:7], gripper=action[7], wrench=action[8:])
        self._rate.sleep()
        return self.get_obs()

    def get_obs(self) -> Dict[str, Any]:
        """Get observation from the environment.

        Returns:
            obs: observation from the environment.
        """
        observations = {}
        for name, camera in self._camera_dict.items():
            image, depth, intrinsic, depth_scale, pc_frame = camera.read()
            # observations[f"{name}_rgb"] = image
            # observations[f"{name}_depth"] = depth
            # observations[f"{name}_intrinsic"] = intrinsic
            # observations[f"{name}_depth_scale"] = depth_scale
            observations[f"{name}_pc"] = pc_frame

        robot_obs = self._robot.get_observations()

        observations["joint_positions"] = robot_obs["joint_positions"]
        observations["ee_pos_quat"] = robot_obs["ee_pos_quat"]
        observations["gripper_position"] = robot_obs["gripper_position"]
        observations["ft_sensor"] = robot_obs["ft_sensor"]

        return observations
    

def main() -> None:
    pass


if __name__ == "__main__":
    main()
