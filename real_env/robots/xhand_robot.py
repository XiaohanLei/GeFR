import dataclasses
import threading
import time
import math
from typing import Dict, Optional, List

import numpy as np
from pyquaternion import Quaternion

from real_env.robots.robot import Robot


# XHand无笛卡尔空间/轴角需求，复用原工具函数（预留扩展）
def _aa_from_quat(quat: np.ndarray) -> np.ndarray:
    """Convert a quaternion to an axis-angle representation."""
    assert quat.shape == (4,), "Input quaternion must be a 4D vector."
    norm = np.linalg.norm(quat)
    assert norm != 0, "Input quaternion must not be a zero vector."
    quat = quat / norm

    Q = Quaternion(w=quat[3], x=quat[0], y=quat[1], z=quat[2])
    aa = Q.axis * Q.angle
    return aa


def _quat_from_aa(aa: np.ndarray) -> np.ndarray:
    """Convert an axis-angle representation to a quaternion."""
    assert aa.shape == (3,), "Input axis-angle must be a 3D vector."
    norm = np.linalg.norm(aa)
    assert norm != 0, "Input axis-angle must not be a zero vector."
    axis = aa / norm

    Q = Quaternion(axis=axis, angle=norm)
    quat = np.array([Q.x, Q.y, Q.z, Q.w])
    return quat


@dataclasses.dataclass(frozen=True)
class XHandState:
    """XHand专属状态类：12指关节+指尖压力传感器数据"""
    f1: float  
    f2: float  
    f3: float  
    f4: float  
    f5: float  
    f6: float  
    f7: float 
    f8: float  
    f9: float  
    f10: float 
    f11: float 
    f12: float  
    fingertip_pressure: np.ndarray  

    @staticmethod
    def from_hand(
        finger_joints: np.ndarray,
        fingertip_pressure: np.ndarray
    ) -> "XHandState":
        """从XHand硬件读取的原始数据构造状态"""
        assert finger_joints.shape == (12,), "XHand requires 12 finger joints"
        assert fingertip_pressure.shape == (15,), "Fingertip pressure must be 3D 5 * [fx, fy, fz]"
        return XHandState(
            f1=finger_joints[0], f2=finger_joints[1], f3=finger_joints[2],
            f4=finger_joints[3], f5=finger_joints[4], f6=finger_joints[5],
            f7=finger_joints[6], f8=finger_joints[7], f9=finger_joints[8],
            f10=finger_joints[9], f11=finger_joints[10], f12=finger_joints[11],
            fingertip_pressure=fingertip_pressure
        )

    def joints(self) -> np.ndarray:
        """返回12指关节角度数组（弧度）"""
        return np.array([
            self.f1, self.f2, self.f3, self.f4, self.f5, self.f6,
            self.f7, self.f8, self.f9, self.f10, self.f11, self.f12
        ])

    def pressure(self) -> np.ndarray:
        """返回指尖压力数组"""
        return self.fingertip_pressure


class Rate:
    """频率控制类（复用XArm逻辑）"""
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


class XHandRobot(Robot):
    """XHand机器人实现类（遵循XArmRobot代码结构）"""
    # XHand常量配置
    FINGER_NUM = 12  # 12个手指关节
    DEFAULT_MODE = 3  # 3: 位置控制模式（默认）

    DEFAULT_KP = 100  # 比例系数 120
    DEFAULT_KI = 0    # 积分系数 0
    DEFAULT_KD = 0    # 微分系数
    DEFAULT_TOR_MAX = 300  # 最大扭矩 380

    DEFAULT_KP_LEFT = 240  # 比例系数 120
    DEFAULT_KI_LEFT = 5    # 积分系数 0
    DEFAULT_KD_LEFT = 0    # 微分系数
    DEFAULT_TOR_MAX_LEFT = 450  # 最大扭矩 380

    DEFAULT_MAX_DELTA = 0.5  # 关节角度单次最大增量（弧度）
    PRESET_ACTIONS = {  # 预设动作（角度：度 -> 转换为弧度）
        'fist': [11.85, 74.58, 40, -3.08, 106.02, 110, 109.75, 107.56, 107.66, 110, 109.1, 109.15],
        'palm': [0, 80.66, 33.2, 0.00, 5.11, 0, 6.53, 0, 6.76, 4.41, 10.13, 0],
        'v': [38.32, 90, 52.08, 6.21, 2.6, 0, 2.1, 0, 110, 110, 110, 109.23],
        'ok': [45.88, 41.54, 67.35, 2.22, 80.45, 70.82, 31.37, 10.39, 13.69, 16.88, 1.39, 10.55]
    }

    def num_dofs(self) -> int:
        """返回自由度：12个手指关节"""
        return self.FINGER_NUM

    def get_joint_state(self) -> np.ndarray:
        """获取当前关节状态：12指关节角度（弧度）"""
        state = self.get_state()
        return state.joints()

    def command_joint_state(self, joint_state: np.ndarray) -> None:
        """发送关节控制命令：需为12维关节角度数组（弧度）"""
        if len(joint_state) != self.FINGER_NUM:
            raise ValueError(
                f"Invalid joint state length: {len(joint_state)}. XHand requires {self.FINGER_NUM} joints."
            )
        self.set_command(joints=joint_state)

    def stop(self):
        """停止机器人：关闭线程+断开设备"""
        self.running = False
        if self.hand_device is not None:
            self.hand_device.close()  # 关闭XHand设备连接
            self.hand_device = None

        if self.command_thread is not None:
            self.command_thread.join()
            self.command_thread = None

    def __init__(
        self,
        protocol: str = "EtherCAT",  # 通信协议：EtherCAT/RS485
        serial_port: str = "/dev/ttyUSB0",  # RS485端口（仅RS485用）
        baud_rate: int = 3000000,  # RS485波特率（仅RS485用）
        real: bool = True,  # 是否连接真实设备
        control_frequency: float = 100.0,  # 控制频率（Hz）
        max_delta: float = DEFAULT_MAX_DELTA,  # 关节角度最大增量
        hand_id: int = 0,  # XHand设备ID
        right: bool = True,  # 右手/左手标志（预留）
    ):
        # 初始化基础参数
        self.real = real
        self.protocol = protocol
        self.serial_port = serial_port
        self.baud_rate = baud_rate
        self.hand_id = hand_id
        self.max_delta = max_delta
        self._control_frequency = control_frequency
        self.hand_device = None  # XHand设备实例
        self.hand_command = None  # XHand命令结构（HandCommand_t）
        self.right = right

        # 初始化真实设备
        if real:
            from xhand_controller import xhand_control
            self.xhand_control = xhand_control
            self._init_hand_device()  # 打开设备连接
            self._init_hand_command()  # 初始化命令结构
            self._clear_error_states()  # 清理错误状态

        # 线程与锁机制（复用XArm逻辑）
        self.last_state_lock = threading.Lock()
        self.target_command_lock = threading.Lock()
        self.last_state = self._update_last_state()  # 初始状态
        self.target_command = {
            "joints": self.last_state.joints(),  # 初始目标关节：当前状态
        }
        self.running = True
        self.command_thread = None
        if real:
            # 启动控制线程
            self.command_thread = threading.Thread(target=self._hand_thread)
            self.command_thread.start()

    def get_state(self) -> XHandState:
        """获取当前XHand状态（线程安全）"""
        with self.last_state_lock:
            return self.last_state

    def set_command(self, joints: np.ndarray) -> None:
        """设置目标关节命令（线程安全）"""
        with self.target_command_lock:
            self.target_command["joints"] = joints

    def send_preset_action(self, action_name: str) -> None:
        """发送预设动作（fist/palm/v/ok）"""
        if action_name not in self.PRESET_ACTIONS:
            raise ValueError(f"Preset action '{action_name}' not found. Choose from {list(self.PRESET_ACTIONS.keys())}")
        # 角度转换：度 -> 弧度
        action_angles_deg = self.PRESET_ACTIONS[action_name]
        action_angles_rad = np.array(action_angles_deg) * math.pi / 180
        # 发送命令
        self.command_joint_state(action_angles_rad)

    def _init_hand_device(self) -> None:
        """初始化XHand设备连接（区分EtherCAT/RS485）"""
        self.hand_device = self.xhand_control.XHandControl()
        if self.protocol == "EtherCAT":
            # 枚举EtherCAT设备并打开
            ethercat_devs = self.hand_device.enumerate_devices("EtherCAT")
            if not ethercat_devs:
                raise RuntimeError("No EtherCAT XHand device found.")
            rsp = self.hand_device.open_ethercat(ethercat_devs[0])
        elif self.protocol == "RS485":
            # 打开RS485设备
            rsp = self.hand_device.open_serial(self.serial_port, self.baud_rate)
        else:
            raise ValueError(f"Unsupported protocol: {self.protocol}. Choose 'EtherCAT' or 'RS485'.")

        # 检查连接状态
        if rsp.error_code != 0:
            raise RuntimeError(f"Failed to open XHand device: {rsp.error_message}")
        print(f"XHand device opened successfully (Protocol: {self.protocol}).")

    def _init_hand_command(self) -> None:
        """初始化XHand命令结构（HandCommand_t）"""
        self.hand_command = self.xhand_control.HandCommand_t()
        # 配置12个手指的控制参数
        if self.right:
            for i in range(self.FINGER_NUM):
                self.hand_command.finger_command[i].id = i
                self.hand_command.finger_command[i].kp = self.DEFAULT_KP
                self.hand_command.finger_command[i].ki = self.DEFAULT_KI
                self.hand_command.finger_command[i].kd = self.DEFAULT_KD
                self.hand_command.finger_command[i].tor_max = self.DEFAULT_TOR_MAX
                self.hand_command.finger_command[i].mode = self.DEFAULT_MODE
                self.hand_command.finger_command[i].position = 0.5
        else:
            for i in range(self.FINGER_NUM):
                self.hand_command.finger_command[i].id = i
                self.hand_command.finger_command[i].kp = self.DEFAULT_KP_LEFT
                self.hand_command.finger_command[i].ki = self.DEFAULT_KI_LEFT
                self.hand_command.finger_command[i].kd = self.DEFAULT_KD_LEFT
                self.hand_command.finger_command[i].tor_max = self.DEFAULT_TOR_MAX_LEFT
                self.hand_command.finger_command[i].mode = self.DEFAULT_MODE
                self.hand_command.finger_command[i].position = 0.5

    def _clear_error_states(self) -> None:
        """清理 XHand 错误状态（支持 EtherCAT/RS485）"""
        if not self.real or self.hand_device is None:
            return

        max_retry = 3
        for attempt in range(max_retry):
            # 1. 调用 SDK 提供的 reset_sensor 清除错误
            try:
                # 先重置所有传感器（sensor_id=17 通常对应全手或第一个 sensor）
                rsp = self.hand_device.reset_sensor(self.hand_id, 17)
                if rsp.error_code == 0:
                    print(f"[XHand] reset_sensor success (try={attempt+1})")
                else:
                    print(f"[XHand] reset_sensor error: {rsp.error_message}")
            except Exception as e:
                print(f"[XHand] reset_sensor exception: {e}")

            # 2. 再读状态确认是否清除
            err_struct, state = self.hand_device.read_state(self.hand_id, True)
            if err_struct.error_code == 0:
                print("[XHand] Error states cleared successfully.")
                return

            print(f"[XHand] Still in error (code={err_struct.error_code}, msg={err_struct.error_message}), retrying...")
            time.sleep(0.5)

        raise RuntimeError(f"Failed to clear XHand errors after {max_retry} attempts.")
    

    def _get_finger_joints(self) -> np.ndarray:
        """读取当前12指关节角度（弧度）"""
        if not self.real or self.hand_device is None:
            return np.zeros(self.FINGER_NUM)  # 仿真模式返回0

        # 读取设备状态
        max_retry = 3
        retry_count = 0
        while retry_count < max_retry:
            err_struct, state = self.hand_device.read_state(self.hand_id, True)
            if err_struct.error_code == 0:
                # 提取12指关节角度（已为弧度）
                joints = np.array([state.finger_state[i].position for i in range(self.FINGER_NUM)])
                return joints
            time.sleep(0.1)
            self._clear_error_states()
            retry_count += 1
        raise RuntimeError(f"Failed to read XHand joints after {max_retry} retries.")

    def _get_fingertip_pressure(self) -> np.ndarray:
        """读取指尖三维压力（fx, fy, fz）"""
        if not self.real or self.hand_device is None:
            return np.zeros(15)  # 仿真模式返回0

        max_retry = 3
        retry_count = 0
        while retry_count < max_retry:
            err_struct, state = self.hand_device.read_state(self.hand_id, True)
            if err_struct.error_code == 0:
                pressure = []
                for sensor_data in state.sensor_data:
                    pressure.append([sensor_data.calc_force.fx, sensor_data.calc_force.fy, sensor_data.calc_force.fz])
                pressure = np.array(pressure)
                # print(pressure.flatten())
                return pressure.flatten() 
            time.sleep(0.1)
            self._clear_error_states()
            retry_count += 1
        raise RuntimeError(f"Failed to read fingertip pressure after {max_retry} retries.")

    def _send_hand_command(self, joints: np.ndarray) -> None:
        """发送关节控制命令到XHand"""
        if not self.real or self.hand_device is None or self.hand_command is None:
            return

        # 更新命令中的关节位置
        for i in range(self.FINGER_NUM):
            self.hand_command.finger_command[i].position = joints[i]

        # 发送命令（重试机制）
        max_retry = 3
        retry_count = 0
        while retry_count < max_retry:
            err_struct = self.hand_device.send_command(self.hand_id, self.hand_command)
            if err_struct.error_code == 0:
                return
            time.sleep(0.1)
            self._clear_error_states()
            retry_count += 1
        raise RuntimeError(f"Failed to send XHand command after {max_retry} retries.")

    def _update_last_state(self) -> XHandState:
        """更新当前XHand状态（线程安全）"""
        with self.last_state_lock:
            if not self.real:
                # 仿真模式：返回默认状态
                return XHandState.from_hand(
                    finger_joints=np.zeros(self.FINGER_NUM),
                    fingertip_pressure=np.zeros(3)
                )

            # 真实模式：读取硬件数据
            finger_joints = self._get_finger_joints()
            fingertip_pressure = self._get_fingertip_pressure()
            return XHandState.from_hand(finger_joints, fingertip_pressure)

    def _hand_thread(self) -> None:
        """XHand控制线程：按频率发送命令+更新状态"""
        rate = Rate(duration=1 / self._control_frequency)
        step_times = []
        count = 0

        while self.running:
            s_t = time.time()

            # 1. 更新当前状态
            self.last_state = self._update_last_state()

            # 2. 获取目标命令并计算增量（限制最大步长）
            with self.target_command_lock:
                target_joints = self.target_command["joints"]
            current_joints = self.last_state.joints()
            joint_delta = target_joints - current_joints
            delta_norm = np.linalg.norm(joint_delta)

            # 限制单次增量（避免动作过急）
            if delta_norm > self.max_delta:
                joint_delta = (joint_delta / delta_norm) * self.max_delta
            command_joints = current_joints + joint_delta

            # 3. 发送控制命令
            self._send_hand_command(command_joints)

            # 4. 频率控制+日志（每1000步打印一次频率）
            rate.sleep()
            step_times.append(time.time() - s_t)
            count += 1
            if count % 1000 == 0:
                frequency = 1 / np.mean(step_times)
                print(
                    f"XHand Control Frequency - mean: {frequency:10.3f} Hz, "
                    f"std: {np.std(step_times):10.3f} s, "
                    f"min: {np.min(step_times):10.3f} s, "
                    f"max: {np.max(step_times):10.3f} s"
                )
                step_times = []

    def get_observations(self) -> Dict[str, np.ndarray]:
        """获取XHand观测数据（用于算法输入）"""
        state = self.get_state()
        joints = state.joints()
        pressure = state.pressure()
        return {
            "joint_positions": joints,  # 12维关节角度（弧度）
            "fingertip_pressure": pressure,  # 3维指尖压力
            "hand_id": np.array([self.hand_id])  # 设备ID
        }


def main():
    """XHand测试主函数：初始化+发送预设动作+打印状态"""
    # 1. 初始化XHand（根据实际通信方式修改参数）
    # 方式1：EtherCAT
    hand = XHandRobot(protocol="EtherCAT", real=True, control_frequency=50.0)
    # 方式2：RS485
    # hand = XHandRobot(
    #     protocol="RS485",
    #     serial_port="/dev/ttyUSB0",
    #     baud_rate=3000000,
    #     real=True,
    #     control_frequency=50.0
    # )

    # 2. 等待设备稳定
    time.sleep(2)
    print("Initial XHand State:\n", hand.get_state())

    # 3. 循环发送预设动作
    preset_actions = ["palm", "fist", "v", "ok"]
    for action in preset_actions:
        print(f"\nSending preset action: {action}")
        hand.send_preset_action(action)
        time.sleep(3)  # 等待动作完成
        print(f"Current State after {action}:\n", hand.get_state())

    # 4. 停止设备
    hand.stop()
    print("\nXHand stopped successfully.")


if __name__ == "__main__":
    main()