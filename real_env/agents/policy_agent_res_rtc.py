import os
import time
import threading
import copy
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple
from collections import deque

import numpy as np
import torch
from real_env.agents.agent import Agent
from il_policy.policy.base_policy import BasePolicy
from real_env.constants import points_num, table_top_box, depth_rescale
from real_env.utils.vis_utils import ForceVisualizer

class PolicyAgent(Agent):
    def __init__(
        self,
        policy: BasePolicy,
        extrinsic: np.ndarray = np.eye(4),
        To: int = 2,
        control_dt: float = 0.05, # 控制周期，例如 20Hz -> 0.05s
        s_min: int = 15,          # 最小执行视界 [cite: 185]
    ):
        self.policy = policy
        self.device = policy.device
        self.To = To
        self.extrinsic = extrinsic
        self.control_dt = control_dt
        self.s_min = s_min

        # === 观测队列 ===
        self.pc_queue = deque(maxlen=To)
        self.state_queue = deque(maxlen=To)
        self.force_queue = deque(maxlen=To)
        self.init_pc = None
        self.init_state = None
        self.init_force = None

        # === Force Adaptor / Visualization ===
        self.is_intervening = False
        self.RESIDUAL_THRESHOLD = 3.0
        self.EXIT_THRESHOLD = 2.5
        # self.plotter = ForceVisualizer(history_len=100)

        # === [RTC 核心变量] ===
        self.lock = threading.Lock() # 保护共享变量
        self.running = True
        
        # 共享的当前动作块 (A_cur) 和 力控块
        # 初始化为空，稍后在 start() 中预填充
        self.current_action_chunk: Optional[np.ndarray] = None 
        self.current_force_chunk: Optional[np.ndarray] = None
        
        # 共享的最新观测 (o_cur)
        self.latest_policy_obs: Optional[Dict] = None
        self.obs_event = threading.Event() # 用于通知推断线程有新观测
        
        # 计时与索引
        self.step_in_chunk = 0  # 当前执行到 chunk 的第几步 (t)
        self.last_inference_start_time = 0.0 
        
        # 启动后台推断线程
        self.inference_thread = threading.Thread(target=self._inference_loop, daemon=True)
        # 注意：为了避免冷启动问题，通常在第一次 act 前需要 warm start
        self.warm_started = False

    def start(self):
        """显式启动线程，最好在环境 reset 后调用"""
        if not self.inference_thread.is_alive():
            self.inference_thread.start()

    def _inference_loop(self):
        # 1. Warm Start
        while self.latest_policy_obs is None:
            time.sleep(0.01)
        
        print("RTC: Starting Warmup...")
        with torch.no_grad():
            res = self.policy.predict_action(self.latest_policy_obs)
        
        with self.lock:
            self.current_action_chunk = res['action'].squeeze(0).cpu().numpy()
            # self.current_force_chunk = res['force_pred'].squeeze(0).cpu().numpy()
            self.step_in_chunk = 0
            self.warm_started = True
            self.last_inference_start_time = time.time()
        
        print("RTC: Warmup Done. Running Async Loop.")

        # 2. Loop
        while self.running:
            # === [诊断关键点 1]：等待时机 ===
            # 原来的逻辑是死等 s_min，如果 s_min 设置不合理会导致断粮
            # 这里改为：只要还没执行完，且剩余动作不够支撑下一次推断（保守估计），就立即开始
            # 或者简单点：只要有新观测，且距离上次推断过了一定时间，就开始
            
            # 使用更激进的策略：不要死等 s_min，而是根据 buffer 剩余量决定
            while True:
                with self.lock:
                    # 计算剩余步数
                    chunk_len = self.current_action_chunk.shape[0] if self.current_action_chunk is not None else 0
                    remaining_steps = chunk_len - self.step_in_chunk
                    
                    # 如果剩余步数少于 s_min，说明快不够吃了，赶紧推断
                    # 或者如果已经执行了足够的步数 (s_min)，也可以开始
                    # 这里为了 debug，只要机器人动了 1 步以上就允许开始
                    if self.step_in_chunk >= 1: 
                        break
                time.sleep(0.001) 
            
            # 2.2 准备输入
            with self.lock:
                s = self.step_in_chunk
                if self.current_action_chunk is not None:
                    prev_chunk_np = self.current_action_chunk[s:] 
                    prev_chunk_tensor = torch.from_numpy(prev_chunk_np).float().to(self.device).unsqueeze(0)
                else:
                    prev_chunk_tensor = None
                obs_snapshot = copy.deepcopy(self.latest_policy_obs)

            # 2.3 记录开始时间
            start_time = time.time()
            
            # 预测延迟 (可以使用上一次的 actual_latency)
            # 首次运行时给一个保守估计，比如 0.1s
            if not hasattr(self, 'last_latency'):
                self.last_latency = 0.1
            
            estimated_d = int(self.last_latency / self.control_dt)
            # 限制 d 不要超过 Horizon 的一半，否则 Inpainting 效果很差
            # 但也不能乱改 d，必须传真实的延迟给网络
            
            # 2.4 推断
            with torch.no_grad():
                pred_result = self.policy.predict_action(
                    obs_snapshot,
                    prev_action_chunk=prev_chunk_tensor,
                    delay=estimated_d,
                    executed_steps=s
                )

            end_time = time.time()
            actual_latency = end_time - start_time
            self.last_latency = actual_latency # 更新延迟估计
            
            # 计算实际延迟步数
            actual_d = int(actual_latency / self.control_dt)
            actual_d = max(actual_d, 1) # 至少有1步延迟

            # 2.5 切换 Chunk
            new_action_chunk = pred_result['action'].squeeze(0).cpu().numpy()
            # new_force_chunk = pred_result['force_pred'].squeeze(0).cpu().numpy()
            H = new_action_chunk.shape[0]

            # === [关键诊断打印] ===
            if actual_d >= H:
                print(f"[ERROR] Latency too high! Latency: {actual_latency:.4f}s ({actual_d} steps) >= Horizon ({H} steps). Buffer exhausted instantly.")
            elif s >= H:
                print(f"[ERROR] Execution too fast! Executed {s} steps while inference took {actual_latency:.4f}s.")
            else:
                # 正常情况打印
                # print(f"[RTC OK] s={s}, latency={actual_latency:.4f}s, d={actual_d}, buffer_reset_to={actual_d}")
                pass

            with self.lock:
                self.current_action_chunk = new_action_chunk
                # self.current_force_chunk = new_force_chunk
                
                # 重要：如果延迟很大，actual_d 很大，这里会直接把 index 设到末尾
                # 导致下一次 act 立即越界
                if actual_d < H:
                    self.step_in_chunk = actual_d
                else:
                    # 补救措施：如果延迟真的爆了，只能从最后一步开始执行（虽然这已经不平滑了）
                    self.step_in_chunk = H - 1
                
                self.last_inference_start_time = start_time

                
    def _process_obs(self, obs: Dict[str, np.ndarray]):
        # ... (保持原有的观测处理逻辑不变) ...
        # ... (self.pc_queue, self.state_queue 处理) ...
        
        # 复制粘贴你原来的代码
        joint_pos = obs["joint_positions"]
        gripper_pos = obs['gripper_position']
        ee_pos_quat = obs['ee_pos_quat'] 
        ft_sensor = obs['ft_sensor']

        state = np.concatenate([
            joint_pos,
            gripper_pos,
            ee_pos_quat,
        ])
        force = ft_sensor
        point_cloud = obs["base_pc"]

        state = torch.from_numpy(state).float().to(self.device)
        force = torch.from_numpy(force).float().to(self.device)
        point_cloud = torch.from_numpy(point_cloud).float().to(self.device)

        if self.init_pc is None:
            self.init_pc = point_cloud.unsqueeze(0)
            self.init_state = state.unsqueeze(0)
            self.init_force = force.unsqueeze(0)

        self.pc_queue.append(point_cloud.unsqueeze(0))
        self.state_queue.append(state.unsqueeze(0))
        self.force_queue.append(force.unsqueeze(0))

        pc_history = list(self.pc_queue)
        state_history = list(self.state_queue)
        force_history = list(self.force_queue)
        current_pc_len = len(self.pc_queue)       
        if current_pc_len < self.To:
            pad_count = self.To - current_pc_len
            pc_history = [self.init_pc] * pad_count + pc_history
            state_history = [self.init_state] * pad_count + state_history
            force_history = [self.init_force] * pad_count + force_history

        pc_history = torch.cat(pc_history, dim=0)
        state_history = torch.cat(state_history, dim=0)
        force_history = torch.cat(force_history, dim=0)

        policy_obs = {
            'point_cloud': pc_history.unsqueeze(0), 
            'agent_pos': state_history.unsqueeze(0),
            'force': force_history.unsqueeze(0),
        }
        return policy_obs

    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """
        对应论文 Algorithm 1: GETACTION [cite: 188]
        以高频运行 (e.g. 20Hz - 50Hz)
        """
        # 1. 处理观测并更新共享变量
        policy_obs = self._process_obs(obs)
        
        # 更新给后台线程用的观测
        # 注意：这里我们不需要锁，因为只是指针替换，Python中是原子的，且 deepcopy 在消费者端做
        self.latest_policy_obs = policy_obs 
        
        # 确保线程已启动
        if not self.warm_started:
            self.start()
            # 阻塞直到 warm start 完成，否则第一帧会报错
            while not self.warm_started:
                time.sleep(0.001)

        # 2. 从当前 Chunk 获取动作
        final_action = None
        current_pred_force = np.zeros(6)
        
        with self.lock:
            # 安全检查：索引是否越界
            chunk_len = self.current_action_chunk.shape[0]
            if self.step_in_chunk < chunk_len:
                final_action = self.current_action_chunk[self.step_in_chunk]
                # current_pred_force = self.current_force_chunk[self.step_in_chunk]
                
                # 推进索引
                self.step_in_chunk += 1
            else:
                # 紧急情况：推断太慢，动作耗尽。
                # 策略：执行最后一个动作 (Holding) 或者 零速度
                print("Warning: RTC Action buffer exhausted! Holding last action.")
                final_action = self.current_action_chunk[-1]
                # current_pred_force = self.current_force_chunk[-1]

        # # 3. Force Visualization & Adaptor Logic (保持原有逻辑)
        # ft_sensor = obs['ft_sensor']
        # human_force_vec = ft_sensor[:3] - current_pred_force[:3]
        # human_force_mag = np.linalg.norm(human_force_vec)

        # self.plotter.update(
        #     real_force=ft_sensor,
        #     pred_force=current_pred_force,
        #     human_force_mag=human_force_mag,
        #     is_intervening=self.is_intervening,
        #     threshold=self.RESIDUAL_THRESHOLD
        # )

        # Force Intervention Logic
        # 如果正在干预，可能需要覆盖 final_action，这里保留你原有的结构
        if self.is_intervening:
            # 如果你有干预逻辑，可以在这里修改 final_action
            pass
            
        return final_action
    
    def stop(self):
        self.running = False
        if self.inference_thread.is_alive():
            self.inference_thread.join()