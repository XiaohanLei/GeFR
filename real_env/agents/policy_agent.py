import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple
from collections import deque
import fpsample
import time

import numpy as np
import torch 
from real_env.agents.agent import Agent
from il_policy.policy.base_policy import BasePolicy
from real_env.constants import points_num, table_top_box, depth_rescale


class PolicyAgent(Agent):
    def __init__(
        self,
        policy: BasePolicy,
        extrinsic: np.ndarray = np.eye(4),
        To: int = 2,
    ):
        self.policy = policy
        self.device = policy.device
        self.To = To        
        self.extrinsic = extrinsic

        self.pc_queue = deque(maxlen=To)
        self.state_queue = deque(maxlen=To)

        self.init_pc = None
        self.init_state = None

        self.action_buffer = deque()   



    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:

        joint_pos = obs["joint_positions"]
        gripper_pos = obs['gripper_position']
        ee_pos_quat = obs['ee_pos_quat']
        ft_sensor = obs['ft_sensor']

        state = np.concatenate(
            joint_pos,
            gripper_pos,
            ee_pos_quat,
            ft_sensor
        )

        point_cloud = obs["base_pc"]

        state = torch.from_numpy(state).float().to(self.device)
        point_cloud = torch.from_numpy(point_cloud).float().to(self.device)

        if self.init_pc is None:
            self.init_pc = point_cloud.unsqueeze(0)
            self.init_state = state.unsqueeze(0)

        self.pc_queue.append(point_cloud.unsqueeze(0))
        self.state_queue.append(state.unsqueeze(0))

        pc_history = list(self.pc_queue)
        state_history = list(self.state_queue)
        current_pc_len = len(self.pc_queue)       
        if current_pc_len < self.To:
            pad_count = self.To - current_pc_len
            pc_history = [self.init_pc] * pad_count + pc_history
            state_history = [self.init_state] * pad_count + state_history

        pc_history = torch.cat(pc_history, dim=0)
        state_history = torch.cat(state_history, dim=0)

        new_obs = {
            'point_cloud': pc_history.unsqueeze(0), # 1, To, N, 3
            'agent_pos': state_history.unsqueeze(0),
        }

        if len(self.action_buffer) == 0: # empty 
            with torch.no_grad():
                pred_result = self.policy.predict_action(new_obs)
                action_chunk_tensor = pred_result['action'].squeeze(0) # Th, action dim

            action_chunk = [row.cpu().numpy() for row in action_chunk_tensor]

            self.action_buffer.extend(action_chunk) # directy use action

        current_action = self.action_buffer.popleft()

        return current_action
