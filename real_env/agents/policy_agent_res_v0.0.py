import os

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple
from collections import deque
import time

import numpy as np
import torch 
from real_env.agents.agent import Agent
from il_policy.policy.base_policy import BasePolicy
from il_policy.policy.utils.retr_utils import ForceResidualDatabase
from real_env.constants import points_num, table_top_box, depth_rescale
from real_env.utils.vis_utils import ForceVisualizer
from real_env.utils.temporal_ensemble import TemporalEnsembler, ExponentialSmoother


class PolicyAgent(Agent):
    def __init__(
        self,
        policy: BasePolicy,
        extrinsic: np.ndarray = np.eye(4),
        To: int = 2,
        Ta: int = 8,
        horizon: int = 16, 
        action_dim: int = 7, 
    ):
        self.policy = policy
        self.device = policy.device
        self.To = To        
        self.extrinsic = extrinsic

        self.pc_queue = deque(maxlen=To)
        self.state_queue = deque(maxlen=To)
        self.force_queue = deque(maxlen=To)

        self.init_pc = None
        self.init_state = None
        self.init_force = None

        self.action_buffer = deque()   
        self.force_buffer = deque()


        # === [VISUALIZATION INIT] ===
        # Initialize the plotter (window size 100 steps)
        self.plotter = ForceVisualizer(history_len=100)

        # === [TEMPORAL ENSEMBLER] ===
        self.action_ensembler = TemporalEnsembler(Ta, action_dim)
        self.pred_force_ensembler = TemporalEnsembler(Ta, 6)

        self.real_force_smoother = ExponentialSmoother(window_size=Ta)

        # timing
        self.t1 = time.time()
        self.t2 = time.time()



    def _process_obs(self, obs: Dict[str, np.ndarray]):

        joint_pos = obs["joint_positions"]
        gripper_pos = obs['gripper_position']
        ee_pos_quat = obs['ee_pos_quat'] 
        ft_sensor = obs['ft_sensor']

        state = np.concatenate([
            joint_pos,
            gripper_pos,
            ee_pos_quat,
            # ft_sensor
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
            'point_cloud': pc_history.unsqueeze(0), # 1, To, N, 3
            'agent_pos': state_history.unsqueeze(0),
            'force': force_history.unsqueeze(0),
        }
        return policy_obs

    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:

        policy_obs = self._process_obs(obs)

        raw_ft_sensor = obs['ft_sensor'] # 6, 
        curr_real_state = obs['joint_positions']

        smooth_real_ft_sensor = self.real_force_smoother.update(raw_ft_sensor)


        with torch.no_grad():
            self.t1 = time.time()
            print(f"Else time {self.t1 - self.t2:.4f} s")
            pred_result = self.policy.predict_action(policy_obs)
            self.t2 = time.time()
            print(f"Policy inference time: {self.t2 - self.t1:.4f} s")

            raw_action_chunk = pred_result['action'].squeeze(0).cpu().numpy() # (H, D)
            raw_pred_force_chunk = pred_result['force'].squeeze(0).cpu().numpy()


            self.action_ensembler.update(raw_action_chunk)
            smooth_action = self.action_ensembler.get_current_action()

            self.pred_force_ensembler.update(raw_pred_force_chunk)
            smooth_pred_force = self.pred_force_ensembler.get_current_action()


        human_force_vec = smooth_real_ft_sensor[:3] - smooth_pred_force[:3]
        human_force_mag = np.linalg.norm(human_force_vec)

        # === [VISUALIZATION UPDATE] ===
        self.plotter.update(
            real_force=smooth_real_ft_sensor,
            pred_force=smooth_pred_force,
            human_force_mag=human_force_mag,
            is_intervening=self.is_intervening,
            threshold=self.RESIDUAL_THRESHOLD
        )

        final_action = np.zeros(7+1+6) # 7 for joint, 1 for gripper, 6 for wrench


        final_action[:8] = smooth_action


                
        return final_action


