import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple
from collections import deque
import time

from scipy.spatial.transform import Rotation as R

import numpy as np
import torch 
from real_env.agents.agent import Agent
from il_policy.policy.base_policy import BasePolicy
from il_policy.policy.utils.retr_utils import ForceResidualDatabase
from il_policy.policy.utils.causal_utils import CausalityDetector, CausalityResult

from real_env.constants import points_num, table_top_box, depth_rescale
from real_env.utils.vis_utils import ForceVisualizer
from real_env.utils.temporal_ensemble import TemporalEnsembler, ExponentialSmoother, ActionTemporalEnsembler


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

        # Observation queues
        self.pc_queue = deque(maxlen=To)
        self.state_queue = deque(maxlen=To)
        self.force_queue = deque(maxlen=To)

        self.init_pc = None
        self.init_state = None
        self.init_force = None

        # === [DATABASE INIT] ===
        db_feature_dim = policy.global_cond_dim
        db_max_size = 1000

        # === [VISUALIZATION INIT] ===
        # Initialize the plotter (window size 100 steps)
        self.plotter = ForceVisualizer(history_len=100)

        # === [TEMPORAL ENSEMBLER] ===
        self.action_ensembler = ActionTemporalEnsembler(Ta, action_dim, max_step_delta=0.02)
        self.pred_force_ensembler = TemporalEnsembler(Ta, 6)

        # === [SMOOTHERS] ===
        # 1. Smoother for real sensor noise
        self.real_force_smoother = ExponentialSmoother(window_size=Ta)
        
        # 2. Smoother for retrieved residual force (prevents jumps in playback)
        self.retrieved_force_smoother = ExponentialSmoother(window_size=10) 

        # State flags
        self.is_intervening = False
        self.RESIDUAL_THRESHOLD = 3.0
        self.RESIDUAL_TORQUE_THRESHOLD = 0.3

        self.causality_detector = CausalityDetector(
            min_residual_threshold=self.RESIDUAL_THRESHOLD,
            min_torque_threshold=self.RESIDUAL_TORQUE_THRESHOLD
        )

        self.residual_db = ForceResidualDatabase(
            delta_force=self.RESIDUAL_THRESHOLD,
            delta_torque=self.RESIDUAL_TORQUE_THRESHOLD, # Pass new param
            force_dim=6, # Store 6D
            max_size=db_max_size,
            device=self.device,
            chamfer_threshold=0.01, # 0.2
            k_points=512,
            pose_threshold=0.02,
            pose_rotation_weight=0.0,
        )

        # store current eef pointcloud
        self.current_eef_pc = None
        self.current_eef_pos = None


        # anchor for test
        self.fixed_test_joints = None

        # Timing
        self.t1 = time.time()
        self.t2 = time.time()

    def _transform_pc_to_eef(self, point_cloud: np.ndarray, ee_pos_quat: np.ndarray) -> np.ndarray:
        """
        Transform point cloud from base frame to end-effector frame.
        
        Args:
            point_cloud (np.ndarray): Point cloud in base frame (N, 3).
            ee_pos_quat (np.ndarray): End-effector pose (7,) -> [x, y, z, qx, qy, qz, qw].
            
        Returns:
            np.ndarray: Point cloud in end-effector frame (N, 3).
        """
        # Extract translation (x, y, z) and rotation (qx, qy, qz, qw)
        ee_pos = ee_pos_quat[:3]
        ee_quat = ee_pos_quat[3:] 

        # Create rotation object from quaternion
        r = R.from_quat(ee_quat)

        # 1. Translate: Subtract EEF position to center points relative to EEF
        # Mathematical logic: P_temp = P_base - T_eef
        pc_centered = point_cloud - ee_pos

        # 2. Rotate: Apply inverse rotation (R^T) to align with EEF frame
        # Mathematical logic: P_eef = R_eef^T * P_temp
        pc_eef = r.apply(pc_centered, inverse=True)

        return pc_eef


    def _process_obs(self, obs: Dict[str, np.ndarray]):

        joint_pos = obs["joint_positions"]
        gripper_pos = obs['gripper_position']
        ee_pos_quat = obs['ee_pos_quat'] 
        ft_sensor = obs['ft_sensor']

        if self.fixed_test_joints is None:
            self.fixed_test_joints = obs['joint_positions']
            print(">>> [TEST MODE] Position Locked. Spring Effect Enabled.")

        self.current_eef_pc = self._transform_pc_to_eef(obs["base_pc"][..., :3], ee_pos_quat)
        self.current_eef_pos = ee_pos_quat
        self.current_eef_pc = torch.from_numpy(self.current_eef_pc).to(self.device).float()
        self.current_eef_pos = torch.from_numpy(self.current_eef_pos).to(self.device).float()


        state = np.concatenate([
            joint_pos,
            gripper_pos,
            ee_pos_quat,
            # ft_sensor
        ])

        # force = ft_sensor
        ############ TODO ONLY FOR TEST !!!!!!!!!!!
        force = np.zeros_like(ft_sensor)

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

        # 1. Smooth Real Force
        smooth_real_ft_sensor = self.real_force_smoother.update(raw_ft_sensor)


        with torch.no_grad():
            self.t1 = time.time()
            # print(f"Else time {self.t1 - self.t2:.4f} s")
            pred_result = self.policy.predict_action(policy_obs)
            self.t2 = time.time()
            # print(f"Policy inference time: {self.t2 - self.t1:.4f} s")

            raw_action_chunk = pred_result['action'].squeeze(0).cpu().numpy() # (H, D)
            raw_pred_force_chunk = pred_result['force'].squeeze(0).cpu().numpy()
            current_feat = pred_result['obs_feat']

            # key_points = pred_result['fg_points'].squeeze(0) # To, K, 3 (top K points)
            key_points = self.current_eef_pc
            key_eef_pos = self.current_eef_pos

            # 2. Update Ensemblers
            self.action_ensembler.update(raw_action_chunk)
            smooth_action = self.action_ensembler.get_current_action(obs["joint_positions"])

            self.pred_force_ensembler.update(raw_pred_force_chunk)
            smooth_pred_force = self.pred_force_ensembler.get_current_action()


        # # 3. Calculate Residual
        # causal_sign, human_wrench_vec = self.causality_detector.detect(smooth_pred_force, smooth_real_ft_sensor)
        # is_significant_update = (causal_sign == CausalityResult.HUMAN_CAUSE)

        # human_force_mag = np.linalg.norm(human_wrench_vec[:3]) # for visualization
        # current_residual_val = torch.from_numpy(human_wrench_vec).float().to(self.device)
        # applied_correction = np.zeros(6) # [MODIFIED] 6D correction


        human_wrench_vec = -obs.get('human_wrench_input', np.zeros(6))
        is_significant_update = np.linalg.norm(human_wrench_vec) > 0.1
        current_residual_val = torch.from_numpy(human_wrench_vec).float().to(self.device)
        applied_correction = np.zeros(6)


        # Step 1: Update
        # This will trigger beep if successful
        self.residual_db.update(current_residual_val, key_points, key_eef_pos)

        # Step 2: Decide to Retrieve or Not
        if is_significant_update:
            # Case A: Successful Update (Human Intervening)
            # Do NOT retrieve. Reset retrieval smoother to 0.
            self.is_intervening = True
            self.retrieved_force_smoother.update(np.zeros(6))

            applied_correction = human_wrench_vec
            # print("Human Intervention Detected: Database Updated.")
            
        else:
            # Case B: No Update (Autonomous Mode)
            # Try to Retrieve
            self.is_intervening = False
            
            retrieved_residual = self.residual_db.retrieve(key_points, key_eef_pos, search_mode='pose')
            
            if retrieved_residual is not None:
                # Found match -> Smooth it
                retrieved_residual_np = retrieved_residual.squeeze().cpu().numpy()

                applied_correction = self.retrieved_force_smoother.update(retrieved_residual_np)
                # print("Autonomous Mode: Applied Residual Correction ", f"{applied_correction}")
            else:
                # No match -> Decay to 0
                applied_correction = self.retrieved_force_smoother.update(np.zeros(6))

        # ==========================================================
        applied_correction = human_wrench_vec ########## only for test

        # # === [VISUALIZATION UPDATE] ===
        # self.plotter.update(
        #     real_force=smooth_real_ft_sensor[:3],
        #     pred_force=smooth_pred_force[:3],
        #     human_force_mag=human_force_mag,
        #     is_intervening=self.is_intervening,
        #     threshold=self.RESIDUAL_THRESHOLD,
        #     obs_feat=current_feat.squeeze(0).cpu().numpy(),
        # )

        output_result = {}

        # === [FINAL ACTION] ===
        final_action = np.zeros(7+1+6) # 7 for joint, 1 for gripper, 6 for wrench

        # 1. Base Joint Action
        final_action[:8] = smooth_action
        # final_action[:8] = self.fixed_test_joints
        
        # 2. Add Retrieved Force Correction
        # Assuming index 8,9,10 correspond to Fx, Fy, Fz
        final_action[8:14] = applied_correction 

        output_result['action'] = final_action


        # ---------------------- SAVE FOR ANALYSIS -------------------------- #
        output_result['timestamp'] = np.array([time.time()])
        output_result['obs_joint_pos'] = obs["joint_positions"]
        output_result['obs_ee_pose'] = obs["ee_pos_quat"]
        output_result['obs_ft_sensor_smooth'] = smooth_real_ft_sensor # Ground Truth Force
        output_result['obs_pc'] = obs["base_pc"]

        output_result['policy_pred_force'] = smooth_pred_force # Baseline Prediction
        output_result['causality_human_residual'] = (- human_wrench_vec)
        output_result['flag_intervention'] = np.array([is_significant_update], dtype=bool)
        output_result['control_applied_correction'] = applied_correction
        # output_result['geo_key_points'] = key_points.cpu().numpy()
        output_result['geo_key_points'] = pred_result['fg_points'].squeeze(0)[-1].cpu().numpy()
        output_result['db_size'] =self.residual_db.size
        # ------------------------------------------------------------------ #


        return output_result
    
    def reset(self):
        """Clear all history buffers and internal states."""
        # 1. Clear Observation Queues
        self.pc_queue.clear()
        self.state_queue.clear()
        self.force_queue.clear()
        
        self.init_pc = None
        self.init_state = None
        self.init_force = None
        
        # 2. Reset Ensemblers (Critical for the "Jerk" issue)
        self.action_ensembler.reset()
        self.pred_force_ensembler.reset()
        
        # 3. Reset Smoothers
        self.real_force_smoother.reset()
        self.retrieved_force_smoother.reset()

        self.causality_detector.reset()
        
        # 4. Clear Database internal state if needed (or keep history)
        # self.residual_db.clear() # Optional: decide if you want to clear DB or not
        
        self.is_intervening = False