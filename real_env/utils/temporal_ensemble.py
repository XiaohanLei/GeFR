from collections import deque
import time

import numpy as np

class ExponentialSmoother:
    """
    指数移动平均平滑器 (EMA)
    封装了状态管理，支持向量化操作，支持通过窗口大小定义平滑程度。
    """
    def __init__(self, window_size: int = None, alpha: float = None):
        """
        Args:
            window_size: 窗口大小 (N)。N 越大越平滑，延迟越高。
                         Alpha = 2 / (N + 1)
            alpha: 平滑系数 (0~1)。如果提供了 alpha，则忽略 window_size。
        """
        if alpha is not None:
            self.alpha = alpha
        elif window_size is not None:
            # 自动转换公式: 窗口 N 对应的 EMA alpha
            self.alpha = 2.0 / (window_size + 1.0)
        else:
            raise ValueError("Must provide either window_size or alpha")
            
        self.value = None

    def update(self, new_value: np.ndarray):
        if self.value is None:
            # 冷启动：第一帧直接作为初始值
            self.value = new_value
        else:
            # EMA 公式: y_t = alpha * x_t + (1 - alpha) * y_{t-1}
            self.value = self.alpha * new_value + (1.0 - self.alpha) * self.value
            
        return self.value

    def get_value(self):
        return self.value

    def reset(self):
        self.value = None

class TemporalEnsembler:
    def __init__(self, horizon: int, action_dim: int):
        """
        Args:
            horizon: The prediction horizon of the policy (e.g., 16, 32).
            action_dim: The dimension of the action space.
        """
        self.horizon = horizon
        self.action_dim = action_dim
        
        # Store the results of the past 'horizon' inference steps.
        # Each element in the deque is a (H, D) chunk, representing 
        # the prediction for the next H steps generated at a specific time.
        self.chunks = deque(maxlen=horizon)
        
        # Note: We use simple uniform averaging here for maximum smoothness 
        # (similar to Chi et al. Diffusion Policy).
        # Advanced: One could use exponential weighting (e.g., 0.1, ... 1.0) 
        # to prioritize the most recent predictions.

    def update(self, new_chunk: np.ndarray):
        """
        Update the buffer with a new prediction chunk.
        
        Args:
            new_chunk: (Horizon, Action_Dim) array from the policy.
        """
        self.chunks.append(new_chunk)

    def get_current_action(self):
        """
        Calculate the smoothed action for the current time step.
        
        Logic:
            We average the predictions for 'now' from all available chunks.
            - The newest chunk (just added) provides its 0-th step prediction.
            - The previous chunk (added 1 step ago) provides its 1-st step prediction.
            - ...
            - The oldest chunk (added k steps ago) provides its k-th step prediction.
        """
        if len(self.chunks) == 0:
            return None
            
        num_chunks = len(self.chunks)
        actions_to_average = []
        
        # Iterate through all available chunks in the buffer
        # self.chunks[0] is the oldest, self.chunks[-1] is the newest.
        for i, chunk in enumerate(self.chunks):
            # Calculate how many steps ago this chunk was generated.
            # Example:
            #   If num_chunks = 1: 
            #       i=0 (Newest). Age = 1 - 1 - 0 = 0. Index = 0.
            #   If num_chunks = 3:
            #       i=2 (Newest). Age = 3 - 1 - 2 = 0. Index = 0.
            #       i=1 (Middle). Age = 3 - 1 - 1 = 1. Index = 1.
            #       i=0 (Oldest). Age = 3 - 1 - 0 = 2. Index = 2.
            
            time_since_generation = (num_chunks - 1) - i
            
            # The index inside the chunk corresponds to how much time has passed 
            # since it was generated.
            query_idx = time_since_generation
            
            # Safety check: ensure we don't go out of bounds 
            # (though theoretically time_since_generation should always be < horizon 
            # if updated once per step).
            if query_idx < self.horizon:
                actions_to_average.append(chunk[query_idx])
                
        if not actions_to_average:
            # Fallback: return the first step of the latest chunk
            return self.chunks[-1][0] 
            
        # Stack and calculate the mean (Uniform Weighting)
        # List[(D,), (D,), ...] -> (K, D) -> Mean -> (D,)
        return np.mean(actions_to_average, axis=0)

    def reset(self):
        """Clear the history buffer."""
        self.chunks.clear()


class ActionTemporalEnsembler:
    def __init__(self, horizon: int, action_dim: int, max_step_delta: float = 0.01, max_gripper_delta: float = 0.1):    
        """
        Args:
            horizon: The prediction horizon.
            action_dim: Dimension of action.
            max_step_delta: Max change per step (rads) for COMMAND SMOOTHING.
                            e.g. 0.05 rad per step @ 25Hz ~= 1.25 rad/s velocity limit.
        """
        self.horizon = horizon
        self.action_dim = action_dim
        self.max_step_delta = max_step_delta
        self.max_girpper_delta = max_gripper_delta
        
        # Buffer for predictions
        self.chunks = deque(maxlen=horizon)
        
        # [CRITICAL FIX] Store the LAST COMMANDED ACTION
        # We smooth relative to what we *told* the robot to do, not where it *is*.
        self.last_cmd = None

    def update(self, new_chunk: np.ndarray):
        """
        Args:
            new_chunk: (Horizon, Action_Dim)
        """
        self.chunks.append(new_chunk)

    def get_current_action(self, current_real_state: np.ndarray = None):
        """
        Calculate smoothed action using Command-Space Interpolation.
        
        Args:
            current_real_state: Optional. Only used for initialization (first frame).
        """
        if len(self.chunks) == 0:
            return None
            
        # 1. Calculate the Ideal Open-Loop Target (Ensemble Average)
        # ---------------------------------------------------------
        actions_to_average = []
        num_chunks = len(self.chunks)
        
        for i, chunk in enumerate(self.chunks):
            # i=0 (Oldest), i=num_chunks-1 (Newest)
            time_since_generation = (num_chunks - 1) - i
            if time_since_generation < self.horizon:
                actions_to_average.append(chunk[time_since_generation])
        
        if not actions_to_average:
            ensembled_target = self.chunks[-1][0]
        else:
            ensembled_target = np.mean(actions_to_average, axis=0)

        # 2. Command-Space Interpolation (The Fix)
        # ---------------------------------------------------------
        
        # Initialize if first step
        if self.last_cmd is None:
            if current_real_state is not None:
                # On the very first frame, we must anchor to reality to prevent jumps
                self.last_cmd = current_real_state
            else:
                # Fallback if no state provided
                self.last_cmd = ensembled_target

        cmd_delta = np.zeros_like(ensembled_target)
        # Calculate Delta: Ideal Target vs Last Command
        delta = ensembled_target - self.last_cmd
        joint_deltas = delta[:7]
        gripper_delta = delta[7:8]
        
        # Clip the delta (Velocity Limiting on the Command Stream)
        # This ensures the COMMAND changes smoothly, preventing jerky setpoints.
        joint_deltas = np.clip(joint_deltas, -self.max_step_delta, self.max_step_delta)
        gripper_delta = np.clip(gripper_delta, -self.max_girpper_delta, self.max_girpper_delta)
        cmd_delta[:7] = joint_deltas
        cmd_delta[7:8] = gripper_delta
        
        # Update the command
        smooth_action = self.last_cmd + cmd_delta
        
        # Update memory
        self.last_cmd = smooth_action
        
        return smooth_action

    def reset(self):
        self.chunks.clear()
        self.last_cmd = None