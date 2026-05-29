import numpy as np
from collections import deque
from enum import Enum
from typing import Tuple, Optional

class CausalityResult(Enum):
    NO_DETECTION = 0      # Residual is small, or system is stable
    ROBOT_CAUSE = 1       # Robot is moving actively (Pred variance high), ignoring Real changes
    HUMAN_CAUSE = 2       # Human intervention confirmed (Real variance high, Pred stable)

class CausalityDetector:
    def __init__(
        self, 
        window_size: int = 16, 
        variance_ratio_threshold: float = 4.0, 
        min_residual_threshold: float = 5.0,
        min_torque_threshold: float = 0.5,
    ):
        """
        Detects 'Who is the Cause' of the force residual based on Variance Ratio Test.
        
        Args:
            window_size: Number of frames to calculate variance.
            variance_ratio_threshold: Threshold for Var(Real) / Var(Pred).
            min_residual_threshold: Minimum absolute residual (N) required to trigger detection.
        """
        self.window_size = window_size
        self.ratio_thresh = variance_ratio_threshold
        self.min_res_thresh = min_residual_threshold
        self.min_torque_thresh = min_torque_threshold
        
        # Buffers to store the magnitude of forces (Time Series)
        self.pred_force_mag = deque(maxlen=window_size)
        self.real_force_mag = deque(maxlen=window_size)
        self.pred_torque_mag = deque(maxlen=window_size)
        self.real_torque_mag = deque(maxlen=window_size)

    def detect(self, smooth_pred: np.ndarray, smooth_real: np.ndarray) -> Tuple[CausalityResult, np.ndarray]:
        """
        Args:
            smooth_pred: (6,) [Fx, Fy, Fz, Tx, Ty, Tz]
            smooth_real: (6,) [Fx, Fy, Fz, Tx, Ty, Tz]
        """
        # 1. Split Force and Torque
        pred_f, pred_t = smooth_pred[:3], smooth_pred[3:]
        real_f, real_t = smooth_real[:3], smooth_real[3:]

        raw_residual = - (smooth_real - smooth_pred) # 6D

        # 2. Magnitudes
        mag_pred_f, mag_real_f = np.linalg.norm(pred_f), np.linalg.norm(real_f)
        mag_pred_t, mag_real_t = np.linalg.norm(pred_t), np.linalg.norm(real_t)

        res_mag_f = np.linalg.norm(raw_residual[:3])
        res_mag_t = np.linalg.norm(raw_residual[3:])

        zero_vec = np.zeros(6, dtype=np.float32) # Return 6D zero

        # 3. Update Buffers
        self.pred_force_mag.append(mag_pred_f)
        self.real_force_mag.append(mag_real_f)
        self.pred_torque_mag.append(mag_pred_t)
        self.real_torque_mag.append(mag_real_t)

        # Pre-check data length
        if len(self.pred_force_mag) < self.window_size:
            return CausalityResult.NO_DETECTION, zero_vec
        
        # === Helper for Variance Test ===
        def check_channel(pred_buf, real_buf, res_mag, min_thresh):
            if res_mag < min_thresh: 
                return CausalityResult.NO_DETECTION
            
            var_pred = np.var(pred_buf)
            var_real = np.var(real_buf)
            
            # Case C: Ratio Test
            epsilon = 1e-4
            ratio = var_real / (var_pred + epsilon)
            
            if ratio > self.ratio_thresh:
                return CausalityResult.HUMAN_CAUSE
            elif ratio < (1.0 / self.ratio_thresh):
                return CausalityResult.ROBOT_CAUSE
            return CausalityResult.NO_DETECTION
        
        # 4. Run Logic on Both Channels
        res_f = check_channel(self.pred_force_mag, self.real_force_mag, res_mag_f, self.min_res_thresh)
        res_t = check_channel(self.pred_torque_mag, self.real_torque_mag, res_mag_t, self.min_torque_thresh)
        
        # 5. Combine Results
        # If EITHER is Human Cause, it's an intervention
        if res_f == CausalityResult.HUMAN_CAUSE or res_t == CausalityResult.HUMAN_CAUSE:
            return CausalityResult.HUMAN_CAUSE, raw_residual
        
        # If no human cause, but one is Robot cause, flag as Robot
        if res_f == CausalityResult.ROBOT_CAUSE or res_t == CausalityResult.ROBOT_CAUSE:
            return CausalityResult.ROBOT_CAUSE, zero_vec
            
        return CausalityResult.NO_DETECTION, zero_vec
    

    def reset(self):
        self.pred_force_mag.clear()
        self.real_force_mag.clear()
        self.pred_torque_mag.clear()
        self.real_torque_mag.clear()
