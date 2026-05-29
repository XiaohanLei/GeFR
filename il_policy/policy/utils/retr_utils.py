import os
import torch
import torch.nn.functional as F
import numpy as np

class ForceResidualDatabase:
    def __init__(
        self, 
        delta_force: float = 3.0,
        delta_torque: float = 0.3, 
        force_dim: int = 6, 
        max_size: int = 10000, 
        
        # Geometric Gating Threshold (Meters)
        chamfer_threshold: float = 0.15,

        # [NEW] Pose Gating Configuration
        # Threshold for pose matching (weighted combination of pos and rot)
        pose_threshold: float = 0.10, 
        # Weight to balance rotation (radians) vs position (meters). 
        # e.g. 0.5 means 1 radian diff is roughly equivalent to 0.5m diff cost
        pose_rotation_weight: float = 0.5, 
        
        # Number of points (Must match your Encoder's Top-K)
        k_points: int = 32, 
        
        device: str = 'cuda'
    ):
        """
        A database supporting retrieval via Geometric CD (Point Cloud) and/or EEF Pose.
        
        It retrieves the force correction by finding the stored frame that is 
        most similar to the current frame based on the selected metric.
        """
        self.device = device
        self.force_dim = force_dim
        self.delta_force_thresh = delta_force
        self.delta_torque_thresh = delta_torque 
        self.max_size = max_size
        
        self.chamfer_threshold = chamfer_threshold
        self.pose_threshold = pose_threshold            # [NEW]
        self.pose_rotation_weight = pose_rotation_weight # [NEW]
        self.k_points = k_points
        
        # === Storage ===
        # Values: Delta Force
        self.values = torch.zeros((max_size, force_dim), device=device)
        
        # Raw Geometry for Search: (N, K, 3)
        self.stored_points = torch.zeros((max_size, k_points, 3), device=device)
        
        # [NEW] EEF Pose for Search: (N, 7) -> (x, y, z, qx, qy, qz, qw)
        self.stored_eef_poses = torch.zeros((max_size, 7), device=device)
        
        self.ptr = 0
        self.size = 0

    def update(self, delta_wrench: torch.Tensor, points: torch.Tensor, eef_pose: torch.Tensor):
        """
        Stores the CURRENT frame into the database.
        Both Point Cloud and EEF Pose are stored simultaneously.
        
        Args:
            delta_wrench: (1, 6)
            points: (To, K, 3). Top-K Relative Points History. 
                    We take the LAST frame [-1] as the current state.
            eef_pose: (To, 7). EEF History (x, y, z, qx, qy, qz, qw). 
                      We take the LAST frame [-1].
        """
        # 1. Handle Input Shapes (Take the latest frame)
        if delta_wrench.dim() == 1: delta_wrench = delta_wrench.unsqueeze(0) # (1, 6)
        
        # Extract the latest frame from the history window
        if points.dim() == 3: # (To, K, 3)
            current_points = points[-1] # (K, 3)
        elif points.dim() == 2:
            current_points = points
        else:
            raise ValueError(f"Invalid points shape: {points.shape}")

        # [NEW] Handle 7D Pose Input
        if eef_pose.dim() == 2: # (To, 7)
            current_eef_pose = eef_pose[-1] # (7,)
        elif eef_pose.dim() == 1:
            current_eef_pose = eef_pose
        else:
             raise ValueError(f"Invalid eef_pose shape: {eef_pose.shape}")
        
        # Ensure dimension is 7 (x, y, z, qx, qy, qz, qw)
        if current_eef_pose.shape[-1] != 7:
             raise ValueError(f"eef_pose must have 7 dimensions (pos+quat), got {current_eef_pose.shape[-1]}")

        delta_wrench = delta_wrench.to(self.device)
        current_points = current_points.to(self.device)
        current_eef_pose = current_eef_pose.to(self.device)

        wrench_vec = delta_wrench.squeeze() # (6,)
        f_mag = torch.norm(wrench_vec[:3], p=2)
        t_mag = torch.norm(wrench_vec[3:], p=2)

        if f_mag < self.delta_force_thresh and t_mag < self.delta_torque_thresh:
            return

        # 3. Store Data (Update both geometric and pose keys)
        self.values[self.ptr] = delta_wrench
        self.stored_points[self.ptr] = current_points 
        self.stored_eef_poses[self.ptr] = current_eef_pose # [NEW]
        
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def retrieve(self, query_points: torch.Tensor, query_eef_pose: torch.Tensor, search_mode: str = 'geometry'):
        """
        Retrieves force based on the selected search mode.
        
        Args:
            query_points: (To, K, 3). Current History. We use [-1].
            query_eef_pose: (To, 7). Current EEF History. (x, y, z, qx, qy, qz, qw).
            search_mode: 'geometry' | 'pose' | 'both'
                         - 'geometry': Uses Chamfer Distance (original behavior).
                         - 'pose': Uses Euclidean + Quaternion distance.
                         - 'both': Uses a weighted combination of both metrics.
        """
        if self.size == 0:
            return None

        # 0. Pre-process: Get current query frames
        # Handle Points
        if query_points.dim() == 3:
            current_points_q = query_points[-1] # (K, 3)
        elif query_points.dim() == 2:
            current_points_q = query_points
        else:
            return None
            
        # Handle Pose
        if query_eef_pose.dim() == 2:
            current_pose_q = query_eef_pose[-1] # (7,)
        elif query_eef_pose.dim() == 1:
            current_pose_q = query_eef_pose
        else:
            return None

        current_points_q = current_points_q.to(self.device)
        current_pose_q = current_pose_q.to(self.device)

        # Initialize distances containers (size N)
        N = self.size
        total_dist = torch.zeros(N, device=self.device)
        
        # === 1. Compute Geometric Distance (Chamfer) ===
        if search_mode in ['geometry', 'both']:
            # Query: (1, K, 3) vs Database: (N, K, 3)
            query_batch = current_points_q.unsqueeze(0) 
            db_batch = self.stored_points[:N]
            
            query_expanded = query_batch.expand(N, -1, -1) # (N, K, 3)
            dist_mat = torch.cdist(query_expanded, db_batch, p=2) # (N, K, K)
            
            # Chamfer Terms
            min_dist_q2db, _ = torch.min(dist_mat, dim=2)
            term1 = torch.mean(min_dist_q2db, dim=1) 
            min_dist_db2q, _ = torch.min(dist_mat, dim=1)
            term2 = torch.mean(min_dist_db2q, dim=1)
            
            chamfer_dists = term1 + term2 # (N,)
            
            # Add to total distance
            total_dist += chamfer_dists

        # === 2. Compute Pose Distance (Euclidean + Quaternion) ===
        if search_mode in ['pose', 'both']:
            # Query: (7,) -> (1, 7)
            # DB: (N, 7)
            q_pose = current_pose_q.unsqueeze(0)
            db_poses = self.stored_eef_poses[:N]
            
            # Position Distance (Euclidean on x,y,z)
            pos_dist = torch.norm(q_pose[:, :3] - db_poses[:, :3], p=2, dim=1) # (N,)
            
            # Rotation Distance (Geodesic on Quaternion)
            # q1 (1, 4), q2 (N, 4). Inner product.
            # q is at indices [3:7] (qx, qy, qz, qw)
            q1 = q_pose[:, 3:]
            q2 = db_poses[:, 3:]
            
            # Dot product <q1, q2>
            dot_prod = (q1 * q2).sum(dim=1) # (N,)
            # Clamp for numerical stability before acos
            dot_prod = torch.clamp(torch.abs(dot_prod), max=1.0)
            # Geodesic distance: 2 * arccos(|<q1, q2>|)
            rot_dist_rad = 2 * torch.acos(dot_prod) # (N,) in radians
            
            # Combine Position and Rotation
            # Weighted sum: pos_err + weight * rot_err
            pose_dists = pos_dist + (self.pose_rotation_weight * rot_dist_rad)
            
            # Add to total distance
            total_dist += pose_dists

        # === 3. Find Best Match ===
        min_dist, best_idx = torch.min(total_dist, dim=0)
        
        # === 4. Gating Check ===
        # We determine the threshold based on the mode
        threshold = 0.0
        if search_mode == 'geometry':
            threshold = self.chamfer_threshold
        elif search_mode == 'pose':
            threshold = self.pose_threshold
        elif search_mode == 'both':
            # For 'both', we can sum the thresholds or use a combined one.
            # Here we sum them to be permissive enough for the combined metric.
            threshold = self.chamfer_threshold + self.pose_threshold
            
        if min_dist.item() > threshold:
            # print(f"[DEBUG] Best Match Dist: {min_dist.item():.4f} > Threshold {threshold}")
            return None
            
        # 5. Return Value
        retrieved_value = self.values[best_idx]
        return retrieved_value.unsqueeze(0) # (1, 6)

    def clear(self):
        """Resets the database."""
        self.ptr = 0
        self.size = 0
        self.values.zero_()
        self.stored_points.zero_()
        self.stored_eef_poses.zero_() # [NEW]

    def _trigger_beep(self):
        try:
            cmd = "play -n -q synth 0.04 sine 1000 > /dev/null 2>&1 &"
            os.system(cmd)
        except Exception:
            pass