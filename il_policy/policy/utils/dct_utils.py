import torch
import torch.nn as nn
import numpy as np

class DCT1D(nn.Module):
    def __init__(self, horizon, n_keep):
        super().__init__()
        self.horizon = horizon
        self.n_keep = n_keep
        
        n_idx = torch.arange(horizon).float()
        k_idx = torch.arange(horizon).float()
        
        # (Horizon, Horizon)
        dct_mat = torch.outer(k_idx, 2 * n_idx + 1) * (np.pi / (2 * horizon))
        dct_mat = torch.cos(dct_mat)

        dct_mat[0] *= 1.0 / np.sqrt(2)
        dct_mat *= np.sqrt(2 / horizon)
        
        self.register_buffer('dct_mat', dct_mat) # (H, H)
        
    def encode(self, x):
        """
        Input: (Batch, Horizon, Dim)
        Output: (Batch, n_keep, Dim) 
        """
        # x: (B, H, D) -> (B, D, H)
        x = x.transpose(1, 2)
        
        # DCT: (B, D, H) @ (H, H)^T -> (B, D, H)
        coefs = torch.matmul(x, self.dct_mat.T)
        
        coefs_truncated = coefs[..., :self.n_keep]
        
        # (B, D, K) -> (B, K, D)
        return coefs_truncated.transpose(1, 2)

    def decode(self, coefs_truncated):
        """
        Input: (Batch, n_keep, Dim)
        Output: (Batch, Horizon, Dim) 
        """
        B, K, D = coefs_truncated.shape
        H = self.horizon
        
        # (B, K, D) -> (B, D, K)
        coefs_truncated = coefs_truncated.transpose(1, 2)
        
        # (B, D, K) -> (B, D, H)
        zeros = torch.zeros(B, D, H - K, device=coefs_truncated.device, dtype=coefs_truncated.dtype)
        coefs_full = torch.cat([coefs_truncated, zeros], dim=-1)
        
        # (B, D, H) @ (H, H) -> (B, D, H)
        x_recon = torch.matmul(coefs_full, self.dct_mat)
        
        # (B, D, H) -> (B, H, D)
        return x_recon.transpose(1, 2)