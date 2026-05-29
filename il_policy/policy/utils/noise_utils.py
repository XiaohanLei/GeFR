import torch

def noise_jitter_point_cloud(point_cloud: torch.Tensor, sigma=0.01, clip=0.05) -> torch.Tensor:
    """
    Standard Point Cloud Augmentation: Gaussian Jittering.
    Instead of replacing points (which creates outliers for FPS), 
    we add small perturbations to existing points.

    Args:
        point_cloud (torch.Tensor): Input normalized point cloud (B, T, N, 3).
        sigma (float): Standard deviation of the noise (intensity).
                       0.01 is a common value for normalized objects.
        clip (float): Maximum absolute noise value to prevent extreme outliers.
    
    Returns:
        torch.Tensor: Jittered point cloud.
    """
    # Generate Gaussian noise
    noise = torch.randn_like(point_cloud) * sigma
    
    # [Crucial] Clip the noise! 
    # 截断噪声，彻底防止产生离群点，保护 FPS 采样
    noise = noise.clamp(-clip, clip)
    
    # Add to original points (Shift, not Replace)
    aug_point_cloud = point_cloud + noise
    
    return aug_point_cloud

def noise_replace_point_cloud(point_cloud: torch.Tensor, replace_ratio: float) -> torch.Tensor:
    """
    Randomly replaces a certain percentage of points with Gaussian noise, 
    adapted to the scale and center of the input point cloud.
    
    Args:
        point_cloud (torch.Tensor): Input point cloud with shape (B, T, N, 3).
                                    Can be normalized or unnormalized.
        replace_ratio (float): The ratio of points to replace (e.g., 0.1 for 10%).
    
    Returns:
        torch.Tensor: The point cloud with selected points replaced by adaptive noise.
    """
    if replace_ratio <= 0.0:
        return point_cloud

    B, T, N, C = point_cloud.shape

    pc_mean = point_cloud.mean(dim=2, keepdim=True)
    pc_std = point_cloud.std(dim=2, keepdim=True)

    raw_noise = torch.randn_like(point_cloud)

    adaptive_noise = raw_noise * pc_std + pc_mean

    mask_probs = torch.rand((B, T, N, 1), device=point_cloud.device, dtype=point_cloud.dtype)
    mask = mask_probs < replace_ratio

    aug_point_cloud = torch.where(mask, adaptive_noise, point_cloud)
    
    return aug_point_cloud