import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import copy
import os
import time
from einops import rearrange


from typing import Optional, Dict, Tuple, Union, List, Type
from termcolor import cprint
import plotly.graph_objects as go
import threading
import numpy as np


def create_mlp(
        input_dim: int,
        output_dim: int,
        net_arch: List[int],
        activation_fn: Type[nn.Module] = nn.ReLU,
        squash_output: bool = False,
) -> List[nn.Module]:
    """
    Create a multi layer perceptron (MLP), which is
    a collection of fully-connected layers each followed by an activation function.

    :param input_dim: Dimension of the input vector
    :param output_dim:
    :param net_arch: Architecture of the neural net
        It represents the number of units per layer.
        The length of this list is the number of layers.
    :param activation_fn: The activation function
        to use after each layer.
    :param squash_output: Whether to squash the output using a Tanh
        activation function
    :return:
    """

    if len(net_arch) > 0:
        modules = [nn.Linear(input_dim, net_arch[0]), activation_fn()]
    else:
        modules = []

    for idx in range(len(net_arch) - 1):
        modules.append(nn.Linear(net_arch[idx], net_arch[idx + 1]))
        modules.append(activation_fn())

    if output_dim > 0:
        last_layer_dim = net_arch[-1] if len(net_arch) > 0 else input_dim
        modules.append(nn.Linear(last_layer_dim, output_dim))
    if squash_output:
        modules.append(nn.Tanh())
    return modules


class PointNetEncoderXYZRGB(nn.Module):
    """Encoder for Pointcloud
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int=1024,
                 use_layernorm: bool=False,
                 final_norm: str='none',
                 use_projection: bool=True,
                 **kwargs
                 ):
        """_summary_

        Args:
            in_channels (int): feature size of input (3 or 6)
            input_transform (bool, optional): whether to use transformation for coordinates. Defaults to True.
            feature_transform (bool, optional): whether to use transformation for features. Defaults to True.
            is_seg (bool, optional): for segmentation or classification. Defaults to False.
        """
        super().__init__()
        block_channel = [64, 128, 256, 512]
        cprint("pointnet use_layernorm: {}".format(use_layernorm), 'cyan')
        cprint("pointnet use_final_norm: {}".format(final_norm), 'cyan')
        
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, block_channel[0]),
            nn.LayerNorm(block_channel[0]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[0], block_channel[1]),
            nn.LayerNorm(block_channel[1]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[1], block_channel[2]),
            nn.LayerNorm(block_channel[2]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[2], block_channel[3]),
        )

        self.attn_layer = nn.Sequential(
            nn.Linear(block_channel[-1], 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )
        
       
        if final_norm == 'layernorm':
            self.final_projection = nn.Sequential(
                nn.Linear(block_channel[-1], out_channels),
                nn.LayerNorm(out_channels)
            )
        elif final_norm == 'none':
            self.final_projection = nn.Linear(block_channel[-1], out_channels)
        else:
            raise NotImplementedError(f"final_norm: {final_norm}")
        
        self.temperature = 0.1
        # === [NEW] Visualization & Top-K Config ===
        self.vis_counter = 0
        self.top_k = 32 # Number of points to select for the Retrieval Key
        self.save_dir = 'temp_vis_results'
        os.makedirs(self.save_dir, exist_ok=True)
         
    def forward(self, x, return_key=False):
        point_features = self.mlp(x)
        attn_scores = self.attn_layer(point_features)

        attn_weights = F.softmax(attn_scores / self.temperature, dim=1)
        global_feat = torch.sum(point_features * attn_weights, dim=1) # (B, 512)
        action_feat = self.final_projection(global_feat) # (B, out_channels)

        results = {
            "action_feat": action_feat,
        }

        if return_key:
            raw_pc = x * 1.
            scores_flat = attn_scores.max(dim=-1)[0]
            topk_scores, topk_indices = torch.topk(scores_flat, k=self.top_k, dim=1) # (B, K)

            indices_expanded = topk_indices.unsqueeze(-1).expand(-1, -1, 3)
            fg_points = torch.gather(raw_pc, dim=1, index=indices_expanded)

            results["fg_points"] = fg_points

        # # # --- [NEW] Visualization Trigger ---
        self.vis_counter += 1
        if self.vis_counter % 200 == 0 and not return_key:
            scores_sample = attn_scores[0]
            scores_flat = scores_sample.max(dim=-1)[0]
            topk_scores, topk_indices = torch.topk(scores_flat, k=self.top_k, dim=0) # (K)

            raw_pc = x[0].detach().cpu().numpy()
            raw_scores = scores_flat.detach().cpu().numpy()
            raw_topk_idx = topk_indices.detach().cpu().numpy()
            
            # Launch non-blocking visualization
            thread = threading.Thread(
                target=self._visualize_non_blocking, 
                args=(raw_pc, raw_scores, raw_topk_idx, self.vis_counter)
            )
            thread.daemon = True
            thread.start()

        return results

    def _visualize_non_blocking(self, points, scores, topk_indices, step, original_points=None):
        """
        Visualizes the point cloud using Plotly.
        
        Args:
            points: (M, 3) Group Centers (Downsampled).
            scores: (M,) Attention scores for centers.
            topk_indices: (K,) Indices of top scoring centers.
            step: Current step.
            original_points: (N, 3) Original full resolution point cloud (Optional).
        """
        try:
            traces = []

            # --- [Layer 0] Original Context (灰色背景) ---
            # 这一层负责展示物体的完整轮廓，设为灰色半透明
            if original_points is not None:
                trace_context = go.Scatter3d(
                    x=original_points[:, 0], y=original_points[:, 1], z=original_points[:, 2],
                    mode='markers',
                    marker=dict(
                        size=2,              # 原始点比较小
                        color='lightgray',   # 灰色
                        opacity=0.8,         # 很淡，不抢视觉重心
                    ),
                    name='Original Shape'
                )
                traces.append(trace_context)

            # --- [Layer 1 & 2] Attention Heatmap ---
            # 1. 归一化分数
            s_min, s_max = scores.min(), scores.max()
            norm_scores = (scores - s_min) / (s_max - s_min + 1e-6)
            
            # 2. 区分 Top-K (前景) 和 其他中心点 (背景)
            mask = np.zeros(len(points), dtype=bool)
            mask[topk_indices] = True
            
            bg_points = points[~mask]
            bg_scores = norm_scores[~mask]
            
            fg_points = points[mask]
            fg_scores = norm_scores[mask]
            
            # Trace: Low Score Centers (蓝色/冷色调，中等大小)
            # 这些是 FPS 采样出来的中心点，但网络认为它们不重要
            trace_bg = go.Scatter3d(
                x=bg_points[:, 0], y=bg_points[:, 1], z=bg_points[:, 2],
                mode='markers',
                marker=dict(
                    size=4,                  # 比原始点大一点
                    color=bg_scores,
                    colorscale='Viridis',
                    opacity=0.5,             # 半透明
                    showscale=False
                ),
                name='Patch Centers (Low)'
            )
            traces.append(trace_bg)
            
            # Trace: Top-K Focus (红色高亮，大尺寸)
            # 这是网络真正关注的"关键补丁"
            trace_fg = go.Scatter3d(
                x=fg_points[:, 0], y=fg_points[:, 1], z=fg_points[:, 2],
                mode='markers',
                marker=dict(
                    size=8,                  # 最大，醒目
                    color=fg_scores,
                    colorscale='Plasma',     # 用更亮的色系
                    line=dict(color='red', width=2), # 加红圈
                    opacity=1.0,
                    showscale=True,
                    colorbar=dict(title="Gate Score")
                ),
                name=f'Top-{len(topk_indices)} Focus'
            )
            traces.append(trace_fg)
            
            # 4. Layout
            layout = go.Layout(
                title=f"Step {step}: Attention Gating<br>Context: {len(original_points) if original_points is not None else 0} pts | Centers: {len(points)} pts",
                scene=dict(
                    xaxis_title='X', yaxis_title='Y', zaxis_title='Z',
                    aspectmode='data'
                ),
                margin=dict(l=0, r=0, b=0, t=40)
            )
            
            # 5. Save
            fig = go.Figure(data=traces, layout=layout)
            filename = f"{self.save_dir}/attn_viz_step_{step}.html"
            fig.write_html(filename, auto_open=False)
            # print(f"[Vis] Saved to {filename}")
            
        except Exception as e:
            print(f"[Vis Error] {e}")





class PointNetEncoderXYZ(nn.Module):
    """Encoder for Pointcloud
    """

    def __init__(self,
                 in_channels: int=3,
                 out_channels: int=1024,
                 use_layernorm: bool=False,
                 final_norm: str='none',
                 use_projection: bool=True,
                 **kwargs
                 ):
        """_summary_

        Args:
            in_channels (int): feature size of input (3 or 6)
            input_transform (bool, optional): whether to use transformation for coordinates. Defaults to True.
            feature_transform (bool, optional): whether to use transformation for features. Defaults to True.
            is_seg (bool, optional): for segmentation or classification. Defaults to False.
        """
        super().__init__()
        block_channel = [64, 128, 256]
        cprint("[PointNetEncoderXYZ] use_layernorm: {}".format(use_layernorm), 'cyan')
        cprint("[PointNetEncoderXYZ] use_final_norm: {}".format(final_norm), 'cyan')
        
        assert in_channels == 3, cprint(f"PointNetEncoderXYZ only supports 3 channels, but got {in_channels}", "red")
       
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, block_channel[0]),
            nn.LayerNorm(block_channel[0]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[0], block_channel[1]),
            nn.LayerNorm(block_channel[1]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(block_channel[1], block_channel[2]),
            nn.LayerNorm(block_channel[2]) if use_layernorm else nn.Identity(),
            nn.ReLU(),
        )
        
        
        if final_norm == 'layernorm':
            self.final_projection = nn.Sequential(
                nn.Linear(block_channel[-1], out_channels),
                nn.LayerNorm(out_channels)
            )
        elif final_norm == 'none':
            self.final_projection = nn.Linear(block_channel[-1], out_channels)
        else:
            raise NotImplementedError(f"final_norm: {final_norm}")

        self.use_projection = use_projection
        if not use_projection:
            self.final_projection = nn.Identity()
            cprint("[PointNetEncoderXYZ] not use projection", "yellow")
            
        VIS_WITH_GRAD_CAM = False
        if VIS_WITH_GRAD_CAM:
            self.gradient = None
            self.feature = None
            self.input_pointcloud = None
            self.mlp[0].register_forward_hook(self.save_input)
            self.mlp[6].register_forward_hook(self.save_feature)
            self.mlp[6].register_backward_hook(self.save_gradient)
         
         
    def forward(self, x):
        x = self.mlp(x)
        x = torch.max(x, 1)[0]
        x = self.final_projection(x)
        return x
    
    def save_gradient(self, module, grad_input, grad_output):
        """
        for grad-cam
        """
        self.gradient = grad_output[0]

    def save_feature(self, module, input, output):
        """
        for grad-cam
        """
        if isinstance(output, tuple):
            self.feature = output[0].detach()
        else:
            self.feature = output.detach()
    
    def save_input(self, module, input, output):
        """
        for grad-cam
        """
        self.input_pointcloud = input[0].detach()

    
class DP3Encoder(nn.Module):
    def __init__(self, 
                 observation_space: Dict, 
                 img_crop_shape=None,
                 out_channel=256,
                 state_mlp_size=(64, 64), state_mlp_activation_fn=nn.ReLU,
                 pointcloud_encoder_cfg=None,
                 use_pc_color=False,
                 pointnet_type='pointnet',
                 n_obs_steps=4,
                 ):
        super().__init__()
        self.imagination_key = 'imagin_robot'
        self.state_key = 'agent_pos'
        self.point_cloud_key = 'point_cloud'
        self.rgb_image_key = 'image'
        self.force_key = 'force'
        self.delta_pc_key = 'delta_point_cloud'
        self.n_output_channels = out_channel
        self.n_obs_steps = n_obs_steps
        
        self.use_imagined_robot = self.imagination_key in observation_space.keys()
        self.point_cloud_shape = observation_space[self.point_cloud_key]
        self.state_shape = observation_space[self.state_key]
        self.force_shape = observation_space[self.force_key]
        if self.use_imagined_robot:
            self.imagination_shape = observation_space[self.imagination_key]
        else:
            self.imagination_shape = None
            
        
        cprint(f"[DP3Encoder] point cloud shape: {self.point_cloud_shape}", "yellow")
        cprint(f"[DP3Encoder] state shape: {self.state_shape}", "yellow")
        cprint(f"[DP3Encoder] force shape: {self.force_shape}", "yellow")
        cprint(f"[DP3Encoder] imagination point shape: {self.imagination_shape}", "yellow")
        

        self.use_pc_color = use_pc_color
        self.pointnet_type = pointnet_type
        if pointnet_type == "pointnet":

            # use delta pc for rgb channel
            pointcloud_encoder_cfg.in_channels = 6
            self.extractor = PointNetEncoderXYZRGB(**pointcloud_encoder_cfg)

            # if use_pc_color:
            #     pointcloud_encoder_cfg.in_channels = 6
            #     self.extractor = PointNetEncoderXYZRGB(**pointcloud_encoder_cfg)
            # else:
            #     pointcloud_encoder_cfg.in_channels = 3
            #     self.extractor = PointNetEncoderXYZ(**pointcloud_encoder_cfg)
        else:
            raise NotImplementedError(f"pointnet_type: {pointnet_type}")


        if len(state_mlp_size) == 0:
            raise RuntimeError(f"State mlp size is empty")
        elif len(state_mlp_size) == 1:
            net_arch = []
        else:
            net_arch = state_mlp_size[:-1]
        output_dim = state_mlp_size[-1]

        self.n_output_channels  += output_dim * 2
        self.state_mlp = nn.Sequential(*create_mlp(self.state_shape[0], output_dim, net_arch, state_mlp_activation_fn))
        self.force_mlp = nn.Sequential(*create_mlp(self.force_shape[0], output_dim, net_arch, state_mlp_activation_fn))


        cprint(f"[DP3Encoder] output dim: {self.n_output_channels}", "red")


    def forward(self, observations: Dict, return_key: bool = False) -> torch.Tensor:
        points = observations[self.point_cloud_key]

        feat_dict = self.extractor(points, return_key=return_key)  
        pn_feat = feat_dict['action_feat'] # BT, npoint, oc
     
        state = observations[self.state_key]

        results = {}
        if return_key:
            fg_points = feat_dict['fg_points'] # BT, K, 3
            eef_pos = state[:, -7:-4] * 1. # BT, 3

            results['fg_points'] = fg_points
            results['eef_pos'] = eef_pos

        state_feat = self.state_mlp(state)  # BT, oc

        force = observations[self.force_key]
        force_feat = self.force_mlp(force)  # BT, oc

        final_feat = torch.cat([pn_feat, state_feat, force_feat], dim=-1)


        results['feat'] = final_feat

        return results


    def output_shape(self):
        return self.n_output_channels