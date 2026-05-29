from typing import Dict, Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from termcolor import cprint
import copy
import time

from il_policy.model.common.normalizer import LinearNormalizer
from il_policy.policy.base_policy import BasePolicy
from il_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from il_policy.common.pytorch_util import dict_apply
from il_policy.common.model_util import print_params
from il_policy.model.vision.pointnet_extractor import DP3Encoder

from torchcfm.conditional_flow_matching import ConditionalFlowMatcher, ExactOptimalTransportConditionalFlowMatcher, TargetConditionalFlowMatcher
from torchdyn.core import NeuralODE
import torchdiffeq

class FM(BasePolicy):
    def __init__(self, 
            shape_meta: dict,
            horizon, 
            n_action_steps, 
            n_obs_steps,
            num_inference_steps=None,
            obs_as_global_cond=True,
            diffusion_step_embed_dim=256,
            down_dims=(256,512,1024),
            kernel_size=5,
            n_groups=8,
            condition_type="film",
            use_down_condition=True,
            use_mid_condition=True,
            use_up_condition=True,
            encoder_output_dim=256,
            crop_shape=None,
            use_pc_color=False,
            pointnet_type="pointnet",
            pointcloud_encoder_cfg=None,
            fm_sigma=0.0,
            # parameters passed to step
            **kwargs):
        super().__init__()

        self.condition_type = condition_type

        # parse shape_meta
        action_shape = shape_meta['action']['shape']
        self.action_shape = action_shape
        self.force_dim = shape_meta['obs']['force']['shape'][0]
        if len(action_shape) == 1:
            action_dim = action_shape[0]
        elif len(action_shape) == 2: # use multiple hands
            action_dim = action_shape[0] * action_shape[1]
        else:
            raise NotImplementedError(f"Unsupported action shape {action_shape}")
            
        obs_shape_meta = shape_meta['obs']
        obs_dict = dict_apply(obs_shape_meta, lambda x: x['shape'])


        obs_encoder = DP3Encoder(observation_space=obs_dict,
                                    img_crop_shape=crop_shape,
                                    out_channel=encoder_output_dim,
                                    pointcloud_encoder_cfg=pointcloud_encoder_cfg,
                                    use_pc_color=use_pc_color,
                                    pointnet_type=pointnet_type,
                                    )

        # create diffusion model
        obs_feature_dim = obs_encoder.output_shape()
        input_dim = action_dim + obs_feature_dim
        global_cond_dim = None
        if obs_as_global_cond:
            input_dim = action_dim
            if "cross_attention" in self.condition_type:
                global_cond_dim = obs_feature_dim
            else:
                global_cond_dim = obs_feature_dim * n_obs_steps
        

        self.use_pc_color = use_pc_color
        self.pointnet_type = pointnet_type
        cprint(f"[DiffusionUnetHybridPointcloudPolicy] use_pc_color: {self.use_pc_color}", "yellow")
        cprint(f"[DiffusionUnetHybridPointcloudPolicy] pointnet_type: {self.pointnet_type}", "yellow")

        model = ConditionalUnet1D(
            input_dim=input_dim,
            local_cond_dim=None,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            condition_type=condition_type,
            use_down_condition=use_down_condition,
            use_mid_condition=use_mid_condition,
            use_up_condition=use_up_condition,
        )

        self.obs_encoder = obs_encoder
        self.model = model
        
        self.force_head = nn.Sequential(
            nn.Linear(global_cond_dim, 256),
            nn.Mish(),
            nn.Linear(256, 128),
            nn.Mish(),
            nn.Linear(128, self.force_dim * horizon) 
        )


        
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.obs_as_global_cond = obs_as_global_cond
        self.kwargs = kwargs

        self.num_inference_steps = num_inference_steps

        # self.flow_matching = ConditionalFlowMatcher(sigma=fm_sigma)
        self.flow_matching = TargetConditionalFlowMatcher(sigma=fm_sigma)

        # real time chunking, guided sample
        self.guidance_beta = 5.0

        print_params(self)

    def get_soft_mask(self, batch_size, horizon, delay, executed_steps, device):
        """
        W_i = 1                      if i < d
        W_i = (H - s - i) / (H - s - d + 1)  if d <= i < H - s
        W_i = 0                      if i >= H - s
        """
        mask = torch.zeros((batch_size, horizon, self.action_dim), device=device)
        
        H = horizon
        s = executed_steps
        d = delay
        
        # 计算 soft masking 权重
        for i in range(H):
            if i < d:
                weight = 1.0
            elif d <= i < H - s:
                # 线性衰减 (论文附录 A.4 提到线性衰减效果接近指数衰减)
                # 原文公式 (5) 分母实际上产生线性衰减效果
                weight = (H - s - i) / (H - s - d + 1)
            else:
                weight = 0.0
            
            mask[:, i, :] = weight
            
        return mask
    
    def guided_sample(self, x0, global_cond, prev_action_chunk, delay, executed_steps):
        """
        x0: 初始噪声
        global_cond: 观测特征
        prev_action_chunk: 上一个动作块中尚未执行完的部分 (A_prev)
        delay: 推断延迟 d
        executed_steps: 执行视界 s
        """
        B = x0.shape[0]
        device = x0.device
        dtype = x0.dtype
        H = self.horizon

        # 1. 准备目标 (Y) 和 掩码 (W)
        #: Right-pad A_prev to length H
        target_action = torch.zeros((B, H, self.action_dim), device=device, dtype=dtype)
        # prev_action_chunk 的长度应该是 H - s (因为已经执行了 s 步)
        # 如果 prev_action_chunk 为空 (第一帧)，则全 0
        if prev_action_chunk is not None:
            valid_len = min(prev_action_chunk.shape[1], H)
            target_action[:, :valid_len, :] = prev_action_chunk[:, :valid_len, :]

        # 计算掩码 W
        mask = self.get_soft_mask(B, H, delay, executed_steps, device)

        # 2. 迭代去噪 (Integration Loop)
        # 需要开启梯度计算，因为需要计算 guidance term
        #[cite: 139, 140]: gradient-based guidance term
        xt = x0.clone()
        
        # 即使在 inference 模式下，我们也需要对 xt 求导
        with torch.enable_grad():
            for i in range(self.num_inference_steps):
                # 归一化时间 tau [0, 1]
                t_val = i / self.num_inference_steps
                tau = torch.tensor([t_val] * B, device=device)
                timestep_embed = (tau * 10000.).long() # 匹配模型的时间步输入格式
                
                # 确保 xt 需要梯度
                if xt.requires_grad is False:
                    xt.requires_grad_(True)
                
                # 2.1 预测速度场 v_pi
                #: v_pi(A_t, o_t, tau)
                v_pred = self.model(sample=xt, timestep=timestep_embed, global_cond=global_cond)
                
                # 2.2 计算估计的最终动作 A_1 (hat)
                #: A_hat = A_tau + (1-tau) * v
                # 注意：这里假设直线流 (Straight Flow)，即 flow matching 的特性
                x1_hat = xt + (1 - t_val) * v_pred
                
                # 2.3 计算 Guidance Term
                #: grad of error w.r.t xt
                # Error term: e = (Y - A_hat) * W
                # 我们通过最小化加权 MSE 来实现这一点: Loss = ||W * (Y - A_hat)||^2
                loss = 0.5 * F.mse_loss(x1_hat * mask, target_action * mask, reduction='sum') / B
                
                # 计算梯度 g = d(Loss)/d(xt)
                # 注意：论文 Eq 2 中的项是 (Y - A_hat)... * Jacobian.
                # 这等价于 MSE 损失对 input 的负梯度。
                grad = torch.autograd.grad(loss, xt)[0]
                
                # 2.4 计算引导权重
                #: r_tau^2
                # 对于 Optimal Transport Flow (Linear), r_tau^2 公式如下：
                # r_tau_sq = ((1 - t_val)**2) / (t_val**2 + (1 - t_val)**2 + 1e-8)
                # 但是论文引用的是 IIGDM ，使用的是特定的权重公式。
                # 论文直接给出权重公式： min(beta, (1-tau) / (tau * r_tau^2))
                # 简化后，我们可以直接使用论文提供的完整公式计算 weight scaler
                
                if t_val > 1e-3: # 避免除以 0
                     #
                    r_tau_sq = ((1 - t_val)**2) / (t_val**2 + (1 - t_val)**2)
                    #
                    weight_raw = (1 - t_val) / (t_val * r_tau_sq)
                    guidance_weight = min(self.guidance_beta, weight_raw)
                else:
                    # 在 t=0 时，权重会趋于无穷大，因此使用 clip value
                    #
                    guidance_weight = self.guidance_beta

                # 2.5 更新步 (Integration Step)
                # A = A + 1/n * (v + guidance)
                # guidance term 方向是修正 A 接近 Target，MSE gradient 指向 Loss 增加的方向，
                # 所以我们减去 gradient (即加上负梯度)
                
                # 注意: grad 来自 MSE(Target, Pred)，所以 -grad 指向 Target。
                # 论文 Eq 2 是 + (Y - A_hat)... 也是指向 Target。
                # 所以这里是 v_pred - guidance_weight * grad
                
                v_guided = v_pred - guidance_weight * grad
                
                # Euler step
                dt = 1.0 / self.num_inference_steps
                xt = xt + dt * v_guided
                
                # Detach for next step to avoid graph explosion
                xt = xt.detach()

        return xt
        
    # ========= inference  ============
    def sample(self, x0, global_cond):
        
        for t in range(self.num_inference_steps):
            timestep = torch.tensor([t / self.num_inference_steps]).to(x0.device)
            timestep = (timestep * 10000.).long()

            vt = self.model(sample=x0,
                            timestep=timestep, 
                            global_cond=global_cond)
            x0 = vt * 1. / self.num_inference_steps + x0

        return x0
    
    def get_obs_feat(self, nobs: Dict[str, torch.Tensor]):

        value = next(iter(nobs.values()))
        B, _ = value.shape[:2]

        this_nobs = dict_apply(nobs, lambda x: x[:,:self.n_obs_steps,...].reshape(-1,*x.shape[2:]))
        nobs_features = self.obs_encoder(this_nobs)
        # reshape back to B, Do
        global_cond = nobs_features.reshape(B, -1)

        return global_cond


    def predict_action(self, obs_dict: Dict[str, torch.Tensor], 
                      prev_action_chunk: Optional[torch.Tensor] = None,
                      delay: int = 0,
                      executed_steps: int = 0) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key
        result: must include "action" key
        """
        if 'step' in obs_dict:
            del obs_dict['step']
        # normalize input
        nobs = self.normalizer.normalize(obs_dict)
        # this_n_point_cloud = nobs['imagin_robot'][..., :3] # only use coordinate
        if not self.use_pc_color:
            nobs['point_cloud'] = nobs['point_cloud'][..., :3]
        
        value = next(iter(nobs.values()))
        B, _ = value.shape[:2]
        T = self.horizon
        Da = self.action_dim
        Do = self.obs_feature_dim
        To = self.n_obs_steps

        # build input
        device = self.device
        dtype = self.dtype

        global_cond = self.get_obs_feat(nobs)

        # force head
        nforce_pred = self.force_head(global_cond)
        nforce_pred = nforce_pred.reshape(-1, self.horizon, self.force_dim)
        force_pred = self.normalizer['force'].unnormalize(nforce_pred)

        x0 = torch.randn(size=(B, T, Da), device=device, dtype=dtype)

        #############
        if prev_action_chunk is not None and delay > 0:
            # RTC 模式 [cite: 12]
            # normalize prev_action_chunk 因为 guidance 是在 latent/normalized space 计算的
            n_prev_action = self.normalizer['action'].normalize(prev_action_chunk)
            
            nsample = self.guided_sample(x0, global_cond, n_prev_action, delay, executed_steps)
        else:
            # 标准同步模式
            nsample = self.sample(x0, global_cond)
        # ====================================

        # unnormalize prediction
        naction_pred = nsample[..., :Da]
        action_pred = self.normalizer['action'].unnormalize(naction_pred)

        # 注意：RTC 模式下，返回的 action_pred 的前 d 步是“冻结”的旧动作，
        # 后续控制器需要根据当前时间丢弃这 d 步，只执行新的部分。
        # 这里我们返回完整的 chunk，由外部 Loop 处理切片。

        # force_pred = force_pred[:,start:end]
        
        result = {
            'action': action_pred, # Controller 应该根据 delay 取 action_pred[:, delay:]
            'action_pred': action_pred,
            # 'force_pred': force_pred,
        }
        
        return result

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch):
        # normalize input

        nobs = self.normalizer.normalize(batch['obs'])
        nactions = self.normalizer['action'].normalize(batch['action'])

        nforce_target = nobs['force']

        if not self.use_pc_color:
            nobs['point_cloud'] = nobs['point_cloud'][..., :3]
        
        horizon = nactions.shape[1]

        trajectory = nactions      
        
        global_cond = self.get_obs_feat(nobs)

        nforce_pred = self.force_head(global_cond).reshape(-1, horizon, self.force_dim) # B, T, 6

        # Sample noise that we'll add to the images
        x0 = torch.randn(trajectory.shape, device=trajectory.device)
        timesteps, xt, ut = self.flow_matching.sample_location_and_conditional_flow(x0, trajectory)
        timesteps = (timesteps * 10000.).long() # make it int


        # Predict the noise residual
        vt = self.model(sample=xt, 
                        timestep=timesteps, 
                        global_cond=global_cond)

        bc_loss = F.mse_loss(vt, ut, reduction='mean')
        force_loss = F.mse_loss(nforce_pred, nforce_target, reduce='mean')
        
        loss = bc_loss + force_loss

        loss_dict = {
                'bc_loss': bc_loss.item(),
                'force_loss': force_loss.item(),
            }

        
        return loss, loss_dict

