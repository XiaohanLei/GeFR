from typing import Dict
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
from il_policy.policy.utils.dct_utils import DCT1D
from il_policy.policy.utils.noise_utils import noise_replace_point_cloud, noise_jitter_point_cloud
from il_policy.model.diffusion.dit import DPT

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
                                    n_obs_steps=n_obs_steps,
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

        ######### use dct for temporal smoothing
        self.dct_n_keep = horizon // 2
        self.dct = DCT1D(horizon=horizon, n_keep=self.dct_n_keep)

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
        self.global_cond_dim = global_cond_dim
        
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

        print_params(self)
        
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
    
    def get_obs_feat(self, nobs: Dict[str, torch.Tensor], return_key: bool=False) -> torch.Tensor:

        value = next(iter(nobs.values()))
        B, _ = value.shape[:2]

        this_nobs = dict_apply(nobs, lambda x: x[:,:self.n_obs_steps,...].reshape(-1,*x.shape[2:]))
        feat_dict = self.obs_encoder(this_nobs, return_key=return_key)

        return feat_dict


    def predict_action(self, obs_dict: Dict[str, torch.Tensor], info=None) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key
        result: must include "action" key
        """
        if 'step' in obs_dict:
            del obs_dict['step']

        delta_pc = obs_dict['point_cloud'][..., :3] - obs_dict['agent_pos'][..., None, -7:-4]
        obs_dict['delta_point_cloud'] = delta_pc
        
        # normalize input
        nobs = self.normalizer.normalize(obs_dict)
        # this_n_point_cloud = nobs['imagin_robot'][..., :3] # only use coordinate
        if not self.use_pc_color:
            nobs['point_cloud'] = nobs['point_cloud'][..., :3]
            nobs['point_cloud'] = torch.concat([nobs['point_cloud'], nobs['delta_point_cloud']], dim=-1)
        
        value = next(iter(nobs.values()))
        B, _ = value.shape[:2]
        T = self.horizon
        Da = self.action_dim
        Do = self.obs_feature_dim
        To = self.n_obs_steps
        T_pred = self.dct_n_keep

        # build input
        device = self.device
        dtype = self.dtype

        feat_dict = self.get_obs_feat(nobs, return_key=True)
        
        global_cond = feat_dict['feat'] 
        global_cond = global_cond.reshape(B, -1)
        global_cond_cp = global_cond.detach().clone()

        # force head
        nforce_pred = self.force_head(global_cond) 
        nforce_pred = nforce_pred.reshape(-1, self.horizon, self.force_dim)
        force_pred = self.normalizer['force'].unnormalize(nforce_pred)

        x0 = torch.randn(size=(B, T_pred, Da), device=device, dtype=dtype)
        # x0 = torch.zeros(size=(B, T_pred, Da), device=device, dtype=dtype)
        # run sampling
        nsample = self.sample(x0, global_cond) # B, T_pred, Da
        nsample = self.dct.decode(nsample) # B, T, Da
        
        # unnormalize prediction
        naction_pred = nsample[...,:Da]
        action_pred = self.normalizer['action'].unnormalize(naction_pred)

        # get action
        start = To - 1
        end = start + self.n_action_steps
        action = action_pred[:,start:end]
        
        # get force prediction
        force = force_pred[:,start:end]

        result = {
            'action': action,
            'action_pred': action_pred,
            'force': force,
            'force_pred': force_pred,
            'obs_feat': global_cond_cp,
            'fg_points': feat_dict['fg_points'].reshape(B, To, -1, 3),
            'eef_pos': feat_dict['eef_pos'].reshape(B, To, -1),
        }
        
        return result

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch):
        # normalize input
        delta_pc = batch['obs']['point_cloud'][..., :3] - batch['obs']['agent_pos'][..., None, -7:-4]
        batch['obs']['delta_point_cloud'] = delta_pc

        nobs = self.normalizer.normalize(batch['obs'])
        nactions = self.normalizer['action'].normalize(batch['action'])

        nforce_target = nobs['force'] * 1.

        if not self.use_pc_color:
            nobs['point_cloud'] = nobs['point_cloud'][..., :3]
            nobs['point_cloud'] = torch.concat([nobs['point_cloud'], nobs['delta_point_cloud']], dim=-1)
            nobs['point_cloud'] = noise_replace_point_cloud(nobs['point_cloud'], replace_ratio=0.1)
            nobs['point_cloud'] = noise_jitter_point_cloud(nobs['point_cloud'], sigma=0.002, clip=0.008)
      
        horizon = nactions.shape[1]
        To = self.n_obs_steps
    
        nactions_coeff = self.dct.encode(nactions)
        
        feat_dict = self.get_obs_feat(nobs, return_key=False)
        global_cond = feat_dict['feat']
        global_cond = global_cond.reshape(nactions.shape[0], -1)
        
        nforce_pred = self.force_head(global_cond).reshape(-1, horizon, self.force_dim) # B, T, 6


        # Sample noise that we'll add to the images
        x0 = torch.randn(nactions_coeff.shape, device=nactions_coeff.device)
        # x0 = torch.zeros(nactions_coeff.shape, device=nactions_coeff.device)
        timesteps, xt, ut = self.flow_matching.sample_location_and_conditional_flow(x0, nactions_coeff)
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
        # print(loss_dict)
        

        return loss, loss_dict

