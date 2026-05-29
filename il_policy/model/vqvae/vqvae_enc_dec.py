import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import jit
from diffusion_policy_3d.model.functools.vqvae.vqvae_utils import *
import einops
from diffusion_policy_3d.model.functools.vqvae.residual_vq import ResidualVQ
from diffusion_policy_3d.model.functools.vqvae.vector_quantize_pytorch import VectorQuantize
from diffusion_policy_3d.model.common.pointnet_util import PointEncoder, PointNetDecoder
from chamfer_distance import ChamferDistance as chamfer_dist
from diffusion_policy_3d.model.common.normalizer import LinearNormalizer
from diffusion_policy_3d.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy_3d.model.common.emd import earth_mover_distance


class EncoderMLP(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim=16,
        hidden_dim=128,
        layer_num=1,
        last_activation=None,
    ):
        super(EncoderMLP, self).__init__()
        layers = []

        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())
        for _ in range(layer_num):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())

        self.encoder = nn.Sequential(*layers)
        self.fc = nn.Linear(hidden_dim, output_dim)

        if last_activation is not None:
            self.last_layer = last_activation
        else:
            self.last_layer = None
        self.apply(weights_init_encoder)

    def forward(self, x):
        h = self.encoder(x)
        state = self.fc(h)
        if self.last_layer:
            state = self.last_layer(state)
        return state

class StateEncoder(nn.Module):
    def __init__(
        self,
        T,
        Da,
        S,
        L,
    ):
        super().__init__()
        self.proj1 = nn.Sequential(
            nn.Linear(Da, 32), nn.Mish(),
            nn.Linear(32, 64), nn.Mish(),
            nn.Linear(64, 128)
        )
        self.proj2 = nn.Sequential(
            nn.Linear(128, 128), nn.Mish(),
            nn.Linear(128, L), 
        )
        self.conv= nn.Conv1d(in_channels=T, out_channels=S, kernel_size=1)

    def forward(self, x):
        x = self.proj1(x)
        x = self.conv(x)
        return self.proj2(x)

class StateDecoder(nn.Module):
    def __init__(
        self,
        T,
        Da,
        S,
        L,
    ):
        super().__init__()
        self.proj1 = nn.Sequential(
            nn.Linear(L, 128), nn.Mish(),
            nn.Linear(128, 128), 
        )
        self.proj2 = nn.Sequential(
            nn.Linear(128, 64), nn.Mish(),
            nn.Linear(64, 32), nn.Mish(),
            nn.Linear(32, Da)
        )
        self.conv= nn.Conv1d(in_channels=S, out_channels=T, kernel_size=1)

    def forward(self, x):
        x = self.proj1(x)
        x = self.conv(x)
        return self.proj2(x)


class VqVae:
    def __init__(
        self,
        horizon=16,  # length of action chunk
        shape_meta=22,  # action dim
        obs_horizon=2,
        pointcloud_encoder_cfg=None,
        pointcloud_decoder_cfg=None,
        vqvae_n_embed=32,
        vqvae_groups=4,
        **kwargs,
    ):
        self.n_latent_dims = pointcloud_encoder_cfg.out_channels
        self.horizon = horizon
        action_dim = shape_meta['action']['shape'][0]
        self.action_dim = action_dim
        self.obs_horizon = obs_horizon
        self.rep_dim = self.n_latent_dims
        self.vqvae_n_embed = vqvae_n_embed
        self.vqvae_lr = 1e-3
        self.vqvae_groups = vqvae_groups
        self.device = 'cpu'

        # discrete_cfg = {"groups": self.vqvae_groups, "n_embed": self.vqvae_n_embed}

        # self.vq_layer = ResidualVQ(
        #     dim=self.n_latent_dims,
        #     num_quantizers=discrete_cfg["groups"],
        #     codebook_size=self.vqvae_n_embed,
        # )

        self.vq_layer = VectorQuantize(
            dim=self.n_latent_dims,
            codebook_size=self.vqvae_n_embed,
            decay = 0.8,             # the exponential moving average decay, lower means the dictionary will change faster
            commitment_weight = 1.   # the weight on the commitment loss
        )

        self.embedding_dim = self.n_latent_dims

        self.pc_encoder = PointEncoder(**pointcloud_encoder_cfg)
        pointcloud_decoder_cfg.point_size = shape_meta['obs']['point_cloud']['shape'][0]
        self.pc_decoder = PointNetDecoder(**pointcloud_decoder_cfg)
        self.seq_length = self.pc_encoder.seq_len()

        # self.encoder = StateEncoder(horizon, action_dim, self.seq_length, self.n_latent_dims)
        # self.decoder = StateDecoder(horizon, action_dim, self.seq_length, self.n_latent_dims)
        self.encoder = nn.Sequential(
            nn.Flatten(1, 2),
            EncoderMLP(horizon * action_dim, self.seq_length * self.n_latent_dims),
            nn.Unflatten(1, (self.seq_length, self.n_latent_dims)),
        )
        self.decoder = nn.Sequential(
            nn.Flatten(1, 2),
            EncoderMLP(self.seq_length * self.n_latent_dims, horizon * action_dim),
            nn.Unflatten(1, (horizon, action_dim)),
        )
        


        self.normalizer = LinearNormalizer()

        params = (
            list(self.encoder.parameters())
            + list(self.decoder.parameters())
            + list(self.vq_layer.parameters())
            + list(self.pc_encoder.parameters())
            + list(self.pc_decoder.parameters())
        )
        self.vqvae_optimizer = torch.optim.Adam(
            params, lr=self.vqvae_lr, weight_decay=0.0001
        )

        self.chd = chamfer_dist()

    def draw_logits_forward(self, encoding_logits):
        z_embed = self.vq_layer.draw_logits_forward(encoding_logits)
        return z_embed

    def draw_code_forward(self, encoding_indices):
        with torch.no_grad():
            z_embed = self.vq_layer.get_codes_from_indices(encoding_indices)
        return z_embed


    def get_action_code(self, state, return_raw_rep=False):
        B, T, Da = state.shape

        with torch.no_grad():
            state_rep = self.encoder(state) # B, s, l
            joint_rep = state_rep * 1.

            joint_rep, vq_code, vq_loss = self.vq_layer(joint_rep)
            if return_raw_rep:
                return joint_rep, vq_code, state_rep
            else:
                return joint_rep, vq_code

    def get_obs_code(self, pc, return_raw_rep=False):
        B, T, N, _ = pc.shape
        pc = pc[:, :self.obs_horizon, ...] # B, 2, N, 3

        with torch.no_grad():
            pc_rep = self.pc_encoder(pc) # B, s, l
            joint_rep = pc_rep * 1.

            joint_rep, vq_code, vq_loss = self.vq_layer(joint_rep)
            if return_raw_rep:
                joint_rep = pc_rep # try with ae
                return joint_rep, vq_code, pc_rep
            else:
                return joint_rep, vq_code

    def recon_action(self, latent):
        # latent: B, s, l
        action = self.decoder(latent) # B, T, A
        return action

    def vqvae_update(self, batch):
        nobs = self.normalizer.normalize(batch['obs'])
        pc = nobs['point_cloud'][..., :3]
        state = self.normalizer['action'].normalize(batch['action'])

        B, T, N, _ = pc.shape
        pc = pc[:, :self.obs_horizon, ...] # B, 2, N, 3

        state_rep = self.encoder(state) # B, s, l
        pc_rep = self.pc_encoder(pc) # B, s, l

        st_q, st_c, vq_loss_state = self.vq_layer(state_rep)        # st_q: B, S, L; vq_loss_state: B, S
        pc_q, pc_c, vq_loss_pc    = self.vq_layer(pc_rep)           # pc_q: B, S, L; vq_loss_pc: B, S

        vq_loss_state = vq_loss_state.sum()
        vq_loss_pc    = vq_loss_pc.sum()

        dec_out_state = self.decoder(st_q) # B, T, action dim
        recon_loss_state = (state - dec_out_state).abs().mean()
        # recon_loss_state = F.huber_loss(dec_out_state, state)

        # recon_loss_state = 0
        # vq_loss_state = 0
        vq_loss_pc = 0
     
        # dec_out_pc = self.pc_decoder(pc_q) # B, obs_T, N, 3
        dec_out_pc = self.pc_decoder(pc_rep) # B, obs_T, N, 3 try with ae
        dist1, dist2, _, _ = self.chd(pc.flatten(0, 1), dec_out_pc.flatten(0, 1))
        chamfer_loss = (torch.mean(dist1)) + (torch.mean(dist2))
        
        emd_loss = earth_mover_distance(
            pc.flatten(0,1), 
            dec_out_pc.flatten(0,1),
            transpose=False
        ).mean()
        recon_loss_pc = chamfer_loss + emd_loss

        torch.cuda.synchronize()

        β = 5.0   # vq weight
        total_vq_loss = vq_loss_state + vq_loss_pc
        total_loss = recon_loss_state + recon_loss_pc + β * total_vq_loss

        # Optimize the critic
        self.vqvae_optimizer.zero_grad()
        total_loss.backward()
        self.vqvae_optimizer.step()

        # print((state - dec_out_state)[0, :, 1])
        # print(recon_loss_pc.detach().item())

        return {
            'state_recon_loss': recon_loss_state.detach().item(),
            'pc_recon_loss':recon_loss_pc.detach().item(),
            'vq_loss':  total_vq_loss.detach().item(),
            'chamfer_loss': chamfer_loss.detach().item(),
            'emd_loss': emd_loss.detach().item(),
            'total_loss': total_loss.detach().item(),
        }

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def to(self, device):
        self.vq_layer = self.vq_layer.to(device)
        self.vq_layer.device = device
        self.encoder = self.encoder.to(device)
        self.decoder = self.decoder.to(device)
        self.pc_encoder = self.pc_encoder.to(device)
        self.pc_decoder = self.pc_decoder.to(device)
        self.normalizer = self.normalizer.to(device)
        self.device = device
        self.vqvae_optimizer = optimizer_to(self.vqvae_optimizer, device)
        return self

    def train(self):
        self.vq_layer.train()
        self.encoder.train()
        self.decoder.train()
        self.pc_encoder.train()
        self.pc_decoder.train()
        self.normalizer.train()

    def eval(self):
        self.vq_layer.eval()
        self.encoder.eval()
        self.decoder.eval()
        self.pc_encoder.eval()
        self.pc_decoder.eval()
        self.normalizer.eval()
    
    def wrap_ema(self):
        return EMAWrapper(self)



class EMAWrapper(nn.Module):
    """
    Wraps arbitrary modules from a non-nn.Module class so you can pass
    their parameters to an EMA implementation that expects an nn.Module.

    Usage:
        obj = YourCustomClass(...)
        ema_module = EMAHelperModule(obj)
        ema = ExponentialMovingAverage(ema_module, decay)

    When you need to sync EMA weights back:
        ema_module.assign_to(obj)
    """

    def __init__(self, target_obj):
        super().__init__()
        # collect submodules
        # self.vq_layer = target_obj.vq_layer # already implemented ema
        self.encoder = target_obj.encoder
        self.decoder = target_obj.decoder
        self.pc_encoder = target_obj.pc_encoder
        self.pc_decoder = target_obj.pc_decoder
        self.normalizer = target_obj.normalizer
