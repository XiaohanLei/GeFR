import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import jit
from diffusion_policy_3d.model.functools.vqvae.vqvae_utils import *
import einops
from diffusion_policy_3d.model.functools.vqvae.residual_vq import ResidualVQ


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


class VqVae(nn.Module):
    def __init__(
        self,
        n_latent_dims,
        vqvae_n_embed=32,
        vqvae_groups=4,
    ):
        super().__init__()
        self.n_latent_dims = n_latent_dims
        self.rep_dim = self.n_latent_dims
        self.vqvae_n_embed = vqvae_n_embed
        self.vqvae_groups = vqvae_groups

        discrete_cfg = {"groups": self.vqvae_groups, "n_embed": self.vqvae_n_embed}

        self.vq_layer = ResidualVQ(
            dim=self.n_latent_dims,
            num_quantizers=discrete_cfg["groups"],
            codebook_size=self.vqvae_n_embed,
        )
        self.embedding_dim = self.n_latent_dims

    def draw_logits_forward(self, encoding_logits):
        z_embed = self.vq_layer.draw_logits_forward(encoding_logits)
        return z_embed

    def draw_code_forward(self, encoding_indices):
        with torch.no_grad():
            z_embed = self.vq_layer.get_codes_from_indices(encoding_indices)
            z_embed = z_embed.sum(dim=0)
        return z_embed

    def get_code(self, state: torch.Tensor):
        '''
        state: b, c already encoded
        '''
        B, C = state.shape
        with torch.no_grad():
            state_seq = state.unsqueeze(1) # B, 1, C
            state_quat, vq_code, _ = self.vq_layer(state_seq)
            state_quat = state_quat.squeeze(1) # B, C
            vq_code = vq_code.squeeze(1) # B, n_groups
            return state_quat, vq_code

    def vqvae_loss(self, state):
        '''
        state: b, c already encoded
        '''
        B, C = state.shape
        state_seq = state.unsqueeze(1) # B, 1, C
        state_quat, vq_code, vq_loss_state = self.vq_layer(state_seq)

        state_quat = state_quat.squeeze(1) # B, C
        # vq_code = vq_code.squeeze(1) # B, n_groups

        vq_loss_state = torch.sum(vq_loss_state)

        return state_quat, vq_loss_state



