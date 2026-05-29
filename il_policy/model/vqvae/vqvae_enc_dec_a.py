import torch
import torch.nn as nn
import torch.nn.functional as F
from il_policy.model.vqvae.vqvae_utils import *
from il_policy.model.vqvae.vector_quantize_pytorch import VectorQuantize
from il_policy.model.common.normalizer import LinearNormalizer
from il_policy.common.pytorch_util import optimizer_to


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

class TransformerEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_heads, num_layers, output_dim, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_encoder = PositionalEncoding(hidden_dim, dropout)
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True  
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        x = self.input_proj(x)  
        x = self.pos_encoder(x)  
        x = self.transformer_encoder(x)  
        x = self.output_proj(x) 
        return x

class TransformerDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_heads, num_layers, output_dim, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_encoder = PositionalEncoding(hidden_dim, dropout)
        decoder_layers = nn.TransformerDecoderLayer(
            d_model=hidden_dim, 
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True  
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layers, num_layers=num_layers)
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        x = self.input_proj(x)  
        x = self.pos_encoder(x)  
        
        seq_len = x.size(1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(x.device)
        
        x = self.transformer_decoder(x, x, tgt_mask=tgt_mask)  
        x = self.output_proj(x)  
        return x

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)  
        
    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        x = x + self.pe[:x.size(1)].permute(1, 0, 2)  
        return self.dropout(x)


class VqVae:
    def __init__(
        self,
        horizon=16,  # length of action chunk
        shape_meta=22,  # action dim
        obs_horizon=2,
        vqvae_n_embed=32,
        n_latent_dims=128,
        **kwargs,
    ):
        self.n_latent_dims = n_latent_dims
        self.horizon = horizon
        self.shape_meta = shape_meta
        action_dim = shape_meta['action']['shape'][0]
        self.action_dim = action_dim
        self.obs_horizon = obs_horizon
        self.rep_dim = self.n_latent_dims
        self.vqvae_n_embed = vqvae_n_embed
        self.vqvae_lr = 5e-5
        self.device = 'cpu'

        self.vq_layer = VectorQuantize(
            dim=self.n_latent_dims,
            codebook_size=self.vqvae_n_embed,
            decay = 0.95,             # the exponential moving average decay, lower means the dictionary will change faster
            commitment_weight = 3.0   # the weight on the commitment loss
        )

        self.embedding_dim = self.n_latent_dims
        self.seq_length = horizon

        # self.encoder = nn.Sequential(
        #     nn.Flatten(1, 2),
        #     EncoderMLP(horizon * action_dim, self.seq_length * self.n_latent_dims),
        #     nn.Unflatten(1, (self.seq_length, self.n_latent_dims)),
        # )
        # self.decoder = nn.Sequential(
        #     nn.Flatten(1, 2),
        #     EncoderMLP(self.seq_length * self.n_latent_dims, horizon * action_dim),
        #     nn.Unflatten(1, (horizon, action_dim)),
        # )
        self.encoder = TransformerEncoder(
            input_dim=self.action_dim,
            hidden_dim=128,  
            num_heads=4,  
            num_layers=4,  
            output_dim=self.n_latent_dims,
            dropout=0.0
        )
        # (n_latent_dims) -> (action_dim)
        self.decoder = TransformerDecoder(
            input_dim=self.n_latent_dims,
            hidden_dim=128,  
            num_heads=4,  
            num_layers=4,  
            output_dim=self.action_dim,
            dropout=0.0
        )

        self.normalizer = LinearNormalizer()

        params = (
            list(self.encoder.parameters())
            + list(self.decoder.parameters())
            + list(self.vq_layer.parameters())
        )
        self.vqvae_optimizer = torch.optim.Adam(
            params, lr=self.vqvae_lr, weight_decay=0.0001
        )

        self.code_usage = torch.zeros(self.vqvae_n_embed).cuda()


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

    def recon_action(self, latent):
        # latent: B, s, l
        action = self.decoder(latent) # B, T, A
        return action

    def vqvae_update(self, batch):
        state = self.normalizer['action'].normalize(batch['action'])

        B, T, Da = state.shape

        state_rep = self.encoder(state) # B, s, l

        st_q, st_c, vq_loss_state = self.vq_layer(state_rep)        # st_q: B, S, L; vq_loss_state: B, S

        vq_loss_state = vq_loss_state.sum()

        dec_out_state = self.decoder(st_q) # B, T, action dim
        recon_loss_state = (state - dec_out_state).abs().mean()
        # recon_loss_state = F.huber_loss(dec_out_state, state)

        β = 1.5  # vq weight
        total_loss = recon_loss_state + β * vq_loss_state

        # Optimize the critic
        self.vqvae_optimizer.zero_grad()
        total_loss.backward()
        self.vqvae_optimizer.step()


        
        self.code_usage.scatter_add_(0, st_c.flatten(), torch.ones_like(st_c.flatten(), dtype=torch.float32))
        usage = (self.code_usage / self.code_usage.sum()).cpu().numpy()
        code_uniformity = usage.var()  
        print(f"code book uniformity: {code_uniformity:.6f}") 

        return {
            'state_recon_loss': recon_loss_state.detach().item(),
            'vq_loss':  vq_loss_state.detach().item(),
            'total_loss': total_loss.detach().item(),
        }

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def to(self, device):
        self.vq_layer = self.vq_layer.to(device)
        self.vq_layer.device = device
        self.encoder = self.encoder.to(device)
        self.decoder = self.decoder.to(device)
        self.normalizer = self.normalizer.to(device)
        self.device = device
        self.vqvae_optimizer = optimizer_to(self.vqvae_optimizer, device)
        return self

    def train(self):
        self.vq_layer.train()
        self.encoder.train()
        self.decoder.train()
        self.normalizer.train()

    def eval(self):
        self.vq_layer.eval()
        self.encoder.eval()
        self.decoder.eval()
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
        self.normalizer = target_obj.normalizer
