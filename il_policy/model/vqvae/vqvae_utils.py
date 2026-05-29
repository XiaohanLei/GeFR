import torch
import numpy as np
import torch.nn as nn
import os.path as osp

# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def save_vqvae(model, save_path):
    save_dict = {
        'init_params': {
            'horizon': model.horizon,
            'shape_meta': model.shape_meta,
            'obs_horizon': model.obs_horizon,
            'vqvae_n_embed': model.vqvae_n_embed,
            'n_latent_dims': model.n_latent_dims,
        },
        'encoder_state_dict': model.encoder.state_dict(),
        'decoder_state_dict': model.decoder.state_dict(),
        'vq_layer_state_dict': model.vq_layer.state_dict(),
        'normalizer_state_dict': model.normalizer.state_dict(),
    }
    
    torch.save(save_dict, save_path)
    print(f"vq model saved to {save_path}")


def load_vqvae(load_path, device='cpu'):

    save_dict = torch.load(load_path, map_location=device, weights_only=False)
    

    from il_policy.model.vqvae.vqvae_enc_dec_a import VqVae
    model = VqVae(**save_dict['init_params'])
    model = model.to(device)  
    

    model.encoder.load_state_dict(save_dict['encoder_state_dict'])
    model.decoder.load_state_dict(save_dict['decoder_state_dict'])
    model.vq_layer.load_state_dict(save_dict['vq_layer_state_dict'])
    model.normalizer.load_state_dict(save_dict['normalizer_state_dict'])
    
    model.eval()
    
    print(f"vq mode loaded {load_path}, device: {device}")
    return model


def weights_init_encoder(m):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data)
        m.bias.data.fill_(0.0)
    elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
        assert m.weight.size(2) == m.weight.size(3)
        m.weight.data.fill_(0.0)
        m.bias.data.fill_(0.0)
        mid = m.weight.size(2) // 2
        gain = nn.init.calculate_gain("relu")
        nn.init.orthogonal_(m.weight.data[:, :, mid, mid], gain)


# def var(tensor):
#     return tensor.to(device)


def get_tensor(z, device):
    if z is None:
        return None
    if z[0].dtype == np.dtype("O"):
        return None
    if len(z.shape) == 1:
        return torch.FloatTensor(z.copy()).to(device).unsqueeze(0)
        # return torch.from_numpy(z.copy()).float().to(device).unsqueeze(0)
    else:
        return torch.FloatTensor(z.copy()).to(device)
        # return torch.from_numpy(z.copy()).float().to(device)
