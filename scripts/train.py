if __name__ == "__main__":
    import sys
    import os
    import pathlib

    print("current file path:", __file__)
    current_file = pathlib.Path(__file__).resolve()

    ROOT_DIR = str(current_file.parent.parent)
    print(ROOT_DIR)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)
    config_dir = pathlib.Path(ROOT_DIR).joinpath("il_policy", "config").resolve()

import os
import hydra
import torch
import dill
from omegaconf import OmegaConf
import pathlib
from torch.utils.data import DataLoader
import copy
import random
import wandb
import tqdm
import numpy as np
from termcolor import cprint
import shutil
import time
import threading
from hydra.core.hydra_config import HydraConfig
from il_policy.policy.dp3 import DP3
from il_policy.dataset.base_dataset import BaseDataset
from il_policy.common.checkpoint_util import TopKCheckpointManager
from il_policy.common.pytorch_util import dict_apply, optimizer_to
from il_policy.model.diffusion.ema_model import EMAModel
from il_policy.model.common.lr_scheduler import get_scheduler
from il_policy.model.vqvae.vqvae_utils import load_vqvae

OmegaConf.register_new_resolver("eval", eval, replace=True)

class TrainDP3Workspace:
    include_keys = ['global_step', 'epoch']
    exclude_keys = tuple()

    def __init__(self, cfg: OmegaConf, output_dir=None):
        self.cfg = cfg
        self._output_dir = output_dir
        self._saving_thread = None
        
        # set seed
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # configure model
        if cfg.get('vqvae', None) is not None:
            vqvae = load_vqvae('bc_data/vq_model.pth', device='cuda:0')
            self.model: DP3 = hydra.utils.instantiate(cfg.policy, vqvae=vqvae)

            self.ema_model: DP3 = None
            if cfg.training.use_ema:
                try:
                    self.ema_model = copy.deepcopy(self.model)
                except: # minkowski engine could not be copied. recreate it
                    self.ema_model = hydra.utils.instantiate(cfg.policy, vqvae=vqvae)
        else:
            self.model: DP3 = hydra.utils.instantiate(cfg.policy)

            self.ema_model: DP3 = None
            if cfg.training.use_ema:
                try:
                    self.ema_model = copy.deepcopy(self.model)
                except: # minkowski engine could not be copied. recreate it
                    self.ema_model = hydra.utils.instantiate(cfg.policy)


        # configure training state
        self.optimizer = hydra.utils.instantiate(
            cfg.optimizer, params=self.model.parameters())

        # configure training state
        self.global_step = 0
        self.epoch = 0

    def run(self):
        cfg = copy.deepcopy(self.cfg)

        from real_env.constants import points_num
        cfg.task.shape_meta.obs.point_cloud.shape[0] = points_num
        print('changed point num to:', cfg.task.shape_meta.obs.point_cloud.shape)
        
        if cfg.training.debug:
            cfg.training.num_epochs = 100
            cfg.training.max_train_steps = 10
            cfg.training.max_val_steps = 3
            cfg.training.rollout_every = 20
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1
            cfg.training.sample_every = 1
            RUN_ROLLOUT = True
            RUN_CKPT = False
            verbose = True
        else:
            RUN_ROLLOUT = True
            RUN_CKPT = True
            verbose = False
        
        RUN_VALIDATION = False # reduce time cost
        

        # configure dataset
        dataset: BaseDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)

        assert isinstance(dataset, BaseDataset), print(f"dataset must be BaseDataset, got {type(dataset)}")
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        normalizer = dataset.get_normalizer()

        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)

        # # load weights
        # pth_path = os.path.join(os.getcwd(), 'bc_data/checkpoints/pre_10', 'policy_model.pth')
        pth_path = os.path.join(os.getcwd(), 'bc_data/checkpoints/wipe_20', 'policy_model.pth')

        self.model.load_state_dict(torch.load(pth_path))
        if cfg.training.use_ema:
            self.ema_model.load_state_dict(torch.load(pth_path))


        # configure lr scheduler
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(
                len(train_dataloader) * cfg.training.num_epochs) \
                    // cfg.training.gradient_accumulate_every,
            # pytorch assumes stepping LRScheduler every epoch
            # however huggingface diffusers steps it every batch
            last_epoch=self.global_step-1
        )

        # configure ema
        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(
                cfg.ema,
                model=self.ema_model)
        

        # device transfer
        device = torch.device(cfg.training.device)
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)

        # save batch for sampling
        train_sampling_batch = None

        for local_epoch_idx in range(cfg.training.num_epochs):

            with tqdm.tqdm(train_dataloader, desc=f"Training epoch {self.epoch}", 
                    leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                for batch_idx, batch in enumerate(tepoch):
                    t1 = time.time()
                    # device transfer
                    batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                    if train_sampling_batch is None:
                        train_sampling_batch = batch
                
                    # compute loss
                    t2 = time.time()
                    raw_loss, loss_dict = self.model.compute_loss(batch)
                    loss = raw_loss / cfg.training.gradient_accumulate_every
                    loss.backward()
                    

                    # step optimizer
                    if self.global_step % cfg.training.gradient_accumulate_every == 0:
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        lr_scheduler.step()
                    
                    # update ema
                    if cfg.training.use_ema:
                        ema.step(self.model)

                    
                    t3 = time.time()
                    # logging
                    if self.global_step % 10 == 0:
                        raw_loss_cpu = raw_loss.item()
                        tepoch.set_postfix(epoch=self.epoch, loss=f"{raw_loss_cpu:.6f}", refresh=True)

                    

                    is_last_batch = (batch_idx == (len(train_dataloader)-1))
                    if not is_last_batch:
                        # log of last step is combined with validation and rollout
                        self.global_step += 1

                    if (cfg.training.max_train_steps is not None) \
                        and batch_idx >= (cfg.training.max_train_steps-1):
                        break

                    t4 = time.time()
                    if verbose:
                        cprint(f"data to device time: {t2 - t1:.4f}s", 'cyan')
                        cprint(f"forward/backward time: {t3 - t2:.4f}s", 'cyan')
                        cprint(f"other time: {t4 - t3:.4f}s", 'cyan')
                        cprint(f"total step time: {t4 - t1:.4f}s", 'cyan')
                        cprint("-----", 'cyan')

            self.epoch += 1

            # save every 50 epochs
            if self.epoch % 50 == 0:
                policy = self.model
                if cfg.training.use_ema:
                    policy = self.ema_model
                policy.eval()

                pth_path = os.path.join(self.output_dir, "policy_model.pth")
                torch.save(policy.state_dict(), pth_path)

                self.model.train()

        # ========= eval for this epoch ==========
        policy = self.model
        if cfg.training.use_ema:
            policy = self.ema_model
        policy.eval()

        pth_path = os.path.join(self.output_dir, "policy_model.pth")
        torch.save(policy.state_dict(), pth_path)


            
        
    @property
    def output_dir(self):
        output_dir = self._output_dir
        if output_dir is None:
            output_dir = HydraConfig.get().runtime.output_dir
        return output_dir
    

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).resolve().parent.parent.joinpath(
        'il_policy', 'config'))
)
def main(cfg):
    workspace = TrainDP3Workspace(cfg)
    workspace.run()

if __name__ == "__main__":
    main()
