import torch
import torch.nn as nn
import torch.nn.functional as F
from il_policy.common.pytorch_util import dict_apply

class ResidualMLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, output_dim)
        )

        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)

class ResidualPolicy(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=256):
        super().__init__()
        

        self.force_dim = 6 
        
        self.residual_input_dim = self.obs_feature_dim * self.n_obs_steps + self.force_dim


        self.residual_output_dim = self.action_dim * self.horizon

        self.residual_mlp = ResidualMLP(
            input_dim=self.residual_input_dim,
            output_dim=self.residual_output_dim
        )
        
        # 定义一个专属的优化器，只优化 residual_mlp
        self.residual_optimizer = torch.optim.AdamW(
            self.residual_mlp.parameters(), 
            lr=1e-3, # 较高的学习率，为了适应 Online Learning 的快速收敛需求
            weight_decay=1e-4
        )

    def get_features_and_force(self, nobs):
        """
        辅助函数：提取特征和力信号
        """
        batch_size = next(iter(nobs.values())).shape[0]
        
        # A. 提取视觉特征 (复用 DP3 Encoder)
        this_nobs = dict_apply(nobs, lambda x: x[:,:self.n_obs_steps,...].reshape(-1,*x.shape[2:]))
        nobs_features = self.obs_encoder(this_nobs)
        
        # 处理特征形状，使其变为 (B, Feature_Dim)
        if "cross_attention" in self.condition_type:
             global_cond = nobs_features.reshape(batch_size, -1) # Flatten
        else:
             global_cond = nobs_features.reshape(batch_size, -1)
             
        # B. 提取力觉信号
        # 假设 force 在 agent_pos 的最后 6 维
        # nobs['agent_pos'] shape: (B, T_obs, Dim)
        # 我们取最近一步的力作为条件: nobs['agent_pos'][:, self.n_obs_steps-1, -6:]
        # 注意：这里使用的是 normalized 之后的 force，这也是合理的，因为神经网络喜欢归一化数据
        force_signal = nobs['agent_pos'][:, self.n_obs_steps-1, -6:]
        
        # 拼接输入
        residual_input = torch.cat([global_cond, force_signal], dim=-1)
        
        return residual_input

    def predict_action(self, obs_dict: dict) -> dict:
        """
        重写 predict_action，加入残差逻辑
        """
        # ================= Base Policy 推理 (原封不动) =================
        # 1. 归一化
        nobs = self.normalizer.normalize(obs_dict)
        if not self.use_pc_color:
            nobs['point_cloud'] = nobs['point_cloud'][..., :3]
            
        # 2. 调用父类的 predict_action 获取 Base Action (扩散模型的输出)
        # 注意：为了效率，其实这里有重复计算(Encoder跑了两遍)。
        # 如果追求极致性能，应该把父类的 predict_action 逻辑拆开。
        # 但为了代码安全性，我们先直接调用父类。
        with torch.no_grad(): # Base Policy 不需要梯度
            base_result = super().predict_action(obs_dict)
            base_action_pred = base_result['action_pred'] # (B, Horizon, Action_Dim)
            
        # ================= Residual Policy 推理 (新增逻辑) =================
        # 3. 准备 Residual 输入
        residual_input = self.get_features_and_force(nobs)
        
        # 4. 计算残差
        # 输出形状 (B, Horizon * Action_Dim) -> reshape -> (B, Horizon, Action_Dim)
        residual_flat = self.residual_mlp(residual_input)
        residual_action = residual_flat.reshape(base_action_pred.shape)
        
        # 5. 叠加残差 (在 Normalized 空间叠加)
        # Final = Base + Residual
        # 注意：Base Policy 输出的是 Unnormalized 的 action 还是 Normalized 的?
        # 查看父类代码: `naction_pred = nsample... action_pred = unnormalize(naction_pred)`
        # 父类返回的 result['action_pred'] 已经是反归一化的了。
        
        # 这里有两个选择：
        # A. 在归一化空间叠加 (推荐，训练更稳定)
        # B. 在真实物理空间叠加
        
        # 我们选择 A：需要把 base_action 归一化回去，或者截获父类的 naction_pred。
        # 为了不修改父类太多，我们这里简化处理：假设 Residual 直接输出真实物理量的修整。
        # 如果 Residual 输出太小，可以乘一个 scale。
        
        final_action_pred = base_action_pred + residual_action
        
        # 6. 重新切分 action (取执行步数)
        start = self.n_obs_steps - 1
        end = start + self.n_action_steps
        action = final_action_pred[:, start:end]
        
        # 构造返回值
        result = base_result
        result['action'] = action
        result['action_pred'] = final_action_pred
        result['base_action_pred'] = base_action_pred # 用于调试，看原本想去哪
        result['residual_action'] = residual_action   # 用于调试，看修正了多少
        
        return result

    def update_residual(self, obs_dict, target_residual):
        """
        在线更新函数 (Online Adaptation Step)
        
        参数:
            obs_dict: 当前观测
            target_residual: 期望的修正量 (Human Force -> Delta Action)
                             这个 label 通常来自于：人类推力方向 * 刚度系数
                             Shape: (B, Horizon, Action_Dim)
        """
        self.residual_mlp.train()
        self.residual_optimizer.zero_grad()
        
        # 1. 归一化观测
        nobs = self.normalizer.normalize(obs_dict)
        if not self.use_pc_color:
            nobs['point_cloud'] = nobs['point_cloud'][..., :3]
            
        # 2. 计算预测的残差
        residual_input = self.get_features_and_force(nobs)
        pred_residual_flat = self.residual_mlp(residual_input)
        pred_residual = pred_residual_flat.reshape(target_residual.shape)
        
        # 3. 计算 Loss
        # 目标是让网络输出的残差 接近 物理交互产生的残差
        loss = F.mse_loss(pred_residual, target_residual)
        
        # 4. 反向传播
        loss.backward()
        self.residual_optimizer.step()
        
        return loss.item()