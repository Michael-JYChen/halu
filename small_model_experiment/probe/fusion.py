import torch
import torch.nn as nn

class FusionModule(nn.Module):
    def __init__(self, vec_dim, num_heads=4):
        super().__init__()
        self.vec_dim = vec_dim
        self.fc = nn.Linear(vec_dim, vec_dim)

    def forward(self, seq_vec, expl_vec, return_attention=False):
        """
        seq_vec: [batch, vec_dim]  - 序列向量
        expl_vec: [batch, vec_dim] - 解释向量
        """
        # 将两个向量堆叠
        vecs = torch.stack([seq_vec, expl_vec], dim=1)  # [batch, 2, vec_dim]

        # 简单平均融合
        fused = vecs.mean(dim=1)  # [batch, vec_dim]

        # 通过线性层
        out = self.fc(fused)  # [batch, vec_dim]

        if return_attention:
            # 返回均匀权重 (每个源的权重都是 0.5)
            batch_size = seq_vec.shape[0]
            uniform_weights = torch.ones(batch_size, 2, device=seq_vec.device, dtype=seq_vec.dtype) / 2.0
            return out, uniform_weights

        return out


