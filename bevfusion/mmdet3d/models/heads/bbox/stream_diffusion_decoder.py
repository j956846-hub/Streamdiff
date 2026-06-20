import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn.bricks.transformer import build_attention
from mmdet3d.models.utils import PositionEmbeddingLearned

class StreamDiffusionDecoderLayer(nn.Module):
    """
    创新点二：模态解耦异步去噪 (Modality-Decoupled Iterative Denoising)
    创新点四：不确定性驱动动态融合 (Uncertainty-Driven Dynamic Fusion)
    """
    def __init__(self, d_model=128, nhead=8, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.self_posembed = PositionEmbeddingLearned(2, d_model)
        self.cross_posembed = PositionEmbeddingLearned(2, d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        # 创新点二：解耦的 Cross-Attention（把以前的一个 Attention 拆成两个，分别查 Camera 和 LiDAR）
        self.cross_attn_cam = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn_lidar = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        # 创新点四：Uncertainty-Aware Fusion Head，预测当前 Query 对双模态的需求度
        self.uncertainty_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 2) # 输出 2 维：[camera_weight, lidar_weight]
        )
        
        # FFN
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        
    def forward(self, query, query_pos, cam_feat, lidar_feat, step, total_steps):
        """
        query: [B, N, C]
        cam_feat / lidar_feat: [B, H*W, C] 
        step: 当前所在的去噪步数 (Timestep)
        """
        query_pos_emb = self.self_posembed(query_pos.permute(0, 2, 1)).permute(0, 2, 1)
        q = query + query_pos_emb
        
        # 1. Self Attention
        q2 = self.self_attn(q, q, query)[0]
        query = query + self.dropout1(q2)
        query = self.norm1(query)
        
        # 2. 预测不确定性 (Uncertainty) 以驱动动态融合 (创新点四)
        # weight.shape = [B, N, 2]
        modal_weights = torch.softmax(self.uncertainty_head(query), dim=-1)
        w_cam = modal_weights[:, :, 0:1]
        w_lidar = modal_weights[:, :, 1:2]
        
        # 3. 模态解耦异步去噪 (创新点二)
        # 早期去噪: 强迫模型更多关注 Camera 语义，定位大致类别
        # 晚期去噪: 强迫模型更多关注 LiDAR 几何，精细化微调
        early_stage_threshold = total_steps // 2
        if step < early_stage_threshold:
            w_cam = w_cam + 0.2  # 提权 Camera
        else:
            w_lidar = w_lidar + 0.2 # 提权 LiDAR
            
        modal_weights = torch.cat([w_cam, w_lidar], dim=-1)
        modal_weights = modal_weights / modal_weights.sum(dim=-1, keepdim=True) # Re-normalize
        w_cam, w_lidar = modal_weights[:, :, 0:1], modal_weights[:, :, 1:2]

        # 分别执行解耦的 Cross-Attention
        q_attn = query + query_pos_emb
        
        cam_update = self.cross_attn_cam(q_attn, cam_feat, cam_feat)[0]
        lidar_update = self.cross_attn_lidar(q_attn, lidar_feat, lidar_feat)[0]
        
        # 动态融合！使用 Uncertainty Weights
        mixed_update = w_cam * cam_update + w_lidar * lidar_update
        
        query = query + self.dropout2(mixed_update)
        query = self.norm2(query)
        
        # 4. FFN
        q2 = self.linear2(self.dropout(F.relu(self.linear1(query))))
        query = query + self.dropout3(q2)
        query = self.norm3(query)
        
        return query, dict(w_cam=w_cam, w_lidar=w_lidar)
