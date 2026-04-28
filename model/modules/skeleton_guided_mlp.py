import torch
import torch.nn as nn

class SkeletonGuidedMLP(nn.Module):
    """
    骨架引导的MLP模块 - 高效精简版
    
    通过低秩分解和参数共享技术，大幅减少MLP的参数量，
    同时保持模型对不同关节类型的特化能力。
    
    参数:
        dim (int): 输入特征维度
        mlp_ratio (float): 原始MLP隐藏层扩展比例
        act_layer (nn.Module): 激活函数类型
        drop (float): Dropout比率
    """
    def __init__(self, dim, mlp_ratio=4., act_layer=nn.GELU, drop=0.):
        super().__init__()
        
        # 定义人体骨架的不同部位
        # 基于Human3.6M数据集的17个关节点
        # 关节定义: 0-Hip, 1-RHip, 2-RKnee, 3-RFoot, 4-LHip, 5-LKnee, 6-LFoot, 
        # 7-Spine, 8-Neck, 9-Head, 10-Site, 11-LShoulder, 12-LElbow, 13-LWrist, 
        # 14-RShoulder, 15-RElbow, 16-RWrist
        
        # 骨干关节(需要全局信息)
        self.spine_indices = [0, 7, 8, 9, 10]  # 骨盆，脊柱，颈部，头部
        
        # 上肢关节(需要细节和精确度)
        self.upper_limb_indices = [11, 12, 13, 14, 15, 16]  # 肩膀，肘部，手腕
        
        # 下肢关节(需要稳定性和支撑信息)
        self.lower_limb_indices = [1, 2, 3, 4, 5, 6]  # 髋部，膝盖，脚踝
        
        # 计算原始MLP参数量
        full_hidden_dim = int(dim * mlp_ratio)
        original_params = dim * full_hidden_dim + full_hidden_dim * dim
        
        # ======= 高效设计: 使用更小的中间维度 =======
        # 大幅减小中间表示维度以减少参数量
        rank_ratio = 0.25  # 秩比例降低到1/4
        rank = int(full_hidden_dim * rank_ratio)
        
        # 第一层投影，对所有关节共享
        self.shared_down = nn.Linear(dim, rank)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        
        # 使用不同的上投影矩阵处理不同类型的关节
        self.spine_up = nn.Linear(rank, dim)
        self.upper_limb_up = nn.Linear(rank, dim)
        self.lower_limb_up = nn.Linear(rank, dim)
        self.drop2 = nn.Dropout(drop)
        
        # 计算当前方案的参数量
        current_params = (
            # 下投影共享层
            dim * rank + 
            # 三个不同的上投影层
            3 * (rank * dim)
        )
        
        # 计算参数量减少比例
        reduction = (1 - current_params / original_params) * 100
        print(f"高效MLP设计 - 参数量减少: {reduction:.2f}%")
        print(f"原始参数量: {original_params:,}, 优化后参数量: {current_params:,}")
        
        # 保存维度信息，避免形状不匹配
        self.dim = dim
        self.rank = rank
        
    def forward(self, x):
        """
        前向传播函数
        
        参数:
            x: 输入特征 [B, T, J, C]
            
        返回:
            更新后的特征，与输入形状相同
        """
        # 保存原始形状
        orig_shape = x.shape
        
        # 确保我们处理的是4D输入 [B, T, J, C]
        if len(orig_shape) == 4:
            B, T, J, C = orig_shape
            # 展平为 [B*T*J, C]
            x_flat = x.reshape(B*T*J, C)
        else:
            raise ValueError("SkeletonGuidedMLP只支持4D输入 [B, T, J, C]")
        
        # 共享下投影层
        h = self.shared_down(x_flat)  # [B*T*J, rank]
        h = self.act(h)
        h = self.drop1(h)
        
        # 重塑为 [B, T, J, rank]
        h = h.reshape(B, T, J, -1)
        
        # 创建输出张量，与输入形状相同 [B, T, J, C]
        out = torch.zeros(B, T, J, self.dim, device=x.device)
        
        # 对每类关节分别应用特定的上投影层
        out[:, :, self.spine_indices] = self.spine_up(h[:, :, self.spine_indices])
        out[:, :, self.upper_limb_indices] = self.upper_limb_up(h[:, :, self.upper_limb_indices])
        out[:, :, self.lower_limb_indices] = self.lower_limb_up(h[:, :, self.lower_limb_indices])
        
        # 应用dropout
        out = self.drop2(out)
        
        return out 