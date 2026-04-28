from torch import nn
import torch


class Attention(nn.Module):
    """
    A simplified version of attention from DSTFormer that also considers x tensor to be (B, T, J, C) instead of
    (B * T, J, C)
    """

    def __init__(self, dim_in, dim_out, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.,
                 mode='spatial'):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim_in // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim_in, dim_out)
        self.mode = mode
        self.qkv = nn.Linear(dim_in, dim_in * 3, bias=qkv_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, T, J, C = x.shape

        qkv = self.qkv(x).reshape(B, T, J, 3, self.num_heads, C // self.num_heads).permute(3, 0, 4, 1, 2,
                                                                                           5)  # (3, B, H, T, J, C)
        if self.mode == 'temporal':
            q, k, v = qkv[0], qkv[1], qkv[2]
            x = self.forward_temporal(q, k, v)
        elif self.mode == 'spatial':
            q, k, v = qkv[0], qkv[1], qkv[2]
            x = self.forward_spatial(q, k, v)
        else:
            raise NotImplementedError(self.mode)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def forward_spatial(self, q, k, v):
        B, H, T, J, C = q.shape
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, T, J, J)
        attn = attn.softmax(dim=-1)
        self.attn_map = attn  # Save attention map for visualization
        attn = self.attn_drop(attn)

        x = attn @ v  # (B, H, T, J, C)
        x = x.permute(0, 2, 3, 1, 4).reshape(B, T, J, C * self.num_heads)
        return x  # (B, T, J, C)

    def forward_temporal(self, q, k, v):
        B, H, T, J, C = q.shape
        qt = q.transpose(2, 3)  # (B, H, J, T, C)
        kt = k.transpose(2, 3)  # (B, H, J, T, C)
        vt = v.transpose(2, 3)  # (B, H, J, T, C)

        attn = (qt @ kt.transpose(-2, -1)) * self.scale  # (B, H, J, T, T)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = attn @ vt  # (B, H, J, T, C)
        x = x.permute(0, 3, 2, 1, 4).reshape(B, T, J, C * self.num_heads)
        return x  # (B, T, J, C)


class HierarchicalAttention(nn.Module):
    """
    分层注意力模块：先处理局部区域(肢体内)，再处理全局(肢体间)
    """
    def __init__(self, dim_in, dim_out, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.,
                 mode='spatial'):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim_in // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.mode = mode
        
        # 肢体分组定义 - 基于人体结构划分为6个区域
        self.limb_groups = {
            'head': [8, 9, 10],            # 头部相关节点
            'torso': [0, 7, 8],            # 躯干
            'left_arm': [8, 11, 12, 13],   # 左臂
            'right_arm': [8, 14, 15, 16],  # 右臂
            'left_leg': [0, 4, 5, 6],      # 左腿
            'right_leg': [0, 1, 2, 3]      # 右腿
        }
        
        # 阶段1：局部注意力
        self.local_qkv = nn.Linear(dim_in, dim_in * 3, bias=qkv_bias)
        self.local_norm = nn.LayerNorm(dim_in)
        
        # 阶段2：全局注意力
        self.global_qkv = nn.Linear(dim_in, dim_in * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim_in, dim_out)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, T, J, C = x.shape
        
        # 第一阶段：局部肢体内注意力
        local_out = torch.zeros_like(x)
        
        for group_name, joint_indices in self.limb_groups.items():
            # 提取当前肢体组的关节
            group_x = x[:, :, joint_indices, :]  # [B, T, group_size, C]
            
            # 局部QKV变换
            local_qkv = self.local_qkv(group_x).reshape(B, T, len(joint_indices), 3, self.num_heads, C // self.num_heads)
            local_qkv = local_qkv.permute(3, 0, 4, 1, 2, 5)  # (3, B, H, T, group_size, C/H)
            local_q, local_k, local_v = local_qkv[0], local_qkv[1], local_qkv[2]
            
            if self.mode == 'spatial':
                # 计算组内空间注意力
                local_attn = (local_q @ local_k.transpose(-2, -1)) * self.scale  # [B, H, T, group_size, group_size]
                local_attn = local_attn.softmax(dim=-1)
                local_attn = self.attn_drop(local_attn)
                
                # 应用注意力权重
                group_out = local_attn @ local_v  # [B, H, T, group_size, C/H]
                group_out = group_out.permute(0, 2, 3, 1, 4).reshape(B, T, len(joint_indices), C)
            
            elif self.mode == 'temporal':
                # 转置为时间模式
                local_qt = local_q.transpose(2, 3)  # [B, H, group_size, T, C/H]
                local_kt = local_k.transpose(2, 3)
                local_vt = local_v.transpose(2, 3)
                
                # 计算组内时间注意力
                local_attn = (local_qt @ local_kt.transpose(-2, -1)) * self.scale  # [B, H, group_size, T, T]
                local_attn = local_attn.softmax(dim=-1)
                local_attn = self.attn_drop(local_attn)
                
                # 应用注意力权重
                group_out_t = local_attn @ local_vt  # [B, H, group_size, T, C/H]
                group_out = group_out_t.permute(0, 3, 2, 1, 4).reshape(B, T, len(joint_indices), C)
            
            # 将组结果放入对应位置
            for i, joint_idx in enumerate(joint_indices):
                local_out[:, :, joint_idx, :] += group_out[:, :, i, :]
        
        # 处理重叠的关节点(某些关节点属于多个组)
        overlap_count = torch.ones((J,), device=x.device)
        for joint_indices in self.limb_groups.values():
            for idx in joint_indices:
                overlap_count[idx] += 1
        overlap_count = overlap_count.view(1, 1, J, 1)
        local_out = local_out / overlap_count
        
        # 应用局部层归一化
        local_out = self.local_norm(local_out)
        
        # 第二阶段：肢体间全局注意力
        global_qkv = self.global_qkv(local_out).reshape(B, T, J, 3, self.num_heads, C // self.num_heads)
        global_qkv = global_qkv.permute(3, 0, 4, 1, 2, 5)  # (3, B, H, T, J, C/H)
        global_q, global_k, global_v = global_qkv[0], global_qkv[1], global_qkv[2]
        
        if self.mode == 'spatial':
            # 计算全局空间注意力
            global_attn = (global_q @ global_k.transpose(-2, -1)) * self.scale  # [B, H, T, J, J]
            global_attn = global_attn.softmax(dim=-1)
            global_attn = self.attn_drop(global_attn)
            
            global_out = global_attn @ global_v  # [B, H, T, J, C/H]
            global_out = global_out.permute(0, 2, 3, 1, 4).reshape(B, T, J, C)
        
        elif self.mode == 'temporal':
            # 转置为时间模式
            global_qt = global_q.transpose(2, 3)  # [B, H, J, T, C/H]
            global_kt = global_k.transpose(2, 3)
            global_vt = global_v.transpose(2, 3)
            
            # 计算全局时间注意力
            global_attn = (global_qt @ global_kt.transpose(-2, -1)) * self.scale  # [B, H, J, T, T]
            global_attn = global_attn.softmax(dim=-1)
            global_attn = self.attn_drop(global_attn)
            
            global_out = global_attn @ global_vt  # [B, H, J, T, C/H]
            global_out = global_out.permute(0, 3, 2, 1, 4).reshape(B, T, J, C)
        
        # 最终投影
        out = self.proj(global_out)
        out = self.proj_drop(out)
        
        return out