from collections import OrderedDict

import torch
from torch import nn
from timm.models.layers import DropPath

from model.modules.attention import Attention, HierarchicalAttention
from model.modules.graph import GCN
from model.modules.mlp import MLP
from model.modules.tcn import MultiScaleTCN
from model.modules.skeleton_guided_mlp import SkeletonGuidedMLP


class SkeletonAwarePositionEncoding(nn.Module):
    """
    基于骨架功能分组的位置编码（简洁版）。
    
    核心设计理念：
    1. 与skeleton_guided_mlp完全一致的功能性分组
    2. 简洁的两层编码：功能性编码 + 关节偏移
    3. 参数增加仅17.6% (相比传统位置编码)
    
    编码公式：
        P_j = E_func[group(j)] + E_offset[j]
    
    其中：
    - E_func: 功能性编码 (3组: core, upper_limbs, lower_limbs)
    - E_offset: 关节特定偏移 (17个关节)
    
    优势：
    - 与MLP设计完全对齐，整体架构一致性强
    - 参数量少，仅增加384个参数 (20×128 vs 17×128)
    - 捕捉生物力学的功能性先验
    """
    def __init__(self, num_joints=17, dim_feat=128):
        super().__init__()
        # ============================================================
        # 功能性分组定义（与skeleton_guided_mlp.py完全一致）
        # ============================================================
        # 这种分组基于生物力学功能：
        # - core: 核心躯干，提供稳定性和全局参考
        # - upper_limbs: 上肢，负责精细操作
        # - lower_limbs: 下肢，负责支撑和移动
        self.functional_groups = {
            'core': [0, 7, 8, 9, 10],                    # pelvis + spine
            'upper_limbs': [11, 12, 13, 14, 15, 16],    # 双臂
            'lower_limbs': [1, 2, 3, 4, 5, 6],          # 双腿
        }
        
        # ============================================================
        # 学习参数：两层编码（简洁设计）
        # ============================================================
        
        # 1. 功能性编码 (3个功能组，与MLP一致)
        self.functional_embeds = nn.Parameter(
            torch.randn(len(self.functional_groups), dim_feat) * 0.02
        )
        
        # 2. 关节特定偏移 (17个关节，保证每个关节的唯一性)
        self.joint_offsets = nn.Parameter(torch.randn(num_joints, dim_feat) * 0.02)
        
        # 预计算映射关系以加速forward
        self.joint_to_functional = torch.zeros(num_joints, dtype=torch.long)
        for group_idx, (group_name, joint_ids) in enumerate(self.functional_groups.items()):
            for joint_id in joint_ids:
                self.joint_to_functional[joint_id] = group_idx
    
    def forward(self):
        """
        返回骨架拓扑感知的位置编码
        
        最终编码 = 功能性编码 + 关节偏移
        
        两层编码的作用：
        1. 功能性编码：捕捉生物力学功能（core/upper/lower）【与MLP完全一致】
        2. 关节偏移：每个关节的唯一标识（细粒度区分）
        
        设计理念：
        - 简洁性：只保留最核心的结构信息
        - 一致性：与skeleton_guided_mlp的分组完全对齐
        - 有效性：功能性分组已被MLP验证有效
        """
        pos_embed = []
        for joint_id in range(17):  # H3.6M有17个关节
            # 1. 功能性编码：基于生物力学功能（与MLP一致）
            functional_idx = self.joint_to_functional[joint_id]
            functional_embed = self.functional_embeds[functional_idx]
            
            # 2. 关节特定偏移：保证每个关节的唯一性
            joint_offset = self.joint_offsets[joint_id]
            
            # 组合两种编码
            joint_embed = functional_embed + joint_offset
            pos_embed.append(joint_embed)
        
        return torch.stack(pos_embed, dim=0).unsqueeze(0)  # [1, J, C]


class SkeletonGuidedFusion(nn.Module):
    """
    Skeleton-Guided Bias-Augmented Fusion module.

    This module enhances the standard adaptive fusion by introducing a lightweight,
    learnable, group-specific bias. It retains the expressive power of a full-rank
    fusion layer while injecting skeletal priors, avoiding information bottlenecks.
    """
    def __init__(self, dim):
        super().__init__()
        # Define joint groups based on H3.6M 17-joint skeleton
        self.spine_indices = [0, 7, 8, 9, 10]
        self.upper_limb_indices = [11, 12, 13, 14, 15, 16]
        self.lower_limb_indices = [1, 2, 3, 4, 5, 6]

        in_features = dim * 2

        # Base fusion layer, same as the original adaptive fusion
        self.base_fusion = nn.Linear(in_features, 2)

        # Teeny-tiny, group-specific learnable biases
        self.fusion_bias_spine = nn.Parameter(torch.zeros(1, 1, 1, 2))
        self.fusion_bias_upper = nn.Parameter(torch.zeros(1, 1, 1, 2))
        self.fusion_bias_lower = nn.Parameter(torch.zeros(1, 1, 1, 2))
        
        self._init_fusion_weights()

    def _init_fusion_weights(self):
        # Initialize base fusion layer like the original
        self.base_fusion.weight.data.fill_(0)
        self.base_fusion.bias.data.fill_(0.5)
        
        # Biases are initialized to zero, so initially, it's identical to the base fusion
        # The model will learn if any group-specific bias is needed.
        nn.init.zeros_(self.fusion_bias_spine)
        nn.init.zeros_(self.fusion_bias_upper)
        nn.init.zeros_(self.fusion_bias_lower)

    def forward(self, x_attn, x_graph):
        """
        x_attn: features from the attention branch, shape [B, T, J, C]
        x_graph: features from the graph branch, shape [B, T, J, C]
        """
        features = torch.cat((x_attn, x_graph), dim=-1)

        # 1. Compute base fusion logits from full features
        alpha = self.base_fusion(features)

        # 2. Add the learned group-specific biases
        alpha[:, :, self.spine_indices] = alpha[:, :, self.spine_indices] + self.fusion_bias_spine
        alpha[:, :, self.upper_limb_indices] = alpha[:, :, self.upper_limb_indices] + self.fusion_bias_upper
        alpha[:, :, self.lower_limb_indices] = alpha[:, :, self.lower_limb_indices] + self.fusion_bias_lower

        # 3. Apply softmax to get final weights
        alpha = alpha.softmax(dim=-1)

        # 4. Compute the fused output
        fused_x = x_attn * alpha[..., 0:1] + x_graph * alpha[..., 1:2]
        return fused_x



class ParallelGCNMLPBlock(nn.Module):
    """
    Implementation of the parallel GCN-MLP block as designed.
    The input feature is processed by a GCN and an MLP in parallel,
    and their outputs are fused.
    """
    def __init__(self, dim, mlp_ratio=4., act_layer=nn.GELU, drop=0., drop_path=0.,
                 use_layer_scale=True, layer_scale_init_value=1e-5,
                 mode='spatial', use_temporal_similarity=True,
                 temporal_connection_len=1, neighbour_num=4, n_frames=243,
                 use_skeleton_guided_mlp=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        
        # GCN branch (Token Mixer)
        self.gcn = GCN(dim, dim,
                       num_nodes=17 if mode == 'spatial' else n_frames,
                       neighbour_num=neighbour_num,
                       mode=mode,
                       use_temporal_similarity=use_temporal_similarity,
                       temporal_connection_len=temporal_connection_len)
        
        # Parallel MLP branch (Channel Mixer)
        mlp_hidden_dim = int(dim * mlp_ratio)
        if use_skeleton_guided_mlp:
            self.mlp = SkeletonGuidedMLP(dim=dim, mlp_ratio=mlp_ratio, 
                                         act_layer=act_layer, drop=drop)
        else:
            self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim,
                           act_layer=act_layer, drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale = nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True)

    def forward(self, x):
        norm_x = self.norm1(x)
        gcn_out = self.gcn(norm_x)
        mlp_out = self.mlp(norm_x)
        
        fused_out = gcn_out + mlp_out
        
        if self.use_layer_scale:
            fused_out = self.layer_scale.unsqueeze(0).unsqueeze(0) * fused_out
            
        x = x + self.drop_path(fused_out)
        return x


class AGFormerBlock(nn.Module):
    """
    Implementation of AGFormer block.
    """

    def __init__(self, dim, mlp_ratio=4., act_layer=nn.GELU, attn_drop=0., drop=0., drop_path=0.,
                 num_heads=8, qkv_bias=False, qk_scale=None, use_layer_scale=True, layer_scale_init_value=1e-5,
                 mode='spatial', mixer_type="attention", use_temporal_similarity=True,
                 temporal_connection_len=1, neighbour_num=4, n_frames=243, use_hierarchical_attn=True,
                 use_skeleton_guided_mlp=False, use_parallel_gcn_mlp=False):
        super().__init__()
        self.mixer_type = mixer_type
        self.use_parallel_gcn_mlp = use_parallel_gcn_mlp

        if self.use_parallel_gcn_mlp and self.mixer_type == 'graph':
            # Use the new parallel block for the graph branch
            self.parallel_block = ParallelGCNMLPBlock(
                dim=dim, mlp_ratio=mlp_ratio, act_layer=act_layer, drop=drop, drop_path=drop_path,
                use_layer_scale=use_layer_scale, layer_scale_init_value=layer_scale_init_value,
                mode=mode, use_temporal_similarity=use_temporal_similarity,
                temporal_connection_len=temporal_connection_len, neighbour_num=neighbour_num, n_frames=n_frames,
                use_skeleton_guided_mlp=use_skeleton_guided_mlp
            )
        else:
            # Original sequential block structure
            self.norm1 = nn.LayerNorm(dim)
            if mixer_type == 'attention':
                if use_hierarchical_attn:
                    print("Using hierarchical attention")
                    self.mixer = HierarchicalAttention(dim, dim, num_heads, qkv_bias, qk_scale, attn_drop,
                                              proj_drop=drop, mode=mode)
                else:
                    print("Using standard attention")
                    self.mixer = Attention(dim, dim, num_heads, qkv_bias, qk_scale, attn_drop,
                                          proj_drop=drop, mode=mode)
            elif mixer_type == 'graph':
                self.mixer = GCN(dim, dim,
                                 num_nodes=17 if mode == 'spatial' else n_frames,
                                 neighbour_num=neighbour_num,
                                 mode=mode,
                                 use_temporal_similarity=use_temporal_similarity,
                                 temporal_connection_len=temporal_connection_len)
            elif mixer_type == "ms-tcn":
                self.mixer = MultiScaleTCN(in_channels=dim, out_channels=dim)
            else:
                raise NotImplementedError("AGFormer mixer_type is either attention or graph")
            self.norm2 = nn.LayerNorm(dim)

            mlp_hidden_dim = int(dim * mlp_ratio)
            
            # 使用骨架引导的MLP替代普通MLP
            if use_skeleton_guided_mlp:
                print("Using skeleton-guided MLP")
                self.mlp = SkeletonGuidedMLP(dim=dim, mlp_ratio=mlp_ratio, 
                                             act_layer=act_layer, drop=drop)
            else:
                self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim,
                               act_layer=act_layer, drop=drop)

            # The following two techniques are useful to train deep GraphFormers.
            self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
            self.use_layer_scale = use_layer_scale
            if use_layer_scale:
                self.layer_scale_1 = nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True)
                self.layer_scale_2 = nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True)

    def forward(self, x, temporal_pos_embed=None):
        """
        x: tensor with shape [B, T, J, C]
        """
        if self.use_parallel_gcn_mlp and self.mixer_type == 'graph':
            return self.parallel_block(x)
        
        if self.use_layer_scale:
            x = x + self.drop_path(
                self.layer_scale_1.unsqueeze(0).unsqueeze(0)
                * self.mixer(self.norm1(x)))
            x = x + self.drop_path(
                self.layer_scale_2.unsqueeze(0).unsqueeze(0)
                * self.mlp(self.norm2(x)))
        else:
            x = x + self.drop_path(self.mixer(self.norm1(x)))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class MotionAGFormerBlock(nn.Module):
    """
    Implementation of MotionAGFormer block. It has two ST and TS branches followed by adaptive fusion.
    """

    def __init__(self, dim, mlp_ratio=4., act_layer=nn.GELU, attn_drop=0., drop=0., drop_path=0.,
                 num_heads=8, use_layer_scale=True, qkv_bias=False, qk_scale=None, layer_scale_init_value=1e-5,
                 use_adaptive_fusion=True, hierarchical=False, use_temporal_similarity=True,
                 temporal_connection_len=1, use_tcn=False, graph_only=False, neighbour_num=4, n_frames=243,
                 use_hierarchical_attn=True, use_skeleton_guided_mlp=False, use_skeleton_guided_fusion=False,
                 attention_branch_only=False, graph_branch_only=False, use_parallel_gcn_mlp=False):
        super().__init__()
        self.hierarchical = hierarchical
        dim = dim // 2 if hierarchical else dim
        self.use_skeleton_guided_mlp = use_skeleton_guided_mlp
        
        # 分支控制
        self.attention_branch_only = attention_branch_only
        self.graph_branch_only = graph_branch_only
        
        # 检查互斥性
        if attention_branch_only and graph_branch_only:
            raise ValueError("不能同时启用attention_branch_only和graph_branch_only")

        # ST Attention branch (只在不是graph_branch_only时创建)
        if not graph_branch_only:
            self.att_spatial = AGFormerBlock(dim, mlp_ratio, act_layer, attn_drop, drop, drop_path, num_heads, qkv_bias,
                                             qk_scale, use_layer_scale, layer_scale_init_value,
                                             mode='spatial', mixer_type="attention",
                                             use_temporal_similarity=use_temporal_similarity,
                                             neighbour_num=neighbour_num,
                                             n_frames=n_frames,
                                             use_hierarchical_attn=use_hierarchical_attn,
                                             use_skeleton_guided_mlp=use_skeleton_guided_mlp,
                                             use_parallel_gcn_mlp=use_parallel_gcn_mlp)
            self.att_temporal = AGFormerBlock(dim, mlp_ratio, act_layer, attn_drop, drop, drop_path, num_heads, qkv_bias,
                                              qk_scale, use_layer_scale, layer_scale_init_value,
                                              mode='temporal', mixer_type="attention",
                                              use_temporal_similarity=use_temporal_similarity,
                                              neighbour_num=neighbour_num,
                                              n_frames=n_frames,
                                              use_hierarchical_attn=use_hierarchical_attn,
                                              use_skeleton_guided_mlp=use_skeleton_guided_mlp,
                                              use_parallel_gcn_mlp=use_parallel_gcn_mlp)

        # ST Graph branch (只在不是attention_branch_only时创建)
        if not attention_branch_only:
            if graph_only:
                self.graph_spatial = GCN(dim, dim,
                                         num_nodes=17,
                                         mode='spatial')
                if use_tcn:
                    self.graph_temporal = MultiScaleTCN(in_channels=dim, out_channels=dim)
                else:
                    self.graph_temporal = GCN(dim, dim,
                                              num_nodes=n_frames,
                                              neighb=neighbour_num,
                                              mode='temporal',
                                              use_temporal_similarity=use_temporal_similarity,
                                              temporal_connection_len=temporal_connection_len)
            else:
                self.graph_spatial = AGFormerBlock(dim, mlp_ratio, act_layer, attn_drop, drop, drop_path, num_heads,
                                                   qkv_bias,
                                                   qk_scale, use_layer_scale, layer_scale_init_value,
                                                   mode='spatial', mixer_type="graph",
                                                   use_temporal_similarity=use_temporal_similarity,
                                                   temporal_connection_len=temporal_connection_len,
                                                   neighbour_num=neighbour_num,
                                                   n_frames=n_frames,
                                                   use_skeleton_guided_mlp=use_skeleton_guided_mlp,
                                                   use_parallel_gcn_mlp=use_parallel_gcn_mlp)
                self.graph_temporal = AGFormerBlock(dim, mlp_ratio, act_layer, attn_drop, drop, drop_path, num_heads,
                                                    qkv_bias,
                                                    qk_scale, use_layer_scale, layer_scale_init_value,
                                                    mode='temporal', mixer_type="ms-tcn" if use_tcn else 'graph',
                                                    use_temporal_similarity=use_temporal_similarity,
                                                    temporal_connection_len=temporal_connection_len,
                                                    neighbour_num=neighbour_num,
                                                    n_frames=n_frames,
                                                    use_skeleton_guided_mlp=use_skeleton_guided_mlp,
                                                    use_parallel_gcn_mlp=use_parallel_gcn_mlp)

        # 融合层（只在双分支模式下需要）
        if not attention_branch_only and not graph_branch_only:
            self.use_adaptive_fusion = use_adaptive_fusion
            self.use_skeleton_guided_fusion = use_skeleton_guided_fusion
            if self.use_skeleton_guided_fusion:
                print("Using skeleton-guided bias-augmented fusion")
                self.fusion = SkeletonGuidedFusion(dim)
            elif self.use_adaptive_fusion:
                self.fusion = nn.Linear(dim * 2, 2)
                self._init_fusion()

    def _init_fusion(self):
        self.fusion.weight.data.fill_(0)
        self.fusion.bias.data.fill_(0.5)

    def forward(self, x, temporal_pos_embed=None):
        """
        x: tensor with shape [B, T, J, C]
        """
        # 单分支模式：只使用Attention分支
        if self.attention_branch_only:
            x_input_attn = x
            if temporal_pos_embed is not None:
                x_input_attn = x + temporal_pos_embed
            x = self.att_temporal(self.att_spatial(x_input_attn))
            return x
        
        # 单分支模式：只使用Graph分支
        if self.graph_branch_only:
            x = self.graph_temporal(self.graph_spatial(x))
            return x
        
        # 双分支模式（原有逻辑）
        if self.hierarchical:
            B, T, J, C = x.shape
            x_attn_orig, x_graph_orig = x[..., :C // 2], x[..., C // 2:]

            x_attn = x_attn_orig
            if temporal_pos_embed is not None:
                # Split the embedding and add it only to the attention branch
                x_attn = x_attn + temporal_pos_embed[..., :C // 2]

            x_attn = self.att_temporal(self.att_spatial(x_attn))
            x_graph = self.graph_temporal(self.graph_spatial(x_graph_orig + x_attn))
        else:
            x_attn_input = x
            if temporal_pos_embed is not None:
                x_attn_input = x + temporal_pos_embed
            x_attn = self.att_temporal(self.att_spatial(x_attn_input))
            x_graph = self.graph_temporal(self.graph_spatial(x))

        if self.hierarchical:
            x = torch.cat((x_attn, x_graph), dim=-1)
        elif self.use_skeleton_guided_fusion:
            x = self.fusion(x_attn, x_graph)
        elif self.use_adaptive_fusion:
            alpha = torch.cat((x_attn, x_graph), dim=-1)
            alpha = self.fusion(alpha)
            alpha = alpha.softmax(dim=-1)
            x = x_attn * alpha[..., 0:1] + x_graph * alpha[..., 1:2]
        else:
            x = (x_attn + x_graph) * 0.5

        return x


def create_layers(dim, n_layers, mlp_ratio=4., act_layer=nn.GELU, attn_drop=0., drop_rate=0., drop_path_rate=0.,
                  num_heads=8, use_layer_scale=True, qkv_bias=False, qkv_scale=None, layer_scale_init_value=1e-5,
                  use_adaptive_fusion=True, hierarchical=False, use_temporal_similarity=True,
                  temporal_connection_len=1, use_tcn=False, graph_only=False, neighbour_num=4, n_frames=243,
                  use_hierarchical_attn=True, use_skeleton_guided_mlp=False, use_skeleton_guided_fusion=False,
                  attention_branch_only=False, graph_branch_only=False, use_parallel_gcn_mlp=False):
    """
    generates MotionAGFormer layers
    """
    layers = []
    for _ in range(n_layers):
        layers.append(MotionAGFormerBlock(dim=dim,
                                          mlp_ratio=mlp_ratio,
                                          act_layer=act_layer,
                                          attn_drop=attn_drop,
                                          drop=drop_rate,
                                          drop_path=drop_path_rate,
                                          num_heads=num_heads,
                                          use_layer_scale=use_layer_scale,
                                          layer_scale_init_value=layer_scale_init_value,
                                          qkv_bias=qkv_bias,
                                          qk_scale=qkv_scale,
                                          use_adaptive_fusion=use_adaptive_fusion,
                                          hierarchical=hierarchical,
                                          use_temporal_similarity=use_temporal_similarity,
                                          temporal_connection_len=temporal_connection_len,
                                          use_tcn=use_tcn,
                                          graph_only=graph_only,
                                          neighbour_num=neighbour_num,
                                          n_frames=n_frames,
                                          use_hierarchical_attn=use_hierarchical_attn,
                                          use_skeleton_guided_mlp=use_skeleton_guided_mlp,
                                          use_skeleton_guided_fusion=use_skeleton_guided_fusion,
                                          attention_branch_only=attention_branch_only,
                                          graph_branch_only=graph_branch_only,
                                          use_parallel_gcn_mlp=use_parallel_gcn_mlp))
    layers = nn.Sequential(*layers)

    return layers


class MotionAGFormer(nn.Module):
    """
    MotionAGFormer, the main class of our model.
    """

    def __init__(self, n_layers, dim_in, dim_feat, dim_rep=512, dim_out=3, mlp_ratio=4, act_layer=nn.GELU, attn_drop=0.,
                 drop=0., drop_path=0., use_layer_scale=True, layer_scale_init_value=1e-5, use_adaptive_fusion=False,
                 num_heads=4, qkv_bias=False, qkv_scale=None, hierarchical=False, num_joints=17,
                 use_temporal_similarity=True, temporal_connection_len=1, use_tcn=False, graph_only=False,
                 neighbour_num=2, n_frames=243, use_hierarchical_attn=False, use_skeleton_guided_mlp=True,
                 use_skeleton_guided_fusion=True, use_skeleton_aware_pos_embed=False, use_temporal_pos_embed=False,
                 attention_branch_only=False, graph_branch_only=False, use_parallel_gcn_mlp=False):
        """
        :param n_layers: Number of layers.
        :param dim_in: Input dimension.
        :param dim_feat: Feature dimension.
        :param dim_rep: Motion representation dimension
        :param dim_out: output dimension. For 3D pose lifting it is set to 3
        :param mlp_ratio: MLP ratio.
        :param act_layer: Activation layer.
        :param drop: Dropout rate.
        :param drop_path: Stochastic drop probability.
        :param use_layer_scale: Whether to use layer scaling or not.
        :param layer_scale_init_value: Layer scale init value in case of using layer scaling.
        :param use_adaptive_fusion: Whether to use adaptive fusion or not.
        :param num_heads: Number of attention heads in attention branch
        :param qkv_bias: Whether to include bias in the linear layers that create query, key, and value or not.
        :param qkv_scale: scale factor to multiply after outer product of query and key. If None, it's set to
                          1 / sqrt(dim_feature // num_heads)
        :param hierarchical: Whether to use hierarchical structure or not.
        :param num_joints: Number of joints.
        :param use_temporal_similarity: If true, for temporal GCN uses top-k similarity between nodes
        :param temporal_connection_len: Connects joint to itself within next `temporal_connection_len` frames
        :param use_tcn: If true, uses MS-TCN for temporal part of the graph branch.
        :param graph_only: Uses GCN instead of GraphFormer in the graph branch.
        :param neighbour_num: Number of neighbors for temporal GCN similarity.
        :param n_frames: Number of frames. Default is 243
        :param use_hierarchical_attn: If true, uses hierarchical attention that processes local limbs first
        :param use_skeleton_guided_mlp: If true, uses skeleton-guided MLP that assigns different computation resources
                                       based on joint types
        :param use_skeleton_guided_fusion: If true, uses skeleton-guided adaptive fusion
        :param use_skeleton_aware_pos_embed: If true, uses skeleton topology-aware position encoding instead of 
                                            simple learnable position embedding
        :param use_temporal_pos_embed: If true, adds a learnable temporal position embedding
        :param attention_branch_only: If true, only uses the Transformer attention branch (no graph branch)
        :param graph_branch_only: If true, only uses the graph convolutional branch (no attention branch)
        :param use_parallel_gcn_mlp: If true, uses the parallel GCN-MLP block for the graph branch.
        """
        super().__init__()
        
        # 检查分支互斥性
        if attention_branch_only and graph_branch_only:
            raise ValueError("不能同时启用attention_branch_only和graph_branch_only")
        
        # 打印使用的架构
        if attention_branch_only:
            print("Using transformer attention branch only")
        elif graph_branch_only:
            print("Using graph branch only")
        else:
            print("Using dual-stream architecture (attention + graph)")

        self.joints_embed = nn.Linear(dim_in, dim_feat)
        
        # 位置编码：可选择使用骨架拓扑感知或传统可学习编码
        self.use_skeleton_aware_pos_embed = use_skeleton_aware_pos_embed
        if use_skeleton_aware_pos_embed:
            print("Using skeleton-aware position encoding")
            self.skeleton_pos_encoder = SkeletonAwarePositionEncoding(num_joints, dim_feat)
        else:
            # 传统的可学习位置编码
            self.pos_embed = nn.Parameter(torch.zeros(1, num_joints, dim_feat))
            # 改进初始化：使用小的随机值而非全零
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        # 时间位置编码
        self.use_temporal_pos_embed = use_temporal_pos_embed
        if use_temporal_pos_embed:
            print("Using temporal position encoding")
            self.temporal_pos_embed = nn.Parameter(torch.zeros(1, n_frames, 1, dim_feat))
            nn.init.trunc_normal_(self.temporal_pos_embed, std=0.02)
        
        self.norm = nn.LayerNorm(dim_feat)

        self.layers = create_layers(dim=dim_feat,
                                    n_layers=n_layers,
                                    mlp_ratio=mlp_ratio,
                                    act_layer=act_layer,
                                    attn_drop=attn_drop,
                                    drop_rate=drop,
                                    drop_path_rate=drop_path,
                                    num_heads=num_heads,
                                    use_layer_scale=use_layer_scale,
                                    qkv_bias=qkv_bias,
                                    qkv_scale=qkv_scale,
                                    layer_scale_init_value=layer_scale_init_value,
                                    use_adaptive_fusion=use_adaptive_fusion,
                                    hierarchical=hierarchical,
                                    use_temporal_similarity=use_temporal_similarity,
                                    temporal_connection_len=temporal_connection_len,
                                    use_tcn=use_tcn,
                                    graph_only=graph_only,
                                    neighbour_num=neighbour_num,
                                    n_frames=n_frames,
                                    use_hierarchical_attn=use_hierarchical_attn,
                                    use_skeleton_guided_mlp=use_skeleton_guided_mlp,
                                    use_skeleton_guided_fusion=use_skeleton_guided_fusion,
                                    attention_branch_only=attention_branch_only,
                                    graph_branch_only=graph_branch_only,
                                    use_parallel_gcn_mlp=use_parallel_gcn_mlp)

        self.rep_logit = nn.Sequential(OrderedDict([
            ('fc', nn.Linear(dim_feat, dim_rep)),
            ('act', nn.Tanh())
        ]))

        self.head = nn.Linear(dim_rep, dim_out)

    def forward(self, x, return_rep=False):
        """
        :param x: tensor with shape [B, T, J, C] (T=243, J=17, C=3)
        :param return_rep: Returns motion representation feature volume (In case of using this as backbone)
        """
        x = self.joints_embed(x)
        
        # 应用空间位置编码
        if self.use_skeleton_aware_pos_embed:
            # 骨架拓扑感知的位置编码（动态生成）
            pos_embed = self.skeleton_pos_encoder()
            x = x + pos_embed
        else:
            # 传统的可学习位置编码
            x = x + self.pos_embed

        # 应用时间位置编码（仅在第一个Block的Transformer分支上）
        temporal_embed_to_add = self.temporal_pos_embed if self.use_temporal_pos_embed else None
        for i, layer in enumerate(self.layers):
            current_embed = temporal_embed_to_add if i == 0 else None
            x = layer(x, temporal_pos_embed=current_embed)

        x = self.norm(x)
        x = self.rep_logit(x)
        if return_rep:
            return x

        x = self.head(x)

        return x


def _test():
    from thop import profile
    import time

    b, c, t, j = 1, 3, 27, 17
    random_x = torch.randn((b, t, j, c)).to('cuda')

    model = MotionAGFormer(n_layers=12, dim_in=3, dim_feat=64, mlp_ratio=4, hierarchical=False,
                        use_tcn=False, graph_only=False, n_frames=t, neighbour_num=2, num_heads=8, use_skeleton_guided_mlp=True,
                        use_skeleton_guided_fusion=False,use_adaptive_fusion=False, graph_branch_only=False, attention_branch_only=False).to('cuda')
    model.eval()

    model_params = 0
    for parameter in model.parameters():
        model_params = model_params + parameter.numel()
    macs, params = profile(model, inputs=(random_x, ))
    print(f"Model parameter #: {params:,}")
    print(f"Model MACs #: {macs:,}")
    print(f"Model MACs/frame #: {macs / t:,.0f}")

    # --- FPS Test ---
    print("\n--- FPS Test ---")
    warmup_iter = 10
    test_iter = 100
    
    # Warm-up
    print(f"Warming up for {warmup_iter} iterations...")
    with torch.no_grad():
        for _ in range(warmup_iter):
            _ = model(random_x)

    # Measurement
    print(f"Running for {test_iter} iterations...")
    torch.cuda.synchronize()  # Wait for all previous GPU work to finish
    t_start = time.time()

    with torch.no_grad():
        for _ in range(test_iter):
            _ = model(random_x)
            
    torch.cuda.synchronize()  # Wait for the test loop to finish
    t_end = time.time()

    total_time = t_end - t_start
    avg_latency = total_time / test_iter * 1000  # in ms
    fps = test_iter / total_time
    fps_frames = fps * t

    print(f"Total time for {test_iter} iterations: {total_time:.4f} seconds")
    print(f"Average latency: {avg_latency:.2f} ms")
    print(f"FPS (sequences/s): {fps:.2f}")
    print(f"FPS (frames/s): {fps_frames:.2f}")


if __name__ == '__main__':
    _test()

