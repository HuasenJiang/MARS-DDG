import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from mars_ddg.common_utils.protein.constants import BBHeavyAtom
from mars_ddg.common_utils.modules.geometry import global_to_local, construct_3d_basis, angstrom_to_nm

from mars_ddg.models.microenvironment import PerResidueEncoder, ResiduePairEncoder, GAMEncoder, MicroenvironmentDecoder

# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class MARSDDG(nn.Module):

    def __init__(self, args):
        super().__init__()

        self.args = args
        input_dim = args.node_feat_dim

        self.single_encoder = PerResidueEncoder(feat_dim=args.node_feat_dim, args=args)
        self.pair_encoder = ResiduePairEncoder(feat_dim=args.pair_feat_dim)
        self.attn_encoder = GAMEncoder(args.node_feat_dim, args.pair_feat_dim, args.num_layers, args)

        self.ddg_readout = nn.Sequential(nn.Linear(input_dim, args.node_feat_dim), 
                                         nn.ReLU(), 
                                         nn.Linear(args.node_feat_dim, args.node_feat_dim), 
                                         nn.ReLU(), 
                                         nn.Linear(args.node_feat_dim, 1)
                                         )
        self.single_fusion = nn.Sequential(nn.Linear(args.node_feat_dim, args.node_feat_dim), nn.ReLU(), nn.Linear(args.node_feat_dim, args.node_feat_dim))
        self.attn_weight = nn.Linear(3 * args.node_feat_dim, 3)

    def encode(self, batch, vae_model):
    
        h = self.single_encoder(batch)

        if vae_model is not None:
            e_list = vae_model.forward_encoder(batch)
            weight = self.attn_weight(torch.cat(e_list, dim=-1)).unsqueeze(dim=-2) # (N, L, 1, 3)
            e = (weight * torch.cat([e_list[0].unsqueeze(dim=-1), e_list[1].unsqueeze(dim=-1), e_list[2].unsqueeze(dim=-1)], dim=-1)).sum(dim=-1) # (N, L, F, 3) -> (N, L, F)

            intra_mask, inter_mask = self.attn_encoder.edge_construction(batch, cutoff=self.args.cutoff, K=self.args.knn)
            mask = intra_mask + inter_mask # (N, L, L)
            mask = (mask * batch['mut_flag'][:,None,:]).float().detach() # (N, L, L)
            
            eq = torch.einsum('ijk,ikn->ijn', mask, e) / (torch.sum(mask, dim=-1, keepdim=True) + 1e-6)
            h = self.single_fusion(h + eq)

        z = self.pair_encoder(batch)

        h = self.attn_encoder(batch, h, z)

        return h

    def forward(self, batch, vae_mode=None):

        batch_wt = {k: v for k, v in batch.items()}
        batch_mt = {k: v for k, v in batch.items()}
        batch_mt['aa'] = batch_mt['aa_mut']

        h_wt = self.encode(batch_wt, vae_mode)
        h_mt = self.encode(batch_mt, vae_mode)

        H_mt, H_wt = h_mt.max(dim=1)[0], h_wt.max(dim=1)[0]
        ddg_pred = self.ddg_readout(H_mt - H_wt).squeeze(-1)
        loss = F.mse_loss(ddg_pred, batch['ddG'])

        out_dict = {
            'ddG_pred': ddg_pred,
            'ddG_true': batch['ddG'],
        }

        return loss, out_dict

class SequenceDiscriminator(nn.Module):
    def __init__(self, input_dim,dropout_rate = 0.1):
        super(SequenceDiscriminator, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)
        self.dropput = nn.Dropout(dropout_rate)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropput(x)
        x = self.relu(self.fc2(x))
        return self.sigmoid(self.fc3(x))
#
# class Discriminator_2D(nn.Module):
#     def __init__(self, input_dim):
#         super(Discriminator_2D, self).__init__()
#         self.fc1 = nn.Linear(input_dim, 128)
#         self.fc2 = nn.Linear(128, 64)
#         self.fc3 = nn.Linear(64, 1)
#         self.relu = nn.ReLU()
#         self.sigmoid = nn.Sigmoid()
#     def forward(self, x):
#         x = self.relu(self.fc1(x))
#         x = self.relu(self.fc2(x))
#         return self.sigmoid(self.fc3(x))

# class Discriminator_1D(nn.Module):
#     def __init__(self, input_dim, hidden_dims=[256, 128, 64], dropout_rate=0.2):
#         super(Discriminator_1D, self).__init__()
#         layers = []
#         prev_dim = input_dim
#
#         # 动态构建隐藏层
#         for hidden_dim in hidden_dims:
#             layers.extend([
#                 nn.Linear(prev_dim, hidden_dim),
#                 nn.BatchNorm1d(hidden_dim),
#                 nn.LeakyReLU(0.2, inplace=True),
#                 nn.Dropout(dropout_rate)
#             ])
#             prev_dim = hidden_dim
#
#         # 输出层
#         layers.append(nn.Linear(prev_dim, 1))
#         layers.append(nn.Sigmoid())
#
#         self.model = nn.Sequential(*layers)
#
#     def forward(self, x):
#         return self.model(x)


class AngularDiscriminator(nn.Module):
    def __init__(self, input_dim, hidden_dims=[256, 128, 64], dropout_rate=0.2):
        super(AngularDiscriminator, self).__init__()
        layers = []
        prev_dim = input_dim

        # 动态构建隐藏层
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim

        # 输出层
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

# class Discriminator_3D(nn.Module):
#     def __init__(self, input_channels=1, hidden_dims=[64, 128, 256]):
#         super(Discriminator_3D, self).__init__()
#
#         # 调整后的卷积层序列 - 适应 [n, 4, 3] 输入
#         self.conv_layers = nn.Sequential(
#             # 输入: [batch, 4, 3] -> 视为4个原子，每个原子3个坐标
#             nn.Conv1d(input_channels, hidden_dims[0], kernel_size=3, padding=1),
#             nn.LeakyReLU(0.2),
#             nn.Dropout(0.3),
#
#             nn.Conv1d(hidden_dims[0], hidden_dims[1], kernel_size=3, padding=1),
#             nn.LeakyReLU(0.2),
#             nn.Dropout(0.3),
#
#             nn.Conv1d(hidden_dims[1], hidden_dims[2], kernel_size=3, padding=1),
#             nn.LeakyReLU(0.2),
#             nn.Dropout(0.3),
#         )
#
#         # 自适应池化 - 调整为1D池化
#         self.adaptive_pool = nn.AdaptiveAvgPool1d(16)
#
#         # 全连接决策层 - 调整输入维度
#         self.fc_layers = nn.Sequential(
#             nn.Linear(hidden_dims[2] * 16, 256),
#             nn.LeakyReLU(0.2),
#             nn.Dropout(0.4),
#
#             nn.Linear(256, 128),
#             nn.LeakyReLU(0.2),
#             nn.Dropout(0.4),
#
#             nn.Linear(128, 1),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         # x形状: [batch, 4, 3]
#         batch_size = x.shape[0]
#
#         # 重新调整维度: [batch, 4, 3] -> [batch, 1, 12]
#         # 将原子维度和坐标维度合并
#         x = x.reshape(batch_size, 1, -1)  # [batch, 1, 12]
#
#         # 通过1D卷积层处理序列特征
#         features = self.conv_layers(x)  # [batch, 256, 12]
#
#         # 自适应池化
#         pooled = self.adaptive_pool(features)  # [batch, 256, 16]
#
#         # 展平
#         flattened = pooled.view(batch_size, -1)
#
#         # 最终决策
#         decision = self.fc_layers(flattened)
#
#         return decision

class SpatialDiscriminator(nn.Module):
    def __init__(self, input_dim=3, num_points=4, hidden_dims=[128, 128, 256]):
        """
        简化版3D判别器：直接处理点云，无体素化
        Args:
            input_dim: 坐标维度（默认3，x/y/z）
            num_points: 每个样本的点数（如4个原子，输入[batch,4,3]）
            hidden_dims: 卷积/全连接层隐藏维度
        """
        super(SpatialDiscriminator, self).__init__()
        self.num_points = num_points
        self.input_dim = input_dim

        # 1D卷积层：捕捉点间空间关联（无需体素化，直接处理点序列）
        self.conv_layers = nn.Sequential(
            # 输入：[batch, input_dim, num_points]（通道数=坐标维度）
            nn.Conv1d(input_dim, hidden_dims[0], kernel_size=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            # nn.ReLU(),
            nn.Dropout(0.4),

            # nn.Conv1d(hidden_dims[0], hidden_dims[1], kernel_size=2, padding=1),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.1),

            # nn.Conv1d(hidden_dims[1], hidden_dims[2], kernel_size=2, padding=1),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.1),
        )

        # 全局池化：聚合所有点的特征（消除点数维度）
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        # 全连接决策层
        self.fc_layers = nn.Sequential(
            nn.Linear(hidden_dims[0], 128),  # 池化后维度=最后一层卷积输出通道数
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.1),

            nn.Linear(128, 64),
            nn.LeakyReLU(0.2, inplace=True),
            # nn.Dropout(0.1),

            nn.Linear(64, 1),
            nn.Sigmoid()  # 输出0-1判别概率（真实/伪造）
        )

    def forward(self, x):
        """
        前向传播：输入 [batch, num_points, 3]（点云）
        """
        # 调整维度：[batch, num_points, 3] -> [batch, 3, num_points]（适配1D卷积输入格式）
        x = x.transpose(1, 2)  # 交换点数维度和坐标维度

        # 1D卷积提取点间关联特征
        conv_features = self.conv_layers(x)  # [batch, 256, num_points]

        # 全局池化：聚合所有点的特征，得到全局表征
        global_features = self.global_pool(conv_features).squeeze(-1)  # [batch, 256]

        # 全连接决策
        decision = self.fc_layers(global_features)  # [batch, 1]

        return decision

# class Discriminator_3D(nn.Module):
#     def __init__(self):
#         super(Discriminator_3D, self).__init__()
#         # 此网络接受一个 4x4 的距离矩阵
#         self.conv_layers = nn.Sequential(
#             # 输入: [batch, 1, 4, 4] (将矩阵视为单通道图像)
#             nn.Conv2d(1, 8, kernel_size=3, padding=1),  # 输出: [batch, 8, 4, 4]
#             nn.LeakyReLU(0.2),
#             nn.Dropout2d(0.1),
#
#             nn.Conv2d(8, 16, kernel_size=3, padding=1),  # 输出: [batch, 16, 4, 4]
#             nn.LeakyReLU(0.2),
#             nn.Dropout2d(0.1),
#         )
#         self.fc = nn.Sequential(
#             nn.Linear(16 * 4 * 4, 32),
#             nn.LeakyReLU(0.2),
#             nn.Linear(32, 1),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         # x形状: [batch, 4, 3]
#         # 1. 计算批次中每个样本内部原子间的欧氏距离矩阵
#         dist_matrix = torch.cdist(x, x)  # -> [batch, 4, 4]
#         dist_matrix = dist_matrix.unsqueeze(1)  # -> [batch, 1, 4, 4] (增加通道维)
#
#         # 2. 通过微型卷积网络处理距离矩阵
#         features = self.conv_layers(dist_matrix)
#         features = features.view(features.size(0), -1)  # 展平
#         decision = self.fc(features)
#         return decision

# class Discriminator_3D(nn.Module):
#     def __init__(self, input_dim=4):  # 4个原子的模长
#         super(Discriminator_3D, self).__init__()
#
#         self.model = nn.Sequential(
#             # 处理一维的模长序列
#             nn.Linear(input_dim, 128),
#             nn.LeakyReLU(0.2, inplace=True),
#             # nn.Dropout(0.1),
#
#             nn.Linear(128, 64),
#             nn.LeakyReLU(0.2, inplace=True),
#             # nn.Dropout(0.1),
#
#             nn.Linear(64, 1),
#             nn.Sigmoid()
#         )
#
#     def forward(self, x):
#         # x形状: [batch, 4, 3]
#
#         # 1. 计算每个原子坐标的模长（L2范数）
#         norm_vector = torch.norm(x, dim=-1)  # -> [batch, 4]
#
#         # 2. 通过一个小型全连接网络处理
#         decision = self.model(norm_vector)
#         return decision
class MixedSemanticCodebook(nn.Module):

    def __init__(self, args):
        super().__init__()
        self.aatype= nn.Embedding(22, 22)
        self.projection = nn.Linear(22, 256)

        self.single_encoder = PerResidueEncoder(feat_dim=args.node_feat_dim, args=args)
        self.pair_encoder = ResiduePairEncoder(feat_dim=args.pair_feat_dim)
        self.attn_encoder = GAMEncoder(args.node_feat_dim, args.pair_feat_dim, args.num_layers, args, codebook_head=3)

        # self.vq_layer_type = VectorQuantizer(args.node_feat_dim, args.num_embeddings, args.commitment_cost)
        # self.vq_layer_angle = VectorQuantizer(args.node_feat_dim, args.num_embeddings, args.commitment_cost)
        # self.vq_layer_coord = VectorQuantizer(args.node_feat_dim, args.num_embeddings, args.commitment_cost)

        self.vq_layer = VectorQuantizer(
            embedding_dim=args.node_feat_dim,  # 码本维度为3倍节点特征（后续拆分为3部分）
            num_embeddings=args.num_embeddings,
            commitment_cost=args.commitment_cost
        )

        # self.proj_type = nn.Sequential(nn.Linear(3 * args.node_feat_dim, 2 * args.node_feat_dim),nn.ReLU(),nn.Linear(2 * args.node_feat_dim, args.node_feat_dim))
        # self.proj_angle = nn.Sequential(nn.Linear(3 * args.node_feat_dim, 2 * args.node_feat_dim),nn.ReLU(),nn.Linear(2 * args.node_feat_dim, args.node_feat_dim))
        # self.proj_coord = nn.Sequential(nn.Linear(3 * args.node_feat_dim, 2 * args.node_feat_dim),nn.ReLU(),nn.Linear(2 * args.node_feat_dim, args.node_feat_dim))


        self.proj_type = nn.Linear(args.node_feat_dim, args.node_feat_dim)
        self.proj_angle = nn.Linear(args.node_feat_dim, args.node_feat_dim)
        self.proj_coord = nn.Linear(args.node_feat_dim, args.node_feat_dim)

        # self.proj_type = nn.Sequential(nn.Linear(args.node_feat_dim, args.node_feat_dim),nn.ReLU(),nn.Dropout(0.1))
        # self.proj_angle = nn.Sequential(nn.Linear(args.node_feat_dim, args.node_feat_dim),nn.ReLU(),nn.Dropout(0.1))
        # self.proj_coord = nn.Sequential(nn.Linear(args.node_feat_dim, args.node_feat_dim),nn.ReLU(),nn.Dropout(0.1))


        self.pair_decoder = ResiduePairEncoder(feat_dim=args.pair_feat_dim)
        self.attn_decoder_type = GAMEncoder(args.node_feat_dim, args.pair_feat_dim, int(args.num_layers/2), args)
        self.attn_decoder_angle = GAMEncoder(args.node_feat_dim, args.pair_feat_dim, int(args.num_layers/2), args)
        self.attn_decoder_coord = MicroenvironmentDecoder(args.node_feat_dim, args.pair_feat_dim, int(args.num_layers/2), args)

        self.aa_type_decoder = nn.Sequential(nn.Linear(args.node_feat_dim, args.node_feat_dim), nn.ReLU(), nn.Linear(args.node_feat_dim, 22))
        self.aa_angle_decoder = nn.Sequential(nn.Linear(args.node_feat_dim, args.node_feat_dim), nn.ReLU(), nn.Linear(args.node_feat_dim, 7*13))

        self.args = args

    def encode(self, batch):
    
        h, gt_mask = self.single_encoder(batch, pretrain=True)
        z = self.pair_encoder(batch)

        h = self.attn_encoder(batch, h, z)
        
        return h, gt_mask
    
    def decode(self, batch, e_type, e_angle, e_coord):
    
        z = self.pair_decoder(batch)

        h_type = self.aa_type_decoder(self.attn_decoder_type(batch, e_type, z))
        h_angle = self.aa_angle_decoder(self.attn_decoder_angle(batch, e_angle, z))
        h_coord, mask_coord = self.attn_decoder_coord(batch, e_coord, z)
        
        return h_type, h_angle, h_coord, mask_coord

    # def forward(self, batch):
    #     batch_wt = {k: v for k, v in batch.items()}
    #     h_wt, gt_mask = self.encode(batch_wt)
    #
    #     e_type, e_q_loss_type = self.vq_layer_type(h_wt[:, :, :self.args.node_feat_dim], batch['mask_atoms'][:, :, 1])
    #     e_angle, e_q_loss_angle = self.vq_layer_angle(h_wt[:, :, self.args.node_feat_dim : 2*self.args.node_feat_dim], batch['mask_atoms'][:, :, 1])
    #     e_coord, e_q_loss_coord = self.vq_layer_coord(h_wt[:, :, 2*self.args.node_feat_dim:], batch['mask_atoms'][:, :, 1])
    #     e_q_loss = e_q_loss_type + e_q_loss_angle + e_q_loss_coord
    #
    #     h_type, h_angle, h_coord, mask_coord = self.decode(batch_wt, e_type, e_angle, e_coord)
    #
    #
    #     # three reconstruction losses
    #     s_recon_loss = F.cross_entropy(h_type.reshape(-1, 22), batch_wt['aa'].reshape(-1), reduction='none')
    #     s_recon_loss = torch.sum(s_recon_loss[gt_mask[1].reshape(-1)]) / gt_mask[1].sum()
    #
    #     h_recon_loss = F.mse_loss(h_angle[gt_mask[2]], gt_mask[0][gt_mask[2]], reduction='mean')
    #
    #
    #     x_recon_loss = F.smooth_l1_loss(h_coord[mask_coord], batch['pos_atoms'][:, :, :4][mask_coord], reduction='mean')
    #
    #     ture_type = self.aatype(copy.deepcopy(batch_wt['aa']))
    #     ture_angel = gt_mask[0][gt_mask[2]]
    #     ture_coord = batch['pos_atoms'][:, :, :4][mask_coord]
    #     return [e_type.detach(), e_angle.detach(), e_coord.detach()],[h_type.reshape(-1,22),h_angle[gt_mask[2]],h_coord[mask_coord]],[ture_type.reshape(-1,22),ture_angel,ture_coord], e_q_loss, s_recon_loss, h_recon_loss, x_recon_loss
    #
    def forward(self, batch):
        batch_wt = {k: v for k, v in batch.items()}
        h_wt, gt_mask = self.encode(batch_wt)

        # e_type, e_q_loss_type = self.vq_layer_type(h_wt[:, :, :self.args.node_feat_dim], batch['mask_atoms'][:, :, 1])
        # e_angle, e_q_loss_angle = self.vq_layer_angle(h_wt[:, :, self.args.node_feat_dim : 2*self.args.node_feat_dim], batch['mask_atoms'][:, :, 1])
        # e_coord, e_q_loss_coord = self.vq_layer_coord(h_wt[:, :, 2*self.args.node_feat_dim:], batch['mask_atoms'][:, :, 1])
        # e_q_loss = e_q_loss_type + e_q_loss_angle + e_q_loss_coord

        # 输入共享码本的特征：将原3部分特征拼接为整体（与码本维度匹配）
        # h_combined = torch.cat([
        #     h_wt[:, :, :self.args.node_feat_dim],
        #     h_wt[:, :, self.args.node_feat_dim:2*self.args.node_feat_dim],
        #     h_wt[:, :, 2*self.args.node_feat_dim:]
        # ], dim=-1)  # 形状：[N, L, 3*F]


        type_quantized = self.proj_type(h_wt[:, :, :self.args.node_feat_dim])
        angle_quantized = self.proj_angle(h_wt[:, :, self.args.node_feat_dim : 2*self.args.node_feat_dim])
        coord_quantized = self.proj_coord(h_wt[:, :, 2*self.args.node_feat_dim:])

        # 单个码本量化
        e_type, e_q_loss_type = self.vq_layer(type_quantized, batch['mask_atoms'][:, :, 1])
        e_angle, e_q_loss_angle = self.vq_layer(angle_quantized, batch['mask_atoms'][:, :, 1])
        e_coord, e_q_loss_coord = self.vq_layer(coord_quantized, batch['mask_atoms'][:, :, 1])
        e_q_loss = e_q_loss_type + e_q_loss_angle + e_q_loss_coord

        # 拆分量化后的特征为三种类型（或通过投影层）
        # 方式1：按维度拆分（简单直接，与原结构对齐）
        # e_type = e_quantized[:, :, :self.args.node_feat_dim]
        # e_angle = e_quantized[:, :, self.args.node_feat_dim:2*self.args.node_feat_dim]
        # e_coord = e_quantized[:, :, 2*self.args.node_feat_dim:]
        # 方式2：通过投影层（更灵活，可学习特征映射，推荐）
        # e_type = self.proj_type(e_quantized)
        # e_angle = self.proj_angle(e_quantized)
        # e_coord = self.proj_coord(e_quantized)
        h_type, h_angle, h_coord, mask_coord = self.decode(batch_wt, e_type, e_angle, e_coord)


        # three reconstruction losses
        s_recon_loss = F.cross_entropy(h_type.reshape(-1, 22), batch_wt['aa'].reshape(-1), reduction='none')
        s_recon_loss = torch.sum(s_recon_loss[gt_mask[1].reshape(-1)]) / gt_mask[1].sum()

        h_recon_loss = F.mse_loss(h_angle[gt_mask[2]], gt_mask[0][gt_mask[2]], reduction='mean')
        x_recon_loss = F.smooth_l1_loss(h_coord[mask_coord], batch['pos_atoms'][:, :, :4][mask_coord], reduction='mean')

        pos_atoms = batch['pos_atoms']
        R = construct_3d_basis(pos_atoms[:, :, BBHeavyAtom.CA], pos_atoms[:, :, BBHeavyAtom.C], pos_atoms[:, :, BBHeavyAtom.N])
        t = angstrom_to_nm(pos_atoms[:, :, BBHeavyAtom.CA])

        h_coord_local = global_to_local(R,t,h_coord)
        with torch.no_grad():
            ture_type = self.aatype(copy.deepcopy(batch_wt['aa']))
            ture_angel = gt_mask[0][gt_mask[2]]
            # ture_coord = batch['pos_atoms'][:, :, :4][mask_coord]
            ture_coord_local = global_to_local(R,t, batch['pos_atoms'])[:, :, :4][mask_coord]



        # return [e_type.detach(), e_angle.detach(), e_coord.detach()],[h_type.reshape(-1,22),h_angle[gt_mask[2]],h_coord[mask_coord]],[ture_type.reshape(-1,22),ture_angel,ture_coord], e_q_loss, s_recon_loss, h_recon_loss, x_recon_loss
        return [e_type.detach(), e_angle.detach(), e_coord.detach()],[h_type.reshape(-1,22),h_angle[gt_mask[2]],h_coord_local[mask_coord]],[ture_type.reshape(-1,22),ture_angel,ture_coord_local], e_q_loss, s_recon_loss, h_recon_loss, x_recon_loss

    def forward_encoder(self, batch):
        batch_wt = {k: v for k, v in batch.items()}

        h = self.single_encoder(batch_wt, pretrain=False)
        z = self.pair_encoder(batch_wt)
        h_wt = self.attn_encoder(batch_wt, h, z)

        # 拼接特征并量化
        # h_combined = torch.cat([
        #     h_wt[:, :, :self.args.node_feat_dim],
        #     h_wt[:, :, self.args.node_feat_dim:2*self.args.node_feat_dim],
        #     h_wt[:, :, 2*self.args.node_feat_dim:]
        # ], dim=-1)

        type_quantized = self.proj_type(h_wt[:, :, :self.args.node_feat_dim])
        angle_quantized = self.proj_angle(h_wt[:, :, self.args.node_feat_dim : 2*self.args.node_feat_dim])
        coord_quantized = self.proj_coord(h_wt[:, :, 2*self.args.node_feat_dim:])
        e_type, _ = self.vq_layer(type_quantized, batch['mask_atoms'][:, :, 1])
        e_angle, _ = self.vq_layer(angle_quantized, batch['mask_atoms'][:, :, 1])
        e_coord, _ = self.vq_layer(coord_quantized, batch['mask_atoms'][:, :, 1])
        # e_q_loss = e_q_loss_type + e_q_loss_angle + e_q_loss_coord
        # e_quantized, _ = self.vq_layer(h_wt, batch['mask_atoms'][:, :, 1])

        # 拆分或投影得到三种隐变量
        # e_type = e_quantized[:, :, :self.args.node_feat_dim]
        # e_angle = e_quantized[:, :, self.args.node_feat_dim:2*self.args.node_feat_dim]
        # e_coord = e_quantized[:, :, 2*self.args.node_feat_dim:]
        # 或使用投影层：
        # e_type = self.proj_type(e_quantized)
        # e_angle = self.proj_angle(e_quantized)
        # e_coord = self.proj_coord(e_quantized)

        return [e_type.detach(), e_angle.detach(), e_coord.detach()]


class MixedSemanticVectorQuantizer(nn.Module):
    """
    VQ-VAE layer: Input any tensor to be quantized. 
    Args:
        embedding_dim (int): the dimensionality of the tensors in the
        quantized space. Inputs to the modules must be in this format as well.
        num_embeddings (int): the number of vectors in the quantized space.
        commitment_cost (float): scalar which controls the weighting of the loss terms.
    """
    def __init__(self, embedding_dim, num_embeddings, commitment_cost):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        
        # initialize embeddings
        self.embeddings = nn.Embedding(self.num_embeddings, self.embedding_dim)
        
    def forward(self, x, mask):    
        x = F.normalize(x, p=2, dim=-1)
        encoding_indices = self.get_code_indices(x)
        # print(torch.unique(encoding_indices).size(0))
        quantized = self.quantize(encoding_indices)

        q_latent_loss = F.mse_loss(quantized[mask], x.detach()[mask])
        e_latent_loss = F.mse_loss(x[mask], quantized.detach()[mask])
        loss = q_latent_loss + self.commitment_cost * e_latent_loss

        # Straight Through Estimator
        quantized = x + (quantized - x).detach().contiguous()

        return quantized, loss
    
    def get_code_indices(self, x):

        distances = (
            torch.sum(x ** 2, dim=-1, keepdim=True) +
            torch.sum(F.normalize(self.embeddings.weight, p=2, dim=-1).unsqueeze(0) ** 2, dim=-1) -
            2. * torch.matmul(x, F.normalize(self.embeddings.weight.t(), p=2, dim=0).unsqueeze(0))
        )
        
        encoding_indices = torch.argmin(distances, dim=-1)
        
        return encoding_indices
    
    def quantize(self, encoding_indices):
        """Returns embedding tensor for a batch of indices."""
        N, L = encoding_indices.size()
        return F.normalize(self.embeddings(encoding_indices.reshape(-1)).reshape(N, L, self.embedding_dim), p=2, dim=-1)


DDG_RDE_Network = MARSDDG
Codebook = MixedSemanticCodebook
Discriminator_1D = SequenceDiscriminator
Discriminator_2D = AngularDiscriminator
Discriminator_3D = SpatialDiscriminator
VectorQuantizer = MixedSemanticVectorQuantizer
