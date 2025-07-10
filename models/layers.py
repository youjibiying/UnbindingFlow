import torch
import torch.nn as nn
from einops import rearrange, einsum
from torch_scatter import scatter,scatter_softmax
import torch.nn.functional as F
import math


# eps = 0
eps = 1e-8
# use 1e-8 for uncond md17


def merge_time_dim(x):
    return rearrange(x, 'm d t -> (m t) d')


def separate_time_dim(x, t):
    return rearrange(x, '(m t) d -> m d t', t=t)


def get_timestep_embedding(timesteps, embedding_dim, max_positions=10000):
    half_dim = embedding_dim // 2
    # magic number 10000 is from transformers
    emb = math.log(max_positions) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if embedding_dim % 2 == 1:  # zero pad
        emb = F.pad(emb, (0, 1), mode='constant')
    return emb



class GraphWeightedMean(nn.Module):
    # graph_mean = GraphWeightedMean(in_features=3)
    # batch = data['ligand'].batch  # [112]
    # mean_coords = graph_mean(his_lig_node_pos, batch)  # [4, 3]
    def __init__(self, in_features=3):
        super().__init__()
        
        self.weight_net = nn.Sequential(
        nn.Linear(in_features, 32),
        nn.ReLU(),
        nn.Linear(32, 1)
)
        
    def forward(self, pos, batch):
        """
        Args:
            pos: [N, 3] 
            batch: [N] 
        Returns:
            [B, 3] 
        """
        
        weights = scatter_softmax(self.weight_net(pos).squeeze(), batch).unsqueeze(-1)
        
        batch_size = batch.max() + 1
        weighted_pos = scatter(weights * pos, batch, dim=0, 
                             dim_size=batch_size, reduce='sum')
        
        return weighted_pos

class KoffHeader(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout=0.0, n_layers=2,final_activate="ELU"):
        super().__init__()
        # self.koff_layers = nn.ModuleList()
        # for i in range(n_layers):
        #     self.koff_layers.append(nn.Sequential(nn.Linear(input_dim, hidden_dim),nn.Dropout(dropout), nn.ReLU()))
        #     input_dim = hidden_dim
        if n_layers==2:
            self.koff_final_layer = nn.Sequential(nn.Linear(input_dim, hidden_dim),nn.Dropout(dropout), nn.ReLU(), nn.Linear(hidden_dim, 1))
        elif n_layers==1:
            self.koff_final_layer = nn.Sequential(nn.Dropout(dropout),nn.Linear(input_dim, 1))
            # self.koff_final_layer = nn.Sequential(nn.Dropout(dropout),nn.Linear(input_dim, 1), nn.ELU(alpha=3.0))
        self.final_activate = final_activate

    def forward(self, x):
        x = self.koff_final_layer(x)
        if self.final_activate.upper()=="ELU":
            x = F.elu(x,alpha=3.0)
        else:
            x = torch.clamp(x,min=-5.0, max=15.0)
        return x

class TrajectoryGRU(nn.Module):
    """GRU layer for processing ligand geometric center trajectories"""
    def __init__(self, input_dim=3, hidden_dim=128, num_layers=2):
        """
        Args:
            input_dim: Dimension of trajectory coordinates (default: 3 for 3D)
            hidden_dim: Hidden state dimension
            num_layers: Number of GRU layers
        """
        super().__init__()
        # Initialize GRU with specified parameters
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False
        )
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
    def forward(self, trajectory):
        """
        Process geometric center trajectory
        
        Args:
            trajectory: Input trajectory tensor [BN, 3, T]
            
        Returns:
            Trajectory embedding tensor [BN, hidden_dim]
        """
        # Permute dimensions for GRU input [BN, T, 3]
        x = trajectory.permute(0, 2, 1)
        
        # Initialize hidden state with zeros
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        
        # Forward pass through GRU [BN, T, hidden_dim]
        out, _ = self.gru(x, h0)
        
        # Extract last timestep hidden state as embedding
        return out[:, -1, :]

class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, n_layer, act_fn, last_act=False):
        super().__init__()
        assert n_layer >= 2
        actions = nn.ModuleList()
        actions.append(nn.Linear(in_dim, hidden_dim))
        actions.append(act_fn)
        for i in range(n_layer - 2):
            actions.append(nn.Linear(hidden_dim, hidden_dim))
            actions.append(act_fn)
        actions.append(nn.Linear(hidden_dim, out_dim))
        if last_act:
            actions.append(act_fn)
        self.actions = nn.Sequential(*actions)

    def forward(self, x):
        x = self.actions(x)
        return x


class ESLayer(nn.Module):
    def __init__(self, node_dim, edge_dim, hidden_dim, act_fn, normalize=True, pre_norm=False):
        super().__init__()
        self.edge_mlp = MLP(in_dim=node_dim * 2 + 1 + edge_dim, hidden_dim=hidden_dim, out_dim=hidden_dim,
                            n_layer=2, act_fn=act_fn, last_act=True)
        self.coord_mlp = MLP(in_dim=hidden_dim, hidden_dim=hidden_dim, out_dim=1,
                             n_layer=2, act_fn=act_fn)
        self.node_mlp = MLP(in_dim=node_dim + hidden_dim, hidden_dim=hidden_dim, out_dim=node_dim,
                            n_layer=2, act_fn=act_fn)

        self.normalize = normalize
        self.pre_norm = pre_norm

    def forward(self, x, h, edge_index, edge_attr, batch, **model_kwargs):
        """
        :param x: shape [BN, 3, T]
        :param h: shape [BN, Hh, T]
        :param edge_index: [2, BM]
        :param edge_attr: [BM, He, T]
        :param batch: [BN]
        :return:
        """

        row, col = edge_index[0], edge_index[1]
        T = x.size(-1)

        x_ij = x[row] - x[col]  # [BM, 3, T]
        breakpoint()
        if self.pre_norm:
            x_ij_norm2 = torch.norm(x_ij, dim=1, keepdim=True)
        else:
            x_ij_norm2 = (x_ij ** 2).sum(dim=1, keepdim=True)  # [BM, 1, T]
        if edge_attr is not None:
            m_ij = torch.cat((h[row], h[col], x_ij_norm2, edge_attr), dim=1)  # [BM, Hh+Hh+1+He, T]
        else:
            m_ij = torch.cat((h[row], h[col], x_ij_norm2), dim=1)  # [BM, Hh+Hh+1+He, T]
        m_ij = self.edge_mlp(merge_time_dim(m_ij))  # [BM*T, H]
        m_i = scatter(separate_time_dim(m_ij, T), row, dim=0, dim_size=x.size(0), reduce='sum')  # [BN, H, T]
        h = torch.cat((merge_time_dim(h), merge_time_dim(m_i)), dim=-1)  # [BN*T, Hh+H]
        h = separate_time_dim(self.node_mlp(h), t=T)  # [BN, Hh, T]
        coord_m_ij = self.coord_mlp(m_ij)  # [BM*T, 1]
        if self.normalize and not self.pre_norm:
            coord_m_ij = coord_m_ij / ((merge_time_dim(x_ij_norm2) + eps).sqrt() + 1)
        x = x + scatter(separate_time_dim(coord_m_ij, t=T) * x_ij, row, dim=0, dim_size=x.size(0), reduce='mean')

        return x, h


class ETLayer(nn.Module):
    def __init__(self, node_dim, hidden_dim, act_fn, time_emb_dim, tau=10):
        super().__init__()

        assert node_dim == hidden_dim
        
        self.q_mlp = MLP(in_dim=node_dim, hidden_dim=hidden_dim, out_dim=hidden_dim, n_layer=2, act_fn=act_fn)
        self.k_mlp = MLP(in_dim=node_dim, hidden_dim=hidden_dim, out_dim=hidden_dim, n_layer=2, act_fn=act_fn)
        self.v_mlp = MLP(in_dim=node_dim, hidden_dim=hidden_dim, out_dim=node_dim, n_layer=2, act_fn=act_fn)
        self.x_mlp = MLP(in_dim=node_dim, hidden_dim=hidden_dim, out_dim=1, n_layer=2, act_fn=act_fn)

        self.time_emb = nn.Linear(time_emb_dim, hidden_dim)
        self.time_emb_dim = time_emb_dim

    def forward_full_attn(self, h, x=None):
        """
        :param x: shape [BN, 3, T]
        :param h: shape [BN, Hh, T]
        :return:
                :param x: shape [BN, 3, T]
        :param h: shape [BN, Hh, T]
        """

        T = x.size(-1)

        time_index = torch.arange(T).to(x)  # [T]
        rel_time_index = (time_index.unsqueeze(-1) - time_index.unsqueeze(-2))*self.tau  # [T, S]
        rel_time_emb = get_timestep_embedding(rel_time_index.view(-1), embedding_dim=self.time_emb_dim)  # [T*S, Ht]
        rel_time_emb = self.time_emb(rel_time_emb).view(T, T, -1)  # [T*S, H]
        rel_time_emb = rel_time_emb.permute(2, 0, 1).unsqueeze(0).repeat(x.size(0), 1, 1, 1)  # [BN, H, T, S]
        # breakpoint()
        q = self.q_mlp(merge_time_dim(h))  # [BN*T, H]
        k = self.k_mlp(merge_time_dim(h))  # [BN*T, H]
        v = self.v_mlp(merge_time_dim(h))  # [BN*T, Hh]
        v_x = self.x_mlp(v)  # [BN*T, 1]
        v_x_s = separate_time_dim(v_x, t=T)  # [BN, 1, S]
        qt = separate_time_dim(q, t=T).transpose(-1, -2)  # [BN, H, T] -> [BN, T, H]
        ks = separate_time_dim(k, t=T)  # [BN, H, S]
        k_ts = ks.unsqueeze(-2).repeat(1, 1, T, 1) + rel_time_emb  # [BN, H, T, S]
        vs = separate_time_dim(v, t=T)  # [BN, Hh, S]
        v_ts = vs.unsqueeze(-2).repeat(1, 1, T, 1) + rel_time_emb  # [BN, H, T, S]
        alpha_ts = F.softmax(einsum(qt, k_ts, 'n t h, n h t s-> n t s'), dim=-1)  # [BN, T, S]
        h = h + einsum(alpha_ts, v_ts, 'n t s, n h t s-> n h t')  # [BN, BH, T]
        x_ts = x.unsqueeze(-1) - x.unsqueeze(-2)  # [BN, 3, T, S]
        alpha_x_ts = alpha_ts.unsqueeze(1) * x_ts  # [BN, 3, T, S]
        x = x + (alpha_x_ts * v_x_s.unsqueeze(-2)).sum(dim=-1)  # [BN, 3, T]
        return h,x
    
    def forward(self, h, history_mask=None, x=None, tau=10):
        """
        :param x: shape [BN, 3, T]
        :param h: shape [BN, Hh, T]
        :param history_mask [BN, T]
        :return:
            x: shape [BN, 3, -1]
            h: shape [BN, Hh, -1]
        """

        T = h.size(-1)
        

        # 只计算最后一个时刻的时间嵌入
        time_index = torch.arange(T).to(h)  # [T]
        rel_time_index = (time_index[-1] - time_index)*tau[0]  # [S]
        rel_time_emb = get_timestep_embedding(rel_time_index, embedding_dim=self.time_emb_dim)  # [S, Ht]
        rel_time_emb = self.time_emb(rel_time_emb).unsqueeze(0).repeat(h.size(0), 1, 1)  # [BN, S, H]
        rel_time_emb = rel_time_emb.permute(0, 2, 1)  # 修正维度 [BN, H, S]

        # 只计算最后一个时刻的query
        q = self.q_mlp(h[:, :, -1])  # [BN, H]
        k = self.k_mlp(merge_time_dim(h))  # [BN*T, H]
        v = self.v_mlp(merge_time_dim(h))  # [BN*T, Hh]
        v_x = self.x_mlp(v)  # [BN*T, 1]
        v_x_s = separate_time_dim(v_x, t=T)  # [BN, 1, S]
        qt = q.unsqueeze(1)  # [BN, 1, H]
        ks = separate_time_dim(k, t=T)  # [BN, H, S]
        # breakpoint()
        k_ts = ks + rel_time_emb  # [BN, H, S]
        vs = separate_time_dim(v, t=T) #  [BN, H, S]
        v_ts = vs + rel_time_emb  # [BN, H, S]
  
        similarity = einsum(qt, k_ts, 'n t h, n h s-> n t s')
        if history_mask is not None:
            mask = history_mask.unsqueeze(1)  # [BN, 1, S]
            similarity = similarity.masked_fill(~mask, -torch.inf) 
        alpha_Ts = F.softmax(similarity, dim=-1)  # [BN, 1, S] qt.bmm(k_ts)
        # TODO add mask
        # h = h[:,:,-1] + einsum(alpha_Ts, v_ts, 'n t s, n h s-> n h t').squeeze(-1)  # v_ts.bmm(alpha_Ts.permute(0,2,1)) [BN, BH, 1]
        h = einsum(alpha_Ts, v_ts, 'n t s, n h s-> n h t').squeeze(-1)  # v_ts.bmm(alpha_Ts.permute(0,2,1)) [BN, BH, 1]

        if x is None:
            return h
        x_Ts = x[:, :, -1:] - x  # [BN, 3, 1, S]
        alpha_x_Ts = alpha_Ts * x_Ts  # [BN, 3, 1, S]
        x_update = (alpha_x_Ts * v_x_s).sum(dim=-1)  # [BN, 3, 1]
        x = x[:,:,-1] + x_update
        return h,x

if __name__ == '__main__':
    import numpy as np
    from scipy.linalg import qr

    def rand_rot_trans():
        Q = np.random.randn(3, 3)
        Q = qr(Q)[0]
        Q = Q / np.linalg.det(Q)
        Q = torch.from_numpy(np.array(Q)).float()
        return Q

    BN = 5
    B = 2
    Hh = 32
    He = 2
    H = 32
    T = 10
    eslayer = ESLayer(node_dim=Hh, edge_dim=He, hidden_dim=H, act_fn=nn.SiLU())
    etlayer = ETLayer(node_dim=Hh, hidden_dim=H, act_fn=nn.SiLU(), time_emb_dim=32)
    batch = torch.from_numpy(np.array([0, 0, 0, 1, 1])).long()
    row = [0, 0, 1, 3]
    col = [1, 2, 2, 4]
    row = torch.from_numpy(np.array(row)).long()
    col = torch.from_numpy(np.array(col)).long()
    h = torch.rand(BN, Hh, T)
    x = torch.rand(BN, 3, T)
    edge_index = torch.stack((row, col), dim=0)  # [2, BM]
    BM = edge_index.size(-1)
    edge_attr = torch.rand(BM, He, T)
    
    _x, _h = eslayer(x, h, edge_index, edge_attr, batch) # x:[5,3,10], h:[5,32,10]; _x:[5,3,10], _h:[5,32,10]
    breakpoint()
    x1,h1 = etlayer(_x,_h)
    x2, h2 = etlayer.forward_full_attn(_x, _h) # 
    
    # Test rotation/translation equivariance
    R = rand_rot_trans()
    t = torch.rand(B, 3)[batch].unsqueeze(-1)

    x_R = (x.transpose(-1, -2) @ R).transpose(-1, -2) + t
    _x_R, _h_R = eslayer(x_R, h, edge_index, edge_attr, batch)
    _x_R, _h_R = etlayer(_x_R, _h_R)
    _R_x = (_x.transpose(-1, -2) @ R).transpose(-1, -2) + t
    print((_R_x - _x_R).abs().sum())
    print((_h - _h_R).abs().sum())


