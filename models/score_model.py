import math

from e3nn import o3
import torch
from torch import nn
from torch.nn import functional as F
from torch_cluster import radius, radius_graph
from torch_scatter import scatter, scatter_mean
import numpy as np
from e3nn.nn import BatchNorm

from utils import so3, torus
from datasets.process_mols import lig_feature_dims, rec_residue_feature_dims
from models.layers import ETLayer, GraphWeightedMean


class AtomEncoder(torch.nn.Module):

    def __init__(self, emb_dim, feature_dims, sigma_embed_dim, lm_embedding_type= None):
        # first element of feature_dims tuple is a list with the lenght of each categorical feature and the second is the number of scalar features
        super(AtomEncoder, self).__init__()
        self.atom_embedding_list = torch.nn.ModuleList()
        self.num_categorical_features = len(feature_dims[0])
        self.num_scalar_features = feature_dims[1] + sigma_embed_dim
        self.lm_embedding_type = lm_embedding_type
        for i, dim in enumerate(feature_dims[0]):
            emb = torch.nn.Embedding(dim, emb_dim)
            torch.nn.init.xavier_uniform_(emb.weight.data)
            self.atom_embedding_list.append(emb)

        if self.num_scalar_features > 0:
            self.linear = torch.nn.Linear(self.num_scalar_features, emb_dim)
        if self.lm_embedding_type is not None:
            if self.lm_embedding_type == 'esm':
                self.lm_embedding_dim = 1280
            else: raise ValueError('LM Embedding type was not correctly determined. LM embedding type: ', self.lm_embedding_type)
            self.lm_embedding_layer = torch.nn.Linear(self.lm_embedding_dim + emb_dim, emb_dim)

    def forward(self, x):
        x_embedding = 0
        if self.lm_embedding_type is not None:
            assert x.shape[1] == self.num_categorical_features + self.num_scalar_features + self.lm_embedding_dim
        else:
            assert x.shape[1] == self.num_categorical_features + self.num_scalar_features
        for i in range(self.num_categorical_features):
            x_embedding += self.atom_embedding_list[i](x[:, i].long())

        if self.num_scalar_features > 0:
            x_embedding += self.linear(x[:, self.num_categorical_features:self.num_categorical_features + self.num_scalar_features])
        if self.lm_embedding_type is not None:
            x_embedding = self.lm_embedding_layer(torch.cat([x_embedding, x[:, -self.lm_embedding_dim:]], axis=1))
        return x_embedding


class TensorProductConvLayer(torch.nn.Module):
    def __init__(self, in_irreps, sh_irreps, out_irreps, n_edge_features, residual=True, batch_norm=True, dropout=0.0,
                 hidden_features=None):
        super(TensorProductConvLayer, self).__init__()
        self.in_irreps = in_irreps
        self.out_irreps = out_irreps
        self.sh_irreps = sh_irreps
        self.residual = residual
        if hidden_features is None:
            hidden_features = n_edge_features

        self.tp = tp = o3.FullyConnectedTensorProduct(in_irreps, sh_irreps, out_irreps, shared_weights=False)

        self.fc = nn.Sequential(
            nn.Linear(n_edge_features, hidden_features),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_features, tp.weight_numel)
        )
        self.batch_norm = BatchNorm(out_irreps) if batch_norm else None

    def forward(self, node_attr, edge_index, edge_attr, edge_sh, out_nodes=None, reduce='mean'):

        edge_src, edge_dst = edge_index
        tp = self.tp(node_attr[edge_dst], edge_sh, self.fc(edge_attr))

        out_nodes = out_nodes or node_attr.shape[0]
        out = scatter(tp, edge_src, dim=0, dim_size=out_nodes, reduce=reduce)

        if self.residual:
            padded = F.pad(node_attr, (0, out.shape[-1] - node_attr.shape[-1]))
            out = out + padded
        if self.batch_norm:
            out = self.batch_norm(out)

        return out


class TensorProductScoreModel(torch.nn.Module):
    def __init__(self, t_to_sigma, device, timestep_emb_func, traj_timestep_emb_func, in_lig_edge_features=4, sigma_embed_dim=32, traj_time_embed_dim=64, sh_lmax=2,
                 ns=16, nv=4, num_conv_layers=2, lig_max_radius=5, rec_max_radius=15, c_alpha_max_neighbors=24, cross_max_distance=250,
                 center_max_distance=30, distance_embed_dim=32, cross_distance_embed_dim=32, no_torsion=False,
                 scale_by_sigma=True, use_second_order_repr=False, batch_norm=True,
                 dynamic_max_cross=False, dropout=0.0, lm_embedding_type=None, confidence_mode=False,
                 confidence_dropout=0, confidence_no_batchnorm=False, num_confidence_outputs=1,finetune=False,use_history_attn=False, use_history_env=False, direction_pred=False):
        super(TensorProductScoreModel, self).__init__()
        self.finetune = finetune
        
        self.t_to_sigma = t_to_sigma
        self.in_lig_edge_features = in_lig_edge_features
        self.sigma_embed_dim = sigma_embed_dim
        self.traj_time_embed_dim = traj_time_embed_dim
        # sigma_embed_dim = 0
        self.lig_max_radius = lig_max_radius
        self.rec_max_radius = rec_max_radius
        self.c_alpha_max_neighbors = c_alpha_max_neighbors
        self.cross_max_distance = cross_max_distance
        self.dynamic_max_cross = dynamic_max_cross
        self.center_max_distance = center_max_distance
        self.distance_embed_dim = distance_embed_dim
        self.cross_distance_embed_dim = cross_distance_embed_dim
        self.sh_irreps = o3.Irreps.spherical_harmonics(lmax=sh_lmax)
        self.ns, self.nv = ns, nv
        self.scale_by_sigma = scale_by_sigma
        self.device = device
        self.no_torsion = no_torsion
        self.timestep_emb_func = timestep_emb_func
        self.traj_timestep_emb_func = traj_timestep_emb_func
        self.confidence_mode = confidence_mode
        self.num_conv_layers = num_conv_layers

        
        self.use_history_attn = use_history_attn
        self.use_history_env = use_history_env
        self.direction_pred = direction_pred
        
        

        self.lig_node_embedding = AtomEncoder(emb_dim=ns, feature_dims=lig_feature_dims, sigma_embed_dim=sigma_embed_dim)
        self.lig_edge_embedding = nn.Sequential(nn.Linear(in_lig_edge_features + sigma_embed_dim + distance_embed_dim, ns),nn.ReLU(), nn.Dropout(dropout),nn.Linear(ns, ns))

        self.rec_node_embedding = AtomEncoder(emb_dim=ns, feature_dims=rec_residue_feature_dims, sigma_embed_dim=sigma_embed_dim, lm_embedding_type=lm_embedding_type)
        self.rec_edge_embedding = nn.Sequential(nn.Linear(sigma_embed_dim + distance_embed_dim, ns), nn.ReLU(), nn.Dropout(dropout),nn.Linear(ns, ns))

        self.cross_edge_embedding = nn.Sequential(nn.Linear(sigma_embed_dim + cross_distance_embed_dim, ns), nn.ReLU(), nn.Dropout(dropout),nn.Linear(ns, ns))

        self.lig_distance_expansion = GaussianSmearing(0.0, lig_max_radius, distance_embed_dim)
        self.rec_distance_expansion = GaussianSmearing(0.0, rec_max_radius, distance_embed_dim)
        self.cross_distance_expansion = GaussianSmearing(0.0, cross_max_distance, cross_distance_embed_dim)

        if use_second_order_repr:
            irrep_seq = [
                f'{ns}x0e',
                f'{ns}x0e + {nv}x1o + {nv}x2e',
                f'{ns}x0e + {nv}x1o + {nv}x2e + {nv}x1e + {nv}x2o',
                f'{ns}x0e + {nv}x1o + {nv}x2e + {nv}x1e + {nv}x2o + {ns}x0o'
            ]
        else:
            irrep_seq = [
                f'{ns}x0e',
                f'{ns}x0e + {nv}x1o',
                f'{ns}x0e + {nv}x1o + {nv}x1e',
                f'{ns}x0e + {nv}x1o + {nv}x1e + {ns}x0o'
            ]

        lig_conv_layers, rec_conv_layers, lig_to_rec_conv_layers, rec_to_lig_conv_layers = [], [], [], []
        his_lig_con_layers,his_atten_layers =[],[]
        his_rec_to_lig_con_layers,his_inter_atten_layers=[],[]
        for i in range(num_conv_layers):
            in_irreps = irrep_seq[min(i, len(irrep_seq) - 1)]
            out_irreps = irrep_seq[min(i + 1, len(irrep_seq) - 1)]
            parameters = {
                'in_irreps': in_irreps,
                'sh_irreps': self.sh_irreps,
                'out_irreps': out_irreps,
                'n_edge_features': 3 * ns,
                'hidden_features': 3 * ns,
                'residual': False,
                'batch_norm': batch_norm,
                'dropout': dropout
            }

            lig_layer = TensorProductConvLayer(**parameters)
            lig_conv_layers.append(lig_layer)
            lig_to_rec_layer = TensorProductConvLayer(**parameters)
            lig_to_rec_conv_layers.append(lig_to_rec_layer)
            if i == 0:
                his_lig_con_layers.append(TensorProductConvLayer(**parameters))
                parameters['in_irreps'] = parameters['in_irreps'] + ' + 2x1o'
        

            rec_layer = TensorProductConvLayer(**parameters)
            rec_conv_layers.append(rec_layer)
            rec_to_lig_layer = TensorProductConvLayer(**parameters)
            rec_to_lig_conv_layers.append(rec_to_lig_layer)
            if self.use_history_attn:
                if i==1:
                    his_dim = o3.Irreps(out_irreps).dim
                    his_atten_layers.append(
                            ETLayer(node_dim=his_dim, hidden_dim=his_dim, act_fn=nn.SiLU(), time_emb_dim=self.traj_time_embed_dim)
                        )
                    his_lig_con_layers.append(TensorProductConvLayer(**parameters))
                    
            if self.use_history_env and i==0:
                his_rec_to_lig_con_layers.append(TensorProductConvLayer(**parameters))
                his_inter_atten_layers.append(ETLayer(node_dim=o3.Irreps(out_irreps).dim, hidden_dim=o3.Irreps(out_irreps).dim, act_fn=nn.SiLU(), time_emb_dim=self.traj_time_embed_dim))

        

        self.lig_conv_layers = nn.ModuleList(lig_conv_layers)
        self.rec_conv_layers = nn.ModuleList(rec_conv_layers)
        self.lig_to_rec_conv_layers = nn.ModuleList(lig_to_rec_conv_layers)
        self.rec_to_lig_conv_layers = nn.ModuleList(rec_to_lig_conv_layers)
        if self.use_history_attn:
            self.his_lig_edge_embedding = nn.Sequential(nn.Linear(in_lig_edge_features + sigma_embed_dim + distance_embed_dim, ns),nn.ReLU(), nn.Dropout(dropout),nn.Linear(ns, ns))
            self.his_lig_con_layers = nn.ModuleList(his_lig_con_layers)
            self.his_atten_layers = nn.ModuleList(his_atten_layers)
            self.weight_readout = GraphWeightedMean(in_features=3)
            if self.direction_pred:
                # self.pred_direction_layer = nn.Sequential(nn.Linear(ns+3, ns),nn.Dropout(dropout), nn.ReLU(), nn.Linear(ns,3))
                self.pred_direction_weight_readout = GraphWeightedMean(in_features=3)
        if self.use_history_env:
            self.his_cross_edge_embedding = nn.Sequential(nn.Linear(sigma_embed_dim + cross_distance_embed_dim, ns), nn.ReLU(), nn.Dropout(dropout),nn.Linear(ns, ns))
            self.his_rec_to_lig_con_layers = nn.ModuleList(his_rec_to_lig_con_layers)
            self.his_inter_atten_layers = nn.ModuleList(his_inter_atten_layers)
            self.inter_weight_readout = GraphWeightedMean(in_features=3)
            #TODO: add RNN here

        if self.confidence_mode:
            self.confidence_predictor = nn.Sequential(
                nn.Linear(2*self.ns if num_conv_layers >= 3 else self.ns,ns),
                nn.BatchNorm1d(ns) if not confidence_no_batchnorm else nn.Identity(),
                nn.ReLU(),
                nn.Dropout(confidence_dropout),
                nn.Linear(ns, ns),
                nn.BatchNorm1d(ns) if not confidence_no_batchnorm else nn.Identity(),
                nn.ReLU(),
                nn.Dropout(confidence_dropout),
                nn.Linear(ns, num_confidence_outputs)
            )
        else:
            # center of mass translation and rotation components
            self.center_distance_expansion = GaussianSmearing(0.0, center_max_distance, distance_embed_dim)
            self.center_edge_embedding = nn.Sequential(
                nn.Linear(distance_embed_dim + sigma_embed_dim, ns),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(ns, ns)
            )

            self.final_conv = TensorProductConvLayer(
                in_irreps=self.lig_conv_layers[-1].out_irreps,
                sh_irreps=self.sh_irreps,
                out_irreps=f'{2*ns}x0e + 2x1o + 2x1e',
                n_edge_features=2 * ns,
                residual=False,
                dropout=dropout,
                batch_norm=False
            )

            self.lddt_final_layer = nn.Sequential(nn.Linear(ns, ns),nn.Dropout(dropout), nn.ReLU(), nn.Linear(ns, 1), nn.Sigmoid())
            self.affinity_final_layer = nn.Sequential(nn.Linear(ns, ns),nn.Dropout(dropout), nn.ReLU(), nn.Linear(ns, 1), nn.ELU(alpha=3.0))
            self.tr_final_layer = nn.Sequential(nn.Linear(1 + self.sigma_embed_dim + self.traj_time_embed_dim, ns),nn.Dropout(dropout), nn.ReLU(), nn.Linear(ns, 1))
            self.rot_final_layer = nn.Sequential(nn.Linear(1 + self.sigma_embed_dim + self.traj_time_embed_dim, ns),nn.Dropout(dropout), nn.ReLU(), nn.Linear(ns, 1))


            self.res_tr_final_layer = nn.Sequential(nn.Linear(1 + self.sigma_embed_dim, ns),nn.Dropout(dropout), nn.ReLU(), nn.Linear(ns, 1))
            self.res_rot_final_layer = nn.Sequential(nn.Linear(1 + self.sigma_embed_dim, ns),nn.Dropout(dropout), nn.ReLU(), nn.Linear(ns, 1))
            self.res_chi_final_layer = nn.Sequential(
                nn.Linear(2*ns, ns, bias=False),
                nn.Tanh(),
                nn.Dropout(dropout),
                nn.Linear(ns, 5, bias=False)
            )
            if not no_torsion:
                # torsion angles components
                self.final_edge_embedding = nn.Sequential(
                    nn.Linear(distance_embed_dim, ns),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(ns, ns)
                )
                self.final_tp_tor = o3.FullTensorProduct(self.sh_irreps, "2e")
                self.tor_bond_conv = TensorProductConvLayer(
                    in_irreps=self.lig_conv_layers[-1].out_irreps,
                    sh_irreps=self.final_tp_tor.irreps_out,
                    out_irreps=f'{ns}x0e + {ns}x0o',
                    n_edge_features=3 * ns,
                    residual=False,
                    dropout=dropout,
                    batch_norm=batch_norm
                )
                self.tor_final_layer = nn.Sequential(
                    nn.Linear(2*ns, ns, bias=False),
                    nn.Tanh(),
                    nn.Dropout(dropout),
                    nn.Linear(ns, 1, bias=False)
                )

    def forward(self, data, eps=1e-12):
        if not self.confidence_mode:
            tr_sigma, rot_sigma, tor_sigma, res_tr_sigma, res_rot_sigma, res_chi_sigma = self.t_to_sigma(*[data.complex_t[noise_type] for noise_type in ['tr', 'rot', 'tor', 'res_tr', 'res_rot', 'res_chi']])
        else:
            tr_sigma, rot_sigma, tor_sigma, res_tr_sigma, res_rot_sigma, res_chi_sigma = [data.complex_t[noise_type] for noise_type in ['tr', 'rot', 'tor', 'res_tr', 'res_rot', 'res_chi']]
        direction_pred = None
        # build ligand graph
        lig_node_attr, lig_edge_index, lig_edge_attr, lig_edge_sh = self.build_lig_conv_graph(data)
        
        lig_src, lig_dst = lig_edge_index
        # TODO add time series information
        lig_node_attr = self.lig_node_embedding(lig_node_attr)
        lig_edge_attr = self.lig_edge_embedding(lig_edge_attr)
        
        if self.use_history_attn:
            # clean all zeros history frame
            his_zero_sum = data["ligand"].history_mask.sum(0)==0
            if his_zero_sum.sum()>0:
                non_mask_start_idx = torch.where(his_zero_sum)[0].max() + 1
                data["ligand"].history_mask = data["ligand"].history_mask[:,non_mask_start_idx:]
                data["ligand"].history_pos = data["ligand"].history_pos[:,non_mask_start_idx:,:]

            his_lig_node_attr = self.build_lig_conv_graph_history(data,lig_node_attr,use_radius_edge=True)
            his_attn_lig_node_attr,his_lig_node_pos = self.his_atten_layers[0](h=his_lig_node_attr.permute(0,2,1), history_mask=data["ligand"].history_mask[data["ligand"].batch],
                                                                                 x=data["ligand"].history_pos.permute(0,2,1),tau=data.frame_tau)
        # build receptor graph
        rec_node_attr, rec_edge_index, rec_edge_attr, rec_edge_sh = self.build_rec_conv_graph(data)
        rec_src, rec_dst = rec_edge_index
        rec_node_attr = self.rec_node_embedding(rec_node_attr)
        rec_edge_attr = self.rec_edge_embedding(rec_edge_attr)

        # build cross graph
        if self.dynamic_max_cross:
            # cross_cutoff = (tr_sigma * 3 + 12).unsqueeze(1)
            cross_cutoff = torch.maximum(torch.tensor(20).float().to(tr_sigma.device),(tr_sigma * 3 + 12).unsqueeze(1))
            # print(cross_cutoff, "out")
        else:
            cross_cutoff = self.cross_max_distance
            
        try:
            cross_edge_index, cross_edge_attr, cross_edge_sh = self.build_cross_conv_graph(data, cross_cutoff)
            # TODO: 
        except Exception as e:
            print(e,f"retry with 2 * {cross_cutoff}")
            try:
                cross_cutoff *= 2
                cross_edge_index, cross_edge_attr, cross_edge_sh = self.build_cross_conv_graph(data, cross_cutoff)
            except Exception as e:
                print(e,f"retry with 20 * {cross_cutoff}")
                try:
                    cross_cutoff= 10* cross_cutoff
                    cross_edge_index, cross_edge_attr, cross_edge_sh = self.build_cross_conv_graph(data, cross_cutoff)
                except:
                    if self.finetune:
                        return None
                    return [None]*9


            
        cross_lig, cross_rec = cross_edge_index
        cross_edge_attr = self.cross_edge_embedding(cross_edge_attr)

        for l in range(len(self.lig_conv_layers)):

            # intra graph message passing
            lig_edge_attr_ = torch.cat([lig_edge_attr, lig_node_attr[lig_src, :self.ns], lig_node_attr[lig_dst, :self.ns]], -1)

            lig_intra_update = self.lig_conv_layers[l](lig_node_attr, lig_edge_index, lig_edge_attr_, lig_edge_sh)
            if self.use_history_attn and l==len(self.his_lig_con_layers)-1:
                lig_intra_update = lig_intra_update + his_attn_lig_node_attr

            # inter graph message passing
            rec_to_lig_edge_attr_ = torch.cat([cross_edge_attr, lig_node_attr[cross_lig, :self.ns], rec_node_attr[cross_rec, :self.ns]], -1)
            if l == 0:
                n_vec = data['receptor'].lf_3pts[:,0] - data['receptor'].lf_3pts[:,1]
                n_norm_vec = n_vec / (n_vec.norm(dim=-1,keepdim=True)+eps)
                c_vec = data['receptor'].lf_3pts[:,2] - data['receptor'].lf_3pts[:,1]
                c_norm_vec = c_vec / (c_vec.norm(dim=-1,keepdim=True)+eps)
                rec_attr_vector = torch.cat([rec_node_attr,n_norm_vec,c_norm_vec],dim=-1)
                lig_inter_update = self.rec_to_lig_conv_layers[l](rec_attr_vector, cross_edge_index, rec_to_lig_edge_attr_, cross_edge_sh,
                                                                  out_nodes=lig_node_attr.shape[0])
                ## history aggregate
                if self.use_history_env:
                    lig_inter_his_update = self.build_cross_conv_graph_history(data,rec_attr_vector, lig_node_attr, rec_node_attr,cross_distance_cutoff=cross_cutoff)
                    his_attn_lig_inter_attr, his_lig_inter_pos = self.his_inter_atten_layers[0](h=lig_inter_his_update.permute(0,2,1), history_mask=data["ligand"].history_mask[data["ligand"].batch],
                                                                                 x=data["ligand"].history_pos.permute(0,2,1),tau=data.frame_tau)
                    lig_inter_update = lig_inter_update + his_attn_lig_inter_attr

            else:
                lig_inter_update = self.rec_to_lig_conv_layers[l](rec_node_attr, cross_edge_index, rec_to_lig_edge_attr_, cross_edge_sh,
                                                                  out_nodes=lig_node_attr.shape[0])

            # intra repceptor
            rec_edge_attr_ = torch.cat([rec_edge_attr, rec_node_attr[rec_src, :self.ns], rec_node_attr[rec_dst, :self.ns]], -1)
            if l == 0:
                rec_intra_update = self.rec_conv_layers[l](torch.cat([rec_node_attr,n_norm_vec,c_norm_vec],dim=-1), rec_edge_index, rec_edge_attr_, rec_edge_sh)
            else:
                rec_intra_update = self.rec_conv_layers[l](rec_node_attr, rec_edge_index, rec_edge_attr_, rec_edge_sh)
            # print(torch.isnan(rec_intra_update).sum())
            lig_to_rec_edge_attr_ = torch.cat([cross_edge_attr, lig_node_attr[cross_lig, :self.ns], rec_node_attr[cross_rec, :self.ns]], -1)
            rec_inter_update = self.lig_to_rec_conv_layers[l](lig_node_attr, torch.flip(cross_edge_index, dims=[0]), lig_to_rec_edge_attr_,
                                                              cross_edge_sh, out_nodes=rec_node_attr.shape[0])
            # padding original features
            lig_node_attr = F.pad(lig_node_attr, (0, lig_intra_update.shape[-1] - lig_node_attr.shape[-1]))

            # update features with residual updates
            lig_node_attr = lig_node_attr + lig_intra_update + lig_inter_update

            # if l != len(self.lig_conv_layers) - 1:
            rec_node_attr = F.pad(rec_node_attr, (0, rec_intra_update.shape[-1] - rec_node_attr.shape[-1]))
            rec_node_attr = rec_node_attr + rec_intra_update + rec_inter_update
        # compute confidence score
        if self.confidence_mode:
            scalar_lig_attr = torch.cat([lig_node_attr[:,:self.ns],lig_node_attr[:,-self.ns:] ], dim=1) if self.num_conv_layers >= 3 else lig_node_attr[:,:self.ns]
            confidence = self.confidence_predictor(scatter_mean(scalar_lig_attr, data['ligand'].batch, dim=0)).squeeze(dim=-1)
            return confidence

        # compute translational and rotational score vectors
        center_edge_index, center_edge_attr, center_edge_sh = self.build_center_conv_graph(data)
        center_edge_attr = self.center_edge_embedding(center_edge_attr)
        center_edge_attr = torch.cat([center_edge_attr, lig_node_attr[center_edge_index[1], :self.ns]], -1)
        global_pred = self.final_conv(lig_node_attr, center_edge_index, center_edge_attr, center_edge_sh, out_nodes=data.num_graphs)

        lddt_pred = self.lddt_final_layer(global_pred[:,:self.ns])
        affinity_pred = torch.clamp(self.affinity_final_layer(global_pred[:,self.ns:2*self.ns]) / (lddt_pred+eps),min=0.0,max=15.0)

        if self.direction_pred:
            # direction_pred = self.pred_direction_layer(scatter_mean(torch.cat([global_pred[:,self.ns:2*self.ns],his_lig_node_pos]),dim=0), data['ligand'].batch,dim=0) # escape path final pos - inital pos
            direction_pred = global_pred[:,2*self.ns-3:2*self.ns] # 
            if self.use_history_attn:
                direction_pred  = direction_pred + self.pred_direction_weight_readout(his_lig_node_pos, data['ligand'].batch)
            if self.use_history_env:
                direction_pred  = direction_pred + self.pred_direction_weight_readout(his_lig_inter_pos, data['ligand'].batch)
            # direction_pred = direction_pred/torch.norm(direction_pred, dim=-1).unsqueeze(-1) # escape path final pos - inital pos
        if self.finetune:
            # self.affinity_representation = global_pred[:,self.ns:2*self.ns-3] / (lddt_pred+eps)
            self.affinity_representation = global_pred[:,self.ns:2*self.ns-3]
            return affinity_pred


        tr_pred = (global_pred[:, 2*self.ns:2*self.ns+3] + global_pred[:, 2*self.ns+3:2*self.ns+6])
        if self.use_history_attn:
            tr_pred = tr_pred + self.weight_readout(his_lig_node_pos, data['ligand'].batch)
        if self.use_history_env:
            tr_pred = tr_pred + self.inter_weight_readout(his_lig_inter_pos, data['ligand'].batch)
        rot_pred = global_pred[:, 2*self.ns+6:2*self.ns+9] + global_pred[:, 2*self.ns+9:]
        # print(tr_pred)
        # print(rot_pred)
        data.graph_sigma_emb = self.timestep_emb_func(data.complex_t['tr'])
        traj_time_emb = self.traj_timestep_emb_func(data.frame_tau)

        # fix the magnitude of translational and rotational score vectors
        tr_norm = torch.linalg.vector_norm(tr_pred, dim=1).unsqueeze(1)
        tr_pred = tr_pred / (tr_norm+eps) * self.tr_final_layer(torch.cat([tr_norm, data.graph_sigma_emb, traj_time_emb], dim=1))
        rot_norm = torch.linalg.vector_norm(rot_pred, dim=1).unsqueeze(1)
        rot_pred = rot_pred / (rot_norm+eps) * self.rot_final_layer(torch.cat([rot_norm, data.graph_sigma_emb, traj_time_emb], dim=1))

        # compute translational and rotational score vectors

        res_tr_pred = (rec_node_attr[:, self.ns:self.ns+self.nv*3]).view(rec_node_attr.shape[0],-1,3).mean(1)
        res_rot_pred = (rec_node_attr[:, self.ns+self.nv*3:self.ns+(self.nv+self.nv)*3]).view(rec_node_attr.shape[0],-1,3).mean(1)
        res_chi_pred = torch.cat([rec_node_attr[:,:self.ns],rec_node_attr[:,-self.ns:]],dim=-1)

        data.graph_sigma_emb = self.timestep_emb_func(data.complex_t['res_tr'])

        # fix the magnitude of translational and rotational score vectors
        res_tr_norm = torch.linalg.vector_norm(res_tr_pred, dim=1).unsqueeze(1)
        res_tr_pred = res_tr_pred / (res_tr_norm+eps) * self.res_tr_final_layer(torch.cat([res_tr_norm, data.graph_sigma_emb], dim=1))
        res_rot_norm = torch.linalg.vector_norm(res_rot_pred, dim=1).unsqueeze(1)
        res_rot_pred = res_rot_pred / (res_rot_norm+eps) * self.res_rot_final_layer(torch.cat([res_rot_norm, data.graph_sigma_emb], dim=1))

        res_chi_pred = self.res_chi_final_layer(res_chi_pred)

        if self.scale_by_sigma:
            tr_pred = tr_pred * tr_sigma.unsqueeze(1)
            # rot_pred = rot_pred * rot_sigma.unsqueeze(1)#so3.score_norm(rot_sigma.cpu()).unsqueeze(1).to(data['ligand'].x.device)


        if self.no_torsion or data['ligand'].edge_mask.sum() == 0: return lddt_pred, affinity_pred, tr_pred, rot_pred, torch.empty(0, device=self.device), res_tr_pred, res_rot_pred, res_chi_pred, direction_pred

        if data['ligand'].edge_mask.sum() > 0:
            # torsional components
            tor_bonds, tor_edge_index, tor_edge_attr, tor_edge_sh = self.build_bond_conv_graph(data)
            tor_bond_vec = data['ligand'].pos[tor_bonds[1]] - data['ligand'].pos[tor_bonds[0]]
            tor_bond_attr = lig_node_attr[tor_bonds[0]] + lig_node_attr[tor_bonds[1]]

            tor_bonds_sh = o3.spherical_harmonics("2e", tor_bond_vec, normalize=True, normalization='component')
            tor_edge_sh = self.final_tp_tor(tor_edge_sh, tor_bonds_sh[tor_edge_index[0]])

            tor_edge_attr = torch.cat([tor_edge_attr, lig_node_attr[tor_edge_index[1], :self.ns],
                                       tor_bond_attr[tor_edge_index[0], :self.ns]], -1)
            tor_pred = self.tor_bond_conv(lig_node_attr, tor_edge_index, tor_edge_attr, tor_edge_sh,
                                      out_nodes=data['ligand'].edge_mask.sum(), reduce='mean')

            tor_t = data.complex_t['tor'][data['ligand'].batch][data['ligand', 'ligand'].edge_index[0]][data['ligand'].edge_mask]
            tor_sigma_emb = self.timestep_emb_func(tor_t)
            tor_pred = self.tor_final_layer(tor_pred).squeeze(1)
            edge_sigma = tor_sigma[data['ligand'].batch][data['ligand', 'ligand'].edge_index[0]][data['ligand'].edge_mask]

        else:
            tor_pred = []
        
        return lddt_pred, affinity_pred, tr_pred, rot_pred, tor_pred, res_tr_pred, res_rot_pred, res_chi_pred, direction_pred

    def build_lig_conv_graph(self, data):
        # builds the ligand graph edges and initial node and edge features
        data['ligand'].node_sigma_emb = self.timestep_emb_func(data['ligand'].node_t['tr'])

        # compute edges
        radius_edges = radius_graph(data['ligand'].pos, self.lig_max_radius, data['ligand'].batch)
        radius_edges = radius_edges[[1,0]]
        edge_index = torch.cat([data['ligand', 'ligand'].edge_index, radius_edges], 1).long()
        edge_attr = torch.cat([
            data['ligand', 'ligand'].edge_attr,
            torch.zeros(radius_edges.shape[-1], self.in_lig_edge_features, device=data['ligand'].x.device)
        ], 0)

        # compute initial features
        edge_sigma_emb = data['ligand'].node_sigma_emb[edge_index[0].long()]
        edge_attr = torch.cat([edge_attr, edge_sigma_emb], 1)
        node_attr = torch.cat([data['ligand'].x, data['ligand'].node_sigma_emb], 1)

        src, dst = edge_index
        edge_vec = data['ligand'].pos[dst.long()] - data['ligand'].pos[src.long()]
        edge_length_emb = self.lig_distance_expansion(edge_vec.norm(dim=-1))

        edge_attr = torch.cat([edge_attr, edge_length_emb], 1)
        edge_sh = o3.spherical_harmonics(self.sh_irreps, edge_vec, normalize=True, normalization='component')

        return node_attr, edge_index, edge_attr, edge_sh

    def build_lig_conv_graph_history(self, data, lig_node_attr, use_radius_edge=False):
        "return [BN, T, Hh]"
        
        # builds the ligand graph edges and initial node and edge features
        data['ligand'].node_sigma_emb = self.timestep_emb_func(data['ligand'].node_t['tr'])
        radius_edges_list = []
        edge_attr_list = []


        edge_index_list = []
        edge_sh_list = []
        his_lig_node_attr_list =[]

        # TODO data['ligand'].lig_pos_traj
        for i,pos in enumerate(data['ligand'].history_pos.permute(1,0,2)): # data['ligand'].history_pos [BN, T, 3]
            if data["ligand"].history_mask[:,i].sum()==0:
                his_lig_node_attr = torch.zeros(pos.shape[0], o3.Irreps(self.his_lig_con_layers[-1].out_irreps).dim, dtype=lig_node_attr.dtype).to(lig_node_attr.device)
                his_lig_node_attr_list.append(his_lig_node_attr)
                continue
            # compute edges
            if use_radius_edge:
                radius_edges = radius_graph(pos, self.lig_max_radius, data['ligand'].batch)
                radius_edges = radius_edges[[1,0]]
                # print(i,radius_edges)
                edge_index = torch.cat([data['ligand', 'ligand'].edge_index, radius_edges], 1).long()
                edge_attr = torch.cat([
                    data['ligand', 'ligand'].edge_attr,
                    torch.zeros(radius_edges.shape[-1], self.in_lig_edge_features, device=data['ligand'].x.device)
                ], 0)
            else:
                edge_index =data['ligand', 'ligand'].edge_index

                edge_attr= data['ligand', 'ligand'].edge_attr

            # compute initial features
            edge_sigma_emb = data['ligand'].node_sigma_emb[edge_index[0].long()]
            edge_attr = torch.cat([edge_attr, edge_sigma_emb], 1)


            src, dst = edge_index
            edge_vec = pos[dst.long()] - pos[src.long()]
            edge_length_emb = self.lig_distance_expansion(edge_vec.norm(dim=-1))

            edge_attr = torch.cat([edge_attr, edge_length_emb], 1)
            edge_sh = o3.spherical_harmonics(self.sh_irreps, edge_vec, normalize=True, normalization='component')
            # node_attr_list.append(node_attr)
            edge_attr = self.his_lig_edge_embedding(edge_attr)
            lig_edge_attr_ = torch.cat([edge_attr, lig_node_attr[src, :self.ns], lig_node_attr[dst, :self.ns]], -1)
            his_lig_node_attr = self.his_lig_con_layers[0](lig_node_attr, edge_index, lig_edge_attr_, edge_sh)
            for layer in self.his_lig_con_layers[1:]:
                lig_edge_attr_ = torch.cat([edge_attr, his_lig_node_attr[src, :self.ns], his_lig_node_attr[dst, :self.ns]], -1)
                his_lig_node_attr = layer(his_lig_node_attr, edge_index, lig_edge_attr_, edge_sh)
                
            # his_mask = data["ligand"].history_mask[:,i][data['ligand'].batch]

            his_lig_node_attr_list.append(his_lig_node_attr)

        his_lig_node_attr = torch.stack(his_lig_node_attr_list)  

        # return node_attr, edge_index, edge_attr, edge_sh
        return his_lig_node_attr.permute(1,0,2)

    def build_rec_conv_graph(self, data):
        # builds the receptor initial node and edge embeddings
        data['receptor'].node_sigma_emb = self.timestep_emb_func(data['receptor'].node_t['tr']) # tr rot and tor noise is all the same
        node_attr = torch.cat([data['receptor'].x, data['receptor'].chis.sin()*data['receptor'].chi_masks, data['receptor'].chis.cos()*data['receptor'].chi_masks, data['receptor'].node_sigma_emb], 1)

        # this assumes the edges were already created in preprocessing since protein's structure is fixed
        edge_index = radius_graph(data['receptor'].pos, self.rec_max_radius, data['receptor'].batch, max_num_neighbors=self.c_alpha_max_neighbors)
        edge_index = edge_index[[1,0]]

        src, dst = edge_index
        edge_vec = data['receptor'].pos[dst.long()] - data['receptor'].pos[src.long()]

        edge_length_emb = self.rec_distance_expansion(edge_vec.norm(dim=-1))
        edge_sigma_emb = data['receptor'].node_sigma_emb[edge_index[0].long()]
        edge_attr = torch.cat([edge_sigma_emb, edge_length_emb], 1)
        edge_sh = o3.spherical_harmonics(self.sh_irreps, edge_vec, normalize=True, normalization='component')

        return node_attr, edge_index, edge_attr, edge_sh

    def build_cross_conv_graph_history(self, data, rec_attr_vector,lig_node_attr, rec_node_attr, cross_distance_cutoff):
        # builds the cross edges between ligand and receptor
        # TODO: data[receptor].pos can be replaced with trajectory if necessary
        his_lig_inter_update_list =[]
        edge_index_list, edge_attr_list, edge_sh_list =[],[],[]
        for i,pos in enumerate(data['ligand'].history_pos.permute(1,0,2)): # data['ligand'].history_pos [BN, T, 3]
            if torch.is_tensor(cross_distance_cutoff):
                # different cutoff for every graph (depends on the diffusion time)
                edge_index = radius(data['receptor'].pos / cross_distance_cutoff[data['receptor'].batch],
                                    pos / cross_distance_cutoff[data['ligand'].batch], 1,
                                    data['receptor'].batch, data['ligand'].batch, max_num_neighbors=10000)
            else:
                edge_index = radius(data['receptor'].pos, pos, cross_distance_cutoff,
                                data['receptor'].batch, data['ligand'].batch, max_num_neighbors=10000)

            if len(torch.unique(data['ligand'].batch[edge_index[0]])) < data.num_graphs:
                # breakpoint()
                raise RuntimeError(f'no cross edge found, {data.name}, history_frame at {i}')
            src, dst = edge_index
            edge_vec = data['receptor'].pos[dst.long()] - pos[src.long()]

            edge_length_emb = self.cross_distance_expansion(edge_vec.norm(dim=-1))
            edge_sigma_emb = data['ligand'].node_sigma_emb[src.long()]
            edge_attr = torch.cat([edge_sigma_emb, edge_length_emb], 1)
            edge_sh = o3.spherical_harmonics(self.sh_irreps, edge_vec, normalize=True, normalization='component')

            cross_lig, cross_rec = edge_index
            cross_edge_attr = self.his_cross_edge_embedding(edge_attr)
            rec_to_lig_edge_attr_ = torch.cat([cross_edge_attr, lig_node_attr[cross_lig, :self.ns], rec_node_attr[cross_rec, :self.ns]], -1)
            lig_inter_update = self.his_rec_to_lig_con_layers[0](rec_attr_vector, edge_index, rec_to_lig_edge_attr_, edge_sh,
                                                    out_nodes=lig_node_attr.shape[0])
            
            his_lig_inter_update_list.append(lig_inter_update)

        his_lig_inter_update = torch.stack(his_lig_inter_update_list) 
        # return edge_index, edge_attr, edge_sh
        return his_lig_inter_update.permute(1,0,2)

    def build_cross_conv_graph(self, data, cross_distance_cutoff):
        # builds the cross edges between ligand and receptor
        # TODO: build the his env
        if torch.is_tensor(cross_distance_cutoff):
            # different cutoff for every graph (depends on the diffusion time)
            edge_index = radius(data['receptor'].pos / cross_distance_cutoff[data['receptor'].batch],
                                data['ligand'].pos / cross_distance_cutoff[data['ligand'].batch], 1,
                                data['receptor'].batch, data['ligand'].batch, max_num_neighbors=10000)
        else:
            edge_index = radius(data['receptor'].pos, data['ligand'].pos, cross_distance_cutoff,
                            data['receptor'].batch, data['ligand'].batch, max_num_neighbors=10000)

        if len(torch.unique(data['ligand'].batch[edge_index[0]])) < data.num_graphs:
            # breakpoint()
            raise RuntimeError(f'no cross edge found, name ={data.name}, tau={data.frame_tau}')
        src, dst = edge_index
        edge_vec = data['receptor'].pos[dst.long()] - data['ligand'].pos[src.long()]

        edge_length_emb = self.cross_distance_expansion(edge_vec.norm(dim=-1))
        edge_sigma_emb = data['ligand'].node_sigma_emb[src.long()]
        edge_attr = torch.cat([edge_sigma_emb, edge_length_emb], 1)
        edge_sh = o3.spherical_harmonics(self.sh_irreps, edge_vec, normalize=True, normalization='component')

        return edge_index, edge_attr, edge_sh

    def build_center_conv_graph(self, data):
        # builds the filter and edges for the convolution generating translational and rotational scores
        edge_index = torch.cat([data['ligand'].batch.unsqueeze(0), torch.arange(len(data['ligand'].batch)).to(data['ligand'].x.device).unsqueeze(0)], dim=0)

        center_pos, count = torch.zeros((data.num_graphs, 3)).to(data['ligand'].x.device), torch.zeros((data.num_graphs, 3)).to(data['ligand'].x.device)
        center_pos.index_add_(0, index=data['ligand'].batch, source=data['ligand'].pos)
        center_pos = center_pos / torch.bincount(data['ligand'].batch).unsqueeze(1)

        edge_vec = data['ligand'].pos[edge_index[1]] - center_pos[edge_index[0]]
        edge_attr = self.center_distance_expansion(edge_vec.norm(dim=-1))
        edge_sigma_emb = data['ligand'].node_sigma_emb[edge_index[1].long()]
        edge_attr = torch.cat([edge_attr, edge_sigma_emb], 1)
        edge_sh = o3.spherical_harmonics(self.sh_irreps, edge_vec, normalize=True, normalization='component')
        return edge_index, edge_attr, edge_sh

    def build_bond_conv_graph(self, data):
        # builds the graph for the convolution between the center of the rotatable bonds and the neighbouring nodes
        bonds = data['ligand', 'ligand'].edge_index[:, data['ligand'].edge_mask].long()
        bond_pos = (data['ligand'].pos[bonds[0]] + data['ligand'].pos[bonds[1]]) / 2
        bond_batch = data['ligand'].batch[bonds[0]]
        edge_index = radius(data['ligand'].pos, bond_pos, self.lig_max_radius, batch_x=data['ligand'].batch, batch_y=bond_batch)

        edge_vec = data['ligand'].pos[edge_index[1]] - bond_pos[edge_index[0]]
        edge_attr = self.lig_distance_expansion(edge_vec.norm(dim=-1))

        edge_attr = self.final_edge_embedding(edge_attr)
        edge_sh = o3.spherical_harmonics(self.sh_irreps, edge_vec, normalize=True, normalization='component')

        return bonds, edge_index, edge_attr, edge_sh
    
    def get_koff_representation(self):
        return self.affinity_representation


class GaussianSmearing(torch.nn.Module):
    # used to embed the edge distances
    def __init__(self, start=0.0, stop=5.0, num_gaussians=50):
        super().__init__()
        offset = torch.linspace(start, stop, num_gaussians)
        self.coeff = -0.5 / (offset[1] - offset[0]).item() ** 2
        self.register_buffer('offset', offset)

    def forward(self, dist):
        dist = dist.view(-1, 1) - self.offset.view(1, -1)
        return torch.exp(self.coeff * torch.pow(dist, 2))

