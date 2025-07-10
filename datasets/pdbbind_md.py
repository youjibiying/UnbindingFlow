import binascii
import glob
import hashlib
import os
import pickle
from collections import defaultdict
from multiprocessing import Pool
import random
import copy
import pandas as pd
import numpy as np
# from biopandas.pdb import PandasPdb
from Bio.PDB import PDBParser,MMCIFParser
import warnings
warnings.filterwarnings("ignore", message="TypedStorage is deprecated")

import torch
from rdkit.Chem import MolToSmiles, MolFromSmiles, AddHs, RemoveHs, RemoveAllHs
from torch_geometric.data import Dataset, HeteroData
from torch_geometric.loader import DataLoader, DataListLoader
from torch.utils.data import WeightedRandomSampler

from torch_geometric.transforms import BaseTransform
from tqdm import tqdm

import lmdb

from datasets.process_mols import read_molecule, generate_conformer, \
    get_lig_graph_with_matching, extract_receptor_structure, parse_pdb_from_path, get_align_rotran, get_align_rotran_batch
from datasets.process_md import parse_receptor, get_rec_graph, read_mol
from utils.diffusion_utils import set_time

from utils.geometry import axis_angle_to_matrix, rigid_transform_Kabsch_3D_torch
from utils.torsion import modify_conformer_torsion_angles


from utils.utils import read_strings_from_txt
from utils import so3, torus

from  scipy.spatial.transform import Rotation


from Bio import PDB


# https://en.wikipedia.org/wiki/Kabsch_algorithm
def kabsch_algorithm(X, Y):
    '''X aligns to Y
        X: N x 3
        Y: N x 3
    '''
    # Reshape X and Y to [N*15, 3] for matrix operations
    X_reshaped = X.view(-1, 3)
    Y_reshaped = Y.view(-1, 3)
    
    # Calculate centroids
    centroid_X = torch.mean(X_reshaped, dim=0)
    centroid_Y = torch.mean(Y_reshaped, dim=0)
    
    # Subtract centroids from coordinates
    X_centered = X_reshaped - centroid_X
    Y_centered = Y_reshaped - centroid_Y
    
    # Calculate covariance matrix
    covariance_matrix = torch.matmul(X_centered.t(), Y_centered)
    
    # Singular Value Decomposition
    U, _, Vt = torch.svd(covariance_matrix)
    
    # Calculate the optimal rotation matrix
    rotation_matrix = torch.matmul(U, Vt.t())
        
    # Check for reflection
    if torch.det(rotation_matrix) < 0:
        Vt[:, -1] = -Vt[:, -1]
        print("reflection to rotation")
        rotation_matrix = torch.matmul(U, Vt.t())

    # Rotate and translate X
    X_aligned = torch.matmul(X_centered, rotation_matrix) + centroid_Y
    
    # Reshape X_aligned back to the original shape [N, 15, 3]
    X_aligned = X_aligned.view(X.shape)
    
    # Calculate RMSD
    rmsd = torch.sum((X_aligned - Y)**2, dim=-1).mean().sqrt()
    
    # optimal tralation
    opt_trans = centroid_Y - torch.matmul(centroid_X, rotation_matrix)

    return rotation_matrix,opt_trans, X_aligned, rmsd

def get_align_rotran_batch_torch(coords, reference_coords):
    """
    Computes the optimal rigid transformation (translation + rotation) for a batch of coordinate sets
    to align them with their corresponding reference coordinates using PyTorch.

    Args:
        coords (torch.Tensor): Shape (B, N, 3) - Input coordinates.
        reference_coords (torch.Tensor): Shape (B, N, 3) - Target reference coordinates.

    Returns:
        tran (torch.Tensor): Shape (B, 3) - Optimal translation vectors.
        rot (torch.Tensor): Shape (B, 3, 3) - Optimal rotation matrices.
    """
    B, N, _ = coords.shape

    # Compute centroids (B, 1, 3)
    av1 = coords.mean(dim=1, keepdim=True)
    av2 = reference_coords.mean(dim=1, keepdim=True)

    # Center the coordinates
    coords_centered = coords - av1
    reference_coords_centered = reference_coords - av2

    # Compute covariance matrices (B, 3, 3)
    a = torch.matmul(coords_centered.transpose(1, 2), reference_coords_centered)

    # Perform SVD (B, 3, 3)
    U, _, Vt = torch.svd(a)
    # print(U[0])
    # print(Vt[0])
    # Compute optimal rotation matrices (B, 3, 3)
    rot = torch.matmul(U, Vt.transpose(1, 2))
    # print(rot[0])
    # print(torch.matmul(U[0], Vt[0].t()))
    # Handle reflections (ensure proper rotation)
    det_mask = torch.det(rot) < 0  # Identify invalid rotations
    if det_mask.sum()>0:
        Vt[det_mask, :, -1] *= -1  # Correct reflections
        rot[det_mask] = torch.matmul(U[det_mask], Vt[det_mask].transpose(1, 2))

    # Compute optimal translation vectors (B, 3)
    tran = av2.squeeze(1) - torch.matmul(av1, rot).squeeze(1)  # Ensure correct shape

    return tran, rot

def get_tosional_angle(data, pos):
    pos = copy.deepcopy(pos)
    edge_index = data['ligand', 'ligand'].edge_index.T[data['ligand'].edge_mask]
    all_edge_index= data['ligand', 'ligand'].edge_index.T
    mask_rotate = data["ligand"].mask_rotate
    torsional_angles=[]
    if type(pos) != np.ndarray: pos = pos.cpu().numpy()

    for idx_edge, e in enumerate(edge_index.cpu().numpy()):
        u, v = e[0], e[1]

        # check if need to reverse the edge, v should be connected to the part that gets rotated
        assert not mask_rotate[idx_edge, u]
        assert mask_rotate[idx_edge, v]

        # rot_vec = pos[u] - pos[v]  # convention: positive rotation if pointing inwards
        # find 4 connet points to calculate angle NOTE: (u, v) is a bridge
        connect_u = all_edge_index[(all_edge_index[:,1]==u) & (all_edge_index[:,0]!=v)][:,0].min()
        connect_v = all_edge_index[(all_edge_index[:,0]==v) & (all_edge_index[:,1]!=u)][:,1].max()
        
        four_connet_points = [pos[connect_u], pos[u], pos[v], pos[connect_v]]
        angle = PDB.calc_dihedral(*[PDB.Vector(i) for i in four_connet_points])
        angle = angle %(2*np.pi)
        torsional_angles.append(angle)
    
    # data['ligand'].torsional_angles = torch.tensor(torsional_angles).float()
    
    return torch.tensor(torsional_angles).float()

def get_trans_rot_chis(receptor, frame_t, frame_t_tau ):
    # receptor_t_tau = receptor
    n_coords, c_alpha_coords, c_coords = receptor.N_CA_C_coords_traj[frame_t_tau][0,:,:], receptor.N_CA_C_coords_traj[frame_t_tau][1,:,:], receptor.N_CA_C_coords_traj[frame_t_tau][2,:,:]
    chis, chi_masks = receptor.chis_traj[frame_t_tau], receptor.chi_masks_traj[frame_t_tau]


    af2_n_coords,af2_c_alpha_coords,af2_c_coords = receptor.N_CA_C_coords_traj[frame_t][0,:,:], receptor.N_CA_C_coords_traj[frame_t][1,:,:], receptor.N_CA_C_coords_traj[frame_t][2,:,:]
    
    af2_chis, af2_chi_masks =  receptor.chis_traj[frame_t], receptor.chi_masks_traj[frame_t]
    
    af2_trans = []
    af2_trans_sigma = []
    af2_rotvecs = []
    af2_rotvecs_sigma = []
    af2_rots = []
    for i, ref_coors in enumerate(af2_c_alpha_coords):
        lf_3pts = np.array([n_coords[i], c_alpha_coords[i], c_coords[i]])
        af2_lf_3pts = np.array([af2_n_coords[i], af2_c_alpha_coords[i], af2_c_coords[i]])
        tran, rot = get_align_rotran(lf_3pts-lf_3pts[[1]], af2_lf_3pts-lf_3pts[[1]]) # KB align
        af2_rots.append(rot)
        af2_trans.append(tran)
        af2_trans_sigma.append(np.linalg.norm(tran,axis=-1))
        af2_rotvecs.append(Rotation.from_matrix(rot.T).as_rotvec())
        af2_rotvecs_sigma.append(np.linalg.norm(af2_rotvecs[-1],axis=-1))

    receptor.af2_trans = torch.from_numpy(np.concatenate(af2_trans)).float()
    receptor.af2_trans_sigma = torch.from_numpy(np.concatenate(af2_trans_sigma)).float()
    receptor.af2_rotvecs = torch.from_numpy(np.array(af2_rotvecs)).float()
    receptor.af2_rotvecs_sigma = torch.from_numpy(np.array(af2_rotvecs_sigma)).float()
    receptor.af2_chis = torch.from_numpy(af2_chis-chis).float()
    
    # replace  basic data to be the t+tau data.
    receptor.pos = torch.from_numpy(c_alpha_coords).float()
    receptor.res_tr_x1 = torch.from_numpy(c_alpha_coords).float()
    receptor.res_tr_x0 = torch.from_numpy(af2_c_alpha_coords).float()
    
    receptor.lf_3pts = torch.from_numpy(receptor.N_CA_C_coords_traj[frame_t_tau]).float().transpose(0,1)
    receptor.chis = torch.from_numpy(chis).float()
    receptor.chi_masks = torch.from_numpy(chi_masks[:,:7]&af2_chi_masks[:,:7]).float()
    # optional update:  complex_graph['receptor'].side_chain_vecs, complex_graph['receptor'].mu_r_norm

    return receptor,af2_rots

def get_trans_rot_chis_batch(receptor, frame_t, frame_t_tau ):
    """
    Compute batch alignment transformations (Translation & Rotation) and store them in `receptor`.
    This function replaces the loop with batch processing to improve efficiency.
    """
    n_coords, c_alpha_coords, c_coords = receptor.N_CA_C_coords_traj[frame_t_tau][0,:,:], receptor.N_CA_C_coords_traj[frame_t_tau][1,:,:], receptor.N_CA_C_coords_traj[frame_t_tau][2,:,:]
    chis, chi_masks = receptor.chis_traj[frame_t_tau], receptor.chi_masks_traj[frame_t_tau]


    af2_n_coords,af2_c_alpha_coords,af2_c_coords = receptor.N_CA_C_coords_traj[frame_t][0,:,:], receptor.N_CA_C_coords_traj[frame_t][1,:,:], receptor.N_CA_C_coords_traj[frame_t][2,:,:]
    
    af2_chis, af2_chi_masks =  receptor.chis_traj[frame_t], receptor.chi_masks_traj[frame_t]

    

    lf_3pts = np.stack([n_coords, c_alpha_coords, c_coords], axis=1)  # (B, 3, 3)
    af2_lf_3pts = np.stack([af2_n_coords, af2_c_alpha_coords, af2_c_coords], axis=1)  # (B, 3, 3)

    # Compute batch rigid-body transformations
    tran, rot = get_align_rotran_batch_torch(torch.tensor(lf_3pts - lf_3pts[:, [1]]), torch.tensor(af2_lf_3pts - lf_3pts[:, [1]]))

    # Convert rotation matrices to rotation vectors (Rodrigues' formula)
    rotvecs = Rotation.from_matrix(rot.cpu().numpy().transpose(0, 2, 1)).as_rotvec()

    # Compute norms
    trans_sigma = np.linalg.norm(tran, axis=-1)
    rotvecs_sigma = np.linalg.norm(rotvecs, axis=-1)

    # Store results in `receptor`
    # receptor.af2_trans = torch.from_numpy(tran).float()
    receptor.af2_trans = tran.float()
    receptor.af2_trans_sigma = torch.from_numpy(trans_sigma).float()
    receptor.af2_rotvecs = torch.from_numpy(rotvecs).float()
    receptor.af2_rotvecs_sigma = torch.from_numpy(rotvecs_sigma).float()
    receptor.af2_chis = torch.from_numpy(af2_chis - chis).float()

    # Replace fundamental data with t+tau data
    receptor.pos = torch.from_numpy(c_alpha_coords).float()
    receptor.res_tr_x1 = torch.from_numpy(c_alpha_coords).float()
    receptor.res_tr_x0 = torch.from_numpy(af2_c_alpha_coords).float()

    receptor.lf_3pts = torch.from_numpy(receptor.N_CA_C_coords_traj[frame_t_tau]).float().transpose(0,1)
    receptor.chis = torch.from_numpy(chis).float()
    receptor.chi_masks = torch.from_numpy(chi_masks[:,:7] & af2_chi_masks[:,:7]).float()

    return receptor,rot

def get_ligand_trans_rot_torsion(data,frame_t, frame_t_tau):
    # rotation_matrix1, opt_trans1, _ ,_ = kabsch_algorithm(ligand.lig_pos_traj[frame_t_tau],ligand.lig_pos_traj[frame_t])
    ligand = data['ligand']
    lig_torsional_angle = ligand.torsional_angles[frame_t]  - ligand.torsional_angles[frame_t_tau]  # x0-x1
    
    opt_trans, rotation_matrix = get_align_rotran(ligand.lig_pos_traj[frame_t_tau], ligand.lig_pos_traj[frame_t]) # x_t_tau + tr = x_t
    rotation_vector =Rotation.from_matrix(rotation_matrix.T).as_rotvec()
    
    ligand.lig_rotvector = torch.from_numpy(rotation_vector).float()
    ligand.lig_trans = opt_trans if type(opt_trans) == torch.Tensor else torch.from_numpy(opt_trans).float()
    ligand.pos = ligand.lig_pos_traj[frame_t_tau] if type(opt_trans) == torch.Tensor else torch.from_numpy(ligand.lig_pos_traj[frame_t_tau]).float()
    ligand.lig_torsional_angle = lig_torsional_angle if type(lig_torsional_angle) == torch.Tensor else torch.from_numpy(lig_torsional_angle).float()
    ligand.lig_tor_x1 = ligand.torsional_angles[frame_t_tau]
    ligand.lig_tor_x0 = ligand.torsional_angles[frame_t]
    return ligand


def modify_conformer(data, tr_update, rot_update, torsion_updates, res_tr_update, res_rot_update, res_chi_update):

    lig_center = torch.mean(data['ligand'].pos, dim=0, keepdim=True)
    rot_mat = axis_angle_to_matrix(rot_update.squeeze())
    rigid_new_pos = (data['ligand'].pos - lig_center) @ rot_mat.T + tr_update + lig_center
    if torsion_updates is not None:
        flexible_new_pos = modify_conformer_torsion_angles(rigid_new_pos,
                                                           data['ligand', 'ligand'].edge_index.T[data['ligand'].edge_mask],
                                                           data['ligand'].mask_rotate if isinstance(data['ligand'].mask_rotate, np.ndarray) else data['ligand'].mask_rotate[0],
                                                           -torsion_updates).to(rigid_new_pos.device)
        R, t = rigid_transform_Kabsch_3D_torch(flexible_new_pos.T, rigid_new_pos.T)
        aligned_flexible_pos = flexible_new_pos @ R.T + t.T
        data['ligand'].pos = aligned_flexible_pos
        if 'torsion_updates' in data:
            data.torsion_updates = data.torsion_updates + torch.from_numpy(torsion_updates).float()

    else:
        data['ligand'].pos = rigid_new_pos

    
    res_rot_mat = axis_angle_to_matrix(res_rot_update)
    # print(data['receptor'].lf_3pts.shape,res_rot_mat.shape,res_tr_update.shape)
    data['receptor'].lf_3pts = (data['receptor'].lf_3pts - data['receptor'].lf_3pts[:,[1],:]) @ res_rot_mat.transpose(1,2) + data['receptor'].lf_3pts[:,[1],:] + res_tr_update[:,None,:]
    data['receptor'].pos = data['receptor'].pos + res_tr_update
    if 'acc_pred_chis' in data['receptor'].keys():
        data['receptor'].acc_pred_chis = ((data['receptor'].acc_pred_chis + res_chi_update) * data['receptor'].chi_masks[:,[0,2,4,5,6]]) % (2*np.pi)

    res_chi_update = res_chi_update[:,[0,0,1,1,2,3,4]]
    data['receptor'].chis = ((data['receptor'].chis + res_chi_update) * data['receptor'].chi_masks) % (2*np.pi)
    min_chi1 = torch.minimum(data['receptor'].chis[:,0],data['receptor'].chis[:,1])
    max_chi1 = torch.maximum(data['receptor'].chis[:,0],data['receptor'].chis[:,1])
    data['receptor'].chis[:,0] = max_chi1
    data['receptor'].chis[:,1] = min_chi1
    min_chi2 = torch.minimum(data['receptor'].chis[:,2],data['receptor'].chis[:,3])
    max_chi2 = torch.maximum(data['receptor'].chis[:,2],data['receptor'].chis[:,3])
    data['receptor'].chis[:,2] = max_chi2
    data['receptor'].chis[:,3] = min_chi2
    return data

class NoiseTransform(BaseTransform):
    def __init__(self, t_to_sigma, no_torsion, all_atom, tau=10, use_history=False, direction_pred=False, finetune=False):
        self.t_to_sigma = t_to_sigma
        self.no_torsion = no_torsion
        self.all_atom = all_atom
        self.tau=tau
        self.finetune = finetune
        self.use_history = use_history
        self.direction_pred = direction_pred

    def __call__(self, data):
        t = np.random.uniform()
        if self.finetune:
            t = 0.0

        t_tr, t_rot, t_tor, t_res_tr, t_res_tor, t_res_chi = t, t, t, t, t, t
        return self.apply_noise(data, t_tr, t_rot, t_tor, t_res_tr, t_res_tor, t_res_chi)

    def apply_noise(self, data, t_tr, t_rot, t_tor, t_res_tr, t_res_rot, t_res_chi, tr_update = None, rot_update=None, torsion_updates=None, res_tr_update = None, res_rot_update=None, res_chi_update=None):
        if not torch.is_tensor(data['ligand'].pos):
            data['ligand'].pos = random.choice(data['ligand'].pos)

        tr_sigma, rot_sigma, tor_sigma, res_tr_sigma, res_rot_sigma, res_chi_sigma = self.t_to_sigma(t_tr, t_rot, t_tor, t_res_tr, t_res_rot, t_res_chi)

        set_time(data, t_tr, t_rot, t_tor, t_res_tr, t_res_rot, t_res_chi, 1, self.all_atom, device=None)

        res_sigma = torch.clamp(res_tr_sigma + torch.normal(mean=0., std=0.2, size=(1,)).float(),min=0., max=1.)[0]

        pocket_center = data['ligand'].pos.mean(dim=0,keepdim=True)
        res_distance = (data['receptor'].pos-pocket_center).norm(dim=-1,keepdim=True)
        data.res_decay_weight = torch.exp(-torch.nn.ReLU()((res_distance-6.)/10.))
        
        
        if self.direction_pred:
            data["ligand"].direction = (data['ligand'].lig_pos_traj[-1].mean(0)).unsqueeze(0)
        ## select a frame
        N_frame =  len(data['ligand'].lig_pos_traj)
            
        frame_t = random.randint(0,N_frame-2)
        if self.finetune:
            frame_t = 0
        # tau = random.randint(1,10)
        # frame_t=0
        tau = self.tau
        frame_t_tau =  min(frame_t + tau, N_frame-1)
        i_try =0
        while i_try < 10 and (data['ligand'].lig_pos_traj[frame_t].shape != data['ligand'].lig_pos_traj[frame_t_tau].shape or data['ligand'].lig_pos_traj[frame_t].shape != data["ligand"].pos.shape):
            print(f"{data.name} lig_pos_traj {frame_t} and {frame_t_tau} shape is unqual, retry sample t")
            frame_t = random.randint(0,N_frame-1)
            tau = random.randint(1,10)
            frame_t_tau =  min(frame_t + tau, N_frame-1)
            i_try+=1


        scale_final_frame = self.tau/(frame_t_tau - frame_t)

        get_ligand_trans_rot_torsion(data, frame_t, frame_t_tau)

        
        lig_tr_update = data['ligand'].lig_trans*scale_final_frame + torch.normal(mean=0, std=0.1, size=(1, 3)).float() if tr_update is None else tr_update
        lig_rot_update = data['ligand'].lig_rotvector + torch.tensor(so3.sample_vec(eps=0.1)).float() if rot_update is None else rot_update
        lig_tr_update_norm = lig_rot_update.norm(dim=-1).item()
        lig_torsion_updates = data['ligand'].lig_torsional_angle + torch.from_numpy(np.random.normal(loc=0.0, scale=0.1, size=data['ligand'].edge_mask.sum())).float() if torsion_updates is None else torsion_updates
        lig_torsion_updates = (lig_torsion_updates+np.pi)%(2*np.pi)-np.pi # -> [-pi,pi]
        data.tor_sigma_edge = None if self.no_torsion else np.ones(data['ligand'].edge_mask.sum()) * tor_sigma
        if self.no_torsion: lig_torsion_updates=None
        
        random_initial_ligand=False
        if random_initial_ligand:
            lig_tr_update = torch.normal(mean=0, std=tr_sigma, size=(1, 3)).float() if tr_update is None else tr_update
            lig_tr_update_norm = lig_tr_update.norm(dim=-1).item()

            lig_rot_update = torch.tensor(so3.sample_vec(eps=rot_sigma)).float()[None,...] if rot_update is None else rot_update
            
            lig_torsion_updates = torch.from_numpy(np.random.normal(loc=0.0, scale=tor_sigma, size=data['ligand'].edge_mask.sum())).float() if torsion_updates is None else torsion_updates
            lig_torsion_updates = None if self.no_torsion else lig_torsion_updates

        

        # get_trans_rot_chis(data["receptor"], frame_t=frame_t, frame_t_tau=frame_t_tau)
        get_trans_rot_chis_batch(data["receptor"], frame_t=frame_t, frame_t_tau=frame_t_tau)
        

        orig_ca_lig_cross_distances = torch.cdist(data['receptor'].pos,data['ligand'].pos)

        res_tr_update = data['receptor'].af2_trans  
        res_rot_update = data['receptor'].af2_rotvecs  
        res_chi_update = (data['receptor'].af2_chis[:,[0,2,4,5,6]] + torch.normal(mean=0, std=0.3, size=(data['receptor'].pos.shape[0], 5))) * data['receptor'].chi_masks[:,[0,2,4,5,6]] if res_chi_update is None else res_chi_update

        """ x_t = t*x_1 + (1-t)*x_0 = x_1 + (1-t)(x_0-x_1)"""
        modify_conformer(data, lig_tr_update*tr_sigma, lig_rot_update *rot_sigma, lig_torsion_updates* tor_sigma, res_tr_update*res_sigma, res_rot_update * res_rot_sigma, res_chi_update * res_chi_sigma)

        """ score_f(x_t,t) = (x_1 -x_0) = V_t"""
        data.tr_score = -lig_tr_update
        data.rot_score = -lig_rot_update.unsqueeze(0) #torch.from_numpy(so3.score_vec(vec=rot_update, eps=rot_sigma)).float().unsqueeze(0)
        data.tor_score = -lig_torsion_updates if not self.no_torsion else None
        
        data.res_tr_score = -res_tr_update
        data.res_rot_score = -res_rot_update
        data.res_chi_score = -res_chi_update
        data.res_loss_weight = torch.ones(data['receptor'].pos.shape[0],1).float() * (lig_tr_update_norm<6.)
        data.frame_t = torch.tensor(frame_t)
        data.frame_t_tau = torch.tensor(frame_t_tau)
        data.frame_tau = torch.tensor(tau)

        if self.use_history:

            max_his_frame =  10
            max_his_center=150
            if self.finetune:
                max_his_frame =  1
                max_his_center=1
            his_indexes = range(frame_t, -1, -self.tau)
            # his_indexes = range(frame_t, -1, -10)
            data["ligand"].history_pos = torch.stack([data["ligand"].lig_pos_traj[i] for i in his_indexes[:max_his_frame]],dim=0)
            device = data["ligand"].history_pos.device
            T = data["ligand"].history_pos.shape[0]
            if T< max_his_frame:
                # Front-padding with zeros and create mask
                padding = torch.zeros((max_his_frame - T,data["ligand"].history_pos.shape[1], 3), dtype=data["ligand"].history_pos.dtype).to(device)
                padded = torch.cat([padding, data["ligand"].history_pos], dim=0)
                mask = torch.cat([torch.zeros(max_his_frame - T), torch.ones(T)]).bool()
            else:
                padded = data["ligand"].history_pos
                mask = torch.ones(T).bool()
           
            data["ligand"].history_pos = padded.permute(1,0,2)
            data["ligand"].history_mask = mask.unsqueeze(0).to(device)
            

            
        ca_lig_cross_distances = torch.cdist(data['receptor'].pos,data['ligand'].pos)
        ca_lig_cross_distances_diff = (orig_ca_lig_cross_distances - ca_lig_cross_distances).abs()

        cutoff_mask = (orig_ca_lig_cross_distances < 15.0).float()
        score = 0.25 * ((ca_lig_cross_distances_diff<0.5).float()
                        + (ca_lig_cross_distances_diff<1.0).float()
                        + (ca_lig_cross_distances_diff<2.0).float()
                        + (ca_lig_cross_distances_diff<4.0).float())
        ca_lig_cross_lddt =  (score * cutoff_mask).sum() / cutoff_mask.sum()
        data.lddt = ca_lig_cross_lddt[None,None]
        # print(data.name,data.lddt)
        
        if "affinity" in data: data.affinity = data.affinity[:,None] #* data.lddt

        ## delete unuseful vars
        del data["ligand"].torsional_angles, data["ligand"].lig_pos_traj
        del data["receptor"].N_CA_C_coords_traj, data['receptor'].chis_traj, data['receptor'].chi_masks_traj 
        del data[('receptor', 'rec_contact', 'receptor')]

        return data

class FinetuneTransform(BaseTransform):
    def __init__(self, all_atom=False, tau=10, frame_t=0):
        super().__init__()
        self.tau = tau
        self.frame_t = frame_t
        self.all_atom = all_atom
    def __call__(self, data):
        t=0.0
        t_tr, t_rot, t_tor, t_res_tr, t_res_rot, t_res_chi = t, t, t, t, t, t
        set_time(data, t_tr, t_rot, t_tor, t_res_tr, t_res_rot, t_res_chi, 1, self.all_atom, device=None)
        data.frame_tau = torch.tensor(self.tau)
        data.frame_t = torch.tensor(self.frame_t)
        his_index=[0]

        data['ligand'].history_pos = torch.stack([data["ligand"].lig_pos_traj[i] for i in his_index],dim=1)
        data['ligand'].history_mask = torch.ones(1,len(his_index)).bool()

        del data["ligand"].torsional_angles, data["ligand"].lig_pos_traj
        del data["receptor"].N_CA_C_coords_traj, data['receptor'].chis_traj, data['receptor'].chi_masks_traj 
        del data[('receptor', 'rec_contact', 'receptor')]

        return data

class PDBBindMD(Dataset):
    MAP_SIZE = 128*(1024*1024*1024)  # 128GB for lmdb dataset
    def __init__(self, root, transform=None, info=None, cache_path='data/cache', split_path='data/', limit_complexes=0,
                 receptor_radius=30, num_workers=1, c_alpha_max_neighbors=None, popsize=15, maxiter=15,
                 matching=True, keep_original=False, max_lig_size=None, remove_hs=False, num_conformers=1, center_ligand=False, all_atoms=False,
                 atom_radius=5, atom_max_neighbors=None, esm_embeddings_path=None, require_ligand=False, require_receptor=False,
                 ligands_list=None, protein_path_list=None, ligand_descriptions=None, name_list=None, keep_local_structures=False, use_existing_cache=True, inference=False, koff_csv=None):

        super(PDBBindMD, self).__init__(root, transform)
        self.pdbbind_dir = root
        self.info = info
        self.parallel_count = 2000
        self.max_lig_size = max_lig_size
        self.split_path = split_path
        self.limit_complexes = limit_complexes
        self.receptor_radius = receptor_radius
        self.num_workers = num_workers
        self.c_alpha_max_neighbors = c_alpha_max_neighbors
        self.remove_hs = remove_hs
        self.esm_embeddings_path = esm_embeddings_path
        self.require_ligand = require_ligand
        self.require_receptor = require_receptor
        self.protein_path_list = protein_path_list
        self.name_list = name_list # pdb id 
        self.ligand_descriptions = ligand_descriptions
        self.keep_local_structures = keep_local_structures

        self.inference = inference
        if matching or protein_path_list is not None and ligand_descriptions is not None:
            cache_path += '_torsion'
        if all_atoms:
            cache_path += '_allatoms'
        receptor_radius_fix=30
        c_alpha_max_neighbors_fix=10
        self.receptor_radius = receptor_radius_fix
        self.c_alpha_max_neighbors = c_alpha_max_neighbors_fix
        self.full_cache_path = os.path.join(cache_path, f'limit{self.limit_complexes}'
                                                        f'_INDEX{os.path.splitext(os.path.basename(self.split_path))[0]}'
                                                        f'_maxLigSize{self.max_lig_size}_H{int(not self.remove_hs)}'
                                                        f'_recRad{receptor_radius_fix}_recMax{c_alpha_max_neighbors_fix}'
                                            + ('' if not all_atoms else f'_atomRad{atom_radius}_atomMax{atom_max_neighbors}')
                                            + ('' if not matching or num_conformers == 1 else f'_confs{num_conformers}')
                                            + ('' if self.esm_embeddings_path is None else f'_esmEmbeddings')
                                            + ('' if not keep_local_structures else f'_keptLocalStruct')
                                            + ('' if protein_path_list is None or ligand_descriptions is None else str(binascii.crc32(''.join(ligand_descriptions + protein_path_list).encode()))))
        self.popsize, self.maxiter = popsize, maxiter
        self.matching, self.keep_original = matching, keep_original
        self.num_conformers = num_conformers
        self.center_ligand = center_ligand
        self.all_atoms = all_atoms
        self.atom_radius, self.atom_max_neighbors = atom_radius, atom_max_neighbors



        self.use_lmdb=True
        if self.use_lmdb:
            self.db_conn=None
            self.heterographs_path = os.path.join(self.full_cache_path, "heterographs.lmdb")
            self.rdkit_ligands_path = os.path.join(self.full_cache_path, "rdkit_ligands.lmdb")
            if self.require_receptor or self.inference: self.receptor_pdbs_path = os.path.join(self.full_cache_path, f"receptor_pdbs.lmdb")
            self._load_structures(use_existing_cache,require_ligand,protein_path_list,ligand_descriptions)
            
        else:
            if (not use_existing_cache) or (not os.path.exists(os.path.join(self.full_cache_path, f"heterographs.pkl"))\
                    or (require_ligand and not os.path.exists(os.path.join(self.full_cache_path, "rdkit_ligands.pkl")))):
                os.makedirs(self.full_cache_path, exist_ok=True)
                if protein_path_list is None or ligand_descriptions is None:
                    self.preprocessing()
                else:
                    self.inference_preprocessing()

            print('loading data from memory: ', os.path.join(self.full_cache_path, "heterographs.pkl"))

            
            with open(os.path.join(self.full_cache_path, f"heterographs.pkl"), 'rb') as f:
                self.complex_graphs = pickle.load(f)
            if require_ligand:
                with open(os.path.join(self.full_cache_path, f"rdkit_ligands.pkl"), 'rb') as f:
                    self.rdkit_ligands = pickle.load(f)
            if require_receptor:
                with open(os.path.join(self.full_cache_path, f"receptor_pdbs.pkl"), 'rb') as f:
                    self.receptor_pdbs = pickle.load(f)
            print_statistics(self.complex_graphs)

        if koff_csv is not None:
            df_koff = pd.read_csv(koff_csv)
            self.koff_dict = {row['ligand name'].split(".mol")[0]: row['-log(koff)'] for _, row in df_koff.iterrows()}
            seen=set()
            self.db_ids = [x for x in self.db_ids if (prefix := x.rsplit("_", 1)[0]) in self.koff_dict.keys() and not (prefix in seen or seen.add(prefix))]
        else:
            self.koff_dict = None

    def _load_structures(self, use_existing_cache,require_ligand,protein_path_list,ligand_descriptions):
        if (not use_existing_cache) or (not os.path.exists(self.heterographs_path)\
                or (require_ligand and not os.path.exists(self.rdkit_ligands_path))):
            if os.path.exists(self.heterographs_path):
                os.unlink(self.heterographs_path)
            if os.path.exists(self.rdkit_ligands_path):
                os.unlink(self.rdkit_ligands_path)
            if (self.require_receptor or self.inference) and os.path.exists(self.receptor_pdbs_path):
                os.unlink(self.receptor_pdbs_path)
            os.makedirs(self.full_cache_path, exist_ok=True)
            if protein_path_list is None or ligand_descriptions is None:
                self.preprocessing()
            else:
                self.inference_preprocessing()

        with open(self.heterographs_path + '-ids', 'rb') as f:
            self.db_ids = pickle.load(f)
        print("Loaded", self.heterographs_path)
        
    def _connect_db(self,structure_cache_path):
        if self.db_conn is not None:
            return
        self.db_conn = lmdb.open(
            structure_cache_path,
            map_size=self.MAP_SIZE,
            create=False,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )

    def get_structure(self, id, structure_cache_path):
        self._connect_db(structure_cache_path)
        with self.db_conn.begin() as txn:
            return pickle.loads(txn.get(id.encode()))
    
    def get_structure_monomer(self, id, structure_cache_path):
        db_conn = lmdb.open(
            structure_cache_path,
            map_size=self.MAP_SIZE,
            create=False,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        
        with db_conn.begin() as txn:
            return pickle.loads(txn.get(id.encode()))
        
    def save_lmdb(self, structure_cache_path, data_list, data_id_list=None):
        db_conn = lmdb.open(
            structure_cache_path,
            map_size = self.MAP_SIZE,
            create=True,
            subdir=False,
            readonly=False,
        )
        ids = []
        for i, data in tqdm(enumerate(data_list), total=len(data_list),desc='Write to LMDB'):
            if data is None:
                continue
            try:
                key = data_id_list[i] if data_id_list is not None else data['name']
                key = str(key) 
                value = pickle.dumps(data) 

                with db_conn.begin(write=True) as txn:
                    txn.put(key.encode('utf-8'), value)

                ids.append(key) 

            except Exception as e:
                print(f"Warning: Failed to write {key}, skipping. Error: {e}")
                continue 

        db_conn.sync()  
        db_conn.close() 

        with open(structure_cache_path + '-ids', 'wb') as f:
            pickle.dump(ids, f)
        print("saved", structure_cache_path)

    def len(self):
        if not self.use_lmdb:
            return len(self.complex_graphs)
        else:
            return len(self.db_ids)


    def get(self, idx):
        total_length = len(self)
    
        if idx >= total_length or idx < 0:
            raise IndexError(f"Index {idx} out of range! Dataset size: {total_length}")
        if self.use_lmdb:
            ## TODO get the (idx[1] idex[100]) as item 
            id = self.db_ids[idx] # 
            complex_graph = self.get_structure(id, self.heterographs_path)
        else:
            complex_graph = copy.deepcopy(self.complex_graphs[idx])

     
        if self.require_ligand:
            complex_graph.mol = self.get_structure_monomer(id, self.rdkit_ligands_path) if self.use_lmdb else copy.deepcopy(self.rdkit_ligands[idx])
            # complex_graph.mol = copy.deepcopy(self.rdkit_ligands[idx])
        if self.require_receptor:
            complex_graph.rec_pdb = self.get_structure_monomer(id, self.receptor_pdbs_path) if self.use_lmdb else copy.deepcopy(self.receptor_pdbs[idx])
        if self.koff_dict is not None:
            complex_graph.koff = torch.tensor([self.koff_dict.get(complex_graph.name.rsplit("_",1)[0], float('nan'))])
        return complex_graph

    def process_one_batch(self,param):
        complex_names,lm_embeddings_chains,i = param
        if isinstance(lm_embeddings_chains, str):
            with open(lm_embeddings_chains,'rb') as f:
                lm_embeddings_chains = pickle.load(f)
        print(len(lm_embeddings_chains))
        complex_graphs, rdkit_ligands = [], []
        for idx in tqdm(range(len(complex_names))):
            t = self.get_complex((complex_names[idx], None, lm_embeddings_chains[idx], None, None, None))
            complex_graphs.extend(t[0])
            rdkit_ligands.extend(t[1])
        

        with open(os.path.join(self.full_cache_path, f"heterographs{i}.pkl"), 'wb') as f:
            pickle.dump((complex_graphs), f)
        with open(os.path.join(self.full_cache_path, f"rdkit_ligands{i}.pkl"), 'wb') as f:
            pickle.dump((rdkit_ligands), f)

    def preprocessing(self):
        print(f'Processing complexes from [{self.split_path}] and saving it to [{self.full_cache_path}]')
        complex_names_all = read_strings_from_txt(self.split_path) # TODO  name should be  extend to [[pdbid_PL1_s1, pdbid_PL1_s2 ..], [pdbid_PL2_s1,pdbid_PL2_s2]]
        if self.limit_complexes is not None and self.limit_complexes != 0: # pass
            complex_names_all = complex_names_all[:self.limit_complexes]
        print(f'Loading {len(complex_names_all)} complexes.')

        if self.esm_embeddings_path is not None:
            id_to_embeddings = torch.load(self.esm_embeddings_path)
            chain_embeddings_dictlist = defaultdict(list)
            for key, embedding in id_to_embeddings.items():
                key_name = key.split('_chain_')[0]
                if key_name in complex_names_all:
                    chain_embeddings_dictlist[key_name].append(embedding)
            lm_embeddings_chains_all = []
            for name in complex_names_all:
                lm_embeddings_chains_all.append(chain_embeddings_dictlist[name])
        else:
            lm_embeddings_chains_all = [None] * len(complex_names_all)
        # lm_embeddingst_chains_all = None
        if self.num_workers > 1:
            # running preprocessing in parallel on multiple workers and saving the progress every self.parallel_count complexes
            lm_embeddings_chains = None
            for i in range(len(complex_names_all)//self.parallel_count+1):
                if os.path.exists(os.path.join(self.full_cache_path, f'lm_embeddings_chains_{i}.pkl')):
                    continue
                lm_embeddings_chains = lm_embeddings_chains_all[self.parallel_count*i:self.parallel_count*(i+1)]
                # if all(x is None for x in lm_embeddings_chains):
                #     continue
                with open(os.path.join(self.full_cache_path, f'lm_embeddings_chains_{i}.pkl'), 'wb') as f:
                    pickle.dump(lm_embeddings_chains, f)
            del lm_embeddings_chains_all, lm_embeddings_chains
            params = []
            for i in range(len(complex_names_all)//self.parallel_count+1):
                if os.path.exists(os.path.join(self.full_cache_path, f"heterographs{i}.pkl")):
                    continue
                complex_names = complex_names_all[self.parallel_count*i:self.parallel_count*(i+1)]
                params.append((complex_names,os.path.join(self.full_cache_path, f'lm_embeddings_chains_{i}.pkl'),i))
            print('params',len(params))
            p = Pool(self.num_workers) 

            # key operation
            p.map(self.process_one_batch, params)
            p.close()

            complex_graphs_all = []
            for i in range(len(complex_names_all)//self.parallel_count+1):
                with open(os.path.join(self.full_cache_path, f"heterographs{i}.pkl"), 'rb') as f:
                    l = pickle.load(f)
                    complex_graphs_all.extend(l)

            rdkit_ligands_all = []
            for i in range(len(complex_names_all) // self.parallel_count + 1):
                with open(os.path.join(self.full_cache_path, f"rdkit_ligands{i}.pkl"), 'rb') as f:
                    l = pickle.load(f)
                    rdkit_ligands_all.extend(l)


            if self.use_lmdb:
                self.save_lmdb(self.heterographs_path, complex_graphs_all)
                self.save_lmdb(self.rdkit_ligands_path, rdkit_ligands_all, data_id_list=[data["name"] for data in complex_graphs_all])
            else:
                with open(os.path.join(self.full_cache_path, f"rdkit_ligands.pkl"), 'wb') as f:
                    pickle.dump((rdkit_ligands_all), f)
                with open(os.path.join(self.full_cache_path, f"heterographs.pkl"), 'wb') as f:
                    pickle.dump((complex_graphs_all), f)
        else:
            complex_graphs, rdkit_ligands = [], []
            receptor_pdbs = []
            wrong_list=[]
            start_idx=0
            if os.path.exists(self.full_cache_path+"/already_ids.txt"):
                with open(self.full_cache_path+"/already_ids.txt", "r") as f:
                    already_pro_ids = [line.strip() for line in f.readlines()]
                start_idx = len(already_pro_ids)
                
                already_pro_ids_set = set(already_pro_ids)
                complex_names_all = [item for item in complex_names_all if item not in already_pro_ids_set]
                print(f"already : remain = {len(already_pro_ids_set)} : {len(complex_names_all)}")
            with tqdm(total=len(complex_names_all), desc='loading complexes') as pbar:
                for idx, t in enumerate(map(self.get_complex, zip(complex_names_all, [None] * len(complex_names_all), lm_embeddings_chains_all if self.esm_embeddings_path is not None else [None] * len(complex_names_all), [None] * len(complex_names_all), [None] * len(complex_names_all), [None] * len(complex_names_all)))):
                    if len(t[0])==0 or any(i.shape !=  t[0][0]["ligand"].lig_pos_traj[0].shape for i in t[0][0]["ligand"].lig_pos_traj):
                        wrong_list.append(t[0][0]['name'])
                        print("Trajectory shape is not equal ",t[0][0]['name'])
                        with open(self.full_cache_path+"/unalign_lig_traj_wrong_ids.txt", "a") as f:
                            f.write(f"{wrong_list[-1]}\n")
                        continue
                        
                    complex_graphs.extend(t[0])
                    rdkit_ligands.extend(t[1])
                    if self.require_receptor or self.inference: receptor_pdbs.extend(t[2])

                    idx1= start_idx + len(complex_graphs)-1
                    # idx1= start_idx + idx
                    if (idx1+1) %200==0:
                        
                        print( f"saving heterographs_{1+idx1}.pkl")
                        with open(os.path.join(self.full_cache_path, f"heterographs_{1+idx1}.pkl"), 'wb') as f:
                            pickle.dump((complex_graphs[-200:]), f)
                        with open(os.path.join(self.full_cache_path, f"rdkit_ligands_{1+idx1}.pkl"), 'wb') as f:
                            pickle.dump((rdkit_ligands[-200:]), f)
                        if self.require_receptor or self.inference:
                            with open(os.path.join(self.full_cache_path, f"receptor_pdbs_{1+idx1}.pkl"), 'wb') as f:
                                pickle.dump((receptor_pdbs[-200:]), f)
                        with open(self.full_cache_path+"/already_ids.txt", "a") as f:
                            f.writelines(f"{line['name']}\n" for line in complex_graphs[-200:])
                    pbar.update()
                    
                    

            if self.use_lmdb:
                print("wrong list of unalignment lig traj", wrong_list)
                with open(os.path.join(self.full_cache_path, "heterographs.pkl"), 'wb') as f:
                    pickle.dump((complex_graphs), f)
                with open(os.path.join(self.full_cache_path, "rdkit_ligands.pkl"), 'wb') as f:

                    pickle.dump((rdkit_ligands), f)

                self.save_lmdb(self.heterographs_path, complex_graphs)
                id_list = [data["name"] for data in complex_graphs]
                # if len(id_list) != len(rdkit_ligands):
                #     print(len(id_list), len(rdkit_ligands))
                #     breakpoint()
                self.save_lmdb(self.rdkit_ligands_path, rdkit_ligands, data_id_list=id_list)

                if self.require_receptor or self.inference:
                    with open(os.path.join(self.full_cache_path, "receptor_pdbs.pkl"), 'wb') as f:
                        pickle.dump((receptor_pdbs), f)
                    self.save_lmdb(self.receptor_pdbs_path, receptor_pdbs, data_id_list=id_list)


    def get_complex(self, par):
        name, protein_path, lm_embedding_chains, ligand, receptor_pdb, ligand_description = par
        if not os.path.exists(os.path.join(self.pdbbind_dir, name.rsplit('_', 1)[0])) and ligand is None:
            print("Folder not found", os.path.join(self.pdbbind_dir, name))
            return [], [], []
        
        if ligand is not None:
            rec_model = parse_pdb_from_path(protein_path)
            dynamic_rec_model_list = None
            ligs = [ligand]
        else:
            try:
                rec_model, dynamic_rec_model_list, ligs, lig_initial = parse_receptor(name, self.pdbbind_dir, remove_hs=False)
            except Exception as e:
                print(f'Extract Pro and lig trajectory, Skipping {name} because of the error:')
                print(e)
                return [], [], []
            # TODO ligs = read_modl
            

        rec_pdbs = [receptor_pdb] if receptor_pdb is not None else [rec_model]
        complex_graphs = []
        ligand_output= []
        failed_indices = []
        for i, lig in enumerate([ligs[0]]):
            if self.max_lig_size is not None and lig.GetNumHeavyAtoms() > self.max_lig_size:
                print(f'Ligand with {lig.GetNumHeavyAtoms()} heavy atoms is larger than max_lig_size {self.max_lig_size}. Not including {name} in preprocessed data.')
                continue
            complex_graph = HeteroData()
            complex_graph.name = name
            if self.info is not None:
                complex_graph.affinity = torch.tensor(self.info.loc[self.info['name']==name,'affinity'].values[[0]]).float()
                complex_graph.gap_masks = torch.tensor([[int(x)] for x in self.info.loc[self.info['name']==name,'gap_mask'].values[0]]).float()
            
            try:
                # 1. Ligand Graph Construction
                get_lig_graph_with_matching(lig, complex_graph, self.popsize, self.maxiter, False, self.keep_original,
                                self.num_conformers, remove_hs=self.remove_hs)
                # 1.1 get ligand trjectory position
                
                lig_trj = ligs
                if self.remove_hs: lig_trj = [RemoveHs(mol_) for mol_ in lig_trj] # removeHs would cause some frame cannot del same amount of H 
                
                lig_pos_traj = [torch.from_numpy(mol.GetConformer().GetPositions()).float() for mol in lig_trj]
                complex_graph["ligand"].lig_pos_traj = lig_pos_traj

                complex_graph["ligand"].torsional_angles = [get_tosional_angle(complex_graph, pos=traj_i) for traj_i in complex_graph["ligand"].lig_pos_traj]

                # 2. Receptor Structure Information:
                rec, rec_coords, c_alpha_coords, n_coords, c_coords, chis, chi_masks, lm_embeddings = extract_receptor_structure(copy.deepcopy(rec_model), lig, lm_embedding_chains=lm_embedding_chains)
                rec_pdbs = [rec]
                if lm_embeddings is not None and len(c_alpha_coords) != len(lm_embeddings):
                    print(f'LM embeddings for complex {name} did not have the right length for the protein. Skipping {name}.')
                    print(len(c_alpha_coords),len(lm_embeddings))
                    failed_indices.append(i)
                    continue
                # 3. Receptor Graph Construction
                get_rec_graph(name,rec, dynamic_rec_model_list, rec_coords, c_alpha_coords, n_coords, c_coords, chis, chi_masks, complex_graph, rec_radius=self.receptor_radius,
                                c_alpha_max_neighbors=self.c_alpha_max_neighbors, all_atoms=self.all_atoms,
                                atom_radius=self.atom_radius, atom_max_neighbors=self.atom_max_neighbors, remove_hs=self.remove_hs, lm_embeddings=lm_embeddings)

            except Exception as e:
                print(f'Skipping {name} because of the error:')
                print(e)
                failed_indices.append(i)
                continue
            
            # Center the positions
            protein_center = torch.mean(complex_graph['receptor'].pos, dim=0, keepdim=True)
            complex_graph['receptor'].pos -= protein_center
            complex_graph['receptor'].lf_3pts -= protein_center[None,...]
            # Center the trajectory
            protein_center_array = protein_center.numpy()
            for j in range(len(complex_graph["receptor"].N_CA_C_coords_traj)):
                complex_graph['receptor'].N_CA_C_coords_traj[j]-=protein_center_array

                
            if self.all_atoms:
                complex_graph['atom'].pos -= protein_center

            if not self.center_ligand:
                if (not self.matching) or self.num_conformers == 1:
                    complex_graph['ligand'].pos -= protein_center

                else:
                    for p in complex_graph['ligand'].pos:
                        p -= protein_center
                # center traj
                for i in range(len(complex_graph['ligand'].lig_pos_traj)):
                    complex_graph['ligand'].lig_pos_traj[i] -= protein_center
            else:
                if (not self.matching) or self.num_conformers == 1:
                    complex_graph['ligand'].pos -= complex_graph['ligand'].pos.mean(0,keepdim=True)
                else:
                    for p in complex_graph['ligand'].pos:
                        p -= p.mean(0,keepdim=True)
                                # center traj
                lig_center = complex_graph['ligand'].pos.mean(0,keepdim=True)
                for i in range(len(complex_graph['ligand'].lig_pos_traj)):
                    complex_graph['ligand'].lig_pos_traj[i] -= lig_center

            complex_graph.original_center = protein_center
            complex_graphs.append(complex_graph)
            ligand_output.append(ligs[0])


        for idx_to_delete in sorted(failed_indices, reverse=True):
            # del ligs[idx_to_delete]
            del rec_pdbs[idx_to_delete]
        return complex_graphs, ligand_output, rec_pdbs

    def inference_preprocessing(self):
        ligands_list = []
        receptors_list = []
        print('Reading molecules and generating local structures with RDKit')
        failed_ligand_indices = []
        for idx, ligand_description in tqdm(enumerate(self.ligand_descriptions)):
            try:
                mol = MolFromSmiles(ligand_description)  # check if it is a smiles or a path
                if mol is not None:
                    mol = AddHs(mol)
                    generate_conformer(mol)
                    ligands_list.append(mol)
                else:
                    mol = read_molecule(ligand_description, remove_hs=False, sanitize=True)
                    if mol is None:
                        raise Exception('RDKit could not read the molecule ', ligand_description)
                    if not self.keep_local_structures:
                        mol.RemoveAllConformers()
                        mol = AddHs(mol)
                        generate_conformer(mol)
                    ligands_list.append(mol)
            except Exception as e:
                print('Failed to read molecule ', ligand_description, ' We are skipping it. The reason is the exception: ', e)
                failed_ligand_indices.append(idx)
                continue
            if '.pdb' in self.protein_path_list[idx]:
                receptor_pdb = PDBParser(QUIET=True).get_structure('pdb', self.protein_path_list[idx])
            elif 'cif' in self.protein_path_list[idx]:
                receptor_pdb = MMCIFParser().get_structure('cif', self.protein_path_list[idx])
            receptors_list.append(receptor_pdb)
        for index in sorted(failed_ligand_indices, reverse=True):
            del self.protein_path_list[index]
            del self.ligand_descriptions[index]
            del self.name_list[index]

        if self.esm_embeddings_path is not None:
            print('Reading language model embeddings.')
            lm_embeddings_chains_all = []
            if not os.path.exists(self.esm_embeddings_path): raise Exception('ESM embeddings path does not exist: ',self.esm_embeddings_path)
            for protein_path in self.protein_path_list:
                embeddings_paths = sorted(glob.glob(os.path.join(self.esm_embeddings_path, os.path.basename(protein_path)) + '*'))
                lm_embeddings_chains = []
                for embeddings_path in embeddings_paths:
                    lm_embeddings_chains.append(torch.load(embeddings_path)['representations'][33])
                lm_embeddings_chains_all.append(lm_embeddings_chains)
        else:
            lm_embeddings_chains_all = [None] * len(self.protein_path_list)
        print('Generating graphs for ligands and proteins')
        if self.num_workers > 1:
            # running preprocessing in parallel on multiple workers and saving the progress every self.parallel_count complexes
            for i in range(len(self.protein_path_list)//self.parallel_count+1):
                if os.path.exists(os.path.join(self.full_cache_path, f"heterographs{i}.pkl")):
                    continue
                protein_paths_chunk = self.protein_path_list[self.parallel_count*i:self.parallel_count*(i+1)]
                ligand_description_chunk = self.ligand_descriptions[self.parallel_count*i:self.parallel_count*(i+1)]
                ligands_chunk = ligands_list[self.parallel_count * i:self.parallel_count * (i + 1)]
                lm_embeddings_chains = lm_embeddings_chains_all[self.parallel_count*i:self.parallel_count*(i+1)]
                complex_graphs, rdkit_ligands = [], []
                if self.num_workers > 1:
                    p = Pool(self.num_workers, maxtasksperchild=1)
                    p.__enter__()
                with tqdm(total=len(protein_paths_chunk), desc=f'loading complexes {i}/{len(protein_paths_chunk)//self.parallel_count+1}') as pbar:
                    map_fn = p.imap_unordered if self.num_workers > 1 else map
                    for t in map_fn(self.get_complex, zip(protein_paths_chunk, lm_embeddings_chains, ligands_chunk,ligand_description_chunk)):
                        complex_graphs.extend(t[0])
                        rdkit_ligands.extend(t[1])
                        pbar.update()
                if self.num_workers > 1: p.__exit__(None, None, None)

                with open(os.path.join(self.full_cache_path, f"heterographs{i}.pkl"), 'wb') as f:
                    pickle.dump((complex_graphs), f)
                with open(os.path.join(self.full_cache_path, f"rdkit_ligands{i}.pkl"), 'wb') as f:
                    pickle.dump((rdkit_ligands), f)

            complex_graphs_all = []
            for i in range(len(self.protein_path_list)//self.parallel_count+1):
                with open(os.path.join(self.full_cache_path, f"heterographs{i}.pkl"), 'rb') as f:
                    l = pickle.load(f)
                    complex_graphs_all.extend(l)
            with open(os.path.join(self.full_cache_path, f"heterographs.pkl"), 'wb') as f:
                pickle.dump((complex_graphs_all), f)

            rdkit_ligands_all = []
            for i in range(len(self.protein_path_list) // self.parallel_count + 1):
                with open(os.path.join(self.full_cache_path, f"rdkit_ligands{i}.pkl"), 'rb') as f:
                    l = pickle.load(f)
                    rdkit_ligands_all.extend(l)
            with open(os.path.join(self.full_cache_path, f"rdkit_ligands.pkl"), 'wb') as f:
                pickle.dump((rdkit_ligands_all), f)
        else:
            complex_graphs, rdkit_ligands, receptor_pdbs = [], [], []
            with tqdm(total=len(self.protein_path_list), desc='loading complexes') as pbar:
                for t in map(self.get_complex, zip(self.name_list, self.protein_path_list, lm_embeddings_chains_all, ligands_list, receptors_list, self.ligand_descriptions)):
                    complex_graphs.extend(t[0])
                    rdkit_ligands.extend(t[1])
                    receptor_pdbs.extend(t[2])
                    pbar.update()
            with open(os.path.join(self.full_cache_path, "heterographs.pkl"), 'wb') as f:
                pickle.dump((complex_graphs), f)
            with open(os.path.join(self.full_cache_path, "rdkit_ligands.pkl"), 'wb') as f:
                pickle.dump((rdkit_ligands), f)
            with open(os.path.join(self.full_cache_path, "receptor_pdbs.pkl"), 'wb') as f:
                pickle.dump((receptor_pdbs), f)

def read_mol(pdbbind_dir, name, remove_hs=False):
    lig = None
    for file in os.listdir(os.path.join(pdbbind_dir, name)):
        if file.endswith(".sdf"):
            lig = read_molecule(os.path.join(pdbbind_dir, name, file), remove_hs=remove_hs, sanitize=True)
            if lig is None and os.path.exists(os.path.join(pdbbind_dir, name, file[:-4] + ".mol2")):  # read mol2 file if sdf file cannot be sanitized
                print('Using the .sdf file failed. We found a .mol2 file instead and are trying to use that.')
                lig = read_molecule(os.path.join(pdbbind_dir, name, file[:-4] + ".mol2"), remove_hs=remove_hs, sanitize=True)
        if lig is not None:
            break
    return lig


def read_mols(pdbbind_dir, name, remove_hs=False):
    ## TODO: load ligands
    ligs = []
    for file in os.listdir(os.path.join(pdbbind_dir, name)):
        if file.endswith(".sdf") and 'rdkit' not in file:
            lig = read_molecule(os.path.join(pdbbind_dir, name, file), remove_hs=remove_hs, sanitize=True)
            # lig = read_molecule(os.path.join(pdbbind_dir, name, "window_200", "Pro_lig1", "ligand0.sdf"), remove_hs=remove_hs, sanitize=True)
            if '.' in MolToSmiles(lig):
                continue
            if lig is None and os.path.exists(os.path.join(pdbbind_dir, name, file[:-4] + ".mol2")):  # read mol2 file if sdf file cannot be sanitized
                print('Using the .sdf file failed. We found a .mol2 file instead and are trying to use that.')
                lig = read_molecule(os.path.join(pdbbind_dir, name, file[:-4] + ".mol2"), remove_hs=remove_hs, sanitize=True)
            if lig is not None:
                ligs.append(lig)
    return ligs

def print_statistics(complex_graphs):
    statistics = ([], [], [], [])

    for complex_graph in complex_graphs:
        lig_pos = complex_graph['ligand'].pos if torch.is_tensor(complex_graph['ligand'].pos) else complex_graph['ligand'].pos[0]
        radius_protein = torch.max(torch.linalg.vector_norm(complex_graph['receptor'].pos, dim=1))
        molecule_center = torch.mean(lig_pos, dim=0)
        radius_molecule = torch.max(
            torch.linalg.vector_norm(lig_pos - molecule_center.unsqueeze(0), dim=1))
        distance_center = torch.linalg.vector_norm(molecule_center)
        statistics[0].append(radius_protein)
        statistics[1].append(radius_molecule)
        statistics[2].append(distance_center)
        if "rmsd_matching" in complex_graph:
            statistics[3].append(complex_graph.rmsd_matching)
        else:
            statistics[3].append(0)

    name = ['radius protein', 'radius molecule', 'distance protein-mol', 'rmsd matching']
    print('Number of complexes: ', len(complex_graphs))
    for i in range(4):
        array = np.asarray(statistics[i])
        print(f"{name[i]}: mean {np.mean(array)}, std {np.std(array)}, max {np.max(array)}")



def construct_loader(args, t_to_sigma, no_parallel=False):
    transform = NoiseTransform(t_to_sigma=t_to_sigma, no_torsion=args.no_torsion,
                               all_atom=args.all_atoms,tau=args.tau,use_history=args.use_history, direction_pred=getattr(args, 'direction_pred', False), finetune=getattr(args, 'finetune', False))
    if args.finetune:
        transform = FinetuneTransform(all_atom=args.all_atoms,tau=args.tau)
    
    common_args = {'transform': transform, 'root': args.data_dir, 'limit_complexes': args.limit_complexes,
                   'receptor_radius': args.receptor_radius,
                   'c_alpha_max_neighbors': args.c_alpha_max_neighbors,
                   'remove_hs': args.remove_hs, 'max_lig_size': args.max_lig_size,
                   'matching': not args.no_torsion, 'popsize': args.matching_popsize, 'maxiter': args.matching_maxiter,
                   'num_workers': args.num_workers, 'all_atoms': args.all_atoms,
                   'atom_radius': args.atom_radius, 'atom_max_neighbors': args.atom_max_neighbors,
                   'esm_embeddings_path': args.esm_embeddings_path}
    # TODO: make a info path, but now just use None
    info=pd.read_csv(args.info_path,dtype={'gap_mask':str}) if args.info_path is not None else None
    # info = None
    common_args["matching"]=False # don't matching with rdkit.graph
    train_dataset = PDBBindMD(info=info, cache_path=args.cache_path, split_path=args.split_train, keep_original=True,
                            num_conformers=args.num_conformers, koff_csv=args.koff_train_csv, **common_args)

    val_dataset = PDBBindMD(info=info,cache_path=args.cache_path, split_path=args.split_val, keep_original=True, koff_csv=args.koff_val_csv, **common_args)
    if not args.run_name.startswith("demo_overfit"):
        train_dataset.db_ids = [x for x in train_dataset.db_ids if x not in val_dataset.db_ids]
    
    ligand_names = []
    try:
        for x in train_dataset.complex_graphs:
            name = x.name
            # if '_' in name:
            #     ligand_names.append(name.split('_')[1])
            # else:
            ligand_names.append(name)
    except:
        ligand_names = train_dataset.db_ids
    ligand_names = pd.Series(ligand_names)
    ligand_count = ligand_names.map(ligand_names.value_counts())
    sample_weight = (1./ligand_count).tolist()
    sampler = WeightedRandomSampler(sample_weight, len(sample_weight), replacement=True)

    loader_class = DataListLoader if (torch.cuda.is_available() and not no_parallel) else DataLoader
    train_loader = loader_class(dataset=train_dataset, sampler=sampler, batch_size=args.batch_size, num_workers=args.num_dataloader_workers,drop_last=False, pin_memory=args.pin_memory)
    val_loader = loader_class(dataset=val_dataset, batch_size=args.batch_size, num_workers=args.num_dataloader_workers, shuffle=False, pin_memory=args.pin_memory)

    return train_loader, val_loader



