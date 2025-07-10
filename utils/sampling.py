import numpy as np
import copy
import torch
from torch_geometric.loader import DataLoader

from utils.diffusion_utils import modify_conformer, set_time
from utils.torsion import modify_conformer_torsion_angles
from scipy.spatial.transform import Rotation as R

from utils.affine import T
from utils.geometry import axis_angle_to_matrix
from utils.visualise import modify_pdb


from collections import deque

from utils.metad import Metadynamics 
from scipy.spatial import cKDTree


def randomize_position(data_list, no_torsion, no_random, tr_sigma_max, rot_sigma_max, tor_sigma_max, res_tr_sigma_max, res_rot_sigma_max):
    # in place modification of the list
    if not no_torsion:
        # randomize torsion angles
        for complex_graph in data_list:
            if no_random:
                torsion_updates = np.random.uniform(low=0, high=0, size=complex_graph['ligand'].edge_mask.sum())
                complex_graph.torsion_updates = torch.from_numpy(torsion_updates).float()
            else:
                torsion_updates = np.random.uniform(low=-np.pi/2, high=np.pi/2, size=complex_graph['ligand'].edge_mask.sum())
                complex_graph.torsion_updates = torch.from_numpy(torsion_updates).float()
                complex_graph['ligand'].pos = \
                    modify_conformer_torsion_angles(complex_graph['ligand'].pos,
                                                    complex_graph['ligand', 'ligand'].edge_index.T[
                                                        complex_graph['ligand'].edge_mask],
                                                    complex_graph['ligand'].mask_rotate[0], torsion_updates)

    for complex_graph in data_list:


        if not no_random:  # note for now the torsion angles are still randomised

            # randomize position
            molecule_center = torch.mean(complex_graph['ligand'].pos, dim=0, keepdim=True)
            random_rotvec = np.random.normal(loc=0, scale=0.05, size=3)
            random_rotation = R.from_rotvec(random_rotvec).as_matrix()
            random_rotation = torch.from_numpy(random_rotation).float()

            complex_graph['ligand'].pos = (complex_graph['ligand'].pos - molecule_center) @ random_rotation.T
            # base_rmsd = np.sqrt(np.sum((complex_graph['ligand'].pos.cpu().numpy() - orig_complex_graph['ligand'].pos.numpy()) ** 2, axis=1).mean())
            if 0:
                kdtree = cKDTree(complex_graph['receptor'].pos.cpu().numpy())
                distances, indices = kdtree.query(molecule_center[0].cpu().numpy(), k=20)
                idx = np.random.choice(indices)
                if 0:
                    idx = np.random.randint(len(complex_graph['receptor'].pos))
                tr_update = complex_graph['receptor'].pos[idx]# + torch.normal(mean=0, std=15.0, size=(1, 3))
            tr_update = molecule_center +  torch.normal(mean=0, std=0.5, size=(1, 3))

            complex_graph['ligand'].pos += tr_update

        if 'af2_trans' in complex_graph['receptor'].keys():
            res_tr_update = complex_graph['receptor'].af2_trans
            res_rot_update = complex_graph['receptor'].af2_rotvecs
            res_chi_update = complex_graph['receptor'].af2_chis
            res_rot_mat = axis_angle_to_matrix(res_rot_update)
            complex_graph['receptor'].lf_3pts = (complex_graph['receptor'].lf_3pts - complex_graph['receptor'].lf_3pts[:,[1],:]) @ res_rot_mat.transpose(1,2) + complex_graph['receptor'].lf_3pts[:,[1],:] + res_tr_update[:,None,:]
            complex_graph['receptor'].pos = complex_graph['receptor'].pos + res_tr_update
            complex_graph['receptor'].chis = ((complex_graph['receptor'].chis + res_chi_update) * complex_graph['receptor'].chi_masks) % (2*np.pi)
        else:
            complex_graph['receptor'].chis = (complex_graph['receptor'].chis * complex_graph['receptor'].chi_masks) % (2*np.pi)
        min_chi1 = torch.minimum(complex_graph['receptor'].chis[:,0],complex_graph['receptor'].chis[:,1])
        max_chi1 = torch.maximum(complex_graph['receptor'].chis[:,0],complex_graph['receptor'].chis[:,1])
        complex_graph['receptor'].chis[:,0] = max_chi1
        complex_graph['receptor'].chis[:,1] = min_chi1
        min_chi2 = torch.minimum(complex_graph['receptor'].chis[:,2],complex_graph['receptor'].chis[:,3])
        max_chi2 = torch.maximum(complex_graph['receptor'].chis[:,2],complex_graph['receptor'].chis[:,3])
        complex_graph['receptor'].chis[:,2] = max_chi2
        complex_graph['receptor'].chis[:,3] = min_chi2


def sampling_flow(data_list, model, inference_steps, tr_schedule, rot_schedule, tor_schedule, res_tr_schedule, res_rot_schedule, res_chi_schedule, device, t_to_sigma, model_args,
             no_random=False, ode=True, visualization_list=None, confidence_model=None, batch_size=32, step_frame=0, frame_tau=1, no_final_step_noise=False, return_per_step=False, protein_dynamic=True,
             history_pos_queue=deque(maxlen=100), tor_distri=None,SurfaceCheck=None):
    N = len(data_list)
    data_list_step = []
    dt_tr = 1.0/inference_steps
    use_metad = False
       
    out_terminate = False

    # gamma_t= np.exp(-step_frame/10)
    gamma_t = 0.5
    direction_list=[]

    """ x_t = x_0 + t (x_1- x_0)    = x_0 + t (f(x, t))"""
    for t_idx in range(0, inference_steps):

        flow_t = t_idx * dt_tr
        # flow_t = 0
        t_tr, t_rot, t_tor, t_res_tr, t_res_rot, t_res_chi = flow_t,flow_t,flow_t,flow_t,flow_t, flow_t
        dt_tr,dt_rot,dt_tor,dt_res_tr,dt_res_rot,dt_res_chi = dt_tr,dt_tr,dt_tr,dt_tr,dt_tr,dt_tr



        loader = DataLoader(data_list, batch_size=batch_size)
        new_data_list = []

        for complex_graph_batch in loader:
            b = complex_graph_batch.num_graphs
            n = complex_graph_batch['receptor'].pos.shape[0]
            complex_graph_batch = complex_graph_batch.to(device)
            if tor_distri is not None and "tor_pred" not in tor_distri:
                tor_distri["tor_pred"] = [complex_graph_batch['ligand'].torsional_angles[0].cpu().numpy()]
                tor_distri["tor_gt"] = torch.stack(complex_graph_batch['ligand'].torsional_angles).cpu().numpy()
                tor_distri["traj_gt"] = torch.stack(complex_graph_batch['ligand'].lig_pos_traj).cpu().numpy()
            complex_graph_batch.frame_tau = frame_tau * torch.ones(b).to(device)
            complex_graph_batch.frame_t =  torch.floor(complex_graph_batch.frame_tau * flow_t) + step_frame*frame_tau


            history_pos_queue.append(complex_graph_batch['ligand'].pos)
            his_index = list(range(len(history_pos_queue)-1,-1,-frame_tau))
            if len(history_pos_queue) <20:
                his_index = list(range(len(history_pos_queue)-1,-1,-2))
            complex_graph_batch['ligand'].history_pos = torch.stack([history_pos_queue[i] for i in his_index],dim=1)
            complex_graph_batch['ligand'].history_mask = torch.ones(b, len(his_index)).bool().to(device)


            set_time(complex_graph_batch, t_tr, t_rot, t_tor, t_res_tr, t_res_rot, t_res_chi, b, model_args.all_atoms, device)
            with torch.no_grad():
                lddt_pred, affinity_pred, tr_score, rot_score, tor_score, res_tr_score, res_rot_score, res_chi_score, direction_pred = model(complex_graph_batch)


            if tr_score is None:
                out_terminate = True
                print("TERMINATE: Ligand escape from protein surface")
                break
            if direction_pred is not None: direction_list.append(direction_pred)
          
            if ode:
                tr_perturb = (tr_score.cpu()) * dt_tr
                rot_perturb = (rot_score.cpu()) *dt_rot
            else:
                
                tr_z = torch.zeros((b, 3)) if no_random or (no_final_step_noise and t_idx == inference_steps - 1) \
                    else torch.normal(mean=0, std=1.0, size=(b, 3))
                tr_perturb = torch.clamp(tr_score.cpu()* dt_tr + gamma_t * np.sqrt(dt_tr) * tr_z, min=-20, max=20)
                rot_z = torch.zeros((b, 3)) if no_random or (no_final_step_noise and t_idx == inference_steps - 1) \
                    else torch.normal(mean=0, std=0.2, size=(b, 3))
                rot_perturb = rot_score.cpu() *dt_rot +  gamma_t * np.sqrt(dt_rot) * rot_z # VE SDE



            if not model_args.no_torsion:
                if  getattr(model_args, 'use_flow', False):
                    tor_x_0_hat = tor_score
                    tor_x_t = complex_graph_batch.torsion_updates
                    tor_v_t = (tor_x_t - tor_x_0_hat).div(t_tor)
                    tor_perturb = (tor_v_t * dt_tor).cpu().numpy()
                else:
                    if ode:
                        tor_perturb = (tor_score.cpu()*dt_tor).numpy()
                    else:
                        tor_z = torch.zeros(tor_score.shape) if no_random or (no_final_step_noise and t_idx == inference_steps - 1) \
                            else torch.normal(mean=0, std=1, size=tor_score.shape)
                        tor_perturb = (tor_score.cpu()* dt_tor + gamma_t * np.sqrt(dt_tor) * tor_z).numpy()
                    if 0:
                        tor_z = torch.zeros(tor_score.shape) if no_random or (no_final_step_noise and t_idx == inference_steps - 1) \
                            else torch.normal(mean=0, std=1, size=tor_score.shape)
                        tor_perturb = (tor_score.cpu() + tor_g * np.sqrt(dt_tor) * tor_z).numpy()
                    torsions_per_molecule = tor_perturb.shape[0] // b
            else:
                tor_perturb = None
            if tor_distri is not None:
                tor_distri["tor_pred"].append(tor_distri["tor_pred"][-1]+tor_perturb)

            if protein_dynamic:
                res_tr_perturb = torch.zeros((n, 3))
                res_rot_perturb = torch.zeros((n, 3))
                res_chi_perturb = res_chi_score.cpu() / (inference_steps-t_idx+inference_steps*0.25)

            else:
                res_tr_perturb = torch.zeros((n, 3))
                res_rot_perturb = torch.zeros((n, 3))
                res_chi_perturb = torch.zeros((n, 5))
                # res_chi_perturb = res_chi_score.cpu() * dt_res_chi



            res_tr_perturb = torch.clamp(res_tr_perturb, min=-20, max=20)       # safe perturb
            res_per_molecule = res_tr_perturb.shape[0] // b
        
            tor_i = 0
            res_i = 0
            for i, complex_graph in enumerate(complex_graph_batch.to('cpu').to_data_list()):
                # print(tr_perturb[i:i + 1])
                if 1:
                    new_data_list.extend([modify_conformer(complex_graph, tr_perturb[i:i + 1], rot_perturb[i:i + 1].squeeze(0),
                                                tor_perturb[tor_i:tor_i+complex_graph['ligand'].edge_mask.sum()] if not model_args.no_torsion else None,
                                                res_tr_perturb[res_i:res_i+complex_graph['receptor'].pos.shape[0]], res_rot_perturb[res_i:res_i+complex_graph['receptor'].pos.shape[0]],
                                                res_chi_perturb[res_i:res_i+complex_graph['receptor'].pos.shape[0]])])
                if 0:
                    tor_update = tor_perturb[tor_i:tor_i+complex_graph['ligand'].edge_mask.sum()]
                    tor_mask= np.zeros_like(tor_update)
                    tor_mask[0] +=1.0
                    new_data_list.extend([modify_conformer(complex_graph, 0*tr_perturb[i:i + 1], rot_perturb[i:i + 1].squeeze(0)*0,
                                                tor_update if not model_args.no_torsion else None,
                                                res_tr_perturb[res_i:res_i+complex_graph['receptor'].pos.shape[0]], res_rot_perturb[res_i:res_i+complex_graph['receptor'].pos.shape[0]],
                                                res_chi_perturb[res_i:res_i+complex_graph['receptor'].pos.shape[0]])])
                tor_i += complex_graph['ligand'].edge_mask.sum()
                res_i += complex_graph['receptor'].pos.shape[0]


            if  SurfaceCheck is not None:
                out_terminate = SurfaceCheck.is_near_surface(ligand_center=new_data_list[0]["ligand"].pos.mean(0).cpu().numpy() + new_data_list[0].original_center[0].cpu().numpy(), top_k=80,threshold=50)
                if out_terminate:               
                   print("TERMINATE: Ligand escape from protein surface")
                   break

        if out_terminate:
            break
        if 0 and len(history_pos_queue) < 11:
            new_data_list[0]["ligand"].pos = complex_graph_batch['ligand'].lig_pos_traj[len(history_pos_queue)] 
        data_list = new_data_list
        data_list_step.append(new_data_list)

    data_list_output = copy.deepcopy(data_list)

    if out_terminate:
        all_lddt_pred = torch.zeros(batch_size,1).to(device)
        all_affinity_pred = all_lddt_pred


        return data_list_output, data_list_step, all_lddt_pred, all_affinity_pred, direction_list

    all_lddt_pred = []
    all_affinity_pred = []
    loader = DataLoader(data_list, batch_size=batch_size)
    
    for complex_graph_batch in loader:
        b = complex_graph_batch.num_graphs
        t_tr, t_rot, t_tor, t_res_tr, t_res_rot, t_res_chi = [0.6] * 6
        complex_graph_batch = complex_graph_batch.to(device)
        set_time(complex_graph_batch, t_tr, t_rot, t_tor, t_res_tr, t_res_rot, t_res_chi, b, model_args.all_atoms, device)
        complex_graph_batch.frame_tau = frame_tau * torch.ones(b).to(device)
        complex_graph_batch.frame_t = torch.floor(complex_graph_batch.frame_tau * t_tr)
        complex_graph_batch['ligand'].history_pos = torch.stack([history_pos_queue[i] for i in his_index],dim=1)
        complex_graph_batch['ligand'].history_mask = torch.ones(b, len(his_index)).bool().to(device)
        with torch.no_grad():
            lddt_pred, affinity_pred, tr_score, rot_score, tor_score, res_tr_score, res_rot_score, res_chi_score, direction_pred = model(complex_graph_batch)
        if lddt_pred is None:
            lddt_pred, affinity_pred =  torch.tensor([[0.]], device=device), torch.tensor([[0.]], device=device)  
        all_lddt_pred.append(lddt_pred)
        all_affinity_pred.append(affinity_pred)
    try:
        all_lddt_pred = torch.cat(all_lddt_pred,dim=0)
        all_affinity_pred = torch.cat(all_affinity_pred,dim=0)
    except:

        all_lddt_pred =torch.zeros(batch_size,1).to(device)
        all_affinity_pred = all_lddt_pred
    return data_list_output, data_list_step, all_lddt_pred, all_affinity_pred, direction_list