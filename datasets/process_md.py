import MDAnalysis as mda
import os
from rdkit import Chem
from tqdm import tqdm
from rdkit.Geometry import Point3D  
import warnings
from Bio.PDB import PDBParser, MMCIFParser
from Bio.PDB.PDBExceptions import PDBConstructionWarning

from datasets.process_mols import read_molecule,rec_residue_featurizer,extract_receptor_structure
from rdkit.Chem import MolToSmiles


import copy
import os
import warnings

import numpy as np
from numpy import dot, transpose, sqrt
from numpy.linalg import svd, det
import scipy.spatial as spa
from  scipy.spatial.transform import Rotation
import torch
from Bio.PDB import PDBParser, MMCIFParser
from Bio.PDB.PDBExceptions import PDBConstructionWarning
from rdkit import Chem
from rdkit.Chem.rdchem import BondType as BT
from rdkit.Chem import AllChem, GetPeriodicTable, RemoveHs
from rdkit.Geometry import Point3D
from scipy import spatial
from scipy.special import softmax
from torch_cluster import radius_graph
import uuid

biopython_pdbparser = PDBParser(QUIET=True)

biopython_cifparser = MMCIFParser()  

import re
from rdkit import Chem

def get_atom_name_prefix(atom):
    """Extract the alphabetic prefix from atom name (removing numbers)"""
    # Try to get MOL2 atom name
    try:
        name = atom.GetProp("_TriposAtomName").strip()
    except KeyError:
        # Fall back to PDB atom name
        try:
            name = atom.GetMonomerInfo().GetName().strip()
        except AttributeError:
            # Generate default name (e.g., Atom_0)
            return f"Atom_{atom.GetIdx()}"
    
    # Remove all numbers, keep only letters
    letters_only = re.sub(r'\d+', '', name)
    
    # Return letters if non-empty, otherwise return original name
    return letters_only if letters_only else name

def get_atom_names(mol):
    """Get list of alphabetic prefixes for all atoms in molecule"""
    return [get_atom_name_prefix(atom).upper() for atom in mol.GetAtoms()]

def equal_atom_seq(mol1,mol2):
    """ compare the atom names instead of atom type """
    seq1 = get_atom_names(mol1)
    seq2 = get_atom_names(mol2)
    return seq1==seq2

def get_atom_seq(mol, Isotope=False):
    # Isotope 
    if Isotope:
        return [f"{atom.GetSymbol()}:{atom.GetIsotope()}" for atom in mol.GetAtoms()]
    else:
        return [atom.GetSymbol() for atom in mol.GetAtoms()]
    
def parse_receptor(pdbid, md_dir,remove_hs=False):
    pdbid, traj_idx = pdbid.rsplit('_', 1)[0], pdbid.rsplit('_', 1)[-1]
    traj_pro_list, traj_lig_list, lig_initial = get_md_traj(pdbid=pdbid, data_path=md_dir, idx=traj_idx, remove_hs=remove_hs)
    crystal_rec, dynamic_rec_list =traj_pro_list[0],traj_pro_list
    return crystal_rec, dynamic_rec_list, traj_lig_list, lig_initial


def parsePDB(pdbid, pdbbind_dir):
    ## TODO： change the af2_ and _aligned_to to different time step
    file_paths = os.listdir(os.path.join(pdbbind_dir, pdbid))
    crystal_rec_path = os.path.join(pdbbind_dir, pdbid, [path for path in file_paths if '_aligned_to_' in path][0])
    af2_rec_path = os.path.join(pdbbind_dir, pdbid, [path for path in file_paths if 'af2_' in path][0])
    # crystal_rec_path = os.path.join(pdbbind_dir, pdbid, "window_200", "Pro_lig1", "end_0.pdb")
    # af2_rec_path = os.path.join(pdbbind_dir, pdbid,  "window_200", "Pro_lig1","start_0.pdb")
    return parse_pdb_from_path(crystal_rec_path), parse_pdb_from_path(af2_rec_path)

def parse_pdb_from_path(path):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=PDBConstructionWarning)
        if path[-4:] == '.pdb':
            structure = biopython_pdbparser.get_structure('pdb', path)
        elif path[-4:] == '.cif':
            structure = biopython_cifparser.get_structure('cif', path)
        else:
            raise "protein is not pdb or cif"
        rec = structure[0]
    return rec


def read_mol(molecule_file,remove_hs=False, sanitize=False):
    lig = read_molecule(molecule_file=molecule_file,remove_hs=remove_hs, sanitize=sanitize)
    # if '.' not in MolToSmiles(lig):
    #     print('read_molecule failed.')
    return lig


os.environ['BABEL_LOGLEVEL'] = 'ERROR'
import copy
from multiprocessing import Pool

def process_frame(params):
    t, u, protein, ligand, pdbid, idx, data_path, remove_hs, lig_initial, seq_initial = params

    save_t_ligand_name=os.path.join(data_path,f"{pdbid}/ligand_tmp_{uuid.uuid4().hex}_pid{os.getpid()}.pdb")
    
    save_t_protein_name=os.path.join(data_path,f"{pdbid}/protein_tmp_{uuid.uuid4().hex}_pid{os.getpid()}.pdb")

    with mda.Writer(save_t_protein_name) as pdb:
        u.trajectory[t]
        pdb.write(protein)
    traj_pro = parse_pdb_from_path(save_t_protein_name)
    os.system(f"rm {save_t_protein_name}")

    # save_t_ligand_name=os.path.join(data_path,f"{pdbid}/tmp/ligand_tmp{t}.pdb")
    with mda.Writer(save_t_ligand_name) as pdb:
        u.trajectory[t]
        pdb.write(ligand)
    # try:
    sanitize = False
    if seq_initial is None:
        sanitize = True
    mol = read_mol(save_t_ligand_name,remove_hs,sanitize=sanitize)
    if mol is None:
        print(f"{pdbid}_{idx} {t}-frame Convert .pdb to .mol2")
        save_t_ligand_name_mol=os.path.join(data_path,f"{pdbid}/ligand_tmp_{uuid.uuid4().hex}_pid{os.getpid()}.mol2")
        os.system(f"obabel -ipdb {save_t_ligand_name} -omol2 -O {save_t_ligand_name_mol} 2>/dev/null")
        mol = read_mol(save_t_ligand_name_mol,remove_hs,sanitize=sanitize)
        os.system(f"rm {save_t_ligand_name_mol}")  
    # except Exception as e:
        # print(e)
    os.system(f"rm {save_t_ligand_name}")

    if mol is None:
        return None, None, t
    if seq_initial is not None: 
        if get_atom_seq(mol) == seq_initial or equal_atom_seq(mol, lig_initial):
            conf_t = mol.GetConformer()
            mol = copy.deepcopy(lig_initial)
            mol.AddConformer(conf_t, assignId=True)

        else:
            raise ValueError(f"Error processing frame {t}, position cannot align with atom type")
            
            return None, None, t
            

    del protein
    del ligand
    del u
    del lig_initial
    
    return traj_pro, mol, t

def get_md_traj(pdbid, data_path,idx="1", remove_hs=False):

    lig_initial = read_mol(os.path.join(data_path, f"{pdbid}/ligand.mol2"),remove_hs=remove_hs,sanitize=True) # contain bond and charge

    u = mda.Universe(os.path.join(data_path, f"{pdbid}/pro_lig_topology.pdb"), os.path.join(data_path,f"{pdbid}/Pro_lig{idx}.h5md"), convert_units=False)  
    # u = mda.Universe(os.path.join(data_path, f"{pdbid}/pro_lig_topology.pdb"), os.path.join(data_path,f"{pdbid}/Pro_lig{idx}.h5md"), convert_units=False)  
    protein = u.select_atoms('not resname LIG')
    ligand = u.select_atoms('resname LIG')
    
    # save_t_protein_name=os.path.join(data_path,f"{pdbid}/protein_tmp_{uuid.uuid4().hex}.pdb")
    # save_t_ligand_name=os.path.join(data_path,f"{pdbid}/ligand_tmp_{uuid.uuid4().hex}.pdb")
    # save_t_ligand_name_mol=os.path.join(data_path,f"{pdbid}/ligand_tmp_{uuid.uuid4().hex}.mol2")

    traj_pro_list=[]
    traj_lig_list=[]
    # save start frame
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Found no information for attr:*', module='MDAnalysis.coordinates.PDB')
        warnings.filterwarnings('ignore', module='MDAnalysis.topology.PDBParser')
        warnings.filterwarnings('ignore', 
                            message='Element information is missing, elements attribute will not be populated.*',
                            category=UserWarning,
                            module='MDAnalysis.topology.PDBParser')

        warnings.filterwarnings('ignore', 
                            message='Found no information for attr: \'elements\' Using default value of \' \'',
                            category=UserWarning,
                       module='MDAnalysis.coordinates.PDB')
        seq_initial = get_atom_seq(lig_initial)
        lig_initial.RemoveAllConformers()
        num_workers=1
        if num_workers >1:
            # 准备参数列表
            params = [(t, u, protein, ligand, pdbid, idx, data_path, remove_hs, lig_initial, seq_initial) for t in range(len(u.trajectory))]
            try:
                with Pool(processes=num_workers) as pool:
                    results = pool.map(process_frame, params)
            except Exception as e:
                print(f"An error occurred: {e}, restart with using loaded ligand.pdb")
                pool.terminate()
                pool.join()
                params = [(t, u, protein, ligand, pdbid, data_path, remove_hs, None, None) for t in range(len(u.trajectory))]  
                with Pool(processes=num_workers) as pool:
                    results = pool.map(process_frame, params)

            
            for result in results:
                # if result[0] is not None and result[1] is not None:
                traj_pro_list.append(result[0])
                traj_lig_list.append(result[1])

        else:
            try:
                for t in range(len(u.trajectory)):
                    pro, mol, t = process_frame((t, u, protein, ligand, pdbid, idx, data_path, remove_hs, lig_initial, seq_initial))
                    traj_pro_list.append(pro)
                    traj_lig_list.append(mol)
                    if mol is None:
                        break
            except Exception as e:
                print(f"An error occurred: {e}, restart with using loaded ligand.pdb, without aligning with initial ligand.mol2")
                traj_pro_list=[]
                traj_lig_list=[]
                for t in range(len(u.trajectory)):
                    pro, mol, t = process_frame((t, u, protein, ligand, pdbid, data_path, remove_hs, None, None))
                    traj_pro_list.append(pro)
                    traj_lig_list.append(mol)
                    if mol is None:
                        break
                # save_t_protein_name=os.path.join(data_path,f"{pdbid}/tmp/protein_tmp{t}.pdb")
                # with mda.Writer(save_t_protein_name) as pdb:
                #     u.trajectory[t]
                #     pdb.write(protein)
                # traj_pro_list.append(parse_pdb_from_path(save_t_protein_name))
                # os.system(f"rm {save_t_protein_name}")

                # # save_t_ligand_name=os.path.join(data_path,f"{pdbid}/tmp/ligand_tmp{t}.pdb")
                # with mda.Writer(save_t_ligand_name) as pdb:
                #     u.trajectory[t]
                #     pdb.write(ligand)
                # # try:
                # mol = read_mol(save_t_ligand_name,remove_hs,sanitize=False)
                # if mol is None:
                #     print(f"{t}-frame Convert .pdb to .mol2")
                #     os.system(f"obabel -ipdb {save_t_ligand_name} -omol2 -O {save_t_ligand_name_mol} 2>/dev/null")
                #     mol = read_mol(save_t_ligand_name_mol,remove_hs,sanitize=False)
                #     os.system(f"rm {save_t_ligand_name_mol}")  
                # # except Exception as e:
                #     # print(
                # os.system(f"rm {save_t_ligand_name}")

                # if mol is None:
                #     traj_lig_list.append(mol)
                #     break
                # if get_atom_seq(mol) != seq_initial:
                #     print("position cannot align with atom type")
                #     break
                # else:
                
                #     conf_t = mol.GetConformer()
                #     mol = copy.deepcopy(lig_initial)
                #     mol.AddConformer(conf_t, assignId=True)
                #     traj_lig_list.append(mol)

    # conf1 = traj_lig_list[0].GetConformer()
    # lig_initial.RemoveAllConformers()
    # lig_initial.AddConformer(conf1, assignId=True)
    # traj_lig_list[0] = lig_initial
    lig_initial=copy.deepcopy(traj_lig_list[0])
    return traj_pro_list, traj_lig_list, lig_initial


def get_rec_graph(name,rec, rec_traj, rec_coords, c_alpha_coords, n_coords, c_coords, chis, chi_masks, complex_graph, rec_radius, c_alpha_max_neighbors=None, all_atoms=False,
                  atom_radius=5, atom_max_neighbors=None, remove_hs=False, lm_embeddings=None):
    if all_atoms:
        return get_fullrec_graph(name, rec, rec_coords, c_alpha_coords, n_coords, c_coords, complex_graph,
                                 c_alpha_cutoff=rec_radius, c_alpha_max_neighbors=c_alpha_max_neighbors,
                                 atom_cutoff=atom_radius, atom_max_neighbors=atom_max_neighbors, remove_hs=remove_hs,lm_embeddings=lm_embeddings)
    else:
        return get_calpha_graph(name,rec, rec_traj, c_alpha_coords, n_coords, c_coords, chis, chi_masks, complex_graph, rec_radius, c_alpha_max_neighbors,lm_embeddings=lm_embeddings)



def get_calpha_graph(name,rec, rec_traj, c_alpha_coords, n_coords, c_coords, chis, chi_masks, complex_graph, cutoff=20, max_neighbor=None, lm_embeddings=None):
    n_rel_pos = n_coords - c_alpha_coords
    c_rel_pos = c_coords - c_alpha_coords
    num_residues = len(c_alpha_coords)
    if num_residues <= 1:
        raise ValueError(f"rec contains only 1 residue!")

    # Build the k-NN graph
    distances = spa.distance.cdist(c_alpha_coords, c_alpha_coords)
    src_list = []
    dst_list = []
    mean_norm_list = []
    lf_3pts = []
    for i in range(num_residues):
        dst = list(np.where(distances[i, :] < cutoff)[0])
        dst.remove(i)
        if max_neighbor != None and len(dst) > max_neighbor:
            dst = list(np.argsort(distances[i, :]))[1: max_neighbor + 1]
        if len(dst) == 0:
            dst = list(np.argsort(distances[i, :]))[1:2]  # choose second because first is i itself
            print(f'{name} : The c_alpha_cutoff {cutoff} was too small for one c_alpha such that it had no neighbors. '
                  f'So we connected it to the closest other c_alpha')
            assert 1==0, 'isolated residue'
        assert i not in dst
        src = [i] * len(dst)
        src_list.extend(src)
        dst_list.extend(dst)
        valid_dist = list(distances[i, dst])
        valid_dist_np = distances[i, dst]
        sigma = np.array([1., 2., 5., 10., 30.]).reshape((-1, 1))
        weights = softmax(- valid_dist_np.reshape((1, -1)) ** 2 / sigma, axis=1)  # (sigma_num, neigh_num)
        assert weights[0].sum() > 1 - 1e-2 and weights[0].sum() < 1.01
        diff_vecs = c_alpha_coords[src, :] - c_alpha_coords[dst, :]  # (neigh_num, 3)
        mean_vec = weights.dot(diff_vecs)  # (sigma_num, 3)
        denominator = weights.dot(np.linalg.norm(diff_vecs, axis=1))  # (sigma_num,)
        mean_vec_ratio_norm = np.linalg.norm(mean_vec, axis=1) / denominator  # (sigma_num,)
        mean_norm_list.append(mean_vec_ratio_norm)
        lf_3pts.append(np.array([n_coords[i], c_alpha_coords[i], c_coords[i]]))
    assert len(src_list) == len(dst_list)

    node_feat = rec_residue_featurizer(rec)
    mu_r_norm = torch.from_numpy(np.array(mean_norm_list).astype(np.float32))
    side_chain_vecs = torch.from_numpy(
        np.concatenate([np.expand_dims(n_rel_pos, axis=1), np.expand_dims(c_rel_pos, axis=1)], axis=1))

    complex_graph['receptor'].x = torch.cat([node_feat, torch.tensor(lm_embeddings)], axis=1) if lm_embeddings is not None else node_feat
    complex_graph['receptor'].pos = torch.from_numpy(c_alpha_coords).float()
    complex_graph['receptor'].lf_3pts = torch.from_numpy(np.array(lf_3pts)).float()
    # complex_graph['receptor'].local_frames = get_local_frames(torch.from_numpy(np.array(lf_3pts)).float())
    complex_graph['receptor'].mu_r_norm = mu_r_norm
    complex_graph['receptor'].chis = torch.from_numpy(chis).float()
    complex_graph['receptor'].acc_pred_chis = torch.zeros_like(complex_graph['receptor'].chis[:,:5]).float()
    complex_graph['receptor'].chi_masks = torch.from_numpy(chi_masks[:,:7]).float()
    complex_graph['receptor'].chi_symmetry_masks = torch.from_numpy(chi_masks[:,7:]).long()
    complex_graph['receptor'].side_chain_vecs = side_chain_vecs.float()
    complex_graph['receptor', 'rec_contact', 'receptor'].edge_index = torch.from_numpy(np.asarray([src_list, dst_list]))

    assert ((complex_graph['ligand'].pos[None,...] - complex_graph['receptor'].pos[:,None,...]).norm(dim=-1)<15.).sum() > 0, f'{name} ligand is far away from the receptor'
    if rec_traj is not None:
        N_CA_C_coords_traj=[]
        C_alpha_coords_traj =[]
        N_coords_traj = []
        C_coords_traj =[]
        chis_traj =[]
        chi_masks_traj=[]

        for rec_traj_i in rec_traj:
            rec_traj_i, all_coords_i, c_alpha_coords_i, n_coords_i, c_coords_i, chis_i, chi_masks_i, af2_lm_embeddings = extract_receptor_structure(rec_traj_i)
            assert len(c_alpha_coords_i) == len(c_alpha_coords), f'{name} trajectory  c_alpha coordinate dim inconsistant'

            # TODO: remove torch?
            # C_alpha_coords_traj.append(np.array(c_alpha_coords_i))
            # N_coords_traj.append(np.array(n_coords_i))
            # C_coords_traj.append(np.array(c_coords_i))
            N_CA_C_coords_traj.append(np.stack([n_coords_i, c_alpha_coords_i,c_coords_i],axis=0))

            chis_traj.append(chis_i)
            chi_masks_traj.append(chi_masks_i)


        # complex_graph['receptor'].C_alpha_coords_traj = C_alpha_coords_traj
        # complex_graph['receptor'].N_coords_traj = N_coords_traj
        # complex_graph['receptor'].C_coords_traj = C_coords_traj
        complex_graph['receptor'].N_CA_C_coords_traj = N_CA_C_coords_traj
        complex_graph['receptor'].chis_traj = chis_traj
        complex_graph['receptor'].chi_masks_traj = chi_masks_traj
    return
