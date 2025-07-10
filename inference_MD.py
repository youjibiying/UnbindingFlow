import copy
import os
import torch
import shutil
import warnings
warnings.filterwarnings("ignore")

import time
from argparse import ArgumentParser, Namespace, FileType
from rdkit.Chem import RemoveHs
from functools import partial
import numpy as np
import pandas as pd
import scipy
from Bio.PDB import PDBParser

from rdkit import RDLogger
from rdkit.Chem import MolFromSmiles, AddHs
from rdkit import Chem

import torch
torch.set_num_threads(1)
torch.multiprocessing.set_sharing_strategy('file_system')



from torch_geometric.loader import DataLoader


from datasets.process_mols import read_molecule, generate_conformer, write_mol_with_coords, write_mol_with_multiple_conformers, set_mol_with_coords
from datasets.pdbbind import PDBBind
from datasets.pdbbind_md import PDBBindMD
from utils.diffusion_utils import t_to_sigma as t_to_sigma_compl, get_t_schedule, set_time
from utils.sampling import randomize_position, sampling_flow
from utils.utils import get_model
from utils.visualise import LigandToPDB, modify_pdb, receptor_to_pdb, save_protein
from utils.clash import compute_side_chain_metrics, compute_side_chain_metrics_with_parser
from utils.utils import save_list_to_csv
from utils.surface_check import SurfaceAnalyzer,SurfacePenetrationChecker
# from utils.relax import openmm_relax
from tqdm import tqdm
import datetime
from contextlib import contextmanager


from utils.diffusion_utils import modify_conformer

from multiprocessing import Pool as ThreadPool

import random
import pickle
from collections import deque
# pool = ThreadPool(8)

@contextmanager
def Timer(title):
    'timing function'
    t0 = datetime.datetime.now()
    yield
    print("%s - done in %is"%(title, (datetime.datetime.now() - t0).seconds))
    return None

RDLogger.DisableLog('rdApp.*')
import yaml
parser = ArgumentParser()
parser.add_argument('--config', type=FileType(mode='r'), default=None)
parser.add_argument('--protein_ligand_csv', type=str, default=None, help='Path to a .csv file specifying the input as described in the README. If this is not None, it will be used instead of the --protein_path and --ligand parameters')
parser.add_argument('--protein_path', type=str, default='data/dummy_data/1a0q_protein.pdb', help='Path to the protein .pdb file')
parser.add_argument('--ligand', type=str, default='COc(cc1)ccc1C#N', help='Either a SMILES string or the path to a molecule file that rdkit can read')
parser.add_argument('--data_dir', type=str, default='data/ComplexDynamic/kd_test', help='Folder containing original pdbbind structures')
parser.add_argument('--out_dir', type=str, default='./results/user_inference', help='Directory where the outputs will be written to')
parser.add_argument('--esm_embeddings_path', type=str, default='data/esm2_output', help='If this is set then the LM embeddings at that path will be used for the receptor features')
parser.add_argument('--save_visualisation', action='store_true', default=False, help='Save a pdb file with all of the steps of the reverse diffusion')
parser.add_argument('--samples_per_complex', type=int, default=1, help='Number of samples to generate')
parser.add_argument('--savings_per_complex', type=int, default=1, help='Number of samples to save')
parser.add_argument('--seed', type=int, default=42, help='set seed number')

parser.add_argument('--model_dir', type=str, default='workdir/paper_score_model', help='Path to folder with trained score model and hyperparameters')
parser.add_argument('--ckpt', type=str, default='best_ema_inference_epoch_model.pt', help='Checkpoint to use for the score model')
parser.add_argument('--confidence_model_dir', type=str, default=None, help='Path to folder with trained confidence model and hyperparameters')
parser.add_argument('--confidence_ckpt', type=str, default='best_model_epoch75.pt', help='Checkpoint to use for the confidence model')

parser.add_argument('--batch_size', type=int, default=32, help='')
parser.add_argument('--inference_list', type=str, default='data/ComplexDynamic/kd_test_list', help='Path of file defining the split')
parser.add_argument('--cache_path', type=str, default='data/ComplexDynamic/cache', help='Folder from where to load/restore cached dataset')
parser.add_argument('--no_random', action='store_true', default=False, help='Use no randomness in reverse diffusion')
parser.add_argument('--no_final_step_noise', action='store_true', default=False, help='Use no noise in the final step of the reverse diffusion')
parser.add_argument('--ode', action='store_true', default=False, help='Use ODE formulation for inference')
parser.add_argument('--inference_steps', type=int, default=20, help='Number of denoising steps')
parser.add_argument('--gpu', type=int, default=0, help='index of gpu')
parser.add_argument('--max_sampling_frame', type=int, default=10, help='Max Number of molecular dynamic frames during sampling')
parser.add_argument('--num_workers', type=int, default=1, help='Number of workers for creating the dataset')
parser.add_argument('--sigma_schedule', type=str, default='expbeta', help='')
parser.add_argument('--actual_steps', type=int, default=None, help='Number of denoising steps that are actually performed')
parser.add_argument('--keep_local_structures', action='store_true', default=False, help='Keeps the local structure when specifying an input with 3D coordinates instead of generating them with RDKit')
parser.add_argument('--protein_dynamic', action='store_true', default=False, help='Use no noise in the final step of the reverse diffusion')
parser.add_argument('--relax', action='store_true', default=False, help='Use no noise in the final step of the reverse diffusion')
parser.add_argument('--use_existing_cache', action='store_true', default=False, help='Use existing cache file, if they exist.')


args = parser.parse_args()
def Seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

Seed_everything(seed=args.seed)
if args.config:
    config_dict = yaml.load(args.config, Loader=yaml.FullLoader)
    arg_dict = args.__dict__
    for key, value in config_dict.items():
        if isinstance(value, list):
            for v in value:
                arg_dict[key].append(v)
        else:
            arg_dict[key] = value

os.makedirs(args.out_dir, exist_ok=True)

with open(f'{args.model_dir}/model_parameters.yml') as f:
    score_model_args = Namespace(**yaml.full_load(f))

if args.confidence_model_dir is not None:
    with open(f'{args.confidence_model_dir}/model_parameters.yml') as f:
        confidence_args = Namespace(**yaml.full_load(f))

device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
df=None
if args.protein_ligand_csv is not None:
    df = pd.read_csv(args.protein_ligand_csv)
    # df = df[:10]
    if 'crystal_protein_path' not in df.columns:
        df['crystal_protein_path'] = df['protein_path']
    protein_path_list = df['protein_path'].tolist()
    ligand_descriptions = df['ligand'].tolist()
    # if 'name' not in df.columns:
    #     df['name'] = [f'idx_{i}' for i in range(df.shape[0])]
    # elif df['name'].nunique() < df.shape[0]:
    #     df['name'] = [f'idx_{i}' for i in range(df.shape[0])]
    df['name'] = [f'idx_{i}' for i in range(df.shape[0])]
    name_list = df['name'].tolist()
else:
    protein_path_list = [args.protein_path]
    ligand_descriptions = [args.ligand]

test_dataset = PDBBindMD(transform=None, root=args.data_dir, split_path=args.inference_list, name_list=None, protein_path_list=None, ligand_descriptions=ligand_descriptions,
                       receptor_radius=score_model_args.receptor_radius, cache_path=args.cache_path,
                       remove_hs=score_model_args.remove_hs, max_lig_size=None,
                       c_alpha_max_neighbors=score_model_args.c_alpha_max_neighbors, matching=False, keep_original=False,
                       popsize=score_model_args.matching_popsize, maxiter=score_model_args.matching_maxiter,center_ligand=False,
                       all_atoms=score_model_args.all_atoms, atom_radius=score_model_args.atom_radius,
                       atom_max_neighbors=score_model_args.atom_max_neighbors,
                       esm_embeddings_path= args.esm_embeddings_path if score_model_args.esm_embeddings_path is not None else None,
                       require_ligand=True,require_receptor=True, num_workers=args.num_workers, keep_local_structures=args.keep_local_structures, use_existing_cache=args.use_existing_cache)

# test_dataset = PDBBind(transform=None, root='', name_list=name_list, protein_path_list=protein_path_list, ligand_descriptions=ligand_descriptions,
#                        receptor_radius=score_model_args.receptor_radius, cache_path=score_model_args.cache_path,
#                        remove_hs=score_model_args.remove_hs, max_lig_size=None,
#                        c_alpha_max_neighbors=score_model_args.c_alpha_max_neighbors, matching=False, keep_original=False,
#                        popsize=score_model_args.matching_popsize, maxiter=score_model_args.matching_maxiter,center_ligand=True,
#                        all_atoms=score_model_args.all_atoms, atom_radius=score_model_args.atom_radius,
#                        atom_max_neighbors=score_model_args.atom_max_neighbors,
#                        esm_embeddings_path= args.esm_embeddings_path if score_model_args.esm_embeddings_path is not None else None,
#                        require_ligand=True,require_receptor=True, num_workers=args.num_workers, keep_local_structures=args.keep_local_structures, use_existing_cache=args.use_existing_cache)
test_loader = DataLoader(dataset=test_dataset, batch_size=1, shuffle=False)

t_to_sigma = partial(t_to_sigma_compl, args=score_model_args)

model = get_model(score_model_args, device, t_to_sigma=t_to_sigma, no_parallel=True)
print(f"loading {args.model_dir}/{args.ckpt}")
state_dict = torch.load(f'{args.model_dir}/{args.ckpt}', map_location=torch.device('cpu'))
try:
    model.load_state_dict(state_dict, strict=True)
except:
    state_dict = state_dict["model"]
    model.load_state_dict(state_dict, strict=True)
model = model.to(device)
model.eval()

if args.confidence_model_dir is not None:
    if confidence_args.transfer_weights:
        with open(f'{confidence_args.original_model_dir}/model_parameters.yml') as f:
            confidence_model_args = Namespace(**yaml.full_load(f))
    else:
        confidence_model_args = confidence_args
    confidence_model = get_model(confidence_model_args, device, t_to_sigma=t_to_sigma, no_parallel=True, confidence_mode=True)
    state_dict = torch.load(f'{args.confidence_model_dir}/{args.confidence_ckpt}', map_location=torch.device('cpu'))
    confidence_model.load_state_dict(state_dict, strict=True)
    confidence_model = confidence_model.to(device)
    confidence_model.eval()
else:
    confidence_model = None
    confidence_args = None
    confidence_model_args = None

tr_schedule = get_t_schedule(inference_steps=args.inference_steps)
rot_schedule = tr_schedule
tor_schedule = tr_schedule
res_tr_schedule = tr_schedule
res_rot_schedule = tr_schedule
res_chi_schedule = tr_schedule
print('common t schedule', tr_schedule)

failures, skipped, confidences_list, names_list, run_times, min_self_distances_list = 0, 0, [], [], [], []
N = args.samples_per_complex
print('Size of test dataset: ', len(test_dataset))

affinity_pred = {}
all_complete_affinity = []

def predict_one_complex(affinity_pred, df, orig_complex_graph, model, tr_schedule, rot_schedule, tor_schedule, res_tr_schedule, res_rot_schedule, res_chi_schedule,
                    t_to_sigma, N, score_model_args, args, device, ):

    data_list = [copy.deepcopy(orig_complex_graph) for _ in range(N)]
    if 0 and args.ode:
        randomize_position(data_list, no_torsion=False, no_random=True, tr_sigma_max=score_model_args.tr_sigma_max, rot_sigma_max=score_model_args.rot_sigma_max, tor_sigma_max=score_model_args.tor_sigma_max,
                        res_tr_sigma_max=score_model_args.res_tr_sigma_max, res_rot_sigma_max=score_model_args.res_rot_sigma_max)
    else:
        randomize_position(data_list, no_torsion=False, no_random=False, tr_sigma_max=score_model_args.tr_sigma_max, rot_sigma_max=score_model_args.rot_sigma_max, tor_sigma_max=score_model_args.tor_sigma_max,
                    res_tr_sigma_max=score_model_args.res_tr_sigma_max, res_rot_sigma_max=score_model_args.res_rot_sigma_max)
    
    data_list_randomized = copy.deepcopy(data_list)
    pdb = None
    lig = orig_complex_graph.mol[0]
    receptor_pdb = orig_complex_graph.rec_pdb[0]
    pdb_or_cif = receptor_pdb.get_full_id()[0]
    if score_model_args.remove_hs: lig = RemoveHs(lig)
    visualization_list = None

    start_time = time.time()
    confidence = None
    steps = args.inference_steps
    # steps = args.actual_steps if args.actual_steps is not None else args.inference_steps
    all_lddt_pred, all_affinity_pred = [],[]
    data_list_step = [[] for _ in range(args.max_sampling_frame)]
    final_data_list = [[] for _ in range(args.max_sampling_frame)]
    ligand_pos_all=[]
    clash_scores_all=[]
    direction_all_list = []
    run_times_list=[]
    tor_distri ={}

    # Load surface grid data
    try:
        SurfaceCheck = SurfaceAnalyzer(f"{args.data_dir}/{orig_complex_graph.name[0].rsplit('_',1)[0]}/surface_mesh.xyz")
    except:
        SurfaceCheck=None

    
    if len(ligand_pos_all)==0:
        ligand_pos_all.append(data_list[0]["ligand"].pos.cpu().numpy() + orig_complex_graph.original_center.cpu().numpy())

    for i in range(int(np.ceil(len(data_list)/args.batch_size))):
        data_list_input = data_list[i*args.batch_size:(i+1)*args.batch_size]
        history_pos_queue = deque(maxlen=100)    

        lddt_frame_list = []


        for i_f in range(args.max_sampling_frame):
            time_i = time.time()
            outputs = sampling_flow(data_list=data_list_input, model=model,
                    inference_steps=steps,tr_schedule=None, rot_schedule=None, tor_schedule=None, res_tr_schedule=None, res_rot_schedule=None, res_chi_schedule=None,
                    device=device, t_to_sigma=t_to_sigma, model_args=score_model_args, no_random=args.no_random,
                    ode=args.ode, visualization_list=visualization_list, batch_size=args.batch_size, step_frame=i_f,
                    frame_tau=10, no_final_step_noise=False, protein_dynamic=args.protein_dynamic, history_pos_queue=history_pos_queue,
                     tor_distri=tor_distri, SurfaceCheck=SurfaceCheck, 
                    )
            run_times_list.append(time.time()-time_i)
            data_list_output, data_list_step_output, all_lddt_pred_output, all_affinity_pred_output, direction_pred_list = outputs
            data_list_input = copy.deepcopy(data_list_output)
            final_data_list[i_f].extend(data_list_output)
            if len(direction_pred_list)> 0: direction_all_list.extend([dira.cpu().numpy() + orig_complex_graph.original_center.cpu().numpy() for dira in direction_pred_list])
            for si, data_list_step_si in enumerate(data_list_step_output):
                for i,a in enumerate(data_list_step_si):


                    ligand_pos_all.append(a['ligand'].pos.cpu().numpy() + orig_complex_graph.original_center.cpu().numpy())
                    if tor_distri is not None and len(tor_distri)!=0:
                        new_receptor_pdb = copy.deepcopy(receptor_pdb)
                        if len(clash_scores_all)==0:
                           clash_scores_all.append(compute_side_chain_metrics_with_parser(new_receptor_pdb, copy.deepcopy(lig), verbose=False)) 
                        if args.protein_dynamic:
                            modify_pdb(new_receptor_pdb, a)
                        mol_pred = copy.deepcopy(lig)

                        clash_scores_all.append(compute_side_chain_metrics_with_parser(new_receptor_pdb, set_mol_with_coords(mol_pred, ligand_pos_all[-1]), verbose=False))

            if len(data_list_step_output) >0:
                data_list_step[i_f].extend(data_list_step_output[-1])
            # data_list_step_batch[i_f].extend(data_list_step_output[-1])

            if len(data_list_step_output) < steps:
                print("terminate at step",len(ligand_pos_all))
                
                break
                 
            lddt_frame_list.append(all_lddt_pred_output)
            # all_affinity_pred.append(all_affinity_pred_output)
        all_lddt_pred.append(torch.mean(torch.cat(lddt_frame_list, dim=-1), dim=-1,keepdim=True))
        all_affinity_pred.append(all_affinity_pred_output)


    run_times.append(time.time() - start_time)
    all_lddt_pred = torch.cat(all_lddt_pred)
    all_affinity_pred = torch.cat(all_affinity_pred)


    
    final_receptor_pdbs = []

    if df is not None:
        true_idx = final_data_list[0][0]["name"][0].replace("/","-").split("_")[-1]
        write_dir = f'{args.out_dir}/index{true_idx}_idx_{true_idx}'
        os.makedirs(write_dir, exist_ok=True)
        row = df.loc[df['name']==data_list[0]["name"][0]]
        protein_path = row['protein_path'].values[0]
        ligand_path = row['ligand'].values[0]
        shutil.copy2(f'{protein_path}',write_dir)
        try:
            shutil.copy2(f'{ligand_path}',write_dir)
        except:
            pass
    else:
        write_dir = f'{args.out_dir}/{final_data_list[0][0]["name"][0]}'
        os.makedirs(write_dir, exist_ok=True)
    
        
    save_protein(receptor_pdb, f'{write_dir}/{data_list[0]["name"][0]}_ref_proteinFile.{pdb_or_cif}')
    w = Chem.SDWriter(f'{write_dir}/{data_list[0]["name"][0]}_ref_ligandFile.sdf')
    w.write(lig)
    w.close()

    all_lddt_pred = all_lddt_pred.view(-1).cpu().numpy()
    # print(all_lddt_pred)
    all_affinity_pred = all_affinity_pred.view(-1).cpu().numpy()
    final_affinity_pred = np.minimum((all_affinity_pred*all_lddt_pred).sum() / (all_lddt_pred.sum()+1e-12),15.)

    affinity_pred[orig_complex_graph.name[0]] = final_affinity_pred



    ligandFiles = []
    pdbFiles = []
    clash_scores = []
    for rank, order in enumerate(range(min(args.samples_per_complex,len(all_lddt_pred)))):
        mol_pred = copy.deepcopy(lig)
        ligand_pos_list=[]
        clash_scores_per = []
        
        for step in range(len(final_data_list)):
            if final_data_list[step]==[]:
                break
            ligand_pos = final_data_list[step][order]['ligand'].pos.cpu().numpy() + orig_complex_graph.original_center.cpu().numpy()
            ligand_pos_list.append(ligand_pos)
            new_receptor_pdb = copy.deepcopy(receptor_pdb)
            if args.protein_dynamic:
                modify_pdb(new_receptor_pdb, final_data_list[step][order])
            clash_scores_per.append(compute_side_chain_metrics_with_parser(new_receptor_pdb, set_mol_with_coords(mol_pred, ligand_pos), verbose=False))

            pdbFile = os.path.join(write_dir, f'step{step}_rank{rank+1}_receptor_lddt{all_lddt_pred[order]:.2f}_affinity{all_affinity_pred[order]:.2f}_clash{clash_scores_per[-1]:.2f}.{pdb_or_cif}')
            if 0:
                save_protein(new_receptor_pdb, pdbFile)
            pdbFiles.append(pdbFile)
        clash_scores.append(np.mean(clash_scores_per))
        save_list_to_csv(clash_scores_per, filename=os.path.join(write_dir, f'{data_list[0]["name"][0]}_Clash_score_rank{rank+1}_clash{clash_scores[-1]:.4f}.csv'),column_name="Clash Score")

        ligandFile = os.path.join(write_dir, f'{data_list[0]["name"][0]}_step_all_rank{rank+1}_ligand_lddt{all_lddt_pred[order]:.2f}_affinity{all_affinity_pred[order]:.2f}_clash{clash_scores[-1]:.4f}_seed{args.seed}.sdf')
        mol_pred = copy.deepcopy(lig)
        write_mol_with_multiple_conformers(mol_pred, ligand_pos_list, ligandFile)
        
        
        print("ligand traj save at",f"{ligandFile}")
        ligandFiles.append(ligandFile)
    
    ## save ligand diffusion traj
    if N==1: 
        diffusion_allstep_file = os.path.join(write_dir, f'{data_list[0]["name"][0]}_diffusion_all_ligand_lddt{all_lddt_pred[0]:.2f}_affinity{all_affinity_pred[0]:.2f}_clash{clash_scores[-1]:.4f}_seed{args.seed}.sdf')
        print(f"saving all diffuion step, total {len(ligand_pos_all)} step in {diffusion_allstep_file}")
        # TODO: ligand_pos_all
        write_mol_with_multiple_conformers(copy.deepcopy(lig), ligand_pos_all, diffusion_allstep_file, remove_init_conf=True)

    is_re_order=False
    if is_re_order:
        re_order = np.argsort(scipy.stats.rankdata(-all_lddt_pred) + scipy.stats.rankdata(clash_scores)/2.)#np.argsort(all_lddt_pred)[::-1]
        for rank, order in enumerate(re_order):
            os.rename(ligandFiles[order],ligandFiles[order].replace(f'step1_rank{order+1}',f'rank{rank+1}'))
            os.rename(pdbFiles[order],pdbFiles[order].replace(f'step1_rank{order+1}',f'rank{rank+1}'))
    else:
        re_order=np.array(list(range(len(all_lddt_pred))))
    complete_affinity = pd.DataFrame({'name':orig_complex_graph.name[0],'rank':np.arange(len(all_lddt_pred))+1,'lddt':all_lddt_pred[re_order],'affinity':all_affinity_pred[re_order], 
                                      'clash':np.array(clash_scores)[re_order], "order":1 + np.argsort(scipy.stats.rankdata(-all_lddt_pred) + scipy.stats.rankdata(clash_scores)/2.)})
    if tor_distri is not None and len(tor_distri) != 0 :
        
        write_mol_with_multiple_conformers(copy.deepcopy(lig), tor_distri["traj_gt"]+ orig_complex_graph.original_center.cpu().numpy(), os.path.join(write_dir, f'{data_list[0]["name"][0]}_gt_traj.sdf'), remove_init_conf=True)
        tor_distri["tor_pred"] = np.vstack(tor_distri["tor_pred"])
        pd.DataFrame({f"gt_{i}": tor_distri["tor_gt"][:,i] for i in range(tor_distri["tor_gt"].shape[-1])}).to_csv(f'{write_dir}/{data_list[0]["name"][0]}_torsion_gt.csv',index=False)
        pd.DataFrame({f"pred_{i}": tor_distri["tor_pred"][:,i] for i in range(tor_distri["tor_pred"].shape[-1])}).to_csv(f'{write_dir}/{data_list[0]["name"][0]}_torsion_pred.csv',index=False)
        pd.DataFrame(run_times_list, columns=['sampling time(s)']).to_csv(f"{write_dir}/{data_list[0]['name'][0]}_samplingtime_len{len(run_times_list)}_sum{sum(run_times_list):.2f}.csv", index=False)
        np.savez(f'{write_dir}/{data_list[0]["name"][0]}_pred_gt_lig_traj_{len(ligand_pos_all)}_seed{args.seed}.npz', pred=np.stack(ligand_pos_all), gt=tor_distri["traj_gt"]+ orig_complex_graph.original_center.cpu().numpy())
    
        os.system(f"cp {args.data_dir}/{orig_complex_graph.name[0].rsplit('_',1)[0]}/surface_mesh.xyz {write_dir}/")
        if len(direction_all_list) > 0:
            atname=np.full((len(direction_all_list),1), 'C')
            atname[0],atname[-1]="S","N"
            np.savetxt(f'{write_dir}/{data_list[0]["name"][0]}_pred_direction_{len(direction_all_list)}_seed{args.seed}.xyz', np.hstack((atname, np.vstack(direction_all_list))), fmt="%s\t%s\t%s\t%s", header=f"{len(direction_all_list)}\ndirection point",comments='')
            tmp_mol = Chem.RWMol()
            tmp_mol.AddAtom(Chem.Atom('S'))
            write_mol_with_multiple_conformers(tmp_mol, direction_all_list, f'{write_dir}/{data_list[0]["name"][0]}_pred_direction_{len(direction_all_list)}_seed{args.seed}.sdf', remove_init_conf=True)

        is_clash = [1 if (s > 100 or s / (ligand_pos_all[0].shape[0]) > 0.5) else 0 for s in clash_scores_all]
        pd.DataFrame({'clash score': clash_scores_all, 'is_clash': is_clash}).to_csv(f"{write_dir}/{data_list[0]['name'][0]}_clash_score_all_{sum(clash_scores_all)/len(clash_scores_all):.3f}_isclashmean{sum(is_clash)/len(is_clash):.3f}.csv", index=False)
    if args.save_visualisation:
        for rank, order in enumerate(re_order[:args.savings_per_complex]):
            visualization_list = [(lig, receptor_pdb)]
            for data_list in [data_list_randomized]+data_list_step:
                visualization_list.append(data_list[order])
            with open(os.path.join(write_dir, f'rank{rank+1}_reverseprocess_data_list.pkl'), 'wb') as f:
                pickle.dump(visualization_list, f)

    names_list.append(orig_complex_graph.name[0])
    return affinity_pred, complete_affinity

for idx, orig_complex_graph in tqdm(enumerate(test_loader)):

    try:
        affinity_pred, complete_affinity = predict_one_complex(affinity_pred, df, orig_complex_graph, model, 
                                tr_schedule, rot_schedule, tor_schedule, res_tr_schedule, res_rot_schedule, res_chi_schedule,
                                t_to_sigma, N, score_model_args, args, device)
    except Exception as e:
        # raise(e)
        print(e, "but give second chance")
        # try:
        affinity_pred, complete_affinity = predict_one_complex(affinity_pred, df, orig_complex_graph, model, 
                            tr_schedule, rot_schedule, tor_schedule, res_tr_schedule, res_rot_schedule, res_chi_schedule,
                            t_to_sigma, N, score_model_args, args, device)

    all_complete_affinity.append(complete_affinity)
print(f'Failed for {failures} complexes')
print(f'Skipped {skipped} complexes')


pd.concat(all_complete_affinity).to_csv(f'{args.out_dir}/complete_affinity_prediction.csv',index=False)


names = np.array(names_list)
run_times = np.array(run_times)
df = pd.DataFrame({'name': names, 'time(seconds)': run_times})
df.to_csv(f'{args.out_dir}/sampling_times.csv', index=False)


print(f'Results are in {args.out_dir}')
