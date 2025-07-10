from rdkit import Chem
from Bio.PDB import PDBParser, MMCIFParser
import numpy as np
from scipy.spatial.distance import cdist
import pandas as pd
import os

from utils.clash import compute_side_chain_metrics_with_multiconf


if __name__=="__main__":

    pdbFile = "./results/debug/train_562_delta10_skip10_20_dychis_kdtest/3uod_d_1/3uod_d_1_ref_proteinFile.pdb"
    # ligandFile="./results/debug/train_562_delta10_skip10_20_dychis_clash/2ao6_d_1/2ao6_d_1_diffusion_all_ligand_lddt0.68_affinity0.00_clash3.3750.sdf"
    ligandFile="./results/debug/train_562_delta10_skip10_20_dychis_kdtest/3uod_d_1/3uod_d_1_diffusion_all_ligand_lddt0.74_affinity0.00_clash2.4286.sdf"
    gt_ligandFile = "./results/debug/train_562_delta10_skip10_20_dychis_kdtest/3uod_d_1/3uod_d_1_gt_traj.sdf"
    parser = MMCIFParser(QUIET=True) if pdbFile[-4:] == ".cif" else PDBParser(QUIET=True)
    s = parser.get_structure(pdbFile, pdbFile)
    # mol = Chem.MolFromMolFile(ligandFile)




    clash_score_list  = compute_side_chain_metrics_with_multiconf(pdb_model=s, rdkit_file=ligandFile)


    clash_score_gt_list  = compute_side_chain_metrics_with_multiconf(pdb_model=s, rdkit_file=gt_ligandFile)


    index_list = list(range(max(len(clash_score_list), len(clash_score_gt_list))))
    df = pd.DataFrame(index=index_list, columns=["pred", "gt"])

    # 填充数据
    df["pred"] = clash_score_list + [np.nan] * (len(index_list) - len(clash_score_list))
    df["gt"] = clash_score_gt_list + [np.nan] * (len(index_list) - len(clash_score_gt_list))

    df.to_csv(os.path.join(os.path.dirname(ligandFile),"clash_score_gt_pred.csv"))
    print("save at", os.path.join(os.path.dirname(ligandFile),"clash_score_gt_pred.csv"))