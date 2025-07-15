# Python 3.12.7
# mdanalysis=2.7.0
# h5py
import MDAnalysis as mda

def load_h5md(top_file="pro_lig_topology.pdb",traj_file="Pro_lig1.h5md"):
    u = mda.Universe(top_file,traj_file, convert_units=False) #lengthunit='nm'
    ligand = u.select_atoms('resname LIG')
    pro_lig = u.select_atoms('protein', 'resname LIG')
    return u, pro_lig, ligand

def save_ligand_traj(u, ligand, save_t_ligand_name="ligand_traj.pdb"):
    # save ligand traj
    with mda.Writer(save_t_ligand_name) as pdb:
        for ts in u.trajectory: # select t-th frame by u.trajectory[t]
            pdb.write(ligand)

if __name__ == "__main__":
    u, pro_lig, ligand = load_h5md(top_file="/home/zhangjiying/zhangjiying_cto_labs/molecular_dynamic/kd_dataset/nonwater_md/3uod_d/pro_lig_topology.pdb",  
      traj_file="/home/zhangjiying/zhangjiying_cto_labs/molecular_dynamic/kd_dataset/nonwater_md/3uod_d/Pro_lig1.h5md")
    save_ligand_traj(u, ligand)