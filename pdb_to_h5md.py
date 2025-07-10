import MDAnalysis as mda
from MDAnalysis.coordinates.H5MD import H5MDWriter

import MDAnalysis as mda
from MDAnalysis.coordinates.H5MD import H5MDWriter

def convert_to_h5md(protein_pdb, ligand_mol2, topology_output="topology.pdb", trajectory_output="traj.h5md", convert_units=False):
    """
    Convert protein PDB and ligand MOL2 files to H5MD format with topology.
    
    Args:
        protein_pdb: Path to protein PDB file
        ligand_mol2: Path to ligand MOL2 file
        topology_output: Output path for topology PDB file (default: "topology.pdb")
        trajectory_output: Output path for H5MD trajectory file (default: "traj.h5md")
        convert_units: Convert coordinates from Å to nm (default: False)
    """
    # Create universes for protein and ligand
    protein = mda.Universe(protein_pdb)
    ligand = mda.Universe(ligand_mol2)
    
    # Merge protein and ligand into a single system
    system = mda.Merge(protein.atoms, ligand.atoms)
    
    # Save merged topology as PDB
    system.atoms.write(topology_output)
    
    # Write single-frame trajectory in H5MD format
    with H5MDWriter(trajectory_output, n_atoms=system.atoms.n_atoms, convert_units=convert_units) as writer:
        writer.write(system)
    
    print(f"Topology saved to: {topology_output}")
    print(f"Trajectory saved to: {trajectory_output}")

# 使用示例
convert_to_h5md("protein.pdb", "ligand.mol2")