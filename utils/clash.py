from rdkit import Chem
from Bio.PDB import PDBParser, MMCIFParser
import numpy as np
from scipy.spatial.distance import cdist
# based on TCS score in AlphaFill.
def compute_clash_score(dis, base_vdw_dis, neighbor_mask=None, clash_thr=4, clash_tolerate=0.4):
    mask = dis < clash_thr
    if neighbor_mask is not None:
        mask = mask & neighbor_mask
    n = mask.sum()
    overlap = base_vdw_dis[mask] - dis[mask]
    has_clash = overlap > clash_tolerate
    clashScore = np.sqrt((overlap[has_clash]**2).sum() / (1e-8 + n))
    return clashScore, overlap[has_clash], has_clash.sum(), n
# based on TCS score in AlphaFold3.
def compute_clash_score_af3(dis, base_vdw_dis, neighbor_mask=None, clash_thr=1.1):
    mask = dis < clash_thr
    if neighbor_mask is not None:
        mask = mask & neighbor_mask
    n = mask.sum()
    clashScore = mask.sum()

    return clashScore, dis[mask], n, n

from collections import defaultdict
# https://physlab.lums.edu.pk/images/f/f6/Franck_ref2.pdf Bondi, 1964
vdw_radii_table = defaultdict(lambda: 2.0)
vdw_radii_table.update({"B":1.92, "C":1.70, "N":1.55, "O":1.52, "F":1.47, "S":1.80, "P":1.80,
                   "Cl":1.75, "Br":1.85, "I":1.98,
                   "Se":1.90, "Si":2.1, "Te":2.06,
                   "Fe":2.0, "V":2.0, "Pt":2.1, "As":2.0, "Ru":2.1, "Ir":2.1 }) #  unit: Å
def compute_side_chain_metrics(pdbFile, ligandFile, vdw_radii_table=vdw_radii_table, verbose=True):
    """The measure is whether the distance between atoms is less than the sum of their van der Waals radii (i.e., whether a spatial conflict has occurred)."""
    parser = MMCIFParser(QUIET=True) if pdbFile[-4:] == ".cif" else PDBParser(QUIET=True)
    s = parser.get_structure(pdbFile, pdbFile)
    mol = Chem.MolFromMolFile(ligandFile)
    # compute clash.
    all_atoms = list(s.get_atoms())
    all_heavy_atoms = [atom for atom in all_atoms if atom.element != 'H']
    atom_coords = np.array([atom.coord for atom in all_heavy_atoms])

    mol_atoms = list(mol.GetAtoms())
    mol_atoms = [a.GetSymbol() for a in mol_atoms]

    c = mol.GetConformer()
    mol_atom_coords = c.GetPositions()

    p_atoms_vdw = np.array([vdw_radii_table[a.element] for a in all_heavy_atoms])
    c_atoms_vdw = np.array([vdw_radii_table[a] for a in mol_atoms])
    dis = cdist(atom_coords, mol_atom_coords)
    base_vdw_dis = p_atoms_vdw.reshape(-1, 1) + c_atoms_vdw.reshape(1, -1)

    clashScore, overlap, clash_n, n = compute_clash_score(dis, base_vdw_dis, clash_thr=4)
    if verbose:
        return clashScore, overlap, clash_n, n
    return clashScore

def compute_side_chain_metrics_with_parser(pdb_model, rdkit_mol, vdw_radii_table=vdw_radii_table, verbose=True):
    """The measure is whether the distance between atoms is less than the sum of their van der Waals radii (i.e., whether a spatial conflict has occurred)."""
    # parser = MMCIFParser(QUIET=True) if pdbFile[-4:] == ".cif" else PDBParser(QUIET=True)
    # s = parser.get_structure(pdbFile, pdbFile)
    s  = pdb_model
    mol = rdkit_mol
    # compute clash.
    all_atoms = list(s.get_atoms())
    all_heavy_atoms = [atom for atom in all_atoms if atom.element != 'H']
    atom_coords = np.array([atom.coord for atom in all_heavy_atoms])

    mol_atoms = list(mol.GetAtoms())
    mol_atoms = [a.GetSymbol() for a in mol_atoms]

    c = mol.GetConformer()
    mol_atom_coords = c.GetPositions()

    p_atoms_vdw = np.array([vdw_radii_table[a.element] for a in all_heavy_atoms])
    c_atoms_vdw = np.array([vdw_radii_table[a] for a in mol_atoms])
    dis = cdist(atom_coords, mol_atom_coords)
    base_vdw_dis = p_atoms_vdw.reshape(-1, 1) + c_atoms_vdw.reshape(1, -1)

    # clashScore, overlap, clash_n, n = compute_clash_score(dis, base_vdw_dis, clash_thr=4, clash_tolerate=1.0)
    clashScore, overlap, clash_n, n = compute_clash_score_af3(dis, base_vdw_dis, clash_thr=1.5)
    if verbose:
        return clashScore, overlap, clash_n, n
    return clashScore

def compute_side_chain_metrics_with_multiconf(pdb_model, rdkit_file, vdw_radii_table=vdw_radii_table, verbose=False):
    """The measure is whether the distance between atoms is less than the sum of their van der Waals radii (i.e., whether a spatial conflict has occurred)."""
    s  = pdb_model
    suppl = Chem.SDMolSupplier(rdkit_file, sanitize=False, removeHs=False)
    mol = None

    for idx, entry in enumerate(suppl):
        if entry is None:
            continue
        if idx == 0:
            mol = entry  
        else:
            conf = entry.GetConformer()
            mol.AddConformer(conf, assignId=True)

    # compute clash.
    all_atoms = list(s.get_atoms())
    all_heavy_atoms = [atom for atom in all_atoms if atom.element != 'H']
    atom_coords = np.array([atom.coord for atom in all_heavy_atoms])

    mol_atoms = list(mol.GetAtoms())
    mol_atoms = [a.GetSymbol() for a in mol_atoms]
    p_atoms_vdw = np.array([vdw_radii_table[a.element] for a in all_heavy_atoms])
    c_atoms_vdw = np.array([vdw_radii_table[a] for a in mol_atoms])
    base_vdw_dis = p_atoms_vdw.reshape(-1, 1) + c_atoms_vdw.reshape(1, -1)

    clashScore_list = []
    num_conformers = mol.GetNumConformers()
    for i in range(num_conformers):
        c = mol.GetConformer(i)
        mol_atom_coords = c.GetPositions()
        dis = cdist(atom_coords, mol_atom_coords)
        # clashScore, overlap, clash_n, n = compute_clash_score(dis, base_vdw_dis, clash_thr=4, clash_tolerate=1.0)
        clashScore, overlap, clash_n, n = compute_clash_score_af3(dis, base_vdw_dis, clash_thr=1.5)
        clashScore_list.append(clashScore)
    if verbose:
        return clashScore_list, overlap, clash_n, n
    return clashScore_list