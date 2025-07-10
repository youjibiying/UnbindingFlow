import numpy as np
import pandas as pd
from scipy.spatial import cKDTree



import numpy as np
from scipy.spatial import KDTree

class SurfacePenetrationChecker:
    """Class for checking point position relative to a surface using voxel-based ray casting"""
    
    def __init__(self, surface_grid_file, voxel_size=1.0):
        """
        Initialize surface checker with preprocessed voxel data
        
        Args:
            surface_points: np.ndarray, (N,3) array of surface points
            voxel_size: float, size of voxel grid cells
        """
        self.voxel_size = voxel_size
        self.surface_points = self.load_surface_grid(surface_grid_file)
        self._build_voxel_hash(self.surface_points)
    
    @staticmethod
    def load_surface_grid(file_path):
        """
        Load the surface_grid.xyz file and extract coordinates.
        :param file_path: Path to the surface grid file
        :return: Numpy array of coordinates [x, y, z]
        """
        df = pd.read_csv(file_path, skiprows=2, sep='\s+', 
                         names=['atom', 'x', 'y', 'z'])
        return df[['x', 'y', 'z']].values
        
    def _build_voxel_hash(self, points):
        """Create voxel hash map for fast surface detection"""
        self.voxel_hash = set()
        for pt in points:
            voxel = tuple((pt // self.voxel_size).astype(int))
            self.voxel_hash.add(voxel)
    
    def is_outside(self, p0, p):
        """
        Determine if point p is outside the surface relative to reference point p0
        
        Args:
            p0: np.array, reference point known to be inside
            p: np.array, target point to check
            
        Returns:
            bool: True if p is outside the surface
        """
        # Handle coincident points
        if np.allclose(p0, p):
            return False
        
        # Initialize ray parameters
        direction = (p - p0) / np.linalg.norm(p - p0)
        current_pos = p0.copy()
        max_distance = np.linalg.norm(p - p0)
        total_travel = 0.0
        penetration_count = 0
        in_surface = False
        
        # Ray marching parameters
        base_step = 0.1 * self.voxel_size
        free_space_step = self.voxel_size
        
        while total_travel < max_distance:
            # Get current voxel
            current_voxel = tuple((current_pos // self.voxel_size).astype(int))
            
            # Check surface penetration
            if current_voxel in self.voxel_hash:
                if not in_surface:  # New penetration event
                    penetration_count += 1
                    in_surface = True
                step = base_step
            else:
                in_surface = False
                step = free_space_step
                
            # Advance position
            step_vector = direction * min(step, max_distance - total_travel)
            current_pos += step_vector
            total_travel += np.linalg.norm(step_vector)
            
            # Early exit check
            if np.linalg.norm(current_pos - p) < 1e-6:
                break

        # Odd number of penetrations means outside
        if penetration_count % 2 == 1:
            return True
        return False
        # Fallback verification using nearest surface point
        return self._fallback_verification(p0, p)
    
    def _fallback_verification(self, p0, p):
        """Secondary verification using vector direction method"""
        # Build KDTree on demand
        if not hasattr(self, '_kdtree'):
            self._kdtree = cKDTree(self.surface_points)
            
        _, idx = self._kdtree.query(p)
        nearest_point = self.surface_points[idx]
        vec_to_p = p - nearest_point
        vec_ref = p0 - nearest_point
        return np.dot(vec_to_p, vec_ref) < 0

    def nearest_surface_distance(self, p):
        if not hasattr(self, '_kdtree'):
            self._kdtree = cKDTree(self.surface_points)
        distance, idx = self._kdtree.query(p)

        return distance






class SurfaceAnalyzer:
    def __init__(self, surface_grid_file):
        """
        Initialize the SurfaceAnalyzer class.
        :param surface_grid_file: Path to the surface grid file (in .xyz format)
        """
        # Load surface grid data and initialize cKDTree
        surface_coords = self.load_surface_grid(surface_grid_file)
        self.tree = cKDTree(surface_coords)

    @staticmethod
    def load_surface_grid(file_path):
        """
        Load the surface_grid.xyz file and extract coordinates.
        :param file_path: Path to the surface grid file
        :return: Numpy array of coordinates [x, y, z]
        """
        df = pd.read_csv(file_path, skiprows=2, sep='\s+', header=None,
                         names=['atom', 'x', 'y', 'z'])
        return df[['x', 'y', 'z']].values

    def is_near_surface(self, ligand_center, max_distance=5, threshold=100, top_k=None):
        """
        Determine if the ligand center is near the protein surface.
        :param ligand_center: Ligand center coordinates, numpy array [x, y, z]
        :param max_distance: Maximum distance threshold (in Angstroms)
        :param threshold: Energy sum threshold
        :param top_k: Number of nearest points to consider (optional)
        :return: Boolean indicating whether the condition is satisfied
        """
        if top_k is not None:
            # Use cKDTree.query to find the top_k nearest points
            distances, _ = self.tree.query(ligand_center, k=top_k)
        else:
            # Find all points within the radius
            indices = self.tree.query_ball_point(ligand_center, r=max_distance)
            if not indices:
                return False
            # Get the coordinates of the points and calculate distances
            points = self.tree.data[indices]
            distances = np.linalg.norm(points - ligand_center, axis=1)

        # if top_k is not None and top_k < distances.shape[-1]:
        #     # Use np.argpartition to find the top_k nearest points
        #     partitioned_indices = np.argpartition(distances, top_k)[:top_k]
        #     distances = distances[partitioned_indices]

        # Handle possible zero distances (replace with a small value)
        epsilon = 1e-6
        distances = np.clip(distances, epsilon, None)

        # Calculate the energy sum
        f = np.sum(2.0 / distances)
        return f > threshold

# Example usage
if __name__ == "__main__":
    # Initialize the SurfaceAnalyzer with the surface grid file
    surface_analyzer = SurfaceAnalyzer("../data/ComplexDynamic/nonwater_md/1clu_ligand_GppNHP_199_dock1/surface_grid.xyz")
    
    # Example ligand center
    ligand_center = np.array([22.5000,	33.5000,	44.5000])
    
    # Check if near the surface
    result = surface_analyzer.is_near_surface(ligand_center)
    print("Is near the surface:", result)

