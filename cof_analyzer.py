import numpy as np
import MDAnalysis as mda
import matplotlib.pyplot as plt
from utils import apply_periodic_boundaries, calculate_minimum_distance, minimum_image_distances

BOLTZMANN = 0.0019872043  # kcal/(mol K)

class COFAnalyzer:
    def __init__(self, trajectory_file, cell_vectors, topology_file=None, temperature=300.0):
        """trajectory_file alone is enough if it holds atom names (xyz, pdb, ...).
        A dcd file does not, so it also needs a topology_file (psf, pdb, ...).
        """
        if topology_file is None:
            self.universe = mda.Universe(trajectory_file)
        else:
            self.universe = mda.Universe(topology_file, trajectory_file)
        if not hasattr(self.universe.atoms, 'names'):
            raise ValueError(f"{trajectory_file} has no atom names. "
                             "Pass a topology_file, such as a psf or pdb file")
        self.cell_vectors = np.array(cell_vectors, dtype=float)
        self.temperature = temperature
        self.kT = BOLTZMANN * temperature  # kcal/mol

    def analyze_anion_distribution(self, anion_name):
        """Return, for every anion in every frame, the distance to the nearest N atom (Å)
        and the position along the c vector as a fraction of the cell (0 to 1).

        Use calculate_pmf() on either of them to get a PMF.
        """
        anions = self.universe.select_atoms(f"name {anion_name}")
        N_atoms = self.universe.select_atoms("name N")
        
        if len(anions) == 0 or len(N_atoms) == 0:
            raise ValueError(f"No atoms found for anion {anion_name} or N atoms")
        
        inv_cell = np.linalg.inv(self.cell_vectors)
        distances = []
        z_positions = []
        
        for ts in self.universe.trajectory:
            anion_pos = apply_periodic_boundaries(anions.positions, self.cell_vectors)
            distances.append(minimum_image_distances(
                anion_pos, N_atoms.positions, self.cell_vectors).min(axis=1))
            z_positions.append(np.dot(anion_pos, inv_cell)[:, 2])
        
        return np.concatenate(distances), np.concatenate(z_positions)

    def calculate_minimum_distance(self, point1, point2):
        return calculate_minimum_distance(point1, point2, self.cell_vectors)

    def calculate_pmf(self, data, bins=50):
        """Return bin centers and -kT ln(P / P_max) in kcal/mol. Bins never visited are inf."""
        hist, bin_edges = np.histogram(data, bins=bins, density=True)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        with np.errstate(divide='ignore'):
            pmf = -self.kT * np.log(hist / np.max(hist))
        return bin_centers, pmf

    def plot_pmf(self, bin_centers, pmf, xlabel='Distance (Å)'):
        plt.figure(figsize=(10, 6))
        plt.plot(bin_centers, pmf, 'b-', linewidth=2)
        plt.xlabel(xlabel)
        plt.ylabel('PMF (kcal/mol)')
        plt.title('Potential of Mean Force')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.show()
