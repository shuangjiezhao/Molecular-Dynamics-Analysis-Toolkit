import warnings

import numpy as np
import MDAnalysis as mda
import matplotlib.pyplot as plt
from ase.geometry import cell_to_cellpar
from distributions import proximal_distribution, radial_distribution
from utils import apply_periodic_boundaries, calculate_minimum_distance, minimum_image_distances

BOLTZMANN = 0.0019872043  # kcal/(mol K)

class COFAnalyzer:
    def __init__(self, trajectory_file, cell_vectors, topology_file=None, temperature=300.0, n_indices=None):
        """trajectory_file alone is enough if it holds atom names (xyz, pdb, ...).
        A dcd file does not, so it also needs a topology_file (psf, pdb, ...).

        cell_vectors is one fixed cell for all frames. Pass None to read the cell
        from every frame, which is needed if the cell changes (constant pressure).
        This assumes a along x and b in the xy plane.

        n_indices are the atom numbers (starting at 1) of the N atoms to use, for
        example only the charged ones. The default is every atom named N.
        """
        if topology_file is None:
            self.universe = mda.Universe(trajectory_file)
        else:
            self.universe = mda.Universe(topology_file, trajectory_file)
        if not hasattr(self.universe.atoms, 'names'):
            raise ValueError(f"{trajectory_file} has no atom names. "
                             "Pass a topology_file, such as a psf or pdb file")
        self.cell_vectors = None if cell_vectors is None else np.array(cell_vectors, dtype=float)
        self.temperature = temperature
        self.kT = BOLTZMANN * temperature  # kcal/mol
        self.n_indices = n_indices
        if n_indices is not None:
            num_atoms = len(self.universe.atoms)
            for idx in n_indices:
                if not 1 <= idx <= num_atoms:
                    raise ValueError(f"Atom index {idx} is outside 1 to {num_atoms} (indices start at 1)")

    def _select(self, anion_name):
        anions = self.universe.select_atoms(f"name {anion_name}")
        if self.n_indices is not None:
            N_atoms = self.universe.atoms[[idx - 1 for idx in self.n_indices]]
        else:
            N_atoms = self.universe.select_atoms("name N")
            numbered = sorted({name for name in self.universe.atoms.names if name[:1] == 'N' and name[1:].isdigit()})
            if len(N_atoms) > 0 and numbered:
                warnings.warn(f"Only atoms named N are used, not {', '.join(numbered)}. "
                              "Pass n_indices to choose the N atoms")
        
        if len(anions) == 0 or len(N_atoms) == 0:
            raise ValueError(f"No atoms found for anion {anion_name} or N atoms")
        return anions, N_atoms

    def _iterate(self, anion_name, start_frame):
        """Yield the anion positions, N positions and cell of each frame."""
        anions, N_atoms = self._select(anion_name)
        largest_change = 0.0
        for ts in self.universe.trajectory[start_frame:]:
            has_cell = ts.dimensions is not None and np.all(ts.dimensions[:3] > 0)
            if self.cell_vectors is not None:
                cell = self.cell_vectors
                if has_cell:
                    lengths = cell_to_cellpar(cell)[:3]
                    largest_change = max(largest_change, np.max(np.abs(ts.dimensions[:3] / lengths - 1)))
            elif has_cell:
                cell = ts.triclinic_dimensions.astype(float)
            else:
                raise ValueError("The trajectory has no unit cell. Pass cell_vectors")
            yield anions.positions.astype(float), N_atoms.positions.astype(float), cell
        if largest_change > 0.01:
            warnings.warn(f"The cell in the trajectory differs from cell_vectors by up to {largest_change:.1%}. "
                          "Pass cell_vectors=None to use the cell of each frame")

    def analyze_anion_distribution(self, anion_name, start_frame=0, remove_drift=False):
        """Return, for every anion in every frame, the distance to the nearest N atom (Å)
        and the position along the c vector as a fraction of the cell (0 to 1).

        calculate_pmf() turns the positions into a PMF. For the distances, use
        calculate_distance_pmf(), which accounts for the volume at each distance.

        start_frame skips the frames before it, such as the equilibration.
        remove_drift=True measures the position along c relative to the N atoms,
        so that a framework that moves as a whole does not smear the result.
        """
        distances = []
        z_positions = []
        previous = None
        drift = 0.0
        largest_drift = 0.0
        
        for anions, N_atoms, cell in self._iterate(anion_name, start_frame):
            inv_cell = np.linalg.inv(cell)
            distances.append(minimum_image_distances(anions, N_atoms, cell).min(axis=1))

            # Average motion of the N atoms along c since the first frame
            N_fraction = np.dot(N_atoms, inv_cell)[:, 2]
            if previous is not None:
                step = N_fraction - previous
                drift += np.mean(step - np.round(step))
            previous = N_fraction
            largest_drift = max(largest_drift, abs(drift) * np.linalg.norm(cell[2]))

            z_fraction = np.dot(anions, inv_cell)[:, 2]
            z_positions.append((z_fraction - drift if remove_drift else z_fraction) % 1.0)
        
        if not distances:
            raise ValueError("No frames to analyze")
        if largest_drift > 0.5 and not remove_drift:
            warnings.warn(f"The N atoms move together by up to {largest_drift:.1f} Å along c, which smears the "
                          "positions along c. Pass remove_drift=True to measure relative to them")
        return np.concatenate(distances), np.concatenate(z_positions)

    def calculate_minimum_distance(self, point1, point2):
        cell = self.universe.trajectory.ts.triclinic_dimensions if self.cell_vectors is None else self.cell_vectors
        return calculate_minimum_distance(point1, point2, cell)

    def calculate_pmf(self, data, bins=50):
        """Return bin centers and -kT ln(P / P_max) in kcal/mol. Bins never visited are inf.

        This is the PMF for a position along c, where every bin has the same
        volume. For distances it also contains the volume at each distance, which
        gives a minimum even without any attraction: use calculate_distance_pmf().
        """
        hist, bin_edges = np.histogram(data, bins=bins, density=True)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        with np.errstate(divide='ignore'):
            pmf = -self.kT * np.log(hist / np.max(hist))
        return bin_centers, pmf

    def calculate_distance_pmf(self, anion_name, bins=50, start_frame=0):
        """Return bin centers and the PMF (kcal/mol) against the distance to the nearest N atom,
        corrected for the volume at each distance.

        Zero means as dense as anions spread evenly over the cell, and negative
        means more dense. Bins never visited are inf.
        """
        bin_centers, density = proximal_distribution(self._iterate(anion_name, start_frame), bins)
        return bin_centers, self._to_pmf(density)

    def calculate_rdf(self, anion_name, r_max=10.0, bins=100, start_frame=0):
        """Return bin centers, g(r) between the anions and all N atoms, the outer bin edges,
        and the average number of N atoms around an anion up to each edge.
        """
        return radial_distribution(self._iterate(anion_name, start_frame), r_max, bins)

    def calculate_rdf_pmf(self, anion_name, r_max=10.0, bins=100, start_frame=0):
        """Return bin centers and -kT ln g(r) in kcal/mol, using all N atoms and not only the nearest."""
        bin_centers, g_r, _, _ = self.calculate_rdf(anion_name, r_max, bins, start_frame)
        return bin_centers, self._to_pmf(g_r)

    def _to_pmf(self, density):
        with np.errstate(divide='ignore'):
            return -self.kT * np.log(density)

    def plot_pmf(self, bin_centers, pmf, xlabel='Distance (Å)'):
        plt.figure(figsize=(10, 6))
        plt.plot(bin_centers, pmf, 'b-', linewidth=2)
        plt.xlabel(xlabel)
        plt.ylabel('PMF (kcal/mol)')
        plt.title('Potential of Mean Force')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.show()
