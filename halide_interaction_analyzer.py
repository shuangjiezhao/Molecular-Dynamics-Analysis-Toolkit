import warnings

import numpy as np
import pandas as pd
import MDAnalysis as mda
import matplotlib.pyplot as plt
from MDAnalysis.lib.distances import distance_array
from distributions import radial_distribution
from utils import minimum_image_distances

class HalideInteractionAnalyzer:
    def __init__(self, psf_file, dcd_file, positive_n_indices, interaction_cutoff=3.0, halide_name='CL', halide_resname='LIG', cell_vectors=None):
        """positive_n_indices are atom numbers starting at 1 (VMD counts from 0).

        An N-halide pair interacts when it is within interaction_cutoff (Å). The
        contact distance grows from F to I, so choose the cutoff for each halide,
        for example at the first minimum of calculate_rdf().

        Distances use the nearest periodic image. The cell is read from every
        frame of the trajectory, assuming a along x and b in the xy plane. Pass
        cell_vectors (3 x 3) if the file has no cell or uses another orientation.
        """
        self.universe = mda.Universe(psf_file, dcd_file)
        self.positive_n_indices = positive_n_indices
        self.interaction_cutoff = interaction_cutoff
        self.halide_name = halide_name.upper()
        self.halide_resname = halide_resname
        self.cell_vectors = None if cell_vectors is None else np.array(cell_vectors, dtype=float)
        
        # Select N atoms and Halide ions
        num_atoms = len(self.universe.atoms)
        for idx in positive_n_indices:
            if not 1 <= idx <= num_atoms:
                raise ValueError(f"Atom index {idx} is outside 1 to {num_atoms} (indices start at 1)")
        self.n_atoms = self.universe.atoms[[idx-1 for idx in positive_n_indices]]
        other_names = sorted({name for name in self.n_atoms.names if not name.upper().startswith('N')})
        if other_names:
            warnings.warn(f"positive_n_indices includes atoms named {', '.join(other_names)}. "
                          "Check that the indices start at 1")

        atoms = self.universe.atoms
        is_halide = np.array([name.upper() == self.halide_name for name in atoms.names])
        self.halide_ions = atoms[is_halide & (atoms.resnames == self.halide_resname)]
        if len(self.halide_ions) == 0:
            raise ValueError(
                f"No atoms with name {self.halide_name} and resname {self.halide_resname}. "
                f"Names in the file: {', '.join(sorted(set(atoms.names)))}. "
                f"Resnames: {', '.join(sorted(set(atoms.resnames)))}")

    def _get_cell(self, ts):
        if self.cell_vectors is not None:
            return self.cell_vectors
        if ts.dimensions is None or not np.all(ts.dimensions[:3] > 0):
            return None
        return ts.triclinic_dimensions

    def analyze_interactions(self, start_frame=0):
        """Return the number of N-halide pairs within the cutoff at each step, and
        a matrix (steps x halide ions) with the number of N atoms near each ion. start_frame skips the frames before it, such as the equilibration.
        """
        per_step_interactions = []
        halide_interaction_matrix = []
        missing_cell = False
        
        for ts in self.universe.trajectory[start_frame:]:
            cell = self._get_cell(ts)
            if cell is None:
                missing_cell = True
                distances = distance_array(self.n_atoms.positions, self.halide_ions.positions)
            else:
                distances = minimum_image_distances(self.n_atoms.positions, self.halide_ions.positions, cell)
            
            interactions_mask = distances <= self.interaction_cutoff
            step_interactions = np.sum(interactions_mask)
            per_step_interactions.append(step_interactions)
            
            step_halide_interactions = np.sum(interactions_mask, axis=0)
            halide_interaction_matrix.append(step_halide_interactions)
        
        if missing_cell:
            warnings.warn("The trajectory has no unit cell, so interactions across the cell "
                          "boundary were not counted. Pass cell_vectors to include them")
        
        halide_interaction_matrix = np.array(halide_interaction_matrix)
        return per_step_interactions, halide_interaction_matrix

    def calculate_rdf(self, r_max=10.0, bins=100, start_frame=0):
        """Return bin centers, g(r) between the N atoms and the halide ions, the outer bin
        edges, and the average number of N atoms around a halide ion up to each edge.
        """
        def frames():
            for ts in self.universe.trajectory[start_frame:]:
                cell = self._get_cell(ts)
                if cell is None:
                    raise ValueError("g(r) needs a unit cell, and the trajectory has none. Pass cell_vectors")
                yield self.halide_ions.positions, self.n_atoms.positions, cell

        return radial_distribution(frames(), r_max, bins)

    def run_analysis(self, output_prefix=None, plot=False, rolling_window=50, start_frame=0):
        """Count the interactions, and optionally save and plot them.

        output_prefix='cl' writes cl_interactions.csv and cl_per_ion.csv.
        """
        per_step_interactions, halide_interaction_matrix = self.analyze_interactions(start_frame)
        if output_prefix is not None:
            self.save_results(per_step_interactions, halide_interaction_matrix, output_prefix, rolling_window, start_frame)
        if plot:
            self.plot_interactions(per_step_interactions, rolling_window)
        return per_step_interactions, halide_interaction_matrix

    @staticmethod
    def rolling_average(per_step_interactions, rolling_window=50):
        """Centered moving average. The window is shorter at both ends."""
        return pd.Series(per_step_interactions).rolling(rolling_window, center=True, min_periods=1).mean().to_numpy()

    def save_results(self, per_step_interactions, halide_interaction_matrix, output_prefix, rolling_window=50, start_frame=0):
        steps = np.arange(len(per_step_interactions)) + start_frame
        pd.DataFrame({
            'step': steps,
            'interactions': per_step_interactions,
            'rolling_average': self.rolling_average(per_step_interactions, rolling_window),
        }).to_csv(f'{output_prefix}_interactions.csv', index=False)

        # One column per halide ion, named by its atom number (starting at 1)
        columns = [f'{self.halide_name}_{index + 1}' for index in self.halide_ions.indices]
        per_ion = pd.DataFrame(halide_interaction_matrix, columns=columns)
        per_ion.insert(0, 'step', steps)
        per_ion.to_csv(f'{output_prefix}_per_ion.csv', index=False)

    def plot_interactions(self, per_step_interactions, rolling_window=None):
        plt.figure(figsize=(12, 6))
        plt.plot(range(len(per_step_interactions)), per_step_interactions, label=f'{self.halide_name} Interactions',
                 alpha=0.4 if rolling_window else 1.0)
        if rolling_window:
            plt.plot(self.rolling_average(per_step_interactions, rolling_window), color='C0', linewidth=2,
                     label=f'Rolling average ({rolling_window} steps)')
        plt.xlabel('Trajectory Step')
        plt.ylabel('Number of Interactions')
        plt.title(f'{self.halide_name} Ion Interactions Over Time')
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()
