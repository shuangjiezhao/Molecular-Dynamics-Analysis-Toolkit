import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from MDAnalysis.lib.distances import distance_array
from distributions import radial_distribution
from trajectory import Trajectory
from utils import minimum_image_distances, perpendicular_heights

class HalideInteractionAnalyzer:
    def __init__(self, psf_file, dcd_file, positive_n_indices, interaction_cutoff=3.0, halide_name='CL', halide_resname='LIG', cell_vectors=None, periodic=True):
        """positive_n_indices are atom numbers starting at 1 (VMD counts from 0).

        An N-halide pair interacts when it is within interaction_cutoff (Å). The
        contact distance grows from F to I, so choose the cutoff for each halide,
        for example at the first minimum of calculate_rdf().

        Distances use the nearest periodic image. The cell is read from every
        frame of the trajectory, assuming a along x and b in the xy plane. Pass
        cell_vectors if the file has no cell or uses another orientation, or
        periodic=False for a system that really has no periodic boundaries.
        halide_resname=None accepts any residue, for files without residues.
        """
        self.trajectory = Trajectory(dcd_file, psf_file, cell_vectors)
        self.universe = self.trajectory.universe
        self.periodic = periodic
        self.positive_n_indices = positive_n_indices
        self.interaction_cutoff = interaction_cutoff
        self.halide_name = halide_name.upper()
        self.halide_resname = halide_resname
        self.cell_vectors = self.trajectory.cell_vectors
        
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
        if halide_resname is not None:
            if not hasattr(atoms, 'resnames'):
                raise ValueError("The topology has no residue names. Pass halide_resname=None to ignore them")
            is_halide &= atoms.resnames == halide_resname
        self.halide_ions = atoms[is_halide]
        if len(self.halide_ions) == 0:
            resnames = sorted(set(atoms.resnames)) if hasattr(atoms, 'resnames') else ['none']
            raise ValueError(
                f"No atoms with name {self.halide_name} and resname {self.halide_resname}. "
                f"Names in the file: {', '.join(sorted(set(atoms.names)))}. "
                f"Resnames: {', '.join(resnames)}")

    def analyze_interactions(self, start_frame=0):
        """Return the number of N-halide pairs within the cutoff at each step, and
        a matrix (steps x halide ions) with the number of N atoms near each ion.

        start_frame skips the frames before it, such as the equilibration.
        """
        per_step_interactions = []
        halide_interaction_matrix = []
        smallest_half_height = np.inf
        
        for ts, cell in self.trajectory.frames(start_frame, need_cell=self.periodic):
            if not self.periodic:
                distances = distance_array(self.n_atoms.positions, self.halide_ions.positions)
            else:
                smallest_half_height = min(smallest_half_height, perpendicular_heights(cell).min() / 2)
                distances = minimum_image_distances(self.n_atoms.positions, self.halide_ions.positions, cell)
            
            interactions_mask = distances <= self.interaction_cutoff
            step_interactions = np.sum(interactions_mask)
            per_step_interactions.append(step_interactions)
            
            step_halide_interactions = np.sum(interactions_mask, axis=0)
            halide_interaction_matrix.append(step_halide_interactions)
        
        if self.interaction_cutoff > smallest_half_height:
            warnings.warn(f"The cutoff is larger than half the cell ({smallest_half_height:.2f} Å), so an ion can be near "
                          "two images of the same N atom. Each pair is still counted once")
        
        halide_interaction_matrix = np.array(halide_interaction_matrix)
        return per_step_interactions, halide_interaction_matrix

    def calculate_rdf(self, r_max=10.0, bins=100, start_frame=0):
        """Return bin centers, g(r) between the N atoms and the halide ions, the outer bin
        edges, and the average number of N atoms around a halide ion up to each edge.
        """
        def frames():
            for _, cell in self.trajectory.frames(start_frame):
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
