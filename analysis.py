import warnings

import numpy as np
import matplotlib.pyplot as plt
from utils import correct_pbc, load_xyz_with_numpy

def extract_z_coordinates_with_pbc(xyz_file_path, atom_indices_1_based, c_vector_length, reference_indices_1_based=None):
    """Return z(t) of the chosen atoms without jumps at the cell boundary, and the number of frames.

    c_vector_length is the z component of the c vector, not its length. The whole
    cell (3 x 3) is also accepted, and is needed if a or b has a z component.

    Pass reference_indices_1_based, for example the framework atoms, to subtract
    their average motion, so that a drift of the whole system does not count.
    """
    data, num_atoms, num_frames = load_xyz_with_numpy(xyz_file_path)
    reference_indices = list(reference_indices_1_based) if reference_indices_1_based is not None else []
    for index in list(atom_indices_1_based) + reference_indices:
        if not 1 <= index <= num_atoms:
            raise ValueError(f"Atom index {index} is outside 1 to {num_atoms} (indices start at 1)")

    def unwrapped_z(index_1_based):
        positions = data[index_1_based - 1::num_atoms, 1:4].astype(float)
        if np.ndim(c_vector_length) == 0:
            z_coords = correct_pbc(positions[:, 2], c_vector_length)
            largest_step = np.max(np.abs(np.diff(z_coords)), initial=0) / c_vector_length
        else:
            fractions = np.dot(positions, np.linalg.inv(c_vector_length))
            fractions = np.column_stack([correct_pbc(fraction, 1.0) for fraction in fractions.T])
            z_coords = np.dot(fractions, c_vector_length)[:, 2]
            largest_step = np.max(np.abs(np.diff(fractions, axis=0)), initial=0)
        return z_coords, largest_step

    results = [unwrapped_z(index) for index in atom_indices_1_based]
    z_coords_multi_corrected = np.array([z_coords for z_coords, _ in results])
    # Beyond half a cell per frame, the direction of a move cannot be known
    if any(largest_step > 0.4 for _, largest_step in results):
        warnings.warn("Some atoms move by more than 40% of the cell between two frames, so crossings of the "
                      "cell boundary may be missed or invented. Save frames more often")

    if reference_indices:
        reference = subtract_first_frame(np.array([unwrapped_z(index)[0] for index in reference_indices]))
        z_coords_multi_corrected = z_coords_multi_corrected - reference.mean(axis=0)
    
    return z_coords_multi_corrected, num_frames

def subtract_first_frame(z_coords_multi):
    return z_coords_multi - z_coords_multi[:, 0][:, np.newaxis]

def plot_relative_displacement(z_coords_multi_relative, num_frames, start_frame=0, end_frame=None):
    if end_frame is None:
        end_frame = num_frames
    frames = np.arange(start_frame, end_frame)
    
    plt.figure(figsize=(10, 6))
    
    for i, z_displacement in enumerate(z_coords_multi_relative):
        plt.plot(frames, z_displacement[start_frame:end_frame], label=f'Atom {i+1}')
    
    plt.xlabel('Frame Number')
    plt.ylabel('Relative Z-Displacement')
    plt.title(f'Relative Z-Displacement of Atoms (Frames {start_frame} to {end_frame})')
    plt.legend()
    plt.grid(True)
    plt.show()
