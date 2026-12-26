import warnings

import numpy as np
import matplotlib.pyplot as plt
from trajectory import cell_matrix, unwrap_positions
from utils import load_xyz_with_cells

def extract_z_coordinates_with_pbc(xyz_file_path, atom_indices_1_based, c_vector_length=None, reference_indices_1_based=None):
    """Return z(t) of the chosen atoms without jumps at the cell boundary, and the number of frames.

    c_vector_length is the z component of the c vector, not its length. The whole
    cell (3 x 3) is also accepted, and is needed if a or b has a z component.
    Leave it out to use the Lattice entry of every frame in an extended xyz file.

    Pass reference_indices_1_based, for example the framework atoms, to subtract
    their average motion, so that a drift of the whole system does not count.
    """
    data, num_atoms, num_frames, file_cells = load_xyz_with_cells(xyz_file_path)
    atom_indices = list(atom_indices_1_based)
    reference_indices = list(reference_indices_1_based) if reference_indices_1_based is not None else []
    for index in atom_indices + reference_indices:
        if not 1 <= index <= num_atoms:
            raise ValueError(f"Atom index {index} is outside 1 to {num_atoms} (indices start at 1)")

    if c_vector_length is None:
        if file_cells is None:
            raise ValueError(f"{xyz_file_path} has no Lattice entry. Pass c_vector_length")
        cells = file_cells
    elif np.ndim(c_vector_length) == 0:
        if not np.isfinite(c_vector_length) or c_vector_length <= 0:
            raise ValueError(f"c_vector_length must be larger than 0, not {c_vector_length}")
        # Only z is used, so the size along x and y does not matter
        cells = np.diag([1.0, 1.0, c_vector_length])
    else:
        cells = cell_matrix(c_vector_length)
    if c_vector_length is not None and file_cells is not None:
        difference = np.max(np.abs(file_cells[:, 2, 2] / np.atleast_2d(cells)[2, 2] - 1))
        if difference > 0.01:
            warnings.warn(f"The z component of c in the file differs from the given cell by up to {difference:.1%}. "
                          "Leave out c_vector_length to use the cell of each frame")

    chosen = np.array([index - 1 for index in atom_indices + reference_indices])
    positions = data[:, 1:4].astype(float).reshape(num_frames, num_atoms, 3)[:, chosen]
    if np.ndim(c_vector_length) == 0 and c_vector_length is not None:
        positions[:, :, :2] = 0
    z_coords = unwrap_positions(positions, cells)[:, :, 2].T

    z_coords_multi_corrected = z_coords[:len(atom_indices)]
    if reference_indices:
        reference = subtract_first_frame(z_coords[len(atom_indices):])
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
