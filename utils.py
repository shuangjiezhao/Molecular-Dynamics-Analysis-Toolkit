import warnings

import numpy as np
from ase.geometry import get_distances

# Pairs handled at once in minimum_image_distances, to limit memory use
_MAX_PAIRS = 200_000


def correct_pbc(z_coords, c_vector_length):
    """Remove the jumps in a z(t) series caused by crossing the cell boundary.

    c_vector_length is the change in z when an atom crosses the boundary, so for
    a tilted cell it is the z component of the c vector, not its length.
    """
    z_coords = np.asarray(z_coords, dtype=float)
    half_c = c_vector_length / 2.0
    dz = np.diff(z_coords)
    crossings = (dz < -half_c).astype(int) - (dz > half_c).astype(int)

    corrected_z_coords = z_coords.copy()
    corrected_z_coords[1:] += np.cumsum(crossings) * c_vector_length
    return corrected_z_coords


def load_xyz_with_numpy(xyz_file_path):
    """Read an xyz trajectory.

    Returns the atom lines of all frames as one object array (one row per atom
    and frame, columns: element, x, y, z, ...), the number of atoms per frame
    and the number of frames. An incomplete last frame, as left by a run that
    was stopped, is dropped with a warning.
    """
    with open(xyz_file_path, 'r') as file:
        lines = file.read().splitlines()
    while lines and not lines[-1].strip():
        lines.pop()

    data = []
    num_atoms = None
    num_frames = 0
    index = 0
    while index < len(lines):
        if not lines[index].strip():
            index += 1
            continue

        frame_atoms = int(lines[index].strip())
        if num_atoms is None:
            num_atoms = frame_atoms
        elif frame_atoms != num_atoms:
            raise ValueError(
                f"{xyz_file_path}: frame {num_frames + 1} has {frame_atoms} atoms, "
                f"but the frames before it have {num_atoms}")

        rows = [line.split() for line in lines[index + 2:index + 2 + num_atoms]]
        index += 2 + num_atoms
        if index >= len(lines) and (len(rows) < num_atoms or len(rows[-1]) < 4):
            warnings.warn(f"{xyz_file_path}: the last frame is incomplete and was skipped")
            break
        if any(len(row) < 4 for row in rows):
            raise ValueError(
                f"{xyz_file_path}: frame {num_frames + 1} has an atom line without x, y, z")
        data.extend(rows)
        num_frames += 1

    if num_frames == 0:
        raise ValueError(f"{xyz_file_path}: no complete frame found")

    num_columns = min(len(row) for row in data)
    data = np.array([row[:num_columns] for row in data], dtype=object)
    return data, num_atoms, num_frames


def read_geometry_with_ase(geometry_file):
    """Read a structure file in any format ASE knows (cif, POSCAR, xyz, gen, ...).

    Returns the chemical symbols, the positions (N x 3) and the cell vectors
    (3 x 3, one vector per row). The cell is all zeros if the file has none.
    """
    from ase.io import read

    atoms = read(geometry_file)
    return atoms.get_chemical_symbols(), atoms.get_positions(), np.array(atoms.get_cell())


def apply_periodic_boundaries(coordinates, cell_vectors):
    inv_cell = np.linalg.inv(cell_vectors)
    frac_coords = np.dot(coordinates, inv_cell)
    frac_coords = frac_coords - np.floor(frac_coords)
    return np.dot(frac_coords, cell_vectors)


def minimum_image_distances(points1, points2, cell_vectors):
    """Distance from each of points1 to the nearest periodic image of each of points2.

    Works for any cell shape. Rounding fractional differences is not enough in a
    tilted cell, because the image it picks is not always the nearest one.
    Returns an array of shape (len(points1), len(points2)).
    """
    points1 = np.atleast_2d(np.asarray(points1, dtype=float))
    points2 = np.atleast_2d(np.asarray(points2, dtype=float))
    distances = np.empty((len(points1), len(points2)))
    if distances.size == 0:
        return distances

    step = max(1, _MAX_PAIRS // len(points2))
    for start in range(0, len(points1), step):
        distances[start:start + step] = get_distances(
            points1[start:start + step], points2, cell=cell_vectors, pbc=True)[1]
    return distances


def calculate_minimum_distance(point1, point2, cell_vectors):
    """Distance between two points, using the nearest periodic image."""
    return minimum_image_distances(point1, point2, cell_vectors)[0, 0]


def sphere_volume(radius):
    """Volume of a sphere."""
    return 4.0 / 3.0 * np.pi * radius ** 3


def calculate_overlap(radius1, radius2, distance):
    """Volume shared by two spheres whose centers are `distance` apart."""
    if distance >= radius1 + radius2:
        return 0.0
    if distance <= abs(radius1 - radius2):
        return sphere_volume(min(radius1, radius2))
    return (np.pi * (radius1 + radius2 - distance) ** 2
            * (distance ** 2 + 2 * distance * (radius1 + radius2) - 3 * (radius1 - radius2) ** 2)
            / (12 * distance))
