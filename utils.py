import itertools
import re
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


def _iterate_xyz(xyz_file_path):
    """Yield (comment, atom rows) for every frame of an xyz file, and check them.

    An incomplete last frame, as left by a run that was stopped, is skipped with a warning.
    """
    symbols = None
    num_frames = 0
    with open(xyz_file_path, 'r') as file:
        for line in file:
            if not line.strip():
                continue
            frame = f"{xyz_file_path}, frame {num_frames + 1}"
            try:
                num_atoms = int(line)
            except ValueError:
                raise ValueError(f"{frame}: expected the number of atoms, found '{line.strip()[:60]}'") from None
            comment = file.readline()
            rows = [row.split() for row in itertools.islice(file, num_atoms)]
            if len(rows) < num_atoms or any(len(row) < 4 for row in rows):
                if not any(rest.strip() for rest in file):
                    warnings.warn(f"{xyz_file_path}: the last frame is incomplete and was skipped")
                    break
                raise ValueError(f"{frame}: an atom line has no x, y, z")

            frame_symbols = [row[0] for row in rows]
            if symbols is None:
                symbols = frame_symbols
            elif len(symbols) != num_atoms:
                raise ValueError(f"{frame} has {num_atoms} atoms, but the first frame has {len(symbols)}")
            elif symbols != frame_symbols:
                raise ValueError(f"{frame}: the order of the atoms is not the same as in the first frame")
            try:
                finite = np.all(np.isfinite(np.array([row[1:4] for row in rows], dtype=float)))
            except ValueError:
                finite = False
            if not finite:
                raise ValueError(f"{frame}: some positions are not numbers")
            num_frames += 1
            yield comment, rows
    if num_frames == 0:
        raise ValueError(f"{xyz_file_path}: no complete frame found")


def _xyz_cell(comment):
    """The cell from a Lattice="..." entry (extended xyz), or None."""
    match = re.search(r'Lattice\s*=\s*["{\[]([^"}\]]*)["}\]]', comment, re.IGNORECASE)
    if match is None:
        return None
    values = match.group(1).replace(',', ' ').split()
    if len(values) != 9:
        raise ValueError(f"The Lattice entry needs 9 numbers: {match.group(0)}")
    return np.array(values, dtype=float).reshape(3, 3)


def _join_cells(cells, xyz_file_path):
    missing = sum(cell is None for cell in cells)
    if missing == len(cells):
        return None
    if missing:
        raise ValueError(f"{xyz_file_path}: {missing} of {len(cells)} frames have no Lattice entry")
    return np.array(cells)


def read_xyz_info(xyz_file_path):
    """Check an xyz file and return num_atoms, num_frames and cells (frames x 3 x 3, or None)."""
    cells = []
    for comment, rows in _iterate_xyz(xyz_file_path):
        cells.append(_xyz_cell(comment))
        num_atoms = len(rows)
    return {'num_atoms': num_atoms, 'num_frames': len(cells), 'cells': _join_cells(cells, xyz_file_path)}


def load_xyz_with_cells(xyz_file_path):
    """Same as load_xyz_with_numpy, and also returns the cells (frames x 3 x 3, or None)."""
    data = []
    cells = []
    for comment, rows in _iterate_xyz(xyz_file_path):
        data.extend(rows)
        cells.append(_xyz_cell(comment))
        num_atoms = len(rows)

    num_columns = min(len(row) for row in data)
    data = np.array([row[:num_columns] for row in data], dtype=object)
    return data, num_atoms, len(cells), _join_cells(cells, xyz_file_path)


def load_xyz_with_numpy(xyz_file_path):
    """Read an xyz trajectory.

    Returns the atom lines of all frames as one object array (one row per atom
    and frame, columns: element, x, y, z, ...), the number of atoms per frame
    and the number of frames. Stops if the atoms change between frames.
    """
    return load_xyz_with_cells(xyz_file_path)[:3]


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
    frac_coords[frac_coords >= 1] = 0  # a tiny negative value rounds up to 1
    return np.dot(frac_coords, cell_vectors)


def perpendicular_heights(cell_vectors):
    """Distance between opposite faces of the cell, along each of a, b and c."""
    return 1 / np.linalg.norm(np.linalg.inv(cell_vectors), axis=0)


def periodic_images(sites, cell_vectors, cutoff, return_indices=False):
    """All periodic images of the sites that can be within the cutoff of a point in the cell.

    With return_indices=True, also returns the index of the site of each image.
    """
    margins = cutoff / perpendicular_heights(cell_vectors)
    ranges = [np.arange(-n, n + 1) for n in np.ceil(margins).astype(int)]
    fractions = np.dot(apply_periodic_boundaries(sites, cell_vectors), np.linalg.inv(cell_vectors))
    indices = np.arange(len(fractions))
    for axis, (margin, shifts) in enumerate(zip(margins, ranges)):
        fractions = np.repeat(fractions[None], len(shifts), axis=0)
        fractions[:, :, axis] += shifts[:, None]
        fractions = fractions.reshape(-1, 3)
        indices = np.tile(indices, len(shifts))
        inside = (fractions[:, axis] > -margin - 1e-6) & (fractions[:, axis] < 1 + margin + 1e-6)
        fractions, indices = fractions[inside], indices[inside]
    images = np.dot(fractions, cell_vectors)
    return (images, indices) if return_indices else images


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
