"""Reading, checking and unwrapping trajectories. All other modules read through here.

Definite errors in the input (missing or impossible cells, broken numbers, atoms
that change between frames) stop with a ValueError. Things that only look wrong
give a warning.
"""
import os
import struct
import warnings

import MDAnalysis as mda
import numpy as np
from ase.geometry import cell_to_cellpar
from MDAnalysis.lib.mdamath import triclinic_vectors
from scipy.spatial import cKDTree

from lammps_dump import is_lammps_data, is_lammps_dump, load_dump, names_from_masses
from utils import apply_periodic_boundaries, periodic_images, perpendicular_heights, read_xyz_info


def cell_matrix(cell):
    """Check a cell and return it as a 3 x 3 matrix with one vector per row (Å).

    Accepts a 3 x 3 matrix or [a, b, c, alpha, beta, gamma] in Å and degrees. The
    second form gives a along x and b in the xy plane.
    """
    cell = np.array(cell, dtype=float)
    if cell.shape not in ((3, 3), (6,)):
        raise ValueError("A cell must be a 3 x 3 matrix or [a, b, c, alpha, beta, gamma], "
                         f"not an array of shape {cell.shape}")
    if not np.all(np.isfinite(cell)):
        raise ValueError(f"The cell contains values that are not numbers: {cell.tolist()}")
    if cell.shape == (6,):
        parameters = cell
        if np.any(parameters[:3] <= 0):
            raise ValueError(f"The cell lengths must be larger than 0: {parameters.tolist()}")
        cell = triclinic_vectors(parameters, dtype=np.float64)
        if not np.any(cell):
            raise ValueError(f"No cell has these lengths and angles: {parameters.tolist()}")
    lengths = np.linalg.norm(cell, axis=1)
    if np.any(lengths == 0) or abs(np.linalg.det(cell)) < 1e-6 * np.prod(lengths):
        raise ValueError(f"The cell has no volume: {cell.tolist()}")
    return cell


def follow_cell(cell, previous):
    """Return the cell with the vectors that continue those of the previous frame.

    LAMMPS replaces a strongly tilted cell by another one of the same lattice, for
    example b by b - a ("flip"). The atoms do not move, but their fractions of the
    cell do, so the vectors must stay the same to follow atoms from frame to frame.
    """
    if previous is None:
        return cell
    combination = np.round(np.dot(previous, np.linalg.inv(cell)))
    if np.array_equal(combination, np.eye(3)) or round(abs(np.linalg.det(combination))) != 1:
        return cell
    return np.dot(combination, cell)


def _check_dcd_size(path):
    """Warn if a dcd file was cut off. Only handles the usual layout and ignores others."""
    with open(path, 'rb') as file:
        head = file.read(92)
        if len(head) < 92:
            return
        for order in '<>':
            if struct.unpack(order + 'i', head[:4])[0] == 84 and head[4:8] == b'CORD':
                break
        else:
            return
        control = struct.unpack(order + '20i', head[8:88])
        title_size = struct.unpack(order + 'i', file.read(4))[0]
        file.seek(title_size + 4, 1)
        atoms_record = file.read(12)
        if len(atoms_record) < 12:
            return
        num_atoms = struct.unpack(order + '3i', atoms_record)[1]
        header_size = file.tell()
    has_fixed_atoms, has_cell, has_fourth_dimension = control[8] != 0, control[10] != 0, control[11] != 0
    if has_fixed_atoms:
        return
    frame_size = (56 if has_cell else 0) + (4 if has_fourth_dimension else 3) * (4 * num_atoms + 8)
    num_frames, rest = divmod(os.path.getsize(path) - header_size, frame_size)
    if rest:
        warnings.warn(f"{path}: the last frame is incomplete and was skipped")
    if control[0] > num_frames:
        warnings.warn(f"{path}: the header announces {control[0]} frames, but the file has {num_frames}")


def select_by_number(universe, indices_1_based):
    """The atoms with these atom numbers (starting at 1)."""
    num_atoms = len(universe.atoms)
    for index in indices_1_based:
        if not 1 <= index <= num_atoms:
            raise ValueError(f"Atom index {index} is outside 1 to {num_atoms} (indices start at 1)")
    return universe.atoms[[index - 1 for index in indices_1_based]]


def select_ions(universe, ion):
    """The atoms with this name (in upper or lower case), with a LAMMPS type ('type 5'), or with these numbers."""
    if not isinstance(ion, str):
        return select_by_number(universe, ion)
    atoms = universe.atoms
    if ion.startswith('type '):
        ions = atoms[atoms.types == ion[5:].strip()] if hasattr(atoms, 'types') else []
        if len(ions) == 0:
            raise ValueError(f"No atoms of {ion}")
        return ions
    if not hasattr(atoms, 'names'):
        raise ValueError("The file has no atom names. Pass a topology_file, such as a psf, pdb or LAMMPS data file, "
                         "or use 'type 5'")
    ions = atoms[np.array([name.upper() == ion.upper() for name in atoms.names])]
    if len(ions) == 0:
        raise ValueError(f"No atoms named {ion}. Names in the file: {', '.join(sorted(set(atoms.names)))}")
    return ions


def select_sites(universe, n_indices=None):
    """The N atoms with these atom numbers, or every atom named N."""
    if n_indices is not None:
        return select_by_number(universe, n_indices)
    if not hasattr(universe.atoms, 'names'):
        raise ValueError("The file has no atom names. Pass n_indices or a topology_file")
    sites = universe.select_atoms("name N")
    numbered = sorted({name for name in universe.atoms.names if name[:1] == 'N' and name[1:].isdigit()})
    if len(sites) == 0:
        raise ValueError(f"No atoms named N. Pass n_indices. Names in the file: "
                         f"{', '.join(sorted(set(universe.atoms.names)))}")
    if numbered:
        warnings.warn(f"Only atoms named N are used, not {', '.join(numbered)}. "
                      "Pass n_indices to choose the N atoms")
    return sites


class Trajectory:
    """A trajectory with a checked cell and checked positions in every frame.

    The cell comes from cell_vectors if given, then from the Lattice entry of an
    extended xyz file, then from the box of each frame. A box only stores lengths
    and angles, so it is assumed that a lies along x and b in the xy plane.
    """

    def __init__(self, trajectory_file, topology_file=None, cell_vectors=None):
        files = trajectory_file if isinstance(trajectory_file, (list, tuple)) else [trajectory_file]
        self.files = [str(file) for file in files]
        self.name = ', '.join(str(file) for file in files)
        for file in list(files) + ([topology_file] if topology_file is not None else []):
            if not os.path.isfile(file):
                raise FileNotFoundError(f"File not found: {file}")

        self.cell_vectors = None if cell_vectors is None else cell_matrix(cell_vectors)
        self._xyz_cells = None
        xyz_files = [read_xyz_info(file) for file in files if str(file).lower().endswith('.xyz')]
        for file in files:
            if str(file).lower().endswith('.dcd'):
                _check_dcd_size(file)

        dumps = [is_lammps_dump(file) for file in files]
        if any(dumps):
            if not all(dumps):
                raise ValueError("LAMMPS dump files cannot be combined with other files")
            self.universe, incomplete = load_dump(files, topology_file)
            for file in incomplete:
                warnings.warn(f"{file}: the last frame is incomplete and was skipped")
        elif topology_file is None:
            self.universe = mda.Universe(trajectory_file)
        else:
            options = {'topology_format': 'DATA'} if is_lammps_data(topology_file) else {}
            self.universe = mda.Universe(topology_file, trajectory_file, **options)
        atoms = self.universe.atoms
        if not hasattr(atoms, 'names') and hasattr(atoms, 'types') and np.any(getattr(atoms, 'masses', 0) > 1.5):
            # A LAMMPS data file has masses but no names
            self.universe.add_TopologyAttr('names', names_from_masses(atoms.masses))
        self.num_frames = len(self.universe.trajectory)
        if len(xyz_files) == len(files):
            if sum(info['num_frames'] for info in xyz_files) != self.num_frames:
                raise ValueError(f"{self.name}: the frames could not be read reliably")
            if all(info['cells'] is not None for info in xyz_files):
                self._xyz_cells = np.concatenate([info['cells'] for info in xyz_files])
        self._structure_checked = False

    def file_cell(self, ts):
        """The cell stored in the file for this frame, or None."""
        if self._xyz_cells is not None:
            return cell_matrix(self._xyz_cells[ts.frame])
        dimensions = ts.dimensions
        if dimensions is None or not np.any(dimensions[:3]):
            return None
        try:
            cell = cell_matrix(dimensions)
        except ValueError as error:
            raise ValueError(f"{self.name}, frame {ts.frame}: {error}") from None
        return cell

    def frames(self, start_frame=0, need_cell=True):
        """Yield (ts, cell) for each frame. With need_cell=False, the cell in the file is ignored."""
        if not 0 <= start_frame < self.num_frames:
            raise ValueError(f"start_frame is {start_frame}, but the trajectory has {self.num_frames} frames")
        largest_length = largest_angle = 0.0
        previous = None
        for ts in self.universe.trajectory[start_frame:]:
            if not np.all(np.isfinite(ts.positions)):
                raise ValueError(f"{self.name}, frame {ts.frame}: some positions are not numbers")

            cell = self.cell_vectors
            if cell is None and need_cell:
                cell = self.file_cell(ts)
                if cell is not None:
                    cell = previous = follow_cell(cell, previous)
            elif cell is not None:
                try:
                    stored = self.file_cell(ts)
                except ValueError:
                    stored = None  # cell_vectors replaces a broken cell in the file
                if stored is not None:
                    given, found = cell_to_cellpar(cell), cell_to_cellpar(stored)
                    largest_length = max(largest_length, np.max(np.abs(found[:3] / given[:3] - 1)))
                    largest_angle = max(largest_angle, np.max(np.abs(found[3:] - given[3:])))
            if need_cell:
                if cell is None:
                    raise ValueError(f"{self.name}, frame {ts.frame}: there is no unit cell. Pass cell_vectors")
                volume_per_atom = abs(np.linalg.det(cell)) / len(ts.positions)
                if volume_per_atom < 1.0:
                    raise ValueError(f"{self.name}, frame {ts.frame}: the cell has only {volume_per_atom:.2g} Å³ "
                                     "per atom, so it is wrong or not in Å")
                if not self._structure_checked:
                    self._structure_checked = True
                    self._check_structure(ts.positions.astype(float), cell)
            yield ts, cell
        if largest_length > 0.01 or largest_angle > 1:
            warnings.warn(f"The cell in the trajectory differs from cell_vectors by up to {largest_length:.1%} in "
                          f"length and {largest_angle:.1f}° in angle. Pass cell_vectors=None to use the cell of "
                          "each frame")

    def _check_structure(self, positions, cell):
        """Look for signs that the cell or the atom order does not fit the positions."""
        close = 0.6
        images = cKDTree(periodic_images(positions, cell, close))
        points = cKDTree(apply_periodic_boundaries(positions, cell))
        across = points.count_neighbors(images, close)
        direct = cKDTree(positions)
        if across > direct.count_neighbors(direct, close):
            warnings.warn(f"{self.name}: some atoms are within {close} Å of a periodic image of another atom. "
                          "The cell, or its orientation, probably does not fit the positions")

        try:
            bonds = self.universe.bonds.indices
        except (AttributeError, mda.exceptions.NoDataError):
            return
        if len(bonds):
            step = np.dot(positions[bonds[:, 0]] - positions[bonds[:, 1]], np.linalg.inv(cell))
            lengths = np.linalg.norm(np.dot(step - np.round(step), cell), axis=1)
            if np.any(lengths > 3.5):
                warnings.warn(f"{self.name}: {np.sum(lengths > 3.5)} of {len(bonds)} bonds in the topology are longer "
                              f"than 3.5 Å (longest {lengths.max():.1f} Å). The atom order, the cell or its "
                              "orientation probably does not match the topology")


class Unwrapper:
    """Removes the jumps at the cell boundary, one frame at a time, in any cell.

    The first frame stays as it is. An atom that moves by more than half a cell
    between two frames cannot be followed, so watch largest_step (a fraction of
    the cell). Both methods are the same if the cell does not change.

    method='lattice' adds whole cell vectors of the current frame. Distances
    between atoms stay correct, but in a changing cell the distance travelled
    contains the change of the cell, multiplied by the number of cells crossed.
    method='displacement' adds up the steps. This is right for diffusion in a
    changing cell, for single atoms only: distances between atoms are not kept.
    See Bullerjahn et al., J. Chem. Theory Comput. 2023, arXiv:2303.09418.
    """

    def __init__(self, method='lattice'):
        if method not in ('lattice', 'displacement'):
            raise ValueError(f"method must be 'lattice' or 'displacement', not {method!r}")
        self.method = method
        self.largest_step = 0.0
        self._previous = None

    def __call__(self, positions, cell):
        positions = np.asarray(positions, dtype=float)
        inverse = np.linalg.inv(cell)
        fractions = np.dot(positions, inverse)
        if self._previous is None:
            self._images = np.zeros_like(positions)
            self._unwrapped = positions.copy()
        else:
            step = fractions - self._previous[0]
            jumps = np.round(step)
            self.largest_step = max(self.largest_step, np.max(np.abs(step - jumps), initial=0))
            if self.method == 'lattice':
                self._images -= jumps
                self._unwrapped = np.dot(fractions + self._images, cell)
            else:
                step = np.dot(positions - self._previous[1], inverse)
                self._unwrapped = self._unwrapped + np.dot(step - np.round(step), cell)
        self._previous = fractions, positions
        return self._unwrapped.copy()

    def warn_if_ambiguous(self):
        # Beyond half a cell per frame, the direction of a move cannot be known
        if self.largest_step > 0.4:
            warnings.warn("Some atoms move by more than 40% of the cell between two frames, so crossings of the "
                          "cell boundary may be missed or invented. Save frames more often")


def unwrap_positions(positions, cells, method='lattice'):
    """Unwrap an array of positions (frames x atoms x 3).

    cells is one 3 x 3 cell, or one for every frame (frames x 3 x 3).
    """
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 3 or positions.shape[2] != 3:
        raise ValueError(f"positions must have the shape frames x atoms x 3, not {positions.shape}")
    if not np.all(np.isfinite(positions)):
        raise ValueError("Some positions are not numbers")
    cells = np.asarray(cells, dtype=float)
    if cells.ndim == 3 and len(cells) != len(positions):
        raise ValueError(f"There are {len(cells)} cells for {len(positions)} frames")
    if cells.ndim != 3:
        cells = [cells] * len(positions)
    unwrapper = Unwrapper(method)
    unwrapped = []
    previous = None
    for frame, cell in zip(positions, cells):
        previous = follow_cell(cell_matrix(cell), previous)
        unwrapped.append(unwrapper(frame, previous))
    unwrapped = np.array(unwrapped)
    unwrapper.warn_if_ambiguous()
    return unwrapped


def unwrap_trajectory(trajectory_file, output_file, topology_file=None, cell_vectors=None, method='lattice',
                      start_frame=0):
    """Write a copy of a trajectory without jumps at the cell boundary. See Unwrapper for the methods.

    Molecules that are split over the boundary in the first frame stay split.
    """
    trajectory = Trajectory(trajectory_file, topology_file, cell_vectors)
    files = trajectory_file if isinstance(trajectory_file, (list, tuple)) else [trajectory_file]
    if os.path.exists(output_file) and any(os.path.samefile(file, output_file) for file in files):
        raise ValueError("output_file is the same as the input file")
    unwrapper = Unwrapper(method)
    with mda.Writer(str(output_file), trajectory.universe.atoms.n_atoms) as writer:
        for ts, cell in trajectory.frames(start_frame):
            ts.positions = unwrapper(ts.positions, cell)
            ts.dimensions = cell_to_cellpar(cell)
            writer.write(trajectory.universe.atoms)
    unwrapper.warn_if_ambiguous()


def check_trajectory(trajectory_file, topology_file=None, cell_vectors=None, verbose=True):
    """Read every frame, report the cell and the motion, and stop at the first error.

    Returns a dictionary: num_atoms, num_frames, cells (a, b, c, alpha, beta,
    gamma per frame), volumes, heights (distance between opposite faces),
    largest_step (Å), largest_step_fraction and repeated_frames.
    """
    trajectory = Trajectory(trajectory_file, topology_file, cell_vectors)
    unwrapper = Unwrapper('displacement')
    cells, volumes, heights, repeated = [], [], [], []
    previous = unwrapped = None
    largest_step = 0.0
    for ts, cell in trajectory.frames():
        cells.append(cell_to_cellpar(cell))
        volumes.append(abs(np.linalg.det(cell)))
        heights.append(perpendicular_heights(cell))
        if previous is not None and np.array_equal(previous, ts.positions):
            repeated.append(ts.frame)
        previous = ts.positions.copy()
        last, unwrapped = unwrapped, unwrapper(ts.positions, cell)
        if last is not None:
            largest_step = max(largest_step, np.linalg.norm(unwrapped - last, axis=1).max())
    unwrapper.warn_if_ambiguous()
    if repeated:
        warnings.warn(f"{len(repeated)} frames are the same as the frame before (first: {repeated[0]}). "
                      "This happens when runs are joined after a restart")

    report = {'num_atoms': trajectory.universe.atoms.n_atoms, 'num_frames': trajectory.num_frames,
              'cells': np.array(cells), 'volumes': np.array(volumes), 'heights': np.array(heights),
              'largest_step': largest_step, 'largest_step_fraction': unwrapper.largest_step,
              'repeated_frames': repeated}
    if verbose:
        print(f"{trajectory.name}: {report['num_atoms']} atoms, {report['num_frames']} frames")
        for name, unit, column in zip(('a', 'b', 'c', 'alpha', 'beta', 'gamma'), 'ÅÅÅ°°°', report['cells'].T):
            print(f"  {name:6}{column.mean():10.3f} {unit}   (from {column.min():.3f} to {column.max():.3f})")
        print(f"  volume{report['volumes'].mean():10.1f} Å³  (from {min(volumes):.1f} to {max(volumes):.1f})")
        print(f"  half of the smallest distance between opposite faces: {report['heights'].min() / 2:.3f} Å")
        print(f"  largest move between two frames: {largest_step:.3f} Å ({unwrapper.largest_step:.0%} of the cell)")
    return report
