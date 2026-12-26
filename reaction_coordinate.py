"""PMF along a reaction coordinate whose zero is attached to the framework.

Three choices define a PMF, and each is labelled in the result:
  the coordinate   what the x axis measures ('height', 'radial' or 'distance')
  its zero         the origin: a pore center, a layer, a group of atoms or a point
  the energy zero  where the PMF is 0
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ase.geometry import get_distances
from scipy.optimize import minimize
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree
from scipy.spatial import cKDTree

from abf import warn_if_biased
from cof_analyzer import BOLTZMANN
from distributions import warn_if_volume_uncertain
from trajectory import Trajectory, Unwrapper, select_by_number, select_ions
from utils import minimum_image_distances, perpendicular_heights

KINDS = {
    'height': 'Height above the origin, perpendicular to the layers (Å)',
    'radial': 'Distance from the pore axis through the origin (Å)',
    'distance': 'Distance from the origin (Å)',
}


def group_center(positions, cell):
    """Center of a group of atoms that may be split over the cell boundary.

    The group is joined through its shortest links, so a ring that is larger than
    half the cell is handled too. Returns the center and, for a, b and c, whether
    it is defined: a layer that continues through the cell has a center along c,
    but not along a and b.
    """
    positions = np.asarray(positions, dtype=float)
    num_atoms = len(positions)
    if num_atoms == 1:
        return positions[0], np.ones(3, dtype=bool)
    inverse = np.linalg.inv(cell)
    fractions = np.dot(positions, inverse)
    distances = np.empty((num_atoms, num_atoms))
    shifts = np.empty((num_atoms, num_atoms, 3), dtype=np.int16)  # whole cells between j as stored and its nearest image
    step = max(1, 100_000 // num_atoms)
    for start in range(0, num_atoms, step):
        rows = slice(start, start + step)
        vectors, distances[rows] = get_distances(positions[rows], positions, cell=cell, pbc=True)
        shifts[rows] = np.round(np.dot(vectors, inverse) - (fractions[None] - fractions[rows, None]))

    tree = minimum_spanning_tree(np.maximum(distances, 1e-9))
    order, parents = breadth_first_order(tree, 0, directed=False)
    images = np.zeros((num_atoms, 3))
    for atom in order[1:]:
        images[atom] = images[parents[atom]] + shifts[parents[atom], atom]
    # If a link that is no longer than those used leads to another image, the group continues through the cell
    first, second = np.nonzero(distances <= 1.05 * tree.data.max())
    mismatch = images[first] + shifts[first, second] - images[second]
    return np.dot((fractions + images).mean(axis=0), cell), ~np.any(mismatch != 0, axis=0)


def _lateral_distances(points, center, cell):
    """Distance of points from the line through the center along c, over all images."""
    axis = cell[2] / np.linalg.norm(cell[2])
    across = np.linalg.svd(axis[None])[2][1:]
    # Perpendicular to c, only a and b repeat. A long third vector turns this into a 3D problem without images along c
    flat = np.zeros((3, 3))
    flat[:2, :2] = np.dot(cell[:2], across.T)
    flat[2, 2] = 10 * np.abs(flat[:2, :2]).sum()
    points = np.column_stack([np.dot(points, across.T), np.zeros(len(points))])
    return minimum_image_distances(points, np.append(np.dot(across, center), 0), flat)[:, 0]


def find_pore_center(framework_positions, cell, spacing=0.5):
    """The point that is farthest from all framework atoms, seen along c.

    Returns the center (in the middle of the cell along c) and the pore radius,
    measured to the centers of the closest atoms.
    """
    axis = cell[2] / np.linalg.norm(cell[2])
    across = np.linalg.svd(axis[None])[2][1:]
    flat = np.dot(cell[:2], across.T)
    fractions = np.dot(framework_positions, np.linalg.inv(cell))[:, :2] % 1
    shifts = np.array([[i, j] for i in range(-2, 3) for j in range(-2, 3)])
    tree = cKDTree(np.dot((fractions[None] + shifts[:, None]).reshape(-1, 2), flat))
    steps = [int(np.ceil(np.linalg.norm(vector) / spacing)) for vector in flat]
    grid = np.stack(np.meshgrid(*[np.arange(n) / n for n in steps], indexing='ij'), axis=-1).reshape(-1, 2)
    start = np.dot(grid[np.argmax(tree.query(np.dot(grid, flat))[0])], flat)
    best = minimize(lambda point: -tree.query(point)[0], start, method='Nelder-Mead',
                    options={'initial_simplex': start + spacing * np.array([[0, 0], [1, 0], [0, 1]]), 'xatol': 1e-4})
    fraction = np.dot(best.x, np.linalg.inv(flat)) % 1
    return np.dot([*fraction, 0.5], cell), -best.fun


# The squared error may be this much larger with num_blocks blocks than with 4 times as many
ERROR_GROWTH = 1.6

class PMF:
    """Result of ReactionCoordinate.calculate_pmf(). table has the columns
    coordinate (bin center), pmf, error (both kcal/mol), density (relative to an
    even spread) and samples."""

    def __init__(self, table, coordinate, origin, energy_zero, temperature):
        self.table = table
        self.coordinate = coordinate
        self.origin = origin
        self.energy_zero = energy_zero
        self.temperature = temperature

    def __str__(self):
        return (f"x axis:      {self.coordinate}\nx = 0:       {self.origin}\n"
                f"energy zero: {self.energy_zero}\ntemperature: {self.temperature} K")

    def save(self, csv_file):
        """Write the table, with the definitions as comment lines (read with pandas comment='#')."""
        with open(csv_file, 'w', encoding='utf-8') as file:
            file.writelines(f'# {line}\n' for line in str(self).splitlines())
            self.table.to_csv(file, index=False)

    def plot(self):
        table = self.table.replace(np.inf, np.nan)
        plt.figure(figsize=(10, 6))
        plt.fill_between(table['coordinate'], table['pmf'] - table['error'], table['pmf'] + table['error'],
                         color='b', alpha=0.2, linewidth=0, label='Standard error')
        plt.plot(table['coordinate'], table['pmf'], 'b-', linewidth=2)
        plt.axhline(0, color='k', linewidth=1)
        plt.axvline(0, color='k', linewidth=1, linestyle=':')
        plt.xlabel(f'{self.coordinate}\n0 = {self.origin}')
        plt.ylabel(f'PMF (kcal/mol)\n0 = {self.energy_zero}')
        plt.title(f'Potential of Mean Force at {self.temperature} K')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend()
        plt.tight_layout()
        plt.show()


class ReactionCoordinate:
    def __init__(self, trajectory_file, ion, kind, origin, topology_file=None, cell_vectors=None, temperature=300.0,
                 framework_indices=None, max_radius=None, start_frame=0):
        """Measure where the ions are, relative to an origin that moves with the framework.

        ion is an atom name such as 'CL', or a list of atom numbers starting at 1.

        kind is the coordinate:
          'height'    signed distance from the plane through the origin, parallel to
                      a and b. It repeats after one cell, so it runs from -half to
                      +half of the cell height.
          'radial'    distance from the line through the origin along c, the pore axis
          'distance'  distance from the origin in all directions

        origin is the zero of the coordinate:
          'pore'                     center of the widest pore along c, in the middle of the
                                     cell. For the height, choose a layer instead.
          [1, 2, 3]                  center of these atoms (numbers starting at 1), such as one
                                     layer, a ring around a pore, or one charged N
          [[1, 2, 3], [7, 8, 9]]     several equivalent groups. Each ion is measured from
                                     the nearest one.
          {'point': [x, y, z]}       this position (Å) in the first analyzed frame

        In every frame the origin follows its atoms. The pore center and a point
        follow the average motion of the framework: every atom except the ions, or
        framework_indices. Pass the COF atoms there if there is solvent.

        max_radius keeps only ions within this distance (Å) of the pore axis
        through the origin, for example to get the height profile inside one pore.
        """
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
        self.kind = kind
        self.max_radius = max_radius
        self.temperature = temperature
        self.kT = BOLTZMANN * temperature  # kcal/mol
        self.start_frame = start_frame
        self.trajectory = Trajectory(trajectory_file, topology_file, cell_vectors)
        self.universe = self.trajectory.universe
        self.ions = select_ions(self.universe, ion)
        self.framework = (self.universe.atoms - self.ions if framework_indices is None
                          else select_by_number(self.universe, framework_indices))

        self._groups = None  # atoms that each origin follows
        self._point = None
        if isinstance(origin, str) and origin == 'pore':
            if kind == 'height':
                raise ValueError("A pore center has no defined height. Use the atoms of one layer as the origin")
            self.origin_label = 'pore center'
        elif isinstance(origin, dict) and set(origin) == {'point'} and np.shape(origin['point']) == (3,):
            self._point = np.array(origin['point'], dtype=float)
            self.origin_label = f"point {tuple(np.round(self._point, 2).tolist())} Å in the first frame"
        elif not isinstance(origin, (str, dict)) and len(origin) > 0:
            groups = [origin] if np.ndim(origin[0]) == 0 else origin
            self._groups = [select_by_number(self.universe, group) for group in groups]
            if any(len(group.intersection(self.ions)) for group in self._groups):
                raise ValueError("The origin contains some of the ions")
            numbers = ', '.join(str(number) for number in list(groups[0])[:6]) + (', ...' if len(groups[0]) > 6 else '')
            self.origin_label = (f"center of atoms {numbers}" if len(groups) == 1
                                 else f"center of the nearest of {len(groups)} groups (first: atoms {numbers})")
        else:
            raise ValueError("origin must be 'pore', atom numbers, groups of atom numbers, or {'point': [x, y, z]}")
        if self._groups is None and len(self.framework) == 0:
            raise ValueError("There are no framework atoms. Pass framework_indices")

    def _frames(self):
        """Yield the ion positions, the origins (origins x 3) and the cell of each frame."""
        followed = self._groups if self._groups is not None else [self.framework]
        unwrappers = [Unwrapper('lattice') for _ in followed]
        centers = first = None
        for _, cell in self.trajectory.frames(self.start_frame):
            current = [unwrap(group.positions, cell).mean(axis=0) for unwrap, group in zip(unwrappers, followed)]
            if first is None:
                first, first_inverse = current, np.linalg.inv(cell)
                centers = self._first_centers(cell)
            # Motion as a fraction of the cell, so that the origin also follows a cell that changes size
            inverse = np.linalg.inv(cell)
            origins = [np.dot(np.dot(center, first_inverse) + np.dot(now, inverse) - np.dot(then, first_inverse), cell)
                       for center, now, then in zip(centers, current, first)]
            yield self.ions.positions.astype(float), np.array(origins), cell

    def _first_centers(self, cell):
        if self._point is not None:
            return [self._point]
        if self._groups is None:
            center, self.pore_radius = find_pore_center(self.framework.positions.astype(float), cell)
            return [center]
        needed = {'height': [2], 'radial': [0, 1], 'distance': [0, 1, 2]}[self.kind]
        if self.max_radius is not None:
            needed = sorted({0, 1, *needed})
        centers = []
        for group in self._groups:
            center, defined = group_center(group.positions, cell)
            undefined = ['abc'[axis] for axis in needed if not defined[axis]]
            if undefined:
                raise ValueError(f"The atoms of the origin continue through the cell along {', '.join(undefined)}, so they "
                                 "have no center there. Choose fewer atoms, 'pore' or {'point': [x, y, z]}")
            centers.append(center)
        return centers

    def _measure(self, points, origins, cell):
        """Coordinate of each point, from the origin that gives the smallest value. NaN outside max_radius."""
        values = np.empty((len(origins), len(points)))
        for row, origin in zip(values, origins):
            if self.kind == 'height':
                fraction = np.dot(points - origin, np.linalg.inv(cell))[:, 2]
                row[:] = (fraction - np.round(fraction)) * perpendicular_heights(cell)[2]
            elif self.kind == 'radial':
                row[:] = _lateral_distances(points, origin, cell)
            else:
                row[:] = minimum_image_distances(points, origin, cell)[:, 0]
            if self.max_radius is not None:
                row[_lateral_distances(points, origin, cell) > self.max_radius] = np.inf
        values = values[np.argmin(np.abs(values), axis=0), np.arange(len(points))]
        return np.where(np.isinf(values), np.nan, values)

    def calculate_values(self):
        """Return the coordinate of every ion in every frame (frames x ions, Å). NaN is outside max_radius."""
        return np.array([self._measure(*frame) for frame in self._frames()])

    def calculate_pmf(self, bins=50, energy_zero='even', num_reference=500_000, num_blocks=5):
        """Return the PMF, corrected for the volume at each value of the coordinate.

        energy_zero is where the PMF is 0:
          'even'      where the ions are as dense as if spread evenly over the analyzed region
          'minimum'   at the lowest point
          (6.0, 8.0)  the average density in this range of the coordinate, such as
                      the middle of the pore

        The volume is measured with num_reference random points that are analyzed
        in the same way as the ions. The error combines the standard error between
        num_blocks consecutive parts of the trajectory and the error of the volume.
        It is only right if the ions move through the bins many times within one
        part. If they are slower, the error bars are too small, and a warning says
        so when blocks that are 4 times shorter give a clearly smaller error.
        Bins never visited are inf.

        This counts positions, so it is only right for an unbiased trajectory. For
        an ABF run, use abf.read_abf().
        """
        if not (energy_zero in ('even', 'minimum') if isinstance(energy_zero, str) else np.shape(energy_zero) == (2,)):
            raise ValueError("energy_zero must be 'even', 'minimum' or a range (low, high)")
        warn_if_biased(self.trajectory.files)
        num_frames = self.trajectory.num_frames - self.start_frame
        if num_frames < num_blocks:
            raise ValueError(f"{num_frames} frames are too few for {num_blocks} blocks")
        random = np.random.default_rng(0)
        per_frame = max(1, num_reference // num_frames)
        values, reference, heights = [], [], []
        for ions, origins, cell in self._frames():
            values.append(self._measure(ions, origins, cell))
            reference.append(self._measure(np.dot(random.random((per_frame, 3)), cell), origins, cell))
            heights.append(perpendicular_heights(cell)[2])
        reference = np.concatenate(reference)
        reference = reference[~np.isnan(reference)]
        all_values = np.concatenate(values)
        all_values = all_values[~np.isnan(all_values)]
        if len(all_values) == 0:
            raise ValueError("No ion is inside max_radius")

        if not np.isscalar(bins):
            edges = np.asarray(bins, dtype=float)
        elif self.kind == 'height':
            edges = np.linspace(-max(heights) / 2, max(heights) / 2, bins + 1)
        else:
            edges = np.linspace(0, all_values.max(), bins + 1)
        reference_counts = np.histogram(reference, edges)[0]
        available = np.where(reference_counts > 0, reference_counts / len(reference), np.nan)
        samples = np.histogram(all_values, edges)[0]
        warn_if_volume_uncertain(reference_counts, samples)

        def shares(number):
            # share of the ions in each bin, for consecutive parts of the trajectory
            return np.array([np.histogram(part[~np.isnan(part)], edges)[0] / max(1, np.sum(~np.isnan(part)))
                             for part in np.array_split(np.array(values), number)])

        blocks = shares(num_blocks)
        # Independent blocks give the same error whatever their length. If it grows with the length, the ions
        # still remember where they were one block earlier, and even the longest blocks give too small an error
        if num_frames >= 8 * num_blocks:
            long_blocks, short_blocks = (np.sum(np.var(parts, axis=0, ddof=1)) / len(parts)
                                         for parts in (blocks, shares(4 * num_blocks)))
            if short_blocks > 0 and long_blocks > ERROR_GROWTH * short_blocks:
                warnings.warn(f"The error bars are too small: the squared error is {long_blocks / short_blocks:.1f} times "
                              f"larger with {num_blocks} blocks than with {4 * num_blocks} shorter ones, and it should "
                              "be the same. The ions move too slowly for the blocks to be independent. Use a longer "
                              "trajectory, and do not read small differences in this PMF as real")
        with np.errstate(divide='ignore', invalid='ignore'):
            density = samples / len(all_values) / available
            error = self.kT * np.std(blocks, axis=0, ddof=1) / np.sqrt(num_blocks) / (samples / len(all_values))
            error = np.hypot(error, self.kT / np.sqrt(reference_counts))
            pmf = -self.kT * np.log(density)

        if isinstance(energy_zero, str):
            offset = 0.0 if energy_zero == 'even' else np.min(pmf[np.isfinite(pmf)])
            label = ('ions spread evenly over the analyzed region' if energy_zero == 'even' else 'lowest point')
        else:
            low, high = energy_zero
            found = np.mean((all_values >= low) & (all_values <= high))
            expected = np.mean((reference >= low) & (reference <= high))
            if found == 0 or expected == 0:
                raise ValueError(f"No ion was between {low} and {high} Å, so the energy zero is not defined there")
            offset = -self.kT * np.log(found / expected)
            label = f'average between {low} and {high} Å'
        visited = np.flatnonzero(samples)
        missing = np.sum((samples == 0) & (available > 0) & (np.arange(len(samples)) > visited[0])
                         & (np.arange(len(samples)) < visited[-1]))
        if missing:
            warnings.warn(f"{missing} bins between visited regions were never visited. The barrier there is not known, "
                          "and the depths on its two sides may not be comparable")
        table = pd.DataFrame({'coordinate': (edges[:-1] + edges[1:]) / 2, 'pmf': pmf - offset, 'error': error,
                              'density': density, 'samples': samples})
        return PMF(table, KINDS[self.kind], self.origin_label, label, self.temperature)
