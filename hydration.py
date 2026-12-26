"""Hydration number of ions inside and outside a membrane."""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from averages import block_average
from distributions import radial_distribution
from trajectory import Trajectory, select_by_number, select_ions
from utils import apply_periodic_boundaries, periodic_images, perpendicular_heights


def count_neighbors(points, others, cell, cutoff):
    """Number of `others` within the cutoff of each point, over all periodic images."""
    images, owners = periodic_images(points, cell, cutoff, return_indices=True)
    tree = cKDTree(apply_periodic_boundaries(others, cell))
    counts = tree.query_ball_point(images, cutoff, return_length=True)
    return np.bincount(owners, weights=counts, minlength=len(points)).astype(int)


def membrane_limits(membrane_positions, cell, min_gap=6.0):
    """Lower and upper end of a membrane along c, as fractions of the cell. The upper end can be above 1.

    The region outside is the largest part of the cell without membrane atoms, so
    the membrane may lie across the cell boundary.
    """
    fractions = np.sort(np.dot(membrane_positions, np.linalg.inv(cell))[:, 2] % 1)
    gaps = np.diff(np.append(fractions, fractions[0] + 1))
    largest = int(np.argmax(gaps))
    height = perpendicular_heights(cell)[2]
    if gaps[largest] * height < min_gap:
        raise ValueError(f"The largest gap between membrane atoms along c is {gaps[largest] * height:.1f} Å, so there is no "
                         "region outside the membrane. Check that the membrane contains only the COF atoms")
    low = fractions[(largest + 1) % len(fractions)]
    return low, low + 1 - gaps[largest]


def find_water_oxygens(universe, positions, cell):
    """Index of every O atom with exactly two H and no other atom within 1.3 Å."""
    names = np.array([name.upper() for name in universe.atoms.names])
    oxygens = np.flatnonzero([name.startswith('O') for name in names])
    hydrogens = np.flatnonzero([name.startswith('H') for name in names])
    if len(oxygens) == 0 or len(hydrogens) == 0:
        return oxygens[:0]
    near_hydrogen = count_neighbors(positions[oxygens], positions[hydrogens], cell, 1.3)
    near_any = count_neighbors(positions[oxygens], positions, cell, 1.3) - 1
    return oxygens[(near_hydrogen == 2) & (near_any == 2)]


class HydrationNumbers:
    """Hydration number against time inside and outside a membrane.

    table has one row per frame: time_ns, inside and outside (averages over the
    ions there, NaN if there are none) and, if known, num_inside and num_outside.
    """

    def __init__(self, table, analysis_start_ns=0.0, source=''):
        self.table = table
        self.analysis_start_ns = analysis_start_ns
        self.source = source
        if not np.any(table['time_ns'] >= analysis_start_ns):
            raise ValueError(f"analysis_start_ns is {analysis_start_ns}, but the data ends at "
                             f"{table['time_ns'].iloc[-1]:.3f} ns")

    def summary(self):
        """Table with the average, its standard error and the fluctuation (standard
        deviation between frames) for each side, and the dehydration in percent.

        The standard error says how well the average is known. The fluctuation
        depends on the number of ions, and does not say how certain the average is.
        """
        used = self.table[self.table['time_ns'] >= self.analysis_start_ns]
        rows = {}
        for side in ('inside', 'outside'):
            values = used[side].to_numpy()
            weights = used[f'num_{side}'].to_numpy() if f'num_{side}' in used else np.isfinite(values).astype(float)
            if not np.any(weights > 0):
                warnings.warn(f"No ion was {side} the membrane")
                rows[side] = {'average': np.nan, 'standard_error': np.nan, 'fluctuation': np.nan}
                continue
            average, error = block_average(values, weights)
            rows[side] = {'average': average, 'standard_error': error, 'fluctuation': np.nanstd(values)}
        inside, outside = rows['inside'], rows['outside']
        ratio = inside['average'] / outside['average'] if outside['average'] else np.nan
        relative = np.hypot(inside['standard_error'] / inside['average'] if inside['average'] else np.nan,
                            outside['standard_error'] / outside['average'] if outside['average'] else np.nan)
        rows['dehydration_percent'] = {'average': 100 * (1 - ratio), 'standard_error': 100 * ratio * relative,
                                       'fluctuation': np.nan}
        return pd.DataFrame(rows).T

    def save(self, csv_file):
        self.table.to_csv(csv_file, index=False)

    def plot(self):
        """Hydration number against time, and its distribution."""
        summary = self.summary()
        used = self.table[self.table['time_ns'] >= self.analysis_start_ns]
        fig, (ax_time, ax_histogram) = plt.subplots(2, 1, figsize=(12, 10))
        both = np.concatenate([used['inside'].dropna(), used['outside'].dropna()])
        bins = np.linspace(both.min(), both.max() + 1e-6, 41)
        for side, color in (('inside', 'b'), ('outside', 'r')):
            average, error = summary.loc[side, 'average'], summary.loc[side, 'standard_error']
            if np.isnan(average):
                continue
            ax_time.plot(self.table['time_ns'], self.table[side], color=color, alpha=0.6, linewidth=1,
                         label=f'{side.capitalize()} membrane')
            ax_time.axhline(average, color=color, linestyle='--', linewidth=2,
                            label=f'{side.capitalize()}: {average:.2f} ± {error:.2f} (standard error)')
            ax_histogram.hist(used[side].dropna(), bins=bins, density=True, color=color, alpha=0.6, edgecolor='black',
                              linewidth=0.5, label=f'{side.capitalize()} membrane')
            ax_histogram.axvline(average, color=color, linestyle='--', linewidth=2)
        if self.analysis_start_ns > self.table['time_ns'].iloc[0]:
            ax_time.axvline(self.analysis_start_ns, color='k', linestyle=':', label='Analysis start')
        ax_time.set_xlabel('Time (ns)')
        ax_time.set_ylabel('Hydration number')
        ax_time.set_title('Ion Hydration Number')
        ax_histogram.set_xlabel('Hydration number, averaged over the ions in a frame')
        ax_histogram.set_ylabel('Probability density')
        for ax in (ax_time, ax_histogram):
            ax.grid(True, alpha=0.3)
            ax.legend()
        fig.tight_layout()
        plt.show()


def read_hydration_file(data_file, timestep_fs, analysis_start_ns=0.0):
    """Read a LAMMPS output file with the columns: step, number inside, number outside.

    timestep_fs is the time step of the simulation. A value of exactly 0 is taken
    as a frame without ions on that side, and is left out of the average.
    """
    if not timestep_fs > 0:
        raise ValueError(f"timestep_fs must be larger than 0, not {timestep_fs}")
    data = np.genfromtxt(data_file, comments='#')
    if data.ndim != 2 or data.shape[1] < 3:
        raise ValueError(f"{data_file} must have three columns: step, inside, outside")
    data = data[:, :3]
    if np.any(~np.isfinite(data[:, 0])):
        raise ValueError(f"{data_file}: some steps are not numbers")
    if np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f"{data_file}: the steps do not increase. This happens when the output of a restarted run is "
                         "added to the same file. Remove the repeated part")
    for column, side in ((1, 'inside'), (2, 'outside')):
        empty = data[:, column] == 0
        if np.any(empty):
            warnings.warn(f"{side}: {empty.sum()} of {len(data)} values are exactly 0. They are taken as frames "
                          "without ions there and left out")
            data[empty, column] = np.nan
    table = pd.DataFrame({'time_ns': data[:, 0] * timestep_fs * 1e-6, 'inside': data[:, 1], 'outside': data[:, 2]})
    return HydrationNumbers(table, analysis_start_ns, str(data_file))


class HydrationAnalyzer:
    def __init__(self, trajectory_file, ion, membrane, frame_time_ps, topology_file=None, cell_vectors=None,
                 water_oxygens=None):
        """ion is an atom name, a LAMMPS type ('type 5') or atom numbers starting at 1.

        membrane are the COF atoms: atom numbers starting at 1, or a selection in
        the language of MDAnalysis, such as 'type 1 2 3' or 'resname COF'. Do not
        include water or ions.

        water_oxygens are the O atoms of water, given in the same way. By default,
        every O with exactly two H within 1.3 Å in the first frame is used.
        """
        if not np.isfinite(frame_time_ps) or frame_time_ps <= 0:
            raise ValueError(f"frame_time_ps must be larger than 0, not {frame_time_ps}")
        self.trajectory = Trajectory(trajectory_file, topology_file, cell_vectors)
        self.universe = self.trajectory.universe
        self.frame_time_ps = frame_time_ps
        self.ions = select_ions(self.universe, ion)
        self.membrane = self._select(membrane, 'membrane')
        if len(self.membrane.intersection(self.ions)):
            raise ValueError("The membrane contains some of the ions")
        if water_oxygens is None:
            if not hasattr(self.universe.atoms, 'names'):
                raise ValueError("The file has no atom names. Pass water_oxygens or a topology_file")
            ts, cell = next(self.trajectory.frames())
            self.water = self.universe.atoms[find_water_oxygens(self.universe, ts.positions, cell)]
            if len(self.water) == 0:
                raise ValueError("No water was found. Pass water_oxygens")
        else:
            self.water = self._select(water_oxygens, 'water_oxygens')

    def _select(self, atoms, name):
        selected = self.universe.select_atoms(atoms) if isinstance(atoms, str) else select_by_number(self.universe, atoms)
        if len(selected) == 0:
            raise ValueError(f"{name} selects no atoms")
        return selected

    def calculate_rdf(self, r_max=8.0, bins=160, start_frame=0):
        """Return bin centers, g(r) between ions and water O, the outer bin edges, and the average
        number of water molecules up to each edge. The first minimum of g(r) is the cutoff."""
        return radial_distribution(((self.ions.positions, self.water.positions, cell)
                                    for _, cell in self.trajectory.frames(start_frame)), r_max, bins)

    def calculate(self, cutoff, analysis_start_ns=0.0, surface_width=0.0):
        """Count the water molecules within the cutoff (Å) of each ion, and average inside and outside.

        An ion is inside if it lies between the lowest and the highest membrane
        atom along c in the same frame, so the limits follow the membrane. Ions
        within surface_width (Å) of either limit are left out, on both sides.
        """
        if not cutoff > 0:
            raise ValueError(f"cutoff must be larger than 0, not {cutoff}")
        rows = []
        for ts, cell in self.trajectory.frames():
            low, high = membrane_limits(self.membrane.positions, cell)
            width = surface_width / perpendicular_heights(cell)[2]
            # Height of each ion above the lower limit, between 0 and 1 cell
            height = (np.dot(self.ions.positions, np.linalg.inv(cell))[:, 2] - low) % 1
            thickness = high - low
            inside = (height >= width) & (height <= thickness - width)
            outside = (height > thickness + width) & (height < 1 - width)
            numbers = count_neighbors(self.ions.positions, self.water.positions, cell, cutoff)
            row = {'time_ns': len(rows) * self.frame_time_ps / 1000}
            for side, chosen in (('inside', inside), ('outside', outside)):
                row[side] = numbers[chosen].mean() if np.any(chosen) else np.nan
                row[f'num_{side}'] = int(chosen.sum())
            rows.append(row)
        table = pd.DataFrame(rows)[['time_ns', 'inside', 'outside', 'num_inside', 'num_outside']]
        return HydrationNumbers(table, analysis_start_ns, self.trajectory.name)
