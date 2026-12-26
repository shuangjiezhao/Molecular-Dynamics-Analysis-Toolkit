"""PMF from an adaptive biasing force (ABF) run with Colvars, in LAMMPS, NAMD or GROMACS.

In these runs a force pushes the ion along the coordinate, so its positions do not
follow the Boltzmann distribution. The PMF comes from the forces, not from counting
positions, and is read here from the files that Colvars writes.
"""
import glob
import math
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def warn_if_biased(trajectory_files):
    """Warn if files of a biased run are in the same folder as the trajectory."""
    found = set()
    for file in trajectory_files:
        folder = glob.escape(os.path.dirname(os.path.abspath(file)))
        for pattern in ('*.colvars.state', '*.czar.pmf', '*.zcount', '*.colvars.traj', 'HILLS*'):
            found.update(os.path.basename(path) for path in glob.glob(os.path.join(folder, pattern)))
    if found:
        warnings.warn(f"The folder of the trajectory contains files of a biased run ({', '.join(sorted(found)[:3])}). "
                      "A PMF from counting positions is wrong for ABF, metadynamics or umbrella sampling. "
                      "For ABF, use abf.read_abf()")


def read_colvars_file(path):
    """Read a one-dimensional Colvars grid file (.pmf, .count, .zcount, .grad): coordinate and value."""
    with open(path, encoding='utf-8') as file:
        header = [line[1:].split() for line in file if line.startswith('#')]
    if header and header[0] and header[0][0].isdigit() and int(header[0][0]) != 1:
        raise ValueError(f"{path}: only PMFs with one coordinate are supported, this one has {header[0][0]}")
    data = np.loadtxt(path, comments='#', ndmin=2)
    if data.shape[1] != 2 or len(data) < 2:
        raise ValueError(f"{path}: expected two columns, coordinate and value")
    steps = np.diff(data[:, 0])
    if not np.all(np.isfinite(data)) or np.any(steps <= 0) or not np.allclose(steps, steps[0], rtol=1e-3):
        raise ValueError(f"{path}: the coordinate must increase in equal steps, with one block of data in the file")
    return data[:, 0], data[:, 1]


def read_membrane_limits(path):
    """Read the columns step, lowest z and highest z of the membrane. Returns an array frames x 2."""
    data = np.loadtxt(path, comments='#', ndmin=2)
    if data.shape[1] < 3 or np.any(data[:, 1] >= data[:, 2]):
        raise ValueError(f"{path}: expected the columns step, lowest z, highest z")
    return data[:, 1:3]


def largest_climb(coordinate, pmf):
    """Largest rise of a PMF on the way to larger coordinates: height, start and top.

    This is the barrier for moving in that direction. Maximum minus minimum is only
    the same if the minimum comes first.
    """
    lowest = np.minimum.accumulate(pmf)
    top = int(np.argmax(pmf - lowest))
    start = int(np.argmin(pmf[:top + 1]))
    return pmf[top] - pmf[start], coordinate[start], coordinate[top]


class ABFResult:
    """PMF of an ABF run. table has the columns coordinate, pmf and region.

    region numbers the parts of the PMF that are connected by well sampled bins,
    and is 0 where the PMF has no meaning. Energies can only be compared inside one
    region, and the main region is the one with the most samples.
    """

    def __init__(self, table, bins, membrane, origin, energy_zero, min_samples):
        self.table = table
        self.bins = bins
        self.membrane = membrane
        self.origin = origin
        self.energy_zero = energy_zero
        self.min_samples = min_samples
        self.overlaps = None

    def main_region(self):
        return self.table[self.table['region'] == self.table.attrs['main_region']]

    def summary(self):
        """Dictionary with the well, the barriers in both directions, and how much of the membrane was sampled.

        crossing_barrier_known is True only if the main region covers the whole
        membrane and both sides of it. If it is False, the barriers belong to the
        sampled part, and the barrier for crossing the membrane is not known.

        barrier_to_larger_at_edge is True if the highest point is the last sampled
        point. Then the PMF may rise further, and the value is not a barrier but
        only a lower limit. The same for barrier_to_smaller_at_edge.
        """
        region = self.main_region()
        x, pmf = region['coordinate'].to_numpy(), region['pmf'].to_numpy()
        well = int(np.argmin(pmf))
        up, up_start, up_top = largest_climb(x, pmf)
        down, down_start, down_top = largest_climb(-x[::-1], pmf[::-1])
        result = {'sampled_from': x[0], 'sampled_to': x[-1], 'well': pmf[well], 'well_at': x[well],
                  'barrier_to_larger': up, 'barrier_to_larger_from': up_start, 'barrier_to_larger_at': up_top,
                  'barrier_to_larger_at_edge': bool(np.isclose(up_top, x[-1])),
                  'barrier_to_smaller': down, 'barrier_to_smaller_from': -down_start, 'barrier_to_smaller_at': -down_top,
                  'barrier_to_smaller_at_edge': bool(np.isclose(-down_top, x[0]))}
        if self.membrane is not None:
            low, high = self.membrane
            overlap = max(0.0, min(x[-1], high) - max(x[0], low))
            result['membrane_sampled_percent'] = 100 * overlap / (high - low)
            result['crossing_barrier_known'] = bool(x[0] < low and x[-1] > high)
        return result

    def __str__(self):
        values = self.summary()
        lines = [f"x = 0:        {self.origin}", f"energy zero:  {self.energy_zero}",
                 f"well sampled: {values['sampled_from']:.1f} to {values['sampled_to']:.1f} Å "
                 f"(at least {self.min_samples} samples per bin)",
                 f"lowest point: {values['well']:.2f} kcal/mol at {values['well_at']:.1f} Å",
                 f"barrier to larger x:  {values['barrier_to_larger']:.2f} kcal/mol, from "
                 f"{values['barrier_to_larger_from']:.1f} to {values['barrier_to_larger_at']:.1f} Å",
                 f"barrier to smaller x: {values['barrier_to_smaller']:.2f} kcal/mol, from "
                 f"{values['barrier_to_smaller_from']:.1f} to {values['barrier_to_smaller_at']:.1f} Å"]
        for direction in ('larger', 'smaller'):
            if values[f'barrier_to_{direction}_at_edge']:
                lines.append(f"The barrier to {direction} x ends at the last sampled point. The PMF may rise further, so "
                             "it is only a lower limit.")
        if self.overlaps is not None:
            lines.append(f"windows:      {len(self.overlaps) + 1}, neighbors differ by up to "
                         f"{self.overlaps['difference'].max():.2f} kcal/mol where they overlap")
        if self.membrane is not None:
            lines.append(f"membrane:     {self.membrane[0]:.1f} to {self.membrane[1]:.1f} Å, "
                         f"{values['membrane_sampled_percent']:.0f}% of it sampled")
            if not values['crossing_barrier_known']:
                lines.append("The ion did not sample the way through the membrane, so the barrier for crossing it is "
                             "NOT KNOWN. The barriers above belong to the sampled part only.")
        return '\n'.join(lines)

    def plot(self):
        """PMF with the membrane and the poorly sampled parts, and the number of samples below."""
        fig, (ax_pmf, ax_samples) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        x, pmf = self.table['coordinate'], self.table['pmf']
        ax_pmf.plot(x, pmf, 'b-', linewidth=1, alpha=0.3, label='Not sampled enough, no meaning')
        for number in range(1, self.table['region'].max() + 1):
            part = self.table[self.table['region'] == number]
            is_main = number == self.table.attrs['main_region']
            ax_pmf.plot(part['coordinate'], part['pmf'], 'b-' if is_main else 'c-', linewidth=2.5,
                        label='PMF' if is_main else 'Separate region, height not comparable')
        ax_pmf.axhline(0, color='k', linestyle='--', alpha=0.3)
        ax_pmf.set_ylabel(f'PMF (kcal/mol)\n0 = {self.energy_zero}')
        title = 'Potential of Mean Force from ABF'
        if self.membrane is not None and not self.summary()['crossing_barrier_known']:
            title += '\nMembrane not fully sampled: the barrier for crossing is not known'
        ax_pmf.set_title(title)
        samples = self.bins['samples']
        colors = np.where(samples == 0, 'red', np.where(samples < self.min_samples, 'orange', 'green'))
        width = self.bins['coordinate'].diff().median()
        ax_samples.bar(self.bins['coordinate'], samples, width=0.8 * width, color=colors, alpha=0.7)
        ax_samples.axhline(self.min_samples, color='orange', linestyle='--', label=f'Needed: {self.min_samples}')
        ax_samples.set_yscale('symlog', linthresh=100)
        ax_samples.set_ylabel('Samples per bin')
        ax_samples.set_xlabel(f'Coordinate (Å)\n0 = {self.origin}')
        for ax in (ax_pmf, ax_samples):
            if self.membrane is not None:
                ax.axvspan(*self.membrane, color='orange', alpha=0.2, label='Membrane')
            ax.grid(True, alpha=0.3)
            ax.legend()
        fig.tight_layout()
        plt.show()


def _read_run(pmf_file, count_file, valid_range):
    """Return the points and the PMF, and the centers and samples of the bins between them."""
    is_czar = str(pmf_file).endswith('.czar.pmf')
    if is_czar and not str(count_file).endswith('.zcount'):
        warnings.warn("The CZAR PMF belongs to the .zcount file, not to .count. With .count, regions that the ion never "
                      "reached can look sampled")
    if not is_czar and os.path.exists(str(pmf_file)[:-len('.pmf')] + '.czar.pmf'):
        warnings.warn("This is an extended ABF run. The PMF of the ion is in the .czar.pmf file")

    x, pmf = read_colvars_file(pmf_file)
    centers, samples = read_colvars_file(count_file)
    width = centers[1] - centers[0]
    # The PMF is given at the edges of the bins in which the force was averaged
    if len(x) != len(centers) + 1 or not np.allclose(x[:-1] + width / 2, centers, atol=0.01 * width):
        raise ValueError(f"{pmf_file} and {count_file} do not have the same bins")

    if valid_range is not None:
        tolerance = 0.01 * width
        samples = np.where((centers - width / 2 >= valid_range[0] - tolerance)
                           & (centers + width / 2 <= valid_range[1] + tolerance), samples, 0)
        if not np.any(samples):
            raise ValueError(f"{count_file} has no samples in the valid range {tuple(valid_range)}")
    return x, pmf, centers, samples


def _make_result(x, pmf, centers, samples, membrane, origin, energy_zero, min_samples):
    """Shift the zeros, and mark the parts that are connected by well sampled bins."""
    drift = 0.0
    if isinstance(membrane, (str, os.PathLike)):
        limits = read_membrane_limits(membrane)
        drift = np.std(limits.mean(axis=1))
        membrane = tuple(limits.mean(axis=0))
    elif membrane is not None:
        membrane = tuple(float(value) for value in membrane)
        if len(membrane) != 2 or membrane[0] >= membrane[1]:
            raise ValueError("membrane must be a file or (low, high)")
    if drift > 1.0:
        warnings.warn(f"The center of the membrane moves by {drift:.1f} Å (standard deviation). If the coordinate of the "
                      "ABF run is z in the box and not relative to the membrane, the PMF is smeared by this")

    if origin == 'membrane center':
        if membrane is None:
            raise ValueError("origin='membrane center' needs the membrane. Pass membrane, or origin=None")
        zero, label = sum(membrane) / 2, 'center of the membrane'
    elif origin is None:
        zero, label = 0.0, 'as in the PMF file'
    else:
        zero, label = float(origin), f'{float(origin):g} Å in the PMF file'
    x, centers = x - zero, centers - zero
    membrane = None if membrane is None else (membrane[0] - zero, membrane[1] - zero)

    # Two neighboring points are connected if the bin between them is well sampled
    good = samples >= min_samples
    if not np.any(good):
        raise ValueError(f"No bin has {min_samples} samples")
    region = np.zeros(len(x), dtype=int)
    starts = np.flatnonzero(good & ~np.append(False, good[:-1]))
    ends = np.flatnonzero(good & ~np.append(good[1:], False)) + 1
    totals = []
    for number, (start, end) in enumerate(zip(starts, ends), start=1):
        region[start:end + 1] = number
        totals.append(samples[start:end].sum())
    main = int(np.argmax(totals)) + 1
    if len(totals) > 1:
        warnings.warn(f"The well sampled bins form {len(totals)} separate regions. Their energies cannot be compared, and "
                      "only the one with the most samples is used for the wells and barriers")

    chosen = region == main
    if isinstance(energy_zero, str):
        if energy_zero != 'minimum':
            raise ValueError("energy_zero must be 'minimum' or a range (low, high)")
        offset, energy_label = pmf[chosen].min(), 'lowest point of the well sampled region'
    else:
        low, high = energy_zero
        inside = chosen & (x >= low) & (x <= high)
        if not np.any(inside):
            raise ValueError(f"The main region has no points between {low} and {high} Å. "
                             f"It goes from {x[chosen][0]:.1f} to {x[chosen][-1]:.1f} Å")
        offset, energy_label = pmf[inside].mean(), f'average between {low} and {high} Å'

    table = pd.DataFrame({'coordinate': x, 'pmf': pmf - offset, 'region': region})
    table.attrs['main_region'] = main
    bins = pd.DataFrame({'coordinate': centers, 'samples': samples.astype(int)})
    return ABFResult(table, bins, membrane, label, energy_label, min_samples)


def read_abf(pmf_file, count_file, membrane=None, origin='membrane center', energy_zero='minimum', min_samples=500,
             valid_range=None):
    """Read a PMF from Colvars and mark where it can be trusted.

    Use output.czar.pmf together with output.zcount. In extended ABF, output.pmf
    and output.count describe an extra variable that is only coupled to the ion:
    that PMF is slightly smoothed, and the variable can be where the ion is not.
    For standard ABF, which writes no czar.pmf, use output.pmf and output.count.

    membrane is a file with the columns step, lowest z and highest z, or a pair
    (low, high) in the coordinate of the PMF file.

    origin is the new zero of the coordinate: 'membrane center', a number in the
    coordinate of the PMF file, or None to keep the zero of the file. The membrane
    must be given in the same coordinate as the PMF, usually z in the box.

    energy_zero is 'minimum', the lowest point of the main region, or a range
    (low, high) in the new coordinate, such as the water far from the membrane.

    valid_range is (low, high) in the coordinate of the PMF file. Points outside
    are not used. Set it if the Colvars input has harmonicWalls inside the grid:
    beyond a wall, the PMF contains the energy of the wall, which looks like a
    barrier.
    """
    x, pmf, centers, samples = _read_run(pmf_file, count_file, valid_range)
    return _make_result(x, pmf, centers, samples, membrane, origin, energy_zero, min_samples)


def join_abf_windows(pmf_files, count_files, valid_ranges=None, membrane=None, origin='membrane center',
                     energy_zero='minimum', min_samples=500):
    """Join ABF runs in overlapping windows into one PMF.

    pmf_files and count_files have one file per window, in the same order, and
    valid_ranges can have one range per window. The other options are those of
    read_abf(). All windows need the same bin width.

    PMFs of different windows have different zeros, but their slopes can be
    compared. In every bin the slopes of the windows are averaged, weighted by
    their samples, and then added up. The CZAR slope is inaccurate in the two bins
    at each end of a window (Colvars manual, CZAR estimator), so these bins are
    only used if no other window covers them.

    result.overlaps has the largest difference between neighboring windows where
    they overlap, in kcal/mol, after matching their heights. It should be well below
    1 kcal/mol. If it is not, one of the windows is not converged.
    """
    if len(pmf_files) != len(count_files) or len(pmf_files) < 2:
        raise ValueError("Pass at least two windows, with one PMF file and one count file each")
    if valid_ranges is None:
        valid_ranges = [None] * len(pmf_files)
    if len(valid_ranges) != len(pmf_files):
        raise ValueError("valid_ranges needs one range or None per window")
    runs = [(str(files[0]), *_read_run(*files)) for files in zip(pmf_files, count_files, valid_ranges)]
    runs.sort(key=lambda run: np.average(run[3], weights=run[4]) if np.any(run[4]) else run[3][0])

    width = runs[0][3][1] - runs[0][3][0]
    first = min(run[1][0] for run in runs)
    num_bins = max(round((run[1][-1] - first) / width) for run in runs)
    slopes = np.zeros((len(runs), num_bins))
    samples = np.zeros((len(runs), num_bins))
    inner = np.zeros((len(runs), num_bins), dtype=bool)  # sampled, and not at an end of the window
    for i, (name, x, pmf, centers, counts) in enumerate(runs):
        start = (x[0] - first) / width
        if not np.isclose(centers[1] - centers[0], width, rtol=1e-3) or abs(start - round(start)) > 0.01:
            raise ValueError(f"The bins of {runs[0][0]} and {name} do not match. All windows need the same width, and "
                             "boundaries that differ by a multiple of it")
        bins = slice(round(start), round(start) + len(centers))
        slopes[i, bins] = np.diff(pmf) / width
        samples[i, bins] = counts
        sampled = np.flatnonzero(counts > 0)
        if len(sampled):
            inner[i, bins] = (np.arange(len(counts)) > sampled[0] + 1) & (np.arange(len(counts)) < sampled[-1] - 1)

    good = inner & (samples >= min_samples)
    weights = np.where(~inner & np.any(good, axis=0), 0, samples)
    total = weights.sum(axis=0)
    slope = np.divide((weights * slopes).sum(axis=0), total, out=np.zeros(num_bins), where=total > 0)

    rows = []
    for i in range(len(runs) - 1):
        shared = good[i] & good[i + 1]
        difference = np.nan
        if np.any(shared):
            deviation = np.append(0, np.cumsum((slopes[i] - slopes[i + 1])[shared]) * width)
            difference = (deviation.max() - deviation.min()) / 2
        rows.append({'window': runs[i][0], 'next_window': runs[i + 1][0], 'overlap': shared.sum() * width,
                     'difference': difference})
    overlaps = pd.DataFrame(rows)
    for row in rows:
        if row['overlap'] == 0:
            warnings.warn(f"{row['window']} and {row['next_window']} have no well sampled overlap, so it cannot be "
                          "checked if they agree")
        elif row['difference'] > 1:
            warnings.warn(f"{row['window']} and {row['next_window']} differ by {row['difference']:.1f} kcal/mol where they "
                          "overlap. At least one of them is not converged")

    edges = first + width * np.arange(num_bins + 1)
    result = _make_result(edges, np.append(0, np.cumsum(slope) * width), edges[:-1] + width / 2, total, membrane, origin,
                          energy_zero, min_samples)
    result.overlaps = overlaps
    return result


def write_abf_windows(folder, low, high, ion, membrane, window=10.0, overlap=3.0, width=0.25, temperature=300.0):
    """Write the Colvars input abf.in for ABF runs in overlapping windows, for LAMMPS with units real.

    The coordinate is the height z of the ion above the center of mass of the
    membrane, so it does not change if the membrane moves. For these runs, pass the
    membrane to read_abf() and join_abf_windows() also relative to its center, such
    as (-27, 27), and not as a file with heights in the box. ion is one atom number
    and membrane are the numbers of the COF atoms, starting at 1. low and high are
    the ends of the path relative to the membrane center, such as -40 and 40, and
    window, overlap and width are in Å.

    Creates folder/window_01/abf.in and so on, and returns a table with the range of
    each window. Every run must start with the ion inside its window. Existing files
    are not overwritten.
    """
    def is_multiple(value):
        return math.isclose(value / width, round(value / width), abs_tol=1e-6)

    if not all(is_multiple(value) for value in (high - low, window)):
        raise ValueError("The length of the path and window must be multiples of width")
    if not 0 < window <= high - low or not 6 * width <= overlap <= window / 2:
        raise ValueError("The window must fit in the path, and overlap must be between 6 bins and half a window")
    membrane = sorted({int(number) for number in membrane})
    if not membrane or membrane[0] < 1 or int(ion) < 1 or int(ion) in membrane:
        raise ValueError("ion and membrane must be different atom numbers, starting at 1")

    num_windows = math.ceil((high - low - overlap) / (window - overlap) - 1e-9)
    starts = [low]
    if num_windows > 1:
        # Rounded down to whole bins, except that the last window ends at high
        step = (high - low - window) / (num_windows - 1) / width
        starts = [low + width * math.floor(step * i + 1e-6) for i in range(num_windows)]
    folders = [os.path.join(folder, f'window_{i:02d}') for i in range(1, num_windows + 1)]
    files = [os.path.join(path, 'abf.in') for path in folders]
    existing = [file for file in files if os.path.exists(file)]
    if existing:
        raise FileExistsError(f"{existing[0]} exists already. Choose another folder")

    lines = [' '.join(str(number) for number in membrane[i:i + 15]) for i in range(0, len(membrane), 15)]
    numbers = '\n        '.join(lines)
    for path, file, start in zip(folders, files, starts):
        os.makedirs(path, exist_ok=True)
        end = start + window
        with open(file, 'w', encoding='utf-8') as output:
            output.write(f"""# ABF from {start:g} to {end:g} Å. Start with the ion inside this range.
# LAMMPS: fix abf all colvars abf.in output abf_output tstat <id of the thermostat fix>
colvar {{
  name z
  width {width:g}
  lowerBoundary {start:g}
  upperBoundary {end:g}
  extendedLagrangian on
  extendedFluctuation {width:g}
  extendedTimeConstant 200
  extendedTemp {temperature:g}
  distanceZ {{
    main {{
      atomNumbers {int(ion)}
    }}
    ref {{
      atomNumbers {{
        {numbers}
      }}
    }}
    axis (0.0, 0.0, 1.0)
  }}
}}

# Walls at the ends of the window, 10 kcal/mol/Å^2
harmonicWalls {{
  colvars z
  lowerWalls {start:g}
  upperWalls {end:g}
  forceConstant {10 * width ** 2:g}
}}

abf {{
  colvars z
  fullSamples 500
}}
""")
    return pd.DataFrame({'folder': folders, 'low': starts, 'high': [start + window for start in starts]})
