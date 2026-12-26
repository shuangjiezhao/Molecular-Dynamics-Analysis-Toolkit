"""Diffusion, residence time, hopping and trapping of ions in a framework."""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from trajectory import Trajectory, Unwrapper, select_by_number, select_sites
from utils import minimum_image_distances, perpendicular_heights

A2_PER_PS_TO_CM2_PER_S = 1e-4


def mean_square_displacement(positions):
    """MSD of every atom at every lag, averaged over all time origins.

    positions has the shape frames x atoms x dimensions and must be unwrapped.
    Returns lags x atoms. Uses Fourier transforms, so long trajectories are fast.
    """
    positions = np.asarray(positions, dtype=float)
    positions = positions - positions.mean(axis=0)
    num_frames = len(positions)
    origins = np.arange(num_frames, 0, -1)[:, None]

    transform = np.fft.rfft(positions, n=2 * num_frames, axis=0)
    products = np.fft.irfft(np.abs(transform) ** 2, n=2 * num_frames, axis=0)[:num_frames].sum(axis=2)

    # Sum of x(t)^2 + x(t + lag)^2 over all origins
    squares = (positions ** 2).sum(axis=2)
    from_start = np.cumsum(squares, axis=0)[::-1]
    to_end = np.cumsum(squares[::-1], axis=0)[::-1]
    msd = (from_start + to_end - 2 * products) / origins
    msd[0] = 0
    return np.maximum(msd, 0)


def _first_departure(outside, gap):
    """Index at which the first absence longer than gap frames begins, or the length if there is none.

    An absence at the very end counts as a departure, whatever its length.
    """
    padded = np.concatenate([[False], outside, [False]])
    starts, ends = np.flatnonzero(np.diff(padded.astype(int)) == 1), np.flatnonzero(np.diff(padded.astype(int)) == -1)
    long = (ends - starts > gap) | (ends == len(outside))
    return int(starts[long][0]) if np.any(long) else len(outside)


def _find_stays(path, window, radius, gap):
    """Times of at least `window` frames in which a path (frames x 3) stays within the radius of a point.

    Yields the first frame, the first frame after the stay, and the point.
    """
    num_frames = len(path)
    step = max(1, window // 20)
    free_from = 0  # end of the previous stay
    start = 0
    while start + window <= num_frames:
        center = np.median(path[start:start + window], axis=0)
        outside = np.linalg.norm(path - center, axis=1) > radius
        if (outside[start] or outside[start:start + window].mean() > 0.1
                or _first_departure(outside[start:], gap) < window):
            start += step
            continue
        first = start - _first_departure(outside[free_from:start][::-1], gap) if start > free_from else start
        end = start + _first_departure(outside[start:], gap)
        yield first, end, center
        free_from = start = end


class IonDynamics:
    def __init__(self, trajectory_file, ion, frame_time_ps, topology_file=None, cell_vectors=None, n_indices=None,
                 framework_indices=None, axis=None, start_frame=0):
        """ion is an atom name such as 'CL', or a list of atom numbers starting at 1.

        frame_time_ps is the time between two saved frames in ps (time step x
        output interval). It is not read from the file, because many files do
        not store it correctly.

        n_indices are the atom numbers of the N sites. The default is every atom
        named N. framework_indices are the atoms whose average motion is
        subtracted. The default is every atom except the ions, so pass the COF
        atoms if there is solvent.

        axis is the direction of the pore. The default is the c vector.
        """
        if not np.isfinite(frame_time_ps) or frame_time_ps <= 0:
            raise ValueError(f"frame_time_ps must be larger than 0, not {frame_time_ps}")
        self.trajectory = Trajectory(trajectory_file, topology_file, cell_vectors)
        self.universe = self.trajectory.universe
        self.frame_time_ps = frame_time_ps
        self.start_frame = start_frame

        atoms = self.universe.atoms
        if isinstance(ion, str):
            if not hasattr(atoms, 'names'):
                raise ValueError("The file has no atom names. Pass a topology_file, such as a psf or pdb file")
            self.ions = atoms[np.array([name.upper() == ion.upper() for name in atoms.names])]
            if len(self.ions) == 0:
                raise ValueError(f"No atoms named {ion}. Names in the file: {', '.join(sorted(set(atoms.names)))}")
        else:
            self.ions = select_by_number(self.universe, ion)
        self.n_indices = n_indices
        self.framework = (atoms - self.ions if framework_indices is None
                          else select_by_number(self.universe, framework_indices))
        if len(self.framework) == 0:
            raise ValueError("There are no framework atoms. Pass framework_indices")
        if axis is not None and (np.shape(axis) != (3,) or not np.linalg.norm(axis) > 0):
            raise ValueError("axis must be a direction with 3 components")
        self.axis = axis
        self._positions = None

    def _load(self):
        """Unwrapped ion positions relative to the framework (frames x ions x 3)."""
        if self._positions is not None:
            return self._positions
        ion_unwrapper, framework_unwrapper = Unwrapper('displacement'), Unwrapper('displacement')
        positions = []
        c_vector = np.zeros(3)
        first = previous = None
        repeated = 0
        for ts, cell in self.trajectory.frames(self.start_frame):
            framework = framework_unwrapper(self.framework.positions, cell)
            if first is None:
                first = framework
            drift = (framework - first).mean(axis=0)
            positions.append(ion_unwrapper(self.ions.positions, cell) - drift)
            c_vector += cell[2]
            repeated += previous is not None and np.array_equal(previous, ts.positions)
            previous = ts.positions.copy()
        ion_unwrapper.warn_if_ambiguous()
        if repeated:
            warnings.warn(f"{repeated} frames are the same as the frame before, so the times are wrong. "
                          "Remove them, for example where runs were joined after a restart")
        if len(positions) < 10:
            raise ValueError(f"{len(positions)} frames are too few for this analysis")

        axis = np.array(c_vector if self.axis is None else self.axis, dtype=float)
        axis /= np.linalg.norm(axis)
        across = np.linalg.svd(axis[None])[2][1:]  # two directions perpendicular to the pore
        self._directions = np.vstack([axis, across])
        self._positions = np.array(positions)
        return self._positions

    def calculate_msd(self):
        """Return the lag times (ps) and the MSD of every ion (Å², lags x ions) as a dictionary:
        'along' the pore, in the 'plane' perpendicular to it, and 'total'.
        """
        positions = np.dot(self._load(), self._directions.T)
        along = mean_square_displacement(positions[:, :, :1])
        plane = mean_square_displacement(positions[:, :, 1:])
        return np.arange(len(positions)) * self.frame_time_ps, {'along': along, 'plane': plane, 'total': along + plane}

    def calculate_diffusion(self, fit_start_ps=None, fit_end_ps=None):
        """Fit MSD = 2 d D t and return a table with one row per direction.

        D and its standard error are in cm²/s. The error comes from the spread
        between the ions, which are treated as independent. exponent is the slope
        of log(MSD) against log(t): 1 is diffusion, clearly less is a trapped or
        confined ion, 2 is free flight. D only has a meaning near 1.

        The default fit uses lags from 10% to 50% of the trajectory. Look at
        plot_msd() and choose the straight part.
        """
        times, msd = self.calculate_msd()
        fit_start_ps = 0.1 * times[-1] if fit_start_ps is None else fit_start_ps
        fit_end_ps = 0.5 * times[-1] if fit_end_ps is None else fit_end_ps
        window = (times >= fit_start_ps) & (times <= fit_end_ps) & (times > 0)
        if window.sum() < 3:
            raise ValueError(f"Only {window.sum()} lag times lie between {fit_start_ps} and {fit_end_ps} ps")

        rows = []
        for direction, dimensions in (('along', 1), ('plane', 2), ('total', 3)):
            values = msd[direction][window]
            diffusion = np.polyfit(times[window], values, 1)[0] / (2 * dimensions) * A2_PER_PS_TO_CM2_PER_S
            average = values.mean(axis=1)
            exponent = np.polyfit(np.log(times[window]), np.log(average), 1)[0] if np.all(average > 0) else np.nan
            num_ions = len(diffusion)
            error = diffusion.std(ddof=1) / np.sqrt(num_ions) if num_ions > 1 else np.nan
            rows.append({'direction': direction, 'D_cm2_per_s': diffusion.mean(), 'standard_error': error,
                         'exponent': exponent, 'rms_displacement': np.sqrt(average[-1])})
            if not 0.8 <= exponent <= 1.2:
                warnings.warn(f"{direction}: the exponent is {exponent:.2f}, not 1, so the ions do not diffuse freely "
                              "in this direction on this time scale. Do not report this D")
        if rows[-1]['rms_displacement'] < 3:
            warnings.warn(f"The ions move only {rows[-1]['rms_displacement']:.1f} Å on average within the fitted time, "
                          "less than a typical hop. A longer trajectory is needed for D")
        return pd.DataFrame(rows).set_index('direction')

    def _bound_pairs(self, cutoff):
        """Every ion-site pair within the cutoff: frame, ion, site and the periodic image of the site."""
        sites = select_sites(self.universe, self.n_indices)
        ion_unwrapper, site_unwrapper = Unwrapper('lattice'), Unwrapper('lattice')
        pairs, site_fractions, cells = [], [], []
        for _, cell in self.trajectory.frames(self.start_frame):
            half_height = perpendicular_heights(cell).min() / 2
            if not 0 < cutoff < half_height:
                raise ValueError(f"The cutoff must be between 0 and half the cell ({half_height:.2f} Å), not {cutoff}")
            inverse = np.linalg.inv(cell)
            ion_fraction = np.dot(ion_unwrapper(self.ions.positions, cell), inverse)
            site_fraction = np.dot(site_unwrapper(sites.positions, cell), inverse)
            difference = ion_fraction[:, None] - site_fraction[None]
            # Within half the cell height, rounding always finds the nearest image
            images = np.round(difference)
            distances = np.linalg.norm(np.dot(difference - images, cell), axis=2)
            ion, site = np.nonzero(distances <= cutoff)
            frame = np.full(len(ion), len(cells))
            pairs.append(np.column_stack([frame, ion, site, images[ion, site].astype(int),
                                          np.round(distances[ion, site] * 1e6).astype(int)]))
            site_fractions.append(site_fraction)
            cells.append(cell)
        ion_unwrapper.warn_if_ambiguous()
        return sites, np.concatenate(pairs), np.array(site_fractions), np.array(cells)

    def calculate_residence(self, cutoff, tolerance_ps=2.0):
        """How long an ion stays within the cutoff (Å) of the same N site.

        An ion that comes back within tolerance_ps counts as if it never left,
        because a short vibration across the cutoff is not a departure. 2 ps is
        the usual choice of Impey, Madden and McDonald. Use the first minimum of
        g(r) as the cutoff.

        Returns a dictionary: residence_time_ps (total bound time / number of
        departures, which also is right when stays are cut off by the end of the
        trajectory), standard_error_ps, num_departures, bound_fraction (part of
        the time an ion is near any site), and the survival probability
        survival at lag times survival_times_ps.
        """
        _, pairs, _, cells = self._bound_pairs(cutoff)
        num_frames = len(cells)
        if len(pairs) == 0:
            raise ValueError(f"No ion comes within {cutoff} Å of a site")
        allowed_gap = int(np.floor(tolerance_ps / self.frame_time_ps + 1e-9))

        # Sort by pair and then by frame, and split where the pair changes or the gap is too long
        keys = pairs[:, 1:6]
        order = np.lexsort((pairs[:, 0], *keys.T))
        frames, keys = pairs[order, 0], keys[order]
        is_start = np.ones(len(frames), dtype=bool)
        is_start[1:] = np.any(np.diff(keys, axis=0) != 0, axis=1) | (np.diff(frames) > allowed_gap + 1)
        starts = frames[is_start]
        ends = frames[np.append(np.flatnonzero(is_start)[1:] - 1, len(frames) - 1)] + 1  # first frame after the stay
        lengths = ends - starts

        # A stay that reaches the end, or could still continue after it, has no known departure
        departures = int(np.sum(ends + allowed_gap < num_frames))
        residence_time = lengths.sum() * self.frame_time_ps / departures if departures else np.inf
        if departures < 10:
            warnings.warn(f"Only {departures} departures were seen, so the residence time is very uncertain. "
                          "The trajectory is short compared with the residence time")

        # Survival: of all bound origins that can be followed for a lag, how many are still in the same stay
        lags = np.arange(num_frames)
        count = np.bincount(lengths, minlength=num_frames + 1)
        longer = np.cumsum(count[::-1])[::-1]  # stays with at least this length
        surviving = np.cumsum(np.append(longer[1:], 0)[::-1])[::-1][:num_frames]
        change = np.bincount(starts, minlength=num_frames + 1) - np.bincount(ends, minlength=num_frames + 1)
        bound_per_frame = np.cumsum(change)[:num_frames]
        origins = np.cumsum(bound_per_frame)[::-1]
        survival = np.divide(surviving, origins, out=np.full(num_frames, np.nan), where=origins > 0)

        bound_ions = len(np.unique(pairs[:, 0] * len(self.ions) + pairs[:, 1]))
        return {'residence_time_ps': residence_time,
                'standard_error_ps': residence_time / np.sqrt(departures) if departures else np.nan,
                'num_departures': departures,
                'bound_fraction': bound_ions / (num_frames * len(self.ions)),
                'survival_times_ps': lags * self.frame_time_ps,
                'survival': survival}

    def find_hops(self, cutoff):
        """Return a table with every hop of an ion from one N site to another.

        An ion belongs to a site until it is outside the cutoff of that site and
        inside the cutoff of another one, which is then its new site. Leaving and
        coming back is therefore not a hop. The same N atom in the next periodic
        image is another site.

        Columns: time_ps (since start_frame), ion, from_site, to_site (atom
        numbers), distance, along and plane (Å, between the two sites).
        """
        sites, pairs, site_fractions, cells = self._bound_pairs(cutoff)
        axis = np.array(cells[:, 2].sum(axis=0) if self.axis is None else self.axis, dtype=float)
        axis /= np.linalg.norm(axis)

        rows = []
        for ion_index, ion in enumerate(self.ions.indices):
            own = pairs[pairs[:, 1] == ion_index]
            own = own[np.lexsort((own[:, 6], own[:, 0]))]  # by frame, nearest site first
            current = None
            for block in np.split(own, np.flatnonzero(np.diff(own[:, 0])) + 1):
                near = [tuple(row) for row in block[:, 2:6].tolist()]
                if not near or current in near:
                    continue
                if current is not None:
                    frame = block[0, 0]
                    start, end = (site_fractions[frame, site] + image for site, *image in (current, near[0]))
                    vector = np.dot(end - start, cells[frame])
                    along = np.dot(vector, axis)
                    rows.append({'time_ps': frame * self.frame_time_ps, 'ion': ion + 1,
                                 'from_site': sites.indices[current[0]] + 1, 'to_site': sites.indices[near[0][0]] + 1,
                                 'distance': np.linalg.norm(vector), 'along': along,
                                 'plane': np.sqrt(max(np.dot(vector, vector) - along ** 2, 0))})
                current = near[0]
        columns = ['time_ps', 'ion', 'from_site', 'to_site', 'distance', 'along', 'plane']
        return pd.DataFrame(rows, columns=columns).sort_values(['time_ps', 'ion'], ignore_index=True)

    def hop_rate(self, cutoff):
        """Average number of hops per ion and ns."""
        total_time_ns = (self.trajectory.num_frames - self.start_frame - 1) * self.frame_time_ps / 1000
        return len(self.find_hops(cutoff)) / len(self.ions) / total_time_ns

    def find_trapped_ions(self, radius=2.0, min_time_ps=None, leave_factor=15.0, tolerance_ps=None, groups=None):
        """Find ions that stay in one place, anywhere in the framework, and tell trapped from slow ones.

        A stay is a time of at least min_time_ps (default: a quarter of the
        analyzed trajectory) in which the ion remains within radius (Å) of one
        point that moves with the framework. The radius should be larger than the
        vibration of the ion and smaller than a hop. Excursions of up to
        tolerance_ps (default: 2% of min_time_ps, at least one frame) are ignored,
        as long as the ion is inside for 90% of the time.

        An ion can also stay because it is slow. So its own small motions during
        the stay are used to estimate how long a freely diffusing ion with the
        same motions would need to leave the radius, radius² / 6D. The status is
        'trapped' if the ion stays at least leave_factor times longer than that:
        it moves enough to leave, but is held back. Otherwise it is 'slow', which
        means that this trajectory cannot tell the two apart. With the default
        of 15, none of 1600 simulated free ions was called trapped.

        groups are names with atom numbers, such as {'amine': [5, 9], 'OH': [12]}.
        The default is {'N': the N sites}, if there are any.

        Returns a table with one row per stay. Ions that are not in it are mobile.
          ion, status, start_ps, end_ps, duration_ps
          until_end           still there in the last frame, so the duration is a lower limit
          free_leave_time_ps  the estimate described above
          rms_radius          size of the motion around the point (Å)
          a, b, c             position of the point as a fraction of the cell
          nearest_atom, nearest_name, nearest_distance  the closest atom on average
          distance_<group>    average distance to the nearest atom of each group (Å)
        """
        positions = self._load()
        num_frames = len(positions)
        window = num_frames // 4 if min_time_ps is None else int(np.ceil(min_time_ps / self.frame_time_ps - 1e-9))
        if not 10 <= window <= num_frames:
            raise ValueError(f"min_time_ps corresponds to {window} frames. It must be between 10 and {num_frames} frames")
        if radius <= 0:
            raise ValueError(f"radius must be larger than 0, not {radius}")
        gap = window // 50 if tolerance_ps is None else int(np.floor(tolerance_ps / self.frame_time_ps + 1e-9))
        gap = max(1, gap)
        if groups is None:
            try:
                groups = {'N': select_sites(self.universe, self.n_indices).indices + 1}
            except (ValueError, AttributeError):
                groups = {}

        rows = []
        for ion_index, ion in enumerate(self.ions.indices):
            for start, end, center in _find_stays(positions[:, ion_index], window, radius, gap):
                stay = positions[start:end, ion_index]
                max_lag = max(1, len(stay) // 10)
                msd = mean_square_displacement(stay[:, None])[1:max_lag + 1, 0]
                fastest = np.max(msd / (6 * self.frame_time_ps * np.arange(1, max_lag + 1)))
                leave_time = radius ** 2 / (6 * fastest) if fastest > 0 else np.inf
                duration = (end - start) * self.frame_time_ps
                rows.append({'ion': ion + 1, 'status': 'trapped' if duration >= leave_factor * leave_time else 'slow',
                             'start_ps': start * self.frame_time_ps, 'end_ps': end * self.frame_time_ps,
                             'duration_ps': duration, 'until_end': end == num_frames, 'free_leave_time_ps': leave_time,
                             'rms_radius': np.sqrt(np.mean(np.sum((stay - stay.mean(axis=0)) ** 2, axis=1))),
                             '_center': center, '_frames': (start, end)})
        columns = ['ion', 'status', 'start_ps', 'end_ps', 'duration_ps', 'until_end', 'free_leave_time_ps',
                   'rms_radius', 'a', 'b', 'c', 'nearest_atom', 'nearest_name', 'nearest_distance']
        self._describe_surroundings(rows, groups)
        return pd.DataFrame(rows, columns=columns + [f'distance_{name}' for name in groups])

    def _describe_surroundings(self, rows, groups, num_samples=200):
        """Add the position and the average distances to the atoms around the ion to each stay."""
        groups = {name: select_by_number(self.universe, numbers).indices for name, numbers in groups.items()}
        num_atoms = len(self.universe.atoms)
        wanted = {}
        for row in rows:
            start, end = row.pop('_frames')
            row['_sum'] = np.zeros(num_atoms)
            row['_groups'] = {name: [] for name in groups}
            row['_count'] = 0
            for frame in np.unique(np.linspace(start, end - 1, num_samples).astype(int)):
                wanted.setdefault(int(frame), []).append(row)

        for frame in sorted(wanted):
            ts = self.universe.trajectory[self.start_frame + frame]
            cell = self.trajectory.cell_vectors
            cell = self.trajectory.file_cell(ts) if cell is None else cell
            for row in wanted[frame]:
                if row['_count'] == 0:
                    fraction = np.dot(row.pop('_center'), np.linalg.inv(cell)) % 1
                    row['a'], row['b'], row['c'] = fraction
                distances = minimum_image_distances(ts.positions[row['ion'] - 1], ts.positions, cell)[0]
                distances[row['ion'] - 1] = np.inf
                row['_sum'] += distances
                row['_count'] += 1
                for name, indices in groups.items():
                    row['_groups'][name].append(distances[indices].min())
        names = self.universe.atoms.names if hasattr(self.universe.atoms, 'names') else [''] * num_atoms
        for row in rows:
            average = row.pop('_sum') / row.pop('_count')
            nearest = int(np.argmin(average))
            row.update(nearest_atom=nearest + 1, nearest_name=names[nearest], nearest_distance=average[nearest])
            row.update({f'distance_{name}': np.mean(values) for name, values in row.pop('_groups').items()})

    def plot_msd(self):
        """Plot the MSD averaged over the ions. Diffusion is parallel to the dashed line."""
        times, msd = self.calculate_msd()
        half = len(times) // 2 + 1  # longer lags have too few independent samples
        plt.figure(figsize=(10, 6))
        for direction, label in (('along', 'Along the pore'), ('plane', 'In the plane'), ('total', 'Total')):
            plt.loglog(times[1:half], msd[direction].mean(axis=1)[1:half], linewidth=2, label=label)
        end = msd['total'].mean(axis=1)[half - 1]
        plt.loglog(times[1:half], end * times[1:half] / times[half - 1], 'k--', linewidth=1, label='Slope 1 (diffusion)')
        plt.xlabel('Lag time (ps)')
        plt.ylabel('MSD (Å²)')
        plt.title('Mean Square Displacement')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend()
        plt.tight_layout()
        plt.show()
