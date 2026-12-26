"""Convert trajectories of AMS (ams.rkf) to extended xyz files, which the other tools can read.

Needs PLAMS, which is part of AMS and can also be installed alone: pip install plams
"""
import warnings

import numpy as np
from ase.units import Bohr


def _read(file, section, variable):
    """Return the values as a list, or None if they are not in the file."""
    try:
        return file.read(section, variable, return_as_list=True)
    except KeyError:
        return None


def _read_times(file, num_frames):
    """Time of every frame in fs, or None if the file does not have them. They are stored in blocks."""
    times, block = [], 1
    while len(times) < num_frames:
        values = _read(file, 'MDHistory', f'Time({block})')
        if not values:
            return None
        times.extend(values)
        block += 1
    return np.array(times[:num_frames], dtype=float)


def convert_ams_trajectory(rkf_file, xyz_file):
    """Write the trajectory in rkf_file to xyz_file, with the cell of every frame.

    Returns the time between frames in ps, to be used as frame_time_ps in
    IonDynamics and HydrationAnalyzer. It is NaN if the file has no times or if the
    frames are not equally spaced in time.
    """
    try:
        from scm.plams.tools.kftools import KFFile
    except ImportError as error:
        raise ImportError("Reading ams.rkf needs PLAMS. Install it with: pip install plams") from error

    file = KFFile(str(rkf_file))
    entries = _read(file, 'History', 'nEntries')
    if not entries:
        raise ValueError(f"{rkf_file} has no trajectory. Use the file ams.rkf of a molecular dynamics run")
    num_frames = int(entries[0])
    # AMS writes atoms with a label as C.label
    symbols = [symbol.split('.')[0] for symbol in file.read('Molecule', 'AtomSymbols').split()]

    with open(xyz_file, 'w', encoding='utf-8') as output:
        for frame in range(1, num_frames + 1):
            coords = _read(file, 'History', f'Coords({frame})')
            vectors = _read(file, 'History', f'LatticeVectors({frame})')
            if coords is None or vectors is None:
                raise ValueError(f"{rkf_file}: frame {frame} has no {'coordinates' if coords is None else 'cell'}. "
                                 "Only runs with a cell are supported")
            positions, cell = np.array(coords, dtype=float) * Bohr, np.array(vectors, dtype=float) * Bohr
            if positions.size != 3 * len(symbols):
                raise ValueError(f"{rkf_file}: frame {frame} has {positions.size // 3} atoms instead of {len(symbols)}")
            if cell.size != 9:
                raise ValueError(f"{rkf_file} has {cell.size // 3} lattice vectors. The tools need a cell with three")
            lattice = ' '.join(f'{value:.8f}' for value in cell)
            output.write(f'{len(symbols)}\nLattice="{lattice}" Properties=species:S:1:pos:R:3\n')
            output.writelines(f'{symbol} {x:.8f} {y:.8f} {z:.8f}\n'
                              for symbol, (x, y, z) in zip(symbols, positions.reshape(-1, 3)))

    times = _read_times(file, num_frames)
    if times is None or num_frames < 2:
        warnings.warn(f"{rkf_file} does not contain the time of every frame")
        return np.nan
    steps = np.diff(times)
    if steps[0] <= 0 or not np.allclose(steps, steps[0], rtol=1e-6):
        warnings.warn(f"{rkf_file}: the time between frames changes from {steps.min():g} to {steps.max():g} fs, so "
                      "diffusion and residence times cannot be computed from the whole file")
        return np.nan
    return steps[0] / 1000
