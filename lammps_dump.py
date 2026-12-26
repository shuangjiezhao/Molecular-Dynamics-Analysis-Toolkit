"""Strict reader for LAMMPS text dump files (dump atom and dump custom).

Atoms are sorted by id in every frame. The coordinates may be wrapped (x),
unwrapped (xu), scaled (xs) or both (xsu). They are returned in Å from the corner
of the box, which may move during a run.
"""
import mmap
import warnings

import MDAnalysis as mda
import numpy as np
from ase.data import atomic_masses, chemical_symbols
from ase.geometry import cell_to_cellpar
from MDAnalysis.coordinates.chain import ChainReader
from MDAnalysis.coordinates.LAMMPS import DumpReader

_COORDINATES = [('x', 'y', 'z'), ('xu', 'yu', 'zu'), ('xs', 'ys', 'zs'), ('xsu', 'ysu', 'zsu')]
_START = b'ITEM: TIMESTEP'


def is_lammps_dump(path):
    with open(path, 'rb') as file:
        return file.read(len(_START)) == _START


def _read_frame(block, name):
    """Return step, box (3 x 3), sorted ids, sorted positions and the other columns of one frame."""
    lines = block.split(b'\n', 9)
    header = [line.decode() for line in lines[:9]]
    if not (len(lines) == 10 and header[2].startswith('ITEM: NUMBER OF ATOMS')
            and header[4].startswith('ITEM: BOX BOUNDS') and header[8].startswith('ITEM: ATOMS')):
        raise ValueError(f"{name}: this is not the usual layout of a LAMMPS dump file")
    step, num_atoms = int(header[1]), int(header[3])
    bounds = [[float(value) for value in line.split()] for line in header[5:8]]
    if 'abc' in header[4]:
        raise ValueError(f"{name}: general triclinic boxes are not supported. "
                         "Write the dump without 'triclinic/general yes'")
    xy, xz, yz = (row[2] for row in bounds) if len(bounds[0]) == 3 else (0.0, 0.0, 0.0)
    # The file holds the bounding box of a tilted cell, see https://docs.lammps.org/Howto_triclinic.html
    low = np.array([row[0] for row in bounds]) - [min(0, xy, xz, xy + xz), min(0, yz), 0]
    high = np.array([row[1] for row in bounds]) - [max(0, xy, xz, xy + xz), max(0, yz), 0]
    box = np.array([[high[0] - low[0], 0, 0], [xy, high[1] - low[1], 0], [xz, yz, high[2] - low[2]]])

    columns = header[8].split()[2:]
    if 'id' not in columns:
        raise ValueError(f"{name}: there is no id column, so the atoms cannot be followed from frame to frame. "
                         "Add id to the dump command")
    coordinates = next((names for names in _COORDINATES if all(item in columns for item in names)), None)
    if coordinates is None:
        raise ValueError(f"{name}: there are no coordinate columns such as x y z")
    values = np.array(lines[9].split())
    if values.size != num_atoms * len(columns):
        raise ValueError(f"{name}: expected {num_atoms} atoms with {len(columns)} columns")
    values = values.reshape(num_atoms, len(columns))
    ids = values[:, columns.index('id')].astype(int)
    order = np.argsort(ids, kind='stable')
    try:
        positions = values[:, [columns.index(item) for item in coordinates]].astype(float)[order]
    except ValueError:
        raise ValueError(f"{name}: some positions are not numbers") from None
    positions = np.dot(positions, box) if coordinates[0].startswith('xs') else positions - low
    others = {item: values[order, columns.index(item)].astype(str) for item in ('type', 'element') if item in columns}
    return step, box, ids[order], positions, others


class StrictDumpReader(DumpReader):
    """MDAnalysis reader that uses the functions above and checks that the atoms stay the same."""

    format = 'STRICTLAMMPSDUMP'

    @property
    def n_atoms(self):
        self._index()
        return len(self._ids)

    @property
    def n_frames(self):
        self._index()
        return len(self._blocks)

    def _index(self):
        if hasattr(self, '_blocks'):
            return
        with open(self.filename, 'rb') as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as content:
            starts = []
            position = content.find(_START)
            while position != -1:
                starts.append(position)
                position = content.find(_START, position + 1)
            blocks = list(zip(starts, starts[1:] + [len(content)]))
            _, _, self._ids, _, self.columns = _read_frame(content[slice(*blocks[0])], f"{self.filename}, frame 0")
            self.incomplete = False
            if len(blocks) > 1:
                try:
                    _read_frame(content[slice(*blocks[-1])], '')
                except (ValueError, IndexError):
                    blocks.pop()
                    self.incomplete = True
        self._blocks = blocks

    def _read_frame(self, frame):
        self.ts.frame = frame - 1
        return self._read_next_timestep()

    def _read_next_timestep(self):
        ts = self.ts
        if ts.frame + 1 >= self.n_frames:
            raise EOFError
        ts.frame += 1
        name = f"{self.filename}, frame {ts.frame}"
        start, end = self._blocks[ts.frame]
        self._file.seek(start)
        step, box, ids, positions, columns = _read_frame(self._file.read(end - start), name)
        if not np.array_equal(ids, self._ids):
            raise ValueError(f"{name}: the atom ids are not the same as in the first frame")
        for column, values in columns.items():
            if not np.array_equal(values, self.columns.get(column)):
                raise ValueError(f"{name}: the {column} of some atoms is not the same as in the first frame")
        ts.data['step'] = step
        ts.data['time'] = step * ts.dt
        ts.dimensions = cell_to_cellpar(box)
        ts.positions = positions
        return ts

    def _reopen(self):
        self.close()
        self._file = open(self.filename, 'rb')
        self.ts = self._Timestep(self.n_atoms, **self._ts_kwargs)
        self.ts.frame = -1


def is_lammps_data(path):
    return str(path).lower().endswith(('.data', '.lmp', '.lammps', '.lammpsdata'))


def names_from_masses(masses):
    """Element symbols for masses in g/mol, or X where no element is within 0.1."""
    known = np.nan_to_num(atomic_masses, nan=-1)
    known[0] = -1  # the placeholder X has mass 1.0, which is a common rounded mass of H
    nearest = np.abs(np.asarray(masses, dtype=float)[:, None] - known[None]).argmin(axis=1)
    return [chemical_symbols[number] if abs(known[number] - mass) < 0.1 else 'X'
            for number, mass in zip(nearest, masses)]


def load_dump(dump_files, topology_file=None):
    """MDAnalysis universe of one or more dump files, with a LAMMPS data file or another topology.

    Also returns the files whose last frame is incomplete.
    """
    files = [str(file) for file in dump_files]
    ids = columns = None
    incomplete = []
    for file in files:
        reader = StrictDumpReader(file)
        if ids is None:
            ids, columns = reader._ids, reader.columns
        elif not (np.array_equal(ids, reader._ids) and columns.keys() == reader.columns.keys()
                  and all(np.array_equal(columns[name], reader.columns[name]) for name in columns)):
            raise ValueError(f"The atoms in {files[0]} and {file} are not the same")
        if reader.incomplete:
            incomplete.append(file)
        reader.close()

    if not np.array_equal(ids, np.arange(1, len(ids) + 1)):
        warnings.warn(f"The atom ids in {files[0]} are not 1 to {len(ids)}. Atom numbers in this toolkit count the atoms "
                      "in the order of their ids, and are not the ids themselves")

    if topology_file is None:
        universe = mda.Universe.empty(len(ids), trajectory=False)
        if 'type' in columns:
            universe.add_TopologyAttr('types', columns['type'])
        if 'element' in columns:
            universe.add_TopologyAttr('names', columns['element'])
    else:
        is_data = is_lammps_data(topology_file)
        universe = mda.Universe(str(topology_file), to_guess=(), **({'topology_format': 'DATA'} if is_data else {}))
        if len(universe.atoms) != len(ids):
            raise ValueError(f"{topology_file} has {len(universe.atoms)} atoms, but {files[0]} has {len(ids)}. "
                             "They must have the same number of atoms")
        if is_data and 'type' in columns and not np.array_equal(universe.atoms.types, columns['type']):
            raise ValueError(f"The atom types in {topology_file} and {files[0]} are not the same")
    if len(files) == 1:
        universe.trajectory = StrictDumpReader(files[0])
    else:
        universe.trajectory = ChainReader(files, format=StrictDumpReader)
    return universe, incomplete
