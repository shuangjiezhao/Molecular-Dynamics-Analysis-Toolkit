"""LAMMPS dump files: all coordinate styles, changing order and changing boxes."""
import numpy as np
import pytest

from ion_dynamics import IonDynamics
from lammps_dump import names_from_masses
from trajectory import Trajectory, select_ions, unwrap_positions

BOXES = {'orthogonal': np.diag([20.0, 18.0, 15.0]), 'tilted': np.array([[20.0, 0, 0], [4, 18, 0], [-3, -2, 15]])}
TYPES = np.array([1, 1, 2, 3, 3, 3])
MASSES = {1: 12.011, 2: 14.007, 3: 35.45}


def path_in_cell(num_frames=200):
    """Fractions of the cell that cross the boundary many times."""
    return np.random.default_rng(0).random((6, 3)) + np.cumsum(
        np.random.default_rng(1).normal(0.005, 0.03, (num_frames, 6, 3)), axis=0)


def write_dump(path, fractions, box, style='x', shuffle=True, columns='id type', edit=None):
    """The box grows and its corner moves, as in a constant pressure run."""
    random = np.random.default_rng(2)
    with open(path, 'w') as file:
        for frame, fraction in enumerate(fractions):
            cell = box * (1 + 0.0005 * frame)
            corner = np.array([-3.0, -5.0, -7.0]) - 0.01 * frame
            xy, xz, yz = cell[1, 0], cell[2, 0], cell[2, 1]
            low = corner + [min(0, xy, xz, xy + xz), min(0, yz), 0]
            high = corner + np.diag(cell) + [max(0, xy, xz, xy + xz), max(0, yz), 0]
            inside = fraction % 1
            values = {'x': inside @ cell + corner, 'xu': fraction @ cell + corner, 'xs': inside, 'xsu': fraction}[style]
            tilted = bool(xy or xz or yz)
            file.write(f'ITEM: TIMESTEP\n{frame * 1000}\nITEM: NUMBER OF ATOMS\n{len(fraction)}\n')
            file.write('ITEM: BOX BOUNDS ' + ('xy xz yz ' if tilted else '') + 'pp pp pp\n')
            for row, tilt in zip(zip(low, high), (xy, xz, yz)):
                file.write(' '.join(f'{value:.12g}' for value in row) + (f' {tilt:.12g}' if tilted else '') + '\n')
            file.write(f'ITEM: ATOMS {columns} ' + ' '.join(axis + style[1:] for axis in 'xyz') + ' \n')
            for atom in random.permutation(len(fraction)) if shuffle else range(len(fraction)):
                known = {'id': atom + 1, 'type': TYPES[atom], 'element': ['C', 'N', 'Cl'][TYPES[atom] - 1]}
                file.write(' '.join(str(known[name]) for name in columns.split())
                           + ' %.8f %.8f %.8f \n' % tuple(values[atom]))
    if edit is not None:
        path.write_text(edit(path.read_text()))
    return str(path)


def write_data(path, types=TYPES):
    text = f'LAMMPS\n\n{len(types)} atoms\n3 atom types\n\n0 20 xlo xhi\n0 18 ylo yhi\n0 15 zlo zhi\n\nMasses\n\n'
    text += ''.join(f'{number} {mass}\n' for number, mass in MASSES.items()) + '\nAtoms # full\n\n'
    text += ''.join(f'{i + 1} 1 {kind} 0.0 {i} 0.0 0.0\n' for i, kind in reversed(list(enumerate(types))))
    path.write_text(text)
    return str(path)


@pytest.mark.parametrize('box', BOXES.values(), ids=BOXES.keys())
@pytest.mark.parametrize('style', ['x', 'xu', 'xs', 'xsu'])
def test_all_coordinate_styles(tmp_path, box, style):
    fractions = path_in_cell()
    trajectory = Trajectory(write_dump(tmp_path / 'a.lammpstrj', fractions, box, style))
    positions, cells = zip(*[(ts.positions.copy(), cell) for ts, cell in trajectory.frames()])
    np.testing.assert_allclose(cells, box * (1 + 0.0005 * np.arange(200))[:, None, None], atol=1e-4)
    expected = fractions if style.endswith('u') else fractions % 1
    np.testing.assert_allclose(positions, np.einsum('fai,fij->faj', expected, np.array(cells)), atol=1e-3)
    unwrapped = np.einsum('fai,fij->faj', unwrap_positions(positions, cells), np.linalg.inv(cells))
    np.testing.assert_allclose(unwrapped - unwrapped[0], fractions - fractions[0], atol=1e-4)


def test_names_and_types(tmp_path):
    dump = write_dump(tmp_path / 'a.dump', path_in_cell(), BOXES['tilted'])
    data = write_data(tmp_path / 'system.data')
    universe = Trajectory(dump, data).universe
    assert list(universe.atoms.names) == ['C', 'C', 'N', 'Cl', 'Cl', 'Cl']  # from the masses
    assert list(select_ions(universe, 'CL').indices) == [3, 4, 5]
    without = Trajectory(dump).universe
    assert list(select_ions(without, 'type 3').indices) == [3, 4, 5]
    with pytest.raises(ValueError, match='no atom names'):
        select_ions(without, 'CL')
    with pytest.raises(ValueError, match='No atoms of type 7'):
        select_ions(without, 'type 7')
    elements = write_dump(tmp_path / 'b.dump', path_in_cell(), BOXES['tilted'], columns='id element')
    assert len(select_ions(Trajectory(elements).universe, 'CL')) == 3
    assert IonDynamics(dump, 'CL', 2.0, data).calculate_msd()[1]['total'].shape == (200, 3)


def test_rounded_mass_of_hydrogen():
    assert names_from_masses([1.0, 1.008, 16.0, 500.0]) == ['H', 'H', 'O', 'X']


def test_several_dump_files(tmp_path):
    fractions = path_in_cell()
    files = [write_dump(tmp_path / f'{part}.dump', fractions[part * 100:part * 100 + 100], BOXES['tilted'])
             for part in range(2)]
    trajectory = Trajectory(files, write_data(tmp_path / 'system.data'))
    assert len([ts.frame for ts, _ in trajectory.frames()]) == 200


def test_problems_in_dump(tmp_path):
    box, fractions = BOXES['tilted'], path_in_cell(5)

    def read(topology=None, **options):
        return list(Trajectory(write_dump(tmp_path / 'a.dump', fractions, box, **options), topology).frames())

    with pytest.raises(ValueError, match='no id column'):
        read(columns='type')
    with pytest.raises(ValueError, match='frame 3.*ids are not the same'):
        read(shuffle=False, edit=lambda text: text.replace('\n6 3 ', '\n9 3 ').replace('\n9 3 ', '\n6 3 ', 3))
    with pytest.raises(ValueError, match='frame 3.*type of some atoms'):
        read(shuffle=False, edit=lambda text: text.replace('\n6 3 ', '\n6 2 ').replace('\n6 2 ', '\n6 3 ', 3))
    with pytest.raises(ValueError, match='types in .* are not the same'):
        read(write_data(tmp_path / 'other.data', TYPES[::-1]))
    with pytest.raises(ValueError, match='no coordinate columns'):
        read(edit=lambda text: text.replace(' x y z ', ' fx fy fz '))
    with pytest.warns(UserWarning, match='last frame is incomplete'):
        assert len(read(edit=lambda text: text[:-60])) == 4


def test_ids_that_are_not_atom_numbers(tmp_path):
    def rename(text):
        return '\n'.join('9' + line[1:] if line.startswith('6 3 ') else line for line in text.split('\n'))

    path = write_dump(tmp_path / 'a.lammpstrj', path_in_cell(3), BOXES['orthogonal'], edit=rename)
    with pytest.warns(UserWarning, match='atom ids .* are not 1 to 6'):
        assert Trajectory(path).num_frames == 3
