"""Tests of the basics: reading, cells and unwrapping, with broken files and known answers."""
import ase
import ase.io
import MDAnalysis as mda
import numpy as np
import pytest
from ase.geometry import cell_to_cellpar
from MDAnalysis.transformations import NoJump

from analysis import extract_z_coordinates_with_pbc
from cof_analyzer import COFAnalyzer
from test_toolkit import CELL, write_xyz_positions
from trajectory import Trajectory, cell_matrix, check_trajectory, unwrap_positions, unwrap_trajectory
from utils import apply_periodic_boundaries, periodic_images, perpendicular_heights, read_xyz_info

CELLS = {
    'cubic': np.diag([12.0, 12.0, 12.0]),
    'orthorhombic': np.diag([10.0, 14.0, 21.0]),
    'hexagonal': cell_matrix([20.0, 20.0, 7.0, 90, 90, 120]),
    'triclinic': CELL,
    'other orientation': np.array([[10.0, -17.32, 0.0], [10.0, 17.32, 0.0], [1.0, 0.5, 9.0]]),
}
every_cell = pytest.mark.parametrize('cell', CELLS.values(), ids=CELLS.keys())


def random_walk(frames=600, atoms=5, step=0.3, seed=0):
    return np.cumsum(np.random.default_rng(seed).normal(0.02, step, (frames, atoms, 3)), axis=0)


def write_dcd(path, positions, cells, bonds=None):
    """cells: one cell parameter list per frame, or None."""
    num_atoms = positions.shape[1]
    universe = mda.Universe.empty(num_atoms, n_residues=1, atom_resindex=[0] * num_atoms, trajectory=True)
    with mda.Writer(str(path), num_atoms) as writer:
        for frame, cell in zip(positions, cells):
            universe.atoms.positions = frame
            universe.dimensions = cell
            writer.write(universe.atoms)
    psf = path.with_suffix('.psf')
    lines = [f'PSF\n\n{1:8d} !NTITLE\n REMARKS test\n\n{num_atoms:8d} !NATOM']
    lines += ['%8d %-4s %-4d %-4s %-4s %-4s %10.6f     %9.4f  %10d' % (i + 1, 'SEG', 1, 'LIG', 'N', 'N', 0, 14, 0)
              for i in range(num_atoms)]
    bonds = [] if bonds is None else bonds
    lines.append(f'\n{len(bonds):8d} !NBOND: bonds')
    lines += [''.join('%8d%8d' % (a + 1, b + 1) for a, b in bonds[i:i + 4]) for i in range(0, len(bonds), 4)]
    psf.write_text('\n'.join(lines) + '\n\n')
    return str(path), str(psf)


def read_all(*args, **kwargs):
    return [(ts.positions.copy(), cell) for ts, cell in Trajectory(*args, **kwargs).frames()]


# Cells

def test_cell_matrix():
    np.testing.assert_allclose(cell_matrix(cell_to_cellpar(CELL)), CELL, atol=1e-6)
    np.testing.assert_array_equal(cell_matrix(CELL), CELL)


@pytest.mark.parametrize('cell, message', [
    ([10, 10, 10], '3 x 3 matrix'),
    ([10, 0, 10, 90, 90, 90], 'larger than 0'),
    ([10, 10, 10, 30, 150, 100], 'No cell has'),
    ([[1, 0, 0], [0, 1, 0], [1, 1, 0]], 'no volume'),
    ([10, 10, np.nan, 90, 90, 90], 'not numbers'),
])
def test_cell_matrix_rejects(cell, message):
    with pytest.raises(ValueError, match=message):
        cell_matrix(cell)


@every_cell
def test_wrap_and_images(cell):
    positions = random_walk()[-1] * 5
    wrapped = apply_periodic_boundaries(positions, cell)
    fractions = wrapped @ np.linalg.inv(cell)
    assert fractions.min() > -1e-9 and fractions.max() < 1 + 1e-9
    images = (positions - wrapped) @ np.linalg.inv(cell)
    np.testing.assert_allclose(images, np.round(images), atol=1e-9)
    np.testing.assert_allclose(apply_periodic_boundaries([[-1e-17, 0, 0]], cell), [[0, 0, 0]], atol=1e-12)
    # The volume is base area times height
    for axis, height in enumerate(perpendicular_heights(cell)):
        area = np.linalg.norm(np.cross(cell[axis - 2], cell[axis - 1]))
        assert area * height == pytest.approx(abs(np.linalg.det(cell)))
    assert len(periodic_images(positions, cell, 0.0)) == len(positions)


# Reading

@pytest.mark.parametrize('name', ['cubic', 'orthorhombic', 'hexagonal', 'triclinic'])
def test_dcd_with_changing_cell(tmp_path, name):
    cells = CELLS[name] * np.linspace(1, 1.1, 20)[:, None, None]
    positions = random_walk(20)
    files = write_dcd(tmp_path / 'a.dcd', positions, [cell_to_cellpar(cell) for cell in cells])
    for (found, found_cell), expected, cell in zip(read_all(*files), positions, cells):
        np.testing.assert_allclose(found, expected, atol=1e-5)
        np.testing.assert_allclose(found_cell, cell, atol=1e-4)


@every_cell
def test_extended_xyz_matches_ase(tmp_path, cell):
    cells = cell * np.linspace(1, 1.05, 6)[:, None, None]
    frames = [ase.Atoms('CNOFH', positions=p, cell=c, pbc=True) for p, c in zip(random_walk(6), cells)]
    path = str(tmp_path / 'a.xyz')
    ase.io.write(path, frames, format='extxyz')
    for (found, found_cell), atoms in zip(read_all(path), ase.io.read(path, index=':')):
        np.testing.assert_allclose(found, atoms.positions, atol=1e-5)
        np.testing.assert_allclose(found_cell, atoms.cell.array, atol=1e-7)


@pytest.mark.parametrize('box, message', [
    (None, 'no unit cell'),
    ([10, 10, 0, 90, 90, 90], 'larger than 0'),
    ([10, 10, 10, 30, 150, 100], 'No cell has'),
    ([1.0, 1.0, 1.0, 90, 90, 90], 'not in Å'),
])
def test_bad_box_in_one_frame(tmp_path, box, message):
    boxes = [[12, 12, 12, 90, 90, 90]] * 5
    boxes[3] = box
    files = write_dcd(tmp_path / 'a.dcd', random_walk(5), boxes)
    with pytest.raises(ValueError, match=f'frame 3.*{message}'):
        read_all(*files)
    # A cell given by the user replaces the broken one
    np.testing.assert_array_equal([cell for _, cell in read_all(*files, cell_vectors=CELLS['cubic'])],
                                  [CELLS['cubic']] * 5)


def test_broken_positions(tmp_path):
    positions = random_walk(5)
    positions[2, 1, 0] = np.nan
    files = write_dcd(tmp_path / 'a.dcd', positions, [[12, 12, 12, 90, 90, 90]] * 5)
    with pytest.raises(ValueError, match='frame 2.*not numbers'):
        read_all(*files)


def test_different_atom_counts(tmp_path):
    box = [[12, 12, 12, 90, 90, 90]] * 3
    dcd, _ = write_dcd(tmp_path / 'a.dcd', random_walk(3, atoms=5), box)
    _, psf = write_dcd(tmp_path / 'b.dcd', random_walk(3, atoms=6), box)
    with pytest.raises(ValueError, match='same number of atoms'):
        Trajectory(dcd, psf)
    with pytest.raises(FileNotFoundError):
        Trajectory(str(tmp_path / 'missing.dcd'), psf)


def test_dcd_cut_off(tmp_path):
    dcd, psf = write_dcd(tmp_path / 'a.dcd', random_walk(10), [[12, 12, 12, 90, 90, 90]] * 10)
    content = open(dcd, 'rb').read()
    frame = 56 + 3 * (4 * 5 + 8)
    open(dcd, 'wb').write(content[:-frame // 2])
    with pytest.warns(UserWarning, match='last frame is incomplete'):
        assert len(read_all(dcd, psf)) == 9
    open(dcd, 'wb').write(content[:-3 * frame])
    with pytest.warns(UserWarning, match='announces 10 frames, but the file has 7'):
        assert len(read_all(dcd, psf)) == 7


def test_xyz_problems(tmp_path):
    path = tmp_path / 'a.xyz'
    good = '2\nc\nC 0 0 0\nN 1 1 1\n'
    for text, message in [(good + '2\nc\nN 1 1 1\nC 0 0 0\n', 'frame 2.*order'),
                          (good + '1\nc\nC 0 0 0\n', 'frame 2 has 1 atoms'),
                          (good + '2\nc\nC 0 0 nan\nN 1 1 1\n', 'frame 2.*not numbers'),
                          (good + '2\nc\nC 0 0 ****\nN 1 1 1\n', 'frame 2.*not numbers'),
                          (good + '2\nc\nC 0 0\nN 1 1 1\n' + good, 'frame 2.*no x, y, z'),
                          ('hello\n', 'number of atoms'),
                          ('\n', 'no complete frame'),
                          (good.replace('c', 'Lattice="9 0 0 0 9 0 0 0 9"') + good, '1 of 2 frames')]:
        path.write_text(text)
        with pytest.raises(ValueError, match=message):
            Trajectory(str(path))
    path.write_text(good.replace('c', 'pbc="T T T" Lattice="9 0 0 0 8 0 0 0 7" energy=-1.0'))
    np.testing.assert_array_equal(read_xyz_info(str(path))['cells'], [np.diag([9, 8, 7])])


def graphene(cell):
    """A 6 x 6 graphene sheet, wrapped, with its bonds over the boundary."""
    base = np.array([[i + s / 3, j + 1 - s / 3, 0.5] for i in range(6) for j in range(6) for s in (1, 2)])
    fractions = (base / [6, 6, 1]) % 1
    difference = fractions[:, None] - fractions[None]
    distance = np.linalg.norm((difference - np.round(difference)) @ cell, axis=-1)
    return fractions @ cell, np.argwhere(np.triu(distance < 1.6, 1))


def test_warns_if_cell_or_order_does_not_fit(tmp_path, recwarn):
    parameters = [6 * 2.46, 6 * 2.46, 10, 90, 90, 120]
    positions, bonds = graphene(cell_matrix(parameters))
    assert len(bonds) == 108
    files = write_dcd(tmp_path / 'good.dcd', positions[None], [parameters], bonds)
    read_all(*files)
    assert not [w for w in recwarn if 'probably' in str(w.message)]

    # The same sheet with a wrong angle in the cell, and with the atoms in another order
    dcd, _ = write_dcd(tmp_path / 'cell.dcd', positions[None], [parameters[:5] + [90]])
    with pytest.warns(UserWarning, match='bonds in the topology'):
        read_all(dcd, files[1])
    shuffled = np.random.default_rng(0).permutation(positions)
    dcd, _ = write_dcd(tmp_path / 'order.dcd', shuffled[None], [parameters])
    with pytest.warns(UserWarning, match='atom order'):
        read_all(dcd, files[1])
    dcd, psf = write_dcd(tmp_path / 'overlap.dcd', positions[None], [[5 * 2.46, 5 * 2.46, 10, 90, 90, 120]])
    with pytest.warns(UserWarning, match='periodic image'):
        read_all(dcd, psf)


# Unwrapping

@every_cell
@pytest.mark.parametrize('method', ['lattice', 'displacement'])
def test_unwrap_returns_the_true_path(cell, method):
    true = random_walk()
    wrapped = apply_periodic_boundaries(true, cell)
    assert np.abs(np.diff(wrapped, axis=0)).max() > 5  # atoms do cross the boundary
    unwrapped = unwrap_positions(wrapped, cell, method)
    np.testing.assert_allclose(unwrapped - unwrapped[0], true - true[0], atol=1e-9)
    # An unwrapped path must not change
    np.testing.assert_allclose(unwrap_positions(true, cell, method), true, atol=1e-9)


def test_unwrap_in_changing_cell():
    scale = 1 + 0.03 * np.sin(np.arange(600) / 5)
    cells = CELL * scale[:, None, None]
    # Lattice: atoms that keep their place in the cell move only with the cell
    fractions = random_walk() @ np.linalg.inv(CELL)
    wrapped = np.array([(f % 1) @ cell for f, cell in zip(fractions, cells)])
    expected = np.array([(f - np.floor(fractions[0])) @ cell for f, cell in zip(fractions, cells)])
    np.testing.assert_allclose(unwrap_positions(wrapped, cells), expected, atol=1e-9)

    # Displacement: the real steps, although the cell changes in between
    steps = np.random.default_rng(1).normal(0.05, 0.3, (599, 4, 3))
    wrapped = [np.ones((4, 3))]
    for step, cell in zip(steps, cells[1:]):
        wrapped.append(apply_periodic_boundaries(wrapped[-1] + step, cell))
    unwrapped = unwrap_positions(wrapped, cells, 'displacement')
    np.testing.assert_allclose(np.diff(unwrapped, axis=0), steps, atol=1e-9)


def test_unwrap_when_the_cell_flips(tmp_path):
    """LAMMPS replaces b by b - a when the cell is tilted too far. The atoms do not notice."""
    frames = np.arange(400)
    tilts = 23 + 5 * np.sin(frames / 30)
    true_cells = np.array([[[45.0, 0, 0], [tilt, 38, 0], [1, 2, 11]] for tilt in tilts])
    flipped = true_cells.copy()
    flipped[tilts > 25, 1, 0] -= 45
    assert np.sum(np.abs(np.diff(flipped[:, 1, 0])) > 40) == 5
    fractions = np.random.default_rng(3).random((5, 3)) + 0.004 * frames[:, None, None]
    true = np.einsum('fai,fij->faj', fractions, true_cells)
    wrapped = np.array([apply_periodic_boundaries(positions, cell) for positions, cell in zip(true, flipped)])
    unwrapped = unwrap_positions(wrapped, flipped)
    np.testing.assert_allclose(unwrapped - unwrapped[0], true - true[0], atol=1e-9)

    path = tmp_path / 'a.xyz'
    path.write_text(''.join(
        f'5\nLattice="{" ".join(str(value) for value in cell.ravel())}"\n'
        + ''.join('C %.8f %.8f %.8f\n' % tuple(row) for row in positions) for positions, cell in zip(wrapped, flipped)))
    cells = np.array([cell for _, cell in Trajectory(str(path)).frames()])
    np.testing.assert_allclose(cells, true_cells, atol=1e-9)


def test_unwrap_trajectory_matches_mdanalysis(tmp_path):
    true = random_walk()
    cells = CELL * np.linspace(1, 1.05, len(true))[:, None, None]
    wrapped = np.array([apply_periodic_boundaries(p, c) for p, c in zip(true, cells)])
    dcd, psf = write_dcd(tmp_path / 'a.dcd', wrapped, [cell_to_cellpar(cell) for cell in cells])
    output = str(tmp_path / 'unwrapped.dcd')
    unwrap_trajectory(dcd, output, psf)

    reference = mda.Universe(psf, dcd)
    reference.trajectory.add_transformations(NoJump(reference))
    for ts, (positions, cell), expected_cell in zip(reference.trajectory, read_all(output, psf), cells):
        np.testing.assert_allclose(positions, ts.positions, atol=2e-3)
        np.testing.assert_allclose(cell, expected_cell, atol=1e-4)
    with pytest.raises(ValueError, match='same as the input'):
        unwrap_trajectory(dcd, dcd, psf)


def test_unwrap_warns_and_rejects():
    with pytest.warns(UserWarning, match='between two frames'):
        unwrap_positions([[[1.0, 1, 1]], [[1.0, 1, 5.5]]], CELLS['cubic'] * 10 / 12)
    with pytest.raises(ValueError, match='2 cells for 3 frames'):
        unwrap_positions(np.zeros((3, 1, 3)), [CELL, CELL])
    with pytest.raises(ValueError, match='frames x atoms x 3'):
        unwrap_positions(np.zeros((3, 3)), CELL)


def test_extract_z_uses_the_cell_in_the_file(tmp_path):
    true = random_walk(300, atoms=2)
    wrapped = apply_periodic_boundaries(true, CELL)
    path = str(tmp_path / 'a.xyz')
    ase.io.write(path, [ase.Atoms('CF', positions=p, cell=CELL, pbc=True) for p in wrapped], format='extxyz')
    z_coords, _ = extract_z_coordinates_with_pbc(path, [1, 2])
    np.testing.assert_allclose(z_coords - z_coords[:, :1], (true - true[0])[:, :, 2].T, atol=1e-6)
    with pytest.warns(UserWarning, match='differs from the given cell'):
        extract_z_coordinates_with_pbc(path, [1], 12.0)
    plain = write_xyz_positions(tmp_path / 'b.xyz', wrapped)
    with pytest.raises(ValueError, match='no Lattice'):
        extract_z_coordinates_with_pbc(plain, [1])
    for bad in (0, -5, np.nan):
        with pytest.raises(ValueError, match='larger than 0'):
            extract_z_coordinates_with_pbc(plain, [1], bad)


# Report

def test_check_trajectory(tmp_path, capsys):
    positions = random_walk(20)
    positions[10] = positions[9]
    cells = np.linspace(1, 1.1, 20)[:, None] * [20, 20, 20, 0, 0, 0] + [0, 0, 0, 90, 90, 90]
    files = write_dcd(tmp_path / 'a.dcd', positions, cells)
    with pytest.warns(UserWarning, match=r'1 frames are the same.*first: 10'):
        report = check_trajectory(*files)
    assert (report['num_atoms'], report['num_frames'], report['repeated_frames']) == (5, 20, [10])
    np.testing.assert_allclose(report['volumes'][[0, -1]], [8000, 22.0 ** 3], rtol=1e-6)
    np.testing.assert_allclose(report['heights'][0], [20, 20, 20], rtol=1e-6)
    assert report['largest_step'] == pytest.approx(np.linalg.norm(np.diff(positions, axis=0), axis=-1).max(), abs=1e-4)
    assert 'from 20.000 to 22.000' in capsys.readouterr().out


def test_start_frame_outside(tmp_path):
    files = write_dcd(tmp_path / 'a.dcd', random_walk(5), [[12, 12, 12, 90, 90, 90]] * 5)
    with pytest.raises(ValueError, match='start_frame is 5'):
        list(COFAnalyzer(files[0], None, files[1]).trajectory.frames(5))
