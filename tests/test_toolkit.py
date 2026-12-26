import itertools

import MDAnalysis as mda
import numpy as np
import pandas as pd
import pytest
from MDAnalysis.lib.mdamath import triclinic_box

from analysis import extract_z_coordinates_with_pbc, subtract_first_frame
from cof_analyzer import COFAnalyzer
from halide_interaction_analyzer import HalideInteractionAnalyzer
from interaction_plotter import compare_halide_interactions
from utils import (calculate_overlap, correct_pbc, load_xyz_with_numpy, minimum_image_distances,
                   read_geometry_with_ase, sphere_volume)

# The tilted cell from main.py
CELL = np.array([[45.603, 0.0, 0.0], [20.899221, 38.3637979, 0.0], [0.36934865, -0.99820589, 10.97249938]])
NAMES = ['N'] * 24 + ['F'] * 6 + ['CL'] * 6
SHIFTS = np.array(list(itertools.product(range(-2, 3), range(-2, 3), range(-6, 7))))


def brute_force_distances(points1, points2, cell=CELL):
    """Try every image in a wide range, independent of the code under test."""
    diff = points1[:, None, None, :] - points2[None, :, None, :] + SHIFTS @ cell
    return np.linalg.norm(diff, axis=-1).min(axis=-1)


def write_trajectory(folder, positions, names, with_cell=True):
    universe = mda.Universe.empty(len(names), n_residues=1, atom_resindex=[0] * len(names), trajectory=True)
    universe.add_TopologyAttr('name', names)
    universe.add_TopologyAttr('resname', ['LIG'])
    universe.dimensions = triclinic_box(*CELL) if with_cell else None
    topology, trajectory = str(folder / 'top.pdb'), str(folder / 'traj.dcd')
    with mda.Writer(trajectory, len(names)) as writer:
        for frame in positions:
            universe.atoms.positions = frame
            writer.write(universe.atoms)
    universe.atoms.write(topology)
    return topology, trajectory


@pytest.fixture
def positions():
    return np.random.default_rng(0).random((10, len(NAMES), 3)) @ CELL


@pytest.fixture
def files(tmp_path, positions):
    return write_trajectory(tmp_path, positions, NAMES)


def write_xyz(path, z_frames, tail=''):
    text = ''.join(f'{len(frame)}\ncomment\n' + ''.join(f'C 0.0 0.0 {z}\n' for z in frame) for frame in z_frames)
    path.write_text(text + tail)
    return str(path)


def test_minimum_image_in_tilted_cell():
    points1, points2 = np.random.default_rng(1).random((2, 40, 3)) @ CELL
    np.testing.assert_allclose(minimum_image_distances(points1, points2, CELL),
                               brute_force_distances(points1, points2), atol=1e-6)


def test_minimum_image_in_blocks(monkeypatch):
    points1, points2 = np.random.default_rng(1).random((2, 20, 3)) @ CELL
    whole = minimum_image_distances(points1, points2, CELL)
    monkeypatch.setattr('utils._MAX_PAIRS', 50)
    np.testing.assert_allclose(minimum_image_distances(points1, points2, CELL), whole)


def test_anion_distribution(files, positions):
    analyzer = COFAnalyzer(files[1], CELL, topology_file=files[0])
    distances, z_positions = analyzer.analyze_anion_distribution('F')
    expected = [brute_force_distances(frame[24:30], frame[:24]).min(axis=1) for frame in positions]
    np.testing.assert_allclose(distances, np.concatenate(expected), atol=1e-4)
    np.testing.assert_allclose(z_positions, (positions[:, 24:30] @ np.linalg.inv(CELL))[:, :, 2].ravel(), atol=1e-5)


def test_dcd_without_topology_explains_itself(files):
    with pytest.raises(ValueError, match='topology_file'):
        COFAnalyzer(files[1], CELL)


def test_pmf(files):
    analyzer = COFAnalyzer(files[1], CELL, topology_file=files[0])
    assert analyzer.kT == pytest.approx(0.59616, abs=1e-5)  # 300 K
    _, pmf = analyzer.calculate_pmf([1, 1, 1, 2], bins=3)
    np.testing.assert_allclose(pmf, [0, np.inf, analyzer.kT * np.log(3)])


def test_halide_interactions_cross_the_boundary(files, positions):
    analyzer = HalideInteractionAnalyzer(*files, range(1, 25), interaction_cutoff=5.0)
    interactions, matrix = analyzer.run_analysis()
    close = np.array([brute_force_distances(frame[:24], frame[30:]) <= 5.0 for frame in positions])
    np.testing.assert_array_equal(interactions, close.sum(axis=(1, 2)))
    np.testing.assert_array_equal(matrix, close.sum(axis=1))
    direct = np.linalg.norm(positions[:, :24, None] - positions[:, None, 30:], axis=-1) <= 5.0
    assert direct.sum() < close.sum()  # the test system does have pairs across the boundary


def test_halide_without_cell(tmp_path, positions):
    files = write_trajectory(tmp_path, positions, NAMES, with_cell=False)
    with pytest.warns(UserWarning, match='no unit cell'):
        without, _ = HalideInteractionAnalyzer(*files, range(1, 25), 5.0).run_analysis()
    direct = np.linalg.norm(positions[:, :24, None] - positions[:, None, 30:], axis=-1) <= 5.0
    np.testing.assert_array_equal(without, direct.sum(axis=(1, 2)))

    given, _ = HalideInteractionAnalyzer(*files, range(1, 25), 5.0, cell_vectors=CELL).run_analysis()
    assert sum(given) > sum(without)


def test_halide_bad_input(files, tmp_path, positions):
    with pytest.raises(ValueError, match='No atoms with name BR'):
        HalideInteractionAnalyzer(*files, [1], halide_name='BR')
    for index in (0, len(NAMES) + 1):
        with pytest.raises(ValueError, match='Atom index'):
            HalideInteractionAnalyzer(*files, [index])
    mixed_case = write_trajectory(tmp_path, positions, [name.replace('CL', 'Cl') for name in NAMES])
    assert len(HalideInteractionAnalyzer(*mixed_case, [1], halide_name='Cl').halide_ions) == 6


def test_save_and_compare(files, tmp_path):
    prefix = str(tmp_path / 'cl')
    analyzer = HalideInteractionAnalyzer(*files, range(1, 25), interaction_cutoff=5.0)
    interactions, matrix = analyzer.run_analysis(output_prefix=prefix, plot=True, rolling_window=3)
    table = pd.read_csv(f'{prefix}_interactions.csv')
    np.testing.assert_array_equal(table['interactions'], interactions)
    assert table['rolling_average'][1] == pytest.approx(np.mean(interactions[:3]))
    per_ion = pd.read_csv(f'{prefix}_per_ion.csv')
    assert list(per_ion.columns) == ['step'] + [f'CL_{number}' for number in range(31, 37)]
    np.testing.assert_array_equal(per_ion.to_numpy()[:, 1:], matrix)

    data = compare_halide_interactions({'CL': f'{prefix}_interactions.csv', 'BR': f'{prefix}_interactions.csv'})
    assert len(data) == 2 * len(interactions)


def test_correct_pbc():
    true_z = np.cumsum(np.random.default_rng(2).normal(0, 1.5, 500))
    unwrapped = correct_pbc(true_z % 10.0, 10.0)
    np.testing.assert_allclose(unwrapped - unwrapped[0], true_z - true_z[0], atol=1e-9)
    np.testing.assert_allclose(correct_pbc([1, 9, 1], 10), [1, -1, 1])  # whole numbers


def test_extract_z(tmp_path):
    path = write_xyz(tmp_path / 'a.xyz', [[9.0, 5.0], [9.8, 5.1], [0.4, 5.2]], tail='\n\n')
    z_coords, num_frames = extract_z_coordinates_with_pbc(path, [1, 2], 10.0)
    assert num_frames == 3
    np.testing.assert_allclose(subtract_first_frame(z_coords), [[0, 0.8, 1.4], [0, 0.1, 0.2]])
    for index in (0, 3):
        with pytest.raises(ValueError, match='Atom index'):
            extract_z_coordinates_with_pbc(path, [index], 10.0)


@pytest.mark.parametrize('tail', ['2\n', '2\ncomment\n', '2\ncomment\nC 0 0 1.0\n', '2\ncomment\nC 0 0 1.0\nC 0'])
def test_xyz_incomplete_last_frame(tmp_path, tail):
    path = write_xyz(tmp_path / 'a.xyz', [[1.0, 2.0], [1.1, 2.1]], tail=tail)
    with pytest.warns(UserWarning, match='incomplete'):
        data, num_atoms, num_frames = load_xyz_with_numpy(path)
    assert (data.shape, num_atoms, num_frames) == ((4, 4), 2, 2)


def test_xyz_changing_atom_count(tmp_path):
    path = write_xyz(tmp_path / 'a.xyz', [[1.0, 2.0], [1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match='3 atoms'):
        load_xyz_with_numpy(path)


def test_read_geometry(tmp_path):
    (tmp_path / 'POSCAR').write_text('test\n1.0\n4 0 0\n1 5 0\n0 0 6\nC\n1\nCartesian\n1 2 3\n')
    symbols, coordinates, cell = read_geometry_with_ase(str(tmp_path / 'POSCAR'))
    assert symbols == ['C']
    np.testing.assert_allclose(coordinates, [[1, 2, 3]])
    np.testing.assert_allclose(cell, [[4, 0, 0], [1, 5, 0], [0, 0, 6]])


def test_sphere_overlap():
    assert calculate_overlap(1.0, 1.0, 2.0) == 0
    assert calculate_overlap(1.0, 2.0, 0.5) == pytest.approx(sphere_volume(1.0))
    points = np.random.default_rng(3).uniform(-1, 1, (200_000, 3))
    inside = (np.linalg.norm(points, axis=1) < 1) & (np.linalg.norm(points - [1.2, 0, 0], axis=1) < 0.8)
    assert calculate_overlap(1.0, 0.8, 1.2) == pytest.approx(inside.mean() * 8, rel=0.03)
