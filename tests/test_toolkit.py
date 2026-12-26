import itertools

import MDAnalysis as mda
import numpy as np
import pandas as pd
import pytest
from MDAnalysis.analysis.rdf import InterRDF
from MDAnalysis.lib.mdamath import triclinic_box

from analysis import extract_z_coordinates_with_pbc, subtract_first_frame
from cof_analyzer import COFAnalyzer
from distributions import nearest_site_distances, proximal_distribution, radial_distribution
from halide_interaction_analyzer import HalideInteractionAnalyzer
from interaction_plotter import compare_halide_interactions
from utils import (apply_periodic_boundaries, calculate_overlap, correct_pbc, load_xyz_with_numpy,
                   minimum_image_distances, read_geometry_with_ase, sphere_volume)

# The tilted cell from main.py
CELL = np.array([[45.603, 0.0, 0.0], [20.899221, 38.3637979, 0.0], [0.36934865, -0.99820589, 10.97249938]])
KT = 0.59616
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
    with pytest.raises(ValueError, match='no unit cell'):
        HalideInteractionAnalyzer(*files, range(1, 25), 5.0).run_analysis()
    without, _ = HalideInteractionAnalyzer(*files, range(1, 25), 5.0, periodic=False).run_analysis()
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


# Known answers for the distance distributions

def random_frames(num_frames, num_points, potential=None, seed=5, cell=CELL):
    """Points spread evenly, or by the Boltzmann factor of a potential of the nearest N distance."""
    random = np.random.default_rng(seed)
    sites = random.random((24, 3)) @ cell
    frames = []
    for _ in range(num_frames):
        points = random.random((num_points, 3)) @ cell
        if potential is not None:
            weights = np.exp(-potential(nearest_site_distances(points, sites, cell)) / KT)
            points = points[random.random(num_points) * weights.max() < weights]
        frames.append((points, sites, cell))
    return frames


def test_nearest_site_distances():
    random = np.random.default_rng(6)
    points, sites = random.random((40, 3)) @ CELL * 3, random.random((2, 3)) @ CELL
    np.testing.assert_allclose(nearest_site_distances(points, sites, CELL),
                               minimum_image_distances(points, sites, CELL).min(axis=1), atol=1e-6)


def test_evenly_spread_points_are_flat():
    frames = random_frames(20, 5000)
    _, g_r, _, _ = radial_distribution(frames, r_max=20.0, bins=20)  # beyond half the cell
    np.testing.assert_allclose(g_r[2:], 1, atol=0.05)
    _, density = proximal_distribution(frames, bins=np.arange(1.0, 8.5, 0.5))
    np.testing.assert_allclose(density, 1, atol=0.1)


def test_distance_pmf_returns_the_potential_put_in():
    def well(r):
        return -1.0 * np.exp(-((r - 3.0) / 0.5) ** 2)

    frames = random_frames(20, 20_000, well)
    r, density = proximal_distribution(frames, bins=np.arange(1.5, 7.0, 0.2))
    pmf = -KT * np.log(density)
    np.testing.assert_allclose(pmf - pmf[-5:].mean(), well(r), atol=0.12)


def test_uncertain_volume_is_not_hidden():
    cell = np.eye(3) * 200.0  # so large that few random points are near the only site
    frames = [(np.array([[100.0, 100, 102.05]]), np.array([[100.0, 100, 100]]), cell)]
    with pytest.warns(UserWarning, match='num_reference'):
        _, density = proximal_distribution(frames, bins=np.arange(2.0, 2.3, 0.1), num_reference=1000)
    assert np.isnan(density[0])  # not infinitely dense


def test_rdf_matches_mdanalysis(tmp_path):
    random = np.random.default_rng(7)
    box = np.array([20.0, 22.0, 24.0])
    universe = mda.Universe.empty(90, trajectory=True)
    universe.atoms.positions = random.random((90, 3)) * box
    universe.dimensions = [*box, 90, 90, 90]
    points, sites = universe.atoms[:60], universe.atoms[60:]
    reference = InterRDF(points, sites, nbins=20, range=(0, 9)).run()
    r, g_r, _, _ = radial_distribution([(points.positions, sites.positions, np.diag(box))], r_max=9.0, bins=20)
    np.testing.assert_allclose(r, reference.results.bins)
    np.testing.assert_allclose(g_r, reference.results.rdf, atol=1e-6)


def test_rdf_coordination_equals_interaction_count(files):
    analyzer = HalideInteractionAnalyzer(*files, range(1, 25), interaction_cutoff=5.0)
    interactions, matrix = analyzer.run_analysis(start_frame=2)
    _, _, edges, coordination = analyzer.calculate_rdf(r_max=5.0, bins=10, start_frame=2)
    assert edges[-1] == 5.0
    assert coordination[-1] == pytest.approx(sum(interactions) / matrix.size)


def test_changing_cell_and_chosen_n_atoms(tmp_path):
    random = np.random.default_rng(8)
    names = ['N', 'N', 'C', 'F']
    fractions = random.random((4, 3))
    trajectory, topology = str(tmp_path / 't.dcd'), str(tmp_path / 't.pdb')
    universe = mda.Universe.empty(4, trajectory=True)
    universe.add_TopologyAttr('name', names)
    expected = []
    with mda.Writer(trajectory, 4) as writer:
        for scale in (1.0, 1.05, 1.1):
            cell = CELL * scale
            universe.dimensions = triclinic_box(*cell)
            universe.atoms.positions = fractions @ cell
            writer.write(universe.atoms)
            expected.append(brute_force_distances(fractions[3:] @ cell, fractions[1:2] @ cell, cell)[0, 0])
    universe.atoms.write(topology)

    analyzer = COFAnalyzer(trajectory, None, topology_file=topology, n_indices=[2])
    distances, z_positions = analyzer.analyze_anion_distribution('F')
    np.testing.assert_allclose(distances, expected, atol=1e-3)
    np.testing.assert_allclose(z_positions, fractions[3, 2], atol=1e-5)
    with pytest.warns(UserWarning, match='differs from cell_vectors'):
        COFAnalyzer(trajectory, CELL, topology_file=topology).analyze_anion_distribution('F')


def test_framework_drift(tmp_path, positions):
    drift = np.linspace(0, 30, 40)[:, None, None] * CELL[2] / np.linalg.norm(CELL[2])  # almost 3 cells
    topology, trajectory = write_trajectory(tmp_path, apply_periodic_boundaries(positions[0] + drift, CELL), NAMES)
    analyzer = COFAnalyzer(trajectory, CELL, topology_file=topology)
    with pytest.warns(UserWarning, match='move together by up to 30.0'):
        analyzer.analyze_anion_distribution('F')
    _, z_positions = analyzer.analyze_anion_distribution('F', remove_drift=True)
    expected = (positions[0, 24:30] @ np.linalg.inv(CELL))[:, 2]
    np.testing.assert_allclose(z_positions.reshape(40, 6), np.tile(expected, (40, 1)), atol=1e-4)


def write_xyz_positions(path, frames):
    path.write_text(''.join(f'{len(frame)}\n\n' + ''.join('C %.8f %.8f %.8f\n' % tuple(row) for row in frame)
                            for frame in frames))
    return str(path)


@pytest.mark.parametrize('cell', [CELL, np.array([[12.0, 0, 2.0], [0, 12.0, 0], [0, 0, 11.0]])])
def test_unwrap_with_whole_cell(tmp_path, cell):
    true = np.cumsum(np.random.default_rng(9).normal(0.03, 0.3, (800, 2, 3)), axis=0)
    path = write_xyz_positions(tmp_path / 'a.xyz', apply_periodic_boundaries(true, cell))
    z_coords, _ = extract_z_coordinates_with_pbc(path, [1, 2], cell)
    np.testing.assert_allclose(subtract_first_frame(z_coords), (true - true[0])[:, :, 2].T, atol=1e-5)


def test_reference_atoms_and_large_steps(tmp_path):
    z = np.array([[1.0, 2.0, 3.0], [1.5, 3.0, 4.0], [2.0, 4.0, 5.0]])
    path = write_xyz(tmp_path / 'a.xyz', z)
    z_coords, _ = extract_z_coordinates_with_pbc(path, [1], 10.0, reference_indices_1_based=[2, 3])
    np.testing.assert_allclose(z_coords, [[1.0, 0.5, 0.0]])
    path = write_xyz(tmp_path / 'b.xyz', [[1.0], [5.5]])
    with pytest.warns(UserWarning, match='between two frames'):
        extract_z_coordinates_with_pbc(path, [1], 10.0)


def test_warns_about_atoms_that_are_not_nitrogen(files):
    with pytest.warns(UserWarning, match='start at 1'):
        HalideInteractionAnalyzer(*files, [24, 25])
