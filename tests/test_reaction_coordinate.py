"""Known answers for the origin and for the PMF along each coordinate."""
import warnings

import matplotlib.pyplot as plt
import MDAnalysis as mda
import numpy as np
import pandas as pd
import pytest
from ase.geometry import cell_to_cellpar

from reaction_coordinate import ReactionCoordinate, find_pore_center, group_center
from test_toolkit import CELL, KT
from trajectory import cell_matrix
from utils import apply_periodic_boundaries, minimum_image_distances, perpendicular_heights

HEIGHT = perpendicular_heights(CELL)[2]
C_AXIS = CELL[2] / np.linalg.norm(CELL[2])
ACROSS = np.linalg.svd(C_AXIS[None])[2][1:]
CENTER = np.array([0.95, 0.9, 0.5]) @ CELL  # the pore lies across the cell boundary


def ring(radius, number=24, center=CENTER):
    angles = np.linspace(0, 2 * np.pi, number, endpoint=False)
    return center + radius * (np.cos(angles)[:, None] * ACROSS[0] + np.sin(angles)[:, None] * ACROSS[1])


def layer(fraction_c, spacing=9):
    """A grid of atoms that continues through the cell along a and b."""
    grid = [[i / spacing, j / spacing, fraction_c] for i in range(spacing) for j in range(spacing)]
    return np.array(grid) @ CELL


def same_place(first, second, cell=CELL):
    return minimum_image_distances(first, second, cell)[0, 0] < 1e-6


def make(path, potential, kind, origin, framework, num_frames=300, num_ions=150, drift=20.0, scale=None, **options):
    """Ions with the Boltzmann distribution of a potential that moves with a drifting framework."""
    random = np.random.default_rng(0)
    names = ['C'] * len(framework) + ['CL'] * num_ions
    universe = mda.Universe.empty(len(names), n_residues=1, atom_resindex=[0] * len(names), trajectory=True)
    universe.add_TopologyAttr('name', names)
    universe.add_TopologyAttr('resname', ['LIG'])
    universe.dimensions = cell_to_cellpar(CELL)
    trajectory, topology = str(path / 'a.dcd'), str(path / 'a.pdb')
    with mda.Writer(trajectory, len(names)) as writer:
        for frame in range(num_frames):
            fractions = np.zeros((0, 3))
            while len(fractions) < num_ions:
                trial = random.random((8 * num_ions, 3))
                keep = random.random(len(trial)) < np.exp(-potential(trial @ CELL) / KT) / np.exp(1 / KT)
                fractions = np.concatenate([fractions, trial[keep]])
            positions = np.concatenate([framework, fractions[:num_ions] @ CELL])
            cell = CELL if scale is None else CELL * scale(frame)
            moved = positions @ np.linalg.inv(CELL) @ cell + drift * frame / num_frames * np.array([0.5, 0.3, 0.8])
            universe.atoms.positions = apply_periodic_boundaries(moved, cell)
            universe.dimensions = cell_to_cellpar(cell)
            writer.write(universe.atoms)
    universe.atoms.write(topology)
    return ReactionCoordinate(trajectory, 'CL', kind, origin, topology, **options)


def height(points, origin):
    fraction = ((points - origin) @ np.linalg.inv(CELL))[:, 2]
    return (fraction - np.round(fraction)) * HEIGHT


def lateral(points, center=CENTER):
    """Distance from the axis, trying all images."""
    images = np.array([[i, j, 0] for i in range(-3, 4) for j in range(-3, 4)]) @ CELL
    return np.linalg.norm((points[:, None] - center + images) @ ACROSS.T, axis=2).min(axis=1)


# Origin

@pytest.mark.parametrize('radius', [3.0, 10.0, 16.0, 19.0])
def test_center_of_a_ring_over_the_boundary(radius):
    # From a radius of 0.38 cells, the usual circular average gives the opposite side of the cell
    center, defined = group_center(apply_periodic_boundaries(ring(radius), CELL), CELL)
    assert defined.all()
    assert same_place(center, CENTER)


def test_center_of_a_layer():
    center, defined = group_center(layer(0.98) + np.random.default_rng(0).normal(0, 0.01, (81, 3)), CELL)
    assert defined.tolist() == [False, False, True]
    assert (center @ np.linalg.inv(CELL))[2] % 1 == pytest.approx(0.98, abs=0.002)


def test_pore_center():
    # The largest empty circle could also lie outside the ring, so fill that space
    outside = np.random.default_rng(1).random((4000, 3)) @ CELL
    outside = outside[lateral(outside) > 12.0]
    center, radius = find_pore_center(np.concatenate([ring(12.0, 60), outside]), CELL)
    assert lateral(center[None])[0] < 0.1
    assert radius == pytest.approx(12.0, abs=0.1)
    hexagonal = cell_matrix([20, 20, 7, 90, 90, 120])
    honeycomb = np.array([[1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]]) @ hexagonal
    center, radius = find_pore_center(honeycomb, hexagonal)
    assert minimum_image_distances(center, np.array([0, 0, 0.5]) @ hexagonal, hexagonal)[0, 0] < 0.01
    assert radius == pytest.approx(20 / 3 ** 0.5, abs=0.01)


# PMF

def test_height_from_a_layer(tmp_path):
    framework = layer(0.9)
    origin = framework[0]

    def potential(points):
        return -np.cos(2 * np.pi * (height(points, origin) - 2.0) / HEIGHT)

    coordinate = make(tmp_path, potential, 'height', range(1, 82), framework)
    result = coordinate.calculate_pmf(bins=20, energy_zero='minimum')
    x = result.table['coordinate']
    expected = 1 - np.cos(2 * np.pi * (x - 2.0) / HEIGHT)
    np.testing.assert_allclose(result.table['pmf'], expected, atol=0.12)
    assert np.mean(np.abs(result.table['pmf'] - expected) < 2.5 * result.table['error'] + 0.02) > 0.8
    # A point follows the framework in the same way
    fixed = ReactionCoordinate(coordinate.trajectory.name, list(range(82, 232)), 'height', {'point': origin},
                               str(tmp_path / 'a.pdb'), framework_indices=list(range(1, 82)))
    np.testing.assert_allclose(fixed.calculate_pmf(20, 'minimum').table['pmf'], expected, atol=0.12)


@pytest.mark.parametrize('origin', ['ring', 'pore', 'point'])
def test_radial_from_a_pore(tmp_path, origin):
    framework = ring(12.0)

    def potential(points):
        return -np.exp(-((lateral(points) - 8.0) / 2) ** 2)

    wall = np.random.default_rng(2).random((1500, 3)) @ CELL
    framework = np.concatenate([framework, wall[lateral(wall) > 12.0]])
    chosen = {'ring': range(1, 25), 'pore': 'pore', 'point': {'point': CENTER}}[origin]
    result = make(tmp_path, potential, 'radial', chosen, framework, num_frames=200,
                  scale=lambda frame: 1 + 0.02 * np.sin(frame)).calculate_pmf(np.arange(1, 14.5, 1.0), (0, 3))
    x = result.table['coordinate']
    np.testing.assert_allclose(result.table['pmf'], -np.exp(-((x - 8.0) / 2) ** 2), atol=0.15)


def test_distance_from_several_atoms(tmp_path):
    framework = np.array([[0.02, 0.1, 0.05], [0.5, 0.5, 0.6]]) @ CELL

    def nearest(points):
        return minimum_image_distances(points, framework, CELL).min(axis=1)

    coordinate = make(tmp_path, lambda points: -np.exp(-((nearest(points) - 3.0) / 0.7) ** 2), 'distance', [[1], [2]],
                      framework, num_ions=400)
    result = coordinate.calculate_pmf(np.arange(1.0, 9.1, 0.5), (6.0, 9.0))
    x = result.table['coordinate']
    np.testing.assert_allclose(result.table['pmf'][2:], -np.exp(-((x[2:] - 3.0) / 0.7) ** 2), atol=0.15)
    assert 'nearest of 2 groups' in result.origin and '6.0 and 9.0' in result.energy_zero


def test_error_includes_the_volume(tmp_path):
    framework = np.array([[0.5, 0.5, 0.5]]) @ CELL
    coordinate = make(tmp_path, lambda points: np.zeros(len(points)), 'distance', [1], framework, num_ions=400)
    bins = np.arange(4.0, 6.1, 0.5)
    few, many = (coordinate.calculate_pmf(bins, num_reference=number).table for number in (20_000, 2_000_000))
    volume = 4 / 3 * np.pi * np.diff(bins ** 3) / abs(np.linalg.det(CELL))
    assert np.all(few['error'] >= coordinate.kT / np.sqrt(1.3 * 20_000 * volume))
    assert np.all(few['error'] > many['error'])


def test_height_inside_a_pore(tmp_path):
    framework = np.concatenate([ring(12.0), layer(0.5)])

    def potential(points):  # a profile inside the pore only
        return np.where(lateral(points) < 9, -np.cos(2 * np.pi * height(points, CENTER) / HEIGHT), 0)

    result = make(tmp_path, potential, 'height', range(1, 25), framework, num_ions=400,
                  max_radius=8.0).calculate_pmf(12, 'minimum')
    x = result.table['coordinate']
    np.testing.assert_allclose(result.table['pmf'], 1 - np.cos(2 * np.pi * x / HEIGHT), atol=0.3)


def test_energy_zero_and_output(tmp_path):
    coordinate = make(tmp_path, lambda points: np.zeros(len(points)), 'distance', [1], CENTER[None], num_frames=100)
    even = coordinate.calculate_pmf(np.arange(2, 16, 2.0))
    np.testing.assert_allclose(even.table['pmf'], 0, atol=0.25)  # ions without attraction
    lowest = coordinate.calculate_pmf(np.arange(2, 16, 2.0), 'minimum')
    assert lowest.table['pmf'].min() == 0
    assert 'center of atoms 1' in str(even) and 'spread evenly' in str(even)
    even.save(tmp_path / 'pmf.csv')
    np.testing.assert_allclose(pd.read_csv(tmp_path / 'pmf.csv', comment='#')['pmf'], even.table['pmf'])
    even.plot()
    assert '0 = center of atoms 1' in plt.gca().get_xlabel()
    plt.close('all')
    assert coordinate.calculate_values().shape == (100, 150)


def test_bad_input(tmp_path):
    framework = np.concatenate([layer(0.5), CENTER[None]])
    good = make(tmp_path, lambda points: np.zeros(len(points)), 'distance', [82], framework, num_frames=10)
    files = {'trajectory_file': str(tmp_path / 'a.dcd'), 'topology_file': str(tmp_path / 'a.pdb')}
    for kind, origin, message in [('angle', [1], 'kind must be'), ('height', 'pore', 'no defined height'),
                                  ('distance', 'layer', 'origin must be'), ('distance', [], 'origin must be'),
                                  ('distance', [100], 'some of the ions'), ('distance', [0], 'Atom index 0')]:
        with pytest.raises(ValueError, match=message):
            ReactionCoordinate(ion='CL', kind=kind, origin=origin, **files)
    with pytest.raises(ValueError, match='continue through the cell along a, b'):
        ReactionCoordinate(ion='CL', kind='distance', origin=range(1, 82), **files).calculate_values()
    with pytest.raises(ValueError, match='energy_zero must be'):
        good.calculate_pmf(energy_zero='bulk')
    with pytest.raises(ValueError, match='energy zero is not defined'):
        good.calculate_pmf(energy_zero=(500, 600))


def slow_ions(path, step, num_frames=320, num_ions=40):
    """Ions without a potential that move by about step (fraction of the cell) per frame."""
    random = np.random.default_rng(3)
    framework = layer(0.5)
    names = ['C'] * len(framework) + ['CL'] * num_ions
    universe = mda.Universe.empty(len(names), n_residues=1, atom_resindex=[0] * len(names), trajectory=True)
    universe.add_TopologyAttr('name', names)
    universe.add_TopologyAttr('resname', ['LIG'])
    universe.dimensions = cell_to_cellpar(CELL)
    trajectory, topology = str(path / 'slow.dcd'), str(path / 'slow.pdb')
    fractions = random.random((num_ions, 3))
    with mda.Writer(trajectory, len(names)) as writer:
        for _ in range(num_frames):
            fractions = (fractions + step * random.normal(size=fractions.shape)) % 1
            universe.atoms.positions = np.concatenate([framework, fractions @ CELL])
            writer.write(universe.atoms)
    universe.atoms.write(topology)
    return ReactionCoordinate(trajectory, 'CL', 'height', list(range(1, len(framework) + 1)), topology)


@pytest.mark.parametrize('step, too_slow', [(0.003, True), (0.5, False)])
def test_slow_ions_give_a_warning_about_the_error_bars(tmp_path, step, too_slow):
    """Blocks of slow ions are not independent, so their spread underestimates the error."""
    coordinate = slow_ions(tmp_path, step)
    with pytest.warns() as caught:
        warnings.warn('placeholder so that no warning at all is also allowed')
        table = coordinate.calculate_pmf(bins=12, num_reference=50_000).table
    assert any('error bars are too small' in str(warning.message) for warning in caught) == too_slow
    if too_slow:
        # the ions hardly moved, so the true error is that of 40 independent positions: about kT * sqrt(12 / 40)
        assert np.median(table['error']) < 0.5 * coordinate.kT * np.sqrt(12 / 40)
