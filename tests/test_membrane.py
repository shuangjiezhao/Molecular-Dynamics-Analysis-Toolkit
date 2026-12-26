"""Hydration numbers, block averages and ABF files, checked against known answers.

tests/data holds the output of real LAMMPS + Colvars extended ABF runs of one ion in
the known potential below. In 'part', a wall kept the ion below 43 Å.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import MDAnalysis as mda
import numpy as np
import pytest
from ase.geometry import cell_to_cellpar

from abf import largest_climb, read_abf, warn_if_biased
from averages import block_average
from hydration import (HydrationAnalyzer, count_neighbors, find_water_oxygens, membrane_limits,
                       read_hydration_file)
from test_toolkit import CELL, brute_force_distances
from utils import apply_periodic_boundaries

DATA = Path(__file__).parent / 'data'


def known_potential(z):
    return 3 * np.exp(-((z - 50) / 5) ** 2) - 1.5 * np.exp(-((z - 38) / 3) ** 2)


# Averages

def test_block_error_of_correlated_data():
    correlation = 0.95
    averages, errors = [], []
    for seed in range(60):
        random = np.random.default_rng(seed)
        values = np.zeros(8000)
        steps = random.normal(size=8000)
        for i in range(1, 8000):
            values[i] = correlation * values[i - 1] + steps[i]
        average, error = block_average(values)
        averages.append(average)
        errors.append(error)
    exact = 1 / (1 - correlation) / np.sqrt(8000)
    assert np.mean(errors) == pytest.approx(exact, rel=0.25)
    assert np.std(averages) == pytest.approx(exact, rel=0.25)
    assert values.std() / np.sqrt(8000) < 0.3 * exact  # the usual formula is far too small


def test_weighted_average():
    average, _ = block_average([1.0, 4.0, np.nan] * 10, [3, 1, 0] * 10)
    assert average == pytest.approx(7 / 4)
    with pytest.raises(ValueError, match='not numbers'):
        block_average([1.0, np.nan])


# Hydration number

SLAB_CELL = np.array([[30.0, 0, 0], [10.0, 28.0, 0], [2.0, -3.0, 60.0]])


def test_count_neighbors_over_all_images():
    points, others = np.random.default_rng(0).random((30, 3)) @ CELL * 2, np.random.default_rng(1).random((400, 3)) @ CELL
    expected = (brute_force_distances(points, others) <= 4.0).sum(axis=1)
    np.testing.assert_array_equal(count_neighbors(points, others, CELL, 4.0), expected)
    # One atom in a 5 Å cube has 6 images of itself at 5 Å, and is its own neighbor at 0
    one = np.zeros((1, 3))
    assert count_neighbors(one, one, np.eye(3) * 5, 5.1)[0] == 7


@pytest.mark.parametrize('center', [0.5, 0.02, 0.95])
def test_membrane_limits(center):
    heights = center + np.array([-10.5, -7, -3.5, 0, 3.5, 7, 10.5]) / 60
    low, high = membrane_limits(np.column_stack([np.zeros((7, 2)), heights]) @ SLAB_CELL, SLAB_CELL)
    assert (low - (center - 10.5 / 60)) % 1 == pytest.approx(0, abs=1e-9) or (low - (center - 10.5 / 60)) % 1 > 1 - 1e-9
    assert high - low == pytest.approx(21 / 60)
    with pytest.raises(ValueError, match='no region outside'):
        membrane_limits(np.column_stack([np.zeros((20, 2)), np.arange(20) / 20]) @ SLAB_CELL, SLAB_CELL)


def make_slab(path, num_frames=40, drift=0.0):
    """A membrane of 7 layers. Ions inside have 4 water molecules, ions outside 6, and one ion moves out."""
    in_plane = np.array([[i / 3, j / 2] for i in range(3) for j in range(2)]) @ SLAB_CELL[:2]  # 10 Å apart
    # Membrane atoms leave a pore around each ion
    grid = np.array([[i / 16, j / 16] for i in range(16) for j in range(16)])
    grid = grid[brute_force_distances(grid @ SLAB_CELL[:2], in_plane, SLAB_CELL).min(axis=1) > 6.5]
    layers = np.concatenate([np.column_stack([grid, np.full(len(grid), h / 60)]) for h in np.arange(-10.5, 11, 3.5)])
    layers = layers @ SLAB_CELL
    height_vector = np.array([0, 0, 1.0])  # perpendicular to the layers
    names = ['C'] * len(layers) + ['K'] * 6 + ['OW', 'HW1', 'HW2'] * 36 + ['O', 'H'] * 2
    universe = mda.Universe.empty(len(names), n_residues=1, atom_resindex=[0] * len(names), trajectory=True)
    universe.add_TopologyAttr('name', names)
    universe.dimensions = cell_to_cellpar(SLAB_CELL)
    directions = np.concatenate([np.eye(3), -np.eye(3)])
    with mda.Writer(str(path / 'a.dcd'), len(names)) as writer:
        for frame in range(num_frames):
            heights = np.array([-9.0, 0.0, 9.0, 12.0, 25.0, 9.0 if frame < num_frames // 2 else 14.0])
            ions = in_plane + heights[:, None] * height_vector
            water = []
            for ion, height in zip(ions, heights):
                near = 4 if abs(height) < 10.5 else 6
                for number, direction in enumerate(directions):
                    oxygen = ion + direction * (2.8 if number < near else 3.8)
                    water += [oxygen, oxygen + direction * 0.96, oxygen + np.array([0.7, 0.66, 0.0]) * np.sign(direction.sum())]
            hydroxyl = np.array([[0, 0, 28.0], [0, 0, 28.96], [3.0, 0, 28.0], [3.0, 0, 28.96]])
            positions = np.concatenate([layers, ions, np.array(water), hydroxyl]) + frame * drift * height_vector
            universe.atoms.positions = apply_periodic_boundaries(positions, SLAB_CELL)
            writer.write(universe.atoms)
    universe.atoms.write(str(path / 'a.pdb'))
    return HydrationAnalyzer(str(path / 'a.dcd'), 'K', 'name C', 10.0, str(path / 'a.pdb'))


@pytest.mark.parametrize('drift', [0.0, 2.0])
def test_hydration_inside_and_outside(tmp_path, drift):
    analyzer = make_slab(tmp_path, drift=drift)  # with drift, the membrane moves through the whole cell
    assert len(analyzer.water) == 36  # and not the O of the two OH groups
    result = analyzer.calculate(cutoff=3.5)
    assert result.table['num_inside'].tolist() == [4] * 20 + [3] * 20
    assert result.table['num_outside'].tolist() == [2] * 20 + [3] * 20
    np.testing.assert_allclose(result.table['inside'], 4)
    np.testing.assert_allclose(result.table['outside'], 6)
    summary = result.summary()
    assert summary.loc['dehydration_percent', 'average'] == pytest.approx(100 / 3)
    # Ions closer than 2 Å to the surface count on neither side
    edge = analyzer.calculate(cutoff=3.5, surface_width=2.0).table
    assert edge.loc[0, ['num_inside', 'num_outside']].tolist() == [1, 1]
    result.plot()
    plt.close('all')


def test_average_counts_every_ion_once(tmp_path):
    # Two ions with 4 and one with 7 give 5, whatever the number of ions per frame
    (tmp_path / 'a').mkdir()
    result = make_slab(tmp_path / 'a').calculate(3.5)
    result.table['inside'] = [4.0, 7.0] * 20
    result.table['num_inside'] = [2, 1] * 20
    assert result.summary().loc['inside', 'average'] == pytest.approx(5.0)


def test_hydration_file(tmp_path):
    path = tmp_path / 'coordination_numbers.dat'
    random = np.random.default_rng(0)
    steps = np.arange(2000) * 1000
    inside, outside = 5 + random.normal(0, 0.1, 2000), 6 + random.normal(0, 0.3, 2000)
    inside[:400] += 1  # equilibration
    outside[1000] = 0
    np.savetxt(path, np.column_stack([steps, inside, outside]), header='Time-averaged data\nTimeStep v_in v_out')
    with pytest.warns(UserWarning, match='outside: 1 of 2000 values are exactly 0'):
        result = read_hydration_file(path, timestep_fs=2.0, analysis_start_ns=0.8)
    assert result.table['time_ns'].iloc[-1] == pytest.approx(3.998)
    summary = result.summary()
    for side, value in (('inside', 5), ('outside', 6)):
        assert abs(summary.loc[side, 'average'] - value) < 4 * summary.loc[side, 'standard_error']
    assert summary.loc['outside', 'fluctuation'] == pytest.approx(0.3, rel=0.1)
    assert summary.loc['outside', 'standard_error'] < 0.03
    np.savetxt(path, np.column_stack([np.append(steps[:1000], steps[:1000]), inside, outside]))
    with pytest.raises(ValueError, match='do not increase'):
        read_hydration_file(path, 2.0)


# ABF

def test_abf_returns_the_known_potential():
    result = read_abf(DATA / 'full.czar.pmf', DATA / 'full.zcount', membrane=(45, 55), energy_zero=(-32, -22))
    x = result.table['coordinate']
    assert x.iloc[0] == 15 - 50
    middle = (x > -34) & (x < 34)
    np.testing.assert_allclose(result.table['pmf'][middle], known_potential(x[middle] + 50), atol=0.65)
    summary = result.summary()
    assert summary['crossing_barrier_known']
    assert summary['barrier_to_larger'] == pytest.approx(4.5, abs=0.6)
    assert summary['barrier_to_larger_at'] == pytest.approx(0, abs=1.5)
    assert summary['barrier_to_larger_from'] == pytest.approx(-12, abs=1.5)
    assert summary['barrier_to_smaller'] == pytest.approx(3.0, abs=0.7)


def test_abf_that_did_not_cross_the_membrane():
    result = read_abf(DATA / 'part.czar.pmf', DATA / 'part.zcount', membrane=(40, 60))
    summary = result.summary()
    assert not summary['crossing_barrier_known']
    assert summary['sampled_to'] == pytest.approx(45.0 - 50)
    assert summary['membrane_sampled_percent'] == pytest.approx(25)
    assert 'NOT KNOWN' in str(result)
    result.plot()
    assert 'not known' in plt.gcf().axes[0].get_title()
    plt.close('all')


def test_wall_is_not_a_barrier():
    # The wall of this run starts at 43 Å: 0.5 * 2.5 kcal/mol * ((z - 43) / 0.5 Å) ** 2, so 20 kcal/mol at 45 Å
    with_wall = read_abf(DATA / 'part.czar.pmf', DATA / 'part.zcount', origin=None).summary()
    assert with_wall['barrier_to_larger'] == pytest.approx(20, abs=1.5)
    assert with_wall['barrier_to_larger_at_edge']
    result = read_abf(DATA / 'part.czar.pmf', DATA / 'part.zcount', origin=None, valid_range=(15, 43))
    x = result.main_region()['coordinate']
    assert x.iloc[0] == 15 and x.iloc[-1] == 43
    expected = known_potential(43) - known_potential(38)
    assert result.summary()['barrier_to_larger'] == pytest.approx(expected, abs=0.4)


def test_count_file_of_the_wrong_variable():
    with pytest.warns(UserWarning, match='belongs to the .zcount file'):
        wrong = read_abf(DATA / 'part.czar.pmf', DATA / 'part.count', origin=None)
    # It claims a region that the ion never reached
    assert wrong.summary()['sampled_to'] > 50
    with pytest.warns(UserWarning, match='extended ABF run'):
        read_abf(DATA / 'part.pmf', DATA / 'part.count', origin=None)


def write_grid(path, values, start, width):
    path.write_text(f'# 1\n# {start} {width} {len(values)} 0\n\n'
                    + ''.join(f'  {start + width * i:.6f}  {value}\n' for i, value in enumerate(values)))
    return path


def test_separate_regions_and_bad_files(tmp_path):
    pmf = write_grid(tmp_path / 'a.pmf', np.arange(21.0), 0, 1)
    counts = np.full(20, 1000)
    counts[8:10] = 10
    count = write_grid(tmp_path / 'a.count', counts, 0.5, 1)
    with pytest.warns(UserWarning, match='2 separate regions'):
        result = read_abf(pmf, count, origin=None)
    assert result.table['region'].tolist() == [1] * 9 + [0] + [2] * 11
    assert result.main_region()['coordinate'].tolist() == list(range(10, 21))
    with pytest.raises(ValueError, match='same bins'):
        read_abf(pmf, write_grid(tmp_path / 'b.count', counts, 0.0, 1), origin=None)
    with pytest.raises(ValueError, match='No bin has'):
        read_abf(pmf, count, origin=None, min_samples=5000)
    with pytest.raises(ValueError, match='needs the membrane'):
        read_abf(pmf, count)
    limits = tmp_path / 'cof_boundaries.dat'
    np.savetxt(limits, [[0, 4.0, 10.0], [1000, 6.0, 12.0]])
    counts[:] = 1000
    result = read_abf(pmf, write_grid(count, counts, 0.5, 1), membrane=limits)
    assert result.table['coordinate'].iloc[0] == -8 and result.membrane == (-3, 3)


def test_barrier_depends_on_the_direction():
    x = np.arange(5.0)
    # Downhill first: maximum minus minimum is 5, but the climb to larger x is only 1
    assert largest_climb(x, np.array([5.0, 2.0, 0.0, 1.0, 0.5])) == (1.0, 2.0, 3.0)
    assert largest_climb(x, x) == (4.0, 0.0, 4.0)
    assert largest_climb(x, -x)[0] == 0


def test_warns_about_biased_trajectory(tmp_path, recwarn):
    warn_if_biased([str(tmp_path / 'a.dcd')])
    assert len(recwarn) == 0
    (tmp_path / 'abf_output.czar.pmf').write_text('')
    with pytest.warns(UserWarning, match='biased run'):
        warn_if_biased([str(tmp_path / 'a.dcd')])
