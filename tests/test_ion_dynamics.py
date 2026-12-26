"""Known answers for diffusion, residence, hopping and trapping."""
import matplotlib.pyplot as plt
import MDAnalysis as mda
import numpy as np
import pytest
from ase.geometry import cell_to_cellpar
from MDAnalysis.analysis.msd import EinsteinMSD

from ion_dynamics import IonDynamics, mean_square_displacement
from test_toolkit import CELL
from utils import apply_periodic_boundaries

C_AXIS = CELL[2] / np.linalg.norm(CELL[2])
ACROSS = np.linalg.svd(C_AXIS[None])[2][1:]


def make(path, ions, framework, framework_names, dt=1.0, drift=None, cell=CELL, **options):
    """Write a wrapped trajectory. ions: frames x ions x 3, framework: atoms x 3."""
    num_frames, num_ions = ions.shape[:2]
    positions = np.concatenate([np.broadcast_to(framework, (num_frames, *np.shape(framework))), ions], axis=1)
    if drift is not None:
        positions = positions + drift[:, None]
    names = list(framework_names) + ['CL'] * num_ions
    universe = mda.Universe.empty(len(names), n_residues=1, atom_resindex=[0] * len(names), trajectory=True)
    universe.add_TopologyAttr('name', names)
    universe.add_TopologyAttr('resname', ['LIG'])
    universe.dimensions = cell_to_cellpar(cell)
    trajectory, topology = str(path / 'a.dcd'), str(path / 'a.pdb')
    with mda.Writer(trajectory, len(names)) as writer:
        for frame in positions:
            universe.atoms.positions = apply_periodic_boundaries(frame, cell)
            writer.write(universe.atoms)
    universe.atoms.write(topology)
    return IonDynamics(trajectory, 'Cl', dt, topology, **options)


def walk(num_frames, num_ions, along, plane, seed=0):
    """Random steps with different sizes along the pore and in the plane."""
    random = np.random.default_rng(seed)
    steps = (random.normal(0, along, (num_frames, num_ions, 1)) * C_AXIS
             + random.normal(0, plane, (num_frames, num_ions, 2)) @ ACROSS)
    return np.cumsum(steps, axis=0)


def held(num_frames, center, size, seed=0):
    """An ion that vibrates around a point."""
    return center + np.random.default_rng(seed).normal(0, size, (num_frames, 1, 3))


FRAMEWORK = np.array([[2.0, 2, 2], [20, 10, 5], [30, 30, 8]])


# Diffusion

def test_msd_matches_definition_and_mdanalysis():
    positions = np.cumsum(np.random.default_rng(0).normal(size=(60, 4, 3)), axis=0)
    direct = np.array([np.mean(np.sum((positions[lag:] - positions[:60 - lag]) ** 2, axis=2), axis=0)
                       for lag in range(60)])
    np.testing.assert_allclose(mean_square_displacement(positions), direct, atol=1e-9)
    universe = mda.Universe.empty(4, trajectory=True)
    universe.load_new(positions.astype(np.float32))
    reference = EinsteinMSD(universe, msd_type='xyz', fft=False).run()
    np.testing.assert_allclose(mean_square_displacement(positions).mean(axis=1), reference.results.timeseries, atol=1e-3)


def test_diffusion_of_a_random_walk(tmp_path):
    # D = step² / (2 dt) in each direction. The whole system also drifts through the cell.
    drift = np.linspace(0, 60, 2000)[:, None] * np.array([0.3, 0.2, 0.9])
    dynamics = make(tmp_path, walk(2000, 60, 0.5, 0.2), FRAMEWORK, 'NCC', dt=2.0, drift=drift)
    result = dynamics.calculate_diffusion(fit_start_ps=20, fit_end_ps=400)
    expected = {'along': 0.5 ** 2 / 4 * 1e-4, 'plane': 0.2 ** 2 / 4 * 1e-4}
    expected['total'] = (expected['along'] + 2 * expected['plane']) / 3
    for direction, value in expected.items():
        row = result.loc[direction]
        assert abs(row['D_cm2_per_s'] - value) < 3.5 * row['standard_error']
        assert row['standard_error'] < 0.12 * value
        assert row['exponent'] == pytest.approx(1, abs=0.1)


def test_diffusion_warns_when_it_has_no_meaning(tmp_path):
    ions = np.concatenate([held(500, [10, 10, 5], 0.3, seed) for seed in range(5)], axis=1)
    dynamics = make(tmp_path, ions, FRAMEWORK, 'NCC')
    with pytest.warns(UserWarning) as warned:
        dynamics.calculate_diffusion()
    messages = ' '.join(str(warning.message) for warning in warned)
    assert 'along: the exponent is 0.' in messages.replace('-0.', '0.') and 'less than a typical hop' in messages


# Residence and hopping

def two_sites(stays, num_ions=1):
    """Ions that jump between two N sites after the given numbers of frames."""
    sites = np.array([[10.0, 10, 3], [10, 10, 6.6]])
    order = np.concatenate([np.full(length, number % 2) for number, length in enumerate(stays)])
    return sites, np.repeat((sites[order] + [1.0, 0, 0])[:, None], num_ions, axis=1)


def test_residence_time_of_random_departures(tmp_path):
    probability = 0.02  # chance to leave in each frame, so the mean stay is 50 frames
    random = np.random.default_rng(1)
    ions = []
    for _ in range(20):
        sites, path = two_sites(random.geometric(probability, 200))
        ions.append(path[:3000])
    dynamics = make(tmp_path, np.concatenate(ions, axis=1), sites, 'NN', dt=0.5)
    result = dynamics.calculate_residence(cutoff=2.0, tolerance_ps=0)
    assert abs(result['residence_time_ps'] - 25) < 3 * result['standard_error_ps']
    assert result['bound_fraction'] == 1
    np.testing.assert_allclose(result['survival'][:60], (1 - probability) ** np.arange(60), atol=0.04)
    hops = dynamics.find_hops(cutoff=2.0)
    assert len(hops) == result['num_departures']
    np.testing.assert_allclose(hops['distance'], 3.6, atol=1e-4)


def test_short_absence_is_not_a_departure(tmp_path):
    sites, ions = two_sites([100, 100])
    ions[20:22] += [3.0, 0, 0]  # 2 frames away
    ions[50:60] += [3.0, 0, 0]  # 10 frames away
    dynamics = make(tmp_path, ions, sites, 'NN')
    with pytest.warns(UserWarning, match='departures'):
        assert dynamics.calculate_residence(2.0, tolerance_ps=2.0)['num_departures'] == 2
        assert dynamics.calculate_residence(2.0, tolerance_ps=10.0)['num_departures'] == 1
        assert dynamics.calculate_residence(2.0, tolerance_ps=0)['num_departures'] == 3
        result = dynamics.calculate_residence(2.0, tolerance_ps=2.0)
    assert result['bound_fraction'] == pytest.approx(188 / 200)
    assert result['residence_time_ps'] == pytest.approx(190 / 2)
    assert len(dynamics.find_hops(2.0)) == 1  # it came back both times


def test_hop_to_the_same_atom_in_the_next_cell(tmp_path):
    sites = np.array([[10.0, 10, 3]])
    # Wait, move by one whole cell in steps, wait, and move back
    cells_moved = np.concatenate([np.zeros(50), np.linspace(0.2, 0.8, 4), np.ones(50), np.linspace(0.8, 0.2, 4), np.zeros(50)])
    path = sites + 0.5 + cells_moved[:, None, None] * CELL[2]
    dynamics = make(tmp_path, path, np.concatenate([sites, FRAMEWORK]), 'NCCC')
    hops = dynamics.find_hops(cutoff=2.0)
    assert list(zip(hops['from_site'], hops['to_site'])) == [(1, 1), (1, 1)]
    np.testing.assert_allclose(hops['distance'], np.linalg.norm(CELL[2]), atol=1e-4)
    np.testing.assert_allclose(hops['along'], [np.linalg.norm(CELL[2]), -np.linalg.norm(CELL[2])], atol=1e-4)
    np.testing.assert_allclose(hops['plane'], 0, atol=0.01)
    assert dynamics.hop_rate(2.0) == pytest.approx(2 / (157 / 1000))


# Trapping

def test_trapped_slow_and_mobile_ions(tmp_path):
    trapped = held(2000, [2.5, 4.0, 3.0], 0.4, seed=1)          # near atom 1, an N
    elsewhere = held(2000, [21.0, 11.0, 7.0], 0.4, seed=2)      # near atom 2, not an N, and crossing the boundary
    slow = np.cumsum(np.random.default_rng(3).normal(0, 0.01, (2000, 1, 3)), axis=0) + [30, 15, 5]
    released = held(2000, [35.0, 25.0, 5.0], 0.4, seed=4)
    released[1200:] = released[1199] + walk(800, 1, 0.5, 0.5, seed=5)
    mobile = walk(2000, 1, 0.5, 0.5, seed=6)
    drift = np.linspace(0, 20, 2000)[:, None] * [0, 0, 1.0]
    dynamics = make(tmp_path, np.concatenate([trapped, elsewhere, slow, released, mobile], axis=1), FRAMEWORK, 'NOC',
                    drift=drift)
    table = dynamics.find_trapped_ions(groups={'N': [1], 'O': [2]}).set_index('ion')
    assert table['status'].to_dict() == {4: 'trapped', 5: 'trapped', 6: 'slow', 7: 'trapped'}  # 8 is mobile
    assert table['until_end'].to_dict() == {4: True, 5: True, 6: True, 7: False}
    assert table.loc[4, 'duration_ps'] == 2000
    assert table.loc[7, 'end_ps'] == pytest.approx(1200, abs=40)
    assert (table.loc[4, 'nearest_atom'], table.loc[4, 'nearest_name']) == (1, 'N')
    assert (table.loc[5, 'nearest_atom'], table.loc[5, 'nearest_name']) == (2, 'O')
    assert table.loc[5, 'distance_O'] < 3 < table.loc[5, 'distance_N']
    assert table.loc[4, 'rms_radius'] == pytest.approx(0.4 * 3 ** 0.5, rel=0.05)
    np.testing.assert_allclose(table.loc[4, ['a', 'b', 'c']].astype(float), [2.5, 4.0, 3.0] @ np.linalg.inv(CELL) % 1,
                               atol=0.01)


def test_free_ions_are_not_called_trapped(tmp_path):
    # Steps of all sizes, from hardly moving to leaving at once
    ions = np.concatenate([walk(1000, 15, step, step, seed=number)
                           for number, step in enumerate([0.02, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5])], axis=1)
    table = make(tmp_path, ions, FRAMEWORK, 'NCC').find_trapped_ions()
    assert len(table) > 0 and set(table['status']) == {'slow'}


# Input

def test_bad_input(tmp_path):
    dynamics = make(tmp_path, walk(50, 2, 0.1, 0.1), FRAMEWORK, 'NCC')
    files = (str(tmp_path / 'a.dcd'), str(tmp_path / 'a.pdb'))
    for options, message in [((files[0], 'CL', 0, files[1]), 'frame_time_ps'),
                             ((files[0], 'BR', 1, files[1]), 'No atoms named BR'),
                             ((files[0], [9], 1, files[1]), 'Atom index 9'),
                             ((files[0], 'CL', 1), 'no atom names')]:
        with pytest.raises(ValueError, match=message):
            IonDynamics(*options)
    with pytest.raises(ValueError, match='half the cell'):
        dynamics.find_hops(cutoff=6.0)
    with pytest.raises(ValueError, match='between 10 and 50 frames'):
        dynamics.find_trapped_ions(min_time_ps=100)
    with pytest.raises(ValueError, match='lag times'):
        dynamics.calculate_diffusion(10, 11)
    dynamics.plot_msd()
    plt.close('all')
