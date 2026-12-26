"""AMS trajectories, written here with PLAMS with the sections and units of ams.rkf.

PLAMS can only save binary files if AMS is installed, so the data stays in memory.
"""
import numpy as np
import pytest

from ams import convert_ams_trajectory
from trajectory import Trajectory

plams = pytest.importorskip('scm.plams', reason='needs pip install plams')

ROTATED_CELL = np.array([[0.0, 12.0, 0.0], [-9.0, 5.0, 1.0], [2.0, 0.0, 15.0]])


def write_rkf(monkeypatch, cells, step_fs=50.0, uneven=False):
    random = np.random.default_rng(0)
    frames = [random.random((5, 3)) @ ROTATED_CELL * 2 for _ in cells]
    file = plams.KFFile('memory.rkf', autosave=False)
    rkf = plams.RKFTrajectoryFile(None, mode='wb', fileobject=file, ntap=5)
    rkf.set_elements(['C', 'N', 'O', 'H', 'Cl'])
    rkf.store_mddata()
    rkf.timestep = step_fs
    for i, (coords, cell) in enumerate(zip(frames, cells)):
        time = i * step_fs + (10 if uneven and i == len(cells) - 1 else 0)
        rkf.write_next(coords=coords, cell=cell, mddata={'Step': i, 'Time': time})
    file.write('Molecule', 'AtomSymbols', 'C.pore N O H Cl')  # one string, as in the binary file
    monkeypatch.setattr('scm.plams.tools.kftools.KFFile', lambda path: file)
    return frames


def test_ams_trajectory(tmp_path, monkeypatch):
    cells = [ROTATED_CELL * (1 + 0.0005 * i) for i in range(130)]  # more than one block of 100 times
    frames = write_rkf(monkeypatch, cells)
    frame_time = convert_ams_trajectory(tmp_path / 'ams.rkf', tmp_path / 'a.xyz')
    assert frame_time == pytest.approx(0.05)
    trajectory = Trajectory(str(tmp_path / 'a.xyz'))
    assert trajectory.num_frames == 130
    assert list(trajectory.universe.atoms.names) == ['C', 'N', 'O', 'H', 'Cl']
    for (ts, cell), coords, expected in zip(trajectory.frames(), frames, cells):
        np.testing.assert_allclose(np.dot(ts.positions, np.linalg.inv(cell)), np.dot(coords, np.linalg.inv(expected)),
                                   atol=1e-5)
        np.testing.assert_allclose(cell @ cell.T, expected @ expected.T, rtol=1e-5, atol=1e-4)


def test_ams_problems(tmp_path, monkeypatch):
    write_rkf(monkeypatch, [ROTATED_CELL] * 5, uneven=True)
    with pytest.warns(UserWarning, match='time between frames changes'):
        assert np.isnan(convert_ams_trajectory(tmp_path / 'uneven.rkf', tmp_path / 'a.xyz'))
    write_rkf(monkeypatch, [ROTATED_CELL[:2]] * 3)
    with pytest.raises(ValueError, match='has 2 lattice vectors'):
        convert_ams_trajectory(tmp_path / 'slab.rkf', tmp_path / 'a.xyz')
