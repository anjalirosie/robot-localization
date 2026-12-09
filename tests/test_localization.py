import numpy as np
import pytest

from localization import EKF, ParticleFilter, World, observe, simulate, wrap_angle
from localization.simulate import dead_reckoning


@pytest.fixture(scope="module")
def data():
    return simulate(World(), steps=300, seed=3)


def run(f, data):
    est = []
    for u, (z, ids) in zip(data.controls, data.measurements):
        f.step(u, data.dt, z, ids)
        est.append(f.estimate())
    est = np.array(est)
    return np.hypot(*(est[:, :2] - data.truth[1:, :2]).T)


def test_wrap_angle():
    assert wrap_angle(3 * np.pi / 2) == pytest.approx(-np.pi / 2)
    assert wrap_angle(-3 * np.pi / 2) == pytest.approx(np.pi / 2)


def test_observe_range_and_bearing():
    lm = np.array([[3.0, 4.0]])
    z = observe(np.array([0.0, 0.0, np.pi / 2]), lm)
    assert z[0, 0] == pytest.approx(5.0)
    assert z[0, 1] == pytest.approx(np.arctan2(4, 3) - np.pi / 2)


def test_odometry_alone_drifts(data):
    dr = dead_reckoning(data)
    assert np.hypot(*(dr[-1, :2] - data.truth[-1, :2])) > 1.0


def test_ekf_tracks_with_known_start(data):
    e = run(EKF(World(), data.truth[0]), data)
    assert np.sqrt(np.mean(e ** 2)) < 0.2


def test_pf_tracks_with_known_start(data):
    e = run(ParticleFilter(World(), n=500, init_pose=data.truth[0], seed=1), data)
    assert np.sqrt(np.mean(e ** 2)) < 0.2


def test_pf_global_localization_converges(data):
    e = run(ParticleFilter(World(), n=2000, seed=1), data)
    assert e[0] > 0.2                    # starts genuinely lost
    assert np.max(e[-100:]) < 0.3        # ends well localized


def test_resampling_keeps_particle_count_and_resets_weights():
    pf = ParticleFilter(World(), n=100, seed=0, roughening=(0, 0, 0))
    pf.wts = np.zeros(100); pf.wts[7] = 1.0
    assert pf.effective_n() == pytest.approx(1.0)
    pf.resample()
    assert pf.p.shape == (100, 3)
    assert np.allclose(pf.p, pf.p[0])    # all copies of the only good particle
    assert np.allclose(pf.wts, 1 / 100)


def test_circular_mean_heading():
    pf = ParticleFilter(World(), n=2, init_pose=[0, 0, 0], init_std=[0, 0, 0])
    pf.p[:, 2] = [np.pi - 0.1, -np.pi + 0.1]   # both near 180 degrees
    assert abs(abs(pf.estimate()[2]) - np.pi) < 1e-6   # naive mean would give 0


def test_pf_global_localization_robust_across_seeds(data):
    # Without roughening, some seeds lock onto a wrong pose for a long time.
    for seed in range(4):
        e = run(ParticleFilter(World(), n=2000, seed=seed), data)
        assert np.max(e[-100:]) < 0.3
