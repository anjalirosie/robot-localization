"""Simulate a robot driving a loop, producing ground truth, noisy odometry and measurements."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import World, motion_model, observe, wrap_angle


@dataclass
class SimData:
    truth: np.ndarray        # (T+1, 3) true poses
    controls: list           # T noisy odometry readings [v, w] that the filters see
    measurements: list       # T tuples (z (k,2), ids (k,))
    dt: float


def simulate(world: World | None = None, steps: int = 450, dt: float = 0.1, seed: int = 1):
    world = world or World()
    rng = np.random.default_rng(seed)
    x = np.array([8.0, 1.5, 0.0])
    truth, controls, meas = [x.copy()], [], []
    for t in range(steps):
        # Commanded path: drive a rounded loop around the map centre.
        v_cmd, w_cmd = 1.2, 0.2 + 0.08 * np.sin(t * dt * 0.7)
        # The real robot executes the command with error: random noise plus a
        # small systematic bias (e.g. one wheel slightly larger than the other).
        # The bias is what makes pure odometry drift further and further away.
        v_true = v_cmd + rng.normal(0, world.v_std)
        w_true = w_cmd * 1.08 + rng.normal(0, world.w_std)
        x = motion_model(x, (v_true, w_true), dt)
        truth.append(x.copy())
        # ...and the filters only get the commanded / odometry values.
        controls.append(np.array([v_cmd, w_cmd]))
        # Sensor: noisy range-bearing to landmarks within range.
        exp = observe(x, world.landmarks)
        visible = np.flatnonzero(exp[:, 0] < world.max_range)
        z = exp[visible] + rng.normal(0, 1, (len(visible), 2)) * [world.range_std, world.bearing_std]
        z[:, 1] = wrap_angle(z[:, 1])
        meas.append((z, visible))
    return SimData(np.array(truth), controls, meas, dt)


def dead_reckoning(data: SimData):
    """Integrate odometry only, no sensor corrections. Shows why we need a filter."""
    x = data.truth[0].copy()
    out = [x.copy()]
    for u in data.controls:
        x = motion_model(x, u, data.dt)
        out.append(x.copy())
    return np.array(out)
