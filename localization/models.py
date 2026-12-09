"""Robot motion and sensor models shared by the simulator and both filters.

State: x = [x, y, theta]   (metres, metres, radians)
Control: u = [v, w]        (forward speed m/s, turn rate rad/s)
Measurement of landmark i: z = [range, bearing] relative to the robot.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def wrap_angle(a):
    """Wrap angle(s) to [-pi, pi). Needed whenever we subtract headings."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


@dataclass
class World:
    landmarks: np.ndarray = field(default_factory=lambda: np.array(
        [[2.0, 2.0], [8.0, 1.0], [14.0, 3.0], [15.0, 11.0],
         [9.0, 14.0], [3.0, 12.0], [8.0, 7.5]]))
    size: tuple = (16.0, 15.0)        # width, height in metres
    max_range: float = 6.0            # sensor only sees landmarks closer than this
    range_std: float = 0.3            # measurement noise
    bearing_std: float = np.deg2rad(5)
    v_std: float = 0.1                # odometry noise on v (m/s)
    w_std: float = np.deg2rad(5)      # odometry noise on w (rad/s)


def motion_model(state, u, dt):
    """Unicycle model. Works on one state (3,) or many particles (N, 3)."""
    s = np.array(state, dtype=float)
    v, w = np.asarray(u, dtype=float).T if np.ndim(u) == 2 else u
    th = s[..., 2]
    s[..., 0] += v * np.cos(th) * dt
    s[..., 1] += v * np.sin(th) * dt
    s[..., 2] = wrap_angle(th + w * dt)
    return s


def observe(state, landmarks):
    """Expected [range, bearing] to every landmark from `state`. Shape (L, 2)."""
    d = landmarks - state[:2]
    rng = np.hypot(d[:, 0], d[:, 1])
    bearing = wrap_angle(np.arctan2(d[:, 1], d[:, 0]) - state[2])
    return np.column_stack([rng, bearing])
