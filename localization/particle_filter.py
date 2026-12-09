"""Monte Carlo Localization (particle filter).

Each particle is one guess of the robot's pose [x, y, theta]. Each step:
  1. predict:  move every particle with the motion model plus random noise
  2. update:   weight each particle by how well it explains the measurements
  3. resample: copy good particles, drop bad ones (only when weights degenerate)

Because the belief is a set of samples instead of a single Gaussian, a
particle filter can represent "I could be in any of these places" and can
localize from scratch (global localization). An EKF can't.
"""
from __future__ import annotations

import numpy as np

from .models import World, motion_model, wrap_angle


class ParticleFilter:
    def __init__(self, world: World, n: int = 1000, init_pose=None, init_std=None, seed=0,
                 roughening=(0.05, 0.05, 0.02)):
        self.world = world
        self.roughening = np.asarray(roughening)
        self.n = n
        self.rng = np.random.default_rng(seed)
        if init_pose is None:
            # Global localization: we have no idea where we are -> spread uniformly.
            w, h = world.size
            self.p = np.column_stack([
                self.rng.uniform(0, w, n),
                self.rng.uniform(0, h, n),
                self.rng.uniform(-np.pi, np.pi, n)])
        else:
            std = np.asarray(init_std if init_std is not None else [0.3, 0.3, 0.1])
            self.p = np.asarray(init_pose) + self.rng.normal(0, 1, (n, 3)) * std
        self.wts = np.full(n, 1.0 / n)

    def predict(self, u, dt):
        noisy_u = np.column_stack([
            u[0] + self.rng.normal(0, self.world.v_std, self.n),
            u[1] + self.rng.normal(0, self.world.w_std, self.n)])
        self.p = motion_model(self.p, noisy_u, dt)

    def update(self, z, ids):
        """z: (k, 2) measured [range, bearing]; ids: (k,) which landmark each one is."""
        if len(ids) == 0:
            return
        lm = self.world.landmarks[ids]                          # (k, 2)
        d = lm[None, :, :] - self.p[:, None, :2]                # (N, k, 2)
        exp_r = np.hypot(d[..., 0], d[..., 1])                  # (N, k)
        exp_b = wrap_angle(np.arctan2(d[..., 1], d[..., 0]) - self.p[:, 2:3])
        err_r = (z[:, 0] - exp_r) / self.world.range_std
        err_b = wrap_angle(z[:, 1] - exp_b) / self.world.bearing_std
        # Work in log space: multiplying many small likelihoods underflows to 0.
        log_l = -0.5 * np.sum(err_r ** 2 + err_b ** 2, axis=1)
        log_w = np.log(self.wts + 1e-300) + log_l
        log_w -= log_w.max()
        w = np.exp(log_w)
        self.wts = w / w.sum()

    def effective_n(self) -> float:
        """N_eff = 1 / sum(w^2). Equals N when weights are equal, ~1 when one particle dominates."""
        return 1.0 / np.sum(self.wts ** 2)

    def resample(self):
        """Low-variance (systematic) resampling: one random number, N evenly spaced pointers."""
        positions = (self.rng.random() + np.arange(self.n)) / self.n
        idx = np.searchsorted(np.cumsum(self.wts), positions)
        idx = np.minimum(idx, self.n - 1)
        self.p = self.p[idx]
        # Roughening: resampling creates many identical copies. Jittering them a
        # little keeps diversity, so the filter can still move away from a wrong
        # guess instead of collapsing onto it ("sample impoverishment").
        self.p = self.p + self.rng.normal(0, 1, self.p.shape) * self.roughening
        self.p[:, 2] = wrap_angle(self.p[:, 2])
        self.wts = np.full(self.n, 1.0 / self.n)

    def step(self, u, dt, z, ids, resample_threshold=0.5):
        self.predict(u, dt)
        self.update(z, ids)
        if self.effective_n() < resample_threshold * self.n:
            self.resample()

    def estimate(self):
        """Weighted mean pose. Heading uses a circular mean (average sin and cos)."""
        x, y = np.average(self.p[:, :2], axis=0, weights=self.wts)
        th = np.arctan2(np.average(np.sin(self.p[:, 2]), weights=self.wts),
                        np.average(np.cos(self.p[:, 2]), weights=self.wts))
        return np.array([x, y, th])
