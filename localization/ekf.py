"""Extended Kalman Filter localization with known landmark correspondences.

The EKF keeps a single Gaussian belief: mean mu (3,) and covariance P (3x3).
Because the motion and sensor models are nonlinear, it linearises them with
Jacobians around the current mean at every step.
"""
from __future__ import annotations

import numpy as np

from .models import World, motion_model, wrap_angle


class EKF:
    def __init__(self, world: World, init_pose, init_cov=None):
        self.world = world
        self.mu = np.asarray(init_pose, dtype=float)
        self.P = np.diag([0.3, 0.3, 0.1]) ** 2 if init_cov is None else np.asarray(init_cov)

    def predict(self, u, dt):
        v, w = u
        th = self.mu[2]
        # G = d f / d state  (how errors in the state propagate)
        G = np.array([[1, 0, -v * np.sin(th) * dt],
                      [0, 1,  v * np.cos(th) * dt],
                      [0, 0, 1]])
        # V = d f / d control  (how control noise maps into the state)
        V = np.array([[np.cos(th) * dt, 0],
                      [np.sin(th) * dt, 0],
                      [0, dt]])
        M = np.diag([self.world.v_std ** 2, self.world.w_std ** 2])
        self.mu = motion_model(self.mu, u, dt)
        self.P = G @ self.P @ G.T + V @ M @ V.T

    def update(self, z, ids):
        Q = np.diag([self.world.range_std ** 2, self.world.bearing_std ** 2])
        for zi, i in zip(z, ids):  # one landmark at a time (sequential update)
            dx, dy = self.world.landmarks[i] - self.mu[:2]
            q = dx * dx + dy * dy
            r = np.sqrt(q)
            z_hat = np.array([r, wrap_angle(np.arctan2(dy, dx) - self.mu[2])])
            # H = d h / d state  (Jacobian of [range, bearing] w.r.t. [x, y, theta])
            H = np.array([[-dx / r, -dy / r, 0],
                          [dy / q, -dx / q, -1]])
            S = H @ self.P @ H.T + Q                 # innovation covariance
            K = self.P @ H.T @ np.linalg.inv(S)      # Kalman gain
            innov = zi - z_hat
            innov[1] = wrap_angle(innov[1])          # never forget to wrap angles!
            self.mu = self.mu + K @ innov
            self.mu[2] = wrap_angle(self.mu[2])
            # Joseph form: numerically safer, keeps P symmetric positive-definite.
            I_KH = np.eye(3) - K @ H
            self.P = I_KH @ self.P @ I_KH.T + K @ Q @ K.T

    def step(self, u, dt, z, ids):
        self.predict(u, dt)
        self.update(z, ids)

    def estimate(self):
        return self.mu.copy()
