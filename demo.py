"""Generate media/: particle filter global-localization GIF and an accuracy plot.

Run:  python demo.py
"""
from __future__ import annotations

import io

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from localization import EKF, ParticleFilter, World, simulate
from localization.simulate import dead_reckoning


def fig_to_array(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=75)
    buf.seek(0)
    return imageio.imread(buf)


def run_all(world, data):
    pf = ParticleFilter(world, n=2000, seed=0)            # global: no initial guess
    ekf = EKF(world, data.truth[0])                       # EKF needs a starting guess
    pf_est, ekf_est = [], []
    snaps = [(-1, pf.p.copy(), np.zeros((0, 2)), [])]   # t = -1: before any measurement
    for t, (u, (z, ids)) in enumerate(zip(data.controls, data.measurements)):
        pf.step(u, data.dt, z, ids)
        ekf.step(u, data.dt, z, ids)
        pf_est.append(pf.estimate()); ekf_est.append(ekf.estimate())
        if t < 12 or t % 6 == 0:
            snaps.append((t, pf.p[:, :].copy(), z, ids))
    return np.array(pf_est), np.array(ekf_est), snaps


def make_gif(world, data, pf_est, snaps, path="media/particle_filter.gif"):
    frames = []
    lm = world.landmarks
    for t, particles, z, ids in snaps:
        fig, ax = plt.subplots(figsize=(5.6, 5.2))
        ax.scatter(particles[:, 0], particles[:, 1], s=2, c="tab:blue", alpha=0.4, label="particles")
        x = data.truth[t + 1]
        if t < 0:
            pf_est_t = pf_est[:0]
        else:
            pf_est_t = pf_est[: t + 1]
        for i in ids:  # draw a ray to each landmark the robot can see
            ax.plot([x[0], lm[i, 0]], [x[1], lm[i, 1]], c="gold", lw=1)
        ax.plot(data.truth[: t + 2, 0], data.truth[: t + 2, 1], "k-", lw=1.5, label="true path")
        ax.plot(pf_est_t[:, 0], pf_est_t[:, 1], "r--", lw=1.5, label="PF estimate")
        ax.scatter(lm[:, 0], lm[:, 1], marker="^", s=90, c="tab:green", label="landmarks")
        ax.set_xlim(0, world.size[0]); ax.set_ylim(0, world.size[1]); ax.set_aspect("equal")
        ax.set_title("Start: robot could be anywhere" if t < 0 else
                     f"Particle filter, global localization (t = {(t + 1) * data.dt:.1f} s)")
        ax.legend(loc="upper right", fontsize=7)
        frames.append(fig_to_array(fig)); plt.close(fig)
    # Linger on the first frames so you can see the uniform cloud collapse.
    durations = [1.5] + [0.5] * 12 + [0.1] * (len(frames) - 14) + [2.0]
    imageio.mimsave(path, frames, duration=durations, loop=0)
    print("wrote", path)


def make_plot(world, data, pf_est, ekf_est, path="media/accuracy.png"):
    dr = dead_reckoning(data)
    truth = data.truth
    t = np.arange(1, len(truth)) * data.dt
    err = lambda est: np.hypot(*(est[:, :2] - truth[1:, :2]).T)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    a1.plot(truth[:, 0], truth[:, 1], "k-", lw=2, label="truth")
    a1.plot(dr[:, 0], dr[:, 1], c="gray", ls=":", lw=2, label="odometry only")
    a1.plot(ekf_est[:, 0], ekf_est[:, 1], c="tab:orange", lw=1, label="EKF")
    a1.plot(pf_est[:, 0], pf_est[:, 1], c="tab:red", ls="--", lw=1, label="particle filter")
    a1.scatter(world.landmarks[:, 0], world.landmarks[:, 1], marker="^", s=80, c="tab:green")
    a1.set_aspect("equal"); a1.legend(fontsize=8); a1.set_title("Trajectories")
    a2.plot(t, err(dr[1:]), c="gray", ls=":", label="odometry only")
    a2.plot(t, err(ekf_est), c="tab:orange", label="EKF (given start pose)")
    a2.plot(t, err(pf_est), c="tab:red", label="PF (no start pose)")
    a2.set_xlabel("time (s)"); a2.set_ylabel("position error (m)"); a2.set_yscale("log")
    a2.legend(fontsize=8); a2.set_title("Position error")
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)
    print("wrote", path)
    for name, est in [("odometry", dr[1:]), ("EKF", ekf_est), ("PF", pf_est)]:
        e = err(est)
        print(f"{name:9s} RMSE {np.sqrt(np.mean(e ** 2)):.3f} m   final {e[-1]:.3f} m")


if __name__ == "__main__":
    world = World()
    data = simulate(world)
    pf_est, ekf_est, snaps = run_all(world, data)
    make_gif(world, data, pf_est, snaps)
    make_plot(world, data, pf_est, ekf_est)
