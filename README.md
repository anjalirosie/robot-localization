# Robot Localization: Particle Filter vs Extended Kalman Filter

A simulated robot drives around a room using only noisy wheel odometry and a noisy
range-and-bearing sensor that can see landmarks. This repo answers the question
*"where am I?"* with two classic probabilistic filters. Both are implemented from
scratch in numpy.

![Particle filter global localization](media/particle_filter.gif)

*The particle filter starts with no idea where the robot is: 2,000 guesses spread
across the whole room. Within a few sensor readings it collapses onto the true pose.*

![Accuracy comparison](media/accuracy.png)

## Results (45 s run, 450 steps)

| Method | Needs start pose? | Position RMSE | Final error |
|---|---|---|---|
| Odometry only (dead reckoning) | yes | 1.71 m | 4.12 m |
| Extended Kalman Filter | **yes** | 0.055 m | 0.045 m |
| Particle filter (2,000 particles) | **no** | 0.088 m | 0.124 m |

Odometry drifts without bound because of a small wheel bias. Both filters stay within
about 10 cm. The EKF is slightly more accurate and much cheaper when it knows where it
started. The particle filter can localize from nothing, which an EKF can't do.

## What's inside

| File | What it does |
|---|---|
| `localization/models.py` | Unicycle motion model, range-bearing sensor model, angle wrapping |
| `localization/particle_filter.py` | Monte Carlo Localization: predict, weight, systematic resampling, roughening |
| `localization/ekf.py` | EKF with analytic Jacobians and Joseph-form covariance update |
| `localization/simulate.py` | Ground-truth simulator with wheel bias, noisy odometry and limited sensor range |
| `demo.py` | Regenerates `media/` and prints the results table |
| `tests/` | 9 tests: models, drift, tracking accuracy, global localization over several seeds, resampling |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
python demo.py
```

## Design choices

- **Same models for simulator and filters.** The filters don't get the true
  controls: the "real" robot has a hidden 8% turn-rate bias plus noise. That's what
  makes dead reckoning drift and gives the filters something real to correct.
- **Fully vectorised particle filter.** Prediction and weighting run on all N particles
  at once with numpy broadcasting (`(N, k, 2)` arrays), so 2,000 particles run faster
  than real time in pure Python.
- **Log-space weights.** Multiplying many small Gaussian likelihoods underflows to zero.
  Summing log-likelihoods and subtracting the max before `exp` avoids that.
- **Resample only when needed.** Resampling happens when the effective sample size
  `1/Σw²` drops below N/2. Resampling every step throws away information and loses diversity.
- **Systematic (low-variance) resampling.** One random number and N evenly spaced
  pointers. That's O(N), with less randomness than drawing N independent samples.
- **Roughening.** Without it, some random seeds locked onto a wrong pose for
  20 seconds or more (sample impoverishment). A small jitter after resampling fixed every
  seed I tested, at the cost of slightly higher steady-state error. A test covers this.
- **Circular mean for heading.** The average of +179° and −179° is 180°, not 0°.
- **EKF uses the Joseph-form update** `(I−KH)P(I−KH)ᵀ + KRKᵀ`, which keeps the
  covariance symmetric and positive-definite despite rounding errors.
- **Known data association.** Each measurement says which landmark it came from. Real
  systems have to work that out, which is a separate and interesting problem.

## Limitations and next steps

- Landmarks are known, so this is localization, not SLAM. The natural next step is
  EKF-SLAM or FastSLAM, which estimate the landmark positions too.
- Data association: unknown landmark IDs matched with nearest-neighbour or a
  Mahalanobis gate.
- Adaptive particle count (KLD sampling) to use fewer particles once localized.
- Run on a real dataset, such as the UTIAS Multi-Robot Cooperative Localization dataset.

## License

MIT
