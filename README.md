# robot-localization

A robot's wheels slip, so after a while it doesn't really know where it is. This is like dropping someone in a room blindfolded and letting them peek at a few landmarks until they figure out where they're standing.

**Technical side:** A simulated robot drives around a room with noisy wheel odometry and a sensor that measures distance and angle to some landmarks. I wrote a particle filter and an EKF to estimate where it is.

![particle filter](media/particle_filter.gif)

The particle filter starts with 2000 random guesses spread over the whole room (it doesn't know where the robot starts) and they collapse onto the right spot after a few measurements.

## Results (45 second run)

| method | needs start pose? | position RMSE | final error |
|---|---|---|---|
| odometry only | yes | 1.71 m | 4.12 m |
| EKF | yes | 0.055 m | 0.045 m |
| particle filter | no | 0.088 m | 0.124 m |

![accuracy](media/accuracy.png)

The simulated robot's turning has a small hidden bias (like one wheel being slightly bigger), so odometry alone keeps drifting. The EKF is more accurate when you give it the start pose. The particle filter is a bit worse but works without one.

## Files

- `localization/models.py`: motion model, sensor model, angle wrapping
- `localization/particle_filter.py`: predict, weight, resample
- `localization/ekf.py`: EKF with Jacobians
- `localization/simulate.py`: makes the ground truth, odometry and measurements
- `demo.py`: makes the plots

## Running it

```
pip install -r requirements.txt
python -m pytest
python demo.py
```

## Things I ran into

- With some random seeds the particle filter locked onto the wrong position for 20+ seconds. This is called sample impoverishment (all the particles become copies of a few bad ones). Adding a small random jitter after resampling fixed it for every seed I tried, and there's a test for it.
- I compute the weights in log space because multiplying a lot of small probabilities rounds to zero.
- The heading estimate has to use a circular mean, otherwise the average of 179° and -179° comes out as 0°.
- I only resample when the effective number of particles drops below half.

Next I'd like to try EKF-SLAM (estimating the landmark positions too).
