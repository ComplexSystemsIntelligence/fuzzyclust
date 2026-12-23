> Trajectory of the Lorenz system (RK4, fixed step). State trajectory after the transient of discard steps. State-space reconstruction and prediction of a chaotic time series

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.make_lorenz.html

# fuzzyclust.timeseries.make_lorenz

fuzzyclust.timeseries.make_lorenz(*n_samples=5000*, *dt=0.01*, *sigma=10.0*, *rho=28.0*, *beta=2.6666666666666665*, *x0=(1.0,1.0,1.0)*, *discard=1000*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/timeseries/_data.html#make_lorenz)

Trajectory of the Lorenz system (RK4, fixed step).

$$
\dot x = \sigma(y-x),\quad \dot y = x(\rho-z)-y,\quad \dot z = xy-\beta z .
$$

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, 3)

State trajectory after the transient of `discard` steps.

Examples

```
>>> from fuzzyclust.timeseries import make_lorenz
>>> make_lorenz(n_samples=100).shape
(100, 3)

```

## Examples using `fuzzyclust.timeseries.make_lorenz`

!

[State-space reconstruction and prediction of a chaotic time series](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/04_timeseries/plot_04_chaotic_reconstruction.html)

State-space reconstruction and prediction of a chaotic time series
