> Trajectory of the Rössler system with the parameters of Abonyi et al. (2004). State-space reconstruction and prediction of a chaotic time series

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.make_rossler.html

# fuzzyclust.timeseries.make_rossler

fuzzyclust.timeseries.make_rossler(*n_samples=5000*, *dt=0.05*, *a=0.38*, *b=0.3*, *c=4.5*, *x0=(0.0,0.0,0.0)*, *discard=1000*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/timeseries/_data.html#make_rossler)

Trajectory of the Rössler system with the parameters of Abonyi et al. (2004).

$$
\dot x_1 = -(x_2+x_3),\quad \dot x_2 = x_1 + a x_2,\quad \dot x_3 = b + x_3(x_1-c).
$$

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, 3)

## Examples using `fuzzyclust.timeseries.make_rossler`

!

[State-space reconstruction and prediction of a chaotic time series](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/04_timeseries/plot_04_chaotic_reconstruction.html)

State-space reconstruction and prediction of a chaotic time series
