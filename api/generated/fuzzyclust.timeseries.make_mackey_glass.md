> Mackey–Glass delay-differential series (chaotic for τ=17). integrated with a fourth-order Runge–Kutta scheme on a grid of dt / substeps with linear interpolation of the delayed value, and sampled every dt.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.make_mackey_glass.html

# fuzzyclust.timeseries.make_mackey_glass

fuzzyclust.timeseries.make_mackey_glass(*n_samples=2000*, *tau=17*, *a=0.2*, *b=0.1*, *n=10*, *dt=1.0*, *x0=1.2*, *discard=1000*, *substeps=10*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/timeseries/_data.html#make_mackey_glass)

Mackey–Glass delay-differential series (chaotic for $\tau=17$).

$$
\frac{dx}{dt} = \frac{a\,x(t-\tau)}{1+x(t-\tau)^{n}} - b\,x(t)
$$

integrated with a fourth-order Runge–Kutta scheme on a grid of `dt/substeps` with linear interpolation of the delayed value, and sampled every `dt`. The first `discard` samples (transient) are dropped. `tau=17` gives the classical benchmark with a fractal dimension of about 2.1, `tau=30` a higher-dimensional attractor.

Returns:

**x**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

Examples

```
>>> from fuzzyclust.timeseries import make_mackey_glass
>>> x = make_mackey_glass(n_samples=500)
>>> x.shape, bool(0.2 < x.min() < x.max() < 1.6)
((500,), True)

```

## Examples using `fuzzyclust.timeseries.make_mackey_glass`

!

[State-space reconstruction and prediction of a chaotic time series](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/04_timeseries/plot_04_chaotic_reconstruction.html)

State-space reconstruction and prediction of a chaotic time series
