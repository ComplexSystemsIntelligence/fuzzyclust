> Delay vectors y_k=[y_k, y_k-τ,…,y_k-τ(d_e-1)]^T of a scalar series. Lag τ (in samples), usually the first zero of the autocorrelation or the first minimum of the mutual information.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.delay_embedding.html

# fuzzyclust.timeseries.delay_embedding

fuzzyclust.timeseries.delay_embedding(*y*, *dim*, *delay=1*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/timeseries/chaotic.html#delay_embedding)

Delay vectors $\mathbf{y}_k=[y_k, y_{k-\tau},\dots,y_{k-\tau(d_e-1)}]^T$ of a scalar series.

Parameters:

**y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (T,)

**dim**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Embedding dimension $d_e$.

**delay**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=1

Lag $\tau$ (in samples), usually the first zero of the autocorrelation or the first minimum of the mutual information.

Returns:

**Y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`T` - `delay` * (`dim` - 1), `dim`)

Row `i` is the delay vector at time `k=i+delay*(dim-1)`.

Examples

```
>>> from fuzzyclust.timeseries import delay_embedding
>>> delay_embedding([0., 1., 2., 3., 4.], dim=3, delay=1)
array([[2., 1., 0.],
       [3., 2., 1.],
       [4., 3., 2.]])

```

## Examples using `fuzzyclust.timeseries.delay_embedding`

!

[State-space reconstruction and prediction of a chaotic time series](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/04_timeseries/plot_04_chaotic_reconstruction.html)

State-space reconstruction and prediction of a chaotic time series
