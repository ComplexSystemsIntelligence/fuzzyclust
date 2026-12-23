> Convenience wrapper of fnn_model_order() returning only the selected orders. Output and (optional) input sequences. Largest orders considered.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.select_model_order.html

# fuzzyclust.timeseries.select_model_order

fuzzyclust.timeseries.select_model_order(*y*, *u=None*, *max_na=4*, *max_nb=0*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/timeseries/fnn.html#select_model_order)

Convenience wrapper of [`fnn_model_order()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.fnn_model_order.html#fuzzyclust.timeseries.fnn_model_order) returning only the selected orders.

Parameters:

**y, u**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (T,)

Output and (optional) input sequences.

**max_na, max_nb**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Largest orders considered.

****kwargs**

Further keyword arguments of [`fnn_model_order()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.fnn_model_order.html#fuzzyclust.timeseries.fnn_model_order) (`n_clusters`, `threshold`, `fnn_tol`, `m`, `scale`, `random_state`).

Returns:

**n_a, n_b**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Selected numbers of lagged outputs and inputs. For a scalar time series (`u=None`) `n_a` is the embedding dimension and `n_b` is `0`.

Examples

```
>>> from fuzzyclust.timeseries import select_model_order, make_nonlinear_io_system
>>> u, y = make_nonlinear_io_system(n_samples=600, random_state=0)
>>> select_model_order(y, u, max_na=2, max_nb=2, n_clusters=4, random_state=0)
(1, 2)

```

## Examples using `fuzzyclust.timeseries.select_model_order`

!

[Model-order selection by false nearest neighbors with a cluster-based threshold](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/04_timeseries/plot_03_fnn_model_order.html)

Model-order selection by false nearest neighbors with a cluster-based threshold
