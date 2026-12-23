> Fit ChaoticPredictor for several embedding dimensions and tabulate the criteria. The correct embedding dimension is the smallest d_e after which the one-step prediction error stops decreasing (the ratio of consecutive errors…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.embedding_scan.html

# fuzzyclust.timeseries.embedding_scan

fuzzyclust.timeseries.embedding_scan(*y*, *dims=(1,2,3,4,5,6)*, *delay=1*, *n_clusters=10*, *train_fraction=0.7*, *random_state=None*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/timeseries/chaotic.html#embedding_scan)

Fit [`ChaoticPredictor`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.ChaoticPredictor.html#fuzzyclust.timeseries.ChaoticPredictor) for several embedding dimensions and tabulate the criteria.

The correct embedding dimension is the smallest $d_e$ after which the one-step prediction error stops decreasing (the ratio of consecutive errors approaches one), the local dimension the one where the prior-weighted smallest eigenvalue $J^{d_e}$ collapses.

Parameters:

**y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (T,)

**dims**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int)

**delay**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=1

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=10

**train_fraction**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.7

The first part of the series is used for identification, the rest for the test error.

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

****kwargs**

Further parameters of [`ChaoticPredictor`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.ChaoticPredictor.html#fuzzyclust.timeseries.ChaoticPredictor).

Returns:

**table**[`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)`indexed``by``dim``with``columns`

`mse_train`, `mse_test`, `mse_ratio` (test error of the previous dimension divided by the current one, the criterion of the paper: a ratio close to one means that the added coordinate does not help) and `local_dimension_index` ($J^{d_e}$).

Examples

```
>>> from fuzzyclust.timeseries import embedding_scan, make_mackey_glass
>>> x = make_mackey_glass(n_samples=800)
>>> table = embedding_scan(x, dims=(2, 3, 4), delay=6, n_clusters=4, random_state=0)
>>> list(table.columns)
['mse_train', 'mse_test', 'mse_ratio', 'local_dimension_index']

```

## Examples using `fuzzyclust.timeseries.embedding_scan`

!

[State-space reconstruction and prediction of a chaotic time series](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/04_timeseries/plot_04_chaotic_reconstruction.html)

State-space reconstruction and prediction of a chaotic time series
