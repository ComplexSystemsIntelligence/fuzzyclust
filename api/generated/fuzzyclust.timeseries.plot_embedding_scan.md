> One-step prediction error and local-dimension index versus the embedding dimension. Output of embedding_scan(). Output of select_embedding_dimension(); the selected d_e and d_l are marked.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.plot_embedding_scan.html

# fuzzyclust.timeseries.plot_embedding_scan

fuzzyclust.timeseries.plot_embedding_scan(*table*, *axes=None*, *selected=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/timeseries/_plot.html#plot_embedding_scan)

One-step prediction error and local-dimension index versus the embedding dimension.

Parameters:

**table**[`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)

Output of [`embedding_scan()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.embedding_scan.html#fuzzyclust.timeseries.embedding_scan).

**axes**`two`[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**selected**[`sklearn.utils.Bunch`](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch), `optional`

Output of [`select_embedding_dimension()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.select_embedding_dimension.html#fuzzyclust.timeseries.select_embedding_dimension); the selected $d_e$ and $d_l$ are marked.

Returns:

**axes**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.timeseries.plot_embedding_scan`

!

[State-space reconstruction and prediction of a chaotic time series](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/04_timeseries/plot_04_chaotic_reconstruction.html)

State-space reconstruction and prediction of a chaotic time series
