> Time series drawn in the color of their cluster, medoid series emphasized. Indices of the medoid series (drawn in black on top). One axes for all clusters, or one axes per cluster.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.plot_series_clusters.html

# fuzzyclust.relational.plot_series_clusters

fuzzyclust.relational.plot_series_clusters(*X*, *labels*, *medoids=None*, *ax=None*, *alpha=0.35*, *max_per_cluster=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/relational/_plot.html#plot_series_clusters)

Time series drawn in the color of their cluster, medoid series emphasized.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_series`, `length`)

**labels**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_series,)

**medoids**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Indices of the medoid series (drawn in black on top).

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes` or [sequence](https://docs.python.org/3/glossary.html#term-sequence)`of``Axes`, `optional`

One axes for all clusters, or one axes per cluster.

**alpha**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.35

**max_per_cluster**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Draw at most this many series per cluster.

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes` or [`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``Axes`

## Examples using `fuzzyclust.relational.plot_series_clusters`

!

[Fuzzy c-medoids on dynamic-time-warping dissimilarities of time series](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_02_fcmdd_dtw_series.html)

Fuzzy c-medoids on dynamic-time-warping dissimilarities of time series
