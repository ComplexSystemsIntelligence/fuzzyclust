> Heat map of the percentage of false nearest neighbors over the orders (n_a, n_b). Rows n_a, columns n_b (output of fnn_model_order() or false_nearest_neighbors()).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.plot_fnn_table.html

# fuzzyclust.timeseries.plot_fnn_table

fuzzyclust.timeseries.plot_fnn_table(*table*, *ax=None*, *selected=None*, *annotate=True*, *cmap='Blues'*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/timeseries/_plot.html#plot_fnn_table)

Heat map of the percentage of false nearest neighbors over the orders $(n_a, n_b)$.

Parameters:

**table**[`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)

Rows $n_a$, columns $n_b$ (output of [`fnn_model_order()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.fnn_model_order.html#fuzzyclust.timeseries.fnn_model_order) or [`false_nearest_neighbors()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.false_nearest_neighbors.html#fuzzyclust.timeseries.false_nearest_neighbors)). A table with a single column (time series) is drawn as a curve instead.

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**selected**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple) (`n_a`, `n_b`), `optional`

Marks the selected order.

**annotate**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

Print the percentages in the cells.

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.timeseries.plot_fnn_table`

!

[Model-order selection by false nearest neighbors with a cluster-based threshold](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/04_timeseries/plot_03_fnn_model_order.html)

Model-order selection by false nearest neighbors with a cluster-based threshold
