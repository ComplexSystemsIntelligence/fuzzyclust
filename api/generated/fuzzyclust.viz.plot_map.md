> Draw a fuzzy SOM as a colored grid: U-matrix, a component plane or the hit histogram. "umatrix": mean prototype distance to the grid neighbors (large = border between groups);

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.plot_map.html

# fuzzyclust.viz.plot_map

fuzzyclust.viz.plot_map(*som*, *kind='umatrix'*, *feature=None*, *X=None*, *ax=None*, *cmap=None*, *annotate=False*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/viz/_plot.html#plot_map)

Draw a fuzzy SOM as a colored grid: U-matrix, a component plane or the hit histogram.

Parameters:

**som**`fitted`[`FuzzySOM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.FuzzySOM.html#fuzzyclust.viz.FuzzySOM)`with``a` 1-D or 2-D `grid`

**kind**{“umatrix”, “component”, “hits”}, default=”umatrix”

`"umatrix"`: mean prototype distance to the grid neighbors (large = border between groups); `"component"`: value of one feature of the prototypes over the grid (needs `feature`); `"hits"`: fuzzy hit histogram $\sum_k\mu_{ik}$ of the training data or of `X`.

**feature**[`int`](https://docs.python.org/3/builtins/functions.html#int) or [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Feature index (or name from `feature_names_in_`) for `kind="component"`.

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like), `optional`

Data for the hit histogram (default: training partition).

**annotate**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=False

Write the value into every cell.

## Examples using `fuzzyclust.viz.plot_map`

!

[Fuzzy self-organizing map: ordered prototypes by regularized FCM](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/02_visualization/plot_03_fuzzy_som.html)

Fuzzy self-organizing map: ordered prototypes by regularized FCM
