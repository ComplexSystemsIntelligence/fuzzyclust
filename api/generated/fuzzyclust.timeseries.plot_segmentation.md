> Time plots of the variables with the fuzzy segments underneath. The upper panels show the selected variables with the crisp segment borders model.boundaries_ as dashed lines and the samples colored by the hard segment label.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.plot_segmentation.html

# fuzzyclust.timeseries.plot_segmentation

fuzzyclust.timeseries.plot_segmentation(*model*, *X*, *t=None*, *features=None*, *feature_names=None*, *axes=None*, *boundaries=True*, *show='both'*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/timeseries/_plot.html#plot_segmentation)

Time plots of the variables with the fuzzy segments underneath.

The upper panels show the selected variables with the crisp segment borders `model.boundaries_` as dashed lines and the samples colored by the hard segment label. The lower panel(s) show the normalized Gaussian memberships in time $\beta_i(t_k)$ (the fuzzy segments) and/or the posterior memberships $p(\eta_i\mid\mathbf{z}_k)$ that also depend on the observations.

Parameters:

**model**`fitted`[`FuzzySegmentation`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.FuzzySegmentation.html#fuzzyclust.timeseries.FuzzySegmentation)

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

**t**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,), `optional`

Time axis (default `model.time_`).

**features**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Columns of `X` to draw (default: at most four).

**feature_names**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

**axes**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

`len(features)+(1or2)` axes sharing the x axis.

**boundaries**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

Draw the crisp borders.

**show**{“both”, “time”, “posterior”}, default=”both”

Which membership panels to draw.

Returns:

**axes**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.timeseries.plot_segmentation`

!

[Fuzzy segmentation of a multivariate time series](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/04_timeseries/plot_01_fuzzy_segmentation.html)

Fuzzy segmentation of a multivariate time series
