> Scatter plot of a clustering of incomplete 2-D data at the completed coordinates. Complete samples are drawn as filled dots, samples with a missing value as hollow markers at their completed (imputed) coordinates;

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.plot_incomplete_clusters.html

# fuzzyclust.incomplete.plot_incomplete_clusters

fuzzyclust.incomplete.plot_incomplete_clusters(*X_completed*, *labels*, *mask*, *centers=None*, *ax=None*, *legend=True*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/incomplete/_plot.html#plot_incomplete_clusters)

Scatter plot of a clustering of incomplete 2-D data at the completed coordinates.

Complete samples are drawn as filled dots, samples with a missing value as hollow markers at their completed (imputed) coordinates; a sample whose feature `j` was missing therefore sits at the imputed position along axis `j`.

Parameters:

**X_completed**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, 2)

Completed data (e.g. `model.X_completed_`).

**labels**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,)

Hard labels.

**mask**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of`[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)`of``shape` (`n_samples`, 2)

`True` where a value was missing (`model.missing_mask_`).

**centers**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_clusters`, 2), `optional`

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**legend**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

****kwargs**

Passed to [`fuzzyclust.plotting.plot_clusters()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_clusters.html#fuzzyclust.plotting.plot_clusters) for the complete samples.

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.incomplete.plot_incomplete_clusters`

!

[Clustering incomplete data: the four strategies of Hathaway and Bezdek](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_01_missing_strategies.html)

Clustering incomplete data: the four strategies of Hathaway and Bezdek
