> Heat map of a dissimilarity matrix with the objects ordered by their labels. Objects of the same cluster are placed next to each other (clusters in increasing label order, within a cluster the original order), so that a good…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.plot_dissimilarity_matrix.html

# fuzzyclust.relational.plot_dissimilarity_matrix

fuzzyclust.relational.plot_dissimilarity_matrix(*R*, *labels=None*, *ax=None*, *cmap='viridis'*, *colorbar=True*, *medoids=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/relational/_plot.html#plot_dissimilarity_matrix)

Heat map of a dissimilarity matrix with the objects ordered by their labels.

Objects of the same cluster are placed next to each other (clusters in increasing label order, within a cluster the original order), so that a good partition shows dark diagonal blocks; the block boundaries are drawn as white lines and the medoids, when given, as markers.

Parameters:

**R**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_samples`)

**labels**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,), `optional`

Hard cluster labels; without them the original order is kept.

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**cmap**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), default=”viridis”

**colorbar**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

**medoids**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Indices of medoid objects to mark on the diagonal.

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.relational.plot_dissimilarity_matrix`

!

[Relational fuzzy c-means and NERF for non-Euclidean data](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_01_rfcm_fcm_duality.html)

Relational fuzzy c-means and NERF for non-Euclidean data

!

[Fuzzy c-medoids on dynamic-time-warping dissimilarities of time series](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_02_fcmdd_dtw_series.html)

Fuzzy c-medoids on dynamic-time-warping dissimilarities of time series

!

[Gower’s dissimilarity versus one-hot encoding for mixed data](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_05_gower_fcmdd_vs_onehot.html)

Gower's dissimilarity versus one-hot encoding for mixed data
