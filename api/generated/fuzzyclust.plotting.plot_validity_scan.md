> Plot validity indices versus the number of clusters. Takes the output of scan_n_clusters(). Min–max scale every index to [0, 1] so that they fit one axis; the legend states whether the optimum is a maximum or a minimum.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_validity_scan.html

# fuzzyclust.plotting.plot_validity_scan

fuzzyclust.plotting.plot_validity_scan(*table*, *ax=None*, *normalize=True*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/plotting.html#plot_validity_scan)

Plot validity indices versus the number of clusters.

Takes the output of [`scan_n_clusters()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.scan_n_clusters.html#fuzzyclust.validity.scan_n_clusters).

Parameters:

**table**[`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)

**normalize**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

Min–max scale every index to [0, 1] so that they fit one axis; the legend states whether the optimum is a maximum or a minimum.

## Examples using `fuzzyclust.plotting.plot_validity_scan`

!

[Choosing the number of clusters with validity indices](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_05_validity_scan.html)

Choosing the number of clusters with validity indices

!

[Three routes to the number of clusters: merging, validity scan, and stability](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_14_merging_stability.html)

Three routes to the number of clusters: merging, validity scan, and stability
