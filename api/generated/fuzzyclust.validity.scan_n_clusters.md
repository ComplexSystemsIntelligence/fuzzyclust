> Fit the estimator for several numbers of clusters and tabulate validity indices. Cloned and refitted for every value of n_clusters. Indexed by n_clusters with one column per index.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.scan_n_clusters.html

# fuzzyclust.validity.scan_n_clusters

fuzzyclust.validity.scan_n_clusters(*estimator*, *X*, *n_clusters_range=range(2,11)*, *indices=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/validity.html#scan_n_clusters)

Fit the estimator for several numbers of clusters and tabulate validity indices.

Parameters:

**estimator**`fitted` or `unfitted``fuzzyclust``estimator`

Cloned and refitted for every value of `n_clusters`.

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

**n_clusters_range**[iterable](https://docs.python.org/3/glossary.html#term-iterable)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int), default=range(2, 11)

**indices**[iterable](https://docs.python.org/3/glossary.html#term-iterable)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Returns:

[`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)

Indexed by `n_clusters` with one column per index.

Examples

```
>>> from fuzzyclust.cluster import FCM
>>> from fuzzyclust.datasets import make_fuzzy_blobs
>>> from fuzzyclust.validity import scan_n_clusters
>>> X, _ = make_fuzzy_blobs(random_state=0)
>>> table = scan_n_clusters(FCM(random_state=0), X, range(2, 6), indices=["PC", "XB"])
>>> list(table.columns)
['PC', 'XB']

```

## Examples using `fuzzyclust.validity.scan_n_clusters`

!

[Choosing the number of clusters with validity indices](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_05_validity_scan.html)

Choosing the number of clusters with validity indices

!

[Feature scaling on real data: the motorcycle data set](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_07_motorcycle_scaling.html)

Feature scaling on real data: the motorcycle data set

!

[Three routes to the number of clusters: merging, validity scan, and stability](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_14_merging_stability.html)

Three routes to the number of clusters: merging, validity scan, and stability

!

[Number of clusters: volume-based validity and fuzzy cluster similarity](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_03_mst_validation.html)

Number of clusters: volume-based validity and fuzzy cluster similarity
