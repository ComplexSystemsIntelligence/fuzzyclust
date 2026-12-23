> Dendrogram of fuzzy clusters built from their similarity matrix. The similarity S_ij (fuzzy_cluster_similarity()) is turned into the distance 1-S_ij and clustered hierarchically (single linkage by default, as in the paper);

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.plot_similarity_dendrogram.html

# fuzzyclust.graph.plot_similarity_dendrogram

fuzzyclust.graph.plot_similarity_dendrogram(*S*, *ax=None*, *method='single'*, *labels=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/graph/_plot.html#plot_similarity_dendrogram)

Dendrogram of fuzzy clusters built from their similarity matrix.

The similarity $S_{ij}$ ([`fuzzy_cluster_similarity()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.fuzzy_cluster_similarity.html#fuzzyclust.graph.fuzzy_cluster_similarity)) is turned into the distance $1-S_{ij}$ and clustered hierarchically (single linkage by default, as in the paper); the height of a merge is the similarity level at which two clusters join.

Parameters:

**S**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_clusters`, `n_clusters`)

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**method**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), default=”single”

Linkage method of [`scipy.cluster.hierarchy.linkage()`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html#scipy.cluster.hierarchy.linkage).

**labels**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Leaf labels (default `1..c`).

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.graph.plot_similarity_dendrogram`

!

[Number of clusters: volume-based validity and fuzzy cluster similarity](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_03_mst_validation.html)

Number of clusters: volume-based validity and fuzzy cluster similarity
