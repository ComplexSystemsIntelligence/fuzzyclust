> Draw a neighborhood graph (sparse adjacency) over the data. Adjacency matrix, or a fitted model whose neighbors_graph_, labels_, cluster_centers_ and bridge_edges_ are used.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.plot_neighbors_graph.html

# fuzzyclust.graph.plot_neighbors_graph

fuzzyclust.graph.plot_neighbors_graph(*X*, *graph*, *ax=None*, *labels=None*, *centers=None*, *show_bridges=True*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/graph/_plot.html#plot_neighbors_graph)

Draw a neighborhood graph (sparse adjacency) over the data.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, 2)

**graph**[`scipy.sparse`](https://docs.scipy.org/doc/scipy/reference/sparse.html#module-scipy.sparse)`matrix` or `fitted`[`GeodesicFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.GeodesicFCM.html#fuzzyclust.graph.GeodesicFCM) / [`IsomapFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.IsomapFCM.html#fuzzyclust.graph.IsomapFCM)

Adjacency matrix, or a fitted model whose `neighbors_graph_`, `labels_`, `cluster_centers_` and `bridge_edges_` are used.

**labels, centers**`optional`

Passed to [`fuzzyclust.plotting.plot_clusters()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_clusters.html#fuzzyclust.plotting.plot_clusters).

**show_bridges**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

Draw the edges that were added to connect the components (dashed, vermilion) when a fitted model is given.

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.graph.plot_neighbors_graph`

!

[Geodesic-distance-based fuzzy clustering versus fuzzy c-means](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_04_geodesic_fcm.html)

Geodesic-distance-based fuzzy clustering versus fuzzy c-means

!

[Geodesic paths, the S-curve, and clustering of the Isomap projection](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_05_geodesic_path_isomap.html)

Geodesic paths, the S-curve, and clustering of the Isomap projection
