> Highlight the shortest graph path between two samples and the Euclidean chord. Weighted adjacency (neighbors_graph_ of a fitted model is used when a model is given).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.plot_geodesic_path.html

# fuzzyclust.graph.plot_geodesic_path

fuzzyclust.graph.plot_geodesic_path(*X*, *graph*, *source*, *target*, *ax=None*, *color=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/graph/_plot.html#plot_geodesic_path)

Highlight the shortest graph path between two samples and the Euclidean chord.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, 2)

**graph**[`scipy.sparse`](https://docs.scipy.org/doc/scipy/reference/sparse.html#module-scipy.sparse)`matrix` or `fitted``model`

Weighted adjacency (`neighbors_graph_` of a fitted model is used when a model is given).

**source, target**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Row indices of the two samples.

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**color**`optional`

Color of the path.

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.graph.plot_geodesic_path`

!

[Geodesic paths, the S-curve, and clustering of the Isomap projection](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_05_geodesic_path_isomap.html)

Geodesic paths, the S-curve, and clustering of the Isomap projection
