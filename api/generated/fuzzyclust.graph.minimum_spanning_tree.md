> Euclidean minimal spanning tree of the samples. "scipy" uses scipy.sparse.csgraph.minimum_spanning_tree() (Kruskal) on the dense distance matrix;

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.minimum_spanning_tree.html

# fuzzyclust.graph.minimum_spanning_tree

fuzzyclust.graph.minimum_spanning_tree(*X*, *backend='scipy'*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/graph/mst.html#minimum_spanning_tree)

Euclidean minimal spanning tree of the samples.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

**backend**{“scipy”, “networkx”}, default=”scipy”

`"scipy"` uses [`scipy.sparse.csgraph.minimum_spanning_tree()`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.minimum_spanning_tree.html#scipy.sparse.csgraph.minimum_spanning_tree) (Kruskal) on the dense distance matrix; `"networkx"` uses `networkx.minimum_spanning_tree()` and requires the optional dependency `fuzzyclust[graph]`. Both return the same tree up to ties.

Returns:

**edges**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples` - 1, 2)

End points (row indices into `X`) of the tree edges.

**weights**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples` - 1,)

Euclidean lengths of the edges.
