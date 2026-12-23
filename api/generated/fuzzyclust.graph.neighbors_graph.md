> Symmetric k-nearest-neighbor (or ε-radius) graph with Euclidean weights. Two samples are linked when either one is among the k nearest neighbors of the other (k-Isomap) or when they are closer than radius (ε-Isomap).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.neighbors_graph.html

# fuzzyclust.graph.neighbors_graph

fuzzyclust.graph.neighbors_graph(*X*, *n_neighbors=10*, *radius=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/graph/geodesic.html#neighbors_graph)

Symmetric $k$-nearest-neighbor (or $\varepsilon$-radius) graph with Euclidean weights.

Two samples are linked when either one is among the $k$ nearest neighbors of the other ($k$-Isomap) or when they are closer than `radius` ($\varepsilon$-Isomap). A sample is never its own neighbor; coincident samples are linked by a very short edge so that a zero weight never means “no edge”.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

**n_neighbors**[`int`](https://docs.python.org/3/builtins/functions.html#int) or [`None`](https://docs.python.org/3/builtins/constants.html#None), default=10

Number of neighbors $k$. Ignored when `radius` is given.

**radius**[`float`](https://docs.python.org/3/builtins/functions.html#float) or [`None`](https://docs.python.org/3/builtins/constants.html#None), default=None

Connect all pairs closer than `radius`.

Returns:

**G**[`scipy.sparse.csr_matrix`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html#scipy.sparse.csr_matrix)`of``shape` (`n_samples`, `n_samples`)

Symmetric adjacency with the Euclidean distances as weights (a structurally missing entry means “no edge”).

Examples

```
>>> import numpy as np
>>> from fuzzyclust.graph import neighbors_graph
>>> X = np.c_[np.arange(5.0), np.zeros(5)]
>>> G = neighbors_graph(X, n_neighbors=1)
>>> G.nnz, float(G.max())
(8, 1.0)

```
