> Classical multidimensional scaling of a (geodesic) distance matrix (the Isomap projection).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.isomap_embedding.html

# fuzzyclust.graph.isomap_embedding

fuzzyclust.graph.isomap_embedding(*D*, *n_components=2*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/graph/geodesic.html#isomap_embedding)

Classical multidimensional scaling of a (geodesic) distance matrix (the Isomap projection).

The doubly centered matrix of squared distances $\mathbf{B}=-\tfrac12\mathbf{H}\mathbf{D}^{(2)}\mathbf{H}$, $\mathbf{H}=\mathbf{I}-\tfrac1N\mathbf{1}\mathbf{1}^T$, is decomposed and the coordinates are $\mathbf{Y}=\mathbf{Q}_q\boldsymbol\Lambda_q^{1/2}$ from its $q$ largest eigenpairs.

Parameters:

**D**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_samples`)

Finite, symmetric distance matrix (e.g. `geodesic_distances(X).distances`).

**n_components**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=2

Returns:

**Y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_components`)

**eigenvalues**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

All eigenvalues of $\mathbf{B}$ in decreasing order; the residual variance of the embedding is the share of the discarded ones.
