> Two Gaussian blobs connected by a sparse chain of points (the chaining effect). Single-linkage and plain MST cutting see one cluster, because every consecutive pair along the chain is close.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.make_chained_blobs.html

# fuzzyclust.graph.make_chained_blobs

fuzzyclust.graph.make_chained_blobs(*n_samples_per_blob=120*, *n_chain=25*, *spread=0.5*, *distance=7.0*, *chain_noise=0.08*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/graph/_data.html#make_chained_blobs)

Two Gaussian blobs connected by a sparse chain of points (the *chaining effect*).

Single-linkage and plain MST cutting see one cluster, because every consecutive pair along the chain is close. The volume-based splitting of [`MSTClustering`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.MSTClustering.html#fuzzyclust.graph.MSTClustering) separates the blobs (and the chain) because the union has a much larger fuzzy hypervolume than its parts.

Parameters:

**n_samples_per_blob**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=120

**n_chain**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=25

Number of chain points between the blobs.

**spread**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.5

Standard deviation of the blobs.

**distance**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=7.0

Distance between the blob centers.

**chain_noise**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.08

Standard deviation of the chain points around the straight line.

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (2 * `n_samples_per_blob` + `n_chain`, 2)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

`0` and `1` for the blobs, `2` for the chain.

## Examples using `fuzzyclust.graph.make_chained_blobs`

!

[Minimal spanning tree clustering: cutting, splitting, and Gath–Geva refinement](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_01_mst_clustering.html)

Minimal spanning tree clustering: cutting, splitting, and Gath–Geva refinement
