> Soft meta-clustering algorithm, sMCLA (Punera and Ghosh, 2008). Every cluster of every partition in the library is a hyperedge: a vector of N memberships.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.soft_mcla.html

# fuzzyclust.ensemble.soft_mcla

fuzzyclust.ensemble.soft_mcla(*memberships*, *n_clusters*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/ensemble/consensus.html#soft_mcla)

Soft meta-clustering algorithm, sMCLA (Punera and Ghosh, 2008).

Every cluster of every partition in the library is a *hyperedge*: a vector of $N$ memberships. The hyperedges are grouped into `n_clusters` meta-clusters by their cosine similarity (the original partitions the meta-graph with METIS; here spectral clustering of the similarity matrix is used), each meta-cluster is collapsed into its mean membership vector, and the consensus membership of an object is its collapsed membership normalized over the meta-clusters.

Parameters:

**memberships**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `c_q`)

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**U**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_clusters`)

Consensus memberships.

**meta_labels**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` ([`sum`](https://docs.python.org/3/builtins/functions.html#sum)`of` c_q,)

Meta-cluster of every hyperedge, in library order.
