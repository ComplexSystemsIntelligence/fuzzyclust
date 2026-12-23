> Cluster-based similarity partitioning, CSPA (Strehl and Ghosh, 2002), for hard partitions. The co-association matrix of the crisp partitions is partitioned into n_clusters groups (spectral clustering stands in for METIS).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.cspa.html

# fuzzyclust.ensemble.cspa

fuzzyclust.ensemble.cspa(*labels_list*, *n_clusters*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/ensemble/consensus.html#cspa)

Cluster-based similarity partitioning, CSPA (Strehl and Ghosh, 2002), for hard partitions.

The co-association matrix of the crisp partitions is partitioned into `n_clusters` groups (spectral clustering stands in for METIS).

Parameters:

**labels_list**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,)

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**labels**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)
